"""
Walk-Forward Parameter Sweep for PulseAI (Trail Triggers, Target R & Stagnation Cutoffs).

Pre-extracts Nifty-regime-aligned 5m ORB/VWAP entries once (strictly no look-ahead),
then runs rolling walk-forward optimization (Train 20d -> Blind Test 10d) across 60 exit
parameter combinations using real NSE intraday charges and 0.07% per-side slippage.

Usage:
  python wf_sweep.py --days 55
  python wf_sweep.py --days 55 --train-days 20 --test-days 10 --step-days 10
"""
import argparse
import json
import math
import os
from datetime import time as dtime

import numpy as np
import pandas as pd
import yfinance as yf

from backtest import load_yf, nse_intraday_charges, summarize
from exec_sim import apply_slippage

DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
    "ITC", "LT", "AXISBANK", "KOTAKBANK", "SUNPHARMA", "MARUTI", "NTPC",
    "BAJFINANCE", "TITAN", "TATASTEEL", "HINDALCO", "M&M", "WIPRO",
]

# (profile_name, be_trigger_r, lock_trigger_r, lock_level_r)
TRAIL_PROFILES = [
    ("STATIC",      99.0, 99.0, 0.00),
    ("TIGHT_0.4R",  0.40, 0.80, 0.45),
    ("MID_0.7R",    0.70, 1.20, 0.60),
    ("WIDE_1.0R",   1.00, 1.60, 0.80),
    ("RUNNER_1.2R", 1.20, 2.00, 1.00),
]
TARGET_RS = [1.4, 1.8, 2.2, 2.8]
STAGNATION_MINS = [60, 120, 999]


def load_nifty_regime(days: int) -> dict:
    raw = yf.Ticker("^NSEI").history(period=f"{min(int(days), 59)}d", interval="5m")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.dropna(subset=["Open", "High", "Low", "Close"])
    raw.index = raw.index.tz_localize("Asia/Kolkata") if raw.index.tz is None else raw.index.tz_convert("Asia/Kolkata")

    by_day = {}
    for d, ndf in raw.groupby(raw.index.date):
        ndf = ndf.sort_index().copy()
        ndf["chg_from_open"] = (ndf["Close"] / float(ndf["Open"].iloc[0]) - 1.0) * 100.0
        ndf["ema20"] = ndf["Close"].ewm(span=20, adjust=False).mean()
        by_day[d] = ndf
    return by_day


def extract_candidate_entries(data: dict, nifty_by_day: dict, capital: float, slip: float, max_per_day: int) -> list:
    """Extract chronological entries once so every exit combo is tested on identical fills."""
    raw_entries = []
    for sym, df in data.items():
        for d, day_df in df.groupby(df.index.date):
            ndf = nifty_by_day.get(d)
            if ndf is None or len(day_df) < 25:
                continue
            bars = day_df.sort_index()
            orb = bars[[t < dtime(9, 45) for t in bars.index.time]]
            if len(orb) < 3:
                continue
            orb_h, orb_l = float(orb["High"].max()), float(orb["Low"].min())
            tp = (bars["High"] + bars["Low"] + bars["Close"]) / 3.0
            vwap = ((tp * bars["Volume"]).cumsum() / bars["Volume"].cumsum().replace(0, np.nan)).ffill()
            avg_v = bars["Volume"].rolling(10, min_periods=3).mean()

            for i in range(len(orb), len(bars) - 2):
                ts = bars.index[i]
                if ts.time() >= dtime(13, 30):
                    break
                if ts not in ndf.index:
                    continue
                n_row = ndf.loc[ts]
                n_chg = float(n_row["chg_from_open"])
                n_bull = n_chg >= 0.35 and float(n_row["Close"]) > float(n_row["ema20"])
                n_bear = n_chg <= -0.35 and float(n_row["Close"]) < float(n_row["ema20"])
                if not (n_bull or n_bear):
                    continue

                c = float(bars["Close"].iloc[i])
                v = float(vwap.iloc[i]) if not math.isnan(vwap.iloc[i]) else c
                rvol = float(bars["Volume"].iloc[i]) / max(float(avg_v.iloc[i] or 1.0), 1.0)
                if rvol < 1.35:
                    continue

                side = "BUY" if (n_bull and c > orb_h and c > v) else ("SELL" if (n_bear and c < orb_l and c < v) else None)
                if side is None:
                    continue

                is_buy = side == "BUY"
                fill_ts = bars.index[i + 1]
                entry = apply_slippage(float(bars.iloc[i + 1]["Open"]), is_buy, slip)
                raw_risk = (entry - orb_l) if is_buy else (orb_h - entry)
                risk = min(max(raw_risk, entry * 0.007), entry * 0.016)
                qty = int(min((capital * 0.01) // risk, (capital * 0.25) // entry))
                if qty <= 0:
                    continue

                path = bars.iloc[i + 2:]
                path = path[[t < dtime(15, 15) for t in path.index.time]]
                if path.empty:
                    continue

                path_tuples = [
                    (
                        (pts - fill_ts).total_seconds() / 60.0,
                        float(r.Open), float(r.High), float(r.Low), float(r.Close),
                    )
                    for pts, r in zip(path.index, path.itertuples())
                ]
                raw_entries.append({
                    "date": str(d),
                    "entry_time": str(fill_ts.time()),
                    "symbol": sym,
                    "side": side,
                    "is_buy": is_buy,
                    "entry": entry,
                    "risk": risk,
                    "qty": qty,
                    "path": path_tuples,
                })
                break

    if not raw_entries:
        return []

    # Enforce daily entry cap chronologically (no look-ahead)
    raw_entries.sort(key=lambda x: (x["date"], x["entry_time"], x["symbol"]))
    capped, counts = [], {}
    for e in raw_entries:
        c = counts.get(e["date"], 0)
        if c < max_per_day:
            capped.append(e)
            counts[e["date"]] = c + 1
    return capped


def simulate_combo(entries: list, target_r: float, trail_profile: tuple, stag_mins: int, slip: float) -> pd.DataFrame:
    _, be_trig, lock_trig, lock_lvl = trail_profile
    rows = []
    for e in entries:
        is_buy, entry, risk, qty = e["is_buy"], e["entry"], e["risk"], e["qty"]
        sl = round(entry - risk, 2) if is_buy else round(entry + risk, 2)
        t1 = round(entry + target_r * risk, 2) if is_buy else round(entry - target_r * risk, 2)

        cur_sl = sl
        peak_px = entry
        reason, raw_exit = "TIME", e["path"][-1][4]

        for hold_m, o, h, l, cl in e["path"]:
            if is_buy:
                if o <= cur_sl:
                    reason, raw_exit = ("WIN (TRAIL)" if cur_sl > entry else "SL"), o
                    break
                if l <= cur_sl:
                    reason, raw_exit = ("WIN (TRAIL)" if cur_sl > entry else "SL"), cur_sl
                    break
                if h >= t1:
                    reason, raw_exit = "T1", t1
                    break
                peak_px = max(peak_px, h)
                peak_r = (peak_px - entry) / risk
                close_r = (cl - entry) / risk
                if stag_mins < 999 and hold_m >= stag_mins and close_r < 0.25:
                    reason, raw_exit = "STAGNATION", cl
                    break
                if peak_r >= lock_trig:
                    cur_sl = max(cur_sl, round(entry + lock_lvl * risk, 2))
                elif peak_r >= be_trig:
                    cur_sl = max(cur_sl, round(entry * 1.0025, 2))
            else:
                if o >= cur_sl:
                    reason, raw_exit = ("WIN (TRAIL)" if cur_sl < entry else "SL"), o
                    break
                if h >= cur_sl:
                    reason, raw_exit = ("WIN (TRAIL)" if cur_sl < entry else "SL"), cur_sl
                    break
                if l <= t1:
                    reason, raw_exit = "T1", t1
                    break
                peak_px = min(peak_px, l)
                peak_r = (entry - peak_px) / risk
                close_r = (entry - cl) / risk
                if stag_mins < 999 and hold_m >= stag_mins and close_r < 0.25:
                    reason, raw_exit = "STAGNATION", cl
                    break
                if peak_r >= lock_trig:
                    cur_sl = min(cur_sl, round(entry - lock_lvl * risk, 2))
                elif peak_r >= be_trig:
                    cur_sl = min(cur_sl, round(entry * 0.9975, 2))

        exit_px = apply_slippage(raw_exit, not is_buy, slip)
        gross = (exit_px - entry) * qty if is_buy else (entry - exit_px) * qty
        charges = nse_intraday_charges(e["side"], qty, entry, exit_px)
        net = gross - charges
        rows.append({
            "date": e["date"],
            "entry_time": e["entry_time"],
            "symbol": e["symbol"],
            "side": e["side"],
            "entry": round(entry, 2),
            "exit": round(exit_px, 2),
            "qty": qty,
            "reason": reason,
            "gross_inr": round(gross, 2),
            "charges_inr": charges,
            "net_inr": round(net, 2),
            "r_multiple": round(net / (risk * qty), 3),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Walk-Forward Parameter Sweep for PulseAI")
    ap.add_argument("--days", type=int, default=55)
    ap.add_argument("--train-days", type=int, default=20)
    ap.add_argument("--test-days", type=int, default=10)
    ap.add_argument("--step-days", type=int, default=10)
    ap.add_argument("--capital", type=float, default=150000.0)
    ap.add_argument("--slippage-pct", type=float, default=0.07)
    ap.add_argument("--max-trades-per-day", type=int, default=2)
    ap.add_argument("--out", default="backtest_output")
    a = ap.parse_args()

    print(f"Loading {a.days}d 5m NSE data for {len(DEFAULT_SYMBOLS)} symbols + ^NSEI...")
    data = load_yf(DEFAULT_SYMBOLS, a.days)
    nifty_by_day = load_nifty_regime(a.days)
    entries = extract_candidate_entries(data, nifty_by_day, a.capital, a.slippage_pct, a.max_trades_per_day)

    if not entries:
        print("No candidate entries extracted. Check Yahoo connectivity.")
        return

    all_dates = sorted({str(d) for d in nifty_by_day.keys()})
    combos = [(tr, tp, sm) for tr in TARGET_RS for tp in TRAIL_PROFILES for sm in STAGNATION_MINS]
    print(f"Extracted {len(entries)} entries across {len(all_dates)} trading days. Sweeping {len(combos)} exit combos...")

    # Rolling Walk-Forward Folds
    fold_reports = []
    oos_frames = []
    fold_idx = 0
    start = 0

    while start + a.train_days + a.test_days <= len(all_dates):
        train_dates = set(all_dates[start : start + a.train_days])
        test_dates = set(all_dates[start + a.train_days : start + a.train_days + a.test_days])
        train_entries = [e for e in entries if e["date"] in train_dates]
        test_entries = [e for e in entries if e["date"] in test_dates]

        if not train_entries or not test_entries:
            start += a.step_days
            continue

        fold_idx += 1
        best_score = -1e9
        best_combo = None
        best_train_stats = None

        for combo in combos:
            tr, tp, sm = combo
            tdf = simulate_combo(train_entries, tr, tp, sm, a.slippage_pct)
            if tdf.empty:
                continue
            exp_r = float(tdf["r_multiple"].mean())
            net_inr = float(tdf["net_inr"].sum())
            # Score by expectancy_R (penalize tiny samples)
            score = exp_r if len(tdf) >= 5 else exp_r - 0.5
            if score > best_score:
                best_score = score
                best_combo = combo
                best_train_stats = {
                    "trades": len(tdf),
                    "win_rate_pct": round(float((tdf["net_inr"] > 0).mean() * 100), 1),
                    "expectancy_R": round(exp_r, 3),
                    "net_inr": round(net_inr, 2),
                }

        tr, tp, sm = best_combo
        oos_df = simulate_combo(test_entries, tr, tp, sm, a.slippage_pct)
        oos_df["fold"] = fold_idx
        oos_df["chosen_params"] = f"T={tr}R | {tp[0]} | Stag={sm}m"
        oos_frames.append(oos_df)

        fold_reports.append({
            "fold": fold_idx,
            "train_range": f"{min(train_dates)}..{max(train_dates)}",
            "test_range": f"{min(test_dates)}..{max(test_dates)}",
            "selected": {"target_r": tr, "trail": tp[0], "stagnation_mins": sm},
            "train_stats": best_train_stats,
            "oos_stats": {
                "trades": len(oos_df),
                "win_rate_pct": round(float((oos_df["net_inr"] > 0).mean() * 100), 1),
                "expectancy_R": round(float(oos_df["r_multiple"].mean()), 3),
                "net_inr": round(float(oos_df["net_inr"].sum()), 2),
            },
        })
        start += a.step_days

    oos_all = pd.concat(oos_frames, ignore_index=True) if oos_frames else pd.DataFrame()
    oos_summary = summarize(oos_all, a.capital) if not oos_all.empty else {"trades": 0}

    # Global leaderboard (split 60/40) to inspect stability across all 60 combos
    cut_date = all_dates[int(len(all_dates) * 0.6)]
    first_entries = [e for e in entries if e["date"] < cut_date]
    last_entries = [e for e in entries if e["date"] >= cut_date]

    leaderboard = []
    for tr, tp, sm in combos:
        df1 = simulate_combo(first_entries, tr, tp, sm, a.slippage_pct)
        df2 = simulate_combo(last_entries, tr, tp, sm, a.slippage_pct)
        df_all = pd.concat([df1, df2], ignore_index=True)
        if df_all.empty:
            continue
        net = df_all["net_inr"].to_numpy(float)
        wins, losses = net[net > 0], net[net <= 0]
        pf = round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else 99.0
        leaderboard.append({
            "target_r": tr,
            "trail": tp[0],
            "stagnation_mins": sm,
            "trades": len(df_all),
            "win_rate_pct": round(float((net > 0).mean() * 100), 1),
            "profit_factor": pf,
            "expectancy_R": round(float(df_all["r_multiple"].mean()), 3),
            "total_net_inr": round(float(net.sum()), 2),
            "first_60_net": round(float(df1["net_inr"].sum()), 2) if not df1.empty else 0.0,
            "last_40_net": round(float(df2["net_inr"].sum()), 2) if not df2.empty else 0.0,
        })

    leaderboard.sort(key=lambda x: x["expectancy_R"], reverse=True)

    os.makedirs(a.out, exist_ok=True)
    if not oos_all.empty:
        oos_all.to_csv(os.path.join(a.out, "wf_oos_trades.csv"), index=False)
    report = {
        "walk_forward_folds": fold_reports,
        "aggregated_oos_summary": oos_summary,
        "top_5_combos_full_period": leaderboard[:5],
        "bottom_3_combos_full_period": leaderboard[-3:],
    }
    with open(os.path.join(a.out, "wf_sweep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n================ WALK-FORWARD FOLDS ================")
    print(json.dumps(fold_reports, indent=2))
    print("\n================ AGGREGATED OOS SUMMARY ================")
    print(json.dumps(oos_summary, indent=2))
    print("\n================ TOP 5 COMBOS (60/40 SPLIT CHECK) ================")
    print(json.dumps(leaderboard[:5], indent=2))


if __name__ == "__main__":
    main()
