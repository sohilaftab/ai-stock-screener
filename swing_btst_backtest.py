"""
1-Year Daily NSE Backtest: BTST (1-Day) & Swing (3-Day) vs. Intraday Benchmark.

Uses realistic NSE delivery charges:
- STT: 0.1% on buy + 0.1% on sell (rounded to nearest rupee per NSE convention)
- Stamp duty: 0.015% on buy (rounded)
- Brokerage: min(INR 20, 0.03%) per leg (discount-broker cap)
- Exchange txn + SEBI + DP settlement fee (INR 15.34 per sell-side scrip exit) + 18% GST

Usage:
  python swing_btst_backtest.py
  python swing_btst_backtest.py --capital 150000 --slippage-pct 0.10 --intraday-net -4788.37 --intraday-charges 5878.37
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
    "ITC", "LT", "AXISBANK", "KOTAKBANK", "SUNPHARMA", "MARUTI", "NTPC",
    "BAJFINANCE", "TITAN", "TATASTEEL", "HINDALCO", "M&M", "WIPRO",
    "TRENT", "DIXON", "HAL", "BEL", "CHOLAFIN", "PERSISTENT", "COFORGE",
    "BANKBARODA", "PNB", "PFC", "RECLTD", "DLF", "INDHOTEL", "POLYCAB",
]


def nse_delivery_charges(qty: int, entry_price: float, exit_price: float, dp_per_exit: float = 15.34) -> float:
    qty = max(1, int(qty))
    buy_val = entry_price * qty
    sell_val = exit_price * qty
    turnover = buy_val + sell_val

    stt = round(0.001 * buy_val) + round(0.001 * sell_val)
    stamp = round(0.00015 * buy_val)
    brokerage = min(20.0, 0.0003 * buy_val) + min(20.0, 0.0003 * sell_val)
    nse_txn = 0.0000307 * turnover
    sebi_fee = 0.000001 * turnover
    gst = 0.18 * (brokerage + nse_txn + sebi_fee)
    return round(stt + stamp + brokerage + nse_txn + sebi_fee + gst + dp_per_exit, 2)


def apply_slip(price: float, is_buy: bool, slip_pct: float) -> float:
    s = slip_pct / 100.0
    return float(price * (1.0 + s)) if is_buy else float(price * (1.0 - s))


def load_daily_nse(symbols: list, period: str = "1y") -> dict:
    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(tickers, period=period, interval="1d", group_by="ticker", threads=True, progress=False)
    out = {}
    if raw is None or raw.empty:
        return out
    multi = isinstance(raw.columns, pd.MultiIndex)
    for sym in symbols:
        ns = f"{sym}.NS"
        try:
            df = raw[ns] if multi else raw
            df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
            if len(df) >= 60:
                out[sym] = df
        except Exception:
            continue
    return out


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["vol_avg20"] = d["Volume"].rolling(20, min_periods=10).mean()
    d["ret_1d"] = d["Close"].pct_change() * 100.0

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=7).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean()
    d["rsi14"] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, 1e-6)))

    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - d["Close"].shift(1)).abs(),
        (d["Low"] - d["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    d["atr14"] = tr.rolling(14, min_periods=7).mean()
    d["high_20"] = d["High"].rolling(20, min_periods=10).max().shift(1)
    return d


def simulate_delivery_strategy(
    data: dict,
    nifty_df: pd.DataFrame,
    mode: str,
    capital: float,
    slip_pct: float,
    max_positions: int = 3,
) -> pd.DataFrame:
    """
    mode:
      - 'BTST_1D': Buy near close (signal on day i), exit at day i+1 open (or stop on gap).
      - 'SWING_3D': Buy on trend/pullback (signal on day i), hold up to 3 trading days with ATR stop & 2.0R target.
    """
    def _norm_idx(frame):
        out = frame.copy()
        idx = pd.to_datetime(out.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
        out.index = idx.normalize()
        return out[~out.index.duplicated(keep="last")].sort_index()

    enriched = {s: compute_indicators(_norm_idx(df)) for s, df in data.items()}
    nifty = compute_indicators(_norm_idx(nifty_df))
    dates = sorted(nifty.index)

    # Pre-index signals by date
    signals_by_date = {dt: [] for dt in dates}
    for sym, df in enriched.items():
        for i in range(25, len(df) - 4):
            dt = df.index[i]
            if dt not in nifty.index:
                continue
            row = df.iloc[i]
            n_row = nifty.loc[dt]
            close = float(row["Close"])
            atr = float(row["atr14"] or close * 0.02)
            rsi = float(row["rsi14"] or 50.0)
            vol_ratio = float(row["Volume"]) / max(float(row["vol_avg20"] or 1.0), 1.0)
            n_trend = float(n_row["Close"]) > float(n_row["ema20"])

            if close < 80.0 or atr <= 0:
                continue

            if mode == "BTST_1D":
                # Strong close near day high, above EMA20, Nifty above EMA20, RSI 52-74, RVOL >= 1.2
                rng = max(float(row["High"]) - float(row["Low"]), 1e-6)
                clv = (close - float(row["Low"])) / rng
                cond = n_trend and close > float(row["ema20"]) and clv >= 0.72 and 52.0 <= rsi <= 74.0 and vol_ratio >= 1.2
            else:
                # 3-day swing: pullback to EMA20 inside uptrend or 20-day breakout with volume
                pullback = (float(row["Low"]) <= float(row["ema20"]) * 1.015) and (close >= float(row["ema20"])) and (close > float(row["ema50"]))
                breakout = (close > float(row["high_20"] or close * 1.05)) and (vol_ratio >= 1.3)
                cond = n_trend and (pullback or breakout) and 45.0 <= rsi <= 72.0

            if cond:
                signals_by_date[dt].append((sym, i, vol_ratio * (1.0 + max(0.0, float(row["ret_1d"] or 0.0)) / 5.0)))

    open_positions = []
    closed_trades = []
    cash = capital

    for d_idx, dt in enumerate(dates):
        # 1. Manage existing open positions on today's bar
        still_open = []
        for pos in open_positions:
            df = enriched[pos["symbol"]]
            if dt not in df.index:
                still_open.append(pos)
                continue
            r = df.loc[dt]
            o, h, l, c = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
            pos["days_held"] += 1

            exit_px, reason = None, None
            if pos["mode"] == "BTST_1D":
                # Conservative gap/stop check, otherwise exit at next-day open
                if o <= pos["sl"]:
                    exit_px, reason = o, "GAP_SL"
                else:
                    exit_px, reason = o, "BTST_OPEN"
            else:
                # 3-day swing: conservative SL before target, trail to BE at +1.0R
                if o <= pos["sl"]:
                    exit_px, reason = o, "GAP_SL"
                elif l <= pos["sl"]:
                    exit_px, reason = pos["sl"], ("WIN_TRAIL" if pos["sl"] > pos["entry"] else "SL")
                elif h >= pos["t1"]:
                    exit_px, reason = pos["t1"], "TARGET"
                elif pos["days_held"] >= 3:
                    exit_px, reason = c, "TIME_3D"
                else:
                    peak_r = (max(pos["peak"], h) - pos["entry"]) / pos["risk"]
                    pos["peak"] = max(pos["peak"], h)
                    if peak_r >= 1.0:
                        pos["sl"] = max(pos["sl"], round(pos["entry"] * 1.005, 2))

            if exit_px is not None:
                fill_out = apply_slip(exit_px, False, slip_pct)
                gross = (fill_out - pos["entry"]) * pos["qty"]
                charges = nse_delivery_charges(pos["qty"], pos["entry"], fill_out)
                net = gross - charges
                cash += pos["qty"] * fill_out - charges
                closed_trades.append({
                    "entry_date": str(pos["entry_date"].date()),
                    "exit_date": str(dt.date()),
                    "symbol": pos["symbol"],
                    "days_held": pos["days_held"],
                    "reason": reason,
                    "qty": pos["qty"],
                    "entry": round(pos["entry"], 2),
                    "exit": round(fill_out, 2),
                    "gross_inr": round(gross, 2),
                    "charges_inr": charges,
                    "net_inr": round(net, 2),
                    "r_multiple": round(net / max(pos["risk"] * pos["qty"], 1.0), 3),
                })
            else:
                still_open.append(pos)
        open_positions = still_open

        # 2. Enter new positions if slots & cash allow (skip last 2 days)
        if d_idx >= len(dates) - 2:
            continue
        slots = max_positions - len(open_positions)
        if slots <= 0:
            continue

        day_sigs = sorted(signals_by_date.get(dt, []), key=lambda x: x[2], reverse=True)
        held_syms = {p["symbol"] for p in open_positions}
        for sym, i, _score in day_sigs:
            if slots <= 0:
                break
            if sym in held_syms:
                continue
            df = enriched[sym]
            if i + 1 >= len(df):
                continue
            next_dt = df.index[i + 1]
            fill_in = apply_slip(float(df.iloc[i + 1]["Open"]), True, slip_pct)
            atr = float(df.iloc[i]["atr14"] or fill_in * 0.025)
            risk = max(atr * (1.0 if mode == "BTST_1D" else 1.35), fill_in * 0.015)
            sl = round(fill_in - risk, 2)
            t1 = round(fill_in + 2.0 * risk, 2)

            alloc = min(cash * 0.30, capital * 0.30)
            qty = int(alloc // fill_in)
            if qty <= 0 or qty * fill_in > cash:
                continue

            cash -= qty * fill_in
            open_positions.append({
                "mode": mode,
                "symbol": sym,
                "entry_date": next_dt,
                "entry": fill_in,
                "risk": risk,
                "sl": sl,
                "t1": t1,
                "peak": fill_in,
                "qty": qty,
                "days_held": 0,
            })
            held_syms.add(sym)
            slots -= 1

    return pd.DataFrame(closed_trades)


def summarize_swing(tdf: pd.DataFrame, capital: float) -> dict:
    if tdf.empty:
        return {"trades": 0}
    net = tdf["net_inr"].to_numpy(float)
    gross = tdf["gross_inr"].to_numpy(float)
    charges = tdf["charges_inr"].to_numpy(float)
    r = tdf["r_multiple"].to_numpy(float)
    wins, losses = net[net > 0], net[net <= 0]

    daily = tdf.groupby("exit_date")["net_inr"].sum()
    eq = capital + daily.cumsum()
    max_dd = float((eq.cummax() - eq).max())
    sharpe = float(daily.mean() / daily.std(ddof=1) * math.sqrt(252)) if len(daily) > 2 and daily.std(ddof=1) > 0 else 0.0

    dates = sorted(tdf["exit_date"].unique())
    cut = dates[int(len(dates) * 0.6)] if len(dates) >= 5 else dates[-1]
    h1 = tdf[tdf["exit_date"] < cut]
    h2 = tdf[tdf["exit_date"] >= cut]

    return {
        "trades": int(len(tdf)),
        "avg_days_held": round(float(tdf["days_held"].mean()), 2),
        "win_rate_pct": round(float((net > 0).mean() * 100), 1),
        "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else None,
        "expectancy_R": round(float(r.mean()), 3),
        "gross_pnl_inr": round(float(gross.sum()), 2),
        "total_charges_inr": round(float(charges.sum()), 2),
        "total_net_inr": round(float(net.sum()), 2),
        "roi_pct": round(float(net.sum() / capital * 100.0), 2),
        "max_drawdown_inr": round(max_dd, 2),
        "sharpe_annualised": round(sharpe, 2),
        "by_exit": {k: int(v) for k, v in tdf["reason"].value_counts().items()},
        "first_60pct_net": round(float(h1["net_inr"].sum()), 2) if not h1.empty else 0.0,
        "last_40pct_net": round(float(h2["net_inr"].sum()), 2) if not h2.empty else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="1-Year Daily NSE BTST & 3-Day Swing Backtest")
    ap.add_argument("--capital", type=float, default=150000.0)
    ap.add_argument("--slippage-pct", type=float, default=0.10)
    ap.add_argument("--intraday-net", type=float, default=-4788.37, help="Reference intraday net INR (55d)")
    ap.add_argument("--intraday-charges", type=float, default=5878.37, help="Reference intraday charges INR (55d)")
    ap.add_argument("--out", default="backtest_output")
    a = ap.parse_args()

    print(f"Downloading 1-year daily NSE data for {len(DEFAULT_SYMBOLS)} symbols + ^NSEI...")
    data = load_daily_nse(DEFAULT_SYMBOLS, period="1y")
    nifty_df = yf.Ticker("^NSEI").history(period="1y", interval="1d").dropna(subset=["Open", "High", "Low", "Close"])
    if isinstance(nifty_df.columns, pd.MultiIndex):
        nifty_df.columns = nifty_df.columns.get_level_values(0)

    btst_df = simulate_delivery_strategy(data, nifty_df, "BTST_1D", a.capital, a.slippage_pct)
    swing_df = simulate_delivery_strategy(data, nifty_df, "SWING_3D", a.capital, a.slippage_pct)

    btst_sum = summarize_swing(btst_df, a.capital)
    swing_sum = summarize_swing(swing_df, a.capital)

    os.makedirs(a.out, exist_ok=True)
    if not btst_df.empty:
        btst_df.to_csv(os.path.join(a.out, "btst_1d_trades.csv"), index=False)
    if not swing_df.empty:
        swing_df.to_csv(os.path.join(a.out, "swing_3d_trades.csv"), index=False)

    comparison = {
        "capital_inr": a.capital,
        "slippage_pct_per_side": a.slippage_pct,
        "intraday_55d_ref": {
            "total_net_inr": a.intraday_net,
            "total_charges_inr": a.intraday_charges,
        },
        "btst_1d_delivery": btst_sum,
        "swing_3d_delivery": swing_sum,
    }
    with open(os.path.join(a.out, "swing_vs_intraday.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print("\n=== BTST (1-DAY DELIVERY) ===")
    print(json.dumps(btst_sum, indent=2))
    print("\n=== SWING (3-DAY DELIVERY) ===")
    print(json.dumps(swing_sum, indent=2))


if __name__ == "__main__":
    main()
