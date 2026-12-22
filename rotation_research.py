from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from quant_gates import PromotionThresholds, evaluate_promotion_gate, nse_charges_by_segment

DEFAULT_ETF_UNIVERSE = [
    "NIFTYBEES",
    "BANKBEES",
    "JUNIORBEES",
    "ITBEES",
    "MON100",
    "GOLDBEES",
]

DEFAULT_LARGE_CAP_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
    "ITC", "LT", "AXISBANK", "KOTAKBANK", "SUNPHARMA", "MARUTI", "NTPC",
    "BAJFINANCE", "TITAN", "TATASTEEL", "HINDALCO", "M&M", "WIPRO",
]


def _normalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    out = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def load_daily_basket(symbols: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(tickers, period=period, interval="1d", group_by="ticker", threads=True, progress=False)
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    multi = isinstance(raw.columns, pd.MultiIndex)
    for sym in symbols:
        key = f"{sym}.NS"
        try:
            frame = raw[key] if multi else raw
            norm = _normalize_daily(frame)
            if len(norm) >= 80:
                out[sym] = norm
        except Exception:
            continue
    return out


def compute_cross_sectional_factors(close_panel: pd.DataFrame, vol_panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Multi-horizon momentum, volatility-adjusted trend, and volume persistence."""
    ret_5 = close_panel.pct_change(5)
    ret_20 = close_panel.pct_change(20)
    ret_60 = close_panel.pct_change(60)
    daily_ret = close_panel.pct_change()
    vol_20 = daily_ret.rolling(20, min_periods=10).std().replace(0, np.nan)

    mom_blend = 0.25 * ret_5 + 0.45 * ret_20 + 0.30 * ret_60
    risk_adj_mom = mom_blend / vol_20
    vol_persist = (vol_panel / vol_panel.rolling(20, min_periods=10).mean().replace(0, np.nan)).clip(0.2, 3.0)

    def zscore_row(df: pd.DataFrame) -> pd.DataFrame:
        mu = df.mean(axis=1)
        sd = df.std(axis=1).replace(0, np.nan)
        return df.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)

    composite = 0.55 * zscore_row(risk_adj_mom) + 0.30 * zscore_row(mom_blend) + 0.15 * zscore_row(np.log(vol_persist))
    return {
        "composite": composite,
        "ret_20": ret_20,
        "risk_adj_mom": risk_adj_mom,
        "vol_persist": vol_persist,
    }


def run_rotation_backtest(
    basket: dict[str, pd.DataFrame],
    segment: str = "etf",
    capital: float = 150000.0,
    rebalance_days: int = 10,
    top_k: int = 2,
    slippage_pct: float = 0.08,
    turnover_penalty_bps: float = 15.0,
    buffer_ranks: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    close_panel = pd.DataFrame({s: df["Close"] for s, df in basket.items()}).sort_index().ffill()
    open_panel = pd.DataFrame({s: df["Open"] for s, df in basket.items()}).sort_index().ffill()
    vol_panel = pd.DataFrame({s: df["Volume"].fillna(1.0) for s, df in basket.items()}).sort_index().ffill()

    factors = compute_cross_sectional_factors(close_panel, vol_panel)
    score_panel = factors["composite"]
    dates = list(close_panel.index)
    if len(dates) < 85:
        return pd.DataFrame(), pd.DataFrame(), {"error": "insufficient_history"}

    holdings: dict[str, dict[str, Any]] = {}
    trade_rows: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    slip = slippage_pct / 100.0

    for idx in range(65, len(dates) - 1):
        dt = dates[idx]
        next_dt = dates[idx + 1]

        # Rebalance on cadence with hysteresis buffer to suppress churn
        if (idx - 65) % rebalance_days == 0:
            row_scores = score_panel.loc[dt].dropna().sort_values(ascending=False)
            ranked = list(row_scores.index)
            keep_cutoff = top_k + buffer_ranks

            target_syms: list[str] = []
            for sym in holdings:
                if sym in ranked and ranked.index(sym) < keep_cutoff and float(row_scores[sym]) > -0.25:
                    target_syms.append(sym)
            for sym in ranked:
                if len(target_syms) >= top_k:
                    break
                if sym not in target_syms and float(row_scores[sym]) > 0.0:
                    target_syms.append(sym)

            # Exit dropped holdings at next open (no look-ahead)
            for sym in list(holdings.keys()):
                if sym not in target_syms:
                    pos = holdings.pop(sym)
                    raw_exit = float(open_panel.loc[next_dt, sym])
                    if math.isnan(raw_exit) or raw_exit <= 0:
                        continue
                    exit_px = raw_exit * (1.0 - slip)
                    gross = (exit_px - pos["entry"]) * pos["qty"]
                    charges = nse_charges_by_segment(segment, "BUY", pos["qty"], pos["entry"], exit_px)
                    net = gross - charges
                    trade_rows.append({
                        "entry_date": str(pos["entry_date"].date()),
                        "exit_date": str(next_dt.date()),
                        "symbol": sym,
                        "segment": segment,
                        "qty": pos["qty"],
                        "entry": round(pos["entry"], 2),
                        "exit": round(exit_px, 2),
                        "gross_inr": round(gross, 2),
                        "charges_inr": charges,
                        "net_inr": round(net, 2),
                        "r_multiple": round(net / max(pos["entry"] * pos["qty"] * 0.04, 1.0), 3),
                    })

            # Mark-to-market remaining cash + holdings
            mtm_holdings = sum(
                pos["qty"] * float(close_panel.loc[dt, s])
                for s, pos in holdings.items()
                if not math.isnan(close_panel.loc[dt, s])
            )
            realized_net = sum(t["net_inr"] for t in trade_rows)
            total_equity = max(capital + realized_net + (mtm_holdings - sum(p["entry"] * p["qty"] for p in holdings.values())), 1000.0)

            open_slots = max(0, top_k - len(holdings))
            if open_slots > 0:
                slot_budget = (total_equity * 0.92) / top_k
                added = 0
                for sym in target_syms:
                    if sym in holdings or added >= open_slots:
                        continue
                    raw_entry = float(open_panel.loc[next_dt, sym])
                    if math.isnan(raw_entry) or raw_entry <= 0:
                        continue
                    entry_px = raw_entry * (1.0 + slip)
                    qty = int(slot_budget // entry_px)
                    if qty <= 0:
                        continue
                    holdings[sym] = {"entry": entry_px, "qty": qty, "entry_date": next_dt}
                    added += 1

        mtm_val = sum(
            pos["qty"] * float(close_panel.loc[dt, s])
            for s, pos in holdings.items()
            if not math.isnan(close_panel.loc[dt, s])
        )
        cost_basis = sum(pos["entry"] * pos["qty"] for pos in holdings.values())
        realized_net = sum(t["net_inr"] for t in trade_rows)
        eq = capital + realized_net + (mtm_val - cost_basis)
        equity_curve.append({"date": str(dt.date()), "equity_inr": round(eq, 2), "positions": len(holdings)})

    trades_df = pd.DataFrame(trade_rows)
    eq_df = pd.DataFrame(equity_curve)
    gate = evaluate_promotion_gate(trades_df)

    # Turnover-penalized Qlib-style score: net ROI per unit drawdown minus turnover tax drag
    total_turnover = float(((trades_df["entry"] * trades_df["qty"]) + (trades_df["exit"] * trades_df["qty"])).sum()) if not trades_df.empty else 0.0
    turnover_ratio = total_turnover / max(capital, 1.0)
    max_dd = float((eq_df["equity_inr"].cummax() - eq_df["equity_inr"]).max()) if not eq_df.empty else 0.0
    net_total = float(trades_df["net_inr"].sum()) if not trades_df.empty else 0.0
    penalty_inr = total_turnover * (turnover_penalty_bps / 10000.0)
    penalized_score = (net_total - penalty_inr) / max(max_dd, capital * 0.05)

    # Latest cross-sectional candidates for read-only UI
    latest_dt = dates[-1]
    latest_scores = score_panel.loc[latest_dt].dropna().sort_values(ascending=False)
    candidates = []
    for rank_i, (sym, sc) in enumerate(latest_scores.items(), start=1):
        px = float(close_panel.loc[latest_dt, sym])
        r20 = float(factors["ret_20"].loc[latest_dt, sym] or 0.0) * 100.0
        vp = float(factors["vol_persist"].loc[latest_dt, sym] or 1.0)
        candidates.append({
            "Symbol": sym,
            "Segment": segment.upper(),
            "Rank": rank_i,
            "FactorScore": round(float(sc), 2),
            "20D %": round(r20, 2),
            "VolPersist": round(vp, 2),
            "Close (₹)": round(px, 2),
            "HeldNow": sym in holdings,
            "As Of": str(latest_dt.date()),
        })

    metrics = {
        "segment": segment,
        "rebalance_days": rebalance_days,
        "top_k": top_k,
        "turnover_ratio": round(turnover_ratio, 2),
        "total_charges_inr": round(float(trades_df["charges_inr"].sum()), 2) if not trades_df.empty else 0.0,
        "total_net_inr": round(net_total, 2),
        "max_drawdown_inr": round(max_dd, 2),
        "turnover_penalized_score": round(float(penalized_score), 3),
        "promotion_gate": gate,
        "latest_candidates": candidates[:8],
    }
    return trades_df, eq_df, metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="NSE Cross-Sectional Factor Rotation Research")
    ap.add_argument("--period", default="2y")
    ap.add_argument("--capital", type=float, default=150000.0)
    ap.add_argument("--rebalance-days", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--out", default="backtest_output")
    args = ap.parse_args()

    etf_data = load_daily_basket(DEFAULT_ETF_UNIVERSE, period=args.period)
    eq_data = load_daily_basket(DEFAULT_LARGE_CAP_UNIVERSE, period=args.period)

    etf_trades, etf_eq, etf_metrics = run_rotation_backtest(
        etf_data, segment="etf", capital=args.capital, rebalance_days=args.rebalance_days, top_k=args.top_k
    )
    eq_trades, eq_eq, eq_metrics = run_rotation_backtest(
        eq_data, segment="delivery", capital=args.capital, rebalance_days=args.rebalance_days, top_k=args.top_k
    )

    winner = etf_metrics if etf_metrics.get("turnover_penalized_score", -999) >= eq_metrics.get("turnover_penalized_score", -999) else eq_metrics

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not etf_trades.empty:
        etf_trades.to_csv(out_dir / "rotation_etf_trades.csv", index=False)
    if not eq_trades.empty:
        eq_trades.to_csv(out_dir / "rotation_delivery_trades.csv", index=False)

    report = {
        "etf_rotation": etf_metrics,
        "large_cap_delivery_rotation": eq_metrics,
        "promotion_gate": winner.get("promotion_gate", {"approved": False}),
    }
    (out_dir / "rotation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
    