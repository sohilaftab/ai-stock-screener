from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PromotionThresholds:
    min_profit_factor: float = 1.15
    min_trades: int = 25
    min_prob_positive: float = 0.60
    require_both_halves_positive: bool = True


def nse_charges_by_segment(
    segment: str,
    side: str,
    qty: int,
    entry_price: float,
    exit_price: float,
    dp_per_exit: float = 15.34,
) -> float:
    """Shared NSE cost model for intraday equity, delivery equity, and ETF units."""
    qty = max(1, int(qty))
    buy_val = (entry_price * qty) if side == "BUY" else (exit_price * qty)
    sell_val = (exit_price * qty) if side == "BUY" else (entry_price * qty)
    turnover = buy_val + sell_val

    seg = segment.lower().strip()
    if seg == "intraday":
        stt = round(0.00025 * sell_val)  # 0.025% sell-side STT
        stamp = round(0.00003 * buy_val)
        dp = 0.0
    elif seg == "etf":
        stt = round(0.00001 * sell_val)  # 0.001% sell-side STT, nil buy STT
        stamp = 0.0
        dp = 0.0
    else:
        stt = round(0.001 * buy_val) + round(0.001 * sell_val)  # 0.1% buy + sell STT
        stamp = round(0.00015 * buy_val)
        dp = dp_per_exit

    brokerage = min(20.0, 0.0003 * buy_val) + min(20.0, 0.0003 * sell_val)
    nse_txn = 0.0000307 * turnover
    sebi_fee = 0.000001 * turnover
    gst = 0.18 * (brokerage + nse_txn + sebi_fee)
    return round(stt + stamp + brokerage + nse_txn + sebi_fee + gst + dp, 2)


def evaluate_promotion_gate(
    trades_df: pd.DataFrame,
    thresholds: PromotionThresholds = PromotionThresholds(),
    seed: int = 11,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Cost-aware promotion gate inspired by event-driven OOS validation."""
    if trades_df is None or trades_df.empty:
        return {"approved": False, "reason": "no_trades", "trades": 0}

    net = trades_df["net_inr"].to_numpy(dtype=float)
    r = trades_df["r_multiple"].to_numpy(dtype=float) if "r_multiple" in trades_df.columns else net / max(float(np.mean(np.abs(net)) or 1.0), 1.0)
    wins = net[net > 0]
    losses = net[net <= 0]

    profit_factor = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (99.0 if wins.sum() > 0 else 0.0)
    rng = np.random.default_rng(seed)
    boots = rng.choice(r, size=(n_boot, len(r)), replace=True).mean(axis=1)
    prob_pos = float((boots > 0).mean())
    ci_lo, ci_hi = [float(x) for x in np.percentile(boots, [2.5, 97.5])]

    date_col = "exit_date" if "exit_date" in trades_df.columns else "date"
    dates = sorted(trades_df[date_col].astype(str).unique())
    cut = dates[int(len(dates) * 0.6)] if len(dates) >= 5 else (dates[-1] if dates else "")
    h1_net = float(trades_df[trades_df[date_col].astype(str) < cut]["net_inr"].sum()) if cut else 0.0
    h2_net = float(trades_df[trades_df[date_col].astype(str) >= cut]["net_inr"].sum()) if cut else 0.0

    checks = {
        "min_trades": int(len(trades_df)) >= thresholds.min_trades,
        "profit_factor": profit_factor >= thresholds.min_profit_factor,
        "prob_positive": prob_pos >= thresholds.min_prob_positive,
        "both_halves_positive": (not thresholds.require_both_halves_positive) or (h1_net > 0 and h2_net > 0),
    }

    return {
        "approved": all(checks.values()),
        "checks": checks,
        "trades": int(len(trades_df)),
        "profit_factor": round(profit_factor, 2),
        "expectancy_inr": round(float(net.mean()), 2),
        "expectancy_R": round(float(r.mean()), 3),
        "expectancy_R_95ci": [round(ci_lo, 3), round(ci_hi, 3)],
        "prob_expectancy_positive": round(prob_pos, 3),
        "first_60pct_net": round(h1_net, 2),
        "last_40pct_net": round(h2_net, 2),
    }


def live_execution_gate_status(
    report_path: str = "backtest_output/rotation_report.json",
    portfolio_path: str = "portfolio_state.json",
) -> dict[str, Any]:
    """Read-only execution gate & reconciliation check before enabling live orders."""
    gate = {"live_allowed": False, "reason": "missing_promotion_report", "reconciliation_ok": True}
    rp = Path(report_path)
    if rp.exists():
        try:
            payload = json.loads(rp.read_text(encoding="utf-8"))
            promo = payload.get("promotion_gate", {})
            if promo.get("approved") is True:
                gate["live_allowed"] = True
                gate["reason"] = "passed_oos_promotion_gate"
            else:
                gate["reason"] = "failed_oos_promotion_gate"
            gate["gate_details"] = promo
        except Exception as exc:
            gate["reason"] = f"invalid_report:{exc}"

    pp = Path(portfolio_path)
    if pp.exists():
        try:
            state = json.loads(pp.read_text(encoding="utf-8"))
            if isinstance(state, dict) and state.get("reconciliation_lock") is True:
                gate["live_allowed"] = False
                gate["reconciliation_ok"] = False
                gate["reason"] = "reconciliation_lock_active"
        except Exception:
            pass
    return gate