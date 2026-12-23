#!/usr/bin/env python3
"""
Standalone read-only NSE Pre-Open & Option Chain (OI / ΔOI / PCR) snapshot logger.
Built for collecting clean intraday research data for IFWT backtesting.
Does NOT import or modify trade_engine.py or any execution state.

Usage examples:
  python oi_snapshot_logger.py --preopen
  python oi_snapshot_logger.py --once --symbols NIFTY BANKNIFTY RELIANCE HDFCBANK
  python oi_snapshot_logger.py --loop --interval 300 --symbols NIFTY BANKNIFTY
  python oi_snapshot_logger.py --once --ignore-hours --debug
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: install requests via `pip install requests`")

IST = ZoneInfo("Asia/Kolkata")
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "backtest_output"
OI_CSV = OUT_DIR / "nse_intraday_oi.csv"
PREOPEN_CSV = OUT_DIR / "nse_preopen_snapshots.csv"

INDICES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}

HTML_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
}

JSON_HEADERS = {
    **HTML_HEADERS,
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/option-chain",
    "X-Requested-With": "XMLHttpRequest",
}

OI_FIELDS = [
    "timestamp_ist",
    "trade_date",
    "symbol",
    "instrument_type",
    "expiry",
    "spot",
    "atm_strike",
    "step_size",
    "total_ce_oi",
    "total_pe_oi",
    "pcr_oi",
    "total_ce_chg_oi",
    "total_pe_chg_oi",
    "pcr_chg_oi",
    "near_ce_chg_oi_sum",
    "near_pe_chg_oi_sum",
    "near_pcr_chg_oi",
    "atm_ce_oi",
    "atm_pe_oi",
    "atm_ce_chg_oi",
    "atm_pe_chg_oi",
    "atm_ce_oi_delta_prev",
    "atm_pe_oi_delta_prev",
    "atm_ce_ltp",
    "atm_pe_ltp",
    "atm_ce_iv",
    "atm_pe_iv",
    "max_ce_oi_strike",
    "max_ce_oi",
    "max_pe_oi_strike",
    "max_pe_oi",
    "top_ce_chg_strike",
    "top_pe_chg_strike",
    "writer_signal",
]

PREOPEN_FIELDS = [
    "timestamp_ist",
    "trade_date",
    "symbol",
    "last_price",
    "prev_close",
    "pct_change",
    "final_qty",
    "total_turnover",
    "buy_qty",
    "sell_qty",
    "imbalance_ratio",
]


def _now_ist() -> datetime:
    return datetime.now(IST)


def _is_market_hours(dt: datetime) -> bool:
    if dt.weekday() >= 5:
        return False
    mins = dt.hour * 60 + dt.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 30)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or val == "":
            return default
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _append_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _load_last_atm_oi(symbol: str, trade_date: str, expiry: str) -> tuple[int | None, int | None]:
    if not OI_CSV.exists():
        return None, None
    last_ce: int | None = None
    last_pe: int | None = None
    try:
        with OI_CSV.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if (
                    row.get("trade_date") == trade_date
                    and row.get("symbol") == symbol
                    and row.get("expiry") == expiry
                ):
                    last_ce = _safe_int(row.get("atm_ce_oi"))
                    last_pe = _safe_int(row.get("atm_pe_oi"))
    except Exception:
        return None, None
    return last_ce, last_pe


class NSESessionClient:
    def __init__(self, timeout: int = 12, debug: bool = False) -> None:
        self.timeout = timeout
        self.debug = debug
        self.session = requests.Session()
        self._warmed_at = 0.0

    def warmup(self, referer: str = "https://www.nseindia.com/option-chain") -> None:
        self.session.cookies.clear()
        self.session.get("https://www.nseindia.com/", headers=HTML_HEADERS, timeout=self.timeout)
        time.sleep(0.8)
        self.session.get(referer, headers={**HTML_HEADERS, "Referer": "https://www.nseindia.com/"}, timeout=self.timeout)
        time.sleep(0.8)
        self._warmed_at = time.time()

    def get_json(self, url: str, referer: str = "https://www.nseindia.com/option-chain") -> dict[str, Any]:
        if time.time() - self._warmed_at > 240:
            self.warmup(referer=referer)

        headers = {**JSON_HEADERS, "Referer": referer}
        for attempt in range(2):
            resp = self.session.get(url, headers=headers, timeout=self.timeout)
            if resp.status_code in (401, 403) and attempt == 0:
                if self.debug:
                    print(f"[debug] HTTP {resp.status_code} on {url}; refreshing cookies...")
                self.warmup(referer=referer)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"NSE request failed after retry: {url}")

    def fetch_nearest_expiry(self, symbol: str) -> str | None:
        encoded = quote(symbol.upper(), safe="")
        url = f"https://www.nseindia.com/api/option-chain-contract-info?symbol={encoded}"
        try:
            data = self.get_json(url)
        except Exception as exc:
            if self.debug:
                print(f"[debug] contract-info failed for {symbol}: {exc}")
            return None

        expiries = (
            data.get("expiryDates")
            or (data.get("payload") or {}).get("expiryDates")
            or (data.get("records") or {}).get("expiryDates")
            or []
        )
        return str(expiries[0]) if expiries else None

    def fetch_option_chain(self, symbol: str) -> tuple[dict[str, Any], str]:
        sym = symbol.upper()
        encoded = quote(sym, safe="")
        is_index = sym in INDICES
        otype = "Indices" if is_index else "Equity"
        expiry = self.fetch_nearest_expiry(sym)

        # Primary: NSE option-chain-v3 endpoint
        if expiry:
            v3_url = (
                f"https://www.nseindia.com/api/option-chain-v3"
                f"?type={otype}&symbol={encoded}&expiry={quote(expiry, safe='')}"
            )
            try:
                payload = self.get_json(v3_url)
                records = payload.get("records") or {}
                if records.get("data") or (payload.get("filtered") or {}).get("data"):
                    return payload, expiry
            except Exception as exc:
                if self.debug:
                    print(f"[debug] option-chain-v3 failed for {sym}: {exc}")

        # Fallback: legacy option-chain-indices / option-chain-equities
        legacy_path = "option-chain-indices" if is_index else "option-chain-equities"
        legacy_url = f"https://www.nseindia.com/api/{legacy_path}?symbol={encoded}"
        payload = self.get_json(legacy_url)
        records = payload.get("records") or {}
        if not expiry:
            exp_list = records.get("expiryDates") or []
            expiry = str(exp_list[0]) if exp_list else ""
        return payload, expiry

    def fetch_preopen_fo(self) -> dict[str, Any]:
        url = "https://www.nseindia.com/api/market-data-pre-open?key=FO"
        referer = "https://www.nseindia.com/market-data/pre-open-market-cm-and-emerge-market"
        return self.get_json(url, referer=referer)


def _extract_spot(payload: dict[str, Any], rows: list[dict[str, Any]]) -> float:
    records = payload.get("records") or {}
    spot = _safe_float(records.get("underlyingValue"))
    if spot > 0:
        return spot
    for item in rows:
        for leg in ("CE", "PE"):
            val = _safe_float((item.get(leg) or {}).get("underlyingValue"))
            if val > 0:
                return val
    return 0.0


def _infer_step_size(strikes: list[float]) -> float:
    if len(strikes) < 2:
        return 50.0
    diffs = [round(strikes[i + 1] - strikes[i], 2) for i in range(len(strikes) - 1) if strikes[i + 1] > strikes[i]]
    return min(diffs) if diffs else 50.0


def _summarize_option_chain(
    symbol: str,
    payload: dict[str, Any],
    expiry: str,
    now_dt: datetime,
) -> dict[str, Any]:
    sym = symbol.upper()
    records = payload.get("records") or {}
    raw_rows = records.get("data") or (payload.get("filtered") or {}).get("data") or []

    # Filter strictly to the target expiry if present
    rows = [r for r in raw_rows if not expiry or not r.get("expiryDate") or r.get("expiryDate") == expiry]
    if not rows:
        rows = raw_rows
    if not rows:
        raise ValueError(f"Empty option chain rows for {sym} (keys={list(payload.keys())})")

    spot = _extract_spot(payload, rows)
    strikes = sorted({_safe_float(r.get("strikePrice")) for r in rows if _safe_float(r.get("strikePrice")) > 0})
    if not strikes:
        raise ValueError(f"No valid strike prices found for {sym}")

    step_size = _infer_step_size(strikes)
    atm_strike = min(strikes, key=lambda s: abs(s - spot)) if spot > 0 else strikes[len(strikes) // 2]
    near_band = step_size * 2.0

    total_ce_oi = 0
    total_pe_oi = 0
    total_ce_chg = 0
    total_pe_chg = 0
    near_ce_chg = 0
    near_pe_chg = 0

    max_ce_oi = (-1, 0.0)
    max_pe_oi = (-1, 0.0)
    top_ce_chg = (-10**12, 0.0)
    top_pe_chg = (-10**12, 0.0)

    atm_ce: dict[str, Any] = {}
    atm_pe: dict[str, Any] = {}

    for r in rows:
        strike = _safe_float(r.get("strikePrice"))
        ce = r.get("CE") or {}
        pe = r.get("PE") or {}

        ce_oi = _safe_int(ce.get("openInterest"))
        pe_oi = _safe_int(pe.get("openInterest"))
        ce_chg = _safe_int(ce.get("changeinOpenInterest"))
        pe_chg = _safe_int(pe.get("changeinOpenInterest"))

        total_ce_oi += ce_oi
        total_pe_oi += pe_oi
        total_ce_chg += ce_chg
        total_pe_chg += pe_chg

        if abs(strike - atm_strike) <= near_band + 1e-6:
            near_ce_chg += ce_chg
            near_pe_chg += pe_chg

        if ce_oi > max_ce_oi[0]:
            max_ce_oi = (ce_oi, strike)
        if pe_oi > max_pe_oi[0]:
            max_pe_oi = (pe_oi, strike)
        if ce_chg > top_ce_chg[0]:
            top_ce_chg = (ce_chg, strike)
        if pe_chg > top_pe_chg[0]:
            top_pe_chg = (pe_chg, strike)

        if abs(strike - atm_strike) < 1e-6:
            atm_ce = ce
            atm_pe = pe

    atm_ce_oi = _safe_int(atm_ce.get("openInterest"))
    atm_pe_oi = _safe_int(atm_pe.get("openInterest"))
    atm_ce_chg = _safe_int(atm_ce.get("changeinOpenInterest"))
    atm_pe_chg = _safe_int(atm_pe.get("changeinOpenInterest"))

    trade_date = now_dt.strftime("%Y-%m-%d")
    prev_ce_oi, prev_pe_oi = _load_last_atm_oi(sym, trade_date, expiry)
    d_ce_prev = (atm_ce_oi - prev_ce_oi) if prev_ce_oi is not None else ""
    d_pe_prev = (atm_pe_oi - prev_pe_oi) if prev_pe_oi is not None else ""

    pcr_oi = round(total_pe_oi / total_ce_oi, 4) if total_ce_oi > 0 else 0.0
    pcr_chg_oi = round(total_pe_chg / total_ce_chg, 4) if total_ce_chg > 0 else 0.0
    near_pcr_chg = round(near_pe_chg / near_ce_chg, 4) if near_ce_chg > 0 else 0.0

    # Simple descriptive writer-flow tag for IFWT research (not a trade signal)
    if near_pcr_chg >= 1.25 and (isinstance(d_ce_prev, int) and d_ce_prev < 0):
        writer_signal = "BULLISH_CE_UNWIND"
    elif 0 < near_pcr_chg <= 0.75 and (isinstance(d_pe_prev, int) and d_pe_prev < 0):
        writer_signal = "BEARISH_PE_UNWIND"
    elif near_pcr_chg >= 1.15:
        writer_signal = "PUT_BUILDUP_BIAS"
    elif 0 < near_pcr_chg <= 0.85:
        writer_signal = "CALL_BUILDUP_BIAS"
    else:
        writer_signal = "NEUTRAL_CHOP"

    return {
        "timestamp_ist": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "trade_date": trade_date,
        "symbol": sym,
        "instrument_type": "INDEX" if sym in INDICES else "EQUITY",
        "expiry": expiry,
        "spot": round(spot, 2),
        "atm_strike": atm_strike,
        "step_size": step_size,
        "total_ce_oi": total_ce_oi,
        "total_pe_oi": total_pe_oi,
        "pcr_oi": pcr_oi,
        "total_ce_chg_oi": total_ce_chg,
        "total_pe_chg_oi": total_pe_chg,
        "pcr_chg_oi": pcr_chg_oi,
        "near_ce_chg_oi_sum": near_ce_chg,
        "near_pe_chg_oi_sum": near_pe_chg,
        "near_pcr_chg_oi": near_pcr_chg,
        "atm_ce_oi": atm_ce_oi,
        "atm_pe_oi": atm_pe_oi,
        "atm_ce_chg_oi": atm_ce_chg,
        "atm_pe_chg_oi": atm_pe_chg,
        "atm_ce_oi_delta_prev": d_ce_prev,
        "atm_pe_oi_delta_prev": d_pe_prev,
        "atm_ce_ltp": _safe_float(atm_ce.get("lastPrice")),
        "atm_pe_ltp": _safe_float(atm_pe.get("lastPrice")),
        "atm_ce_iv": _safe_float(atm_ce.get("impliedVolatility")),
        "atm_pe_iv": _safe_float(atm_pe.get("impliedVolatility")),
        "max_ce_oi_strike": max_ce_oi[1],
        "max_ce_oi": max_ce_oi[0] if max_ce_oi[0] >= 0 else 0,
        "max_pe_oi_strike": max_pe_oi[1],
        "max_pe_oi": max_pe_oi[0] if max_pe_oi[0] >= 0 else 0,
        "top_ce_chg_strike": top_ce_chg[1],
        "top_pe_chg_strike": top_pe_chg[0] and top_pe_chg[1],
        "writer_signal": writer_signal,
    }


def log_preopen(client: NSESessionClient, min_gap: float, max_gap: float, top_n: int, debug: bool) -> None:
    now_dt = _now_ist()
    payload = client.fetch_preopen_fo()
    items = payload.get("data") or []
    if debug:
        print(f"[debug] pre-open FO items received: {len(items)}")

    rows: list[dict[str, Any]] = []
    for entry in items:
        meta = entry.get("metadata") or {}
        sym = str(meta.get("symbol") or "").strip().upper()
        if not sym:
            continue
        p_chg = _safe_float(meta.get("pChange"))
        if not (min_gap <= abs(p_chg) <= max_gap):
            continue
        pre_det = (entry.get("detail") or {}).get("preOpenMarket") or {}
        buy_q = _safe_int(pre_det.get("totalBuyQuantity"))
        sell_q = _safe_int(pre_det.get("totalSellQuantity"))
        imb = round(buy_q / sell_q, 3) if sell_q > 0 else 0.0
        rows.append(
            {
                "timestamp_ist": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "trade_date": now_dt.strftime("%Y-%m-%d"),
                "symbol": sym,
                "last_price": _safe_float(meta.get("lastPrice") or meta.get("iep")),
                "prev_close": _safe_float(meta.get("previousClose")),
                "pct_change": round(p_chg, 2),
                "final_qty": _safe_int(meta.get("finalQuantity") or meta.get("totalTradedVolume")),
                "total_turnover": round(_safe_float(meta.get("totalTurnover")), 2),
                "buy_qty": buy_q,
                "sell_qty": sell_q,
                "imbalance_ratio": imb,
            }
        )

    rows.sort(key=lambda r: (abs(r["pct_change"]), r["total_turnover"]), reverse=True)
    selected = rows[:top_n]
    _append_csv_rows(PREOPEN_CSV, PREOPEN_FIELDS, selected)
    print(f"[{now_dt.strftime('%H:%M:%S IST')}] Logged {len(selected)} pre-open F&O candidates -> {PREOPEN_CSV}")
    for r in selected[:10]:
        print(
            f"  {r['symbol']:<12} gap={r['pct_change']:+5.2f}%  "
            f"LTP={r['last_price']:<9} buy/sell={r['imbalance_ratio']}"
        )


def log_oi_once(client: NSESessionClient, symbols: list[str], debug: bool) -> None:
    now_dt = _now_ist()
    rows: list[dict[str, Any]] = []
    for i, sym in enumerate(symbols):
        if i > 0:
            time.sleep(1.5)
        try:
            payload, expiry = client.fetch_option_chain(sym)
            if debug:
                recs = payload.get("records") or {}
                print(f"[debug] {sym} expiry={expiry} records_keys={list(recs.keys())} n_rows={len(recs.get('data') or [])}")
            snap = _summarize_option_chain(sym, payload, expiry, now_dt)
            rows.append(snap)
            print(
                f"[{now_dt.strftime('%H:%M:%S IST')}] {snap['symbol']:<10} exp={snap['expiry']} "
                f"spot={snap['spot']:<9} ATM={snap['atm_strike']} "
                f"PCR={snap['pcr_oi']:.2f} nearΔPCR={snap['near_pcr_chg_oi']:.2f} "
                f"CEwall={snap['max_ce_oi_strike']} PEwall={snap['max_pe_oi_strike']} "
                f"tag={snap['writer_signal']}"
            )
        except Exception as exc:
            print(f"[warn] Failed {sym}: {exc}")
            if debug and "payload" in locals():
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                dbg_file = OUT_DIR / f"_debug_{sym.lower()}.json"
                dbg_file.write_text(json.dumps(payload, indent=2)[:50000], encoding="utf-8")
                print(f"[debug] Saved truncated payload to {dbg_file}")
    _append_csv_rows(OI_CSV, OI_FIELDS, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only NSE Pre-Open & Option Chain OI Snapshot Logger")
    parser.add_argument("--preopen", action="store_true", help="Log F&O pre-open gap/imbalance candidates")
    parser.add_argument("--once", action="store_true", help="Capture one option-chain snapshot and exit")
    parser.add_argument("--loop", action="store_true", help="Continuously capture snapshots during NSE hours")
    parser.add_argument("--interval", type=int, default=300, help="Seconds between loop captures (default: 300)")
    parser.add_argument("--symbols", nargs="+", default=["NIFTY", "BANKNIFTY"], help="NSE F&O symbols to capture")
    parser.add_argument("--min-gap", type=float, default=0.5, help="Min abs pre-open gap pct (default: 0.5)")
    parser.add_argument("--max-gap", type=float, default=3.0, help="Max abs pre-open gap pct (default: 3.0)")
    parser.add_argument("--top-n", type=int, default=20, help="Top N pre-open movers to log (default: 20)")
    parser.add_argument("--ignore-hours", action="store_true", help="Allow captures outside 09:15-15:30 IST")
    parser.add_argument("--debug", action="store_true", help="Print endpoint debug details")
    args = parser.parse_args()

    if args.interval < 120:
        print("[warn] Enforcing minimum 120s interval to avoid rate limiting.")
        args.interval = 120

    client = NSESessionClient(debug=args.debug)

    if args.preopen:
        log_preopen(client, args.min_gap, args.max_gap, args.top_n, args.debug)
        if not (args.once or args.loop):
            return

    if args.once:
        if not args.ignore_hours and not _is_market_hours(_now_ist()):
            print("[info] Outside NSE market hours (09:15–15:30 IST). Pass --ignore-hours to capture EOD snapshot.")
            return
        log_oi_once(client, [s.upper() for s in args.symbols], args.debug)
        return

    if args.loop:
        print(f"Starting read-only OI logger for {args.symbols} every {args.interval}s (Ctrl+C to stop)...")
        try:
            while True:
                now_dt = _now_ist()
                if args.ignore_hours or _is_market_hours(now_dt):
                    log_oi_once(client, [s.upper() for s in args.symbols], args.debug)
                else:
                    print(f"[{now_dt.strftime('%H:%M:%S IST')}] Outside NSE session; sleeping {args.interval}s...")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped cleanly.")
        return

    parser.print_help()


if __name__ == "__main__":
    main()