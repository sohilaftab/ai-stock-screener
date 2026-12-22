import math
import pandas as pd
import streamlit as st
import yfinance as yf

DEFAULT_SWING_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
    "ITC", "LT", "AXISBANK", "KOTAKBANK", "SUNPHARMA", "MARUTI", "NTPC",
    "BAJFINANCE", "TITAN", "TATASTEEL", "HINDALCO", "M&M", "WIPRO",
    "TRENT", "DIXON", "HAL", "BEL", "CHOLAFIN", "PERSISTENT", "COFORGE",
    "BANKBARODA", "PNB", "PFC", "RECLTD", "DLF", "INDHOTEL", "POLYCAB",
]


def _compute_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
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


@st.cache_data(ttl=900, show_spinner=False)
def fetch_read_only_swing_candidates(symbols=None, period: str = "6mo", limit: int = 12) -> tuple[pd.DataFrame, bool]:
    """Read-only BTST (1D) & Swing (3D) candidate scan. Does not mutate any state."""
    syms = symbols or DEFAULT_SWING_SYMBOLS
    tickers = [f"{s}.NS" for s in syms]

    raw = yf.download(tickers, period=period, interval="1d", group_by="ticker", threads=True, progress=False)
    nifty_raw = yf.Ticker("^NSEI").history(period=period, interval="1d")
    if isinstance(nifty_raw.columns, pd.MultiIndex):
        nifty_raw.columns = nifty_raw.columns.get_level_values(0)
    nifty_raw = nifty_raw.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    if raw is None or raw.empty or nifty_raw.empty:
        return pd.DataFrame(), False

    nifty = _compute_daily_indicators(nifty_raw)
    nifty_trend_up = bool(float(nifty["Close"].iloc[-1]) > float(nifty["ema20"].iloc[-1]))
    multi = isinstance(raw.columns, pd.MultiIndex)

    rows = []
    for sym in syms:
        ns = f"{sym}.NS"
        try:
            df = raw[ns] if multi else raw
            df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
            if len(df) < 30:
                continue
            ind = _compute_daily_indicators(df)
            last = ind.iloc[-1]

            close = float(last["Close"])
            ema20 = float(last["ema20"])
            ema50 = float(last["ema50"])
            atr = float(last["atr14"] or close * 0.02)
            rsi = float(last["rsi14"] or 50.0)
            vol_ratio = float(last["Volume"]) / max(float(last["vol_avg20"] or 1.0), 1.0)
            ret_1d = float(last["ret_1d"] or 0.0)
            rng = max(float(last["High"]) - float(last["Low"]), 1e-6)
            clv = (close - float(last["Low"])) / rng
            high_20 = float(last["high_20"] or close * 1.05)

            if close < 80.0 or atr <= 0:
                continue

            btst_ok = nifty_trend_up and close > ema20 and clv >= 0.72 and 52.0 <= rsi <= 74.0 and vol_ratio >= 1.2
            pullback_ok = (float(last["Low"]) <= ema20 * 1.015) and (close >= ema20) and (close > ema50)
            breakout_ok = (close > high_20) and (vol_ratio >= 1.3)
            swing_ok = nifty_trend_up and (pullback_ok or breakout_ok) and 45.0 <= rsi <= 72.0

            if not (btst_ok or swing_ok):
                continue

            setup_type = "BTST + SWING" if (btst_ok and swing_ok) else ("BTST (1D)" if btst_ok else "SWING (3D)")
            risk_mult = 1.0 if btst_ok and not swing_ok else 1.35
            risk = max(atr * risk_mult, close * 0.015)
            sl = round(close - risk, 2)
            target = round(close + 2.0 * risk, 2)
            score = round(vol_ratio * (1.0 + max(0.0, ret_1d) / 5.0) + (0.4 if btst_ok and swing_ok else 0.0), 2)

            rows.append({
                "Symbol": sym,
                "Setup": setup_type,
                "Score": score,
                "Close (₹)": round(close, 2),
                "1D %": round(ret_1d, 2),
                "RVOL": round(vol_ratio, 2),
                "RSI14": round(rsi, 1),
                "Ref SL (₹)": sl,
                "Ref Target (₹)": target,
                "As Of": str(ind.index[-1].date()),
            })
        except Exception:
            continue

    if not rows:
        return pd.DataFrame(), nifty_trend_up

    out = pd.DataFrame(rows).sort_values("Score", ascending=False).head(limit).reset_index(drop=True)
    return out, nifty_trend_up