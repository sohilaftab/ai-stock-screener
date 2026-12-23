import base64
import json
import os
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

from audit_dashboard_panel import render_audit_tab
from quant_gates import live_execution_gate_status
from swing_candidates import fetch_read_only_swing_candidates
from trade_engine import AdaptiveTradeEngine

# ==============================================================================
# PAGE CONFIGURATION & CALM ENTERPRISE THEME
# ==============================================================================
st.set_page_config(
    page_title="PulseAI — Calm NSE Research Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

IST = ZoneInfo("Asia/Kolkata")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = "sohilaftab/ai-stock-screener"

ENTERPRISE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #0B111B;
    --bg-surface: #121B2A;
    --bg-elevated: #172234;
    --border-subtle: rgba(148, 163, 184, 0.14);
    --border-strong: rgba(148, 163, 184, 0.28);
    --text-primary: #E6EDF5;
    --text-secondary: #8FA1B8;
    --accent-teal: #2DD4BF;
    --accent-sky: #60A5FA;
    --accent-rose: #F87171;
    --accent-amber: #FBBF24;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg-canvas);
    color: var(--text-primary);
}

.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(45, 212, 191, 0.05), transparent 36%),
        radial-gradient(circle at 88% 0%, rgba(96, 165, 250, 0.06), transparent 40%),
        var(--bg-canvas);
}

.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 2.75rem !important;
    max-width: 1520px !important;
}

.mono, code, pre {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
    font-variant-numeric: tabular-nums;
}

/* Header & Posture Bar */
.pulse-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.15rem 1.4rem;
    background: linear-gradient(180deg, rgba(18, 27, 42, 0.96) 0%, rgba(13, 20, 32, 0.96) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    margin-bottom: 0.7rem;
}

.pulse-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}

.pulse-logo {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(45, 212, 191, 0.22), rgba(96, 165, 250, 0.25));
    border: 1px solid rgba(45, 212, 191, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
}

.pulse-title {
    font-size: 1.18rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin: 0;
}

.pulse-subtitle {
    font-size: 0.8rem;
    color: var(--text-secondary);
    margin: 0.15rem 0 0 0;
}

.pill-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    border: 1px solid var(--border-strong);
    background: rgba(23, 34, 52, 0.85);
    color: #DCE6F2;
}

.pill-live {
    border-color: rgba(45, 212, 191, 0.35);
    background: rgba(45, 212, 191, 0.12);
    color: #5EEAD4;
}

.pill-closed {
    border-color: rgba(148, 163, 184, 0.22);
    background: rgba(148, 163, 184, 0.08);
    color: #B6C3D4;
}

.pill-guard {
    border-color: rgba(251, 191, 36, 0.32);
    background: rgba(251, 191, 36, 0.11);
    color: #FCD34D;
}

/* Macro Strip */
.macro-tape {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem 1.5rem;
    padding: 0.72rem 1.2rem;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    margin-bottom: 1.05rem;
    font-size: 0.8rem;
}

.macro-item {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
}

.macro-label {
    color: var(--text-secondary);
    font-weight: 600;
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.macro-val {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: #F1F5F9;
}

/* KPI Ribbon */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.25rem;
}

.kpi-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.kpi-card:hover {
    border-color: var(--border-strong);
    transform: translateY(-1px);
}

.kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
    margin-bottom: 0.45rem;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.38rem;
    font-weight: 600;
    color: #F8FAFC;
    line-height: 1.2;
}

.kpi-sub {
    font-size: 0.75rem;
    color: var(--text-secondary);
    margin-top: 0.4rem;
    font-family: 'JetBrains Mono', monospace;
}

.pos-text { color: #5EEAD4 !important; }
.neg-text { color: #FCA5A5 !important; }
.warn-text { color: #FCD34D !important; }
.sky-text { color: #93C5FD !important; }

/* Filter Summary */
.filter-summary-box {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.9rem 1.2rem;
    margin: 0.7rem 0 1.05rem 0;
}

.filter-summary-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 0.85rem;
}

.filter-summary-item .fs-label {
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
    font-weight: 600;
}

.filter-summary-item .fs-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 600;
    color: #F8FAFC;
    margin-top: 0.2rem;
}

/* Trade Cards */
.trade-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.8rem;
}

.trade-card-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 0.8rem;
}

.trade-metrics-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
    gap: 0.7rem;
    font-size: 0.8rem;
}

.tm-label {
    font-size: 0.68rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.tm-val {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: #E6EDF5;
    margin-top: 0.18rem;
}

.trade-note {
    margin-top: 0.8rem;
    padding: 0.65rem 0.85rem;
    background: rgba(11, 17, 27, 0.72);
    border-left: 3px solid rgba(96, 165, 250, 0.65);
    border-radius: 8px;
    font-size: 0.78rem;
    color: #C7D4E4;
    line-height: 1.45;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    background-color: var(--bg-surface);
    padding: 0.38rem;
    border-radius: 14px;
    border: 1px solid var(--border-subtle);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.5rem 0.95rem;
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--text-secondary);
}

.stTabs [aria-selected="true"] {
    background-color: var(--bg-elevated) !important;
    color: #F8FAFC !important;
    border: 1px solid var(--border-strong);
}

section[data-testid="stSidebar"] {
    background-color: #0D1420;
    border-right: 1px solid var(--border-subtle);
}
</style>
"""

st.markdown(ENTERPRISE_CSS, unsafe_allow_html=True)


# ==============================================================================
# GITHUB & STATE HELPERS (SINGLE-WRITER SAFE)
# ==============================================================================
def _get_repo_slug() -> str:
    try:
        if "GITHUB_REPO" in st.secrets:
            val = str(st.secrets["GITHUB_REPO"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv("GITHUB_REPO", DEFAULT_REPO).strip() or DEFAULT_REPO


def _read_local_json(filename: str):
    path = BASE_DIR / filename
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _read_github_raw_json(filename: str):
    repo = _get_repo_slug()
    url = f"https://raw.githubusercontent.com/{repo}/main/{filename}?t={int(time.time())}"
    req = urllib.request.Request(url, headers={"User-Agent": "PulseAI-App"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def _load_state_json(filename: str, default, prefer_remote: bool = True):
    if prefer_remote:
        remote = _read_github_raw_json(filename)
        if remote is not None:
            return remote
        local = _read_local_json(filename)
        if local is not None:
            return local
    else:
        local = _read_local_json(filename)
        if local is not None:
            return local
        remote = _read_github_raw_json(filename)
        if remote is not None:
            return remote
    return default


def refresh_engine_from_disk(
    eng: AdaptiveTradeEngine, prefer_remote: bool = True
) -> AdaptiveTradeEngine:
    eng.ledger = _load_state_json("trade_history.json", eng.ledger, prefer_remote=prefer_remote)
    eng.portfolio = _load_state_json(
        "portfolio_state.json", eng.portfolio, prefer_remote=prefer_remote
    )
    eng.weights = _load_state_json("model_weights.json", eng.weights, prefer_remote=prefer_remote)
    eng.shadow_ledger = _load_state_json(
        "shadow_ledger.json", eng.shadow_ledger, prefer_remote=prefer_remote
    )
    eng.sector_cache = _load_state_json(
        "sector_cache.json", eng.sector_cache, prefer_remote=prefer_remote
    )
    if isinstance(eng.portfolio, dict) and hasattr(eng, "_recalculate_cash"):
        eng._recalculate_cash(eng.portfolio)
    return eng


def persist_portfolio_to_github(portfolio_dict: dict) -> bool:
    token = None
    try:
        if "GITHUB_TOKEN" in st.secrets:
            token = str(st.secrets["GITHUB_TOKEN"]).strip()
    except Exception:
        pass
    if not token:
        token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        return False

    repo = _get_repo_slug()
    api_url = f"https://api.github.com/repos/{repo}/contents/portfolio_state.json"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "PulseAI-App",
    }

    sha = None
    try:
        get_req = urllib.request.Request(f"{api_url}?ref=main", headers=headers)
        with urllib.request.urlopen(get_req, timeout=8) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            sha = meta.get("sha")
    except Exception:
        return False

    payload = {
        "message": "chore(user): manual capital deposit via PulseAI app",
        "content": base64.b64encode(
            json.dumps(portfolio_dict, indent=2).encode("utf-8")
        ).decode("utf-8"),
        "branch": "main",
    }
    if sha:
        payload["sha"] = sha

    try:
        put_req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={**headers, "Content-Type": "application/json"},
            method="PUT",
        )
        with urllib.request.urlopen(put_req, timeout=10) as resp:
            return resp.status in (200, 201)
    except Exception:
        return False


# ==============================================================================
# FORMATTING & SIGNAL TRANSLATION HELPERS
# ==============================================================================
def get_regime_style(regime_name: str):
    reg = str(regime_name or "SIDEWAYS_CHOP").upper()
    if reg == "BULL_TREND":
        return ("🟢", "BULL TREND", "rgba(45,212,191,0.12)", "#5EEAD4", "rgba(45,212,191,0.32)")
    if reg in ("BEAR_TREND", "HIGH_VOLATILITY_PANIC"):
        label = "PANIC / HIGH VOL" if "PANIC" in reg else "BEAR TREND"
        return ("🔴", label, "rgba(248,113,113,0.12)", "#FCA5A5", "rgba(248,113,113,0.32)")
    if reg == "SIDEWAYS_CHOP":
        return ("🟡", "SIDEWAYS CHOP", "rgba(251,191,36,0.12)", "#FCD34D", "rgba(251,191,36,0.32)")
    return ("⚪", reg, "rgba(148,163,184,0.12)", "#CBD5E1", "rgba(148,163,184,0.28)")


def humanize_signal(orb_sig: str, mtf_trend: str) -> str:
    orb_map = {
        "ORB_BREAKOUT_LONG": "Opening Range Breakout (Long)",
        "BREAKOUT_UP": "Opening Range Breakout (Long)",
        "ORB_BREAKDOWN_SHORT": "Opening Range Breakdown (Short)",
        "BREAKDOWN_DOWN": "Opening Range Breakdown (Short)",
        "INSIDE_RANGE": "Inside Opening Range",
    }
    mtf_map = {
        "BULLISH": "15m Trend Bullish",
        "BEARISH": "15m Trend Bearish",
        "NEUTRAL": "15m Trend Neutral",
    }
    o_txt = orb_map.get(str(orb_sig or "").upper(), str(orb_sig or "N/A"))
    m_txt = mtf_map.get(str(mtf_trend or "").upper(), str(mtf_trend or "N/A"))
    return f"{o_txt} · {m_txt}"


def humanize_arm(arm_name: str) -> str:
    mapping = {
        "ORB_MOMENTUM": "Opening Range Momentum",
        "VWAP_PULLBACK": "VWAP Pullback Continuation",
        "PREMARKET_GAP": "Pre-Market Gap & Go",
        "DISTRIBUTION_SHORT": "Intraday Distribution Short",
        "SECTOR_ALPHA": "Sector Relative Alpha",
    }
    return mapping.get(str(arm_name or "").upper(), str(arm_name or "Standard"))


def humanize_archetype(arch_name: str) -> str:
    mapping = {
        "LARGE_CAP_LIQUID": "Large-Cap Liquid F&O",
        "HIGH_BETA_MOMENTUM": "High-Beta Momentum",
        "DEFENSIVE_QUALITY": "Defensive Quality",
        "RATE_SENSITIVE": "Rate-Sensitive Banking/NBFC",
    }
    return mapping.get(str(arch_name or "").upper(), str(arch_name or "General"))


def _extract_trade_date(trade: dict) -> date | None:
    for key in ("date", "entry_date", "entry_time", "timestamp"):
        raw = trade.get(key)
        if not raw:
            continue
        s = str(raw).strip()[:10]
        try:
            return datetime.strptime(s, "%Y-%m-%d").date()
        except Exception:
            continue
    return None


def _normalize_date_range(picker_value) -> tuple[date | None, date | None]:
    if isinstance(picker_value, (tuple, list)):
        if len(picker_value) == 2:
            return picker_value[0], picker_value[1]
        if len(picker_value) == 1:
            return picker_value[0], picker_value[0]
        return None, None
    if isinstance(picker_value, date):
        return picker_value, picker_value
    return None, None


def _fmt_inr(val: float, signed: bool = False) -> str:
    num = float(val or 0.0)
    if signed:
        sign = "+" if num > 0 else ("-" if num < 0 else "")
        return f"{sign}₹{abs(num):,.2f}"
    return f"₹{num:,.2f}"


def _read_ci_gate_snapshot() -> dict | None:
    ci_status_path = BASE_DIR / "backtest_output" / "ci_gate_status.json"
    if not ci_status_path.exists():
        return None
    try:
        return json.loads(ci_status_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_rotation_gate_snapshot() -> dict:
    report_path = BASE_DIR / "backtest_output" / "rotation_report.json"
    if not report_path.exists():
        return {}
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ==============================================================================
# SESSION STATE & SIDEBAR CONTROLS
# ==============================================================================
if "pulse_engine" not in st.session_state:
    st.session_state.pulse_engine = AdaptiveTradeEngine()

with st.sidebar:
    st.markdown("### ⚙️ Terminal Controls")
    auto_sync = st.toggle("Live Auto-Sync (30s)", value=True, key="auto_live_sync")
    show_jargon = st.toggle("Show Technical Quant Codes", value=False, key="show_quant_jargon")
    view_mode = st.radio(
        "Trade Display Style",
        ["Calm Cards", "Compact Table"],
        index=0,
        key="view_mode",
    )
    if st.button("Refresh Data Now", icon=":material/refresh:", use_container_width=True):
        st.rerun()

    st.divider()
    st.markdown("### 💳 Capital Wallet")
    with st.form("manual_deposit_form", clear_on_submit=True):
        deposit_amt = st.number_input(
            "Amount (₹)", min_value=1000, max_value=10000000, value=25000, step=5000
        )
        deposit_note = st.text_input("Note (Optional)", placeholder="e.g., Added trading capital")
        submitted = st.form_submit_button("Deposit Into Wallet", use_container_width=True)
        if submitted:
            eng_tmp = refresh_engine_from_disk(st.session_state.pulse_engine, prefer_remote=True)
            updated_port = eng_tmp.add_manual_funds(
                deposit_amt,
                note=deposit_note or "Manual deposit via PulseAI App",
                notify_telegram=True,
            )
            ok = persist_portfolio_to_github(updated_port)
            if ok:
                st.success(f"Deposited ₹{deposit_amt:,.0f} and synced to GitHub.")
            else:
                st.warning(
                    f"Deposited ₹{deposit_amt:,.0f} locally (set GITHUB_TOKEN to auto-commit to main)."
                )
            st.rerun()


# ==============================================================================
# MAIN LIVE DASHBOARD FRAGMENT
# ==============================================================================
def _render_dashboard_body():
    engine = refresh_engine_from_disk(st.session_state.pulse_engine, prefer_remote=True)
    metrics = engine.get_performance_metrics() or {}
    portfolio = engine.portfolio if isinstance(engine.portfolio, dict) else {}
    weights = engine.weights if isinstance(engine.weights, dict) else {}
    trades = engine.ledger if isinstance(engine.ledger, list) else []
    shadows = engine.shadow_ledger if isinstance(engine.shadow_ledger, list) else []

    now_ist_dt = datetime.now(IST)
    today_ist_date = now_ist_dt.date()
    now_ist_str = now_ist_dt.strftime("%d %b %Y • %I:%M %p IST")
    mins_now = now_ist_dt.hour * 60 + now_ist_dt.minute
    market_open_now = (now_ist_dt.weekday() < 5) and (
        (9 * 60 + 15) <= mins_now <= (15 * 60 + 30)
    )

    regime_info = weights.get("last_market_regime", {}) or {}
    regime_name = regime_info.get("regime", "SIDEWAYS_CHOP")
    reg_emoji, reg_label, reg_bg, reg_hex, reg_border = get_regime_style(regime_name)
    nifty_ltp = float(regime_info.get("nifty_ltp", 0.0) or 0.0)
    nifty_chg = float(regime_info.get("nifty_chg_pct", 0.0) or 0.0)
    vix_ltp = float(regime_info.get("vix_ltp", 0.0) or 0.0)
    fii_net = float(regime_info.get("fii_net_cr", 0.0) or 0.0)
    size_mult = float(regime_info.get("size_multiplier", 1.0) or 1.0)
    macro_summary = (regime_info.get("global_macro") or {}).get("summary", "Macro feed synced")
    expiry_note = (regime_info.get("expiry_status") or {}).get("note", "Normal Session")

    ci_data = _read_ci_gate_snapshot()
    ci_decision = str((ci_data or {}).get("decision", "PAPER_RESEARCH_ONLY"))
    ci_gate = (ci_data or {}).get("execution_gate", {}) or {}
    ci_reason = str(ci_gate.get("reason", "pending_gate"))
    ci_news = (ci_data or {}).get("news_check") or {}
    if isinstance(ci_news, dict) and ci_news.get("ok") is False:
        ci_news_label = "OFFLINE"
    elif isinstance(ci_news, dict):
        ci_news_label = f"{len(ci_news.get('risk_hits', []))} FLAGS"
    else:
        ci_news_label = "N/A"

    mkt_pill_cls = "pill-live" if market_open_now else "pill-closed"
    mkt_pill_txt = "NSE LIVE SESSION" if market_open_now else "NSE CLOSED / POST-MKT"
    st.markdown(
        f"""
        <div class="pulse-header">
            <div class="pulse-brand">
                <div class="pulse-logo">⚡</div>
                <div>
                    <h1 class="pulse-title">PulseAI — Calm NSE Research Terminal</h1>
                    <p class="pulse-subtitle">{now_ist_str} · Read-Only Execution Guard Active</p>
                </div>
            </div>
            <div style="display:flex; flex-wrap:wrap; gap:0.5rem; align-items:center;">
                <span class="pill-badge {mkt_pill_cls}">● {mkt_pill_txt}</span>
                <span class="pill-badge" style="background:{reg_bg}; color:{reg_hex}; border-color:{reg_border};">
                    {reg_emoji} {reg_label} ({size_mult:.2f}x)
                </span>
                <span class="pill-badge pill-guard">🛡️ {ci_decision}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nifty_cls = "pos-text" if nifty_chg >= 0 else "neg-text"
    fii_cls = "pos-text" if fii_net >= 0 else "neg-text"
    st.markdown(
        f"""
        <div class="macro-tape">
            <div style="display:flex; flex-wrap:wrap; gap:1.3rem; align-items:center;">
                <span class="macro-item">
                    <span class="macro-label">Nifty 50</span>
                    <span class="macro-val">{nifty_ltp:,.2f}</span>
                    <span class="macro-val {nifty_cls}">({nifty_chg:+.2f}%)</span>
                </span>
                <span class="macro-item">
                    <span class="macro-label">India VIX</span>
                    <span class="macro-val">{vix_ltp:.2f}</span>
                </span>
                <span class="macro-item">
                    <span class="macro-label">FII Net</span>
                    <span class="macro-val {fii_cls}">₹{fii_net:+,.0f} Cr</span>
                </span>
                <span class="macro-item">
                    <span class="macro-label">Expiry</span>
                    <span class="macro-val">{expiry_note}</span>
                </span>
                <span class="macro-item">
                    <span class="macro-label">News Feed</span>
                    <span class="macro-val">{ci_news_label}</span>
                </span>
            </div>
            <div style="color:#8FA1B8; font-size:0.75rem;">{macro_summary}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    current_equity = float(metrics.get("current_equity", 0.0) or 0.0)
    total_pnl_inr = float(metrics.get("total_pnl_inr", 0.0) or 0.0)
    total_pnl_pct = float(metrics.get("total_pnl_pct", 0.0) or 0.0)
    unrealized_inr = float(metrics.get("unrealized_pnl_inr", 0.0) or 0.0)
    win_rate = float(metrics.get("win_rate", 0.0) or 0.0)
    avail_cash = float(metrics.get("available_cash", 0.0) or 0.0)
    alloc_cap = float(metrics.get("allocated_capital", 0.0) or 0.0)
    taxes_paid = float(
        metrics.get("total_taxes_paid", portfolio.get("total_taxes_paid", 0.0)) or 0.0
    )
    gen_num = weights.get("generation", 1)
    shadow_learned = int(
        metrics.get("shadow_samples_learned", weights.get("shadow_samples_learned", 0)) or 0
    )

    pnl_cls = "pos-text" if total_pnl_inr >= 0 else "neg-text"
    unr_cls = "pos-text" if unrealized_inr >= 0 else "neg-text"

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total Equity</div>
                <div class="kpi-value">{_fmt_inr(current_equity)}</div>
                <div class="kpi-sub">Cash: {_fmt_inr(avail_cash)}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Net Realized P&amp;L</div>
                <div class="kpi-value {pnl_cls}">{_fmt_inr(total_pnl_inr, signed=True)}</div>
                <div class="kpi-sub {pnl_cls}">Return: {total_pnl_pct:+.2f}% · Tax: {_fmt_inr(taxes_paid)}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Live Unrealized MTM</div>
                <div class="kpi-value {unr_cls}">{_fmt_inr(unrealized_inr, signed=True)}</div>
                <div class="kpi-sub">Allocated: {_fmt_inr(alloc_cap)}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Win Rate</div>
                <div class="kpi-value sky-text">{win_rate:.1f}%</div>
                <div class="kpi-sub">Auto Square-Off: 15:15 IST</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">AI Brain Generation</div>
                <div class="kpi-value">Gen {gen_num}</div>
                <div class="kpi-sub">Shadow Samples: {shadow_learned}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t_live, t_history, t_ai, t_watchlist, t_audit = st.tabs(
        [
            "📊 Live Desk",
            "📜 Trade Log",
            "🧠 AI Telemetry",
            "🔭 Watchlist & Research",
            "🛡️ Audit & Gates",
        ]
    )

    open_trades = [t for t in trades if str(t.get("status", "")).upper() == "OPEN"]

    # --------------------------------------------------------------------------
    # TAB 1: LIVE DESK
    # --------------------------------------------------------------------------
    with t_live:
        col_pos, col_eq = st.columns([1.6, 1.0], gap="large")
        with col_pos:
            st.markdown(f"#### Open Intraday Positions ({len(open_trades)})")
            if not open_trades:
                st.info("No open intraday positions right now. Waiting for calm, high-conviction NSE setups.")
            else:
                for t in open_trades:
                    sym = t.get("symbol", "N/A")
                    act = str(t.get("action", "BUY")).upper()
                    act_cls = "pos-text" if act == "BUY" else "neg-text"
                    entry_p = float(t.get("entry_price", 0.0) or 0.0)
                    sl_p = float(t.get("stop_loss", 0.0) or 0.0)
                    t1_p = float(t.get("target_1", t.get("initial_target", 0.0)) or 0.0)
                    qty = int(t.get("qty", 0) or 0)
                    unr = float(t.get("unrealized_pnl_inr", 0.0) or 0.0)
                    conv = float(t.get("conviction", 0.0) or 0.0)
                    rvol = float(t.get("rvol_normalized", t.get("vol_ratio", 0.0)) or 0.0)
                    arm = humanize_arm(t.get("strategy_arm", ""))
                    sig_txt = humanize_signal(t.get("orb_signal", ""), t.get("mtf_15m_trend", ""))
                    note = t.get("trade_management_note") or t.get("headline") or "Active position monitoring."
                    u_cls = "pos-text" if unr >= 0 else "neg-text"
                    jargon = (
                        f" | Arm: {t.get('strategy_arm', '')} | Delivery: {t.get('delivery_pct', 0)}%"
                        if show_jargon
                        else ""
                    )
                    st.markdown(
                        f"""
                        <div class="trade-card">
                            <div class="trade-card-head">
                                <div>
                                    <span style="font-size:1rem; font-weight:700; color:#F8FAFC;">{sym}</span>
                                    <span class="pill-badge {act_cls}" style="margin-left:0.4rem;">{act}</span>
                                    <span style="font-size:0.76rem; color:#8FA1B8; margin-left:0.5rem;">{arm}{jargon}</span>
                                </div>
                                <div class="mono {u_cls}" style="font-size:1rem; font-weight:600;">
                                    {_fmt_inr(unr, signed=True)}
                                </div>
                            </div>
                            <div class="trade-metrics-row">
                                <div><div class="tm-label">Qty</div><div class="tm-val">{qty}</div></div>
                                <div><div class="tm-label">Entry</div><div class="tm-val">₹{entry_p:,.2f}</div></div>
                                <div><div class="tm-label">Stop Loss</div><div class="tm-val neg-text">₹{sl_p:,.2f}</div></div>
                                <div><div class="tm-label">Target 1</div><div class="tm-val pos-text">₹{t1_p:,.2f}</div></div>
                                <div><div class="tm-label">Conviction</div><div class="tm-val sky-text">{conv:.1f}/100</div></div>
                                <div><div class="tm-label">RVOL</div><div class="tm-val">{rvol:.2f}x</div></div>
                            </div>
                            <div class="trade-note">
                                <strong>Signal:</strong> {sig_txt}<br/>
                                <strong>Guard:</strong> {note}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with col_eq:
            st.markdown("#### Equity Curve")
            eq_log = portfolio.get("daily_equity_log", []) or []
            if eq_log:
                eq_df = pd.DataFrame(eq_log)
                if "date" in eq_df.columns and "equity" in eq_df.columns:
                    chart = (
                        alt.Chart(eq_df)
                        .mark_area(
                            line={"color": "#2DD4BF", "strokeWidth": 2.25},
                            color=alt.Gradient(
                                gradient="linear",
                                stops=[
                                    alt.GradientStop(color="rgba(45,212,191,0.26)", offset=0),
                                    alt.GradientStop(color="rgba(45,212,191,0.02)", offset=1),
                                ],
                                x1=1,
                                x2=1,
                                y1=1,
                                y2=0,
                            ),
                        )
                        .encode(
                            x=alt.X("date:N", title="Date"),
                            y=alt.Y("equity:Q", title="Equity (₹)", scale=alt.Scale(zero=False)),
                            tooltip=["date", "equity"],
                        )
                        .properties(height=285)
                    )
                    st.altair_chart(chart, use_container_width=True)
                else:
                    st.caption("Equity log missing `date` or `equity` fields.")
            else:
                st.caption("No daily equity curve points recorded yet.")

    # --------------------------------------------------------------------------
    # TAB 2: TRADE LOG & ANALYTICS
    # --------------------------------------------------------------------------
    with t_history:
        f_col1, f_col2, f_col3, f_col4 = st.columns([1.4, 1.1, 1.3, 0.7])
        with f_col1:
            search_q = st.text_input(
                "Search stock or sector",
                placeholder="e.g., NIFTYBEES, Banking, Target...",
                key="search_query",
            )
        with f_col2:
            quick_f = st.selectbox(
                "Filter",
                [
                    "All Trades",
                    "Open Only",
                    "Settled Only",
                    "Profitable Only",
                    "BUY Only",
                    "SELL (SHORT) Only",
                ],
                key="quick_filter",
            )
        with f_col3:
            date_enabled = st.checkbox(
                "Filter by date range",
                value=False,
                key="date_filter_enabled",
            )
            all_dates = [d for d in (_extract_trade_date(t) for t in trades) if d is not None]
            min_d = min(all_dates) if all_dates else today_ist_date
            max_d = max(all_dates) if all_dates else today_ist_date
            start_d, end_d = (None, None)
            if date_enabled:
                picked = st.date_input(
                    "Select From and To Dates",
                    value=(min_d, max_d),
                    min_value=min_d,
                    max_value=max(max_d, today_ist_date),
                )
                start_d, end_d = _normalize_date_range(picked)
        with f_col4:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            if st.button("Reset Filters", use_container_width=True, key="reset_trade_filters"):
                st.session_state.search_query = ""
                st.session_state.quick_filter = "All Trades"
                st.session_state.date_filter_enabled = False
                st.rerun()

        def _keep_trade(t: dict) -> bool:
            is_open = str(t.get("status", "")).upper() == "OPEN"
            act = str(t.get("action", "")).upper()
            pnl_val = float(
                (t.get("unrealized_pnl_inr") if is_open else t.get("pnl_inr")) or 0.0
            )
            if quick_f == "Open Only" and not is_open:
                return False
            if quick_f == "Settled Only" and is_open:
                return False
            if quick_f == "Profitable Only" and pnl_val <= 0:
                return False
            if quick_f == "BUY Only" and act != "BUY":
                return False
            if quick_f == "SELL (SHORT) Only" and act != "SELL":
                return False
            if date_enabled and start_d and end_d:
                td = _extract_trade_date(t)
                if td is None or not (start_d <= td <= end_d):
                    return False
            if search_q:
                hay = " ".join(
                    str(t.get(k, ""))
                    for k in ("symbol", "sector", "headline", "status", "mistake_diagnosis")
                ).lower()
                if search_q.strip().lower() not in hay:
                    return False
            return True

        filtered_trades = [t for t in trades if _keep_trade(t)]
        f_pnl = sum(
            float(
                (
                    t.get("unrealized_pnl_inr")
                    if str(t.get("status", "")).upper() == "OPEN"
                    else t.get("pnl_inr")
                )
                or 0.0
            )
            for t in filtered_trades
        )
        f_settled = [t for t in filtered_trades if str(t.get("status", "")).upper() != "OPEN"]
        f_wins = sum(1 for t in f_settled if float(t.get("pnl_inr", 0.0) or 0.0) > 0)
        f_wr = (f_wins / len(f_settled) * 100.0) if f_settled else 0.0
        f_pnl_cls = "pos-text" if f_pnl >= 0 else "neg-text"

        st.markdown(
            f"""
            <div class="filter-summary-box">
                <div class="filter-summary-grid">
                    <div class="filter-summary-item">
                        <div class="fs-label">Matching Trades</div>
                        <div class="fs-val">{len(filtered_trades)}</div>
                    </div>
                    <div class="filter-summary-item">
                        <div class="fs-label">Filtered Net P&amp;L</div>
                        <div class="fs-val {f_pnl_cls}">{_fmt_inr(f_pnl, signed=True)}</div>
                    </div>
                    <div class="filter-summary-item">
                        <div class="fs-label">Settled Win Rate</div>
                        <div class="fs-val">{f_wr:.1f}% ({f_wins}/{len(f_settled)})</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not filtered_trades:
            st.info("No trades match the active filters.")
        elif view_mode == "Compact Table":
            rows = []
            for t in reversed(filtered_trades):
                is_open = str(t.get("status", "")).upper() == "OPEN"
                rows.append(
                    {
                        "Date": str(_extract_trade_date(t) or t.get("date", "")),
                        "Symbol": t.get("symbol", ""),
                        "Side": t.get("action", ""),
                        "Status": t.get("status", ""),
                        "Entry (₹)": float(t.get("entry_price", 0.0) or 0.0),
                        "Exit (₹)": float(t.get("exit_price", 0.0) or 0.0),
                        "P&L (₹)": float(
                            (t.get("unrealized_pnl_inr") if is_open else t.get("pnl_inr")) or 0.0
                        ),
                        "Hold (m)": int(t.get("hold_minutes", 0) or 0),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            for t in reversed(filtered_trades[:50]):
                is_open = str(t.get("status", "")).upper() == "OPEN"
                pnl_v = float(
                    (t.get("unrealized_pnl_inr") if is_open else t.get("pnl_inr")) or 0.0
                )
                p_cls = "pos-text" if pnl_v >= 0 else "neg-text"
                diag = t.get("mistake_diagnosis") or t.get("trade_management_note") or ""
                st.markdown(
                    f"""
                    <div class="trade-card">
                        <div class="trade-card-head">
                            <div>
                                <span style="font-weight:700; color:#F8FAFC;">{t.get('symbol', '')}</span>
                                <span class="pill-badge" style="margin-left:0.35rem;">{t.get('action', '')}</span>
                                <span class="pill-badge" style="margin-left:0.25rem;">{t.get('status', '')}</span>
                                <span style="font-size:0.75rem; color:#8FA1B8; margin-left:0.4rem;">{_extract_trade_date(t) or ''}</span>
                            </div>
                            <div class="mono {p_cls}" style="font-weight:600;">{_fmt_inr(pnl_v, signed=True)} ({float(t.get('pnl_pct', 0.0) or 0.0):+.2f}%)</div>
                        </div>
                        <div class="trade-metrics-row">
                            <div><div class="tm-label">Entry</div><div class="tm-val">₹{float(t.get('entry_price', 0.0) or 0.0):,.2f}</div></div>
                            <div><div class="tm-label">Exit</div><div class="tm-val">₹{float(t.get('exit_price', 0.0) or 0.0):,.2f}</div></div>
                            <div><div class="tm-label">Charges</div><div class="tm-val">₹{float(t.get('charges_inr', 0.0) or 0.0):,.2f}</div></div>
                            <div><div class="tm-label">Hold</div><div class="tm-val">{int(t.get('hold_minutes', 0) or 0)} min</div></div>
                        </div>
                        {f'<div class="trade-note">{diag}</div>' if diag else ''}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # --------------------------------------------------------------------------
    # TAB 3: AI TELEMETRY
    # --------------------------------------------------------------------------
    with t_ai:
        c_ml, c_bandit = st.columns([1.0, 1.35], gap="large")
        with c_ml:
            st.markdown("#### Contextual ML & Adaptive Brain")
            st.info(weights.get("ml_model_summary", "ML model awaiting minimum labeled samples."))
            if weights.get("drift_alert"):
                st.warning(f"Drift Alert: {weights.get('drift_alert')}")

            st.markdown("##### Recent AI Trade Lessons")
            lessons = weights.get("trade_lessons_log", []) or []
            if not lessons:
                st.caption("No trade lessons logged yet.")
            else:
                for item in reversed(lessons[-8:]):
                    pnl_l = float(item.get("pnl_inr", 0.0) or 0.0)
                    badge = "🟢" if pnl_l >= 0 else "🔴"
                    st.markdown(f"- {badge} `{item.get('timestamp', '')}` — {item.get('lesson', '')}")

        with c_bandit:
            st.markdown("#### Strategy Success Rates (Thompson Sampling)")
            arms = weights.get("bandit_arms", {}) or {}
            if arms:
                arm_rows = []
                for k, v in arms.items():
                    alpha = float(v.get("alpha", 1.0) or 1.0)
                    beta = float(v.get("beta", 1.0) or 1.0)
                    arm_rows.append(
                        {
                            "Strategy": humanize_arm(k),
                            "Trades": int(v.get("trades", 0) or 0),
                            "Posterior Win %": round(alpha / max(alpha + beta, 1e-6) * 100.0, 1),
                            "Net P&L (₹)": float(v.get("net_pnl_inr", 0.0) or 0.0),
                        }
                    )
                st.dataframe(pd.DataFrame(arm_rows), use_container_width=True, hide_index=True)

            st.markdown("#### Stock Archetype Memory")
            archs = weights.get("archetype_memory", {}) or {}
            if archs:
                arch_rows = []
                for k, v in archs.items():
                    arch_rows.append(
                        {
                            "Archetype": humanize_archetype(k),
                            "Trades": int(v.get("trades", 0) or 0),
                            "Weighted Wins": round(float(v.get("weighted_wins", 0.0) or 0.0), 2),
                            "Weighted Losses": round(float(v.get("weighted_losses", 0.0) or 0.0), 2),
                            "SL Mult Adj": round(float(v.get("sl_mult_adj", 1.0) or 1.0), 2),
                        }
                    )
                st.dataframe(pd.DataFrame(arch_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Shadow Ledger (Vetoed Counterfactuals)")
        if shadows:
            sh_df = pd.DataFrame(shadows)
            cols = [c for c in ("date", "symbol", "action", "skip_reason", "shadow_pnl_pct") if c in sh_df.columns]
            st.dataframe(sh_df[cols] if cols else sh_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No shadow setups recorded yet.")

    # --------------------------------------------------------------------------
    # TAB 4: WATCHLIST & RESEARCH (SCOPED SAFELY INSIDE t_watchlist)
    # --------------------------------------------------------------------------
    with t_watchlist:
        if ci_data is not None:
            ci_ts = str(ci_data.get("timestamp_utc", ""))[:19].replace("T", " ")
            banner_msg = (
                f"CI Gate: **{ci_decision}** · Reason: `{ci_reason}` · "
                f"News: **{ci_news_label}** · UTC: `{ci_ts or 'n/a'}`"
            )
            if ci_decision == "BLOCKED":
                st.error(banner_msg)
            elif ci_decision == "READY_FOR_PAPER_SHADOW":
                st.success(banner_msg)
            else:
                st.warning(banner_msg)
        else:
            st.caption("CI Gate: no `backtest_output/ci_gate_status.json` yet (run `python ci_gate.py --with-news`).")

        rot_data = _read_rotation_gate_snapshot()
        etf_gate = (rot_data.get("etf_rotation") or {}).get("promotion_gate") or {}
        ci_gate_details = ((ci_data or {}).get("execution_gate") or {}).get("gate_details") or {}
        gate_src = etf_gate or ci_gate_details

        if gate_src:
            closed_trades = int(gate_src.get("trades", 0) or 0)
            target_trades = 25
            pct = min(max(closed_trades / target_trades, 0.0), 1.0)
            pf_val = float(gate_src.get("profit_factor", 0.0) or 0.0)
            both_halves = bool(gate_src.get("both_halves_positive", False))
            approved = bool(gate_src.get("approved", False))

            g_col1, g_col2 = st.columns([2.6, 1.4])
            with g_col1:
                st.progress(
                    pct,
                    text=(
                        f"OOS Promotion Gate: **{closed_trades}/{target_trades}** closed ETF rotations "
                        f"({'APPROVED' if approved else 'PAPER_RESEARCH_ONLY'})"
                    ),
                )
            with g_col2:
                st.caption(
                    f"PF: **{pf_val:.2f}** · Dual-Half Net: **{'PASS' if both_halves else 'FAIL'}**"
                )

        st.markdown("#### Pre-Market & Intraday Watchlist")
        raw_wl = _load_state_json("morning_watchlist.json", [], prefer_remote=True)
        wl_items = raw_wl.get("items", []) if isinstance(raw_wl, dict) else (raw_wl or [])
        if not wl_items:
            st.info("Watchlist is empty. Populates during the 08:30–09:15 IST pre-market scan.")
        else:
            wl_df = pd.DataFrame(wl_items)
            q = st.session_state.get("search_query", "").strip().lower()
            if q and "symbol" in wl_df.columns:
                wl_df = wl_df[wl_df["symbol"].astype(str).str.lower().str.contains(q)]
            st.dataframe(wl_df, use_container_width=True, hide_index=True)

        st.divider()
        with st.expander("BTST / 3-Day Swing Research Watchlist (Read-Only)", expanded=False):
            st.caption("Read-only research watchlist — does not execute trades or modify trade_engine.py state.")
            col1, col2 = st.columns([3, 1])
            with col1:
                setup_filter = st.radio(
                    "Filter",
                    ["All", "BTST (1D)", "SWING (3D)"],
                    horizontal=True,
                    key="swing_watchlist_filter",
                )
            with col2:
                if st.button("Refresh Watchlist", key="refresh_swing_watchlist"):
                    fetch_read_only_swing_candidates.clear()

            swing_df, nifty_up = fetch_read_only_swing_candidates()
            st.write(f"Nifty 50 Daily Trend (> EMA20): **{'BULLISH' if nifty_up else 'CAUTION / NON-BULLISH'}**")

            if swing_df.empty:
                st.info("No BTST or 3-day swing candidates meet the current daily filters.")
            else:
                if setup_filter != "All":
                    swing_df = swing_df[swing_df["Setup"].str.contains(setup_filter.split()[0], regex=False)]
                st.dataframe(swing_df, use_container_width=True, hide_index=True)

        with st.expander("Cross-Sectional ETF / Large-Cap Rotation (Read-Only)", expanded=False):
            gate_status = live_execution_gate_status()
            st.caption(
                f"Execution Gate: **{'OPEN' if gate_status['live_allowed'] else 'LOCKED (PAPER/RESEARCH ONLY)'}** "
                f"({gate_status['reason']})"
            )
            report_file = BASE_DIR / "backtest_output" / "rotation_report.json"
            if report_file.exists():
                rot_report = json.loads(report_file.read_text(encoding="utf-8"))
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**ETF Rotation (0.001% Sell STT)**")
                    st.json(rot_report.get("etf_rotation", {}).get("promotion_gate", {}))
                    etf_cands = pd.DataFrame(
                        rot_report.get("etf_rotation", {}).get("latest_candidates", [])
                    )
                    if not etf_cands.empty:
                        st.dataframe(etf_cands, use_container_width=True, hide_index=True)
                with c2:
                    st.markdown("**Large-Cap Delivery Rotation**")
                    st.json(
                        rot_report.get("large_cap_delivery_rotation", {}).get("promotion_gate", {})
                    )
                    eq_cands = pd.DataFrame(
                        rot_report.get("large_cap_delivery_rotation", {}).get("latest_candidates", [])
                    )
                    if not eq_cands.empty:
                        st.dataframe(eq_cands, use_container_width=True, hide_index=True)
            else:
                st.info("Run `python rotation_research.py --period 2y` to generate the OOS rotation report.")

    # --------------------------------------------------------------------------
    # TAB 5: AUDIT & GATES
    # --------------------------------------------------------------------------
    with t_audit:
        render_audit_tab(
            trade_history=trades,
            load_state_fn=_load_state_json,
            repo_slug=_get_repo_slug(),
        )


@st.fragment(run_every="30s")
def render_live_app_synced():
    _render_dashboard_body()


if st.session_state.get("auto_live_sync", True):
    render_live_app_synced()
else:
    _render_dashboard_body()