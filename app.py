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
# PAGE CONFIGURATION & INDUSTRY TERMINAL THEME
# ==============================================================================
st.set_page_config(
    page_title="PulseAI — NSE Trading & Research Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

IST = ZoneInfo("Asia/Kolkata")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = "sohilaftab/ai-stock-screener"

TERMINAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #070B12;
    --bg-card: #0E1522;
    --bg-card-hover: #131C2E;
    --bg-glass: rgba(14, 21, 34, 0.82);
    --line-soft: rgba(148, 163, 184, 0.14);
    --line-accent: rgba(56, 189, 248, 0.34);
    --ink-primary: #F1F5F9;
    --ink-secondary: #94A3B8;
    --ink-muted: #64748B;
    --mint: #10B981;
    --mint-soft: rgba(16, 185, 129, 0.13);
    --coral: #F43F5E;
    --coral-soft: rgba(244, 63, 94, 0.13);
    --amber: #F59E0B;
    --amber-soft: rgba(245, 158, 11, 0.13);
    --cyan: #38BDF8;
    --indigo: #818CF8;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg-canvas);
    color: var(--ink-primary);
}

.stApp {
    background:
        radial-gradient(900px 420px at 10% -6%, rgba(56, 189, 248, 0.11), transparent 60%),
        radial-gradient(820px 380px at 92% -4%, rgba(129, 140, 248, 0.10), transparent 58%),
        radial-gradient(700px 360px at 50% 100%, rgba(16, 185, 129, 0.05), transparent 65%),
        var(--bg-canvas);
}

.block-container {
    padding-top: 1.15rem !important;
    padding-bottom: 3rem !important;
    max-width: 1560px !important;
}

.mono, code, pre {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
    font-variant-numeric: tabular-nums;
}

/* Top Terminal Shell */
.hero-shell {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.1rem 1.35rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(16, 25, 42, 0.96) 0%, rgba(11, 17, 29, 0.96) 100%);
    border: 1px solid var(--line-soft);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.35);
    margin-bottom: 0.7rem;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}

.brand-mark {
    width: 44px;
    height: 44px;
    border-radius: 13px;
    display: grid;
    place-items: center;
    font-size: 1.25rem;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.24), rgba(129, 140, 248, 0.24));
    border: 1px solid var(--line-accent);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14);
}

.hero-title {
    margin: 0;
    font-size: clamp(1.1rem, 1.7vw, 1.35rem);
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FFFFFF;
}

.hero-sub {
    margin: 0.18rem 0 0 0;
    font-size: 0.8rem;
    color: var(--ink-secondary);
}

.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}

.chip {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.32rem 0.72rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    border: 1px solid var(--line-soft);
    background: rgba(19, 28, 46, 0.9);
    color: #E2E8F0;
}

.chip-mint { background: var(--mint-soft); border-color: rgba(16, 185, 129, 0.35); color: #6EE7B7; }
.chip-coral { background: var(--coral-soft); border-color: rgba(244, 63, 94, 0.35); color: #FDA4AF; }
.chip-amber { background: var(--amber-soft); border-color: rgba(245, 158, 11, 0.35); color: #FCD34D; }
.chip-cyan { background: rgba(56, 189, 248, 0.13); border-color: rgba(56, 189, 248, 0.35); color: #7DD3FC; }

/* Ticker Strip */
.ticker-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem 1.4rem;
    padding: 0.72rem 1.15rem;
    border-radius: 14px;
    background: var(--bg-glass);
    backdrop-filter: blur(10px);
    border: 1px solid var(--line-soft);
    margin-bottom: 1.05rem;
}

.ticker-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem 1.25rem;
    align-items: center;
}

.ticker-cell {
    display: inline-flex;
    align-items: baseline;
    gap: 0.42rem;
    font-size: 0.8rem;
}

.ticker-k {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-muted);
}

.ticker-v {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: var(--ink-primary);
}

/* Bento KPI Grid */
.bento-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.8rem;
    margin-bottom: 1.2rem;
}

@media (max-width: 1200px) {
    .bento-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 720px) {
    .bento-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.bento-card {
    position: relative;
    overflow: hidden;
    border-radius: 16px;
    padding: 1rem 1.15rem;
    background: var(--bg-card);
    border: 1px solid var(--line-soft);
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.bento-card::before {
    content: "";
    position: absolute;
    inset: 0 0 auto 0;
    height: 2px;
    background: linear-gradient(90deg, var(--card-accent, var(--cyan)), transparent 85%);
    opacity: 0.85;
}

.bento-card:hover {
    border-color: var(--line-accent);
    transform: translateY(-2px);
}

.bento-label {
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-secondary);
}

.bento-value {
    margin-top: 0.45rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(1.15rem, 1.55vw, 1.45rem);
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.18;
}

.bento-meta {
    margin-top: 0.42rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    color: var(--ink-secondary);
}

.c-mint { color: #34D399 !important; }
.c-coral { color: #FB7185 !important; }
.c-amber { color: #FBBF24 !important; }
.c-cyan { color: #38BDF8 !important; }
.c-indigo { color: #A5B4FC !important; }

/* Filter Summary Strip */
.summary-strip {
    border-radius: 15px;
    padding: 0.9rem 1.2rem;
    background: var(--bg-card);
    border: 1px solid var(--line-soft);
    margin: 0.75rem 0 1rem 0;
}

.summary-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 0.9rem;
}

.summary-k {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-muted);
}

.summary-v {
    margin-top: 0.2rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 700;
    color: #FFFFFF;
}

/* Position & Trade Cards */
.pos-card {
    border-radius: 16px;
    padding: 1.05rem 1.25rem;
    background: var(--bg-card);
    border: 1px solid var(--line-soft);
    margin-bottom: 0.85rem;
}

.pos-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding-bottom: 0.72rem;
    margin-bottom: 0.8rem;
    border-bottom: 1px solid var(--line-soft);
}

.pos-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
    gap: 0.7rem;
}

.pos-k {
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--ink-muted);
}

.pos-v {
    margin-top: 0.16rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem;
    font-weight: 600;
    color: #F8FAFC;
}

.pos-note {
    margin-top: 0.8rem;
    padding: 0.65rem 0.85rem;
    border-radius: 10px;
    background: rgba(7, 11, 18, 0.68);
    border-left: 3px solid var(--cyan);
    font-size: 0.78rem;
    color: #CBD5E1;
    line-height: 1.48;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background: var(--bg-card);
    padding: 0.4rem;
    border-radius: 14px;
    border: 1px solid var(--line-soft);
    margin-bottom: 0.65rem;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.52rem 1rem;
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--ink-secondary);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.18), rgba(129, 140, 248, 0.16)) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--line-accent) !important;
}

/* Polish Dataframes & Expanders (helps Audit tab match the terminal) */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--line-soft) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
}

[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--line-soft) !important;
    border-radius: 14px !important;
}

section[data-testid="stSidebar"] {
    background: #0A0F19;
    border-right: 1px solid var(--line-soft);
}
</style>
"""

st.markdown(TERMINAL_CSS, unsafe_allow_html=True)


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


def persist_portfolio_to_github(portfolio_dict: dict) -> tuple[bool, str]:
    token = None
    try:
        if "GITHUB_TOKEN" in st.secrets:
            token = str(st.secrets["GITHUB_TOKEN"]).strip()
    except Exception:
        pass
    if not token:
        token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        return False, "GITHUB_TOKEN is not set in Streamlit Secrets or environment."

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
    except Exception as exc:
        return False, f"GitHub GET failed: {exc}"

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
            if resp.status in (200, 201):
                return True, "Synced to GitHub main."
            return False, f"Unexpected GitHub status: {resp.status}"
    except Exception as exc:
        return False, f"GitHub PUT failed: {exc}"


# ==============================================================================
# FORMATTING & SIGNAL TRANSLATION HELPERS
# ==============================================================================
def get_regime_chip(regime_name: str):
    reg = str(regime_name or "SIDEWAYS_CHOP").upper()
    if reg == "BULL_TREND":
        return ("chip-mint", "BULL TREND")
    if reg in ("BEAR_TREND", "HIGH_VOLATILITY_PANIC"):
        return ("chip-coral", "PANIC / HIGH VOL" if "PANIC" in reg else "BEAR TREND")
    if reg == "SIDEWAYS_CHOP":
        return ("chip-amber", "SIDEWAYS CHOP")
    return ("chip-cyan", reg)


def humanize_signal(orb_sig: str, mtf_trend: str) -> str:
    orb_map = {
        "ORB_BREAKOUT_LONG": "Opening Range Breakout (Long)",
        "BREAKOUT_UP": "Opening Range Breakout (Long)",
        "ORB_BREAKDOWN_SHORT": "Opening Range Breakdown (Short)",
        "BREAKDOWN_DOWN": "Opening Range Breakdown (Short)",
        "INSIDE_RANGE": "Inside Opening Range",
    }
    mtf_map = {
        "BULLISH": "15m Bullish",
        "BEARISH": "15m Bearish",
        "NEUTRAL": "15m Neutral",
    }
    return (
        f"{orb_map.get(str(orb_sig or '').upper(), str(orb_sig or 'N/A'))} · "
        f"{mtf_map.get(str(mtf_trend or '').upper(), str(mtf_trend or 'N/A'))}"
    )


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
        try:
            return datetime.strptime(str(raw).strip()[:10], "%Y-%m-%d").date()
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
    p = BASE_DIR / "backtest_output" / "ci_gate_status.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_rotation_gate_snapshot() -> dict:
    p = BASE_DIR / "backtest_output" / "rotation_report.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ==============================================================================
# SESSION STATE & SIDEBAR
# ==============================================================================
if "pulse_engine" not in st.session_state:
    st.session_state.pulse_engine = AdaptiveTradeEngine()

with st.sidebar:
    st.markdown("### Terminal Controls")
    auto_sync = st.toggle("Live Auto-Sync (30s)", value=True, key="auto_live_sync")
    show_jargon = st.toggle("Show Technical Quant Codes", value=False, key="show_quant_jargon")
    view_mode = st.radio("Trade Display Style", ["Cards", "Table"], index=0, key="view_mode")
    if st.button("Refresh Data Now", icon=":material/refresh:", use_container_width=True):
        st.rerun()

    st.divider()
    st.markdown("### Capital Wallet")
    with st.form("manual_deposit_form", clear_on_submit=True):
        deposit_amt = st.number_input(
            "Amount (₹)", min_value=1000, max_value=10000000, value=25000, step=5000
        )
        deposit_note = st.text_input("Note (Optional)", placeholder="e.g., Added trading capital")
        if st.form_submit_button("Deposit Into Wallet", use_container_width=True):
            eng_tmp = refresh_engine_from_disk(st.session_state.pulse_engine, prefer_remote=False)
            updated_port = eng_tmp.add_manual_funds(
                deposit_amt,
                note=deposit_note or "Manual deposit via PulseAI App",
                notify_telegram=True,
            )
            ok, msg = persist_portfolio_to_github(updated_port)
            st.session_state.prefer_local_until = time.time() + 120
            if ok:
                st.success(f"Deposited ₹{deposit_amt:,.0f}. {msg}")
            else:
                st.warning(f"Deposited ₹{deposit_amt:,.0f} locally only — {msg}")
            st.rerun()


# ==============================================================================
# MAIN DASHBOARD
# ==============================================================================
def _render_dashboard_body():
    use_remote = time.time() > float(st.session_state.get("prefer_local_until", 0.0))
    engine = refresh_engine_from_disk(st.session_state.pulse_engine, prefer_remote=use_remote)
    metrics = engine.get_performance_metrics() or {}
    portfolio = engine.portfolio if isinstance(engine.portfolio, dict) else {}
    weights = engine.weights if isinstance(engine.weights, dict) else {}
    trades = engine.ledger if isinstance(engine.ledger, list) else []
    shadows = engine.shadow_ledger if isinstance(engine.shadow_ledger, list) else []

    now_ist_dt = datetime.now(IST)
    today_ist_date = now_ist_dt.date()
    now_ist_str = now_ist_dt.strftime("%d %b %Y · %I:%M %p IST")
    mins_now = now_ist_dt.hour * 60 + now_ist_dt.minute
    market_open_now = (now_ist_dt.weekday() < 5) and (555 <= mins_now <= 930)

    regime_info = weights.get("last_market_regime", {}) or {}
    reg_cls, reg_label = get_regime_chip(regime_info.get("regime", "SIDEWAYS_CHOP"))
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
        news_cls = "chip-amber"
    elif isinstance(ci_news, dict):
        hits = len(ci_news.get("risk_hits", []))
        ci_news_label = f"{hits} FLAGS"
        news_cls = "chip-coral" if hits else "chip-mint"
    else:
        ci_news_label = "N/A"
        news_cls = "chip-cyan"

    mkt_cls = "chip-mint" if market_open_now else "chip-cyan"
    mkt_txt = "NSE LIVE" if market_open_now else "POST-MKT"
    gate_cls = "chip-mint" if ci_decision == "READY_FOR_PAPER_SHADOW" else ("chip-coral" if ci_decision == "BLOCKED" else "chip-amber")

    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="brand-wrap">
                <div class="brand-mark">⚡</div>
                <div>
                    <h1 class="hero-title">PulseAI Terminal</h1>
                    <p class="hero-sub">{now_ist_str} · Single-Writer State · Read-Only Live Guard</p>
                </div>
            </div>
            <div class="chip-row">
                <span class="chip {mkt_cls}">● {mkt_txt}</span>
                <span class="chip {reg_cls}">{reg_label} · {size_mult:.2f}x</span>
                <span class="chip {gate_cls}">{ci_decision}</span>
                <span class="chip {news_cls}">NEWS {ci_news_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nifty_c = "c-mint" if nifty_chg >= 0 else "c-coral"
    fii_c = "c-mint" if fii_net >= 0 else "c-coral"
    st.markdown(
        f"""
        <div class="ticker-bar">
            <div class="ticker-group">
                <div class="ticker-cell"><span class="ticker-k">Nifty 50</span><span class="ticker-v">{nifty_ltp:,.2f}</span><span class="ticker-v {nifty_c}">{nifty_chg:+.2f}%</span></div>
                <div class="ticker-cell"><span class="ticker-k">VIX</span><span class="ticker-v">{vix_ltp:.2f}</span></div>
                <div class="ticker-cell"><span class="ticker-k">FII</span><span class="ticker-v {fii_c}">₹{fii_net:+,.0f} Cr</span></div>
                <div class="ticker-cell"><span class="ticker-k">Expiry</span><span class="ticker-v">{expiry_note}</span></div>
            </div>
            <div class="mono" style="font-size:0.72rem; color:#94A3B8;">{macro_summary}</div>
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
    taxes_paid = float(metrics.get("total_taxes_paid", portfolio.get("total_taxes_paid", 0.0)) or 0.0)
    gen_num = weights.get("generation", 1)
    shadow_learned = int(metrics.get("shadow_samples_learned", weights.get("shadow_samples_learned", 0)) or 0)

    pnl_c = "c-mint" if total_pnl_inr >= 0 else "c-coral"
    unr_c = "c-mint" if unrealized_inr >= 0 else "c-coral"

    st.markdown(
        f"""
        <div class="bento-grid">
            <div class="bento-card" style="--card-accent:#38BDF8;">
                <div class="bento-label">Total Equity</div>
                <div class="bento-value">{_fmt_inr(current_equity)}</div>
                <div class="bento-meta">Cash {_fmt_inr(avail_cash)}</div>
            </div>
            <div class="bento-card" style="--card-accent:{'#10B981' if total_pnl_inr >= 0 else '#F43F5E'};">
                <div class="bento-label">Net Realized P&amp;L</div>
                <div class="bento-value {pnl_c}">{_fmt_inr(total_pnl_inr, signed=True)}</div>
                <div class="bento-meta {pnl_c}">{total_pnl_pct:+.2f}% · Tax {_fmt_inr(taxes_paid)}</div>
            </div>
            <div class="bento-card" style="--card-accent:{'#10B981' if unrealized_inr >= 0 else '#F43F5E'};">
                <div class="bento-label">Unrealized MTM</div>
                <div class="bento-value {unr_c}">{_fmt_inr(unrealized_inr, signed=True)}</div>
                <div class="bento-meta">Allocated {_fmt_inr(alloc_cap)}</div>
            </div>
            <div class="bento-card" style="--card-accent:#818CF8;">
                <div class="bento-label">Win Rate</div>
                <div class="bento-value c-cyan">{win_rate:.1f}%</div>
                <div class="bento-meta">Square-Off 15:15 IST</div>
            </div>
            <div class="bento-card" style="--card-accent:#F59E0B;">
                <div class="bento-label">AI Brain</div>
                <div class="bento-value c-indigo">Gen {gen_num}</div>
                <div class="bento-meta">Shadow {shadow_learned} samples</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t_live, t_history, t_ai, t_watchlist, t_audit = st.tabs(
        [
            "Live Desk",
            "Trade Log",
            "AI Telemetry",
            "Watchlist & Research",
            "Audit & Gates",
        ]
    )

    open_trades = [t for t in trades if str(t.get("status", "")).upper() == "OPEN"]

    # ----------------------------------------------------------------------
    # TAB 1: LIVE DESK
    # ----------------------------------------------------------------------
    with t_live:
        col_pos, col_eq = st.columns([1.62, 1.0], gap="large")
        with col_pos:
            st.markdown(f"#### Open Intraday Positions ({len(open_trades)})")
            if not open_trades:
                st.info("No open intraday positions. Waiting for high-conviction NSE setups.")
            else:
                for t in open_trades:
                    sym = t.get("symbol", "N/A")
                    act = str(t.get("action", "BUY")).upper()
                    side_chip = "chip-mint" if act == "BUY" else "chip-coral"
                    unr = float(t.get("unrealized_pnl_inr", 0.0) or 0.0)
                    u_cls = "c-mint" if unr >= 0 else "c-coral"
                    arm = humanize_arm(t.get("strategy_arm", ""))
                    jargon = f" · {t.get('strategy_arm', '')}" if show_jargon else ""
                    st.markdown(
                        f"""
                        <div class="pos-card">
                            <div class="pos-head">
                                <div>
                                    <strong style="font-size:1.02rem; color:#FFF;">{sym}</strong>
                                    <span class="chip {side_chip}" style="margin-left:0.45rem;">{act}</span>
                                    <span style="font-size:0.77rem; color:#94A3B8; margin-left:0.45rem;">{arm}{jargon}</span>
                                </div>
                                <div class="mono {u_cls}" style="font-size:1rem; font-weight:700;">{_fmt_inr(unr, signed=True)}</div>
                            </div>
                            <div class="pos-grid">
                                <div><div class="pos-k">Qty</div><div class="pos-v">{int(t.get('qty', 0) or 0)}</div></div>
                                <div><div class="pos-k">Entry</div><div class="pos-v">₹{float(t.get('entry_price', 0.0) or 0.0):,.2f}</div></div>
                                <div><div class="pos-k">Stop</div><div class="pos-v c-coral">₹{float(t.get('stop_loss', 0.0) or 0.0):,.2f}</div></div>
                                <div><div class="pos-k">Target 1</div><div class="pos-v c-mint">₹{float(t.get('target_1', t.get('initial_target', 0.0)) or 0.0):,.2f}</div></div>
                                <div><div class="pos-k">Conviction</div><div class="pos-v c-cyan">{float(t.get('conviction', 0.0) or 0.0):.1f}/100</div></div>
                                <div><div class="pos-k">RVOL</div><div class="pos-v">{float(t.get('rvol_normalized', t.get('vol_ratio', 0.0)) or 0.0):.2f}x</div></div>
                            </div>
                            <div class="pos-note">
                                <strong>Signal:</strong> {humanize_signal(t.get("orb_signal", ""), t.get("mtf_15m_trend", ""))}<br/>
                                <strong>Guard:</strong> {t.get("trade_management_note") or t.get("headline") or "Active position monitoring."}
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
                if {"date", "equity"}.issubset(eq_df.columns):
                    chart = (
                        alt.Chart(eq_df)
                        .mark_area(
                            line={"color": "#38BDF8", "strokeWidth": 2.4},
                            color=alt.Gradient(
                                gradient="linear",
                                stops=[
                                    alt.GradientStop(color="rgba(56,189,248,0.34)", offset=0),
                                    alt.GradientStop(color="rgba(16,185,129,0.02)", offset=1),
                                ],
                                x1=1, x2=1, y1=1, y2=0,
                            ),
                        )
                        .encode(
                            x=alt.X("date:N", title="Date"),
                            y=alt.Y("equity:Q", title="Equity (₹)", scale=alt.Scale(zero=False)),
                            tooltip=["date", "equity"],
                        )
                        .properties(height=290)
                    )
                    st.altair_chart(chart, use_container_width=True)
                else:
                    st.caption("Equity log missing `date` or `equity`.")
            else:
                st.caption("No daily equity curve points recorded yet.")

    # ----------------------------------------------------------------------
    # TAB 2: TRADE LOG
    # ----------------------------------------------------------------------
    with t_history:
        f1, f2, f3, f4 = st.columns([1.4, 1.1, 1.3, 0.7])
        with f1:
            search_q = st.text_input("Search symbol, sector, or note", placeholder="NIFTYBEES, Banking...", key="search_query")
        with f2:
            quick_f = st.selectbox(
                "Filter",
                ["All Trades", "Open Only", "Settled Only", "Profitable Only", "BUY Only", "SELL (SHORT) Only"],
                key="quick_filter",
            )
        with f3:
            date_enabled = st.checkbox("Filter by date range", value=False, key="date_filter_enabled")
            all_dates = [d for d in (_extract_trade_date(t) for t in trades) if d is not None]
            min_d = min(all_dates) if all_dates else today_ist_date
            max_d = max(all_dates) if all_dates else today_ist_date
            start_d, end_d = (None, None)
            if date_enabled:
                picked = st.date_input("From -> To", value=(min_d, max_d), min_value=min_d, max_value=max(max_d, today_ist_date))
                start_d, end_d = _normalize_date_range(picked)
        with f4:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            if st.button("Reset", use_container_width=True, key="reset_trade_filters"):
                st.session_state.search_query = ""
                st.session_state.quick_filter = "All Trades"
                st.session_state.date_filter_enabled = False
                st.rerun()

        def _keep_trade(t: dict) -> bool:
            is_open = str(t.get("status", "")).upper() == "OPEN"
            act = str(t.get("action", "")).upper()
            pnl_val = float((t.get("unrealized_pnl_inr") if is_open else t.get("pnl_inr")) or 0.0)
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
                hay = " ".join(str(t.get(k, "")) for k in ("symbol", "sector", "headline", "status", "mistake_diagnosis")).lower()
                if search_q.strip().lower() not in hay:
                    return False
            return True

        filtered_trades = [t for t in trades if _keep_trade(t)]
        f_pnl = sum(float((t.get("unrealized_pnl_inr") if str(t.get("status", "")).upper() == "OPEN" else t.get("pnl_inr")) or 0.0) for t in filtered_trades)
        f_settled = [t for t in filtered_trades if str(t.get("status", "")).upper() != "OPEN"]
        f_wins = sum(1 for t in f_settled if float(t.get("pnl_inr", 0.0) or 0.0) > 0)
        f_wr = (f_wins / len(f_settled) * 100.0) if f_settled else 0.0
        f_pnl_c = "c-mint" if f_pnl >= 0 else "c-coral"

        st.markdown(
            f"""
            <div class="summary-strip">
                <div class="summary-grid">
                    <div><div class="summary-k">Matching Trades</div><div class="summary-v">{len(filtered_trades)}</div></div>
                    <div><div class="summary-k">Filtered Net P&amp;L</div><div class="summary-v {f_pnl_c}">{_fmt_inr(f_pnl, signed=True)}</div></div>
                    <div><div class="summary-k">Settled Win Rate</div><div class="summary-v c-cyan">{f_wr:.1f}% ({f_wins}/{len(f_settled)})</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not filtered_trades:
            st.info("No trades match the active filters.")
        elif view_mode == "Table":
            rows = [
                {
                    "Date": str(_extract_trade_date(t) or t.get("date", "")),
                    "Symbol": t.get("symbol", ""),
                    "Side": t.get("action", ""),
                    "Status": t.get("status", ""),
                    "Entry (₹)": float(t.get("entry_price", 0.0) or 0.0),
                    "Exit (₹)": float(t.get("exit_price", 0.0) or 0.0),
                    "P&L (₹)": float((t.get("unrealized_pnl_inr") if str(t.get("status", "")).upper() == "OPEN" else t.get("pnl_inr")) or 0.0),
                    "Hold (m)": int(t.get("hold_minutes", 0) or 0),
                }
                for t in reversed(filtered_trades)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            for t in reversed(filtered_trades[:50]):
                is_open = str(t.get("status", "")).upper() == "OPEN"
                pnl_v = float((t.get("unrealized_pnl_inr") if is_open else t.get("pnl_inr")) or 0.0)
                p_cls = "c-mint" if pnl_v >= 0 else "c-coral"
                diag = t.get("mistake_diagnosis") or t.get("trade_management_note") or ""
                st.markdown(
                    f"""
                    <div class="pos-card">
                        <div class="pos-head">
                            <div>
                                <strong style="color:#FFF;">{t.get('symbol', '')}</strong>
                                <span class="chip" style="margin-left:0.35rem;">{t.get('action', '')}</span>
                                <span class="chip" style="margin-left:0.25rem;">{t.get('status', '')}</span>
                                <span style="font-size:0.75rem; color:#94A3B8; margin-left:0.4rem;">{_extract_trade_date(t) or ''}</span>
                            </div>
                            <div class="mono {p_cls}" style="font-weight:700;">{_fmt_inr(pnl_v, signed=True)} ({float(t.get('pnl_pct', 0.0) or 0.0):+.2f}%)</div>
                        </div>
                        <div class="pos-grid">
                            <div><div class="pos-k">Entry</div><div class="pos-v">₹{float(t.get('entry_price', 0.0) or 0.0):,.2f}</div></div>
                            <div><div class="pos-k">Exit</div><div class="pos-v">₹{float(t.get('exit_price', 0.0) or 0.0):,.2f}</div></div>
                            <div><div class="pos-k">Charges</div><div class="pos-v">₹{float(t.get('charges_inr', 0.0) or 0.0):,.2f}</div></div>
                            <div><div class="pos-k">Hold</div><div class="pos-v">{int(t.get('hold_minutes', 0) or 0)} min</div></div>
                        </div>
                        {f'<div class="pos-note">{diag}</div>' if diag else ''}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ----------------------------------------------------------------------
    # TAB 3: AI TELEMETRY
    # ----------------------------------------------------------------------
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
                arm_rows = [
                    {
                        "Strategy": humanize_arm(k),
                        "Trades": int(v.get("trades", 0) or 0),
                        "Posterior Win %": round(float(v.get("alpha", 1.0) or 1.0) / max(float(v.get("alpha", 1.0) or 1.0) + float(v.get("beta", 1.0) or 1.0), 1e-6) * 100.0, 1),
                        "Net P&L (₹)": float(v.get("net_pnl_inr", 0.0) or 0.0),
                    }
                    for k, v in arms.items()
                ]
                st.dataframe(pd.DataFrame(arm_rows), use_container_width=True, hide_index=True)

            st.markdown("#### Stock Archetype Memory")
            archs = weights.get("archetype_memory", {}) or {}
            if archs:
                arch_rows = [
                    {
                        "Archetype": humanize_archetype(k),
                        "Trades": int(v.get("trades", 0) or 0),
                        "Weighted Wins": round(float(v.get("weighted_wins", 0.0) or 0.0), 2),
                        "Weighted Losses": round(float(v.get("weighted_losses", 0.0) or 0.0), 2),
                        "SL Mult Adj": round(float(v.get("sl_mult_adj", 1.0) or 1.0), 2),
                    }
                    for k, v in archs.items()
                ]
                st.dataframe(pd.DataFrame(arch_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Shadow Ledger (Vetoed Counterfactuals)")
        if shadows:
            sh_df = pd.DataFrame(shadows)
            cols = [c for c in ("date", "symbol", "action", "skip_reason", "shadow_pnl_pct") if c in sh_df.columns]
            st.dataframe(sh_df[cols] if cols else sh_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No shadow setups recorded yet.")

    # ----------------------------------------------------------------------
    # TAB 4: WATCHLIST & RESEARCH (SCOPED SAFELY INSIDE t_watchlist)
    # ----------------------------------------------------------------------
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

            g1, g2 = st.columns([2.6, 1.4])
            with g1:
                st.progress(
                    pct,
                    text=(
                        f"OOS Promotion Gate: **{closed_trades}/{target_trades}** closed ETF rotations "
                        f"({'APPROVED' if approved else 'PAPER_RESEARCH_ONLY'})"
                    ),
                )
            with g2:
                st.caption(f"PF: **{pf_val:.2f}** · Dual-Half Net: **{'PASS' if both_halves else 'FAIL'}**")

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
            c1, c2 = st.columns([3, 1])
            with c1:
                setup_filter = st.radio("Filter", ["All", "BTST (1D)", "SWING (3D)"], horizontal=True, key="swing_watchlist_filter")
            with c2:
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
                    etf_cands = pd.DataFrame(rot_report.get("etf_rotation", {}).get("latest_candidates", []))
                    if not etf_cands.empty:
                        st.dataframe(etf_cands, use_container_width=True, hide_index=True)
                with c2:
                    st.markdown("**Large-Cap Delivery Rotation**")
                    st.json(rot_report.get("large_cap_delivery_rotation", {}).get("promotion_gate", {}))
                    eq_cands = pd.DataFrame(rot_report.get("large_cap_delivery_rotation", {}).get("latest_candidates", []))
                    if not eq_cands.empty:
                        st.dataframe(eq_cands, use_container_width=True, hide_index=True)
            else:
                st.info("Run `python rotation_research.py --period 2y` to generate the OOS rotation report.")

    # ----------------------------------------------------------------------
    # TAB 5: AUDIT & GATES
    # ----------------------------------------------------------------------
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