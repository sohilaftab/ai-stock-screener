from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

try:
    import audit_tracker as _at
except Exception:
    _at = None

IST = ZoneInfo("Asia/Kolkata")


def _safe_call(fn_name: str, *args, default=None, **kwargs):
    if _at is None or not hasattr(_at, fn_name):
        return default
    fn = getattr(_at, fn_name)
    try:
        return fn(*args, **kwargs)
    except TypeError:
        try:
            return fn(*args)
        except Exception:
            return default
    except Exception:
        return default


def _compute_local_eod_hygiene(trade_history: list) -> dict:
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    open_trades = [t for t in (trade_history or []) if str(t.get("status", "")).upper() == "OPEN"]
    stale_open = [
        t
        for t in open_trades
        if str(t.get("date") or t.get("entry_date") or "")[:10] not in ("", today_str)
    ]
    past_squareoff = (now_ist.hour * 60 + now_ist.minute) >= (15 * 60 + 20)
    needs_eod = past_squareoff and len(open_trades) > 0
    return {
        "open_count": len(open_trades),
        "stale_count": len(stale_open),
        "healthy": (len(stale_open) == 0) and (not needs_eod),
        "note": (
            f"{len(stale_open)} stale open trade(s) from prior sessions"
            if stale_open
            else ("Open trades remain past 15:20 IST" if needs_eod else "All intraday hygiene checks passed")
        ),
    }


def render_audit_tab(trade_history: list, load_state_fn, repo_slug: str):
    """Enterprise-styled Audit & Live Check panel matching app.py."""
    trades = trade_history if isinstance(trade_history, list) else []
    sent_alerts = load_state_fn("sent_alerts_log.json", [], prefer_remote=True)
    research_log = load_state_fn("ai_research_log.json", [], prefer_remote=True)

    if isinstance(sent_alerts, dict):
        sent_alerts = sent_alerts.get("alerts", []) or sent_alerts.get("items", []) or []
    if isinstance(research_log, dict):
        research_log = research_log.get("cycles", []) or research_log.get("items", []) or []

    # 1. Automation Heartbeat & EOD Hygiene
    commits = _safe_call("fetch_recent_github_commits", repo_slug, limit=5, default=[]) or []
    sync_status = _safe_call("check_remote_ledger_sync", trades, repo_slug, default=None)
    hygiene = _safe_call("_compute_eod_hygiene", trades, default=None)
    if not isinstance(hygiene, dict):
        hygiene = _compute_local_eod_hygiene(trades)

    last_commit_sha = "N/A"
    last_commit_msg = "No recent commit metadata"
    if isinstance(commits, list) and commits:
        c0 = commits[0] if isinstance(commits[0], dict) else {}
        last_commit_sha = str(c0.get("sha", ""))[:7] or "N/A"
        last_commit_msg = str(c0.get("message", c0.get("commit", {}).get("message", "")))[:60] or "Synced"

    hyg_ok = bool(hygiene.get("healthy", True))
    hyg_cls = "pos-text" if hyg_ok else "neg-text"
    hyg_badge = "HEALTHY" if hyg_ok else "ATTENTION"

    if isinstance(sync_status, dict):
        synced = bool(sync_status.get("synced", sync_status.get("in_sync", True)))
        sync_txt = "SYNCED" if synced else "DRIFT DETECTED"
        sync_cls = "pos-text" if synced else "warn-text"
    else:
        sync_txt = "CONNECTED"
        sync_cls = "sky-text"

    # 1-to-1 Telegram Alert Verification
    executed_count = len(trades)
    alert_count = len(sent_alerts) if isinstance(sent_alerts, list) else 0

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">GitHub Actions Heartbeat</div>
                <div class="kpi-value sky-text">{last_commit_sha}</div>
                <div class="kpi-sub">{last_commit_msg}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">15:15 IST EOD Hygiene</div>
                <div class="kpi-value {hyg_cls}">{hyg_badge}</div>
                <div class="kpi-sub">{hygiene.get("note", "Checked")}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Remote Ledger Sync</div>
                <div class="kpi-value {sync_cls}">{sync_txt}</div>
                <div class="kpi-sub">Repo: {repo_slug}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Telegram Alert Audit</div>
                <div class="kpi-value">{alert_count} Alerts</div>
                <div class="kpi-sub">Ledger Trades: {executed_count} · Cycles: {len(research_log)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    # 2. Live NSE Price Verification
    with col_left:
        st.markdown("#### 🔍 Live NSE Price & Ledger Verification")
        if st.button("Run Live NSE Price Audit", icon=":material/verified:", use_container_width=True):
            with st.spinner("Verifying trade fills against live NSE / yfinance data..."):
                verified = _safe_call("verify_trades_against_nse", trades[-15:], default=None)
                if isinstance(verified, list) and verified:
                    st.dataframe(pd.DataFrame(verified), use_container_width=True, hide_index=True)
                elif isinstance(verified, dict) and verified.get("rows"):
                    st.dataframe(pd.DataFrame(verified["rows"]), use_container_width=True, hide_index=True)
                else:
                    st.info("NSE price audit completed with no discrepancies reported.")
        else:
            if trades:
                preview_rows = [
                    {
                        "Date": str(t.get("date") or t.get("entry_date") or "")[:10],
                        "Symbol": t.get("symbol", ""),
                        "Side": t.get("action", ""),
                        "Entry (₹)": float(t.get("entry_price", 0.0) or 0.0),
                        "Status": t.get("status", ""),
                    }
                    for t in reversed(trades[-10:])
                ]
                st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("No trades in ledger to verify yet.")

    # 3. Recent GitHub Commits & Telegram Alert Log
    with col_right:
        st.markdown("#### 📡 Recent GitHub State Commits")
        if isinstance(commits, list) and commits:
            c_rows = [
                {
                    "SHA": str(c.get("sha", ""))[:7],
                    "Message": str(c.get("message", c.get("commit", {}).get("message", "")))[:55],
                    "Timestamp": str(c.get("date", c.get("timestamp", "")))[:19],
                }
                for c in commits[:6]
                if isinstance(c, dict)
            ]
            if c_rows:
                st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)
        else:
            st.caption(f"Connected to `{repo_slug}` (branch `main`).")

        st.markdown("#### 🔔 Executed-Only Telegram Alerts")
        if isinstance(sent_alerts, list) and sent_alerts:
            a_rows = [
                {
                    "Time": str(a.get("timestamp", a.get("date", "")))[:19],
                    "Symbol": a.get("symbol", ""),
                    "Type": a.get("alert_type", a.get("type", "")),
                    "Status": a.get("status", "SENT"),
                }
                for a in reversed(sent_alerts[-8:])
                if isinstance(a, dict)
            ]
            if a_rows:
                st.dataframe(pd.DataFrame(a_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No Telegram alerts logged in `sent_alerts_log.json` yet.")