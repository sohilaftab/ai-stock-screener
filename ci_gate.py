"""
Minimal deterministic CI gate for ai-stock-screener (read-only).

Checks:
1. Syntax/compile check on core research & UI modules.
2. JSON integrity check on portfolio_state.json / trade_history.json (if present).
3. OOS promotion gate check from backtest_output/rotation_report.json.
4. Optional NSE headline risk check via --with-news.
5. Optional Telegram alert on WARN/BLOCK if TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID are set.
"""
from __future__ import annotations

import argparse
import json
import os
import py_compile
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from quant_gates import live_execution_gate_status


def check_compile(repo_dir: Path, files: list[str]) -> list[str]:
    failures = []
    for name in files:
        p = repo_dir / name
        if p.exists():
            try:
                py_compile.compile(str(p), doraise=True)
            except Exception as exc:
                failures.append(f"{name}: {exc}")
    return failures


def check_json_integrity(repo_dir: Path, files: list[str]) -> list[str]:
    issues = []
    for name in files:
        p = repo_dir / name
        if p.exists():
            try:
                json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                issues.append(f"corrupt_{name}: {exc}")
    return issues


def fetch_news_flags(timeout_s: float = 5.0) -> dict:
    url = "https://news.google.com/rss/search?q=NSE+Nifty+STT+SEBI+India+markets&hl=en-IN&gl=IN&ceid=IN:en"
    risky_kw = ("ban", "circuit", "tax", "stt", "sebi clamp", "fraud", "halt", "war")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            root = ET.fromstring(resp.read())
        headlines = [(i.findtext("title") or "").strip() for i in root.findall(".//item")[:5]]
        headlines = [h for h in headlines if h]
        flags = [h for h in headlines if any(k in h.lower() for k in risky_kw)]
        return {"ok": True, "count": len(headlines), "risk_hits": flags}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "risk_hits": []}


def send_telegram_alert(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not (token and chat_id):
        return False
    try:
        body = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5):
            return True
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimal deterministic CI gate")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="backtest_output")
    ap.add_argument("--with-news", action="store_true", help="Include optional Google News RSS check")
    args = ap.parse_args()

    repo_dir = Path(args.repo).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "rotation_report.json"

    compile_errs = check_compile(
        repo_dir,
        ["quant_gates.py", "rotation_research.py", "swing_candidates.py", "app.py"],
    )
    ledger_errs = check_json_integrity(repo_dir, ["portfolio_state.json", "trade_history.json"])
    gate = live_execution_gate_status(str(report_path), str(repo_dir / "portfolio_state.json"))
    news = fetch_news_flags() if args.with_news else None

    if compile_errs or ledger_errs:
        decision = "BLOCKED"
    elif not gate.get("live_allowed", False):
        decision = "PAPER_RESEARCH_ONLY"
    else:
        decision = "READY_FOR_PAPER_SHADOW"

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "compile_failures": compile_errs,
        "ledger_errors": ledger_errs,
        "execution_gate": gate,
        "news_check": news,
    }

    out_file = out_dir / "ci_gate_status.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

    if decision == "BLOCKED":
        send_telegram_alert(f"[PulseAI CI] BLOCKED: compile={compile_errs}, ledger={ledger_errs}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
