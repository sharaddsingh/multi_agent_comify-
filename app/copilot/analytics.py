"""Analytics from stored records only. Missing tracking stays unavailable."""
from __future__ import annotations

import json

from .db import CopilotDB


def report(db: CopilotDB, store) -> dict:
    stats = store.stats()
    templates = db.one("SELECT COUNT(*) AS n FROM templates WHERE deleted=0")["n"]
    campaigns = db.query("SELECT status, COUNT(*) AS n FROM campaigns GROUP BY status")
    drafts = db.one("SELECT COUNT(*) AS n FROM generated")["n"]
    approvals = db.query("SELECT status, COUNT(*) AS n FROM approvals GROUP BY status")
    tests = db.query("SELECT status, COUNT(*) AS n FROM test_runs GROUP BY status")
    inbox = db.one("SELECT COUNT(*) AS n FROM inbox_messages")["n"]
    refund_drafts = db.one("SELECT COUNT(*) AS n FROM generated WHERE kind='support_draft'")["n"]
    return {
        "source": "stored_records",
        "communication": {
            "runs": stats["runs"],
            "by_status": stats["by_status"],
            "avg_attempts": stats["avg_attempts"],
            "avg_total_ms": stats["avg_total_ms"],
            "cost_usd": stats["cost_usd"],
            "input_tokens": stats["input_tokens"],
            "output_tokens": stats["output_tokens"],
            "agents": stats["agents"],
        },
        "templates": templates,
        "campaigns": {r["status"]: r["n"] for r in campaigns},
        "support_drafts": refund_drafts,
        "generated": drafts,
        "approvals": {r["status"]: r["n"] for r in approvals},
        "tests": {r["status"]: r["n"] for r in tests},
        "inbox_messages": inbox,
        "unavailable": {
            "open_rate": "No email-open tracking is connected.",
            "click_rate": "No click tracking is connected.",
            "conversion_rate": "No conversion tracking is connected.",
            "revenue": "No revenue source is connected.",
            "customer_acquisition_cost": "No acquisition-cost source is connected.",
            "refund_rate": "No refund-rate source is connected.",
            "roi": "ROI needs revenue and spend from connected sources.",
        },
        "recommendations": _recs(stats, approvals),
        "reports": {
            "daily": _period_note(db, "daily"),
            "weekly": _period_note(db, "weekly"),
            "monthly": _period_note(db, "monthly"),
        },
        "support_trends": _support_trends(db),
        "template_uses": (db.one("SELECT COUNT(*) AS n FROM template_uses") or {"n": 0})["n"],
        "agent_performance": db.query(
            "SELECT agent, COUNT(*) AS n, AVG(duration_ms) AS avg_ms FROM workflow_steps GROUP BY agent"
        ),
        "approval_rate": _approval_rate(approvals),
    }


def _period_note(db: CopilotDB, period: str) -> dict:
    drafts = db.one("SELECT COUNT(*) AS n FROM generated")["n"]
    tests = db.one("SELECT COUNT(*) AS n FROM test_runs")["n"]
    return {"period": period, "generated": drafts, "tests": tests,
            "note": "Counts come from stored records. Open rates and revenue stay unavailable."}


def _support_trends(db: CopilotDB) -> dict:
    rows = db.query("SELECT meta_json FROM generated WHERE kind='support_draft'")
    kinds: dict[str, int] = {}
    for row in rows:
        kind = "unknown"
        try:
            kind = json.loads(row["meta_json"] or "{}").get("kind") or "unknown"
        except json.JSONDecodeError:
            pass
        kinds[kind] = kinds.get(kind, 0) + 1
    return kinds


def _approval_rate(rows: list[dict]) -> dict:
    counts = {r["status"]: r["n"] for r in rows}
    decided = counts.get("approved", 0) + counts.get("rejected", 0)
    return {"approved": counts.get("approved", 0), "rejected": counts.get("rejected", 0),
            "pending": counts.get("pending", 0),
            "rate": round(counts.get("approved", 0) / decided, 3) if decided else None}


def _recs(stats: dict, approvals: list[dict]) -> list[str]:
    out = []
    rejected = (stats.get("by_status") or {}).get("REJECTED", 0)
    if rejected:
        out.append(f"{rejected} message run(s) were rejected. Review the stored reasons before sending similar drafts.")
    pending = next((r["n"] for r in approvals if r["status"] == "pending"), 0)
    if pending:
        out.append(f"{pending} approval(s) are waiting for a person.")
    if not out:
        out.append("No stored bottleneck stands out yet. Metrics that need tracking stay unavailable.")
    return out
