"""Human approval bound to the exact content hash. A later edit invalidates it."""
from __future__ import annotations

import json

from ..store import now_iso
from .db import CopilotDB, content_hash, new_id

SENSITIVE = {
    "send_email", "send_campaign", "publish_content", "issue_refund",
    "financial_commitment", "change_policy", "sensitive_customer", "delete_record",
}


def request(db: CopilotDB, action: str, target_id: str, content: dict) -> dict:
    if action not in SENSITIVE:
        raise ValueError(f"Unknown approval action: {action}")
    digest = content_hash(content)
    existing = db.one(
        "SELECT * FROM approvals WHERE action=? AND target_id=? AND status='pending' ORDER BY requested_at DESC",
        (action, target_id),
    )
    if existing and existing["content_hash"] == digest:
        return existing
    if existing:
        db.execute("UPDATE approvals SET status='invalidated' WHERE id=?", (existing["id"],))
    aid = new_id()
    db.execute(
        """INSERT INTO approvals (id, action, target_id, content_hash, content_json, status, requested_at, previous_hash)
           VALUES (?,?,?,?,?,?,?,?)""",
        (aid, action, target_id, digest, json.dumps(content, ensure_ascii=False), "pending", now_iso(),
         existing["content_hash"] if existing else None),
    )
    db.audit("approval.request", aid, action)
    return db.one("SELECT * FROM approvals WHERE id=?", (aid,))


def decide(db: CopilotDB, approval_id: str, confirm: bool, authorized_by: str, current_content: dict | None = None) -> dict:
    row = db.one("SELECT * FROM approvals WHERE id=?", (approval_id,))
    if not row:
        raise KeyError(approval_id)
    if row["status"] != "pending":
        raise ValueError(f"This approval is {row['status']}.")
    if not authorized_by.strip():
        raise ValueError("Approval needs the name of the person authorising it.")
    if current_content is not None and content_hash(current_content) != row["content_hash"]:
        db.execute("UPDATE approvals SET status='invalidated', decided_at=? WHERE id=?", (now_iso(), approval_id))
        raise ValueError("The content changed after approval was requested. Review the new version.")
    status = "approved" if confirm else "rejected"
    db.execute(
        "UPDATE approvals SET status=?, decided_by=?, decided_at=? WHERE id=?",
        (status, authorized_by.strip(), now_iso(), approval_id),
    )
    db.audit("approval." + status, approval_id, authorized_by)
    return db.one("SELECT * FROM approvals WHERE id=?", (approval_id,))


def require_approved(db: CopilotDB, action: str, target_id: str, content: dict) -> dict:
    digest = content_hash(content)
    row = db.one(
        "SELECT * FROM approvals WHERE action=? AND target_id=? AND status='approved' ORDER BY decided_at DESC",
        (action, target_id),
    )
    if not row:
        raise PermissionError("This action needs a person's approval first.")
    if row["content_hash"] != digest:
        db.execute("UPDATE approvals SET status='invalidated' WHERE id=?", (row["id"],))
        raise PermissionError("The content changed after it was approved. Approve the new version.")
    return row


def list_approvals(db: CopilotDB, status: str = "") -> list[dict]:
    if status:
        return db.query("SELECT * FROM approvals WHERE status=? ORDER BY requested_at DESC", (status,))
    return db.query("SELECT * FROM approvals ORDER BY requested_at DESC LIMIT 100")
