"""Reusable template library with versions, variables and deterministic checks."""
from __future__ import annotations

import json
import re

from ..store import now_iso
from .db import CopilotDB, new_id
from .models import TemplateIn

VAR_RE = re.compile(r"\{\{\s*([a-z0-9_]+)\s*\}\}")
BAD_PLACEHOLDER = re.compile(r"\[[A-Za-z][A-Za-z _]*\]|\{[a-z0-9_]+\}|<[A-Z_]{3,}>|\bTODO\b|\bTBD\b")
PROMISE_RE = re.compile(r"\b(guarantee[d]?|100%|risk[- ]free|refund(ed)? (today|immediately)|money has been refunded)\b", re.I)
LINK_RE = re.compile(r"https?://[^\s)]+")


def variables_in(*parts: str) -> list[str]:
    found: list[str] = []
    for part in parts:
        for name in VAR_RE.findall(part or ""):
            if name not in found:
                found.append(name)
    return found


def missing_variables(template: dict, values: dict[str, str]) -> list[str]:
    needed = json.loads(template["variables_json"]) if isinstance(template["variables_json"], str) else template["variables_json"]
    return [name for name in needed if not str(values.get(name, "")).strip()]


def fill(template: dict, values: dict[str, str]) -> dict:
    missing = missing_variables(template, values)
    def sub(text: str) -> str:
        return VAR_RE.sub(lambda m: values.get(m.group(1), m.group(0)), text or "")
    return {"subject": sub(template.get("subject") or ""), "body": sub(template["body"]), "missing": missing}


def check_text(subject: str, body: str, policy_text: str = "") -> list[dict]:
    issues = []
    text = f"{subject}\n{body}"
    leftover = VAR_RE.findall(text)
    if leftover:
        issues.append({"code": "MISSING_VARIABLE", "message": "Unfilled variables: " + ", ".join(sorted(set(leftover)))})
    for match in BAD_PLACEHOLDER.finditer(text):
        issues.append({"code": "BAD_PLACEHOLDER", "message": f"Incorrect placeholder: {match.group(0)}"})
    if PROMISE_RE.search(text):
        issues.append({"code": "UNSUPPORTED_PROMISE", "message": "The text makes a promise that needs verified evidence."})
    if re.search(r"\b((has been|was|is) refunded|money (has been|was) returned|refund(ed)? (today|already))\b", text, re.I):
        issues.append({"code": "REFUND_CLAIM", "message": "Do not claim a refund was completed without verified transaction evidence."})
    for url in LINK_RE.findall(text):
        if " " in url or "." not in url:
            issues.append({"code": "BROKEN_LINK", "message": f"Link looks broken: {url}"})
    if policy_text and "refund" in text.lower() and "day" in policy_text.lower():
        pass
    sentences = [s.strip().lower() for s in re.split(r"[.!?]\s+", body) if len(s.strip()) > 25]
    if len(sentences) != len(set(sentences)):
        issues.append({"code": "DUPLICATE_CONTENT", "message": "The same sentence is repeated."})
    return issues


def _row(db: CopilotDB, tid: str) -> dict:
    row = db.one("SELECT * FROM templates WHERE id=? AND deleted=0", (tid,))
    if not row:
        raise KeyError(tid)
    row["variables"] = json.loads(row["variables_json"])
    return row


def list_templates(db: CopilotDB, q: str = "", category: str = "") -> list[dict]:
    rows = db.query("SELECT * FROM templates WHERE deleted=0 ORDER BY updated_at DESC")
    out = []
    for row in rows:
        if category and row["category"] != category:
            continue
        blob = f"{row['name']} {row['category']} {row['description']} {row['body']}".lower()
        if q and q.lower() not in blob:
            continue
        row["variables"] = json.loads(row["variables_json"])
        out.append(row)
    return out


def create(db: CopilotDB, item: TemplateIn) -> dict:
    tid, now = new_id(), now_iso()
    variables = variables_in(item.subject, item.body)
    db.execute(
        """INSERT INTO templates (id, name, category, description, subject, body, variables_json, tone, channel, version, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (tid, item.name, item.category, item.description, item.subject, item.body, json.dumps(variables),
         item.tone, item.channel, 1, now, now),
    )
    db.execute(
        "INSERT INTO template_versions (template_id, version, subject, body, variables_json, created_at) VALUES (?,?,?,?,?,?)",
        (tid, 1, item.subject, item.body, json.dumps(variables), now),
    )
    db.audit("template.create", tid, item.name)
    return _row(db, tid)


def update(db: CopilotDB, tid: str, item: TemplateIn) -> dict:
    current = _row(db, tid)
    version, now = current["version"] + 1, now_iso()
    variables = variables_in(item.subject, item.body)
    db.execute(
        """UPDATE templates SET name=?, category=?, description=?, subject=?, body=?, variables_json=?, tone=?, channel=?, version=?, updated_at=?
           WHERE id=?""",
        (item.name, item.category, item.description, item.subject, item.body, json.dumps(variables),
         item.tone, item.channel, version, now, tid),
    )
    db.execute(
        "INSERT INTO template_versions (template_id, version, subject, body, variables_json, created_at) VALUES (?,?,?,?,?,?)",
        (tid, version, item.subject, item.body, json.dumps(variables), now),
    )
    db.audit("template.update", tid, f"v{version}")
    return _row(db, tid)


def duplicate(db: CopilotDB, tid: str) -> dict:
    current = _row(db, tid)
    return create(db, TemplateIn(
        name=current["name"] + " copy", category=current["category"], description=current["description"] or "",
        subject=current["subject"] or "", body=current["body"], tone=current["tone"] or "professional",
        channel=current["channel"] or "email",
    ))


def versions(db: CopilotDB, tid: str) -> list[dict]:
    _row(db, tid)
    return db.query("SELECT version, subject, body, variables_json, created_at FROM template_versions WHERE template_id=? ORDER BY version", (tid,))


def compare(db: CopilotDB, tid: str, left: int, right: int) -> dict:
    rows = {r["version"]: r for r in versions(db, tid)}
    if left not in rows or right not in rows:
        raise KeyError("version")
    return {"left": rows[left], "right": rows[right],
            "subject_changed": rows[left]["subject"] != rows[right]["subject"],
            "body_changed": rows[left]["body"] != rows[right]["body"]}


def delete(db: CopilotDB, tid: str, confirm: bool) -> None:
    if not confirm:
        raise ValueError("Delete needs confirmation.")
    _row(db, tid)
    db.execute("UPDATE templates SET deleted=1, updated_at=? WHERE id=?", (now_iso(), tid))
    db.audit("template.delete", tid)


def reuse(db: CopilotDB, tid: str, values: dict[str, str]) -> dict:
    row = _row(db, tid)
    filled = fill(row, values)
    filled["issues"] = check_text(filled["subject"], filled["body"])
    filled["template_id"] = tid
    db.execute("INSERT INTO template_uses (id, template_id, used_at) VALUES (?,?,?)",
               (new_id(), tid, now_iso()))
    return filled


def save_draft(db: CopilotDB, name: str, category: str, subject: str, body: str, description: str = "") -> dict:
    return create(db, TemplateIn(name=name, category=category, description=description, subject=subject, body=body))


def generate(db: CopilotDB, request: str, category: str = "customer_support") -> dict:
    """Create a reusable template with variables from a founder request. Does not send anything."""
    low = request.lower()
    if "payment" in low and "remind" in low:
        category, subject, body = "finance", "Invoice {{order_id}} is due", (
            "Hi {{customer_name}},\n\nThis is a reminder that invoice {{order_id}} for {{refund_amount}} is due. "
            "Please reply if you have already paid.\n\n{{company_name}}")
    elif "linkedin" in low:
        category, subject, body = "marketing", "", (
            "{{company_name}} update: {{product_name}}. {{customer_name}}, this note is a draft for review.")
    elif "interview" in low:
        category, subject, body = "hr", "Interview invitation from {{company_name}}", (
            "Hi {{customer_name}},\n\nWe would like to invite you to interview for {{product_name}}. "
            "Please reply with a time that suits you.\n\n{{company_name}}")
    elif "cold" in low or "outreach" in low or "partnership" in low:
        category, subject, body = "sales", "Introduction from {{company_name}}", (
            "Hi {{customer_name}},\n\nI'm writing from {{company_name}} about {{product_name}}. "
            "Would you be open to a short conversation?\n\n{{company_name}}")
    elif "refund" in low:
        category, subject, body = "customer_support", "Update on your refund {{order_id}}", (
            "Hi {{customer_name}},\n\nYour refund for order {{order_id}} is still being processed. "
            "I do not have a confirmed completion date yet.\n\n{{company_name}}")
    else:
        subject, body = "Message from {{company_name}}", (
            "Hi {{customer_name}},\n\n{{product_name}}\n\n{{company_name}}")
    name = {
        "finance": "Payment reminder",
        "marketing": "LinkedIn update",
        "hr": "Interview invitation",
        "sales": "Sales introduction",
        "customer_support": "Customer refund update" if "refund" in low else "Customer message",
    }.get(category, "Customer message")
    existing = next((row for row in list_templates(db) if row["name"] == name), None)
    if existing:
        return existing
    return save_draft(db, name, category, subject, body, request[:200])
