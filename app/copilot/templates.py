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


GENERIC_BODY = "Hi {{customer_name}},\n\n{{product_name}}\n\n{{company_name}}"
CLARIFY = ("I could not tell which template you need. Please say the purpose, "
           "for example a customer refund, OTP message, company introduction, or payment reminder.")
INVENTED_OTP = re.compile(r"\b\d{4,8}\b")
INVENTED_TIME = re.compile(r"\b\d+\s*(day|days|hour|hours|week|weeks|business days)\b", re.I)
INVENTED_AMOUNT = re.compile(r"(?:rs\.?|inr|₹|\$)\s?\d", re.I)


def detect_request(request: str) -> dict | None:
    """Return the category and subtype for a template request, or None if it is unclear."""
    low = (request or "").lower()
    checks = [
        ("otp", "customer_support", r"\botp\b|one[- ]time password|verification code"),
        ("payment_reminder", "finance", r"payment.{0,20}remind|remind.{0,20}payment|invoice.{0,12}due"),
        ("overdue", "finance", r"overdue"),
        ("invoice", "finance", r"\binvoice\b"),
        ("payment_failure", "customer_support", r"payment fail"),
        ("refund", "customer_support", r"refund"),
        ("complaint", "customer_support", r"complaint"),
        ("apology", "customer_support", r"apology|\bsorry\b"),
        ("company_introduction", "sales", r"company introduction|introduce (our |the )?company|company intro"),
        ("linkedin", "marketing", r"linkedin"),
        ("newsletter", "marketing", r"newsletter"),
        ("interview_rejection", "hr", r"interview.+(reject|unsuccessful)|(reject|unsuccessful).+interview"),
        ("interview", "hr", r"interview"),
        ("offer", "hr", r"offer letter"),
        ("onboarding", "hr", r"onboarding"),
        ("vendor", "operations", r"vendor"),
        ("sales_introduction", "sales", r"cold|outreach|partnership|sales introduction"),
    ]
    for subtype, category, pattern in checks:
        if re.search(pattern, low):
            return {"subtype": subtype, "category": category}
    return None


def _spec(subtype: str, category: str) -> dict:
    specs = {
        "otp": {
            "name": "OTP message",
            "subject": "Your {{company_name}} verification code",
            "body": ("Hi {{customer_name}},\n\n"
                     "Your one-time password for {{otp_purpose}} is {{otp}}.\n"
                     "This code expires in {{otp_expiry}}.\n\n"
                     "Do not share this OTP with anyone. {{company_name}} will never ask you for this code.\n\n"
                     "{{company_name}}"),
            "tone": "professional",
        },
        "refund": {
            "name": "Customer refund update",
            "subject": "Update on your refund {{order_id}}",
            "body": ("Hi {{customer_name}},\n\n"
                     "Refund status: {{refund_status}}\n"
                     "Order ID: {{order_id}}\n"
                     "Amount: {{refund_amount}}\n"
                     "Timeline: {{processing_time}}\n\n"
                     "I will not invent a completion date. I will write again when there is a verified update.\n\n"
                     "{{company_name}}"),
            "tone": "empathetic",
        },
        "company_introduction": {
            "name": "Company introduction",
            "subject": "Introduction to {{company_name}}",
            "body": ("Hello {{recipient_name}},\n\n"
                     "{{company_name}} {{company_description}}\n\n"
                     "We help with {{product_name}}.\n"
                     "If this is useful, reply and we can share the details you ask for.\n\n"
                     "Regards,\n{{sender_name}}\n{{company_name}}"),
            "tone": "professional",
        },
        "payment_reminder": {
            "name": "Payment reminder",
            "subject": "Invoice {{order_id}} is due",
            "body": ("Hi {{customer_name}},\n\n"
                     "This is a reminder that invoice {{order_id}} for {{amount}} is due on {{due_date}}.\n"
                     "Please reply if you have already paid.\n\n"
                     "{{company_name}}"),
            "tone": "professional",
        },
        "overdue": {
            "name": "Overdue payment notice",
            "subject": "Invoice {{order_id}} is overdue",
            "body": ("Hi {{customer_name}},\n\nInvoice {{order_id}} for {{amount}} was due on {{due_date}} and is overdue.\n"
                     "Please reply with a payment date.\n\n{{company_name}}"),
            "tone": "professional",
        },
        "invoice": {
            "name": "Invoice communication",
            "subject": "Invoice {{order_id}} from {{company_name}}",
            "body": ("Hi {{customer_name}},\n\nPlease find invoice {{order_id}} for {{amount}}, due on {{due_date}}.\n\n"
                     "{{company_name}}"),
            "tone": "professional",
        },
        "payment_failure": {
            "name": "Payment failure",
            "subject": "We could not complete your payment",
            "body": ("Hi {{customer_name}},\n\nWe could not complete the payment for order {{order_id}}.\n"
                     "Please reply if you want help trying again.\n\n{{company_name}}"),
            "tone": "professional",
        },
        "complaint": {
            "name": "Complaint response",
            "subject": "We received your complaint",
            "body": ("Hi {{customer_name}},\n\nThank you for telling us about this. I am looking into order {{order_id}} "
                     "and will write again with a verified update.\n\n{{company_name}}"),
            "tone": "empathetic",
        },
        "apology": {
            "name": "Apology",
            "subject": "An apology from {{company_name}}",
            "body": ("Hi {{customer_name}},\n\nI am sorry for the trouble with order {{order_id}}.\n"
                     "I will not invent a resolution date. I will write again when there is a verified update.\n\n"
                     "{{company_name}}"),
            "tone": "empathetic",
        },
        "linkedin": {
            "name": "LinkedIn update",
            "subject": "",
            "body": "{{company_name}} update: {{product_name}}. {{customer_name}}, this note is a draft for review.",
            "tone": "professional",
        },
        "newsletter": {
            "name": "Newsletter",
            "subject": "{{company_name}} newsletter",
            "body": ("Hi {{customer_name}},\n\nHere is this month's update from {{company_name}} about {{product_name}}.\n\n"
                     "{{company_name}}"),
            "tone": "professional",
        },
        "interview_rejection": {
            "name": "Interview rejection",
            "subject": "Update on your application",
            "body": ("Hi {{customer_name}},\n\nThank you for interviewing for {{product_name}}.\n"
                     "We will not be moving forward at this time.\n\n{{company_name}}"),
            "tone": "professional",
        },
        "interview": {
            "name": "Interview invitation",
            "subject": "Interview invitation from {{company_name}}",
            "body": ("Hi {{customer_name}},\n\nWe would like to invite you to interview for {{product_name}}.\n"
                     "Please reply with a time that suits you.\n\n{{company_name}}"),
            "tone": "warm",
        },
        "offer": {
            "name": "Offer letter draft",
            "subject": "Offer from {{company_name}}",
            "body": ("Hi {{customer_name}},\n\nWe would like to offer you the {{product_name}} role.\n"
                     "This draft needs a person to confirm the terms before it is sent.\n\n{{company_name}}"),
            "tone": "professional",
        },
        "onboarding": {
            "name": "Employee onboarding",
            "subject": "Welcome to {{company_name}}",
            "body": ("Hi {{customer_name}},\n\nWelcome to {{company_name}}. Your first steps for {{product_name}} are below.\n\n"
                     "{{company_name}}"),
            "tone": "warm",
        },
        "vendor": {
            "name": "Vendor communication",
            "subject": "Request from {{company_name}}",
            "body": ("Hello {{customer_name}},\n\n{{company_name}} is writing about {{product_name}}.\n"
                     "Please reply with the details you can confirm.\n\n{{company_name}}"),
            "tone": "professional",
        },
        "sales_introduction": {
            "name": "Sales introduction",
            "subject": "Introduction from {{company_name}}",
            "body": ("Hi {{customer_name}},\n\nI'm writing from {{company_name}} about {{product_name}}.\n"
                     "Would you be open to a short conversation?\n\n{{company_name}}"),
            "tone": "professional",
        },
    }
    item = dict(specs[subtype])
    item["category"] = category
    item["subtype"] = subtype
    return item


def validate_generated(request: str, template: dict) -> list[str]:
    """Return problems if the saved template does not match the requested purpose."""
    detected = detect_request(request)
    problems = []
    text = f"{template.get('subject') or ''}\n{template.get('body') or ''}"
    variables = set(template.get("variables") or variables_in(template.get("subject") or "", template.get("body") or ""))
    if not detected:
        return ["The template purpose is unclear."]
    if template.get("category") != detected["category"]:
        problems.append(f"Category {template.get('category')} does not match {detected['category']}.")
    if (template.get("body") or "").strip() == GENERIC_BODY:
        problems.append("The template reused the generic customer-message body.")
    if INVENTED_OTP.search(text) and detected["subtype"] == "otp":
        problems.append("The OTP template invents a code.")
    if INVENTED_TIME.search(text):
        problems.append("The template invents a processing time.")
    if INVENTED_AMOUNT.search(text):
        problems.append("The template invents an amount.")
    needed = {
        "otp": {"otp", "otp_purpose", "otp_expiry"},
        "refund": {"refund_status", "order_id", "refund_amount", "processing_time"},
        "company_introduction": {"company_name", "company_description", "product_name"},
        "payment_reminder": {"order_id", "amount", "due_date"},
    }.get(detected["subtype"], set())
    missing = sorted(needed - variables)
    if missing:
        problems.append("Missing placeholders: " + ", ".join(missing))
    if detected["subtype"] == "otp" and "do not share" not in text.lower():
        problems.append("The OTP template is missing a security warning.")
    if detected["subtype"] == "refund" and "refund" not in text.lower():
        problems.append("The refund template does not mention the refund.")
    if detected["subtype"] == "company_introduction" and "introduction" not in (template.get("name") or "").lower() and "introduction" not in text.lower():
        problems.append("The company introduction does not introduce the company.")
    if detected["subtype"] == "payment_reminder" and "remind" not in text.lower():
        problems.append("The payment reminder does not remind the customer.")
    return problems


def generate(db: CopilotDB, request: str, category: str = "customer_support") -> dict:
    """Create a reusable template with variables from a founder request. Does not send anything."""
    detected = detect_request(request)
    if not detected:
        raise ValueError(CLARIFY)
    spec = _spec(detected["subtype"], detected["category"])
    draft = {
        "name": spec["name"], "category": spec["category"], "subject": spec["subject"],
        "body": spec["body"], "variables": variables_in(spec["subject"], spec["body"]),
    }
    problems = validate_generated(request, draft)
    if problems:
        raise ValueError("The generated template did not match the request: " + " ".join(problems))
    existing = next((row for row in list_templates(db) if row["name"] == spec["name"]), None)
    if existing and not validate_generated(request, existing):
        return existing
    if existing:
        return update(db, existing["id"], TemplateIn(
            name=spec["name"], category=spec["category"], description=request[:200],
            subject=spec["subject"], body=spec["body"], tone=spec["tone"], channel="email",
        ))
    return save_draft(db, spec["name"], spec["category"], spec["subject"], spec["body"], request[:200])
