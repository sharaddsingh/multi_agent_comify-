"""Fill, review, approve and send a conversation email draft."""
from __future__ import annotations

import json
import re

from ..mailer import SendError, build_message, email_enabled, send_email
from ..nlp import emails_in
from ..store import now_iso
from . import approvals, knowledge, verify
from .conversation import (
    get_artifact, invalidate_artifact_approvals, list_artifacts, save_state, update_artifact,
)
from .db import CopilotDB, new_id
from .models import ConversationState

PLACEHOLDER = re.compile(r"\{\{\s*([a-z0-9_]+)\s*\}\}")
OPTIONAL = {"customer_name", "recipient_name"}
LABELS = {
    "order_id": "order ID",
    "refund_status": "refund status",
    "refund_amount": "refund amount",
    "processing_time": "processing timeline",
    "processing_timeline": "processing timeline",
    "company_name": "company name",
    "customer_name": "recipient name",
    "recipient_name": "recipient name",
    "amount": "amount",
    "due_date": "due date",
    "otp": "OTP",
    "otp_purpose": "OTP purpose",
    "otp_expiry": "OTP expiry",
    "company_description": "company description",
    "product_name": "product name",
    "sender_name": "sender name",
}
OPEN_STATES = {"NEEDS_INFORMATION", "READY_FOR_REVIEW", "DRAFT", "FAILED", "approval_pending", "draft_prepared"}


def label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " "))


def placeholders(*parts: str) -> list[str]:
    found: list[str] = []
    for part in parts:
        for name in PLACEHOLDER.findall(part or ""):
            if name not in found:
                found.append(name)
    return found


def stored_values(db: CopilotDB, state: ConversationState) -> dict[str, str]:
    values = {k: v for k, v in (state.values or {}).items() if str(v).strip()}
    if state.recipient_name:
        values.setdefault("customer_name", state.recipient_name)
        values.setdefault("recipient_name", state.recipient_name)
    if state.recipient_email:
        values.setdefault("customer_email", state.recipient_email)
    profile = db.one("SELECT name FROM company_profile ORDER BY updated_at DESC")
    if profile and profile.get("name"):
        values.setdefault("company_name", profile["name"])
    for row in db.query("SELECT key, value FROM memory WHERE scope IN ('company', 'founder')"):
        key = (row["key"] or "").strip().lower().replace(" ", "_")
        if key and row.get("value"):
            values.setdefault(key, row["value"])
    for doc in knowledge.retrieve(db, "company profile brand name", 3):
        title = (doc.get("title") or "").lower()
        if "company" in title and doc.get("body"):
            values.setdefault("company_name", doc["body"].splitlines()[0][:120])
    policy = knowledge.retrieve(db, "refund policy processing timeline", 3)
    for doc in policy:
        match = re.search(r"(\d+\s+days?(?:\s+after approval)?)", doc.get("body") or "", re.I)
        if match:
            values.setdefault("processing_time", match.group(1))
            values.setdefault("processing_timeline", match.group(1))
            break
    return values


def extract_values(message: str, missing: list[str] | None = None) -> dict[str, str]:
    text = message or ""
    found: dict[str, str] = {}
    patterns = {
        "customer_name": r"(?:recipient(?:'s)? name|customer name|(?<!company )(?<!product )(?<!sender )(?<!file )name)\s*(?:is|:)\s*([A-Za-z][A-Za-z .'-]{0,60})",
        "order_id": r"(?:order(?:\s*id)?|invoice)\s*(?:is|:|#)?\s*([A-Za-z0-9-]{2,40})",
        "refund_status": r"refund status\s*(?:is|:)\s*([A-Za-z][A-Za-z ]{1,40})",
        "refund_amount": r"(?:refund amount|amount)\s*(?:is|:)\s*((?:rs\.?|inr|₹|\$)?\s?\d[\d,]*(?:\.\d+)?)",
        "processing_time": r"(?:processing (?:timeline|time)|timeline)\s*(?:is|:)\s*([A-Za-z0-9 ,.-]{2,60})",
        "company_name": r"company name\s*(?:is|:)\s*([A-Za-z0-9][A-Za-z0-9 &.'-]{1,80})",
        "amount": r"(?:amount)\s*(?:is|:)\s*((?:rs\.?|inr|₹|\$)?\s?\d[\d,]*(?:\.\d+)?)",
        "due_date": r"due date\s*(?:is|:)\s*([A-Za-z0-9 ,/-]{2,40})",
        "otp_purpose": r"otp purpose\s*(?:is|:)\s*([A-Za-z0-9 ,.-]{2,60})",
        "otp_expiry": r"(?:otp expiry|expires?(?: in)?)\s*(?:is|:)\s*([A-Za-z0-9 ,.-]{2,40})",
        "product_name": r"product name\s*(?:is|:)\s*([A-Za-z0-9][A-Za-z0-9 &.'-]{1,80})",
        "sender_name": r"(?:sender name|my name)\s*(?:is|:)\s*([A-Za-z][A-Za-z .'-]{0,60})",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.I)
        if match:
            found[key] = match.group(1).strip().rstrip(".")
    if "customer_name" in found:
        found["recipient_name"] = found["customer_name"]
    if emails_in(text):
        found["customer_email"] = emails_in(text)[0]
    missing = missing or []
    bare = text.strip()
    if len(missing) == 1 and missing[0] in {"customer_name", "recipient_name"} and re.fullmatch(r"[A-Za-z][A-Za-z .'-]{0,60}", bare):
        found["customer_name"] = bare
        found["recipient_name"] = bare
    if len(missing) == 1 and missing[0] not in found and not emails_in(bare) and 1 < len(bare) < 80:
        if not re.search(r"\b(send|template|approve|reject)\b", bare, re.I):
            found[missing[0]] = bare
    return found


def wants_fill(state: ConversationState, message: str) -> bool:
    if state.current_task != "send_email" or state.status not in OPEN_STATES | {"NEEDS_INFORMATION"}:
        return False
    if re.search(r"\b(create|generate|write|prepare)\b.*\btemplate\b", message or "", re.I):
        return False
    extracted = extract_values(message, state.missing)
    return bool(extracted)


def apply_values(subject: str, body: str, values: dict[str, str]) -> tuple[str, str]:
    def sub(text: str) -> str:
        def replace(match: re.Match) -> str:
            name = match.group(1)
            value = values.get(name) or values.get("recipient_name" if name == "customer_name" else name) or ""
            return value if value else match.group(0)
        return PLACEHOLDER.sub(replace, text or "")
    return sub(subject), sub(body)


def missing_required(subject: str, body: str) -> list[str]:
    return [name for name in placeholders(subject, body) if name not in OPTIONAL]


def review_payload(artifact: dict) -> dict:
    verification = json.loads(artifact.get("verification_json") or "{}")
    missing = json.loads(artifact.get("missing_json") or "[]")
    status = artifact.get("workflow_status") or artifact.get("status") or "DRAFT"
    return {
        "id": artifact["id"],
        "conversation_id": artifact["conversation_id"],
        "recipient_email": artifact.get("recipient_email") or "",
        "recipient_name": artifact.get("recipient_name") or "",
        "subject": artifact.get("subject") or "",
        "body": artifact.get("body") or "",
        "missing": missing,
        "validation_status": verification.get("status") or "not run",
        "verification": verification,
        "workflow_status": status,
        "approval_id": artifact.get("approval_id") or "",
        "send_error": artifact.get("send_error") or "",
        "can_approve": status == "READY_FOR_REVIEW" and not missing and verification.get("status") == "APPROVED",
    }


def prepare_draft(db: CopilotDB, state: ConversationState, artifact: dict, extra: dict | None = None) -> dict:
    values = stored_values(db, state)
    values.update({k: v for k, v in (extra or {}).items() if str(v).strip()})
    state.values = values
    if values.get("customer_name") or values.get("recipient_name"):
        state.recipient_name = values.get("recipient_name") or values.get("customer_name") or state.recipient_name
    source_subject = artifact.get("subject") or ""
    source_body = artifact.get("body") or ""
    if not placeholders(source_subject, source_body) and artifact.get("source_id"):
        template = db.one("SELECT subject, body FROM templates WHERE id=?", (artifact["source_id"],))
        if template and placeholders(template.get("subject") or "", template.get("body") or ""):
            source_subject, source_body = template.get("subject") or source_subject, template.get("body") or source_body
    if not state.recipient_name:
        source_body = re.sub(r"^Hi \{\{\s*customer_name\s*\}\},", "Hi,", source_body, count=1, flags=re.I | re.M)
        source_body = re.sub(r"^Dear \{\{\s*customer_name\s*\}\},", "Hi,", source_body, count=1, flags=re.I | re.M)
    subject, body = apply_values(source_subject, source_body, values)
    if state.recipient_name:
        body = re.sub(r"^Hi,", f"Hi {state.recipient_name},", body, count=1, flags=re.I | re.M)
        if state.recipient_name not in body:
            body = f"Hi {state.recipient_name},\n\n" + body
    missing = missing_required(subject, body)
    if not state.recipient_email:
        missing = ["recipient_email", *missing]
    verification = {}
    status = "NEEDS_INFORMATION" if missing else "DRAFT"
    approval_id = ""
    if not missing:
        verification = verify.verify_draft(
            subject, body, customer_name=state.recipient_name, customer_email=state.recipient_email,
        )
        if verification.get("status") == "APPROVED":
            status = "READY_FOR_REVIEW"
            approval = approvals.request(db, "send_email", artifact["id"], {
                "subject": subject, "body": body, "email": state.recipient_email,
                "recipient_name": state.recipient_name,
            })
            approval_id = approval["id"]
        else:
            status = "DRAFT"
    else:
        invalidate_artifact_approvals(db, artifact["id"])
    updated = update_artifact(
        db, artifact, subject=subject, body=body, recipient_email=state.recipient_email,
        recipient_name=state.recipient_name, status=status, workflow_status=status,
        values_json=json.dumps(values), missing_json=json.dumps(missing),
        verification_json=json.dumps(verification), approval_id=approval_id, send_error="",
    )
    state.selected_artifact_id = updated["id"]
    state.subject = subject
    state.status = status
    state.missing = missing
    state.pending_actions = ["information"] if missing else (["approval"] if status == "READY_FOR_REVIEW" else ["review"])
    save_state(db, state)
    return updated


def ask_missing(artifact: dict, state: ConversationState) -> str:
    missing = state.missing or json.loads(artifact.get("missing_json") or "[]")
    labels = [label(name) for name in missing]
    title = artifact.get("title") or "email template"
    who = state.recipient_email or "the recipient"
    if labels:
        needed = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
        lead = f"I have {who} and the {title}. I still need the {needed} to prepare the final email."
    else:
        lead = "The draft is saved, but it is not ready for approval yet."
    return (
        f"{lead} I will not invent those values.\n\n"
        f"To: {artifact.get('recipient_email') or '(not set)'}\n"
        f"Subject: {artifact.get('subject') or ''}\n\n"
        f"{artifact.get('body') or ''}\n\n"
        "Nothing was sent."
    )


def ready_reply(artifact: dict) -> str:
    return (
        f"To: {artifact.get('recipient_email')}\n"
        f"Subject: {artifact.get('subject')}\n\n"
        f"{artifact.get('body')}\n\n"
        "The email is ready for review. Nothing was sent. Approve and send it from the review card."
    )


def handle_send(db: CopilotDB, state: ConversationState, artifact: dict, message: str) -> dict:
    emails = emails_in(message)
    if emails:
        state.recipient_email = emails[0]
    extracted = extract_values(message, state.missing)
    if extracted.get("recipient_name"):
        state.recipient_name = extracted["recipient_name"]
    updated = prepare_draft(db, state, artifact, extracted)
    review = review_payload(updated)
    if state.status == "NEEDS_INFORMATION":
        reply = ask_missing(updated, state)
    elif state.status == "READY_FOR_REVIEW":
        reply = ready_reply(updated)
    else:
        failed = ", ".join((review.get("verification") or {}).get("failed") or []) or "validation did not pass"
        reply = (
            f"To: {updated.get('recipient_email')}\nSubject: {updated.get('subject')}\n\n{updated.get('body')}\n\n"
            f"Approval is blocked until validation passes. {failed}. Nothing was sent."
        )
    return {"handled": True, "intent": "send", "reply": reply, "artifact": updated,
            "approval_id": updated.get("approval_id") or "", "verification": review.get("verification") or {},
            "email_review": review}


def handle_fill(db: CopilotDB, state: ConversationState, message: str) -> dict:
    artifacts = list_artifacts(db, state.conversation_id, state.user_id)
    artifact = next((row for row in artifacts if row["id"] == state.selected_artifact_id), artifacts[-1] if artifacts else None)
    if not artifact:
        return {"handled": False}
    return handle_send(db, state, artifact, message)


def load_draft(db: CopilotDB, artifact_id: str) -> dict:
    row = db.one("SELECT * FROM conversation_artifacts WHERE id=?", (artifact_id,))
    if not row:
        raise KeyError(artifact_id)
    return row


def edit_draft(db: CopilotDB, artifact_id: str, subject: str, body: str) -> dict:
    artifact = load_draft(db, artifact_id)
    if (artifact.get("workflow_status") or "") == "SENT":
        raise ValueError("This email was already sent.")
    invalidate_artifact_approvals(db, artifact_id)
    state_row = db.one("SELECT * FROM conversations WHERE id=?", (artifact["conversation_id"],))
    state = ConversationState.model_validate(json.loads(state_row["state_json"] or "{}"))
    state.conversation_id = artifact["conversation_id"]
    state.user_id = artifact["user_id"]
    state.recipient_email = artifact.get("recipient_email") or state.recipient_email
    state.recipient_name = artifact.get("recipient_name") or state.recipient_name
    updated = update_artifact(db, artifact, subject=subject, body=body, status="DRAFT", workflow_status="DRAFT", approval_id="")
    # Re-check the edited text itself, not the original template.
    values = json.loads(updated.get("values_json") or "{}")
    subject, body = apply_values(subject, body, values)
    missing = missing_required(subject, body)
    verification = {}
    status = "NEEDS_INFORMATION" if missing else "DRAFT"
    approval_id = ""
    if not missing:
        verification = verify.verify_draft(subject, body, customer_name=state.recipient_name, customer_email=state.recipient_email)
        if verification.get("status") == "APPROVED":
            status = "READY_FOR_REVIEW"
            approval = approvals.request(db, "send_email", artifact_id, {
                "subject": subject, "body": body, "email": state.recipient_email, "recipient_name": state.recipient_name,
            })
            approval_id = approval["id"]
    updated = update_artifact(
        db, updated, subject=subject, body=body, status=status, workflow_status=status,
        missing_json=json.dumps(missing), verification_json=json.dumps(verification), approval_id=approval_id,
    )
    state.status = status
    state.missing = missing
    state.subject = subject
    save_state(db, state)
    return review_payload(updated)


def reject_draft(db: CopilotDB, artifact_id: str, authorized_by: str) -> dict:
    artifact = load_draft(db, artifact_id)
    if artifact.get("approval_id"):
        try:
            approvals.decide(db, artifact["approval_id"], False, authorized_by, json.loads(
                db.one("SELECT content_json FROM approvals WHERE id=?", (artifact["approval_id"],))["content_json"]
            ))
        except ValueError:
            invalidate_artifact_approvals(db, artifact_id)
    updated = update_artifact(db, artifact, status="REJECTED", workflow_status="REJECTED")
    return review_payload(updated)


def approve_and_send(db: CopilotDB, artifact_id: str, authorized_by: str, settings, public_demo: bool = False) -> dict:
    artifact = load_draft(db, artifact_id)
    status = artifact.get("workflow_status") or artifact.get("status")
    if status == "SENT":
        raise ValueError("This email was already sent.")
    missing = json.loads(artifact.get("missing_json") or "[]")
    if missing or missing_required(artifact.get("subject") or "", artifact.get("body") or ""):
        raise ValueError("Approval is blocked while required fields are unresolved.")
    verification = verify.verify_draft(
        artifact.get("subject") or "", artifact.get("body") or "",
        customer_name=artifact.get("recipient_name") or "", customer_email=artifact.get("recipient_email") or "",
    )
    update_artifact(db, artifact, verification_json=json.dumps(verification))
    if verification.get("status") != "APPROVED":
        raise ValueError("Approval is blocked because validation failed.")
    content = {
        "subject": artifact.get("subject") or "",
        "body": artifact.get("body") or "",
        "email": artifact.get("recipient_email") or "",
        "recipient_name": artifact.get("recipient_name") or "",
    }
    if not content["email"]:
        raise ValueError("A recipient email is required.")
    approval_id = artifact.get("approval_id") or ""
    if approval_id:
        approvals.decide(db, approval_id, True, authorized_by, content)
    else:
        created = approvals.request(db, "send_email", artifact_id, content)
        approvals.decide(db, created["id"], True, authorized_by, content)
        approval_id = created["id"]
    approvals.require_approved(db, "send_email", artifact_id, content)
    update_artifact(db, artifact, status="APPROVED", workflow_status="APPROVED", approval_id=approval_id)
    update_artifact(db, artifact, status="SENDING", workflow_status="SENDING")
    delivered = False
    detail = ""
    try:
        if public_demo or not email_enabled(settings):
            raise SendError("Email sending is not configured.")
        send_email(settings, build_message(
            settings, content["email"], content["recipient_name"], authorized_by, content["subject"], content["body"],
        ))
        delivered = True
        detail = "accepted by the mail provider"
    except SendError as exc:
        detail = str(exc)
    final = "SENT" if delivered else "FAILED"
    update_artifact(db, artifact, status=final, workflow_status=final, send_error="" if delivered else detail)
    db.execute(
        "INSERT INTO sent_log (id, channel, target, subject, body, status, approval_id, detail, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (new_id(), "email", content["email"], content["subject"], content["body"],
         "sent" if delivered else "failed", approval_id, detail, now_iso()),
    )
    db.audit("email.sent" if delivered else "email.failed", artifact_id, detail)
    result = review_payload(load_draft(db, artifact_id))
    result["sent"] = delivered
    result["detail"] = detail
    if not delivered:
        raise RuntimeError(detail)
    return result
