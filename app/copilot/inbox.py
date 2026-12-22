"""Inbox intelligence. SMTP cannot read mail; Gmail API is used only when configured."""
from __future__ import annotations

import base64
import json
import os
import re

import httpx

from ..config import get_settings
from ..mailer import SendError, build_message, email_enabled, send_email
from ..store import now_iso
from . import approvals, knowledge, support, verify
from .db import CopilotDB, new_id
from .models import AgentResult, InboxIngest, SupportDraftIn

INTENTS = [
    ("refund", r"refund|paisa wapas|money back"),
    ("complaint", r"complain|angry|not happy|shikayat|broken"),
    ("sales", r"price|quote|buy|demo|interested"),
    ("partnership", r"partner|collaborat|introduc"),
    ("internal", r"standup|internal|team meeting"),
]


def gmail_status() -> dict:
    configured = bool(os.getenv("GMAIL_CLIENT_ID") and os.getenv("GMAIL_CLIENT_SECRET") and os.getenv("GMAIL_REFRESH_TOKEN"))
    return {
        "available": configured,
        "provider": "gmail_api",
        "note": "This functionality is not added yet."
        if not configured else "Gmail API credentials are present. Sync imports messages only after a successful authorised fetch.",
        "setup": "Upload company knowledge on the Knowledge page. Inbox reading stays unavailable until Gmail API credentials are given.",
    }


def classify(text: str) -> str:
    low = text.lower()
    for name, pattern in INTENTS:
        if re.search(pattern, low):
            return name
    return "other"


def ingest(db: CopilotDB, item: InboxIngest, gmail_id: str = "") -> dict:
    intent = classify(item.subject + " " + item.body)
    mid = new_id()
    thread = item.thread_id or mid
    db.execute(
        """INSERT INTO inbox_messages (id, thread_id, sender, subject, body, intent, status, created_at, gmail_id)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (mid, thread, item.sender, item.subject, item.body, intent, "unread", now_iso(), gmail_id),
    )
    return db.one("SELECT * FROM inbox_messages WHERE id=?", (mid,))


def thread(db: CopilotDB, thread_id: str) -> list[dict]:
    return db.query("SELECT * FROM inbox_messages WHERE thread_id=? ORDER BY created_at", (thread_id,))


def unanswered(db: CopilotDB) -> list[dict]:
    return db.query("SELECT * FROM inbox_messages WHERE status IN ('unread','classified','drafted') ORDER BY created_at")


def _access_token() -> str:
    resp = httpx.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": os.getenv("GMAIL_CLIENT_ID", ""),
            "client_secret": os.getenv("GMAIL_CLIENT_SECRET", ""),
            "refresh_token": os.getenv("GMAIL_REFRESH_TOKEN", ""),
            "grant_type": "refresh_token",
        },
        timeout=20,
    )
    resp.raise_for_status()
    token = resp.json().get("access_token")
    if not token:
        raise RuntimeError("Gmail token response had no access_token.")
    return token


def _decode(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode()).decode("utf-8", errors="replace")


def _body_from_payload(payload: dict) -> str:
    if payload.get("body", {}).get("data"):
        return _decode(payload["body"]["data"])
    for part in payload.get("parts") or []:
        if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
            return _decode(part["body"]["data"])
        nested = _body_from_payload(part)
        if nested:
            return nested
    return ""


def sync_gmail(db: CopilotDB) -> dict:
    status = gmail_status()
    if not status["available"]:
        return {**status, "imported": 0}
    try:
        token = _access_token()
        headers = {"Authorization": f"Bearer {token}"}
        listed = httpx.get(
            "https://gmail.googleapis.com/gmail/v1/users/me/messages",
            params={"maxResults": 20, "q": "in:inbox"},
            headers=headers, timeout=20,
        )
        listed.raise_for_status()
        imported = 0
        for item in listed.json().get("messages") or []:
            gid = item["id"]
            if db.one("SELECT id FROM inbox_messages WHERE gmail_id=?", (gid,)):
                continue
            full = httpx.get(
                f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{gid}",
                params={"format": "full"}, headers=headers, timeout=20,
            )
            full.raise_for_status()
            payload = full.json()
            hdrs = {h["name"].lower(): h["value"] for h in payload.get("payload", {}).get("headers") or []}
            body = _body_from_payload(payload.get("payload") or {}) or payload.get("snippet") or "(empty)"
            ingest(db, InboxIngest(
                sender=hdrs.get("from", "unknown"),
                subject=hdrs.get("subject", ""),
                body=body[:8000],
                thread_id=payload.get("threadId") or gid,
            ), gmail_id=gid)
            imported += 1
        return {**status, "imported": imported, "note": f"Imported {imported} message(s) from Gmail."}
    except Exception as exc:  # noqa: BLE001
        return {**status, "available": True, "imported": 0,
                "note": f"Gmail fetch failed ({type(exc).__name__}). No messages were imported."}


def draft_reply(db: CopilotDB, message_id: str, task_id: str, llm=None) -> AgentResult:
    msg = db.one("SELECT * FROM inbox_messages WHERE id=?", (message_id,))
    if not msg:
        raise KeyError(message_id)
    history = thread(db, msg["thread_id"])
    policies = knowledge.retrieve(db, msg["subject"] + " " + msg["body"], 3)
    name = (msg["sender"].split("<")[0].strip() or "there").split()[0]
    email_match = re.search(r"[\w.+-]+@[\w.-]+", msg["sender"])
    email = email_match.group(0) if email_match else ""
    situation = f"{msg['subject']}\n{msg['body']}\nPrevious messages: {len(history)}"
    if msg["intent"] in {"refund", "complaint"} and email:
        drafted = support.draft(db, SupportDraftIn(
            situation=situation, customer_name=name.title(), customer_email=email,
            order_id="", refund_amount="", kind=support.classify(situation),
        ), task_id, llm=llm)
        if drafted.status == "needs_input":
            body = (
                f"Hi {name},\n\nThank you for your message about {msg['subject'] or msg['intent']}. "
                "I have read the thread and need the missing order or account details before I can draft a complete reply. "
                "I will not confirm any refund, price or date that is not verified."
            )
            verification = verify.verify_draft(msg["subject"] or "Re: your message", body, customer_name=name,
                                               customer_email=email, sources=policies)
            drafted = AgentResult(agent="Email intelligence", task_id=task_id, status="needs_input",
                                  input_summary=msg["subject"] or msg["sender"],
                                  output={"message_id": message_id, "intent": msg["intent"], "draft": body,
                                          "thread_length": len(history), "auto_replied": False,
                                          "missing": drafted.output.get("missing"), "verification": verification},
                                  uncertainty="Critical details are missing.")
        else:
            drafted.output["message_id"] = message_id
            drafted.output["draft"] = drafted.output.get("body")
            drafted.output["thread_length"] = len(history)
            drafted.output["auto_replied"] = False
            drafted.agent = "Email intelligence"
    else:
        body = (
            f"Hi {name},\n\nThank you for your message about {msg['subject'] or msg['intent']}. "
            "I have read the thread and will not confirm any refund, price or date that is not verified.\n\n"
            "Please tell me if I have missed a detail."
        )
        verification = verify.verify_draft(f"Re: {msg['subject']}", body, customer_name=name, customer_email=email,
                                           sources=policies)
        approval = approvals.request(db, "sensitive_customer", message_id, {"body": body, "email": email})
        drafted = AgentResult(agent="Email intelligence", task_id=task_id, status="ok",
                              input_summary=msg["subject"] or msg["sender"],
                              output={"message_id": message_id, "intent": msg["intent"], "draft": body,
                                      "thread_length": len(history), "auto_replied": False,
                                      "verification": verification, "approval_id": approval["id"]},
                              sources=[{"id": p["id"], "title": p["title"], "kind": p.get("source_kind", "company")} for p in policies],
                              uncertainty="The reply is a draft. It is not sent until a person approves it.")
    db.execute("UPDATE inbox_messages SET status=?, draft_json=? WHERE id=?",
               ("drafted", json.dumps({"body": drafted.output.get("draft") or drafted.output.get("body"),
                                       "history": len(history), "approval_id": drafted.output.get("approval_id")}),
                message_id))
    return drafted


def send_approved(db: CopilotDB, message_id: str, authorized_by: str) -> dict:
    msg = db.one("SELECT * FROM inbox_messages WHERE id=?", (message_id,))
    if not msg:
        raise KeyError(message_id)
    draft = json.loads(msg["draft_json"] or "{}")
    body = draft.get("body") or ""
    email_match = re.search(r"[\w.+-]+@[\w.-]+", msg["sender"])
    if not email_match:
        raise ValueError("The stored message has no recipient email.")
    content = {"body": body, "email": email_match.group(0)}
    # Support drafts store approval against generated id; inbox drafts store against message id.
    try:
        approvals.require_approved(db, "sensitive_customer", message_id, content)
    except PermissionError:
        generated = db.one("SELECT id, title, body, meta_json FROM generated WHERE kind='support_draft' ORDER BY created_at DESC")
        if not generated:
            raise
        meta = json.loads(generated["meta_json"] or "{}")
        approvals.require_approved(db, "sensitive_customer", generated["id"],
                                   {"subject": generated["title"], "body": generated["body"], "email": meta.get("email")})
        body = generated["body"]
    settings = get_settings()
    delivered = False
    detail = "Saved to outbox because SMTP is not configured."
    if email_enabled(settings):
        try:
            send_email(settings, build_message(settings, email_match.group(0), "", "Support", f"Re: {msg['subject']}", body))
            delivered = True
            detail = "Sent over SMTP after approval."
        except SendError as exc:
            raise RuntimeError(str(exc)) from exc
    sid = new_id()
    db.execute(
        "INSERT INTO sent_log (id, channel, target, subject, body, status, approval_id, detail, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (sid, "email", email_match.group(0), msg["subject"], body, "sent" if delivered else "authorized",
         draft.get("approval_id"), detail, now_iso()),
    )
    db.execute("UPDATE inbox_messages SET status=?, sent_at=? WHERE id=?", ("sent" if delivered else "authorized", now_iso(), message_id))
    db.audit("inbox.send", message_id, authorized_by)
    return {"sent": delivered, "status": "sent" if delivered else "authorized", "detail": detail, "authorized_by": authorized_by}
