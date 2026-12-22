"""Persistent chat state: turns, generated artifacts, and the current workflow."""
from __future__ import annotations

import json
import re

from ..nlp import emails_in
from ..store import now_iso
from . import approvals, verify
from .db import CopilotDB, new_id
from .models import ConversationArtifact, ConversationState

REFERENCE = re.compile(r"\b(it|this|that|same|above|previous|first|second|earlier)\b", re.I)
SEND = re.compile(r"\b(send|email|mail|bhej)\b", re.I)
EDIT = re.compile(
    r"make it shorter|make it more professional|add a greeting|change (?:the |its )?subject|"
    r"\bshorter\b|\bmore professional\b",
    re.I,
)
PLACEHOLDER = re.compile(r"\{\{\s*([a-z0-9_]+)\s*\}\}")


def open_session(db: CopilotDB, conversation_id: str | None, user_id: str = "founder") -> dict:
    user_id = (user_id or "founder").strip() or "founder"
    cid = (conversation_id or "").strip()
    if cid:
        row = db.one("SELECT * FROM conversations WHERE id=? AND user_id=?", (cid, user_id))
        if row:
            return row
        taken = db.one("SELECT id FROM conversations WHERE id=?", (cid,))
        if taken:
            cid = ""
    cid = cid or new_id()
    now = now_iso()
    state = ConversationState(conversation_id=cid, user_id=user_id)
    db.execute(
        """INSERT INTO conversations (id, customer_id, channel, summary, created_at, user_id, state_json, updated_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (cid, None, "chat", "", now, user_id, state.model_dump_json(), now),
    )
    return db.one("SELECT * FROM conversations WHERE id=?", (cid,))


def load_state(row: dict) -> ConversationState:
    raw = json.loads(row.get("state_json") or "{}")
    raw.setdefault("conversation_id", row["id"])
    raw.setdefault("user_id", row.get("user_id") or "founder")
    return ConversationState.model_validate(raw)


def save_state(db: CopilotDB, state: ConversationState) -> None:
    db.execute(
        "UPDATE conversations SET state_json=?, summary=?, updated_at=? WHERE id=? AND user_id=?",
        (state.model_dump_json(), state.current_task[:200], now_iso(), state.conversation_id, state.user_id),
    )


def add_turn(db: CopilotDB, conversation_id: str, user_id: str, role: str, text: str) -> None:
    db.execute(
        "INSERT INTO conversation_turns (conversation_id, user_id, role, text, created_at) VALUES (?,?,?,?,?)",
        (conversation_id, user_id, role, text[:4000], now_iso()),
    )


def turns(db: CopilotDB, conversation_id: str, user_id: str, limit: int = 30) -> list[dict]:
    rows = db.query(
        """SELECT role, text FROM conversation_turns
           WHERE conversation_id=? AND user_id=? ORDER BY id DESC LIMIT ?""",
        (conversation_id, user_id, limit),
    )
    return list(reversed(rows))


def list_artifacts(db: CopilotDB, conversation_id: str, user_id: str) -> list[dict]:
    return db.query(
        """SELECT * FROM conversation_artifacts
           WHERE conversation_id=? AND user_id=? ORDER BY created_at, id""",
        (conversation_id, user_id),
    )


def get_artifact(db: CopilotDB, artifact_id: str, conversation_id: str, user_id: str) -> dict | None:
    return db.one(
        "SELECT * FROM conversation_artifacts WHERE id=? AND conversation_id=? AND user_id=?",
        (artifact_id, conversation_id, user_id),
    )


def save_artifact(db: CopilotDB, conversation_id: str, user_id: str, artifact: ConversationArtifact) -> dict:
    db.execute(
        """INSERT INTO conversation_artifacts (
               id, conversation_id, user_id, artifact_type, title, subject, body, variables_json,
               recipient_email, recipient_name, status, source_id, approval_id, created_at, updated_at
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (artifact.id, conversation_id, user_id, artifact.artifact_type, artifact.title, artifact.subject,
         artifact.body, json.dumps(artifact.variables), artifact.recipient_email, artifact.recipient_name,
         artifact.status, artifact.source_id, artifact.approval_id, artifact.created_at, artifact.updated_at),
    )
    return get_artifact(db, artifact.id, conversation_id, user_id)


def update_artifact(db: CopilotDB, row: dict, **fields) -> dict:
    allowed = {"title", "subject", "body", "variables_json", "recipient_email", "recipient_name",
               "status", "approval_id", "values_json", "missing_json", "verification_json",
               "send_error", "workflow_status"}
    sets, args = [], []
    for key, value in fields.items():
        if key in allowed:
            sets.append(f"{key}=?")
            args.append(value)
    sets.append("updated_at=?")
    args.extend([now_iso(), row["id"], row["conversation_id"], row["user_id"]])
    db.execute(
        f"UPDATE conversation_artifacts SET {', '.join(sets)} WHERE id=? AND conversation_id=? AND user_id=?",
        tuple(args),
    )
    return get_artifact(db, row["id"], row["conversation_id"], row["user_id"])


def remember_instruction(state: ConversationState, message: str) -> None:
    state.instructions = [*state.instructions, message[:500]][-20:]


def capture_result(db: CopilotDB, state: ConversationState, result: dict) -> dict | None:
    """Save a generated template, email, report or document from a Business Head result."""
    saved = None
    for step in result.get("steps") or []:
        output = step.get("output") or {}
        agent = step.get("agent") or ""
        if agent == "Template library" and output.get("created"):
            created = output["created"]
            saved = _store(db, state, "email_template", created.get("name") or "Template",
                           created.get("subject") or "", created.get("body") or "",
                           created.get("variables") or [], created.get("id") or "")
            state.current_task = "template"
            state.status = "template_created"
        elif agent == "Customer support" and (output.get("body") or output.get("subject")):
            saved = _store(db, state, "email", output.get("subject") or "Email draft",
                           output.get("subject") or "", output.get("body") or "",
                           [], output.get("id") or "")
            state.current_task = "email"
            state.status = "draft_prepared"
        elif agent == "Operations":
            document = output.get("document") or {}
            body = document.get("body") or output.get("body") or ""
            if body:
                saved = _store(db, state, "document", document.get("title") or "Document",
                               "", body, [], document.get("id") or "")
                state.current_task = "document"
                state.status = "draft_prepared"
        elif agent == "Analytics" and output:
            saved = _store(db, state, "report", "Analytics report", "", json.dumps(output)[:4000], [], "")
            state.current_task = "report"
            state.status = "draft_prepared"
    if saved:
        state.selected_artifact_id = saved["id"]
        state.subject = saved.get("subject") or ""
        state.pending_actions = []
        state.missing = []
        save_state(db, state)
    return saved


def _store(db: CopilotDB, state: ConversationState, kind: str, title: str, subject: str,
           body: str, variables: list[str], source_id: str) -> dict:
    now = now_iso()
    artifact = ConversationArtifact(
        id=new_id(), conversation_id=state.conversation_id, artifact_type=kind, title=title,
        subject=subject, body=body, variables=list(variables), status="draft",
        source_id=source_id, created_at=now, updated_at=now,
    )
    return save_artifact(db, state.conversation_id, state.user_id, artifact)


def classify_follow_up(message: str) -> str:
    low = (message or "").lower()
    if EDIT.search(low):
        return "edit"
    if SEND.search(low) and (REFERENCE.search(low) or emails_in(message) or "same" in low or "above" in low):
        if re.search(r"\b(write|create|generate|draft|prepare)\b", low) and not REFERENCE.search(low):
            return ""
        return "send"
    if re.search(r"use the previous template|send the same", low):
        return "send"
    return ""


def resolve_artifact(message: str, artifacts: list[dict], state: ConversationState) -> dict | None:
    if not artifacts:
        return None
    low = (message or "").lower()
    if re.search(r"\bfirst\b", low):
        return artifacts[0]
    if re.search(r"\bsecond\b", low) and len(artifacts) > 1:
        return artifacts[1]
    if state.selected_artifact_id:
        chosen = next((row for row in artifacts if row["id"] == state.selected_artifact_id), None)
        if chosen and not re.search(r"\bprevious\b", low):
            return chosen
    if re.search(r"\bprevious\b", low) and len(artifacts) > 1:
        return artifacts[-2]
    return artifacts[-1]


def prepare_send_body(artifact: dict, recipient_name: str = "") -> tuple[str, str, list[str]]:
    subject = artifact.get("subject") or ""
    body = artifact.get("body") or ""
    if recipient_name:
        subject = subject.replace("{{customer_name}}", recipient_name)
        body = body.replace("{{customer_name}}", recipient_name)
    else:
        body = re.sub(r"^Hi \{\{\s*customer_name\s*\}\},", "Hi,", body, count=1, flags=re.I | re.M)
        body = re.sub(r"^Dear \{\{\s*customer_name\s*\}\},", "Hi,", body, count=1, flags=re.I | re.M)
    missing = [name for name in PLACEHOLDER.findall(subject + "\n" + body) if name != "customer_name"]
    # Keep order, drop duplicates.
    missing = list(dict.fromkeys(missing))
    return subject, body, missing


def apply_edit(message: str, artifact: dict) -> tuple[str, str, str]:
    """Return subject, body, and a note. Ask when the new subject was not given."""
    subject = artifact.get("subject") or ""
    body = artifact.get("body") or ""
    low = message.lower()
    if re.search(r"change (?:the |its )?subject", low):
        match = re.search(r"subject(?:\s+to)?\s*[:\-]?\s+(.+)$", message, re.I)
        if not match or match.group(1).strip().lower() in {"", "it", "this"}:
            return subject, body, "What should the new subject be?"
        subject = match.group(1).strip().strip("\"'")
        return subject, body, ""
    if re.search(r"add a greeting", low):
        if not re.match(r"\s*(hi|hello|dear)\b", body, re.I):
            body = "Hi,\n\n" + body.lstrip()
        return subject, body, ""
    if re.search(r"more professional", low):
        body = re.sub(r"^Hi,", "Dear Customer,", body, count=1, flags=re.I | re.M)
        body = re.sub(r"^Hi \{\{", "Dear {{", body, count=1, flags=re.I | re.M)
        if "please" not in body.lower():
            body = body.rstrip() + "\n\nPlease reply if you need anything else."
        return subject, body, ""
    if re.search(r"shorter", low):
        body = _shorten(body)
        return subject, body, ""
    return subject, body, "Tell me what to change: the subject, the length, the greeting, or the tone."


def _shorten(body: str) -> str:
    original = body.strip()
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", original) if part.strip()]
    if len(paragraphs) > 2:
        drop_at = None
        for index in range(len(paragraphs) - 1, 0, -1):
            text = paragraphs[index]
            if re.search(r"do not share|will not invent|\{\{", text, re.I):
                continue
            if re.match(r"(hi|hello|dear)\b", text, re.I):
                continue
            drop_at = index
            break
        if drop_at is not None:
            shortened = "\n\n".join(paragraphs[:drop_at] + paragraphs[drop_at + 1:]).strip()
            if len(shortened) < len(original):
                return shortened
    sentences = re.split(r"(?<=[.!?])\s+", original)
    if len(sentences) > 2:
        shortened = " ".join(sentences[:-1]).strip()
        if len(shortened) < len(original):
            return shortened
    return original


def invalidate_artifact_approvals(db: CopilotDB, artifact_id: str) -> None:
    db.execute(
        "UPDATE approvals SET status='invalidated' WHERE target_id=? AND status IN ('pending', 'approved')",
        (artifact_id,),
    )


def handle_follow_up(db: CopilotDB, state: ConversationState, message: str) -> dict:
    artifacts = list_artifacts(db, state.conversation_id, state.user_id)
    kind = classify_follow_up(message)
    artifact = resolve_artifact(message, artifacts, state)
    if not artifact:
        return {"handled": False}
    remember_instruction(state, message)
    if kind == "edit":
        subject, body, note = apply_edit(message, artifact)
        if note:
            state.status = "needs_input"
            state.missing = ["subject"]
            state.pending_actions = ["edit"]
            save_state(db, state)
            return {"handled": True, "intent": "templates", "reply": note, "artifact": artifact}
        invalidate_artifact_approvals(db, artifact["id"])
        updated = update_artifact(db, artifact, subject=subject, body=body, status="DRAFT",
                                  workflow_status="DRAFT", approval_id="")
        state.selected_artifact_id = updated["id"]
        state.subject = subject
        if state.current_task == "send_email" and state.recipient_email:
            from . import email_workflow
            return email_workflow.handle_send(db, state, updated, "")
        state.status = "DRAFT"
        state.pending_actions = []
        state.missing = []
        save_state(db, state)
        reply = _draft_reply(updated, "", "Updated draft. Nothing was sent.")
        return {"handled": True, "intent": "templates", "reply": reply, "artifact": updated}

    emails = emails_in(message)
    recipient = emails[0] if emails else state.recipient_email
    name_match = re.search(r"\bto ([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", message)
    recipient_name = name_match.group(1) if name_match and "@" not in name_match.group(1) else (state.recipient_name or "")
    if recipient_name.lower() in {"mail", "email", "this", "that"}:
        recipient_name = state.recipient_name or ""
    state.current_task = "send_email"
    state.status = "email_requested"
    state.selected_artifact_id = artifact["id"]
    if recipient:
        state.recipient_email = recipient
        state.status = "recipient_identified"
    if recipient_name:
        state.recipient_name = recipient_name
    if not recipient:
        state.status = "NEEDS_INFORMATION"
        state.missing = ["recipient_email"]
        state.pending_actions = ["send"]
        save_state(db, state)
        preview = _draft_reply(artifact, "", "Which email address should I send this to?")
        return {"handled": True, "intent": "send", "reply": preview, "artifact": artifact}

    from . import email_workflow
    return email_workflow.handle_send(db, state, artifact, message)


def _draft_reply(artifact: dict, recipient: str, note: str) -> str:
    lines = []
    if recipient:
        lines.append(f"To: {recipient}")
    if artifact.get("subject"):
        lines.append(f"Subject: {artifact['subject']}")
    lines.append("")
    lines.append(artifact.get("body") or "")
    lines.append("")
    lines.append(note)
    return "\n".join(lines).strip()


def context_note(db: CopilotDB, state: ConversationState) -> str:
    artifacts = list_artifacts(db, state.conversation_id, state.user_id)
    if not artifacts:
        return ""
    latest = artifacts[-1]
    bits = [
        f"Current task: {state.current_task or 'none'} ({state.status}).",
        f"Latest artifact: {latest.get('artifact_type')} {latest.get('title') or ''}.".strip(),
    ]
    if latest.get("subject"):
        bits.append(f"Subject: {latest['subject']}.")
    if state.recipient_email:
        bits.append(f"Recipient email: {state.recipient_email}.")
    if state.missing:
        bits.append("Missing: " + ", ".join(state.missing) + ".")
    return " ".join(bits)[:600]
