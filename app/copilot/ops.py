"""Operations documents: SOPs, checklists, meeting notes, tasks and vendor drafts."""
from __future__ import annotations

import json
import re

from ..store import now_iso
from . import knowledge
from .db import CopilotDB, new_id
from .models import AgentResult, DocumentIn

SOP_SECTIONS = [
    "Objective", "Scope", "Required information", "Step-by-step process", "Responsible team",
    "Approval requirements", "Escalation conditions", "Customer communication guidelines", "Exceptions",
]


def generate_sop(db: CopilotDB, topic: str, task_id: str) -> AgentResult:
    policies = knowledge.retrieve(db, topic, 3)
    policy = policies[0]["body"][:400] if policies else "No company policy is stored yet. Ask the founder before treating any step as official."
    body = "\n\n".join([
        f"# SOP: {topic.strip()[:120]}",
        f"## Objective\nGive the team one repeatable way to handle: {topic.strip()[:200]}.",
        "## Scope\nThis SOP covers internal handling and customer communication. It does not authorise payments, refunds or policy changes.",
        f"## Required information\nCustomer name, contact, order or case id, dates, and any evidence the customer supplied.\nCompany facts used:\n{policy}",
        "## Step-by-step process\n1. Record the request.\n2. Check the stored policy.\n3. Ask for missing facts.\n4. Draft the customer reply.\n5. Run the quality checks.\n6. Ask a person to approve any external message.",
        "## Responsible team\nCustomer support prepares the draft. The founder or a named approver authorises external sending.",
        "## Approval requirements\nSending the customer message, changing policy, or issuing a refund needs explicit human approval. A draft does not.\n"
        "## Approval levels\nApproval levels and rupee limits are not stored. A named founder or approver must authorise refunds and external messages. This SOP does not invent those limits.",
        "## Escalation conditions\nEscalate if the customer threatens legal action, the facts conflict, or the policy does not cover the case.",
        "## Customer communication guidelines\nBe clear and respectful. Do not invent dates, amounts or completed refunds.",
        "## Exceptions\nIf required information is missing, stop and ask. Do not fill gaps with guesses.",
    ])
    doc = save(db, DocumentIn(title=f"SOP: {topic.strip()[:80]}", kind="sop", body=body))
    return AgentResult(
        agent="Operations", task_id=task_id, status="ok", input_summary=topic[:200],
        output={"document": doc, "sections": SOP_SECTIONS},
        sources=[{"id": p["id"], "title": p["title"], "kind": p["source_kind"]} for p in policies],
        uncertainty="" if policies else "The SOP uses a safe default process because no company policy is stored.",
    )


def checklist(db: CopilotDB, topic: str, task_id: str) -> AgentResult:
    items = [
        f"Confirm the goal of {topic}",
        "Collect the required names, dates and documents",
        "Check the company knowledge base",
        "Draft the checklist owner and due dates",
        "Ask a person to approve anything that leaves the company",
    ]
    if re.search(r"onboard", topic, re.I):
        items = [
            "Share the company profile and tools list",
            "Assign a buddy and first-week owner",
            "Collect required documents",
            "Walk through support and approval rules",
            "Confirm the new employee can find the SOP library",
        ]
    body = "\n".join(f"- [ ] {item}" for item in items)
    doc = save(db, DocumentIn(title=f"Checklist: {topic.strip()[:80]}", kind="checklist", body=body))
    return AgentResult(agent="Operations", task_id=task_id, status="ok", input_summary=topic[:200],
                       output={"document": doc, "items": items})


def meeting_summary(db: CopilotDB, notes: str, task_id: str) -> AgentResult:
    if len(notes.split()) < 8:
        return AgentResult(agent="Operations", task_id=task_id, status="needs_input", input_summary=notes[:200],
                           output={"missing": ["meeting_notes"]}, uncertainty="Paste the meeting notes before I summarise them.")
    lines = [ln.strip() for ln in notes.splitlines() if ln.strip()]
    actions = [ln for ln in lines if re.search(r"\b(todo|action|will|owner|follow)\b", ln, re.I)]
    body = "\n".join([
        "# Meeting summary",
        "## Notes used",
        notes.strip()[:2000],
        "## Decisions",
        "Only points written in the notes are listed. Nothing was added from outside the notes.",
        "## Action items",
        "\n".join(f"- {a}" for a in actions) or "- No explicit action line was found. Ask the founder to confirm owners.",
    ])
    doc = save(db, DocumentIn(title="Meeting summary", kind="notes", body=body))
    tasks = []
    for action in actions[:8]:
        tasks.append(add_task(db, action[:180], source=doc["id"]))
    return AgentResult(agent="Operations", task_id=task_id, status="ok", input_summary=notes[:200],
                       output={"document": doc, "tasks": tasks})


def vendor_draft(db: CopilotDB, brief: str, task_id: str) -> AgentResult:
    company = knowledge.retrieve(db, "company profile", 1)
    name = company[0]["title"] if company else "our team"
    body = (
        f"Hello,\n\nI am writing from {name} about: {brief[:300]}.\n"
        "Please confirm availability, timing and any information you need from us. "
        "This draft does not accept a price or sign a commitment.\n\nThank you"
    )
    doc = save(db, DocumentIn(title="Vendor communication draft", kind="announcement", body=body))
    return AgentResult(agent="Operations", task_id=task_id, status="ok", input_summary=brief[:200],
                       output={"document": doc, "note": "Draft only. Nothing was sent to the vendor."})


def announcement(db: CopilotDB, brief: str, task_id: str) -> AgentResult:
    body = f"Team,\n\n{brief.strip()[:1500]}\n\nPlease reply if a detail here is wrong. This is an internal draft."
    doc = save(db, DocumentIn(title="Internal announcement", kind="announcement", body=body))
    return AgentResult(agent="Operations", task_id=task_id, status="ok", input_summary=brief[:200],
                       output={"document": doc})


def escalation(db: CopilotDB, brief: str, task_id: str) -> AgentResult:
    body = "\n".join([
        "# Escalation workflow",
        f"Trigger: {brief[:300]}",
        "1. Record the case and the facts already verified.",
        "2. Stop customer promises that are not in policy.",
        "3. Assign a named owner.",
        "4. Ask the founder before any refund, legal statement or policy change.",
        "5. Write the customer only after approval.",
    ])
    doc = save(db, DocumentIn(title="Escalation workflow", kind="sop", body=body))
    return AgentResult(agent="Operations", task_id=task_id, status="ok", input_summary=brief[:200],
                       output={"document": doc})


def improve(db: CopilotDB, brief: str, task_id: str) -> AgentResult:
    docs = db.query("SELECT title, kind FROM documents ORDER BY updated_at DESC LIMIT 8")
    suggestions = [
        "Keep one owner for each open task.",
        "Do not send customer messages without approval.",
        "Store missing policies in the knowledge base before drafting similar replies.",
    ]
    if not docs:
        suggestions.append("No operations documents are stored yet. Start with the refund SOP.")
    return AgentResult(agent="Operations", task_id=task_id, status="ok", input_summary=brief[:200],
                       output={"suggestions": suggestions, "documents": docs, "kind": "recommendation"})


def add_task(db: CopilotDB, title: str, source: str = "", due_date: str = "", owner: str = "") -> dict:
    tid = new_id()
    db.execute(
        "INSERT INTO work_tasks (id, title, status, source, created_at, due_date, owner) VALUES (?,?,?,?,?,?,?)",
        (tid, title, "pending", source, now_iso(), due_date, owner),
    )
    return db.one("SELECT * FROM work_tasks WHERE id=?", (tid,))


def save(db: CopilotDB, item: DocumentIn) -> dict:
    did, now = new_id(), now_iso()
    db.execute(
        "INSERT INTO documents (id, title, kind, body, version, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        (did, item.title, item.kind, item.body, 1, now, now),
    )
    db.audit("document.create", did, item.title)
    return db.one("SELECT * FROM documents WHERE id=?", (did,))


def update(db: CopilotDB, did: str, item: DocumentIn) -> dict:
    current = db.one("SELECT * FROM documents WHERE id=?", (did,))
    if not current:
        raise KeyError(did)
    db.execute(
        "UPDATE documents SET title=?, kind=?, body=?, version=?, updated_at=? WHERE id=?",
        (item.title, item.kind, item.body, current["version"] + 1, now_iso(), did),
    )
    db.audit("document.update", did)
    return db.one("SELECT * FROM documents WHERE id=?", (did,))


def has_sop_sections(text: str) -> bool:
    return all(re.search(rf"{re.escape(section)}", text, re.I) for section in SOP_SECTIONS)
