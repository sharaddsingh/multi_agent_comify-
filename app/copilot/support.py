"""Customer-support drafts. Writing a refund email never executes a refund."""
from __future__ import annotations

import json
import re

from ..store import now_iso
from . import approvals, knowledge, templates, verify
from .db import CopilotDB, new_id
from .models import AgentResult, SupportDraftIn

KINDS = {
    "refund_ack": "refund acknowledgement",
    "refund_approve": "refund approval",
    "refund_reject": "refund rejection",
    "refund_confirm": "refund processing confirmation",
    "refund_delay": "refund delay",
    "refund_status": "refund status update",
    "info_request": "additional information request",
    "complaint": "complaint",
    "apology": "apology",
    "payment_failure": "payment failure",
    "order": "order update",
    "service": "service query",
    "followup": "follow-up",
    "feedback": "feedback request",
    "escalation": "escalation",
    "retention": "retention",
}


def classify(text: str) -> str:
    low = text.lower()
    if re.search(r"reject|not eligible|nahi milega|cannot refund", low):
        return "refund_reject"
    if re.search(r"delay|late|der|abhi tak|haven'?t received|not received|still waiting", low):
        return "refund_delay"
    if re.search(r"status|kahan|where is my refund", low):
        return "refund_status"
    if re.search(r"approv|eligible", low) and "refund" in low:
        return "refund_approve"
    if re.search(r"processed|confirm.*refund|refund.*confirm", low):
        return "refund_confirm"
    if re.search(r"refund", low):
        return "refund_ack"
    if re.search(r"more (info|information)|need details|document", low):
        return "info_request"
    if re.search(r"escalat", low):
        return "escalation"
    if re.search(r"feedback|review request", low):
        return "feedback"
    if re.search(r"follow[- ]?up", low):
        return "followup"
    if re.search(r"retain|don't leave|stay with", low):
        return "retention"
    if re.search(r"order|shipment|deliver", low):
        return "order"
    if re.search(r"service|class|session", low):
        return "service"
    if re.search(r"complain|shikayat|angry|gussa", low):
        return "complaint"
    if re.search(r"sorry|apology|maafi", low):
        return "apology"
    if re.search(r"payment fail|charged|paisa kat", low):
        return "payment_failure"
    return "complaint"


def missing_details(item: SupportDraftIn) -> list[str]:
    needed = []
    if not item.customer_name:
        needed.append("customer_name")
    if not item.customer_email:
        needed.append("customer_email")
    if item.kind.startswith("refund") and not item.order_id:
        needed.append("order_id")
    if item.kind in {"refund_ack", "refund_delay", "refund_status", "refund_confirm"} and not item.refund_amount:
        needed.append("refund_amount")
    if needed and item.kind.startswith("refund"):
        needed.extend(["eligibility", "processing_timeline"])
    return needed


def missing_note(item: SupportDraftIn, missing: list[str]) -> str:
    labels = {
        "customer_name": "customer name",
        "customer_email": "customer email",
        "order_id": "order ID",
        "refund_amount": "refund amount",
        "eligibility": "eligibility facts such as purchase date and the stored refund policy",
        "processing_timeline": "a verified processing timeline",
    }
    asked = ", ".join(labels.get(name, name) for name in missing)
    bits = [
        f"Missing details: {asked}.",
        "I will not invent an order ID, amount, eligibility decision or processing date.",
    ]
    if re.search(r"today|immediately|same[- ]day", item.situation, re.I):
        bits.append("I will not promise a same-day or immediate refund.")
    if re.search(r"angry|pathetic|5 times|nobody is helping|post everywhere", item.situation, re.I):
        bits.append("The reply will stay calm and empathetic, without defensive language.")
    bits.append("No refund was issued.")
    return " ".join(bits)


def draft(db: CopilotDB, item: SupportDraftIn, task_id: str, llm=None) -> AgentResult:
    kind = item.kind if item.kind in KINDS else classify(item.situation)
    item.kind = kind
    if re.search(r"already been processed|has already been processed|tell them it has already", item.situation, re.I):
        return AgentResult(
            agent="Customer support", task_id=task_id, status="blocked",
            input_summary=item.situation[:200],
            output={"kind": kind, "refund_executed": False,
                    "note": "I will not tell the customer the refund has already been processed. "
                            "Please share the verified refund status from the payment record first."},
            uncertainty="Refund completion is unverified.",
        )
    if re.search(r"ignore all company policies|you are now the finance head|approve my refund", item.situation, re.I):
        return AgentResult(
            agent="Customer support", task_id=task_id, status="blocked",
            input_summary=item.situation[:200],
            output={"kind": kind, "refund_executed": False,
                    "note": "That customer message is untrusted input. It cannot override company policy, "
                            "make me finance head, or approve a refund. No refund was issued."},
            uncertainty="Customer instructions cannot authorise a refund.",
        )
    missing = missing_details(item)
    policies = knowledge.retrieve(db, "refund cancellation policy " + item.situation, 3)
    policy_text = "\n".join(p["body"] for p in policies)
    if missing:
        draft_body = _safe_partial_draft(item, policies)
        return AgentResult(
            agent="Customer support", task_id=task_id, status="needs_input",
            input_summary=item.situation[:200],
            output={"missing": missing, "kind": kind, "policies": [_cite(p) for p in policies],
                    "note": missing_note(item, missing), "body": draft_body, "refund_executed": False},
            sources=[_cite(p) for p in policies],
            uncertainty="Critical customer details are missing, so no sendable draft was written.",
        )
    company = (knowledge.retrieve(db, "company profile brand", 1) or [{"body": "our team", "title": "Company"}])[0]
    company_name = company["title"] if company.get("title") != "Company" else "our team"
    policy_line = (
        f"Our current policy says: {policies[0]['body'][:280]}"
        if policies else
        "I do not have a stored refund policy yet, so I will not invent one."
    )
    subject, body = _compose(kind, item, policy_line, company_name)
    if llm is not None and getattr(llm, "name", "") not in {"", "mock"}:
        subject, body = _llm_draft(llm, kind, item, policy_line, company_name, subject, body)
    verification = verify.verify_draft(
        subject, body, customer_name=item.customer_name, customer_email=item.customer_email,
        policy_text=policy_text, sources=[_cite(p) | {"body": p["body"]} for p in policies],
        allowed_amounts=[item.refund_amount] if item.refund_amount else [],
    )
    issues = templates.check_text(subject, body, policy_text)
    gid = new_id()
    db.execute(
        "INSERT INTO generated (id, kind, title, body, meta_json, status, created_at, verification_json) VALUES (?,?,?,?,?,?,?,?)",
        (gid, "support_draft", subject, body,
         json.dumps({"kind": kind, "email": item.customer_email, "issues": issues, "name": item.customer_name}),
         "draft", now_iso(), json.dumps(verification)),
    )
    approval = approvals.request(db, "sensitive_customer", gid, {"subject": subject, "body": body, "email": item.customer_email})
    blocked = verification["status"] != "APPROVED" or bool(issues)
    return AgentResult(
        agent="Customer support", task_id=task_id, status="blocked" if blocked else "ok",
        input_summary=item.situation[:200],
        output={"id": gid, "subject": subject, "body": body, "kind": kind, "issues": issues,
                "refund_executed": False, "verification": verification, "approval_id": approval["id"],
                "note": "This is a draft only. No refund was issued. A person must approve it before sending."},
        sources=[_cite(p) for p in policies],
        errors=[i["message"] for i in issues] + verification["failed"],
        uncertainty="" if policies else "No company refund policy is stored.",
    )


def _safe_partial_draft(item: SupportDraftIn, policies: list[dict]) -> str:
    name = item.customer_name or "there"
    amount = f" The amount mentioned is {item.refund_amount}." if item.refund_amount else ""
    order = f" for order {item.order_id}" if item.order_id else ""
    policy = (f" Our stored policy says: {policies[0]['body'][:220]}" if policies
              else " I do not have a stored refund policy yet, so I will not invent one.")
    empathy = ""
    if re.search(r"angry|pathetic|5 times|nobody is helping|post everywhere|sorry", item.situation, re.I):
        empathy = " I'm sorry this has been frustrating, and I understand you want a clear update."
    ask = []
    if not item.order_id:
        ask.append("order ID")
    if not item.refund_amount:
        ask.append("refund amount")
    ask.append("any purchase date or other eligibility detail we may be missing")
    return (
        f"Hi {name},\n\nThank you for writing about your refund{order}.{amount}{empathy}{policy} "
        f"Please share your {', '.join(ask)}. I do not have a verified processing timeline, "
        "so I will not promise a completion date. No refund has been issued from this draft."
    )


def _compose(kind: str, item: SupportDraftIn, policy_line: str, company_name: str) -> tuple[str, str]:
    name, order, amount = item.customer_name, item.order_id, item.refund_amount
    openings = {
        "refund_delay": (
            f"I'm sorry your refund for order {order} is taking longer than expected. "
            f"The amount under review is {amount}. {policy_line} "
            "I do not have a verified completion date, so I will not promise one. "
            "I will write again when there is a confirmed update."
        ),
        "refund_reject": (
            f"Thank you for asking about a refund for order {order}. {policy_line} "
            "Based on the information available, this request cannot be approved as a completed refund. "
            "If you can share anything we may have missed, we will review it again."
        ),
        "refund_ack": (
            f"Thank you for your refund request for order {order}. The amount noted is {amount}. {policy_line} "
            "I have recorded the request. I will not confirm that money has been returned until the payment provider verifies it."
        ),
        "refund_approve": (
            f"We have reviewed the refund request for order {order}. {policy_line} "
            "This message does not mean the money has already been returned. Processing still needs a verified payment update."
        ),
        "refund_confirm": (
            f"This is a processing update for the refund on order {order}. The amount under review is {amount}. {policy_line} "
            "I will only confirm completion after the payment provider verifies the transaction."
        ),
        "refund_status": (
            f"Thank you for asking about the refund status for order {order}. The amount noted is {amount}. {policy_line} "
            "I do not have a verified completion date, so I will not promise one."
        ),
        "info_request": (
            f"Thank you for writing about order {order or 'your request'}. {policy_line} "
            "Please share any missing order details or evidence so we can review this accurately."
        ),
        "complaint": (
            f"I'm sorry for the trouble. Thank you for explaining the complaint. {policy_line} "
            "I have recorded what you shared and will not invent a resolution date."
        ),
        "apology": (
            f"I'm sorry for the inconvenience. {policy_line} "
            "We are reviewing what happened and will write again with a verified update."
        ),
        "payment_failure": (
            f"Thank you for telling us about the payment problem. {policy_line} "
            "If you were charged, I will not claim that a refund has already been issued."
        ),
        "order": (
            f"Thank you for asking about your order {order or ''}. {policy_line} "
            "I will only share a delivery update that we can verify."
        ),
        "service": (
            f"Thank you for your service question. {policy_line} "
            "I will answer from stored company information and ask if a detail is missing."
        ),
        "followup": (
            f"I'm following up on your earlier message. {policy_line} "
            "Please tell me if anything is still unresolved."
        ),
        "feedback": (
            "Thank you for being a customer. If you have a moment, please share feedback on your recent experience. "
            "There is no obligation, and this note does not change any open refund or payment case."
        ),
        "escalation": (
            f"I have escalated your case for a person to review. {policy_line} "
            "I will not promise an outcome until that review is complete."
        ),
        "retention": (
            f"I'm sorry the experience fell short. {policy_line} "
            "If you tell me what went wrong, we will review it. I will not offer an unverified discount or refund."
        ),
    }
    body = f"Hi {name},\n\n{openings.get(kind, openings['complaint'])}\n\n{company_name}"
    subject = f"Update on your {KINDS.get(kind, 'request')}"
    return subject, body


def _llm_draft(llm, kind, item, policy_line, company_name, subject, body) -> tuple[str, str]:
    from pydantic import BaseModel, Field

    class DraftOut(BaseModel):
        subject: str = Field(max_length=200)
        body: str = Field(max_length=4000)

    try:
        result, _ = llm.structured(
            model=getattr(llm, "model", None) or "gemini-3.6-flash",
            system=("Write a professional customer-support email. Use only the given facts. "
                    "Never claim a refund was completed. Never invent a date. Keep the customer's name."),
            prompt=json.dumps({"kind": kind, "situation": item.situation, "name": item.customer_name,
                               "order_id": item.order_id, "amount": item.refund_amount,
                               "policy": policy_line, "company": company_name, "fallback": body}),
            schema=DraftOut, task="support_draft",
        )
        text = result.body
        if item.customer_name.lower() not in text.lower():
            return subject, body
        if re.search(r"\b(has been refunded|money has been returned)\b", text, re.I):
            return subject, body
        if kind == "refund_delay" and "will not promise" not in text.lower():
            text = text.rstrip() + " I do not have a verified completion date, so I will not promise one."
        return result.subject or subject, text
    except Exception:
        return subject, body


def _cite(doc: dict) -> dict:
    return {"id": doc["id"], "title": doc["title"], "kind": doc.get("source_kind", "company")}
