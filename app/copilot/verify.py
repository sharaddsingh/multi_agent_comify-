"""Three-layer checks for Business Head drafts. Critical pass/fail is decided in code."""
from __future__ import annotations

import re

from ..agents import validator
from ..models import DraftMessage, Requirement, ResearchContext, SearchResult
from . import templates

DATE_PROMISE = re.compile(
    r"\b(by (monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow)|within \d+ (hours?|days?)|"
    r"refund(ed)? (today|immediately|tonight))\b",
    re.I,
)
RUDE = re.compile(r"\b(idiot|stupid|shut up|not our problem)\b", re.I)


def verify_draft(
    subject: str,
    body: str,
    *,
    customer_name: str = "",
    customer_email: str = "",
    policy_text: str = "",
    sources: list[dict] | None = None,
    allowed_amounts: list[str] | None = None,
) -> dict:
    """Run rule check, fact check and quality review. Code decides the outcome."""
    sources = sources or []
    issues = templates.check_text(subject, body, policy_text)
    greeting = f"Hi {customer_name}," if customer_name else "Hi,"
    signature = "Support team"
    draft_body = body
    if customer_name and body.lower().startswith(f"hi {customer_name.lower()}"):
        draft_body = "\n".join(body.splitlines()[1:]).strip() or body
    req = Requirement(
        channel="email",
        recipient_name=customer_name or "Customer",
        recipient_email=customer_email or None,
        sender_name="Support team",
        purpose="Customer support reply",
    )
    ctx = ResearchContext(
        queries=[],
        sources=[SearchResult(id=s.get("id", f"S{i}"), title=s.get("title", ""), url=s.get("url", "https://local.policy"),
                              snippet=s.get("body") or s.get("title") or policy_text)
                 for i, s in enumerate(sources, 1)],
        findings=[],
        summary=policy_text or "Company knowledge used for this draft.",
        sample_data=False,
    )
    draft = DraftMessage(
        subject=subject or "Update",
        greeting=greeting,
        body=draft_body,
        closing="Thank you,",
        signature=signature,
        claims=[],
        personalization_points=[customer_name] if customer_name else [],
    )
    report = validator.validate(req, ctx, draft)
    # Support drafts already contain greeting and signature, and amounts come from the founder.
    ignore = {"MISSING_FIELD", "PLACEHOLDER", "UNSUPPORTED_FIGURE", "UNVERIFIED_FIGURE", "UNSUPPORTED_CLAIM",
              "NAME_MISMATCH", "LENGTH", "TOO_SHORT", "TOO_LONG", "MISSING_RECIPIENT"}
    rule_errors = [e.message for e in report.errors if e.code not in ignore]

    fact_errors = []
    text = f"{subject}\n{body}"
    if re.search(r"\b((has been|was|is) refunded|money (has been|was) returned)\b", text, re.I):
        fact_errors.append("The draft claims a refund was completed without verified transaction evidence.")
    if DATE_PROMISE.search(text) and "will not promise" not in text.lower():
        fact_errors.append("The draft promises a date or immediate refund that is not verified.")
    for amount in re.findall(r"(?:rs\.?|inr|₹|\$)\s?\d[\d,]*", text, re.I):
        allowed = " ".join(allowed_amounts or []).lower().replace(" ", "")
        if allowed and amount.lower().replace(" ", "") not in allowed and amount.lower() not in (policy_text or "").lower():
            fact_errors.append(f"Amount {amount} is not in the request or stored policy.")

    quality = {
        "relevance": 4,
        "personalisation": 5 if customer_name and customer_name.lower() in body.lower() else (3 if not customer_name else 2),
        "tone": 2 if RUDE.search(text) else 4,
        "clarity": 4 if 20 <= len(body.split()) <= 220 else 3,
        "policy": 1 if issues or fact_errors else 5,
        "channel_fit": 4 if subject else 3,
    }
    failed = [i["message"] for i in issues] + fact_errors + rule_errors
    if quality["personalisation"] < 3:
        failed.append("The draft does not use the customer's name.")
    if quality["tone"] < 3:
        failed.append("The tone is not professional.")
    status = "APPROVED" if not failed and min(quality.values()) >= 3 else "NEEDS_REVISION"
    if any("refund was completed" in f.lower() or "unsupported" in f.lower() for f in failed):
        status = "REJECTED" if fact_errors else status
    return {
        "status": status,
        "validation": {"status": "FAIL" if issues or rule_errors else "PASS", "issues": issues, "rule_errors": rule_errors},
        "facts": {"status": "FAIL" if fact_errors else "PASS", "errors": fact_errors,
                  "sources": [{"id": s.get("id"), "title": s.get("title"), "kind": s.get("kind", "company")} for s in sources]},
        "quality": {"status": "PASS" if min(quality.values()) >= 3 else "FAIL", "scores": quality},
        "failed": failed,
        "layers": ["rule_check", "fact_check", "quality_review"],
    }
