"""Layer 2: deterministic, schema-based verification. No LLM involved.

Every check is a plain function of (requirement, research, draft). The same
input always gives the same report, which makes this layer cheap, fast,
testable, and a reliable guard against the most common LLM failures:
missing fields, wrong length, placeholders, made-up links, and claims or
figures that the research does not support.
"""
from __future__ import annotations

import re
from collections import Counter
from urllib.parse import urlparse

from email_validator import EmailNotValidError, validate_email
from pydantic import ValidationError

from ..channels import rules_for
from ..models import DraftMessage, Issue, Requirement, ResearchContext, ValidationReport

PLACEHOLDER_RE = re.compile(r"\[[A-Z][A-Za-z _]*\]|\{\{.*?\}\}|<[A-Z_]{3,}>|lorem ipsum|\bTODO\b|\bTBD\b|\bXXX\b", re.I)
URL_RE = re.compile(r"https?://[^\s)>\]]+")
# Figures worth verifying: percentages, money, and numbers with 3+ digits (years, counts).
FIGURE_RE = re.compile(r"[$€£₹]\s?\d[\d,.]*\s?[kKmMbB]?\b|\b\d+(?:\.\d+)?\s?%|\b\d{3,}(?:,\d{3})*\b")
GENERIC_PHRASES = [
    "i hope this email finds you well",
    "i hope this message finds you well",
    "to whom it may concern",
    "dear sir/madam",
    "i am writing to you today",
    "as an ai",
]


def _words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def _norm_url(u: str) -> str:
    p = urlparse(u.rstrip(".,;"))
    return f"{p.netloc.lower().removeprefix('www.')}{p.path.rstrip('/')}"


def validate(req: Requirement, ctx: ResearchContext, draft: DraftMessage | dict) -> ValidationReport:
    errors: list[Issue] = []
    warnings: list[Issue] = []
    checks: list[str] = []

    def err(code: str, field: str, msg: str) -> None:
        errors.append(Issue(code=code, field=field, message=msg, severity="error"))

    def warn(code: str, field: str, msg: str) -> None:
        warnings.append(Issue(code=code, field=field, message=msg, severity="warning"))

    # 1. JSON schema conformance --------------------------------------------------
    checks.append("json_schema")
    if isinstance(draft, dict):
        try:
            draft = DraftMessage.model_validate(draft)
        except ValidationError as exc:
            for e in exc.errors():
                err("SCHEMA_VIOLATION", ".".join(map(str, e["loc"])), e["msg"])
            return ValidationReport(status="FAIL", errors=errors, warnings=warnings, checks_run=checks, stats={})

    rules = rules_for(req.channel)
    text = draft.full_text()
    body_words = _words(draft.body)

    # 2. Mandatory fields per channel ----------------------------------------------
    checks.append("required_fields")
    if not draft.body.strip():
        err("MISSING_FIELD", "body", "Body is empty.")
    if not draft.greeting.strip():
        err("MISSING_FIELD", "greeting", "Greeting is empty.")
    if rules.requires_subject and not (draft.subject or "").strip():
        err("MISSING_FIELD", "subject", f"{req.channel} messages need a subject line.")
    if not rules.requires_subject and draft.subject:
        warn("UNEXPECTED_FIELD", "subject", f"{req.channel} messages should not have a subject; it will be ignored.")
    if req.channel == "email" and not draft.signature.strip():
        err("MISSING_FIELD", "signature", "Email needs a signature.")

    # 3. Recipient address --------------------------------------------------------
    checks.append("recipient_email")
    if rules.requires_recipient_email:
        if not req.recipient_email:
            err("MISSING_RECIPIENT", "recipient_email", "No recipient email address was provided.")
        else:
            try:
                validate_email(req.recipient_email, check_deliverability=False)
            except EmailNotValidError as exc:
                err("INVALID_EMAIL", "recipient_email", f"{req.recipient_email!r} is not a valid address: {exc}")

    # 4. Names ----------------------------------------------------------------------
    checks.append("names")
    first = req.recipient_name.split()[0]
    if first.lower() not in draft.greeting.lower():
        err("NAME_MISMATCH", "greeting", f"Greeting does not address the recipient by name ({first}).")
    sender_first = req.sender_name.split()[0]
    if req.channel == "email" and sender_first.lower() not in draft.signature.lower():
        err("NAME_MISMATCH", "signature", f"Signature does not contain the sender's name ({req.sender_name}).")

    # 5. Length and format -----------------------------------------------------------
    checks.append("length")
    max_words = min(rules.max_words, req.max_words) if req.max_words else rules.max_words
    if body_words < rules.min_words:
        err("TOO_SHORT", "body", f"Body has {body_words} words; minimum for {req.channel} is {rules.min_words}.")
    if body_words > max_words:
        err("TOO_LONG", "body", f"Body has {body_words} words; maximum is {max_words}.")
    if len(text) > rules.max_chars:
        err("TOO_LONG", "message", f"Message is {len(text)} characters; maximum for {req.channel} is {rules.max_chars}.")
    if draft.subject and rules.max_subject_chars and len(draft.subject) > rules.max_subject_chars:
        err("SUBJECT_TOO_LONG", "subject", f"Subject is {len(draft.subject)} characters; maximum is {rules.max_subject_chars}.")

    # 6. Placeholders / template leftovers --------------------------------------------
    checks.append("placeholders")
    for field_name, value in [("subject", draft.subject or ""), ("message", text)]:
        for m in PLACEHOLDER_RE.finditer(value):
            err("PLACEHOLDER", field_name, f"Unfilled placeholder or template text: {m.group(0)!r}.")

    # 7. URLs must be well formed and come from the research sources -------------------
    checks.append("urls")
    source_urls = {_norm_url(s.url) for s in ctx.sources}
    for raw in URL_RE.findall(text):
        url = raw.rstrip(".,;")
        p = urlparse(url)
        if not p.netloc or "." not in p.netloc:
            err("INVALID_URL", "message", f"Malformed URL: {url}")
        elif not rules.allow_links:
            err("LINK_NOT_ALLOWED", "message", f"Links are not allowed on {req.channel}: {url}")
        elif _norm_url(url) not in source_urls:
            err("UNSOURCED_URL", "message", f"URL is not one of the research sources: {url}")

    # 8. Claims must cite real sources --------------------------------------------------
    checks.append("claims_supported")
    source_ids = {s.id for s in ctx.sources}
    for i, claim in enumerate(draft.claims):
        if not claim.source_ids:
            err("UNSUPPORTED_CLAIM", f"claims[{i}]", f"Claim has no source: {claim.text!r}")
        elif bad := [sid for sid in claim.source_ids if sid not in source_ids]:
            err("UNSUPPORTED_CLAIM", f"claims[{i}]", f"Claim cites unknown sources {bad}: {claim.text!r}")

    # 9. Figures in the text must appear in the research or the requirement -------------
    checks.append("figures_supported")
    evidence = " ".join(
        [s.snippet + " " + s.title for s in ctx.sources] + [f.fact for f in ctx.findings] + [req.model_dump_json()]
    )
    evidence_norm = re.sub(r"[\s,]", "", evidence.lower())
    for m in FIGURE_RE.finditer(draft.body):
        figure = re.sub(r"[\s,]", "", m.group(0).lower())
        if figure not in evidence_norm:
            err("UNVERIFIED_FIGURE", "body", f"Figure {m.group(0)!r} is not supported by the research or the requirement.")

    # 10. Quality smells (warnings only; Layer 3 judges these) ---------------------------
    checks.append("style_smells")
    lowered = text.lower()
    for phrase in GENERIC_PHRASES:
        if phrase in lowered:
            warn("GENERIC_PHRASE", "message", f"Generic phrase: {phrase!r}.")
    sentences = [s.strip().lower() for s in re.split(r"[.!?]\s+", draft.body) if len(s.strip()) > 20]
    for sentence, count in Counter(sentences).items():
        if count > 1:
            warn("REPEATED_SENTENCE", "body", f"Sentence repeated {count} times: {sentence[:60]!r}...")
    if not draft.personalization_points:
        warn("NO_PERSONALIZATION", "personalization_points", "Writer listed no personalisation points.")
    if ctx.sources and not draft.claims and req.channel == "email":
        warn("RESEARCH_UNUSED", "claims", "Research was available but the message makes no source-backed claims.")

    stats = {
        "body_words": body_words,
        "chars": len(text),
        "claims": len(draft.claims),
        "sources_available": len(ctx.sources),
        "max_words": max_words,
    }
    return ValidationReport(
        status="FAIL" if errors else "PASS", errors=errors, warnings=warnings, checks_run=checks, stats=stats
    )
