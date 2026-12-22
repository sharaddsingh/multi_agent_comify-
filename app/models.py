"""Structured contracts passed between agents.

Every agent reads and writes one of these Pydantic models, so each hand-off is
plain, inspectable JSON. The models the LLM fills in (ResearchOutput,
DraftMessage, QualityDecision) are deliberately loose; the strict rules live in
the deterministic Layer 2 validator, which is the point of that layer.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, StringConstraints

Channel = Literal["email", "chat"]
ShortText = Annotated[str, StringConstraints(max_length=500)]


# ---------- Input ----------
class Requirement(BaseModel):
    """What the user wants communicated, and to whom."""

    channel: Channel = "email"
    recipient_name: str = Field(max_length=120)
    recipient_email: Optional[str] = Field(default=None, max_length=254)
    recipient_org: Optional[str] = Field(default=None, max_length=160)
    recipient_role: Optional[str] = Field(default=None, max_length=120)
    sender_name: str = Field(max_length=120)
    sender_org: Optional[str] = Field(default=None, max_length=160)
    purpose: str = Field(max_length=2000, description="What the message should achieve.")
    tone: str = Field(default="friendly, professional", max_length=200)
    preferences: list[ShortText] = Field(default_factory=list, max_length=20, description="Extra wishes, e.g. 'mention our webinar'.")
    max_words: Optional[int] = None
    research_topics: list[ShortText] = Field(default_factory=list, max_length=4, description="Optional extra search queries.")


# ---------- Layer 1: research ----------
class SearchResult(BaseModel):
    id: str  # e.g. "S1" - claims cite these ids
    title: str
    url: str
    snippet: str


class Finding(BaseModel):
    fact: str
    source_ids: list[str]
    relevance: str


class ResearchOutput(BaseModel):
    """What the research LLM returns."""

    findings: list[Finding]
    summary: str


class ResearchContext(BaseModel):
    queries: list[str]
    sources: list[SearchResult]
    findings: list[Finding]
    summary: str
    sample_data: bool = False  # True when the sources are invented demo snippets (SEARCH_PROVIDER=mock)


# ---------- Layer 1: personalised draft ----------
class Claim(BaseModel):
    text: str = Field(description="A factual statement made in the message about the recipient or their organisation.")
    source_ids: list[str] = Field(description="Ids of the sources (S1, S2...) that support it.")


class DraftMessage(BaseModel):
    """What the writer LLM returns."""

    subject: Optional[str] = Field(default=None, description="Email subject line; null for chat.")
    greeting: str
    body: str
    closing: str
    signature: str
    claims: list[Claim]
    personalization_points: list[str]

    def full_text(self) -> str:
        parts = [self.greeting, self.body, self.closing, self.signature]
        return "\n\n".join(p.strip() for p in parts if p and p.strip())


# ---------- Layer 2: deterministic validation ----------
class Issue(BaseModel):
    code: str
    field: str
    message: str
    severity: Literal["error", "warning"]


class ValidationReport(BaseModel):
    status: Literal["PASS", "FAIL"]
    errors: list[Issue]
    warnings: list[Issue]
    checks_run: list[str]
    stats: dict


# ---------- Layer 3a: fact check (claims vs. their sources) ----------
class ClaimVerdict(BaseModel):
    claim_index: int = Field(description="Index of the claim in the <claims> list.")
    verdict: Literal["supported", "not_supported", "unclear"] = Field(
        description="supported: the cited source text states this. not_supported: it doesn't, or says something "
        "different. unclear: the source is related but too vague to confirm.")
    reason: str = Field(description="One short sentence quoting or pointing at the source text.")


class UnlistedClaim(BaseModel):
    text: str = Field(description="The factual sentence from the message.")
    reason: str = Field(description="Why it isn't backed by the requirement or any source.")


class FactCheckOutput(BaseModel):
    """What the fact-check model returns."""
    verdicts: list[ClaimVerdict]
    unlisted_claims: list[UnlistedClaim] = Field(
        description="Factual statements in the message about the recipient, their organisation or third parties that "
        "are not in the claims list and are not supported by the requirement or any source. Empty if none.")


class FactCheckReport(BaseModel):
    status: Literal["PASS", "FAIL"]
    claims: list[dict]  # {text, source_ids, verdict, reason}
    unlisted_claims: list[UnlistedClaim]
    errors: list[Issue]
    warnings: list[Issue]


# ---------- Layer 3: quality decision ----------
class QualityScores(BaseModel):
    relevance: int = Field(description="1-5: does it serve the stated purpose?")
    personalization: int = Field(description="1-5: is it specific to this recipient, using the research?")
    clarity: int = Field(description="1-5: clear, concise, natural, not generic or repetitive.")
    channel_fit: int = Field(description="1-5: right length, format and tone for the channel.")


class QualityDecision(BaseModel):
    decision: Literal["APPROVED", "REJECTED", "NEEDS_REVISION"]
    scores: QualityScores
    explanation: str = Field(description="One or two sentences explaining the decision.")
    revision_instructions: list[str] = Field(description="Concrete fixes if NEEDS_REVISION, else empty.")


class AuthorizeSend(BaseModel):
    confirm: bool
    authorized_by: str
