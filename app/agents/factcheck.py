"""Layer 3a: fact check. Does each claim say what its cited source says?

The rule check (layer 2) only proves a claim cites a source that exists. This
agent closes the gap with one small, cheap LLM call that compares every claim
with the text of the sources it cites, and also looks for factual statements
the writer put in the message without listing them as claims.

The model only gives verdicts; the pass/fail decision is code:
- any claim "not_supported"            -> FAIL (UNSUPPORTED_BY_SOURCE)
- any factual statement left unlisted   -> FAIL (UNLISTED_CLAIM)
- "unclear", or a claim with no verdict -> warning only
A FAIL goes back to the writer with the reasons, like a rule-check failure.
"""
from __future__ import annotations

import json

from ..llm import LLMProvider, Usage
from ..models import DraftMessage, FactCheckOutput, FactCheckReport, Issue, Requirement, ResearchContext

SYSTEM = """You are a strict fact checker for an outgoing message. You see the sender's request, the
search results (sources), the factual claims the writer listed with the source ids they cite, and the
message text.

1. For EVERY claim, read only the sources it cites and decide:
   - supported: the source text states this (paraphrase is fine).
   - not_supported: the source doesn't say this, says something different, or the claim adds details
     (numbers, dates, names, superlatives) that the source doesn't contain.
   - unclear: the source is related but too vague to confirm or reject.
   Return one verdict per claim, using its claim_index.
2. List unlisted_claims: SPECIFIC, CHECKABLE facts in the message about the RECIPIENT, their
   ORGANISATION or THIRD PARTIES (an event, launch, achievement, plan, number, date, product, customer,
   or a named fact) that are neither in the claims list nor stated in the request or any source.
   Everything in the request is backed: the recipient's name, role, organisation, and anything in the
   purpose, preferences or notes.
   Do NOT list: greetings; opinions; questions; calls to action; general or hedged remarks about the
   industry or common challenges ("growing teams often find scheduling hard"); and statements about
   the sender's own offer or company (the sender is responsible for those).
   When in doubt whether something is a specific fact, leave it out of unlisted_claims.
Be literal. Do not use outside knowledge."""


def check(req: Requirement, ctx: ResearchContext, draft: DraftMessage, llm: LLMProvider,
          model: str) -> tuple[FactCheckReport, Usage]:
    claims = [{"claim_index": i, "text": c.text, "source_ids": c.source_ids} for i, c in enumerate(draft.claims)]
    sources = [{"id": s.id, "title": s.title, "text": s.snippet} for s in ctx.sources]
    prompt = (
        "<requirement>\n" + req.model_dump_json(indent=2, exclude={"research_topics"}) + "\n</requirement>\n\n"
        "<sources>\n" + json.dumps(sources, indent=2) + "\n</sources>\n\n"
        "<claims>\n" + json.dumps(claims, indent=2) + "\n</claims>\n\n"
        "<message>\n" + "\n\n".join(p for p in [draft.subject or "", draft.full_text()] if p) + "\n</message>\n\n"
        "Check every claim and list any unlisted factual statements."
    )
    out, usage = llm.structured(model=model, system=SYSTEM, prompt=prompt, schema=FactCheckOutput,
                                max_tokens=1500, task="factcheck")
    return decide(draft, out), usage


def decide(draft: DraftMessage, out: FactCheckOutput) -> FactCheckReport:
    """Deterministic policy over the model's verdicts."""
    by_index = {v.claim_index: v for v in out.verdicts if 0 <= v.claim_index < len(draft.claims)}
    errors: list[Issue] = []
    warnings: list[Issue] = []
    rows = []
    for i, c in enumerate(draft.claims):
        v = by_index.get(i)
        verdict, reason = (v.verdict, v.reason) if v else ("unclear", "The fact checker gave no verdict for this claim.")
        rows.append({"text": c.text, "source_ids": c.source_ids, "verdict": verdict, "reason": reason})
        cited = ", ".join(c.source_ids)
        if verdict == "not_supported":
            errors.append(Issue(code="UNSUPPORTED_BY_SOURCE", field=f"claims[{i}]", severity="error",
                                message=f"{cited} doesn't support {c.text!r}: {reason} Remove it or say only what {cited} says."))
        elif verdict == "unclear":
            warnings.append(Issue(code="UNCLEAR_SUPPORT", field=f"claims[{i}]", severity="warning",
                                  message=f"Couldn't confirm {c.text!r} from {cited}: {reason}"))
    unlisted = [u for u in out.unlisted_claims if u.text.strip()]
    for u in unlisted:
        errors.append(Issue(code="UNLISTED_CLAIM", field="body", severity="error",
                            message=f"Unbacked statement {u.text!r}: {u.reason} Remove it, or base it on a source and list it as a claim."))
    return FactCheckReport(status="FAIL" if errors else "PASS", claims=rows, unlisted_claims=unlisted,
                           errors=errors, warnings=warnings)
