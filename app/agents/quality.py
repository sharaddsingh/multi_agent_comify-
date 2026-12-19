"""Layer 3: final quality and decision agent (lightweight LLM + deterministic guard rails)."""
from __future__ import annotations

import json

from ..channels import rules_for
from ..llm import LLMProvider, Usage
from ..models import DraftMessage, QualityDecision, Requirement, ResearchContext, ValidationReport

JUDGE_SYSTEM = """You are the final reviewer of an outgoing {channel} message. It has already passed
structural checks (fields, length, links, cited sources) and a fact check of every claim against its
source, so judge only its quality.

Score each dimension from 1 (poor) to 5 (excellent):
- relevance: does it achieve the stated purpose and respect the sender's preferences?
- personalization: does it use specific, accurate details about this recipient rather than generic flattery?
- clarity: is it natural, concise, and free of filler, repetition, and buzzwords?
- channel_fit: are the length, structure and tone right for {channel}? ({style_hint})

Then decide:
- APPROVED: every score is 3 or more and the message could be sent as-is.
- NEEDS_REVISION: fixable problems; give concrete, specific revision_instructions.
- REJECTED: inappropriate, off-purpose, misleading, or not worth revising.
Keep the explanation to one or two sentences."""

PASS_MARK = 3


def judge(
    req: Requirement, ctx: ResearchContext, draft: DraftMessage, report: ValidationReport, llm: LLMProvider, model: str
) -> tuple[QualityDecision, Usage]:
    rules = rules_for(req.channel)
    prompt = (
        "<requirement>\n" + req.model_dump_json(indent=2) + "\n</requirement>\n\n"
        "<research_summary>\n" + ctx.summary + "\n</research_summary>\n\n"
        "<message>\n" + draft.model_dump_json(indent=2, include={"subject", "greeting", "body", "closing", "signature", "personalization_points"}) + "\n</message>\n\n"
        "<validator_warnings>\n" + json.dumps([w.message for w in report.warnings]) + "\n</validator_warnings>\n\n"
        "Review the message and return your decision."
    )
    decision, usage = llm.structured(
        model=model,
        system=JUDGE_SYSTEM.format(channel=req.channel, style_hint=rules.style_hint),
        prompt=prompt,
        schema=QualityDecision,
        max_tokens=2000,
        task="judge",
    )
    return enforce_policy(decision), usage


def enforce_policy(d: QualityDecision) -> QualityDecision:
    """Deterministic guard: the LLM may not approve a message that it scored below the pass mark."""
    scores = d.scores.model_dump()
    clamped = {k: max(1, min(5, int(v))) for k, v in scores.items()}
    low = [k for k, v in clamped.items() if v < PASS_MARK]
    decision = d.decision
    instructions = list(d.revision_instructions)
    explanation = d.explanation
    if decision == "APPROVED" and low:
        decision = "NEEDS_REVISION"
        explanation += f" (Overridden: scored below {PASS_MARK} on {', '.join(low)}.)"
        instructions = instructions or [f"Improve {k.replace('_', ' ')}." for k in low]
    if decision == "NEEDS_REVISION" and not instructions:
        instructions = ["Improve the overall quality and personalisation of the message."]
    return QualityDecision(
        decision=decision,
        scores=clamped,
        explanation=explanation.strip(),
        revision_instructions=instructions if decision == "NEEDS_REVISION" else [],
    )
