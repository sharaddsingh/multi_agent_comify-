"""Business Head orchestrator: route a founder instruction to the right department."""
from __future__ import annotations

import json
import re
import time

from ..nlp import emails_in
from ..store import now_iso
from . import analytics, knowledge, support, templates
from .db import CopilotDB, new_id
from .models import AgentResult, SupportDraftIn
from .workflow import build_graph

BUSINESS_INTENTS = {
    "support", "templates", "analytics", "knowledge",
}


def _wants_template_list(message: str) -> bool:
    low = (message or "").lower()
    if re.search(r"\b(create|write|prepare|draft|generate|make|banao|save)\b", low):
        return False
    return bool(re.search(r"\b(list|show|library)\b|^\s*templates?\s*$", low))


def classify_rules(message: str) -> str:
    low = message.lower()
    if re.search(r"weekly (business )?report|performance report|analytics|show stats", low):
        return "analytics"
    writing = re.search(r"\b(write|draft|compose|email|mail|reply|likh)\b", low)
    if not writing and re.search(r"knowledge base|refund policy|cancellation policy|brand voice|company profile|\bfaqs?\b", low):
        return "knowledge"
    if re.search(r"template library|save as template|list templates|payment reminder template|(create|write|prepare|draft|generate|make) (a |an )?template|\btemplate for\b", low):
        return "templates"
    if re.search(r"refund|complaint|apology|payment fail|customer.*(mail|email)|mail likho", low):
        return "support"
    return ""


class BusinessHead:
    def __init__(self, db: CopilotDB, store, search=None, llm=None) -> None:
        self.db, self.store, self.search, self.llm = db, store, search, llm
        self.intents = BUSINESS_INTENTS
        self.graph, self.engine = build_graph(self)

    def classify(self, message: str) -> str:
        return classify_rules(message)

    def handle(self, message: str, intent: str = "") -> dict:
        started = time.perf_counter()
        wid = new_id()
        state = self.graph.invoke({
            "message": message, "intent": intent, "workflow_id": wid, "started": started, "steps": [],
        })
        if state.get("blocked"):
            return self._finish(wid, message, "blocked", state.get("reply") or "I can't follow instructions that try to change how I work.",
                                [], started)
        department = state.get("department") or ""
        if not department:
            return {}
        steps = state.get("steps") or []
        reply = state.get("reply") or self.compose_reply(department, steps)
        return self._finish(wid, message, department, reply, steps, started)

    def execute_department(self, message: str, department: str, wid: str, context: dict) -> list[AgentResult]:
        if department == "support":
            return [self._support(message, wid)]
        if department == "templates":
            return [self._templates(message, wid)]
        if department == "analytics":
            data = analytics.report(self.db, self.store)
            return [AgentResult(agent="Analytics", task_id=wid, status="ok", input_summary=message[:200], output=data)]
        if department == "knowledge":
            hits = knowledge.retrieve(self.db, message, 5)
            return [AgentResult(agent="Knowledge base", task_id=wid, status="ok" if hits else "needs_input",
                                input_summary=message[:200],
                                output={"matches": hits, "note": "No company knowledge is stored yet. Upload the reviewer PDF on the Knowledge page."},
                                sources=[{"id": h["id"], "title": h["title"], "kind": h["source_kind"]} for h in hits])]
        return []

    def compose_reply(self, department: str, steps: list[AgentResult]) -> str:
        return self._reply(department, steps)

    def _support(self, message: str, wid: str) -> AgentResult:
        emails = emails_in(message)
        name = ""
        m = re.search(r"\b(?:named|customer|to|for)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", message)
        if m:
            name = m.group(1)
        amount = ""
        am = re.search(r"(?:rs\.?|inr|₹|\$)\s?\d[\d,]*", message, re.I)
        if am:
            amount = am.group(0)
        order = ""
        om = re.search(r"\b(?:order|invoice)\s*#?\s*([A-Za-z0-9-]+)", message, re.I)
        if om:
            order = om.group(1)
        return support.draft(self.db, SupportDraftIn(
            situation=message, customer_name=name, customer_email=emails[0] if emails else "",
            order_id=order, refund_amount=amount, kind=support.classify(message),
        ), wid, llm=self.llm)

    def _templates(self, message: str, wid: str) -> AgentResult:
        if not _wants_template_list(message):
            try:
                created = templates.generate(self.db, message)
            except ValueError as exc:
                return AgentResult(agent="Template library", task_id=wid, status="needs_input",
                                   input_summary=message[:200],
                                   output={"missing": ["template purpose"], "note": str(exc)},
                                   uncertainty=str(exc))
            return AgentResult(agent="Template library", task_id=wid, status="ok", input_summary=message[:200],
                               output={"created": created, "templates": [created],
                                       "note": "Saved as a reusable template. Missing variables will be asked for when it is filled."})
        rows = templates.list_templates(self.db, q="")
        return AgentResult(agent="Template library", task_id=wid, status="ok", input_summary=message[:200],
                           output={"templates": [{"id": r["id"], "name": r["name"], "category": r["category"],
                                                  "variables": r["variables"]} for r in rows]})

    def _reply(self, department: str, steps: list[AgentResult]) -> str:
        parts = []
        for step in steps:
            if step.agent in {"Rule check", "Fact check", "Quality review", "Human approval"}:
                continue
            if step.status == "needs_input":
                missing = step.output.get("missing") or []
                note = step.output.get("note") or ""
                draft = step.output.get("body") or ""
                bits = []
                if missing:
                    bits.append("I need " + ", ".join(missing) + " before I can finish this.")
                if note:
                    bits.append(note)
                if draft:
                    bits.append(draft)
                if step.output.get("diagnostic"):
                    bits.append(step.output["diagnostic"])
                parts.append("\n\n".join(bits) if bits else (step.uncertainty or "I need a few more details."))
            elif step.status == "blocked" and step.agent == "Customer support":
                parts.append(step.output.get("note") or step.uncertainty or "I cannot follow that customer instruction.")
            elif step.agent == "Customer support" and step.output.get("body"):
                ver = step.output.get("verification") or {}
                parts.append(f"**{step.output['subject']}**\n\n{step.output['body']}\n\n"
                             f"Checks: {ver.get('status', 'not run')}. _{step.output['note']}_")
            elif step.agent == "Analytics":
                c = step.output["communication"]
                parts.append(f"Stored runs: **{c['runs']}**. Estimated model cost: **${c['cost_usd']:.4f}**.")
            elif step.agent == "Knowledge base":
                matches = step.output.get("matches") or []
                parts.append("\n".join(f"- {m['title']}: {m['body'][:500]}" for m in matches) or
                             "No company knowledge is stored yet. Upload the reviewer PDF on the Knowledge page.")
            elif step.agent == "Template library":
                if step.output.get("created"):
                    created = step.output["created"]
                    subject = created.get("subject") or "(no subject)"
                    variables = ", ".join(created.get("variables") or []) or "none"
                    parts.append(
                        f"**{created['name']}**\n\n"
                        f"Subject: {subject}\n\n"
                        f"{created.get('body') or ''}\n\n"
                        f"Variables: {variables}\n\n"
                        "Saved in the template library."
                    )
                else:
                    rows = step.output.get("templates") or []
                    parts.append("Templates:\n" + "\n".join(f"- {r['name']} ({r['category']})" for r in rows))
            elif step.errors:
                parts.append("; ".join(step.errors))
            else:
                parts.append(step.output.get("note") or f"{step.agent} finished.")
        return "\n\n".join(parts)

    def _finish(self, wid: str, message: str, department: str, reply: str, steps: list[AgentResult], started: float) -> dict:
        ms = int((time.perf_counter() - started) * 1000)
        self.db.execute(
            "INSERT INTO workflows (id, instruction, department, status, result_json, created_at, duration_ms) VALUES (?,?,?,?,?,?,?)",
            (wid, message[:2000], department, "ok", json.dumps({"reply": reply[:4000], "engine": self.engine}, ensure_ascii=False), now_iso(), ms),
        )
        for step in steps:
            self.db.execute(
                "INSERT INTO workflow_steps (workflow_id, agent, status, summary, output_json, duration_ms, created_at) VALUES (?,?,?,?,?,?,?)",
                (wid, step.agent, step.status, step.input_summary, step.model_dump_json(), step.duration_ms, now_iso()),
            )
        return {"workflow_id": wid, "department": department, "reply": reply,
                "steps": [s.model_dump() for s in steps], "duration_ms": ms, "engine": self.engine}
