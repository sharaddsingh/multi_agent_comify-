"""Business Head orchestrator: route a founder instruction to the right department."""
from __future__ import annotations

import json
import re
import time

from ..nlp import emails_in
from ..store import now_iso
from . import analytics, growth, inbox, knowledge, ops, playground, support, templates
from .db import CopilotDB, new_id
from .models import AgentResult, CampaignIn, SupportDraftIn
from .workflow import build_graph, run_parallel

BUSINESS_INTENTS = {
    "support", "templates", "marketing", "inbox", "operations", "analytics",
    "knowledge", "playground",
}


def classify_rules(message: str) -> str:
    low = message.lower()
    if re.search(r"\b(sop|checklist|onboarding|meeting summar|vendor|escalation workflow)\b", low):
        return "operations"
    if re.search(r"weekly (business )?report|performance report|analytics|monthly revenue|customer acquisition cost|\bcac\b|refund rate|campaign roi|\broi\b", low):
        return "analytics"
    if re.search(r"marketing strategy|content calendar|linkedin|competitor|campaign|audience|persona|newsletter|instagram|\bmarketing\b", low):
        return "marketing"
    if re.search(r"inbox|unread email|classify (this )?email", low):
        return "inbox"
    writing = re.search(r"\b(write|draft|compose|email|mail|reply|likh)\b", low)
    if not writing and re.search(r"knowledge base|refund policy|cancellation policy|brand voice|company profile|\bfaqs?\b", low):
        return "knowledge"
    if re.search(r"test (this|scenario)|playground|evaluate", low):
        return "playground"
    if re.search(r"template library|save as template|list templates|payment reminder template|create (a )?template|\btemplate for\b", low):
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
        if department == "marketing":
            return self._marketing(message, wid)
        if department == "operations":
            return [self._operations(message, wid)]
        if department == "analytics":
            data = analytics.report(self.db, self.store)
            return [AgentResult(agent="Analytics", task_id=wid, status="ok", input_summary=message[:200], output=data)]
        if department == "knowledge":
            hits = knowledge.retrieve(self.db, message, 5)
            return [AgentResult(agent="Knowledge base", task_id=wid, status="ok" if hits else "needs_input",
                                input_summary=message[:200],
                                output={"matches": hits, "note": "No company knowledge is stored yet. Upload the reviewer PDF on the Knowledge page."},
                                sources=[{"id": h["id"], "title": h["title"], "kind": h["source_kind"]} for h in hits])]
        if department == "inbox":
            status = inbox.gmail_status()
            stored = inbox.unanswered(self.db)
            return [AgentResult(agent="Email intelligence", task_id=wid,
                                status="ok" if status["available"] or stored else "blocked",
                                input_summary=message[:200],
                                output={**status, "unanswered": len(stored),
                                        "note": status["note"] if not stored else f"{len(stored)} stored message(s) still need a reply."},
                                errors=[] if status["available"] or stored else [status["note"]])]
        if department == "playground":
            def _play(text: str) -> str:
                if classify_rules(text) == "playground":
                    return "I can run a stored scenario or evaluate a department request."
                return self.handle(text).get("reply", "")
            row = playground.run_one(self.db, message, None, _play)
            return [AgentResult(agent="Testing playground", task_id=wid, status="ok" if row["status"] == "PASS" else "blocked",
                                input_summary=message[:200], output=row)]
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
        if re.search(r"create|generate|banao|make", message, re.I):
            created = templates.generate(self.db, message)
            return AgentResult(agent="Template library", task_id=wid, status="ok", input_summary=message[:200],
                               output={"created": created, "templates": [created],
                                       "note": "Saved as a reusable template. Missing variables will be asked for when it is filled."})
        rows = templates.list_templates(self.db, q="")
        return AgentResult(agent="Template library", task_id=wid, status="ok", input_summary=message[:200],
                           output={"templates": [{"id": r["id"], "name": r["name"], "category": r["category"],
                                                  "variables": r["variables"]} for r in rows]})

    def _marketing(self, message: str, wid: str) -> list[AgentResult]:
        jobs = []
        if re.search(r"competitor|research|market|strategy", message, re.I):
            jobs.append(lambda: growth.research(self.db, message, self.search, wid))
        if re.search(r"audience|persona|customer profile|strategy", message, re.I):
            jobs.append(lambda: growth.audience(self.db, message, wid))
        steps = run_parallel(jobs) if jobs else []
        research = next((s for s in steps if s.agent == "Market research"), None)
        low = message.lower()
        wanted = []
        if "linkedin" in low:
            wanted.append("linkedin")
        if re.search(r"promotional email|email announcement|campaign email|\bemail\b", low) and "linkedin" in low:
            wanted.append("email")
        elif re.search(r"promotional email|campaign email", low):
            wanted.append("email")
        if "instagram" in low:
            wanted.append("instagram")
        if "blog" in low:
            wanted.append("blog")
        for fmt in wanted:
            steps.append(growth.content_piece(self.db, message, fmt, wid))
        if re.search(r"calendar|2-week|two-week|content calendar", low) or (wanted and "campaign" in low):
            steps.append(growth.content_calendar(self.db, message, wid))
        elif re.search(r"content|newsletter", low) and not wanted:
            steps.append(growth.content_calendar(self.db, message, wid))
        if re.search(r"campaign", message, re.I) and "strategy" not in message.lower():
            if len(message.split()) < 6:
                steps.append(AgentResult(agent="Campaign manager", task_id=wid, status="needs_input",
                                         input_summary=message, output={"missing": ["objective"]},
                                         uncertainty="A campaign needs an objective."))
            else:
                created = growth.create_campaign(self.db, CampaignIn(name=message[:60], objective=message[:400]))
                steps.append(AgentResult(agent="Campaign manager", task_id=wid, status="ok",
                                         input_summary=message[:200],
                                         output={"campaign": created, "published": False}))
        if not steps or re.search(r"strategy|marketing", message, re.I):
            steps.append(growth.strategy(self.db, message, wid, research))
        return steps

    def _operations(self, message: str, wid: str) -> AgentResult:
        low = message.lower()
        if re.search(r"\bsop\b", low):
            result = ops.generate_sop(self.db, message, wid)
            if re.search(r"test cases?", low):
                created = []
                for scenario in playground.scenarios(self.db)[:5]:
                    created.append(scenario["id"])
                result.output["test_cases"] = created
            return result
        if "checklist" in low or "onboarding" in low:
            return ops.checklist(self.db, message, wid)
        if "meeting" in low:
            return ops.meeting_summary(self.db, message, wid)
        if "vendor" in low:
            return ops.vendor_draft(self.db, message, wid)
        if "escalat" in low:
            return ops.escalation(self.db, message, wid)
        if "announce" in low:
            return ops.announcement(self.db, message, wid)
        if "improv" in low:
            return ops.improve(self.db, message, wid)
        return ops.generate_sop(self.db, message, wid)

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
            elif step.agent == "Operations":
                parts.append(step.output.get("document", {}).get("body") or json.dumps(step.output)[:1500])
            elif step.agent == "Market research":
                findings = step.output.get("findings") or []
                if findings:
                    lines = ["**Research sources**"]
                    for item in findings:
                        lines.append(f"- {item.get('fact', '')} ({item.get('url', 'no url')})")
                    lines.append(step.output.get("note") or "Facts are limited to retrieved sources.")
                    parts.append("\n".join(lines))
                else:
                    parts.append(step.output.get("note") or step.uncertainty or "No research sources were retrieved.")
            elif step.agent == "Marketing strategy":
                recs = "\n".join(f"- {r}" for r in step.output.get("recommendations", []))
                assumptions = "\n".join(f"- {a}" for a in step.output.get("assumptions", []))
                extra = step.output.get("challenge") or ""
                comparison = step.output.get("comparison") or ""
                block = f"**Marketing strategy**\n\nRecommendations:\n{recs}\n\nAssumptions:\n{assumptions}"
                if extra:
                    block = extra + "\n\n" + block
                if comparison:
                    block = comparison + "\n\n" + block
                parts.append(block)
            elif step.agent == "Analytics":
                c = step.output["communication"]
                unavailable = step.output.get("unavailable") or {}
                missing_metrics = "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in unavailable.items())
                parts.append(f"Stored runs: **{c['runs']}**. Estimated model cost: **${c['cost_usd']:.4f}**. "
                             f"Unavailable metrics: {missing_metrics}")
            elif step.agent == "Email intelligence":
                parts.append(step.output.get("note") or json.dumps(step.output))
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
            elif step.agent == "Testing playground":
                parts.append(f"Test {step.output.get('status')}: {step.output.get('explanation')}")
            elif step.agent == "Content marketing":
                if step.output.get("calendar"):
                    days = "\n".join(
                        f"- Day {d['day']}: {d['channel']} — {d['idea']} ({d['status']})"
                        for d in step.output["calendar"])
                    parts.append("**Content calendar (drafts only)**\n" + days + "\n\nNothing was published.")
                else:
                    parts.append(step.output.get("body") or step.output.get("note") or "Content drafts are ready.")
            elif step.agent == "Campaign manager":
                campaign = (step.output.get("campaign") or {})
                parts.append(f"Campaign draft **{campaign.get('name', 'campaign')}** is saved. Published: false. Nothing was posted or sent.")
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
