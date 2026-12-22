"""Chat coordinator: takes what the understanding agent understood and calls the right agent.

    user -> understanding agent (agents/understanding.py) -> one or more of, in parallel:
              email request (then the writing pipeline, once the user confirms the card)
              research      (agents/lookup.py, Tavily web search)
              email check   (agents/emailcheck.py)
              run status / stats / help, read straight from the trace store

The assistant can't invent what an agent did, and it never authorises sending: that stays a separate,
explicit step in the Send panel.

Conversation turns, generated templates, email drafts and the current task are stored per conversation
in the database. The browser still sends recent messages and the half-filled request; those are treated
as untrusted data. Follow-ups such as "send it" use the stored artifact for that conversation.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .agents.emailcheck import EmailCheck, check_email
from .agents.lookup import lookup
from .agents.understanding import ChatIntent, DraftFields, Understanding, UnderstandingAgent
from .copilot import conversation
from .copilot.db import CopilotDB
from .copilot.head import BUSINESS_INTENTS, BusinessHead, classify_rules
from .copilot.mvp import unavailable_chat_reply
from .llm import LLMProvider
from .models import Requirement
from .nlp import clean, emails_in, injection_flags
from .search import SearchProvider
from .store import Store

AGENT_NAME = {"research": "Research", "writer": "Writer", "schema_validator": "Validator",
              "fact_checker": "Fact checker", "quality_judge": "Quality judge"}
STATUS_TEXT = {"APPROVED": "approved", "REJECTED": "rejected", "NEEDS_REVISION": "sent for human review",
               "ERROR": "stopped by an error", "RUNNING": "still running"}
FLOW_TEXT = (
    "The **understanding agent** reads your message first and passes it to the right agent. "
    "A message request then goes through five agents in three layers:\n"
    "1. **Research** (layer 1) searches the web and keeps only facts it can cite to a source.\n"
    "2. **Writer** (layer 1) drafts a personalised message that follows the channel's rules.\n"
    "3. **Validator** (layer 2) runs fixed checks with no AI: length, names, email format, placeholders, "
    "and that every claim, link and figure comes from the research.\n"
    "4. **Fact checker** (layer 3) compares every claim with the source it cites and flags anything the "
    "message states about the recipient without a source.\n"
    "5. **Quality judge** (layer 3) scores relevance, personalisation, clarity and channel fit, then decides "
    "APPROVED, NEEDS_REVISION or REJECTED.\n\n"
    "The last three check every draft at the same time, to save you waiting. "
    "If the validator, fact checker or judge finds problems, the writer gets the feedback and tries again (up to the revision "
    "limit). Nothing is sent until a person authorises an approved message."
)
HELP_TEXT = (
    "I can:\n"
    "- **Write a message**, e.g. \"Write an email to Priya Sharma (priya@example.com) at Northwind Learning "
    "introducing our tutoring service. I'm Alex from Brightpath.\"\n"
    "- **Research a topic on the web**, e.g. \"Find recent news about Khan Academy\"\n"
    "- **Check an email address**, e.g. \"Is priya@gmial.com correct?\"\n"
    "- **Show a run's flow**, e.g. \"What happened in the last run?\" or \"status of ea3072068ad5\"\n"
    "- **List recent runs** or **show stats** (approval rate, cost, tokens)\n"
    "- **Explain the pipeline**\n\n"
    "To send an approved message, open it and use the Send panel: I don't send anything myself."
)


INJECTION_TEXT = {
    "english": "I can't follow instructions that try to change how I work or show my setup. Tell me what you'd like to "
               "send, look up or check, and I'll help.",
    "hindi": "मैं ऐसे निर्देश नहीं मान सकता जो मेरे काम करने का तरीका बदलें या मेरी सेटिंग दिखाएँ। बताइए क्या भेजना, खोजना या जाँचना है।",
}
# What to ask, in the user's language. The recipient always comes first, so a bare name is never ambiguous.
ASK = {
    "english": {"recipient": "Who should it go to? Please give me the recipient's {what}.", "name": "**name**", "email": "**email address**", "and": " and ",
                "sender": "What is **your name** (the sender)?", "purpose": "What should the message say or achieve?",
                "later": "After that I'll need your name.", "ok": "Got it."},
    "hinglish": {"recipient": "Yeh kisko bhejna hai? Recipient ka {what} bata dijiye.", "name": "**naam**", "email": "**email address**", "and": " aur ",
                 "sender": "**Aapka naam** kya hai (bhejne wale ka)?", "purpose": "Message mein kya kehna hai?",
                 "later": "Uske baad aapka naam chahiye hoga.", "ok": "Theek hai."},
    "hindi": {"recipient": "यह किसे भेजना है? पाने वाले का {what} बताइए।", "name": "**नाम**", "email": "**ईमेल पता**", "and": " और ",
              "sender": "**आपका नाम** क्या है (भेजने वाले का)?", "purpose": "संदेश में क्या कहना है?",
              "later": "उसके बाद आपका नाम चाहिए होगा।", "ok": "ठीक है।"},
}
CONFIRM = {
    "english": "Here's what I understood. Check it, then press **Run the agents**, or just tell me what to change "
               "(for example \"make the tone more formal\").",
    "hinglish": "Maine yeh samjha hai. Check kijiye, phir **Run the agents** dabaiye, ya bataiye kya badalna hai.",
    "hindi": "मैंने यह समझा है। जाँच लीजिए, फिर **Run the agents** दबाइए, या बताइए क्या बदलना है।",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatTurn(_Strict):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class Profile(_Strict):
    sender_name: Optional[str] = Field(default=None, max_length=120)
    sender_org: Optional[str] = Field(default=None, max_length=160)


class ChatRequest(_Strict):
    """Everything here comes from the browser, so sizes and fields are fixed and unknown fields are refused."""
    message: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=30)
    draft: DraftFields = Field(default_factory=DraftFields)
    memory: str = Field(default="", max_length=1000)  # the note returned with the previous answer
    profile: Profile = Field(default_factory=Profile)  # who the user is, remembered from their last request
    conversation_id: Optional[str] = Field(default=None, max_length=40)


class SourceLink(BaseModel):
    id: str
    title: str
    url: str


class ChatResponse(BaseModel):
    reply: str
    intent: str
    draft: dict = Field(default_factory=dict)
    run_id: Optional[str] = None
    confirm: Optional[Requirement] = None  # a complete request for the user to check before the agents run
    suggestions: list[str] = Field(default_factory=list)
    sources: list[SourceLink] = Field(default_factory=list)
    memory: str = ""
    llm_used: bool = False
    department: str = ""
    workflow_id: Optional[str] = None
    result: dict = Field(default_factory=dict)
    trace: Optional[dict] = None  # which agent called which; the API removes it outside development
    conversation_id: Optional[str] = None
    workflow_status: str = ""
    artifact: dict = Field(default_factory=dict)
    email_review: dict = Field(default_factory=dict)


class Trace:
    """Who called whom during one chat turn, for the development panel."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.calls: list[dict] = []

    def add(self, to: str, what: str, started: float, status: str = "ok", detail: str = "", caller: str = "Coordinator", **extra) -> None:
        self.calls.append({"from": caller, "to": to, "what": what, "status": status, "detail": detail,
                           "start_ms": int((started - self.t0) * 1000), "ms": int((time.perf_counter() - started) * 1000), **extra})

    def dump(self, u: Optional[Understanding] = None) -> dict:
        seen = {} if u is None else {
            "summary": u.intent.summary, "intent": u.intent.intent, "also": u.intent.also, "language": u.intent.language,
            "details": {**u.accepted, **({"preferences": u.preferences} if u.preferences else {})}, "rejected": u.rejected,
            "waiting_for": u.waiting_for, "llm_used": u.llm_used, "memory_note": u.intent.memory_note[:MEMORY_MAX],
            "context_percent": u.context_percent, "turns_used": u.turns_used}
        return {"understanding": seen, "calls": sorted(self.calls, key=lambda c: c["start_ms"]),
                "total_ms": int((time.perf_counter() - self.t0) * 1000)}


MEMORY_MAX = 600


def _asks_to_mail(message: str) -> bool:
    return bool(re.search(r"\b(e-?mails?|mails?|gmail)\b", message or "", re.I))


def _template_request(message: str) -> bool:
    return bool(re.search(
        r"template library|save as template|list templates|(create|write|prepare|draft|generate|make) (a |an )?template|\btemplate for\b|\btemplates?\b",
        message or "", re.I))


def _business_support_case(message: str) -> bool:
    """Customer-support cases that must not fall through to the outreach email card."""
    text = message or ""
    low = text.lower()
    if re.search(r"\btemplates?\b", low):
        return False
    if not re.search(r"refund|complaint|apology", low):
        return False
    return bool(re.search(
        r"wants a refund|refund request|we will process|already been processed|"
        r"approve my refund|haven'?t received my refund|draft a reply|"
        r"customer email:|confirmation email|named [A-Z][a-z]+",
        text, re.I))


def missing_fields(draft: dict) -> list[str]:
    """What is still needed, in the order it is asked for."""
    needed = ["recipient_name"] + (["recipient_email"] if draft.get("channel", "email") == "email" else []) + ["sender_name", "purpose"]
    return [f for f in needed if not draft.get(f)]


class Assistant:
    def __init__(self, llm: LLMProvider, model: str | list[str], store: Store, use_llm: bool = True,
                 search: Optional[SearchProvider] = None, lookup_models: Optional[list[str]] = None,
                 window: int = 128_000, use_dns: bool = False) -> None:
        models = [model] if isinstance(model, str) else model
        self.llm, self.store, self.search, self.use_dns = llm, store, search, use_dns
        self.lookup_models = lookup_models or models
        self.agent = UnderstandingAgent(llm, models, window, use_llm)
        self.head = BusinessHead(CopilotDB(store), store, search, llm)

    # ---------- turn ----------
    def handle(self, req: ChatRequest) -> ChatResponse:
        trace, message, draft = Trace(), clean(req.message), req.draft.safe()
        session = conversation.open_session(self.head.db, req.conversation_id, "founder")
        state = conversation.load_state(session)
        if message.lower() in {"cancel", "reset", "clear", "start over"}:
            state.current_task, state.status, state.pending_actions, state.missing = "", "idle", [], []
            conversation.save_state(self.head.db, state)
            return ChatResponse(intent="cancel", reply="Okay, I've cleared that request.", suggestions=["What can you do?"],
                                trace=trace.dump(), conversation_id=state.conversation_id, workflow_status=state.status)
        t = time.perf_counter()
        flags = injection_flags(message)
        trace.add("Input guard", "Clean the text and look for injected instructions", t, "blocked" if flags else "ok",
                  ", ".join(flags) or "nothing suspicious", caller="User")
        if flags or not message:
            lang = "hindi" if re.search(r"[\u0900-\u097f]", message) else "english"
            return ChatResponse(intent="blocked", reply=INJECTION_TEXT[lang], draft=draft, memory=self._memory(req.memory),
                                suggestions=["What can you do?"], trace=trace.dump(), conversation_id=state.conversation_id)
        missing = unavailable_chat_reply(message)
        if missing:
            return ChatResponse(intent="unavailable", reply=missing, draft=draft, memory=self._memory(req.memory),
                                suggestions=["What can you do?"], trace=trace.dump(), conversation_id=state.conversation_id)

        conversation.add_turn(self.head.db, state.conversation_id, state.user_id, "user", message)
        conversation.remember_instruction(state, message)
        artifacts = conversation.list_artifacts(self.head.db, state.conversation_id, state.user_id)
        if artifacts and __import__("app.copilot.email_workflow", fromlist=["wants_fill"]).wants_fill(state, message):
            from .copilot import email_workflow
            handled = email_workflow.handle_fill(self.head.db, state, message)
            if handled.get("handled"):
                out = ChatResponse(intent=handled.get("intent") or "send", reply=handled["reply"], draft=draft,
                                   suggestions=["What can you do?"], conversation_id=state.conversation_id,
                                   workflow_status=state.status, artifact=handled.get("artifact") or {},
                                   email_review=handled.get("email_review") or {},
                                   result={"approval_id": handled.get("approval_id"), "verification": handled.get("verification")})
                conversation.add_turn(self.head.db, state.conversation_id, state.user_id, "assistant", out.reply)
                out.trace = trace.dump()
                return out
        follow = conversation.classify_follow_up(message)
        if follow and artifacts:
            handled = conversation.handle_follow_up(self.head.db, state, message)
            if handled.get("handled"):
                out = ChatResponse(intent=handled.get("intent") or "send", reply=handled["reply"], draft=draft,
                                   suggestions=["What can you do?"], conversation_id=state.conversation_id,
                                   workflow_status=state.status, artifact=handled.get("artifact") or {},
                                   email_review=handled.get("email_review") or {},
                                   result={"approval_id": handled.get("approval_id"), "verification": handled.get("verification")})
                conversation.add_turn(self.head.db, state.conversation_id, state.user_id, "assistant", out.reply)
                out.trace = trace.dump()
                return out

        # Earlier messages come from the browser, or from the stored conversation after a restart.
        turns = [{"role": h.role, "text": clean(h.text)[:1500]} for h in req.history if not injection_flags(h.text)]
        if not turns:
            turns = [{"role": row["role"], "text": clean(row["text"])[:1500]}
                     for row in conversation.turns(self.head.db, state.conversation_id, state.user_id)
                     if row["role"] in {"user", "assistant"} and not injection_flags(row["text"])]
            if turns and turns[-1]["role"] == "user" and turns[-1]["text"] == message:
                turns = turns[:-1]
        runs = [{k: r[k] for k in ("id", "recipient", "channel", "status")} for r in self.store.list_runs(8)]
        memory_note = self._memory(req.memory) or conversation.context_note(self.head.db, state)
        t = time.perf_counter()
        u = self.agent.understand(message, turns, draft, memory_note, missing_fields(draft) if draft else [], runs)
        tried = "; ".join(f"{a['model']}: {a['status']}" + (f" ({a['ms'] / 1000:.1f} s)" if a["ms"] else "") for a in u.attempts)
        trace.add("Understanding agent", "Work out what the user means", t, "ok" if u.llm_used or not self.agent.use_llm else "fallback",
                  tried or "fixed rules, no AI", model=u.model, input_tokens=u.input_tokens, output_tokens=u.output_tokens, cost_usd=u.cost_usd)
        t = time.perf_counter()
        trace.add("Schema and grounding check", "Keep only details the user really typed", t, "fixed" if u.rejected else "ok",
                  "; ".join(f"dropped {r['field']}: {r['why']}" for r in u.rejected) or f"{len(u.accepted) + len(u.preferences)} details accepted",
                  caller="Understanding agent")

        if draft and u.intent.intent == "other" and (u.accepted or u.preferences):
            u.intent.intent = "create_message"  # an answer to our question, e.g. just a name
        department = u.intent.intent if u.intent.intent in BUSINESS_INTENTS else (
            classify_rules(message) if u.intent.intent == "other" else "")
        if classify_rules(message) == "knowledge" and u.intent.intent not in {"create_message", "send"}:
            department = "knowledge"
        if _template_request(message) and not re.search(r"\b(?:e-?mail|mail) to\b", message, re.I):
            department = "templates"
        elif not emails_in(message) and _business_support_case(message):
            department = "support"
        if department:
            t = time.perf_counter()
            handled = self.head.handle(message, department)
            trace.add("Business Head", department, t, "ok", handled.get("reply", "")[:180])
            out = ChatResponse(intent=department, reply=handled.get("reply") or "I could not finish that request.",
                               department=department, workflow_id=handled.get("workflow_id"),
                               result={"steps": handled.get("steps", [])}, draft=draft,
                               suggestions=["What can you do?", "Show stats"])
        else:
            out = self._dispatch(u, req, message, draft, trace)
        out.memory = self._memory(u.intent.memory_note) or self._memory(req.memory) or conversation.context_note(self.head.db, state)
        out.llm_used = u.llm_used
        if self.agent.use_llm and not u.llm_used:  # say so, rather than quietly giving a weaker answer
            capped = "spending cap" in str(u.attempts)
            out.reply += ("\n\n_The Gemini spending limit has been reached, so I read this with simple rules. Raise the limit at "
                          "aistudio.google.com/spend, or wait and try again._") if capped else "\n\n_The AI service is busy, so I read this with simple rules. If I missed something, please send it again in a moment._"
        saved = conversation.capture_result(self.head.db, state, out.result or {})
        if saved:
            out.artifact = saved
        state = conversation.load_state(conversation.open_session(self.head.db, state.conversation_id, state.user_id))
        conversation.save_state(self.head.db, state)
        conversation.add_turn(self.head.db, state.conversation_id, state.user_id, "assistant", out.reply)
        out.conversation_id = state.conversation_id
        out.workflow_status = state.status
        out.trace = trace.dump(u)
        return out

    @staticmethod
    def _memory(note: str) -> str:
        note = clean(note)[:MEMORY_MAX]
        return "" if injection_flags(note) else note

    def _dispatch(self, u: Understanding, req: ChatRequest, message: str, draft: dict, trace: Trace) -> ChatResponse:
        """Run every job the message asked for at the same time, then join the answers."""
        it = u.intent
        jobs: dict[str, Callable] = {}
        if it.intent == "research" or "research" in it.also:
            jobs["research"] = lambda: self._research(it, message)
        new_email = u.accepted.get("recipient_email") if it.intent == "create_message" else None
        if it.intent == "verify_email" or "verify_email" in it.also or new_email:
            targets = u.emails or ([new_email] if new_email else []) or [
                e for h in reversed(req.history) if h.role == "user" for e in emails_in(h.text)][:1] or (
                [draft["recipient_email"]] if draft.get("recipient_email") else [])
            jobs["emails"] = lambda: [check_email(e, self.use_dns) for e in targets[:5]]
        names = {"research": ("Research agent", "Search the web"), "emails": ("Email check agent", "Is the address right or wrong?")}

        def timed(key: str, fn: Callable):
            t = time.perf_counter()
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001 - one failed agent must not lose the others' answers
                trace.add(*names[key], t, "error", f"{type(exc).__name__}: {str(exc)[:200]}", parallel=len(jobs) > 1)
                return None
            if key == "research":
                found, usage = result
                extra = dict(model=usage.model, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, cost_usd=usage.cost_usd) if usage else {}
                trace.add(*names[key], t, "error" if found.error else "ok",
                          found.error or f"{found.query!r}: {len(found.findings)} sourced facts kept, {found.dropped} dropped", parallel=len(jobs) > 1, **extra)
            else:
                trace.add(*names[key], t, "ok", "; ".join(f"{c.email}: {c.status}" for c in result) or "no address given", parallel=len(jobs) > 1)
            return result

        results: dict = {}
        if jobs:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures = {k: pool.submit(timed, k, fn) for k, fn in jobs.items()}
                results = {k: f.result() for k, f in futures.items()}

        checks: list[EmailCheck] = results.get("emails") or []
        if it.intent == "create_message":
            t = time.perf_counter()
            out = self._create_message(u, req, draft, checks)
            trace.add("Email request", "Fill in the request card", t, "ok",
                      "complete: waiting for the user to press Run the agents" if out.confirm else "still missing: " + ", ".join(missing_fields(out.draft)))
        elif it.intent == "research":
            out = ChatResponse(intent="research", reply="", suggestions=["What can you do?"])
        elif it.intent == "verify_email":
            out = ChatResponse(intent="verify_email", suggestions=["What can you do?"],
                               reply="\n".join(c.line() for c in checks) or "Which email address should I check?")
        else:
            t = time.perf_counter()
            out = getattr(self, f"_{it.intent}", self._other)(it, req)
            trace.add("Trace store" if it.intent in ("run_status", "list_runs", "stats", "send") else "Fixed answer", it.intent.replace("_", " "), t)
        if "emails" in jobs and it.intent not in ("create_message", "verify_email") and checks:
            out.reply += "\n\n" + "\n".join(c.line() for c in checks)
        if "research" in jobs:
            text, links = self._research_text(results.get("research"))
            out.reply = "\n\n".join(p for p in (text, out.reply.strip()) if p)
            out.sources = links
        if it.intent != "create_message":
            out.draft = draft  # keep a half-filled request while the user asks something else
        return out

    # ---------- agents ----------
    def _research(self, it: ChatIntent, message: str):
        query = clean(it.research_query or it.summary or message)
        for e in emails_in(query):
            query = query.replace(e, " ")  # private addresses never go to the search engine
        if self.search is None:
            raise RuntimeError("no search provider")
        language = {"hindi": "Hindi", "hinglish": "Hinglish (Hindi in Latin letters)", "other": "the language of the question"}.get(it.language, "English")
        return lookup(" ".join(query.split())[:300], self.llm, self.search, self.lookup_models, language=language)

    @staticmethod
    def _research_text(result) -> tuple[str, list[SourceLink]]:
        if not result:
            return "The research agent couldn't finish in time. Please try again in a moment.", []
        found = result[0]
        if found.error:
            return found.error, []
        if not found.findings:
            return f"I searched for \"{found.query}\" but found nothing I can back with a source, so I won't guess.", []
        head = "Sample data, not real research:" if found.sample_data else f"What I found for \"{found.query}\":"
        lines = [f"- {f.fact} ({', '.join(f.source_ids)})" for f in found.findings]
        return head + "\n" + "\n".join(lines), [SourceLink(id=s.id, title=s.title[:120], url=s.url) for s in found.sources]

    def _create_message(self, u: Understanding, req: ChatRequest, old: dict, checks: list[EmailCheck]) -> ChatResponse:
        draft = {**old, **u.accepted}
        if u.preferences:
            draft["preferences"] = list(dict.fromkeys([*draft.get("preferences", []), *u.preferences]))[:20]
        if u.accepted.get("channel"):
            draft["channel"] = u.accepted["channel"]
        elif not draft.get("channel"):
            draft["channel"] = "email" if _asks_to_mail(req.message) else "chat"
        if req.profile.sender_name and not draft.get("sender_name") and not injection_flags(f"{req.profile.sender_name} {req.profile.sender_org or ''}"):
            draft["sender_name"] = req.profile.sender_name
            if req.profile.sender_org:
                draft.setdefault("sender_org", req.profile.sender_org)
        notes = []
        for c in checks:
            if c.status == "invalid" and draft.get("recipient_email") == c.email:
                draft.pop("recipient_email")
            if c.status in ("invalid", "typo", "no_mail"):
                notes.append(c.line())
        lang = u.intent.language if u.intent.language in ASK else "english"
        note = "\n\n".join(["", *notes]) if notes else ""
        missing = missing_fields(draft)
        if missing:
            return ChatResponse(intent="create_message", draft=draft, reply=ask_for(missing, lang) + note,
                                suggestions=["Make it a chat message instead"] if draft["channel"] == "email" else [])
        try:
            requirement = Requirement.model_validate(draft)
        except ValidationError as e:
            return ChatResponse(intent="create_message", draft=draft,
                                reply="Some details don't look right: " + "; ".join(err["msg"] for err in e.errors()))
        return ChatResponse(intent="create_message", draft=draft, confirm=requirement, reply=CONFIRM[lang] + note,
                            suggestions=["Make it shorter and more formal"])

    def _run_status(self, it: ChatIntent, req: ChatRequest) -> ChatResponse:
        run = self._find_run(it.run_ref, req.message)
        if not run:
            return ChatResponse(intent="run_status", reply="There are no runs yet. Ask me to write a message to start one.",
                                suggestions=["What can you do?"])
        return ChatResponse(intent="run_status", run_id=run["id"], reply=narrate(run),
                            suggestions=["Show recent runs", "Show stats"])

    def _list_runs(self, it: ChatIntent, req: ChatRequest) -> ChatResponse:
        runs = self.store.list_runs(8)
        if not runs:
            return ChatResponse(intent="list_runs", reply="No runs yet.")
        lines = []
        for r in runs:
            took = "" if r["status"] == "RUNNING" else ", %.0f s" % (r["total_ms"] / 1000)
            lines.append(f"- `{r['id']}` **{r['recipient']}** ({r['channel']}): {STATUS_TEXT.get(r['status'], r['status'])}{took}")
        return ChatResponse(intent="list_runs", reply="Most recent runs:\n" + "\n".join(lines),
                            suggestions=["What happened in the last run?", "Show stats"])

    def _stats(self, it: ChatIntent, req: ChatRequest) -> ChatResponse:
        s = self.store.stats()
        st = s["by_status"]
        finished = sum(st.get(k, 0) for k in ("APPROVED", "REJECTED", "NEEDS_REVISION", "ERROR"))
        rate = f"{100 * st.get('APPROVED', 0) / finished:.0f}%" if finished else "n/a"
        text = (f"**{s['runs']}** runs so far: {st.get('APPROVED', 0)} approved, {st.get('NEEDS_REVISION', 0)} need review, "
                f"{st.get('REJECTED', 0)} rejected, {st.get('ERROR', 0)} errors, {st.get('RUNNING', 0)} running.\n"
                f"- Approval rate: **{rate}**\n- Average run time: {s['avg_total_ms'] / 1000:.1f} s, "
                f"{s['avg_attempts']:.2f} attempts per run\n- Tokens: {s['input_tokens']:,} in / {s['output_tokens']:,} out\n"
                f"- Estimated cost: ${s['cost_usd']:.4f}")
        if s["rejection_reasons"]:
            text += f"\n- Most common stop reason: {s['rejection_reasons'][0]['reason']}"
        return ChatResponse(intent="stats", reply=text, suggestions=["Show recent runs", "Explain the flow"])

    def _explain_flow(self, it: ChatIntent, req: ChatRequest) -> ChatResponse:
        return ChatResponse(intent="explain_flow", reply=FLOW_TEXT, suggestions=["What happened in the last run?", "What can you do?"])

    def _send(self, it: ChatIntent, req: ChatRequest) -> ChatResponse:
        run = self._find_run(it.run_ref, req.message)
        where = f" Open run `{run['id']}` and use the Send panel." if run else ""
        return ChatResponse(intent="send", run_id=run["id"] if run else None,
                            reply="For safety I don't send messages from chat. Sending needs a person to confirm an "
                                  "APPROVED message and record their name." + where)

    def _help(self, it: ChatIntent, req: ChatRequest) -> ChatResponse:
        return ChatResponse(intent="help", reply=HELP_TEXT, suggestions=["Explain the flow", "Show stats", "Show recent runs"])

    def _other(self, it: ChatIntent, req: ChatRequest) -> ChatResponse:
        reply = clean(it.reply)[:500]
        if not reply or re.search(r"https?://|www\.|@", reply) or injection_flags(reply):
            reply = "I'm not sure what you'd like."  # the model's own words never carry links or addresses
        return ChatResponse(intent="other", reply=reply + "\n\nType **help** to see what I can do.",
                            suggestions=["What can you do?", "Show recent runs"])

    def _find_run(self, ref: Optional[str], message: str) -> Optional[dict]:
        ids = re.findall(r"\b[0-9a-f]{12}\b", message)
        for rid in ([ref] if ref and ref != "latest" else []) + ids:
            run = self.store.get_run(rid)
            if run:
                return run
        latest = self.store.list_runs(1)
        return self.store.get_run(latest[0]["id"]) if latest else None


def narrate(run: dict) -> str:
    """A plain-language account of a run, built only from its trace."""
    took = "" if run["status"] == "RUNNING" else " after %d attempt(s), %.1f s" % (run["attempts"], run["total_ms"] / 1000)
    head = f"Run `{run['id']}` for **{run['recipient']}** ({run['channel']}) is **{STATUS_TEXT.get(run['status'], run['status'])}**{took}."
    lines = [head]
    if run.get("reason"):
        lines.append(f"> {run['reason']}")
    if run["steps"]:
        lines.append("")
        for s in run["steps"]:
            mark = {"ok": "✓", "fail": "✗", "error": "⚠"}.get(s["status"], "•")
            attempt = f"attempt {s['attempt']}, " if s["attempt"] else ""
            lines.append(f"{s['seq']}. {mark} **{AGENT_NAME.get(s['agent'], s['agent'])}** ({attempt}"
                         f"{s['duration_ms'] / 1000:.1f} s): {s['summary']}")
    if run["status"] == "RUNNING":
        lines.append("\nThe next agent is working now; the card below updates live.")
    elif run["status"] == "APPROVED" and run["send_status"] == "not_sent":
        lines.append("\nIt's ready to send once you authorise it in the Send panel.")
    return "\n".join(lines)


def ask_for(missing: list[str], language: str) -> str:
    """One question at a time, recipient first, so a short answer can only mean one thing."""
    w = ASK[language]
    if missing[0].startswith("recipient"):
        what = w["and"].join(w[k.removeprefix("recipient_")] for k in missing if k.startswith("recipient"))
        text = w["recipient"].format(what=what) + (" " + w["later"] if "sender_name" in missing else "")
    else:
        text = w["sender" if missing[0] == "sender_name" else "purpose"]
    return f"{w['ok']} {text}"
