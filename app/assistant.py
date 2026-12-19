"""Chat assistant: talk to the pipeline in plain language.

One small LLM call turns the user's message into a structured intent
(`ChatIntent`). Everything after that is deterministic: run status, stats and
the flow explanation are read straight from the trace store, so the assistant
can't invent what an agent did. New messages go through the normal three-layer
pipeline. The assistant never authorises sending: that stays a separate,
explicit step in the Send panel.

The server keeps no chat state. The browser sends back the partly filled
request (`draft`) with each message, so details can be given over several turns.
"""
from __future__ import annotations

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from .llm import LLMError, LLMProvider
from .models import Requirement
from .store import Store

AGENT_NAME = {"research": "Research", "writer": "Writer", "schema_validator": "Validator",
              "fact_checker": "Fact checker", "quality_judge": "Quality judge"}
STATUS_TEXT = {"APPROVED": "approved", "REJECTED": "rejected", "NEEDS_REVISION": "sent for human review",
               "ERROR": "stopped by an error", "RUNNING": "still running"}
REQ_FIELDS = ["channel", "recipient_name", "recipient_email", "recipient_org", "recipient_role",
              "sender_name", "sender_org", "purpose", "tone"]
FIELD_LABEL = {"recipient_name": "the recipient's name", "recipient_email": "the recipient's email address",
               "sender_name": "your name (the sender)", "purpose": "what the message should achieve"}

FLOW_TEXT = (
    "Every request goes through five agents in three layers:\n"
    "1. **Research** (layer 1) searches the web and keeps only facts it can cite to a source.\n"
    "2. **Writer** (layer 1) drafts a personalised message that follows the channel's rules.\n"
    "3. **Validator** (layer 2) runs fixed checks with no AI: length, names, email format, placeholders, "
    "and that every claim, link and figure comes from the research.\n"
    "4. **Fact checker** (layer 3) compares every claim with the source it cites and flags anything the "
    "message states about the recipient without a source.\n"
    "5. **Quality judge** (layer 3) scores relevance, personalisation, clarity and channel fit, then decides "
    "APPROVED, NEEDS_REVISION or REJECTED.\n\n"
    "If the validator, fact checker or judge finds problems, the writer gets the feedback and tries again (up to the revision "
    "limit). Nothing is sent until a person authorises an approved message."
)
HELP_TEXT = (
    "I can:\n"
    "- **Write a message**, e.g. \"Write an email to Priya Sharma (priya@example.com) at Northwind Learning "
    "introducing our tutoring service. I'm Alex from Brightpath.\"\n"
    "- **Show a run's flow**, e.g. \"What happened in the last run?\" or \"status of ea3072068ad5\"\n"
    "- **List recent runs** or **show stats** (approval rate, cost, tokens)\n"
    "- **Explain the pipeline**\n\n"
    "To send an approved message, open it and use the Send panel: I don't send anything myself."
)


class ChatIntent(BaseModel):
    intent: Literal["create_message", "run_status", "list_runs", "stats", "explain_flow", "send", "help", "other"] = Field(
        description="create_message: user wants a new email/chat message written. run_status: asks what happened / "
        "flow / progress of a run. list_runs: wants recent runs. stats: totals, cost, approval rate. explain_flow: how "
        "the pipeline works. send: wants a message sent. help: what can you do. other: anything else.")
    reply: str = Field(description="For 'other' and 'help': a short helpful answer in the user's language. Otherwise a "
                       "one-line acknowledgement in the user's language.")
    run_ref: Optional[str] = Field(default=None, description="For run_status/send: a run id from the list, or 'latest'.")
    channel: Optional[Literal["email", "chat"]] = None
    recipient_name: Optional[str] = None
    recipient_email: Optional[str] = None
    recipient_org: Optional[str] = None
    recipient_role: Optional[str] = None
    sender_name: Optional[str] = None
    sender_org: Optional[str] = None
    purpose: Optional[str] = Field(default=None, description="What the message should achieve, in English.")
    tone: Optional[str] = None
    preferences: list[str] = Field(default_factory=list)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list)
    draft: dict = Field(default_factory=dict)


class ChatResponse(BaseModel):
    reply: str
    intent: str
    draft: dict = Field(default_factory=dict)
    run_id: Optional[str] = None
    confirm: Optional[Requirement] = None  # a complete request for the user to check before the agents run
    suggestions: list[str] = Field(default_factory=list)
    llm_used: bool = False


SYSTEM = """You route messages for the control panel of a multi-agent message-writing pipeline.
Read the user's latest message (it may be in English, Hindi or Hinglish) and return the intent as JSON.
Only extract details the user actually gave, in this message or earlier in the conversation; never invent names,
emails or organisations. If the user refers to a run ("last run", "Priya's message", an id), set run_ref to the
matching id from <recent_runs>, or 'latest'. Keep `reply` to one or two sentences."""


class Assistant:
    def __init__(self, llm: LLMProvider, model: str, store: Store, use_llm: bool = True) -> None:
        self.llm, self.model, self.store, self.use_llm = llm, model, store, use_llm

    # ---------- intent ----------
    def understand(self, req: ChatRequest) -> tuple[ChatIntent, bool]:
        if self.use_llm:
            runs = [{k: r[k] for k in ("id", "recipient", "channel", "status", "created_at")} for r in self.store.list_runs(8)]
            history = "\n".join(f"{t.role}: {t.text[:500]}" for t in req.history[-6:])
            prompt = (f"<recent_runs>\n{json.dumps(runs)}\n</recent_runs>\n<draft_so_far>\n{json.dumps(req.draft)}\n</draft_so_far>\n"
                      f"<conversation>\n{history}\n</conversation>\n<message>\n{req.message}\n</message>")
            try:
                intent, _ = self.llm.structured(model=self.model, system=SYSTEM, prompt=prompt, schema=ChatIntent,
                                                max_tokens=800, task="chat")
                return intent, True
            except (LLMError, ValidationError, Exception):  # noqa: BLE001 - fall back to rules on any provider failure
                pass
        return rule_intent(req.message), False

    # ---------- turn ----------
    def handle(self, req: ChatRequest) -> ChatResponse:
        if req.message.strip().lower() in {"cancel", "reset", "clear", "start over"}:
            return ChatResponse(intent="cancel", reply="Okay, I've cleared that request.", suggestions=["What can you do?"])
        intent, used = self.understand(req)
        if req.draft and intent.intent == "other":
            # mid-way through collecting details: treat the answer as more details
            intent = intent.model_copy(update={**rule_intent("write " + req.message).model_dump(exclude={"intent", "reply"},
                                                exclude_none=True), "intent": "create_message"})
        out = getattr(self, f"_{intent.intent}", self._other)(intent, req)
        if intent.intent != "create_message":
            out.draft = req.draft  # keep a half-filled request while the user asks something else
        out.llm_used = used
        return out

    def _create_message(self, it: ChatIntent, req: ChatRequest) -> ChatResponse:
        draft = {k: v for k, v in req.draft.items() if v not in (None, "", [])}
        for f in REQ_FIELDS:
            v = getattr(it, f)
            if v:
                draft[f] = v.strip() if isinstance(v, str) else v
        if it.preferences:
            draft["preferences"] = list(dict.fromkeys([*draft.get("preferences", []), *it.preferences]))
        draft.setdefault("channel", "email")
        needed = ["recipient_name", "sender_name", "purpose"] + (["recipient_email"] if draft["channel"] == "email" else [])
        missing = [f for f in needed if not draft.get(f)]
        if missing:
            return ChatResponse(intent="create_message", draft=draft,
                                reply=f"Happy to write that {draft['channel']}. I still need "
                                      f"{_join([FIELD_LABEL.get(f, f) for f in missing])}.",
                                suggestions=["Make it a chat message instead"] if draft["channel"] == "email" else [])
        try:
            requirement = Requirement.model_validate(draft)
        except ValidationError as e:
            return ChatResponse(intent="create_message", draft=draft,
                                reply="Some details don't look right: " + "; ".join(err["msg"] for err in e.errors()))
        return ChatResponse(intent="create_message", draft=draft, confirm=requirement,
                            reply="Here's what I understood. Check it, then press **Run the agents**, or just tell me "
                                  "what to change (for example \"make the tone more formal\").",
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
        reply = it.reply.strip() if it.reply and it.reply.strip() else "I'm not sure what you'd like."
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


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------- rule-based fallback (mock provider, or when the LLM is unavailable) ----------
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def rule_intent(message: str) -> ChatIntent:
    m = message.strip()
    low = m.lower()
    has = lambda *words: any(w in low for w in words)  # noqa: E731
    if has("send", "bhej"):
        return ChatIntent(intent="send", reply="", run_ref="latest")
    if has("write", "draft", "compose", "likh", "message to", "email to", "mail to", "chat to") or EMAIL_RE.search(m):
        it = ChatIntent(intent="create_message", reply="")
        it.channel = "chat" if has("chat") and not has("email", "mail") else "email"
        if (e := EMAIL_RE.search(m)):
            it.recipient_email = e.group(0)
        if (n := re.search(r"\bto ([A-Z][\w'-]+(?: [A-Z][\w'-]+)?)", m)):
            it.recipient_name = n.group(1)
        if (o := re.search(r"\bat ([A-Z][\w&'-]+(?: [A-Z][\w&'-]+)*)", m)):
            it.recipient_org = o.group(1)
        if (s := re.search(r"\b(?:i'm|i am|from|regards,?)\s+([A-Z][\w'-]+)", m, re.I)):
            it.sender_name = s.group(1)
        if (p := re.search(r"\b(?:about|introducing|to tell (?:them|him|her)|regarding|that)\s+(.+)", m, re.I)):
            it.purpose = p.group(1).strip().rstrip(".")
        if (t := re.search(r"\b((?:more |less |very )?(?:formal|friendly|casual|warm|polite|professional|brief|shorter|concise)(?:[ ,and]+(?:more )?(?:formal|friendly|casual|warm|polite|professional|brief|shorter|concise))*)", m, re.I)):
            it.tone = t.group(1).strip()
        return it
    if re.search(r"\b[0-9a-f]{12}\b", low) or has("status", "flow of", "happen", "progress", "last run", "kya hua", "chal raha", "running"):
        return ChatIntent(intent="run_status", reply="", run_ref="latest")
    if has("stat", "how many", "cost", "approval rate", "kitne", "summary", "total"):
        return ChatIntent(intent="stats", reply="")
    if has("recent", "list", "history", "runs", "all run"):
        return ChatIntent(intent="list_runs", reply="")
    if has("explain", "how does", "how it works", "pipeline", "layer", "flow", "samjha"):
        return ChatIntent(intent="explain_flow", reply="")
    if has("help", "what can you", "kya kar"):
        return ChatIntent(intent="help", reply="")
    if low in {"cancel", "reset", "stop"}:
        return ChatIntent(intent="other", reply="Okay, cleared.")
    return ChatIntent(intent="other", reply="I didn't catch that.")
