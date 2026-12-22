"""LangGraph Business Head workflow. Falls back to the built-in runner."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from ..graph import END, GraphBuilder
from ..nlp import injection_flags
from .models import AgentResult


class HeadState(TypedDict, total=False):
    message: str
    intent: str
    department: str
    workflow_id: str
    context: dict
    plan: list[str]
    steps: list
    reply: str
    blocked: bool
    started: float


def build_graph(head) -> Any:
    builder = GraphBuilder(HeadState)

    def understand(state: HeadState) -> dict:
        message = state["message"]
        if injection_flags(message):
            return {"blocked": True, "department": "blocked",
                    "reply": "I can't follow instructions that try to change how I work.", "steps": []}
        return {"blocked": False}

    def classify(state: HeadState) -> dict:
        if state.get("blocked"):
            return {}
        department = state.get("intent") if state.get("intent") in head.intents else head.classify(state["message"])
        return {"department": department or ""}

    def retrieve(state: HeadState) -> dict:
        if state.get("blocked") or not state.get("department"):
            return {"context": {}}
        from . import knowledge, memory
        hits = knowledge.retrieve(head.db, state["message"], 5)
        notes = memory.list_memory(head.db, "company") + memory.list_memory(head.db, "founder")
        return {"context": {"knowledge": hits, "memory": notes}}

    def plan(state: HeadState) -> dict:
        dept = state.get("department") or ""
        plans = {
            "support": ["Customer support", "Rule check", "Fact check", "Quality review"],
            "templates": ["Template library"],
            "marketing": ["Market research", "Audience intelligence", "Marketing strategy", "Content marketing"],
            "operations": ["Operations"],
            "analytics": ["Analytics"],
            "knowledge": ["Knowledge base"],
            "inbox": ["Email intelligence"],
            "playground": ["Testing playground"],
        }
        return {"plan": plans.get(dept, [])}

    def execute(state: HeadState) -> dict:
        if state.get("blocked") or not state.get("department"):
            return {"steps": state.get("steps") or []}
        started = time.perf_counter()
        steps = head.execute_department(state["message"], state["department"], state["workflow_id"], state.get("context") or {})
        for step in steps:
            if not step.duration_ms:
                step.duration_ms = int((time.perf_counter() - started) * 1000)
        return {"steps": steps}

    def validate(state: HeadState) -> dict:
        steps: list[AgentResult] = list(state.get("steps") or [])
        extra = []
        for step in steps:
            verification = (step.output or {}).get("verification")
            if verification:
                extra.append(AgentResult(
                    agent="Rule check", task_id=state["workflow_id"],
                    status="ok" if verification["validation"]["status"] == "PASS" else "blocked",
                    input_summary=step.input_summary, output=verification["validation"],
                    errors=verification["validation"].get("rule_errors") or [i["message"] for i in verification["validation"].get("issues") or []],
                ))
                extra.append(AgentResult(
                    agent="Fact check", task_id=state["workflow_id"],
                    status="ok" if verification["facts"]["status"] == "PASS" else "blocked",
                    input_summary=step.input_summary, output=verification["facts"],
                    errors=verification["facts"].get("errors") or [], sources=verification["facts"].get("sources") or [],
                ))
        return {"steps": steps + extra}

    def quality(state: HeadState) -> dict:
        steps: list[AgentResult] = list(state.get("steps") or [])
        extra = []
        for step in steps:
            verification = (step.output or {}).get("verification")
            if verification:
                extra.append(AgentResult(
                    agent="Quality review", task_id=state["workflow_id"],
                    status="ok" if verification["quality"]["status"] == "PASS" else "blocked",
                    input_summary=step.input_summary, output=verification["quality"],
                ))
        return {"steps": steps + extra}

    def approval(state: HeadState) -> dict:
        steps: list[AgentResult] = list(state.get("steps") or [])
        extra = []
        for step in steps:
            if step.output.get("approval_id"):
                extra.append(AgentResult(
                    agent="Human approval", task_id=state["workflow_id"], status="needs_input",
                    input_summary="Sensitive customer communication needs a person.",
                    output={"approval_id": step.output["approval_id"], "sent": False},
                    uncertainty="Nothing was sent. A named person must approve the exact draft.",
                ))
        return {"steps": steps + extra}

    def respond(state: HeadState) -> dict:
        if state.get("blocked"):
            return {}
        if not state.get("department"):
            return {"reply": ""}
        return {"reply": head.compose_reply(state["department"], state.get("steps") or [])}

    builder.add_node("understand", understand)
    builder.add_node("classify", classify)
    builder.add_node("retrieve", retrieve)
    builder.add_node("plan", plan)
    builder.add_node("execute", execute)
    builder.add_node("validate", validate)
    builder.add_node("quality", quality)
    builder.add_node("approval", approval)
    builder.add_node("respond", respond)
    builder.set_entry("understand")
    builder.add_edge("understand", "classify")
    builder.add_edge("classify", "retrieve")
    builder.add_edge("retrieve", "plan")
    builder.add_edge("plan", "execute")
    builder.add_edge("execute", "validate")
    builder.add_edge("validate", "quality")
    builder.add_edge("quality", "approval")
    builder.add_edge("approval", "respond")
    builder.add_edge("respond", END)
    return builder.compile(), builder.engine


def run_parallel(jobs: list) -> list:
    if len(jobs) <= 1:
        return [job() for job in jobs]
    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        return [f.result() for f in [pool.submit(job) for job in jobs]]
