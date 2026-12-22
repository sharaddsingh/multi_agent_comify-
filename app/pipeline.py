"""The multi-agent workflow.

    research -> write -> verify --all three pass--> finalize
                  ^        |  schema_validator + fact_checker + quality_judge, at the same time
                  +--------+  any problem: one combined list of fixes (up to MAX_REVISIONS times)

Every node is wrapped by `_traced`, which times it, records tokens and cost,
and writes a step row to the store, so the dashboard can replay exactly how a
message moved through the agents. Nothing here sends a message: approved
messages wait for explicit authorisation (see api.py).
"""
from __future__ import annotations

import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional, TypedDict

from .agents import factcheck, quality, research, validator
from .config import Settings
from .graph import END, GraphBuilder
from .llm import LLMProvider, Usage
from .models import DraftMessage, FactCheckReport, QualityDecision, Requirement, ResearchContext, ValidationReport
from .search import SearchProvider
from .store import Store, now_iso


class PipelineState(TypedDict, total=False):
    run_id: str
    requirement: Requirement
    research: ResearchContext
    draft: DraftMessage
    validation: ValidationReport
    facts: FactCheckReport
    quality: QualityDecision
    feedback: list[str]
    attempt: int
    final_status: str
    final_reason: str
    started: float  # perf_counter at the start, for the real elapsed time


NodeResult = tuple[dict, Optional[Usage], str, str, Any]  # (state update, usage, status, summary, output)


class Pipeline:
    def __init__(self, settings: Settings, llm: LLMProvider, search: SearchProvider, store: Store,
                 prefer_langgraph: bool = True) -> None:
        self.s, self.llm, self.search, self.store = settings, llm, search, store
        builder = GraphBuilder(PipelineState, prefer_langgraph=prefer_langgraph)
        builder.add_node("research", self._traced("research", self._research))
        builder.add_node("write", self._traced("writer", self._write))
        builder.add_node("verify", self._verify)
        builder.add_node("finalize", self._finalize)
        builder.set_entry("research")
        builder.add_edge("research", "write")
        builder.add_edge("write", "verify")
        builder.add_conditional_edges("verify", self._after_verify, {"write": "write", "finalize": "finalize"})
        builder.add_edge("finalize", END)
        self.engine = builder.engine
        self.graph = builder.compile()

    # ------------------------------------------------------------------ public
    def start(self, req: Requirement) -> str:
        return self.store.create_run(req.channel, req.recipient_name, req.model_dump_json())

    def execute(self, run_id: str, req: Requirement) -> dict:
        started = time.perf_counter()
        try:
            return self.graph.invoke({"run_id": run_id, "requirement": req, "attempt": 0, "feedback": [], "started": started})
        except Exception as exc:  # any agent crash ends the run as ERROR, with the reason recorded
            self.store.update_run(run_id, status="ERROR", reason=f"{type(exc).__name__}: {exc}",
                                  total_ms=int((time.perf_counter() - started) * 1000))
            return {"run_id": run_id, "final_status": "ERROR", "final_reason": str(exc)}

    def run(self, req: Requirement) -> str:
        run_id = self.start(req)
        self.execute(run_id, req)
        return run_id

    # ------------------------------------------------------------------ tracing
    def _traced(self, agent: str, fn: Callable[[PipelineState], NodeResult]) -> Callable[[PipelineState], dict]:
        def node(state: PipelineState) -> dict:
            started, t0 = now_iso(), time.perf_counter()
            try:
                update, usage, status, summary, output = fn(state)
            except Exception as exc:
                self.store.add_step(
                    state["run_id"], agent=agent, attempt=state.get("attempt", 0), status="error", started_at=started,
                    duration_ms=int((time.perf_counter() - t0) * 1000), summary=f"{type(exc).__name__}: {exc}",
                    output={"traceback": traceback.format_exc(limit=5)},
                )
                raise
            self.store.add_step(
                state["run_id"], agent=agent, attempt=update.get("attempt", state.get("attempt", 0)), status=status,
                started_at=started, duration_ms=int((time.perf_counter() - t0) * 1000),
                model=usage.model if usage else None,
                input_tokens=usage.input_tokens if usage else 0,
                output_tokens=usage.output_tokens if usage else 0,
                cost_usd=usage.cost_usd if usage else 0.0,
                summary=summary, output=output,
            )
            return update
        return node

    # ------------------------------------------------------------------ nodes
    def _research(self, st: PipelineState) -> NodeResult:
        ctx, usage = research.research(st["requirement"], self.llm, self.search, self.s.writer_model, self.s.max_search_results)
        self.store.update_run(st["run_id"], research_json=ctx.model_dump())
        summary = f"{len(ctx.queries)} queries, {len(ctx.sources)} sources, {len(ctx.findings)} findings kept"
        if not ctx.sources:
            summary += f" - {ctx.summary}"
        elif ctx.sample_data:
            summary += " (sample data, not real research)"
        return {"research": ctx}, usage, "ok", summary, ctx.model_dump()

    def _write(self, st: PipelineState) -> NodeResult:
        attempt = st.get("attempt", 0) + 1
        draft, usage = research.write(st["requirement"], st["research"], self.llm, self.s.writer_model, st.get("feedback"))
        self.store.update_run(st["run_id"], draft_json=draft.model_dump(), attempts=attempt)
        label = "revision" if attempt > 1 else "first draft"
        return {"draft": draft, "attempt": attempt}, usage, "ok", f"Attempt {attempt} ({label})", draft.model_dump()

    def _verify(self, st: PipelineState) -> dict:
        """The three checks run in parallel, so a draft waits for the slowest check, not for all of them in turn.

        The rule check is plain code (milliseconds); the judge only waits for its warnings.
        """
        with ThreadPoolExecutor(max_workers=3) as pool:
            rules = pool.submit(self._traced("schema_validator", self._validate), st)
            facts = pool.submit(self._traced("fact_checker", self._factcheck), st)
            judge = pool.submit(lambda: self._traced("quality_judge", self._judge)({**st, **rules.result()}))
        results = [f.result() for f in (rules, facts, judge)]
        update = {k: v for r in results for k, v in r.items() if k != "feedback"}
        # The writer gets every problem at once and can fix them in one rewrite.
        update["feedback"] = [line for r in results for line in r.get("feedback", [])]
        return update

    def _validate(self, st: PipelineState) -> NodeResult:
        report = validator.validate(st["requirement"], st["research"], st["draft"])
        self.store.update_run(st["run_id"], validation_json=report.model_dump())
        summary = f"{report.status}: {len(report.errors)} errors, {len(report.warnings)} warnings"
        update: dict = {"validation": report}
        if report.status == "FAIL":
            update["feedback"] = [f"[{e.code}] {e.field}: {e.message}" for e in report.errors]
        return update, None, "ok" if report.status == "PASS" else "fail", summary, report.model_dump()

    def _factcheck(self, st: PipelineState) -> NodeResult:
        report, usage = factcheck.check(st["requirement"], st["research"], st["draft"], self.llm, self.s.judge_model)
        self.store.update_run(st["run_id"], factcheck_json=report.model_dump())
        ok = sum(c["verdict"] == "supported" for c in report.claims)
        summary = (f"{report.status}: {ok}/{len(report.claims)} claims match their sources, "
                   f"{len(report.unlisted_claims)} unbacked statements")
        update: dict = {"facts": report}
        if report.status == "FAIL":
            update["feedback"] = [f"[{e.code}] {e.field}: {e.message}" for e in report.errors]
        return update, usage, "ok" if report.status == "PASS" else "fail", summary, report.model_dump()

    def _judge(self, st: PipelineState) -> NodeResult:
        decision, usage = quality.judge(st["requirement"], st["research"], st["draft"], st["validation"], self.llm, self.s.judge_model)
        self.store.update_run(st["run_id"], quality_json=decision.model_dump())
        update: dict = {"quality": decision}
        if decision.decision == "NEEDS_REVISION":
            update["feedback"] = decision.revision_instructions
        status = "ok" if decision.decision == "APPROVED" else "fail"
        return update, usage, status, f"{decision.decision}: {decision.explanation}", decision.model_dump()

    def _finalize(self, st: PipelineState) -> dict:
        report, facts, decision = st.get("validation"), st.get("facts"), st.get("quality")
        if report and report.status == "FAIL":
            status = "REJECTED"
            reason = f"Failed schema validation after {st['attempt']} attempt(s): " + "; ".join(
                sorted({e.code for e in report.errors}))
        elif facts and facts.status == "FAIL":
            status = "REJECTED"
            reason = (f"Failed the fact check after {st['attempt']} attempt(s): the message kept stating things its "
                      "sources don't support (" + "; ".join(sorted({e.code for e in facts.errors})) + ").")
        elif decision is None:
            status, reason = "ERROR", "Pipeline ended without a quality decision."
        elif decision.decision == "NEEDS_REVISION":
            status = "NEEDS_REVISION"
            reason = f"Revision limit reached ({st['attempt']} attempts); needs human review. {decision.explanation}"
        else:
            status, reason = decision.decision, decision.explanation
        self.store.update_run(st["run_id"], status=status, reason=reason,
                              total_ms=int((time.perf_counter() - st["started"]) * 1000))
        return {"final_status": status, "final_reason": reason}

    # ------------------------------------------------------------------ routing
    def _can_retry(self, st: PipelineState) -> bool:
        return st.get("attempt", 0) <= self.s.max_revisions

    def _after_verify(self, st: PipelineState) -> str:
        checks_ok = st["validation"].status == "PASS" and st["facts"].status == "PASS"
        # The quality verdict only counts for a draft that passed both checks.
        if checks_ok and st["quality"].decision != "NEEDS_REVISION":
            return "finalize"
        return "write" if self._can_retry(st) else "finalize"
