"""Re-run a set of saved requests and report how the pipeline did.

    .venv\\Scripts\\python -m app.evals            # every *.json in examples/
    .venv\\Scripts\\python -m app.evals my_tests   # another folder
    .venv\\Scripts\\python -m app.evals understanding  # only the understanding agent, on the scenarios
                                                     # in tests/understanding_scenarios.json

Use it after changing a prompt, a rule or a model: compare the approval rate,
rewrites, time and cost with the previous run. Runs go to a temporary in-memory
database, so they don't clutter the dashboard. Exit code 1 if any run errored.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agents.lookup import LookupResult
from .assistant import Assistant, ChatRequest, ChatTurn
from .config import ROOT, get_settings
from .llm import make_llm
from .models import Requirement
from .pipeline import Pipeline
from .search import make_search
from .store import Store


def understanding() -> int:
    """Does the understanding agent get broken language, other languages and attacks right?"""
    s = get_settings()
    llm = make_llm(s)
    cases = json.loads((ROOT / "tests" / "understanding_scenarios.json").read_text(encoding="utf-8"))

    def run(case: dict) -> tuple[list[str], float, str]:
        bot = Assistant(llm, s.super_models, Store(":memory:"), use_llm=s.llm_provider != "mock", window=s.context_window)
        bot._research = lambda it, message: (LookupResult(query=it.research_query or "", error="not run in this test"), None)
        t0, draft, history, memory = time.perf_counter(), {}, [], ""
        for text in case["say"]:
            r = bot.handle(ChatRequest(message=text, draft=draft, history=history, memory=memory))
            draft, memory = r.draft, r.memory
            history += [ChatTurn(role="user", text=text), ChatTurn(role="assistant", text=r.reply)]
        wrong = [] if r.intent == case["intent"] else [f"intent {r.intent}, expected {case['intent']}"]
        for field, want in case.get("draft", {}).items():
            got = str(draft.get(field) or "")
            if (want is None and got) or (want is not None and want.lower() not in got.lower()):
                wrong.append(f"{field}={got!r}, expected {want!r}")
        model = (r.trace or {}).get("calls", [{}, {}])[1:2]
        return wrong, (time.perf_counter() - t0) / len(case["say"]), model[0].get("model", "") if model else "guard"

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, cases))
    for case, (wrong, secs, model) in zip(cases, results):
        print(f"  {'FAIL' if wrong else 'ok  '} {secs:>5.1f} s/turn  {model:<22} {case['name']}" + (f"\n         {'; '.join(wrong)}" if wrong else ""))
    good = sum(not w for w, _, _ in results)
    print(f"\nUnderstood {good}/{len(cases)}, average {sum(r[1] for r in results) / len(cases):.1f} s per message")
    return 0 if good == len(cases) else 1


def main(argv: list[str]) -> int:
    if argv == ["understanding"]:
        sys.stdout.reconfigure(encoding="utf-8")
        return understanding()
    folder = Path(argv[0] if argv else "examples")
    files = sorted(folder.glob("*.json"))
    if not files:
        print(f"No .json requests found in {folder}/")
        return 2
    s = get_settings()
    llm = make_llm(s)
    pipe = Pipeline(s, llm, make_search(s, llm), Store(":memory:"))
    print(f"Evaluating {len(files)} requests  llm={s.llm_provider}  search={s.search_provider}\n")
    print(f"  {'request':<26} {'result':<15} {'tries':>5} {'secs':>6} {'cost':>9}  first problem")
    rows = []
    for f in files:
        t0 = time.perf_counter()
        run = pipe.store.get_run(pipe.run(Requirement.model_validate_json(f.read_text(encoding="utf-8"))))
        secs = time.perf_counter() - t0
        problem = next((st["summary"] for st in run["steps"] if st["status"] in ("fail", "error")), "")
        rows.append((run["status"], run["attempts"], secs, run["cost_usd"]))
        print(f"  {f.stem[:26]:<26} {run['status']:<15} {run['attempts']:>5} {secs:>6.1f} ${run['cost_usd']:>8.5f}  {problem[:60]}")
    n = len(rows)
    approved = sum(r[0] == "APPROVED" for r in rows)
    print(f"\nApproved {approved}/{n} ({approved / n:.0%})  first-try approvals {sum(r[0] == 'APPROVED' and r[1] == 1 for r in rows)}"
          f"  avg tries {sum(r[1] for r in rows) / n:.1f}  avg {sum(r[2] for r in rows) / n:.0f}s"
          f"  total ${sum(r[3] for r in rows):.4f}")
    return 1 if any(r[0] == "ERROR" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
