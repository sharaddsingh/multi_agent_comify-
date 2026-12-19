"""Re-run a set of saved requests and report how the pipeline did.

    .venv\\Scripts\\python -m app.evals            # every *.json in examples/
    .venv\\Scripts\\python -m app.evals my_tests   # another folder

Use it after changing a prompt, a rule or a model: compare the approval rate,
rewrites, time and cost with the previous run. Runs go to a temporary in-memory
database, so they don't clutter the dashboard. Exit code 1 if any run errored.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from .config import get_settings
from .llm import make_llm
from .models import Requirement
from .pipeline import Pipeline
from .search import make_search
from .store import Store


def main(argv: list[str]) -> int:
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
