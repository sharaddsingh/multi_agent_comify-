"""Run one requirement from a JSON file and print the trace.

    .venv\\Scripts\\python -m app.cli examples\\email_outreach.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import get_settings
from .llm import make_llm
from .models import DraftMessage, Requirement
from .pipeline import Pipeline
from .search import make_search
from .store import Store


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    req = Requirement.model_validate_json(Path(argv[0]).read_text(encoding="utf-8"))
    s = get_settings()
    llm = make_llm(s)
    pipe = Pipeline(s, llm, make_search(s, llm), Store(s.db_path))
    run = pipe.store.get_run(pipe.run(req))

    print(f"Run {run['id']}  orchestrator={pipe.engine}  llm={s.llm_provider}  search={s.search_provider}\n")
    for st in run["steps"]:
        cost = f"${st['cost_usd']:.5f}" if st["cost_usd"] else "-"
        print(f"  {st['seq']:>2}. {st['agent']:<17} {st['status']:<5} {st['duration_ms']:>6} ms  "
              f"tok {st['input_tokens']}/{st['output_tokens']:<6} {cost:<10} {st['summary']}")
    print(f"\nFinal: {run['status']} - {run['reason']}")
    print(f"Tokens {run['input_tokens']} in / {run['output_tokens']} out, est. cost ${run['cost_usd']:.5f}\n")
    if run["draft"]:
        d = DraftMessage.model_validate(run["draft"])
        if d.subject:
            print(f"Subject: {d.subject}\n")
        print(d.full_text())
    if run["validation"] and run["validation"]["warnings"]:
        print("\nValidator warnings:\n  " + "\n  ".join(w["message"] for w in run["validation"]["warnings"]))
    return 0 if run["status"] == "APPROVED" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
