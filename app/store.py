"""Execution records: every run and every agent step, in SQLite.

SQLite keeps the project zero-setup. The schema is plain SQL, so moving to
PostgreSQL later is a connection-string change plus minor type tweaks.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    channel TEXT NOT NULL,
    recipient TEXT NOT NULL,
    requirement_json TEXT NOT NULL,
    status TEXT NOT NULL,            -- RUNNING | APPROVED | REJECTED | NEEDS_REVISION | ERROR
    reason TEXT,
    attempts INTEGER DEFAULT 0,
    research_json TEXT,
    draft_json TEXT,
    validation_json TEXT,
    quality_json TEXT,
    factcheck_json TEXT,
    total_ms INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    send_status TEXT DEFAULT 'not_sent',   -- not_sent | authorized | sent
    authorized_by TEXT,
    authorized_at TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id),
    seq INTEGER NOT NULL,
    agent TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    status TEXT NOT NULL,            -- ok | fail | error
    started_at TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    model TEXT,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    summary TEXT,
    output_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_steps_run ON steps(run_id, seq);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path: str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)
            cols = {r[1] for r in self._db.execute("PRAGMA table_info(runs)")}
            if "factcheck_json" not in cols:  # databases created before the fact checker existed
                self._db.execute("ALTER TABLE runs ADD COLUMN factcheck_json TEXT")
            # A fresh database gets a new id, so browsers can drop chat history about runs that no longer exist.
            self._db.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('data_id', ?)", (uuid.uuid4().hex[:12],))
            from .copilot.db import migrate
            migrate(self._db)
            self._db.commit()
            self.data_id = self._db.execute("SELECT value FROM meta WHERE key='data_id'").fetchone()[0]

    # ------------------------------------------------------------------ writes
    def create_run(self, channel: str, recipient: str, requirement_json: str) -> str:
        run_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._db.execute(
                "INSERT INTO runs (id, created_at, channel, recipient, requirement_json, status) VALUES (?,?,?,?,?,?)",
                (run_id, now_iso(), channel, recipient, requirement_json, "RUNNING"),
            )
            self._db.commit()
        return run_id

    def add_step(self, run_id: str, **f: Any) -> None:
        with self._lock:
            seq = self._db.execute("SELECT COUNT(*) FROM steps WHERE run_id=?", (run_id,)).fetchone()[0] + 1
            self._db.execute(
                """INSERT INTO steps (run_id, seq, agent, attempt, status, started_at, duration_ms, model,
                   input_tokens, output_tokens, cost_usd, summary, output_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id, seq, f["agent"], f.get("attempt", 0), f["status"], f["started_at"], f["duration_ms"],
                    f.get("model"), f.get("input_tokens", 0), f.get("output_tokens", 0), f.get("cost_usd", 0.0),
                    f.get("summary"), json.dumps(f.get("output")) if f.get("output") is not None else None,
                ),
            )
            self._db.execute(
                """UPDATE runs SET input_tokens = input_tokens + ?, output_tokens = output_tokens + ?,
                   cost_usd = cost_usd + ?, total_ms = total_ms + ? WHERE id=?""",
                (f.get("input_tokens", 0), f.get("output_tokens", 0), f.get("cost_usd", 0.0), f["duration_ms"], run_id),
            )
            self._db.commit()

    def update_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        values = [json.dumps(v) if isinstance(v, (dict, list)) else v for v in fields.values()]
        with self._lock:
            self._db.execute(f"UPDATE runs SET {cols} WHERE id=?", (*values, run_id))
            self._db.commit()

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            self._db.execute("DELETE FROM steps WHERE run_id=?", (run_id,))
            n = self._db.execute("DELETE FROM runs WHERE id=?", (run_id,)).rowcount
            self._db.commit()
        return n > 0

    # ------------------------------------------------------------------ reads
    @staticmethod
    def _run_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        for key in ("requirement_json", "research_json", "draft_json", "validation_json", "factcheck_json", "quality_json"):
            d[key.removesuffix("_json")] = json.loads(d.pop(key)) if d.get(key) else None
        return d

    def get_run(self, run_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row:
                return None
            steps = self._db.execute("SELECT * FROM steps WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        run = self._run_dict(row)
        run["steps"] = [{**dict(s), "output": json.loads(s["output_json"]) if s["output_json"] else None} for s in steps]
        for s in run["steps"]:
            s.pop("output_json", None)
        return run

    def list_runs(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                """SELECT id, created_at, channel, recipient, status, reason, attempts, total_ms,
                   input_tokens, output_tokens, cost_usd, send_status FROM runs ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        q = lambda sql, *a: self._db.execute(sql, a).fetchall()  # noqa: E731
        with self._lock:
            totals = dict(q("""SELECT COUNT(*) AS runs, COALESCE(SUM(input_tokens),0) AS input_tokens,
                    COALESCE(SUM(output_tokens),0) AS output_tokens, COALESCE(SUM(cost_usd),0) AS cost_usd,
                    COALESCE(AVG(CASE WHEN status!='RUNNING' THEN total_ms END),0) AS avg_total_ms,
                    COALESCE(AVG(attempts),0) AS avg_attempts FROM runs""")[0])
            by_status = {r["status"]: r["n"] for r in q("SELECT status, COUNT(*) AS n FROM runs GROUP BY status")}
            agents = [dict(r) for r in q(
                """SELECT agent, COUNT(*) AS executions, SUM(status='ok') AS ok, SUM(status='fail') AS failed,
                   SUM(status='error') AS errors, ROUND(AVG(duration_ms)) AS avg_ms,
                   SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
                   ROUND(SUM(cost_usd), 6) AS cost_usd FROM steps GROUP BY agent ORDER BY MIN(id)""")]
            reasons = [dict(r) for r in q(
                """SELECT reason, COUNT(*) AS n FROM runs WHERE status IN ('REJECTED','NEEDS_REVISION','ERROR')
                   GROUP BY reason ORDER BY n DESC LIMIT 10""")]
            codes = q("SELECT output_json FROM steps WHERE agent='schema_validator' AND status='fail'")
        error_codes: dict[str, int] = {}
        for (out,) in codes:
            for e in (json.loads(out) or {}).get("errors", []):
                error_codes[e["code"]] = error_codes.get(e["code"], 0) + 1
        return {
            **totals,
            "by_status": by_status,
            "agents": agents,
            "rejection_reasons": reasons,
            "validation_error_codes": dict(sorted(error_codes.items(), key=lambda kv: -kv[1])),
        }
