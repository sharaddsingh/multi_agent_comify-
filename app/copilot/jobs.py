"""In-process background jobs for local development. Failures stay visible."""
from __future__ import annotations

import json

from ..store import now_iso
from .db import CopilotDB, new_id


def enqueue(db: CopilotDB, kind: str, payload: dict) -> dict:
    jid, now = new_id(), now_iso()
    db.execute(
        "INSERT INTO jobs (id, kind, payload_json, status, created_at, updated_at) VALUES (?,?,?,?,?,?)",
        (jid, kind, json.dumps(payload), "queued", now, now),
    )
    return db.one("SELECT * FROM jobs WHERE id=?", (jid,))


def run(db: CopilotDB, job_id: str, worker) -> dict:
    row = db.one("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not row:
        raise KeyError(job_id)
    db.execute("UPDATE jobs SET status=?, updated_at=? WHERE id=?", ("running", now_iso(), job_id))
    try:
        result = worker(json.loads(row["payload_json"]))
        db.execute("UPDATE jobs SET status=?, result_json=?, updated_at=? WHERE id=?",
                   ("done", json.dumps(result, default=str), now_iso(), job_id))
    except Exception as exc:  # noqa: BLE001
        db.execute("UPDATE jobs SET status=?, result_json=?, updated_at=? WHERE id=?",
                   ("error", json.dumps({"error": type(exc).__name__, "detail": str(exc)[:300]}), now_iso(), job_id))
    return db.one("SELECT * FROM jobs WHERE id=?", (job_id,))


def list_jobs(db: CopilotDB) -> list[dict]:
    return db.query("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 50")
