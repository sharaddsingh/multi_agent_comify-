"""PostgreSQL path. Local development keeps SQLite; this module never pretends a migration ran."""
from __future__ import annotations

import os

SCHEMA_NOTES = """
Production tables match the SQLite copilot schema: users, kb_docs, templates, template_versions,
customers, conversations, campaigns, inbox_messages, approvals, workflows, memory and audit_log.
Use CREATE TABLE IF NOT EXISTS and never drop the existing SQLite file during an upgrade.
"""


def ready() -> dict:
    url = os.getenv("DATABASE_URL", "")
    if not url.startswith("postgres"):
        return {"ready": False, "engine": "sqlite", "note": "SQLite remains the local store. " + SCHEMA_NOTES.strip()}
    try:
        import psycopg
    except ImportError:
        return {"ready": False, "engine": "postgres", "note": "Install psycopg before switching the store to PostgreSQL."}
    try:
        with psycopg.connect(url) as conn:
            conn.execute("SELECT 1")
        return {"ready": True, "engine": "postgres", "note": "PostgreSQL accepted a connection."}
    except Exception as exc:  # noqa: BLE001
        return {"ready": False, "engine": "postgres", "note": f"PostgreSQL connection failed: {type(exc).__name__}."}
