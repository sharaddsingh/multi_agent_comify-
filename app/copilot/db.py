"""Safe SQLite upgrade for Business Head tables. Existing run tables are left untouched."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from typing import Any

from ..store import Store, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS kb_docs (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, category TEXT NOT NULL, body TEXT NOT NULL,
    source_kind TEXT NOT NULL, filename TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS templates (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, description TEXT,
    subject TEXT, body TEXT NOT NULL, variables_json TEXT NOT NULL, tone TEXT, channel TEXT,
    version INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS template_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, template_id TEXT NOT NULL, version INTEGER NOT NULL,
    subject TEXT, body TEXT NOT NULL, variables_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS customers (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT, notes TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, customer_id TEXT, channel TEXT, summary TEXT, created_at TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT 'founder', state_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT
);
CREATE TABLE IF NOT EXISTS conversation_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL, user_id TEXT NOT NULL,
    role TEXT NOT NULL, text TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_artifacts (
    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, user_id TEXT NOT NULL,
    artifact_type TEXT NOT NULL, title TEXT, subject TEXT, body TEXT NOT NULL,
    variables_json TEXT NOT NULL, recipient_email TEXT, recipient_name TEXT,
    status TEXT NOT NULL, source_id TEXT, approval_id TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS campaigns (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, objective TEXT NOT NULL, channel TEXT, audience TEXT,
    budget TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS campaign_tasks (
    id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, title TEXT NOT NULL, due_date TEXT,
    owner TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS campaign_recipients (
    id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, name TEXT, email TEXT NOT NULL,
    status TEXT NOT NULL, reason TEXT
);
CREATE TABLE IF NOT EXISTS opt_outs (
    email TEXT PRIMARY KEY, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL,
    version INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS work_tasks (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL, source TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS test_scenarios (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, department TEXT NOT NULL, instruction TEXT NOT NULL,
    expected TEXT NOT NULL, checks_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS test_runs (
    id TEXT PRIMARY KEY, scenario_id TEXT, instruction TEXT NOT NULL, expected TEXT,
    actual TEXT, scores_json TEXT, failed_json TEXT, explanation TEXT, suggestions TEXT,
    status TEXT NOT NULL, model TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY, action TEXT NOT NULL, target_id TEXT NOT NULL, content_hash TEXT NOT NULL,
    content_json TEXT NOT NULL, status TEXT NOT NULL, requested_at TEXT NOT NULL,
    decided_by TEXT, decided_at TEXT, result_json TEXT, previous_hash TEXT
);
CREATE TABLE IF NOT EXISTS workflows (
    id TEXT PRIMARY KEY, instruction TEXT NOT NULL, department TEXT, status TEXT NOT NULL,
    result_json TEXT, created_at TEXT NOT NULL, duration_ms INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS workflow_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT, workflow_id TEXT NOT NULL, agent TEXT NOT NULL,
    status TEXT NOT NULL, summary TEXT, output_json TEXT, duration_ms INTEGER, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory (
    id TEXT PRIMARY KEY, key TEXT NOT NULL, value TEXT NOT NULL, scope TEXT NOT NULL,
    customer_id TEXT, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT, action TEXT NOT NULL, target TEXT,
    detail TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inbox_messages (
    id TEXT PRIMARY KEY, thread_id TEXT, sender TEXT NOT NULL, subject TEXT, body TEXT NOT NULL,
    intent TEXT, status TEXT NOT NULL, draft_json TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS generated (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT, body TEXT NOT NULL, meta_json TEXT,
    status TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sequences (
    id TEXT PRIMARY KEY, campaign_id TEXT, name TEXT NOT NULL, kind TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sequence_steps (
    id TEXT PRIMARY KEY, sequence_id TEXT NOT NULL, step_no INTEGER NOT NULL, subject TEXT,
    body TEXT NOT NULL, variant TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS campaign_reviews (
    id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, recipient_id TEXT, subject TEXT, body TEXT NOT NULL,
    status TEXT NOT NULL, issues_json TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload_json TEXT NOT NULL, status TEXT NOT NULL,
    result_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sent_log (
    id TEXT PRIMARY KEY, channel TEXT NOT NULL, target TEXT NOT NULL, subject TEXT, body TEXT NOT NULL,
    status TEXT NOT NULL, approval_id TEXT, detail TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS template_uses (
    id TEXT PRIMARY KEY, template_id TEXT NOT NULL, used_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS company_profile (
    id TEXT PRIMARY KEY, name TEXT, tone TEXT, audience TEXT, goals TEXT, updated_at TEXT NOT NULL
);
"""

STARTER_TEMPLATES = [
    ("Refund delay update", "customer_support", "Tell a customer their refund is delayed without inventing a date.",
     "Update on your refund {{order_id}}",
     "Hi {{customer_name}},\n\nYour refund for order {{order_id}} is still being processed. I do not have a confirmed completion date yet. I will write again as soon as there is a verified update.\n\n{{company_name}}",
     "empathetic", "email"),
    ("Payment reminder", "finance", "Polite reminder that an invoice is due.",
     "Invoice {{order_id}} is due",
     "Hi {{customer_name}},\n\nThis is a reminder that invoice {{order_id}} for {{amount}} is due on {{due_date}}. Please reply if you have already paid.\n\n{{company_name}}",
     "professional", "email"),
    ("Interview invitation", "hr", "Invite a candidate to interview.",
     "Interview invitation from {{company_name}}",
     "Hi {{customer_name}},\n\nWe would like to invite you to interview for {{product_name}}. Please reply with a time that suits you.\n\n{{company_name}}",
     "warm", "email"),
]

def content_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def migrate(db: sqlite3.Connection) -> None:
    db.executescript(SCHEMA)
    if db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        db.execute("INSERT INTO users (id, name, role, created_at) VALUES (?,?,?,?)",
                   ("founder", "Founder", "founder", now_iso()))
    if db.execute("SELECT COUNT(*) FROM templates").fetchone()[0] == 0:
        for name, category, description, subject, body, tone, channel in STARTER_TEMPLATES:
            tid, now = new_id(), now_iso()
            variables = json.dumps(sorted(set(__import__("re").findall(r"\{\{\s*([a-z0-9_]+)\s*\}\}", body + subject))))
            db.execute(
                """INSERT INTO templates (id, name, category, description, subject, body, variables_json, tone, channel, version, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (tid, name, category, description, subject, body, variables, tone, channel, 1, now, now),
            )
            db.execute(
                "INSERT INTO template_versions (template_id, version, subject, body, variables_json, created_at) VALUES (?,?,?,?,?,?)",
                (tid, 1, subject, body, variables, now),
            )
    for table, column, decl in (
        ("inbox_messages", "gmail_id", "TEXT"),
        ("inbox_messages", "sent_at", "TEXT"),
        ("users", "password_hash", "TEXT"),
        ("work_tasks", "due_date", "TEXT"),
        ("work_tasks", "owner", "TEXT"),
        ("generated", "verification_json", "TEXT"),
        ("conversations", "user_id", "TEXT NOT NULL DEFAULT 'founder'"),
        ("conversations", "state_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("conversations", "updated_at", "TEXT"),
        ("conversation_artifacts", "values_json", "TEXT"),
        ("conversation_artifacts", "missing_json", "TEXT"),
        ("conversation_artifacts", "verification_json", "TEXT"),
        ("conversation_artifacts", "send_error", "TEXT"),
        ("conversation_artifacts", "workflow_status", "TEXT"),
    ):
        cols = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    db.commit()


class CopilotDB:
    def __init__(self, store: Store) -> None:
        self.store = store
        with store._lock:
            migrate(store._db)

    def execute(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self.store._lock:
            cur = self.store._db.execute(sql, args)
            self.store._db.commit()
            return cur

    def query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.store._lock:
            return [dict(r) for r in self.store._db.execute(sql, args).fetchall()]

    def one(self, sql: str, args: tuple = ()) -> dict | None:
        rows = self.query(sql, args)
        return rows[0] if rows else None

    def audit(self, action: str, target: str = "", detail: str = "", actor: str = "founder") -> None:
        self.execute(
            "INSERT INTO audit_log (actor, action, target, detail, created_at) VALUES (?,?,?,?,?)",
            (actor, action, target, detail[:1000], now_iso()),
        )
