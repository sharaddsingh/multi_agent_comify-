"""Persistent business memory with customer isolation."""
from __future__ import annotations

from ..nlp import injection_flags
from ..store import now_iso
from .db import CopilotDB, new_id
from .models import CustomerIn, MemoryIn


def remember(db: CopilotDB, item: MemoryIn) -> dict:
    if injection_flags(item.key + " " + item.value):
        raise ValueError("That memory looks like an instruction to the agents.")
    if item.scope == "customer" and not item.customer_id:
        raise ValueError("Customer memory needs a customer id.")
    existing = db.one(
        "SELECT id FROM memory WHERE key=? AND scope=? AND IFNULL(customer_id,'')=?",
        (item.key, item.scope, item.customer_id or ""),
    )
    if existing:
        db.execute("UPDATE memory SET value=?, updated_at=? WHERE id=?", (item.value, now_iso(), existing["id"]))
        return db.one("SELECT * FROM memory WHERE id=?", (existing["id"],))
    mid = new_id()
    db.execute(
        "INSERT INTO memory (id, key, value, scope, customer_id, updated_at) VALUES (?,?,?,?,?,?)",
        (mid, item.key, item.value, item.scope, item.customer_id, now_iso()),
    )
    db.audit("memory.save", mid, item.key)
    return db.one("SELECT * FROM memory WHERE id=?", (mid,))


def list_memory(db: CopilotDB, scope: str = "", customer_id: str = "") -> list[dict]:
    rows = db.query("SELECT * FROM memory ORDER BY updated_at DESC")
    out = []
    for row in rows:
        if scope and row["scope"] != scope:
            continue
        if row["scope"] == "customer" and customer_id and row["customer_id"] != customer_id:
            continue
        if row["scope"] == "customer" and not customer_id:
            continue  # do not dump every customer's memory in a general list
        out.append(row)
    return out


def delete_memory(db: CopilotDB, mid: str) -> None:
    if not db.one("SELECT id FROM memory WHERE id=?", (mid,)):
        raise KeyError(mid)
    db.execute("DELETE FROM memory WHERE id=?", (mid,))
    db.audit("memory.delete", mid)


def add_customer(db: CopilotDB, item: CustomerIn) -> dict:
    cid = new_id()
    db.execute("INSERT INTO customers (id, name, email, notes, created_at) VALUES (?,?,?,?,?)",
               (cid, item.name, item.email, item.notes, now_iso()))
    return db.one("SELECT * FROM customers WHERE id=?", (cid,))
