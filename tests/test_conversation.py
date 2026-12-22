"""Conversation context: follow-ups reuse the artifact stored for that chat."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.assistant import Assistant
from app.copilot.db import CopilotDB
from app.llm import MockLLM
from app.search import MockSearch
from app.store import Store


def setup_chat(monkeypatch, store=None):
    from app import api

    store = store or Store(":memory:")
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "copilot_db", CopilotDB(store))
    monkeypatch.setattr(api, "assistant", Assistant(MockLLM(), "mock", store, use_llm=False, search=MockSearch()))
    return TestClient(api.app), store


def say(client, text, conversation_id=None, **kw):
    payload = {"message": text, **kw}
    if conversation_id:
        payload["conversation_id"] = conversation_id
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def test_a_generate_template_then_send_it(monkeypatch):
    client, store = setup_chat(monkeypatch)
    created = say(client, "Create a refund email template.")
    assert created["intent"] == "templates"
    assert "Customer refund update" in created["reply"]
    cid = created["conversation_id"]
    sent = say(client, "Send it over mail to yarrsharad@gmail.com", cid)
    assert "recipient's name" not in sent["reply"].lower()
    assert "what should the message say" not in sent["reply"].lower()
    assert "yarrsharad@gmail.com" in sent["reply"]
    assert "Update on your refund" in sent["reply"]
    assert "{{refund_status}}" in sent["reply"] or "Refund status" in sent["reply"]
    assert "nothing was sent" in sent["reply"].lower()
    assert sent["workflow_status"] == "NEEDS_INFORMATION"
    assert "order" in sent["reply"].lower()
    db = CopilotDB(store)
    rows = db.query("SELECT * FROM conversation_artifacts WHERE conversation_id=?", (cid,))
    assert rows and rows[0]["artifact_type"] == "email_template"
    assert rows[0]["recipient_email"] == "yarrsharad@gmail.com"
    assert not rows[0]["approval_id"]


def test_b_generate_email_then_shorten_then_send(monkeypatch):
    client, _ = setup_chat(monkeypatch)
    created = say(client, "Generate an email about a customer refund delay.")
    cid = created["conversation_id"]
    original = created["reply"]
    shorter = say(client, "Make it shorter.", cid)
    assert len(shorter["reply"]) < len(original) + 80
    assert "nothing was sent" in shorter["reply"].lower()
    sent = say(client, "Send it.", cid)
    assert "email address" in sent["reply"].lower()
    assert "recipient's name" not in sent["reply"].lower()
    sent = say(client, "Send it to priya@example.com", cid)
    assert "priya@example.com" in sent["reply"]
    assert "nothing was sent" in sent["reply"].lower()


def test_c_generate_email_change_subject_then_send(monkeypatch):
    client, store = setup_chat(monkeypatch)
    created = say(client, "Generate an email about a customer refund delay.")
    cid = created["conversation_id"]
    changed = say(client, "Change the subject to Refund status update", cid)
    assert "Refund status update" in changed["reply"]
    sent = say(client, "Send it to priya@example.com", cid)
    assert "Subject: Refund status update" in sent["reply"]
    assert "nothing was sent" in sent["reply"].lower()
    db = CopilotDB(store)
    artifact = db.one("SELECT * FROM conversation_artifacts WHERE conversation_id=? ORDER BY updated_at DESC", (cid,))
    approval_id = artifact["approval_id"]
    db.execute("UPDATE approvals SET status='approved', decided_by='Founder' WHERE id=?", (approval_id,))
    edited = say(client, "Change the subject to Updated refund note", cid)
    assert "Updated refund note" in edited["reply"]
    row = db.one("SELECT status FROM approvals WHERE id=?", (approval_id,))
    assert row["status"] == "invalidated"


def test_d_send_same_refund_template_to_another_recipient(monkeypatch):
    client, _ = setup_chat(monkeypatch)
    created = say(client, "Create a template for a customer refund.")
    cid = created["conversation_id"]
    first = say(client, "Send it to one@example.com", cid)
    assert "one@example.com" in first["reply"]
    second = say(client, "Send the same template to two@example.com", cid)
    assert "two@example.com" in second["reply"]
    assert "Update on your refund" in second["reply"]
    assert "one@example.com" not in second["reply"]
    assert "nothing was sent" in second["reply"].lower()


def test_e_two_templates_send_the_first(monkeypatch):
    client, _ = setup_chat(monkeypatch)
    first = say(client, "Create a template for a customer refund.")
    cid = first["conversation_id"]
    second = say(client, "Create a template for sending OTP.", cid)
    assert "OTP message" in second["reply"]
    sent = say(client, "Send the first one to priya@example.com", cid)
    assert "Update on your refund" in sent["reply"]
    assert "verification code" not in sent["reply"]
    assert "priya@example.com" in sent["reply"]


def test_f_restart_continues_the_same_conversation(monkeypatch, tmp_path):
    path = str(tmp_path / "chat.db")
    client, _ = setup_chat(monkeypatch, Store(path))
    created = say(client, "Create a template for a customer refund.")
    cid = created["conversation_id"]
    client, _ = setup_chat(monkeypatch, Store(path))
    sent = say(client, "Send it to yarrsharad@gmail.com", cid)
    assert "Update on your refund" in sent["reply"]
    assert "yarrsharad@gmail.com" in sent["reply"]
    assert "recipient's name" not in sent["reply"].lower()
    assert "nothing was sent" in sent["reply"].lower()


def test_g_conversations_stay_isolated(monkeypatch):
    client, store = setup_chat(monkeypatch)
    left = say(client, "Create a template for a customer refund.")
    right = say(client, "Create a template for sending OTP.")
    assert left["conversation_id"] != right["conversation_id"]
    sent = say(client, "Send it to left@example.com", left["conversation_id"])
    assert "Update on your refund" in sent["reply"]
    assert "verification code" not in sent["reply"]
    other = say(client, "Send it to right@example.com", right["conversation_id"])
    assert "verification code" in other["reply"]
    assert "Update on your refund" not in other["reply"]
    db = CopilotDB(store)
    left_rows = db.query("SELECT recipient_email FROM conversation_artifacts WHERE conversation_id=?", (left["conversation_id"],))
    right_rows = db.query("SELECT recipient_email FROM conversation_artifacts WHERE conversation_id=?", (right["conversation_id"],))
    assert left_rows[0]["recipient_email"] == "left@example.com"
    assert right_rows[0]["recipient_email"] == "right@example.com"
