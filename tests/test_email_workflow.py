"""Email fill, approval and send workflow. SMTP is mocked; nothing leaves the machine."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.assistant import Assistant
from app.copilot import email_workflow
from app.copilot.db import CopilotDB
from app.llm import MockLLM
from app.mailer import SendError
from app.search import MockSearch
from app.store import Store


def setup_chat(monkeypatch, store=None):
    from app import api

    store = store or Store(":memory:")
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "copilot_db", CopilotDB(store))
    monkeypatch.setattr(api, "assistant", Assistant(MockLLM(), "mock", store, use_llm=False, search=MockSearch()))
    return TestClient(api.app), store


def say(client, text, conversation_id=None):
    payload = {"message": text}
    if conversation_id:
        payload["conversation_id"] = conversation_id
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def start_refund(client):
    created = say(client, "Create a customer refund template.")
    cid = created["conversation_id"]
    sent = say(client, "Send it to yarrsharad@gmail.com.", cid)
    named = say(client, "Recipient name is Suraj.", cid)
    return cid, sent, named


def fill_all(client, cid, skip=()):
    values = {
        "order_id": "Order ID is ORD-9.",
        "refund_status": "Refund status is pending.",
        "refund_amount": "Refund amount is Rs 499.",
        "processing_time": "Processing timeline is 7 days after approval.",
        "company_name": "Company name is Northwind.",
    }
    last = None
    for key, message in values.items():
        if key not in skip:
            last = say(client, message, cid)
    return last


def test_recipient_name_and_email_are_retained(monkeypatch):
    client, _ = setup_chat(monkeypatch)
    _, sent, named = start_refund(client)
    assert "yarrsharad@gmail.com" in sent["reply"]
    assert named["email_review"]["recipient_email"] == "yarrsharad@gmail.com"
    assert named["email_review"]["recipient_name"] == "Suraj"
    assert "Hi Suraj" in named["reply"]
    assert "recipient's name" not in named["reply"].lower()


def test_missing_refund_amount_blocks_approval(monkeypatch):
    client, _ = setup_chat(monkeypatch)
    cid, _, _ = start_refund(client)
    last = fill_all(client, cid, skip={"refund_amount"})
    assert last["workflow_status"] == "NEEDS_INFORMATION"
    assert "refund_amount" in last["email_review"]["missing"]
    blocked = client.post(f"/api/email-drafts/{last['email_review']['id']}/approve-send",
                          json={"confirm": True, "authorized_by": "Founder"})
    assert blocked.status_code == 409
    assert "unresolved" in blocked.json()["detail"].lower()


def test_missing_company_name_blocks_approval(monkeypatch):
    client, _ = setup_chat(monkeypatch)
    cid, _, _ = start_refund(client)
    last = fill_all(client, cid, skip={"company_name"})
    assert "company_name" in last["email_review"]["missing"]
    blocked = client.post(f"/api/email-drafts/{last['email_review']['id']}/approve-send",
                          json={"confirm": True, "authorized_by": "Founder"})
    assert blocked.status_code == 409


def test_complete_email_can_be_approved_and_sent(monkeypatch):
    client, store = setup_chat(monkeypatch)
    sent_messages = []
    monkeypatch.setattr(email_workflow, "email_enabled", lambda settings: True)
    monkeypatch.setattr(email_workflow, "send_email", lambda settings, msg: sent_messages.append(msg))
    cid, _, _ = start_refund(client)
    ready = fill_all(client, cid)
    assert ready["workflow_status"] == "READY_FOR_REVIEW"
    assert "{{" not in ready["email_review"]["body"]
    assert ready["email_review"]["recipient_name"] == "Suraj"
    assert "Suraj" in ready["email_review"]["body"]
    assert "ORD-9" in ready["email_review"]["body"]
    assert "Rs 499" in ready["email_review"]["body"]
    assert ready["email_review"]["validation_status"] == "APPROVED"
    draft_id = ready["email_review"]["id"]
    result = client.post(f"/api/email-drafts/{draft_id}/approve-send",
                         json={"confirm": True, "authorized_by": "Founder"})
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["workflow_status"] == "SENT" and body["sent"] is True
    assert sent_messages and sent_messages[0]["To"].endswith("yarrsharad@gmail.com>")
    assert "ORD-9" in sent_messages[0].get_content()
    again = client.post(f"/api/email-drafts/{draft_id}/approve-send",
                        json={"confirm": True, "authorized_by": "Founder"})
    assert again.status_code == 409
    row = CopilotDB(store).one("SELECT workflow_status FROM conversation_artifacts WHERE id=?", (draft_id,))
    assert row["workflow_status"] == "SENT"


def test_approval_blocked_when_validation_fails(monkeypatch):
    client, _ = setup_chat(monkeypatch)
    cid, _, _ = start_refund(client)
    ready = fill_all(client, cid)
    draft_id = ready["email_review"]["id"]
    edited = client.post(f"/api/email-drafts/{draft_id}/edit", json={
        "subject": ready["email_review"]["subject"],
        "body": "Hi Suraj,\n\nYour refund was completed today and the money has been refunded.\n\nNorthwind",
    })
    assert edited.status_code == 200
    assert edited.json()["can_approve"] is False
    blocked = client.post(f"/api/email-drafts/{draft_id}/approve-send",
                          json={"confirm": True, "authorized_by": "Founder"})
    assert blocked.status_code == 409


def test_smtp_failure_is_not_reported_as_sent(monkeypatch):
    client, store = setup_chat(monkeypatch)
    monkeypatch.setattr(email_workflow, "email_enabled", lambda settings: True)

    def fail(settings, msg):
        raise SendError("Couldn't send the email: SMTPException: refused")

    monkeypatch.setattr(email_workflow, "send_email", fail)
    cid, _, _ = start_refund(client)
    ready = fill_all(client, cid)
    draft_id = ready["email_review"]["id"]
    failed = client.post(f"/api/email-drafts/{draft_id}/approve-send",
                         json={"confirm": True, "authorized_by": "Founder"})
    assert failed.status_code == 502
    row = CopilotDB(store).one("SELECT workflow_status, send_error FROM conversation_artifacts WHERE id=?", (draft_id,))
    assert row["workflow_status"] == "FAILED"
    assert "refused" in (row["send_error"] or "")
    log = CopilotDB(store).one("SELECT status FROM sent_log WHERE approval_id=?", (ready["email_review"]["approval_id"],))
    assert log["status"] == "failed"


def test_content_change_after_approval_invalidates_it(monkeypatch):
    client, store = setup_chat(monkeypatch)
    cid, _, _ = start_refund(client)
    ready = fill_all(client, cid)
    draft_id = ready["email_review"]["id"]
    approval_id = ready["email_review"]["approval_id"]
    db = CopilotDB(store)
    db.execute("UPDATE approvals SET status='approved', decided_by='Founder' WHERE id=?", (approval_id,))
    db.execute("UPDATE conversation_artifacts SET workflow_status='APPROVED', status='APPROVED' WHERE id=?", (draft_id,))
    edited = client.post(f"/api/email-drafts/{draft_id}/edit", json={
        "subject": "Updated refund note",
        "body": ready["email_review"]["body"],
    })
    assert edited.status_code == 200
    assert edited.json()["subject"] == "Updated refund note"
    row = db.one("SELECT status FROM approvals WHERE id=?", (approval_id,))
    assert row["status"] == "invalidated"
    assert edited.json()["workflow_status"] in {"READY_FOR_REVIEW", "DRAFT"}


def test_previous_template_is_reused(monkeypatch):
    client, _ = setup_chat(monkeypatch)
    created = say(client, "Create a customer refund template.")
    sent = say(client, "Send it to priya@example.com.", created["conversation_id"])
    assert "refund" in sent["reply"].lower()
    assert sent["email_review"]["recipient_email"] == "priya@example.com"
