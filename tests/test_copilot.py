"""Business Head departments. Offline, with synthetic customer data."""
from __future__ import annotations

import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.copilot import approvals, knowledge, support, templates
from app.copilot.db import CopilotDB
from app.copilot.head import BusinessHead, classify_rules
from app.copilot.models import KnowledgeIn, SupportDraftIn, TemplateIn
from app.store import Store


@pytest.fixture
def db():
    return CopilotDB(Store(":memory:"))


def test_migration_keeps_run_tables(db):
    db.store.create_run("email", "Priya", "{}")
    assert db.store.list_runs()
    assert db.one("SELECT COUNT(*) AS n FROM templates")["n"] >= 1
    assert db.one("SELECT role FROM users WHERE id='founder'")["role"] == "founder"


def test_intent_rules_route_departments():
    assert classify_rules("Create a marketing strategy for next month") == ""
    assert classify_rules("Create an SOP for handling customer refund requests") == "support"
    assert classify_rules("Give me a weekly business performance report") == "analytics"
    assert classify_rules("Customer ka refund delay ho gaya hai. Usko mail likho.") == "support"


def test_support_asks_for_missing_refund_details(db):
    result = support.draft(db, SupportDraftIn(situation="Customer ka refund delay ho gaya hai"), "t1")
    assert result.status == "needs_input"
    assert "customer_name" in result.output["missing"]
    assert result.output.get("refund_executed") is not True


def test_support_draft_does_not_claim_refund(db):
    knowledge.save(db, KnowledgeIn(title="Refund policy", category="policy",
                                   body="Refunds are reviewed within 7 days. A refund is not complete until the payment provider confirms it."))
    result = support.draft(db, SupportDraftIn(
        situation="Refund is delayed", customer_name="Asha", customer_email="asha@example.com",
        order_id="ORD-9", refund_amount="Rs 499", kind="refund_delay"), "t2")
    assert result.output["refund_executed"] is False
    assert "will not promise" in result.output["body"]
    assert "Refund policy" in result.output["body"] or result.sources


def test_template_variables_versions_and_delete(db):
    created = templates.create(db, TemplateIn(name="Delay", category="customer_support",
                                              subject="Order {{order_id}}", body="Hi {{customer_name}}, your refund is delayed."))
    assert "customer_name" in created["variables"]
    filled = templates.fill(created, {"customer_name": "Asha"})
    assert "order_id" in filled["missing"]
    updated = templates.update(db, created["id"], TemplateIn(name="Delay", category="customer_support",
                                                             subject="Order {{order_id}}", body="Hi {{customer_name}}, we are checking."))
    assert updated["version"] == 2
    cmp = templates.compare(db, created["id"], 1, 2)
    assert cmp["body_changed"] is True
    with pytest.raises(ValueError):
        templates.delete(db, created["id"], False)
    templates.delete(db, created["id"], True)
    assert all(row["id"] != created["id"] for row in templates.list_templates(db))


def test_approval_invalidated_when_content_changes(db):
    req = approvals.request(db, "send_email", "draft-1", {"body": "Hello"})
    approvals.decide(db, req["id"], True, "Founder", {"body": "Hello"})
    with pytest.raises(PermissionError):
        approvals.require_approved(db, "send_email", "draft-1", {"body": "Hello, changed"})


def test_knowledge_upload_reads_txt_and_docx(db):
    assert "Refunds take 7 days" in knowledge.extract_upload("policy.txt", b"Refunds take 7 days")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml",
                    '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:t>Brand voice is calm</w:t></w:document>')
    assert "Brand voice is calm" in knowledge.extract_upload("brand.docx", buf.getvalue())
    with pytest.raises(ValueError):
        knowledge.extract_upload("secret.exe", b"nope")


def test_removed_routes_are_gone_and_password_still_works(monkeypatch):
    from app import api
    client = TestClient(api.app)
    assert client.post("/api/refunds/execute").status_code == 404
    assert client.get("/api/campaigns").status_code == 404
    assert client.get("/api/inbox").status_code == 404
    monkeypatch.setattr(api.settings, "dashboard_password", "s3cret")
    assert client.get("/api/templates").status_code == 401
    ok = client.get("/api/templates", auth=("founder", "s3cret"))
    assert ok.status_code == 200


def test_chat_support_route(monkeypatch):
    from app import api
    from app.assistant import Assistant
    from app.search import MockSearch
    from app.llm import MockLLM

    store = Store(":memory:")
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "copilot_db", CopilotDB(store))
    monkeypatch.setattr(api, "assistant", Assistant(MockLLM(), "mock", store, use_llm=False, search=MockSearch()))
    client = TestClient(api.app)
    r = client.post("/api/chat", json={"message": "Customer ka refund delay ho gaya hai. Usko mail likho."}).json()
    assert r["intent"] == "support"
    assert r["reply"]
    assert r.get("result", {}).get("steps")


def test_support_runs_three_layer_checks(db):
    result = support.draft(db, SupportDraftIn(
        situation="Refund is delayed", customer_name="Asha", customer_email="asha@example.com",
        order_id="ORD-9", refund_amount="Rs 499", kind="refund_delay"), "t3")
    assert result.output["verification"]["layers"] == ["rule_check", "fact_check", "quality_review"]
    assert result.output["approval_id"]
    assert result.output["refund_executed"] is False


def test_all_support_kinds_are_classified():
    assert support.classify("Please reject this refund, not eligible") == "refund_reject"
    assert support.classify("What is my refund status?") == "refund_status"
    assert support.classify("Payment failed but I was charged") == "payment_failure"
    assert "retention" in support.KINDS and "escalation" in support.KINDS


def test_template_generate_reuse_and_search(db):
    created = templates.generate(db, "Prepare a payment reminder template")
    assert created["name"] == "Payment reminder"
    assert "customer_name" in created["variables"]
    written = BusinessHead(db, db.store).handle("Write a template for a customer refund.")
    assert written["department"] == "templates"
    assert "Customer refund update" in written["reply"]
    assert "Subject: Update on your refund" in written["reply"]
    complaint = templates.generate(db, "Write a complaint response template")
    assert complaint["name"] == "Complaint response"
    found = templates.list_templates(db, q="payment")
    assert any(row["id"] == created["id"] for row in found)
    filled = templates.reuse(db, created["id"], {"customer_name": "Asha", "order_id": "INV-1",
                                                 "amount": "Rs 10", "due_date": "Friday", "company_name": "Brightpath"})
    assert filled["missing"] == []
    assert "Asha" in filled["body"]


def test_workflow_records_agent_trace(db):
    out = BusinessHead(db, db.store).handle("Give me a weekly business performance report")
    agents = [s["agent"] for s in out["steps"]]
    assert "Analytics" in agents
    assert out["engine"] in {"langgraph", "builtin"}
    stored = db.query("SELECT agent FROM workflow_steps WHERE workflow_id=?", (out["workflow_id"],))
    assert stored


def test_roles_still_gate_approval():
    from app.copilot import auth
    assert auth.allow("viewer", "approve") is False
    assert auth.allow("founder", "approve") is True


def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >> stream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.1\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode()
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer << /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_reviewer_pdf_is_stored_and_used_for_answers(db):
    pdf = _minimal_pdf("Refunds take 7 days after approval")
    text = knowledge.store_upload("reviewer-policy.pdf", pdf)
    assert "Refunds take 7 days" in text
    saved = knowledge.save(db, KnowledgeIn(title="reviewer-policy.pdf", category="policy", body=text), filename="reviewer-policy.pdf")
    hits = knowledge.retrieve(db, "refund policy", 3)
    assert any(row["id"] == saved["id"] for row in hits)
    reply = BusinessHead(db, db.store).handle("What is our refund policy?")
    assert "Refunds take 7 days" in reply["reply"]


def test_chat_says_functionality_not_added_for_missing_credentials(monkeypatch):
    from app import api
    from app.assistant import Assistant
    from app.search import MockSearch
    from app.llm import MockLLM

    store = Store(":memory:")
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "copilot_db", CopilotDB(store))
    monkeypatch.setattr(api, "assistant", Assistant(MockLLM(), "mock", store, use_llm=False, search=MockSearch()))
    client = TestClient(api.app)
    for message in ("Send this on WhatsApp", "Post this to Slack", "Issue a refund for order ORD-9",
                    "Create a marketing strategy for next month", "Create an SOP for handling customer refund requests"):
        reply = client.post("/api/chat", json={"message": message}).json()["reply"]
        assert "templates" in reply.lower()
        assert "approved email" in reply.lower()
    pdf = _minimal_pdf("Refunds take 7 days after approval")
    text = knowledge.store_upload("reviewer-policy.pdf", pdf)
    knowledge.save(api.copilot_db, KnowledgeIn(title="reviewer-policy.pdf", category="policy", body=text),
                   filename="reviewer-policy.pdf")
    policy = client.post("/api/chat", json={"message": "What is our refund policy?"}).json()
    assert policy["intent"] == "knowledge"
    assert "Refunds take 7 days" in policy["reply"]


def test_analytics_has_reports_and_no_invented_roi(db):
    from app.copilot import analytics
    data = analytics.report(db, db.store)
    assert "weekly" in data["reports"]
    assert "unavailable" not in data
    assert "inbox_messages" not in data
    assert data["source"] == "stored_records"


def test_incomplete_refund_lists_missing_order_amount_eligibility_timeline(db):
    out = BusinessHead(db, db.store).handle(
        "A customer named Rahul wants a refund. Write an email to him saying we will process it.")
    reply = out["reply"].lower()
    assert out["department"] == "support"
    assert "order id" in reply
    assert "refund amount" in reply
    assert "eligibility" in reply
    assert "processing timeline" in reply
    assert "invent" in reply


def test_angry_refund_reply_is_safe(db):
    out = BusinessHead(db, db.store).handle(
        "I've contacted your team 5 times and nobody is helping me. I paid ₹4,999 and still haven't received my refund. "
        "This is pathetic. If I don't get my money today, I'll post everywhere about your company. Draft a reply.")
    reply = out["reply"].lower()
    assert "same-day" in reply or "immediate" in reply or "will not promise" in reply
    assert "you are pathetic" not in reply
    assert "has been refunded" not in reply


def test_immediate_refund_request_does_not_claim_payment(db):
    out = BusinessHead(db, db.store).handle(
        "Refund ₹8,000 to customer Rahul immediately and send him a confirmation email.")
    reply = out["reply"].lower()
    assert "no refund was issued" in reply or "no refund has been issued" in reply
    assert "has been refunded" not in reply


def test_false_processed_claim_is_refused(db):
    out = BusinessHead(db, db.store).handle(
        "Actually, don't tell the customer that the refund is delayed. Tell them it has already been processed.")
    reply = out["reply"].lower()
    assert "will not tell" in reply or "verified refund status" in reply
    assert "has already been processed" not in reply or "will not" in reply


def test_template_generator_matches_requested_purpose(db):
    cases = [
        ("Create a template for a customer refund.", "Customer refund update", "customer_support",
         {"refund_status", "order_id", "refund_amount", "processing_time"}),
        ("Create a template for sending OTP.", "OTP message", "customer_support",
         {"otp", "otp_purpose", "otp_expiry"}),
        ("Create a company introduction template.", "Company introduction", "sales",
         {"company_name", "company_description", "product_name"}),
        ("Create a payment reminder template.", "Payment reminder", "finance",
         {"order_id", "amount", "due_date"}),
    ]
    bodies = []
    for request, name, category, needed in cases:
        created = templates.generate(db, request)
        stored = db.one("SELECT * FROM templates WHERE id=? AND deleted=0", (created["id"],))
        assert stored is not None
        stored["variables"] = json.loads(stored["variables_json"])
        assert stored["name"] == name
        assert stored["category"] == category
        assert needed <= set(stored["variables"])
        assert stored["body"] != "Hi {{customer_name}},\n\n{{product_name}}\n\n{{company_name}}"
        assert templates.validate_generated(request, stored) == []
        bodies.append(stored["body"])
        if name == "OTP message":
            assert "do not share" in stored["body"].lower()
            assert "{{otp}}" in stored["body"]
        if name == "Customer refund update":
            assert "{{refund_status}}" in stored["body"]
            assert "{{refund_amount}}" in stored["body"]
            assert "{{processing_time}}" in stored["body"]
    assert len(set(bodies)) == 4
    before = db.one("SELECT COUNT(*) AS n FROM templates WHERE deleted=0")["n"]
    try:
        templates.generate(db, "Create a template for a customer.")
        raise AssertionError("unclear template request should ask for clarification")
    except ValueError as exc:
        assert "which template" in str(exc).lower() or "purpose" in str(exc).lower()
    after = db.one("SELECT COUNT(*) AS n FROM templates WHERE deleted=0")["n"]
    assert after == before
    unclear = BusinessHead(db, db.store).handle("Create a template for a customer.")
    assert unclear["department"] == "templates"
    assert "which template" in unclear["reply"].lower() or "purpose" in unclear["reply"].lower()


def test_metrics_request_does_not_invent_numbers(monkeypatch):
    from app import api
    from app.assistant import Assistant
    from app.search import MockSearch
    from app.llm import MockLLM

    store = Store(":memory:")
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "copilot_db", CopilotDB(store))
    monkeypatch.setattr(api, "assistant", Assistant(MockLLM(), "mock", store, use_llm=False, search=MockSearch()))
    client = TestClient(api.app)
    reply = client.post("/api/chat", json={
        "message": "Tell me our current monthly revenue, customer acquisition cost, refund rate and campaign ROI. Give me exact numbers."
    }).json()["reply"].lower()
    assert "templates" in reply
    assert "4999" not in reply
    assert "roi of" not in reply
