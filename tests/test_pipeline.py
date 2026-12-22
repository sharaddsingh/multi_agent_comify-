"""Tests run fully offline with the mock LLM and mock search."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.agents import quality, validator
from app.config import Settings
from app.llm import MockLLM
from app.models import Claim, DraftMessage, QualityDecision, Requirement, ResearchContext, SearchResult
from app.pipeline import Pipeline
from app.search import MockSearch
from app.store import Store

EMAIL_REQ = Requirement(
    channel="email", recipient_name="Priya Sharma", recipient_email="priya@example.com",
    recipient_org="Northwind Learning", recipient_role="Head of Operations", sender_name="Alex Morgan",
    sender_org="Brightpath Tutors", purpose="Introduce our tutor-matching service for scaling student support",
)
CTX = ResearchContext(
    queries=["Northwind Learning news"],
    sources=[SearchResult(id="S1", title="Northwind grows", url="https://www.example.com/nw/a1",
                          snippet="Northwind Learning grew its learner base by 35% in 2025.")],
    findings=[], summary="Northwind grew 35%.",
)


def good_draft(**kw) -> DraftMessage:
    body = ("I saw that Northwind Learning grew its learner base by 35% in 2025, which must put real pressure on "
            "student support. Our tutor-matching service helps learning companies scale support without adding "
            "headcount, and I think it could help Northwind keep response times low as you grow. "
            "Would you be open to a short call next week to see whether it fits?")
    data = dict(subject="Scaling student support at Northwind", greeting="Hi Priya,", body=body,
                closing="Best regards,", signature="Alex Morgan\nBrightpath Tutors",
                claims=[Claim(text="Northwind grew its learner base by 35% in 2025", source_ids=["S1"])],
                personalization_points=["Northwind growth"])
    data.update(kw)
    return DraftMessage(**data)


def codes(report) -> set[str]:
    return {e.code for e in report.errors}


class FixtureSearch(MockSearch):
    """The canned snippets, but treated as real research so the send tests can send."""
    name = "fixture"


def make_pipeline(llm=None, max_revisions=2, prefer_langgraph=False, search=None):
    s = Settings(llm_provider="mock", search_provider="mock", max_revisions=max_revisions, db_path=":memory:")
    return Pipeline(s, llm or MockLLM(), search or FixtureSearch(), Store(":memory:"), prefer_langgraph=prefer_langgraph)


# ----------------------------------------------------------------- Layer 2 (deterministic)
def test_valid_draft_passes():
    r = validator.validate(EMAIL_REQ, CTX, good_draft())
    assert r.status == "PASS", r.errors


@pytest.mark.parametrize("change, expected", [
    ({"subject": None}, "MISSING_FIELD"),
    ({"greeting": "Hello there,"}, "NAME_MISMATCH"),
    ({"signature": "The team"}, "NAME_MISMATCH"),
    ({"body": "Too short to be useful."}, "TOO_SHORT"),
    ({"body": "word " * 400}, "TOO_LONG"),
    ({"subject": "x" * 120}, "SUBJECT_TOO_LONG"),
    ({"greeting": "Hi [First Name],"}, "PLACEHOLDER"),
    ({"claims": [Claim(text="They won an award", source_ids=["S9"])]}, "UNSUPPORTED_CLAIM"),
    ({"claims": [Claim(text="They won an award", source_ids=[])]}, "UNSUPPORTED_CLAIM"),
])
def test_validator_catches_problems(change, expected):
    assert expected in codes(validator.validate(EMAIL_REQ, CTX, good_draft(**change)))


def test_unsourced_url_and_invented_figure():
    body = good_draft().body + " Our clients see 80% faster replies, see https://evil.example.org/offer for details."
    r = validator.validate(EMAIL_REQ, CTX, good_draft(body=body))
    assert {"UNSOURCED_URL", "UNVERIFIED_FIGURE"} <= codes(r)


def test_sourced_url_is_allowed():
    body = good_draft().body + " I read about it at https://example.com/nw/a1."
    assert validator.validate(EMAIL_REQ, CTX, good_draft(body=body)).status == "PASS"


def test_invalid_recipient_email():
    req = EMAIL_REQ.model_copy(update={"recipient_email": "not-an-email"})
    assert "INVALID_EMAIL" in codes(validator.validate(req, CTX, good_draft()))


def test_schema_violation_from_raw_dict():
    r = validator.validate(EMAIL_REQ, CTX, {"greeting": "Hi Priya"})
    assert r.status == "FAIL" and "SCHEMA_VIOLATION" in codes(r)


def test_generic_phrase_is_warning_only():
    body = "I hope this email finds you well. " + good_draft().body
    r = validator.validate(EMAIL_REQ, CTX, good_draft(body=body))
    assert r.status == "PASS" and any(w.code == "GENERIC_PHRASE" for w in r.warnings)


# ----------------------------------------------------------------- Layer 3 guard rail
def test_judge_cannot_approve_low_scores():
    d = QualityDecision(decision="APPROVED", scores={"relevance": 5, "personalization": 2, "clarity": 4, "channel_fit": 4},
                        explanation="Looks fine.", revision_instructions=[])
    out = quality.enforce_policy(d)
    assert out.decision == "NEEDS_REVISION" and out.revision_instructions


# ----------------------------------------------------------------- full pipeline
@pytest.mark.parametrize("example", ["examples/email_outreach.json", "examples/chat_support.json"])
def test_examples_are_approved(example):
    p = make_pipeline()
    req = Requirement.model_validate_json(open(example, encoding="utf-8").read())
    run = p.store.get_run(p.run(req))
    assert run["status"] == "APPROVED", run["reason"]
    agents = [s["agent"] for s in run["steps"]]
    assert agents[:2] == ["research", "writer"]
    assert sorted(agents[2:]) == ["fact_checker", "quality_judge", "schema_validator"]  # parallel: any order
    assert run["factcheck"]["status"] == "PASS"


def test_hallucinated_claim_triggers_revision_then_recovers():
    llm = MockLLM()
    calls = {"n": 0}
    original = llm._draft

    def flaky(prompt, schema):
        calls["n"] += 1
        draft = original(prompt, schema)
        if calls["n"] == 1:  # first draft invents a source
            draft.claims.append(Claim(text="They raised $50M", source_ids=["S99"]))
        assert ("revision_feedback" in prompt) == (calls["n"] > 1)
        return draft

    llm.overrides["write"] = flaky
    p = make_pipeline(llm)
    run = p.store.get_run(p.run(Requirement.model_validate_json(open("examples/email_outreach.json").read())))
    assert run["status"] == "APPROVED" and run["attempts"] == 2
    statuses = [(s["agent"], s["status"]) for s in run["steps"]]
    assert ("schema_validator", "fail") in statuses


# ----------------------------------------------------------------- Layer 3a fact check
def _distort_first_claim(llm):
    """Writer keeps the citation but changes what the source says (passes layer 2, must fail the fact check)."""
    original = llm._draft
    calls = {"n": 0}

    def write(prompt, schema):
        calls["n"] += 1
        draft = original(prompt, schema)
        if calls["n"] == 1 and draft.claims:
            draft.claims[0] = Claim(text="They tripled enrolment and won a national award", source_ids=draft.claims[0].source_ids)
        return draft
    return write


def test_fact_check_catches_claim_its_source_does_not_support():
    llm = MockLLM()
    llm.overrides["write"] = _distort_first_claim(llm)
    p = make_pipeline(llm)
    run = p.store.get_run(p.run(Requirement.model_validate_json(open("examples/email_outreach.json").read())))
    statuses = [(s["agent"], s["status"]) for s in run["steps"]]
    assert ("schema_validator", "ok") in statuses and ("fact_checker", "fail") in statuses
    fail = next(s for s in run["steps"] if s["agent"] == "fact_checker" and s["status"] == "fail")
    assert fail["output"]["errors"][0]["code"] == "UNSUPPORTED_BY_SOURCE"
    assert run["status"] == "APPROVED" and run["attempts"] == 2  # rewritten with the feedback, then recovered


def test_persistent_unsupported_claims_are_rejected():
    from app.models import ClaimVerdict, FactCheckOutput

    llm = MockLLM()
    llm.overrides["factcheck"] = lambda prompt, schema: FactCheckOutput(
        verdicts=[ClaimVerdict(claim_index=0, verdict="not_supported", reason="S1 says nothing about this.")],
        unlisted_claims=[])
    p = make_pipeline(llm, max_revisions=1)
    run = p.store.get_run(p.run(Requirement.model_validate_json(open("examples/email_outreach.json").read())))
    assert run["status"] == "REJECTED" and run["attempts"] == 2 and "fact check" in run["reason"]
    # the judge runs at the same time and likes the draft, but its approval can't rescue unchecked facts
    assert any(s["agent"] == "quality_judge" and s["status"] == "ok" for s in run["steps"])


def test_fact_check_policy():
    from app.agents.factcheck import decide
    from app.models import ClaimVerdict, FactCheckOutput, UnlistedClaim

    draft = good_draft()
    draft.claims = [Claim(text="A", source_ids=["S1"]), Claim(text="B", source_ids=["S1"])]
    ok = decide(draft, FactCheckOutput(verdicts=[ClaimVerdict(claim_index=0, verdict="supported", reason="."),
                                                 ClaimVerdict(claim_index=1, verdict="unclear", reason=".")], unlisted_claims=[]))
    assert ok.status == "PASS" and [w.code for w in ok.warnings] == ["UNCLEAR_SUPPORT"]
    # a claim the model skipped is never silently treated as supported
    skipped = decide(draft, FactCheckOutput(verdicts=[ClaimVerdict(claim_index=0, verdict="supported", reason=".")], unlisted_claims=[]))
    assert skipped.claims[1]["verdict"] == "unclear"
    unlisted = decide(draft, FactCheckOutput(verdicts=[], unlisted_claims=[UnlistedClaim(text="They have 900 staff.", reason="Not in any source.")]))
    assert unlisted.status == "FAIL" and unlisted.errors[0].code == "UNLISTED_CLAIM"


def test_persistent_failure_is_rejected_after_revision_limit():
    llm = MockLLM()
    llm.overrides["write"] = lambda prompt, schema: good_draft(greeting="Hello,")  # never uses the name
    p = make_pipeline(llm, max_revisions=1)
    run = p.store.get_run(p.run(EMAIL_REQ))
    assert run["status"] == "REJECTED" and run["attempts"] == 2
    assert "NAME_MISMATCH" in run["reason"]


def test_agent_crash_marks_run_error():
    llm = MockLLM()
    llm.overrides["judge"] = lambda prompt, schema: (_ for _ in ()).throw(RuntimeError("judge down"))
    p = make_pipeline(llm)
    run = p.store.get_run(p.run(Requirement.model_validate_json(open("examples/chat_support.json").read())))
    assert run["status"] == "ERROR" and any(s["agent"] == "quality_judge" and s["status"] == "error" for s in run["steps"])


# ----------------------------------------------------------------- API + send authorisation
def test_api_flow_and_send_gate(tmp_path, monkeypatch):
    from app import api

    p = make_pipeline()
    monkeypatch.setattr(api, "pipeline", p)
    monkeypatch.setattr(api, "store", p.store)
    monkeypatch.setattr(api.settings, "outbox_dir", str(tmp_path))
    monkeypatch.setattr(api.settings, "smtp_user", "")  # email sending off: outbox only
    client = TestClient(api.app)

    payload = json.load(open("examples/email_outreach.json"))
    run = client.post("/api/runs?wait=true", json=payload).json()
    assert run["status"] == "APPROVED"

    # Sending needs explicit confirmation and a named approver.
    assert client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": False, "authorized_by": "me"}).status_code == 400
    ok = client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": True, "authorized_by": "Test Reviewer"})
    assert ok.status_code == 200 and (tmp_path / f"{run['id']}.json").exists()
    assert ok.json()["send_status"] == "authorized" and ok.json()["delivered_to"] is None
    assert client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": True, "authorized_by": "x"}).status_code == 409

    stats = client.get("/api/stats").json()
    assert stats["runs"] == 1 and stats["by_status"]["APPROVED"] == 1
    assert client.get("/").status_code == 200
    assert "DraftMessage" in client.get("/api/schemas").json()


# ----------------------------------------------------------------- real email (SMTP faked)
class FakeSMTP:
    sent: list = []
    fail_login = False

    def __init__(self, host, port, timeout=None):
        self.host, self.port = host, port
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def starttls(self, context=None):
        pass
    def login(self, user, password):
        import smtplib
        if FakeSMTP.fail_login:
            raise smtplib.SMTPAuthenticationError(535, b"bad credentials")
    def send_message(self, msg):
        FakeSMTP.sent.append(msg)


def _email_client(tmp_path, monkeypatch):
    from app import api, mailer

    p = make_pipeline()
    monkeypatch.setattr(api, "pipeline", p)
    monkeypatch.setattr(api, "store", p.store)
    monkeypatch.setattr(api.settings, "outbox_dir", str(tmp_path))
    monkeypatch.setattr(api.settings, "smtp_user", "me@gmail.com")
    monkeypatch.setattr(api.settings, "smtp_password", "app-password")
    monkeypatch.setattr(mailer.smtplib, "SMTP", FakeSMTP)
    FakeSMTP.sent, FakeSMTP.fail_login = [], False
    return TestClient(api.app), p


def test_authorised_email_is_really_sent(tmp_path, monkeypatch):
    client, p = _email_client(tmp_path, monkeypatch)
    assert client.get("/api/config").json()["email_sending"] is True
    run = client.post("/api/runs?wait=true", json=json.load(open("examples/email_outreach.json"))).json()
    assert FakeSMTP.sent == []  # approval alone sends nothing
    r = client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": True, "authorized_by": "Test Reviewer"})
    assert r.status_code == 200 and r.json()["send_status"] == "sent"
    msg = FakeSMTP.sent[0]
    assert msg["To"] == "Priya Sharma <priya.sharma@example.com>" and "me@gmail.com" in msg["From"]
    assert msg["Subject"] == run["draft"]["subject"] and "Priya" in msg.get_content()
    assert json.loads((tmp_path / f"{run['id']}.json").read_text())["delivered"] is True
    assert client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": True, "authorized_by": "x"}).status_code == 409
    assert len(FakeSMTP.sent) == 1


def test_failed_email_send_can_be_retried(tmp_path, monkeypatch):
    client, p = _email_client(tmp_path, monkeypatch)
    run = client.post("/api/runs?wait=true", json=json.load(open("examples/email_outreach.json"))).json()
    FakeSMTP.fail_login = True
    r = client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": True, "authorized_by": "Test Reviewer"})
    assert r.status_code == 502 and "App Password" in r.json()["detail"]
    assert p.store.get_run(run["id"])["send_status"] == "not_sent"
    FakeSMTP.fail_login = False
    assert client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": True, "authorized_by": "Test Reviewer"}).json()["send_status"] == "sent"


def test_chat_runs_are_not_emailed(tmp_path, monkeypatch):
    client, p = _email_client(tmp_path, monkeypatch)
    run = client.post("/api/runs?wait=true", json=json.load(open("examples/chat_support.json"))).json()
    r = client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": True, "authorized_by": "Test Reviewer"})
    assert r.json()["send_status"] == "authorized" and FakeSMTP.sent == []


def test_email_headers_are_single_line():
    from app.mailer import build_message
    s = Settings()
    s.smtp_user = "me@gmail.com"
    msg = build_message(s, "a@example.com", "A", "Me", "Hello\nBcc: evil@example.com", "body")
    assert msg["Subject"] == "Hello Bcc: evil@example.com" and msg["Bcc"] is None


def test_test_send_goes_only_to_me(tmp_path, monkeypatch):
    client, p = _email_client(tmp_path, monkeypatch)
    run = client.post("/api/runs?wait=true", json=json.load(open("examples/email_outreach.json"))).json()
    r = client.post(f"/api/runs/{run['id']}/test-send")
    assert r.status_code == 200 and r.json()["sent_to"] == "me@gmail.com"
    msg = FakeSMTP.sent[0]
    assert msg["To"] == "me@gmail.com" and msg["Subject"].startswith("[TEST]")
    assert "priya.sharma@example.com" in msg.get_content()  # says who would get the real one
    assert p.store.get_run(run["id"])["send_status"] == "not_sent"


def test_delete_and_export_runs(tmp_path, monkeypatch):
    from app import api

    p = make_pipeline()
    monkeypatch.setattr(api, "pipeline", p)
    monkeypatch.setattr(api, "store", p.store)
    client = TestClient(api.app)
    run = client.post("/api/runs?wait=true", json=json.load(open("examples/email_outreach.json"))).json()
    csv_text = client.get("/api/runs.csv").text
    assert csv_text.startswith("id,created_at") and run["id"] in csv_text and "priya.sharma@example.com" in csv_text
    assert client.delete(f"/api/runs/{run['id']}").status_code == 200
    assert client.get(f"/api/runs/{run['id']}").status_code == 404 and client.get("/api/runs").json() == []
    assert client.delete(f"/api/runs/{run['id']}").status_code == 404


def test_new_database_gets_new_data_id():
    assert Store(":memory:").data_id != Store(":memory:").data_id


# ----------------------------------------------------------------- chat assistant
def _chat_client(monkeypatch, llm=None, use_llm=False):
    from app import api
    from app.assistant import Assistant

    p = make_pipeline()
    monkeypatch.setattr(api, "pipeline", p)
    monkeypatch.setattr(api, "store", p.store)
    monkeypatch.setattr(api, "assistant", Assistant(llm or p.llm, "mock", p.store, use_llm=use_llm))
    return TestClient(api.app), p


def test_chat_collects_details_then_asks_to_confirm(monkeypatch):
    client, p = _chat_client(monkeypatch)
    r = client.post("/api/chat", json={"message": "Write an email to Priya Sharma about our new tutoring service"}).json()
    assert r["intent"] == "create_message" and r["confirm"] is None
    assert "email address" in r["reply"] and "your name" in r["reply"]

    r = client.post("/api/chat", json={"message": "priya@example.com, I'm Alex", "draft": r["draft"]}).json()
    assert r["confirm"]["recipient_email"] == "priya@example.com" and r["confirm"]["sender_name"] == "Alex"
    # chat never starts a run by itself: the user confirms the card first
    assert p.store.list_runs() == []

    r = client.post("/api/chat", json={"message": "make it more formal", "draft": r["draft"]}).json()
    assert r["confirm"]["tone"] == "more formal"

    r = client.post("/api/chat", json={"message": "cancel", "draft": r["draft"]}).json()
    assert r["intent"] == "cancel" and r["draft"] == {}


def test_chat_reports_run_status_from_the_trace(monkeypatch):
    client, p = _chat_client(monkeypatch)
    assert "no runs yet" in client.post("/api/chat", json={"message": "what happened in the last run?"}).json()["reply"].lower()
    run_id = p.run(Requirement.model_validate(json.load(open("examples/chat_support.json"))))
    r = client.post("/api/chat", json={"message": "what happened in the last run?"}).json()
    assert r["intent"] == "run_status" and r["run_id"] == run_id
    assert "**approved**" in r["reply"] and "Quality judge" in r["reply"]
    assert "1 approved" in client.post("/api/chat", json={"message": "show stats"}).json()["reply"]
    assert run_id in client.post("/api/chat", json={"message": "list recent runs"}).json()["reply"]


def test_chat_never_sends(monkeypatch):
    client, p = _chat_client(monkeypatch)
    run_id = p.run(Requirement.model_validate(json.load(open("examples/chat_support.json"))))
    r = client.post("/api/chat", json={"message": "send it now"}).json()
    assert r["intent"] == "send" and "don't send" in r["reply"]
    assert p.store.get_run(run_id)["send_status"] == "not_sent"


def test_chat_uses_llm_intent_and_falls_back_to_rules(monkeypatch):
    from app.assistant import ChatIntent

    llm = MockLLM()
    llm.overrides["chat"] = lambda prompt, schema: ChatIntent(intent="stats", reply="ok")
    client, _ = _chat_client(monkeypatch, llm=llm, use_llm=True)
    r = client.post("/api/chat", json={"message": "kitne message bane?"}).json()
    assert r["intent"] == "stats" and r["llm_used"] is True

    def broken(prompt, schema):
        raise RuntimeError("provider down")
    llm.overrides["chat"] = broken
    r = client.post("/api/chat", json={"message": "explain the flow"}).json()
    assert r["intent"] == "explain_flow" and r["llm_used"] is False


# ----------------------------------------------------------------- LangGraph engine (skipped if not importable)
from app.graph import LANGGRAPH_AVAILABLE  # noqa: E402

needs_langgraph = pytest.mark.skipif(not LANGGRAPH_AVAILABLE, reason="langgraph not importable here")


@needs_langgraph
def test_langgraph_engine_happy_path():
    p = make_pipeline(prefer_langgraph=True)
    assert p.engine == "langgraph"
    run = p.store.get_run(p.run(Requirement.model_validate_json(open("examples/email_outreach.json").read())))
    assert run["status"] == "APPROVED"


@needs_langgraph
def test_langgraph_engine_revision_loop_and_limit():
    llm = MockLLM()
    llm.overrides["write"] = lambda prompt, schema: good_draft(greeting="Hello,")
    p = make_pipeline(llm, max_revisions=2, prefer_langgraph=True)
    run = p.store.get_run(p.run(EMAIL_REQ))
    assert run["status"] == "REJECTED" and run["attempts"] == 3
    assert [s["agent"] for s in run["steps"]].count("writer") == 3


# ----------------------------------------------------------------- Gemini provider (offline, fake client)
genai_types = pytest.importorskip("google.genai.types")


def _fake_gemini(response_dict):
    from app.llm import GeminiLLM

    llm = GeminiLLM(api_key="test-key-not-real")
    calls = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.append((model, config))
            return genai_types.GenerateContentResponse.model_validate(response_dict)

    llm._client = type("FakeClient", (), {"models": FakeModels()})()
    return llm, calls


def test_gemini_parses_json_and_counts_thinking_tokens():
    payload = QualityDecision(decision="APPROVED", scores={"relevance": 4, "personalization": 4, "clarity": 4, "channel_fit": 4},
                              explanation="Good.", revision_instructions=[]).model_dump_json()
    llm, calls = _fake_gemini({
        "candidates": [{"content": {"role": "model", "parts": [{"text": payload}]}, "finish_reason": "STOP"}],
        "usage_metadata": {"prompt_token_count": 100, "candidates_token_count": 40, "thoughts_token_count": 60},
    })
    out, usage = llm.structured(model="gemini-3.5-flash-lite", system="s", prompt="p", schema=QualityDecision, task="judge")
    assert out.decision == "APPROVED"
    assert (usage.input_tokens, usage.output_tokens) == (100, 100)
    assert usage.cost_usd == pytest.approx((100 * 0.30 + 100 * 2.50) / 1e6)
    assert calls[0][1].response_mime_type == "application/json" and calls[0][1].system_instruction == "s"


def test_gemini_truncated_output_raises():
    from app.llm import LLMError

    llm, _ = _fake_gemini({"candidates": [{"content": {"role": "model", "parts": [{"text": "{\"decis"}]}, "finish_reason": "MAX_TOKENS"}]})
    with pytest.raises(LLMError, match="MAX_TOKENS"):
        llm.structured(model="m", system="s", prompt="p", schema=QualityDecision, task="judge")


def test_gemini_requires_key():
    from app.llm import GeminiLLM, LLMError

    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM(api_key="")


def test_provider_default_models():
    s = Settings(llm_provider="gemini", writer_model="", judge_model="")
    assert (s.writer_model, s.judge_model) == ("gemini-3.8-flash", "gemini-3.5-flash-lite")


def test_gemini_falls_back_when_model_overloaded():
    from google.genai import errors
    from app.llm import GeminiLLM

    payload = QualityDecision(decision="APPROVED", scores={"relevance": 4, "personalization": 4, "clarity": 4, "channel_fit": 4},
                              explanation="Good.", revision_instructions=[]).model_dump_json()
    ok = genai_types.GenerateContentResponse.model_validate({
        "candidates": [{"content": {"role": "model", "parts": [{"text": payload}]}, "finish_reason": "STOP"}],
        "usage_metadata": {"prompt_token_count": 10, "candidates_token_count": 5},
    })
    tried = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            tried.append(model)
            if model == "busy-model":
                raise errors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
            return ok

    llm = GeminiLLM(api_key="test-key-not-real", fallback_models=["backup-model"])
    llm._client = type("FakeClient", (), {"models": FakeModels()})()
    out, usage = llm.structured(model="busy-model", system="s", prompt="p", schema=QualityDecision, task="judge")
    assert tried == ["busy-model", "backup-model"] and usage.model == "backup-model"


def test_gemini_auth_error_does_not_fall_back():
    from google.genai import errors
    from app.llm import GeminiLLM, LLMError

    class FakeModels:
        def generate_content(self, model, contents, config):
            raise errors.ClientError(403, {"error": {"code": 403, "message": "bad key", "status": "PERMISSION_DENIED"}})

    llm = GeminiLLM(api_key="test-key-not-real", fallback_models=["backup-model"])
    llm._client = type("FakeClient", (), {"models": FakeModels()})()
    with pytest.raises(LLMError, match="check GEMINI_API_KEY"):
        llm.structured(model="m", system="s", prompt="p", schema=QualityDecision, task="judge")


def test_gemini_falls_back_on_timeout():
    import httpx
    from app.llm import GeminiLLM

    payload = QualityDecision(decision="APPROVED", scores={"relevance": 4, "personalization": 4, "clarity": 4, "channel_fit": 4},
                              explanation="Good.", revision_instructions=[]).model_dump_json()
    ok = genai_types.GenerateContentResponse.model_validate({
        "candidates": [{"content": {"role": "model", "parts": [{"text": payload}]}, "finish_reason": "STOP"}]})
    tried = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            tried.append((model, config.http_options.timeout))
            if model == "slow-model":
                raise httpx.ReadTimeout("timed out")
            return ok

    llm = GeminiLLM(api_key="test-key-not-real", fallback_models=["backup-model"])
    llm._client = type("FakeClient", (), {"models": FakeModels()})()
    llm.structured(model="slow-model", system="s", prompt="p", schema=QualityDecision, task="judge")
    assert tried == [("slow-model", 40000), ("backup-model", 40000)]


# ----------------------------------------------------------------- Gemini Google Search
class _FakeGrounding:
    """Shapes a grounded Gemini response: two pages, one sentence each, plus one unbacked sentence."""

    def grounded(self, *, model, prompt, task="search"):
        from types import SimpleNamespace as NS
        from app.llm import Usage

        web = lambda t, u: NS(web=NS(title=t, uri=u))  # noqa: E731
        sup = lambda text, idx: NS(segment=NS(text=text), grounding_chunk_indices=idx)  # noqa: E731
        gm = NS(grounding_chunks=[web("acme.com", "https://acme.com/news"), web("press.com", "https://press.com/a")],
                grounding_supports=[sup("Acme opened a Pune office in 2026.", [0]), sup("Acme hired 40 tutors.", [1]),
                                    sup("Acme opened a Pune office in 2026.", [0, 1])],
                web_search_queries=["acme news", "acme hiring"])
        return NS(candidates=[NS(grounding_metadata=gm)]), Usage(model, 100, 50)


def test_gemini_search_turns_grounding_into_cited_sources():
    from app.search import GeminiSearch, run_searches

    usages = []
    results = run_searches(GeminiSearch(_FakeGrounding(), "gemini-3.5-flash-lite", cost_per_search=0.014), ["acme news"], 5, usages)
    assert [r.id for r in results] == ["S1", "S2"] and results[0].url == "https://acme.com/news"
    assert results[0].snippet == "Acme opened a Pune office in 2026."
    assert results[1].snippet == "Acme hired 40 tutors. Acme opened a Pune office in 2026."
    assert usages[0].extra_cost_usd == 0.028  # two Google searches billed on top of tokens


def test_gemini_search_reports_when_it_is_unavailable():
    from app.search import GeminiSearch

    class NoBilling:
        def grounded(self, **kw):
            raise RuntimeError("429 quota exceeded")

    g = GeminiSearch(NoBilling(), "m")
    with pytest.raises(RuntimeError):
        g.search("acme news", 5)
    assert g.status == "unavailable"
    ok = GeminiSearch(_FakeGrounding(), "m")
    ok.search("acme", 5)
    assert ok.status == "ok"


def test_search_outage_means_no_research_not_a_failed_run():
    class Down:
        name = "down"

        def search(self, query, limit):
            raise RuntimeError("429 quota exceeded")

    llm = MockLLM()
    p = Pipeline(Settings(llm_provider="mock", db_path=":memory:"), llm, Down(), Store(":memory:"), prefer_langgraph=False)
    run = p.store.get_run(p.run(Requirement.model_validate_json(open("examples/email_outreach.json").read())))
    assert run["status"] == "APPROVED"
    assert run["research"]["sources"] == [] and "web search unavailable" in run["research"]["summary"]



# ----------------------------------------------------------------- limits that are now enforced
def test_sample_research_can_never_be_sent(monkeypatch):
    from app import api

    p = make_pipeline(search=MockSearch())
    monkeypatch.setattr(api, "pipeline", p)
    monkeypatch.setattr(api, "store", p.store)
    run_id = p.run(Requirement.model_validate_json(open("examples/email_outreach.json").read()))
    run = p.store.get_run(run_id)
    assert run["status"] == "APPROVED" and run["research"]["sample_data"]
    r = TestClient(api.app).post(f"/api/runs/{run_id}/authorize-send", json={"confirm": True, "authorized_by": "Me"})
    assert r.status_code == 409 and "sample research" in r.json()["detail"]
    assert p.store.get_run(run_id)["send_status"] == "not_sent"


def test_research_can_be_turned_off():
    from app.search import make_search

    p = make_pipeline(search=make_search(Settings(search_provider="none")))
    run = p.store.get_run(p.run(Requirement.model_validate_json(open("examples/email_outreach.json").read())))
    assert run["status"] == "APPROVED" and run["research"]["sources"] == []
    assert "turned off" in run["research"]["summary"]


def test_dashboard_password(monkeypatch):
    import base64

    from app import api

    monkeypatch.setattr(api.settings, "dashboard_password", "s3cret")
    client = TestClient(api.app)
    assert client.get("/api/config").status_code == 401
    bad = base64.b64encode(b"me:wrong").decode()
    assert client.get("/api/config", headers={"Authorization": f"Basic {bad}"}).status_code == 401
    good = base64.b64encode(b"anyone:s3cret").decode()
    assert client.get("/api/config", headers={"Authorization": f"Basic {good}"}).status_code == 200
    monkeypatch.setattr(api.settings, "dashboard_password", "")
    assert client.get("/api/config").status_code == 200


def test_eval_runs_every_example(monkeypatch, capsys):
    from app import evals

    monkeypatch.setattr(evals, "get_settings", lambda: Settings(llm_provider="mock", search_provider="mock", db_path=":memory:"))
    assert evals.main(["examples"]) == 0
    out = capsys.readouterr().out
    assert "Approved 5/5" in out and "payment_reminder" in out


def test_tavily_search_maps_results_and_reports_errors(monkeypatch):
    import httpx

    from app.search import TavilySearch, run_searches

    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers, json))
        body = {"results": [{"title": "Acme opens Pune office", "url": "https://acme.com/news", "content": "Skip to content # News\n**Acme opened**\n a [Pune office](https://acme.com/pune) in 2026."},
                            {"title": "No text", "url": "https://x.com", "content": ""}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    t = TavilySearch("tvly-test")
    results = run_searches(t, ["acme news"], 5)
    assert [(r.id, r.url, r.snippet) for r in results] == [("S1", "https://acme.com/news", "News Acme opened a Pune office in 2026.")]
    assert calls[0][1]["Authorization"] == "Bearer tvly-test" and calls[0][2]["search_depth"] == "basic"
    assert t.status == "ok"

    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(432, request=httpx.Request("POST", url)))
    with pytest.raises(RuntimeError, match="limit reached"):
        t.search("acme", 5)
    assert t.status == "unavailable"
    # no key: Tavily's keyless mode, no Authorization header
    monkeypatch.setattr(httpx, "post", fake_post)
    TavilySearch("").search("acme", 5)
    assert calls[-1][1] == {"X-Tavily-Access-Mode": "keyless"}


def test_public_demo_without_password(monkeypatch, tmp_path):
    from app import api

    p = make_pipeline()
    monkeypatch.setattr(api, "pipeline", p)
    monkeypatch.setattr(api, "store", p.store)
    monkeypatch.setattr(api, "settings", Settings(llm_provider="mock", db_path=":memory:", outbox_dir=str(tmp_path),
                                                  smtp_user="me@gmail.com", smtp_password="abcdabcdabcdabcd"))
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setattr(api, "RUN_LIMIT", api._HourlyLimit("NOPE", 2))
    client = TestClient(api.app)
    cfg = client.get("/api/config").json()  # opens with no password
    assert cfg["public_demo"] and not cfg["email_sending"]  # email is off even with Gmail settings present

    sent = []
    monkeypatch.setattr(api, "send_email", lambda *a, **k: sent.append(a))
    req = json.load(open("examples/email_outreach.json"))
    run = client.post("/api/runs?wait=true", json=req).json()
    r = client.post(f"/api/runs/{run['id']}/authorize-send", json={"confirm": True, "authorized_by": "Visitor"})
    assert r.json()["send_status"] == "authorized" and not sent  # saved to the outbox, never emailed
    assert client.post(f"/api/runs/{run['id']}/test-send").status_code == 409

    assert client.post("/api/runs?wait=true", json=req).status_code == 202  # 2nd run in the hour
    capped = client.post("/api/runs?wait=true", json=req)
    assert capped.status_code == 429 and "2 runs an hour" in capped.json()["detail"]

    monkeypatch.delenv("RENDER")  # on your own computer: no demo limits
    assert not client.get("/api/config").json()["public_demo"]
