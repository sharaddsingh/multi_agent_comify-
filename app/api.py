"""FastAPI service: submit requirements, inspect runs, authorise sending, serve the dashboard.

Run:  .venv\\Scripts\\python -m uvicorn app.api:app --reload
Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import base64
import csv
import io
import json
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response

from .assistant import Assistant, ChatRequest, ChatResponse
from .config import get_settings
from .graph import LANGGRAPH_AVAILABLE, LANGGRAPH_IMPORT_ERROR
from .llm import make_llm
from .copilot.db import CopilotDB
from .copilot.routes import mount as mount_copilot
from .mailer import SendError, build_message, email_enabled, send_email
from .models import AuthorizeSend, DraftMessage, QualityDecision, Requirement, ValidationReport
from .nlp import injection_flags
from .pipeline import Pipeline
from .search import make_search
from .store import Store, now_iso

settings = get_settings()
store = Store(settings.db_path)
_llm = make_llm(settings)
pipeline = Pipeline(settings, _llm, make_search(settings, _llm), store)
_live = settings.llm_provider != "mock"
assistant = Assistant(pipeline.llm, settings.super_models, store, use_llm=_live, search=pipeline.search,
                      lookup_models=list(dict.fromkeys([settings.writer_model, *(settings.gemini_fallback_models if settings.llm_provider == "gemini" else [])])),
                      window=settings.context_window, use_dns=_live)
copilot_db = CopilotDB(store)
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="AI Business Head", version="0.2.0")


def _password_ok(header: str) -> bool:
    if not header.startswith("Basic "):
        return False
    try:
        _, _, given = base64.b64decode(header[6:]).decode("utf-8").partition(":")
    except ValueError:
        return False
    return secrets.compare_digest(given.encode(), settings.dashboard_password.encode())


def _public_host() -> bool:
    """True on a hosting platform (Render sets RENDER=true), where the app is reachable from the internet."""
    return os.getenv("RENDER", "").lower() == "true" or os.getenv("PUBLIC_DEPLOYMENT", "").lower() == "true"


@app.get("/healthz")
def healthz() -> dict:
    """Liveness check for the hosting platform; needs no password and reveals nothing."""
    return {"ok": True}


def _public_demo() -> bool:
    """Open link with no password: anyone can use it, so email is off and usage is capped."""
    return _public_host() and not settings.dashboard_password


def _email_on() -> bool:
    return email_enabled(settings) and not _public_demo()


def _dev_mode() -> bool:
    """APP_ENV=development shows how agents called each other. Never on a public host, whatever the setting."""
    return settings.app_env in ("development", "dev") and not _public_host()


class _HourlyLimit:
    """Counts calls in the last hour (in memory; resets when the server restarts)."""

    def __init__(self, env_name: str, default: int) -> None:
        self.limit = int(os.getenv(env_name, str(default)))
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def check(self, what: str) -> None:
        if not _public_demo():
            return
        now = time.time()
        with self.lock:
            while self.calls and now - self.calls[0] > 3600:
                self.calls.popleft()
            if len(self.calls) >= self.limit:
                wait = int(3600 - (now - self.calls[0])) // 60 + 1
                raise HTTPException(429, f"This public demo allows {self.limit} {what} an hour. "
                                         f"Please try again in about {wait} minutes.")
            self.calls.append(now)


RUN_LIMIT = _HourlyLimit("PUBLIC_RUNS_PER_HOUR", 20)
CHAT_LIMIT = _HourlyLimit("PUBLIC_CHATS_PER_HOUR", 200)


@app.middleware("http")
async def require_password(request: Request, call_next):
    """With DASHBOARD_PASSWORD set, every page and API call needs it (HTTP Basic, any username).

    Without one on a public host the app runs as an open demo: email sending is off and
    runs and chat messages are capped per hour, to protect your AI quotas.
    """
    if settings.dashboard_password and not _password_ok(request.headers.get("authorization", "")):
        return Response("Password required.", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="Agent Pipeline", charset="UTF-8"'})
    return await call_next(request)


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(STATIC / "dashboard.html")


@app.get("/api/config")
def config() -> dict:
    return {
        "llm_provider": settings.llm_provider,
        "writer_model": settings.writer_model if settings.llm_provider != "mock" else "mock",
        "judge_model": settings.judge_model if settings.llm_provider != "mock" else "mock",
        "search_provider": settings.search_provider,
        "search_status": getattr(pipeline.search, "status", "ok"),
        "max_revisions": settings.max_revisions,
        "orchestrator": pipeline.engine,
        "email_sending": _email_on(),
        "public_demo": _public_demo(),
        "dev_mode": _dev_mode(),
        "data_id": store.data_id,
        "langgraph_note": "" if LANGGRAPH_AVAILABLE else f"LangGraph unavailable, using built-in runner ({LANGGRAPH_IMPORT_ERROR})",
    }


@app.post("/api/runs", status_code=202)
def create_run(req: Requirement, background: BackgroundTasks, wait: bool = False) -> dict:
    """Start a run. By default it runs in the background; pass ?wait=true to block until it finishes."""
    if flags := injection_flags("\n".join([req.recipient_name, req.recipient_org or "", req.recipient_role or "", req.sender_name,
                                          req.sender_org or "", req.purpose, req.tone, *req.preferences, *req.research_topics])):
        raise HTTPException(400, f"This request contains instructions aimed at the AI agents ({', '.join(flags)}). Please reword it.")
    RUN_LIMIT.check("runs")
    run_id = pipeline.start(req)
    if wait:
        pipeline.execute(run_id, req)
        return store.get_run(run_id)
    background.add_task(pipeline.execute, run_id, req)
    return {"run_id": run_id, "status": "RUNNING"}


@app.post("/api/chat")
def chat(req: ChatRequest) -> ChatResponse:
    """Plain-language control: ask for a message, web research, an address check, or about runs and stats.

    For a new message it returns the understood request (`confirm`); the user checks it and the
    browser starts it with POST /api/runs. Chat never starts a run by itself and never authorises sending.
    """
    CHAT_LIMIT.check("chat messages")
    out = assistant.handle(req)
    if not _dev_mode():
        out.trace = None
    return out


@app.get("/api/runs")
def list_runs(limit: int = 100) -> list[dict]:
    return store.list_runs(limit)


@app.get("/api/runs.csv")
def export_runs() -> Response:
    """All runs as a spreadsheet: who, what, outcome, why, timing and cost."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "created_at", "channel", "recipient", "recipient_email", "purpose", "status", "reason",
                "attempts", "seconds", "input_tokens", "output_tokens", "cost_usd", "send_status", "authorized_by", "subject"])
    for r in store.list_runs(100000):
        full = store.get_run(r["id"]) or {}
        req, draft = full.get("requirement") or {}, full.get("draft") or {}
        w.writerow([r["id"], r["created_at"], r["channel"], r["recipient"], req.get("recipient_email", ""), req.get("purpose", ""),
                    r["status"], r["reason"] or "", r["attempts"], round((r["total_ms"] or 0) / 1000, 1), r["input_tokens"],
                    r["output_tokens"], round(r["cost_usd"] or 0, 6), r["send_status"], full.get("authorized_by") or "",
                    draft.get("subject") or ""])
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="runs.csv"'})


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str) -> dict:
    """Remove a run and its trace. Running runs can't be deleted."""
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    if run["status"] == "RUNNING":
        raise HTTPException(409, "Wait for the run to finish before deleting it.")
    store.delete_run(run_id)
    return {"deleted": run_id}


@app.post("/api/runs/{run_id}/test-send")
def test_send(run_id: str) -> dict:
    """Send the draft to your own address (SMTP_USER) to see it in a real inbox.

    The real recipient gets nothing and the run's send status doesn't change.
    """
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    if not _email_on():
        raise HTTPException(409, "Email sending is off on the public demo." if _public_demo() else
                            "Email sending isn't set up (SMTP_USER / SMTP_PASSWORD in .env).")
    if run["channel"] != "email" or not run.get("draft"):
        raise HTTPException(409, "Only email runs with a draft can be test-sent.")
    req, draft = run["requirement"], DraftMessage.model_validate(run["draft"])
    me = settings.smtp_from or settings.smtp_user
    note = f"[Test copy — the real email would go to {req.get('recipient_email') or req['recipient_name']}]\n\n"
    try:
        send_email(settings, build_message(settings, me, "", req.get("sender_name", ""),
                                           f"[TEST] {draft.subject or ''}", note + draft.full_text()))
    except SendError as e:
        raise HTTPException(502, str(e)) from e
    return {"run_id": run_id, "sent_to": me}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    return run


@app.get("/api/stats")
def stats() -> dict:
    return store.stats()


@app.get("/api/marketing")
def marketing() -> dict:
    """Campaign and communication figures from stored records only. No sample metrics."""
    from .copilot import analytics
    data = analytics.report(copilot_db, store)
    data["sample_data"] = False
    data["campaigns"] = copilot_db.query("SELECT * FROM campaigns ORDER BY updated_at DESC")
    return data


@app.get("/api/schemas")
def schemas() -> dict:
    """The JSON Schemas of the contracts passed between agents."""
    return {m.__name__: m.model_json_schema() for m in (Requirement, DraftMessage, ValidationReport, QualityDecision)}


@app.post("/api/runs/{run_id}/authorize-send")
def authorize_send(run_id: str, body: AuthorizeSend) -> dict:
    """Explicit human authorisation gate. Only APPROVED messages can pass it.

    Email runs are sent for real over SMTP when SMTP_USER / SMTP_PASSWORD are set
    (send_status "sent"); otherwise, and for chat runs, the message is only saved
    to the local outbox (send_status "authorized"). A failed send changes nothing,
    so it can be retried.
    """
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    if run["status"] != "APPROVED":
        raise HTTPException(409, f"Only APPROVED messages can be sent (this run is {run['status']}).")
    if run["send_status"] != "not_sent":
        raise HTTPException(409, f"Already {run['send_status']}.")
    if not body.confirm or not body.authorized_by.strip():
        raise HTTPException(400, "Sending needs confirm=true and the name of the person authorising it.")
    req, draft = run["requirement"], DraftMessage.model_validate(run["draft"])
    if (run.get("research") or {}).get("sample_data") and draft.claims:
        raise HTTPException(409, "This message uses invented sample research (SEARCH_PROVIDER=mock), so it can't be "
                                 "sent. Set SEARCH_PROVIDER=none or gemini in .env, restart, and run it again.")
    real = req["channel"] == "email" and _email_on()
    if real:
        if not req.get("recipient_email"):
            raise HTTPException(400, "This run has no recipient email address.")
        try:
            send_email(settings, build_message(settings, req["recipient_email"], req["recipient_name"],
                                               req.get("sender_name", ""), draft.subject, draft.full_text()))
        except SendError as e:
            raise HTTPException(502, str(e)) from e
    path = _save_outbox(run, draft, delivered=real)
    status = "sent" if real else "authorized"
    store.update_run(run_id, send_status=status, authorized_by=body.authorized_by.strip(), authorized_at=now_iso())
    return {"run_id": run_id, "send_status": status, "outbox_file": str(path),
            "delivered_to": req.get("recipient_email") if real else None}


def _save_outbox(run: dict, draft: DraftMessage, delivered: bool) -> Path:
    """Keep a copy of every authorised message, sent or not."""
    outbox = Path(settings.outbox_dir)
    outbox.mkdir(parents=True, exist_ok=True)
    req = run["requirement"]
    payload = {
        "channel": req["channel"],
        "to": req.get("recipient_email") or req["recipient_name"],
        "subject": draft.subject,
        "text": draft.full_text(),
        "delivered": delivered,
    }
    path = outbox / f"{run['id']}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


mount_copilot(app, lambda: copilot_db, lambda: store, lambda: settings, _public_demo, lambda: assistant.head)
