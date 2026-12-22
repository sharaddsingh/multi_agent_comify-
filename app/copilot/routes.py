"""HTTP API for the Business Head. Existing pipeline routes stay in api.py."""
from __future__ import annotations

import json

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import analytics, approvals, auth, email_workflow, knowledge, memory, support, templates
from .db import CopilotDB
from .models import (
    ApprovalDecision, CustomerIn, KnowledgeIn, MemoryIn, SupportDraftIn, TemplateFill, TemplateIn,
)

router = APIRouter(prefix="/api")


class NotesIn(BaseModel):
    notes: str = Field(min_length=1, max_length=8000)


class EmailEditIn(BaseModel):
    subject: str = Field(default="", max_length=200)
    body: str = Field(min_length=1, max_length=8000)


class EmailSendIn(BaseModel):
    confirm: bool
    authorized_by: str = Field(min_length=1, max_length=120)


def mount(app, get_db, get_store, get_settings, public_demo, get_head) -> None:
    def db() -> CopilotDB:
        return get_db()

    def guard_customer() -> None:
        if public_demo():
            raise HTTPException(403, "Customer and company records are hidden on the public demo.")

    def role() -> str:
        return auth.current_role()

    @router.get("/business/overview")
    def overview() -> dict:
        return {
            "analytics": analytics.report(db(), get_store()),
            "approvals": approvals.list_approvals(db(), "pending"),
            "knowledge": 0 if public_demo() else len(db().query("SELECT id FROM kb_docs")),
        }

    @router.get("/health")
    def health() -> dict:
        return {"ok": True}

    @router.get("/knowledge")
    def list_knowledge(q: str = "") -> list[dict]:
        guard_customer()
        return knowledge.retrieve(db(), q, 50) if q else db().query("SELECT * FROM kb_docs ORDER BY updated_at DESC")

    @router.post("/knowledge")
    def add_knowledge(item: KnowledgeIn) -> dict:
        guard_customer()
        try:
            auth.require(role(), "edit")
            return knowledge.save(db(), item)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.put("/knowledge/{kid}")
    def edit_knowledge(kid: str, item: KnowledgeIn) -> dict:
        guard_customer()
        try:
            return knowledge.update(db(), kid, item)
        except KeyError as exc:
            raise HTTPException(404, "Knowledge item not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.delete("/knowledge/{kid}")
    def remove_knowledge(kid: str, confirm: bool = False) -> dict:
        guard_customer()
        if not confirm:
            raise HTTPException(400, "Delete needs confirm=true.")
        try:
            knowledge.delete(db(), kid)
        except KeyError as exc:
            raise HTTPException(404, "Knowledge item not found") from exc
        return {"deleted": kid}

    @router.post("/knowledge/upload")
    async def upload_knowledge(file: UploadFile = File(...), category: str = "document") -> dict:
        guard_customer()
        data = await file.read()
        try:
            text = knowledge.store_upload(file.filename or "upload.txt", data)
            return knowledge.save(db(), KnowledgeIn(title=file.filename or "Upload", category=category, body=text[:20000]),
                                  filename=file.filename or "")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/templates")
    def list_templates(q: str = "", category: str = "") -> list[dict]:
        return templates.list_templates(db(), q, category)

    @router.post("/templates")
    def add_template(item: TemplateIn) -> dict:
        return templates.create(db(), item)

    @router.post("/templates/generate")
    def generate_template(item: NotesIn) -> dict:
        try:
            return templates.generate(db(), item.notes)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/templates/from-draft")
    def save_draft_template(item: TemplateIn) -> dict:
        return templates.save_draft(db(), item.name, item.category, item.subject, item.body, item.description)

    @router.put("/templates/{tid}")
    def edit_template(tid: str, item: TemplateIn) -> dict:
        try:
            updated = templates.update(db(), tid, item)
        except KeyError as exc:
            raise HTTPException(404, "Template not found") from exc
        approvals.request(db(), "change_policy", tid, {"kind": "template", "body": updated["body"]})
        return updated

    @router.post("/templates/{tid}/duplicate")
    def copy_template(tid: str) -> dict:
        try:
            return templates.duplicate(db(), tid)
        except KeyError as exc:
            raise HTTPException(404, "Template not found") from exc

    @router.get("/templates/{tid}/versions")
    def template_versions(tid: str) -> list[dict]:
        try:
            return templates.versions(db(), tid)
        except KeyError as exc:
            raise HTTPException(404, "Template not found") from exc

    @router.get("/templates/{tid}/compare")
    def compare_template(tid: str, left: int, right: int) -> dict:
        try:
            return templates.compare(db(), tid, left, right)
        except KeyError as exc:
            raise HTTPException(404, "Template or version not found") from exc

    @router.post("/templates/{tid}/fill")
    def fill_template(tid: str, body: TemplateFill) -> dict:
        try:
            return templates.reuse(db(), tid, body.values)
        except KeyError as exc:
            raise HTTPException(404, "Template not found") from exc

    @router.delete("/templates/{tid}")
    def remove_template(tid: str, confirm: bool = False) -> dict:
        try:
            templates.delete(db(), tid, confirm)
        except KeyError as exc:
            raise HTTPException(404, "Template not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"deleted": tid}

    @router.post("/support/draft")
    def support_draft(item: SupportDraftIn) -> dict:
        guard_customer()
        return support.draft(db(), item, "api", llm=getattr(get_head(), "llm", None)).model_dump()

    @router.get("/support/drafts")
    def support_drafts() -> list[dict]:
        guard_customer()
        return db().query("SELECT * FROM generated WHERE kind='support_draft' ORDER BY created_at DESC LIMIT 50")

    @router.get("/memory")
    def get_memory(scope: str = "", customer_id: str = "") -> list[dict]:
        guard_customer()
        return memory.list_memory(db(), scope, customer_id)

    @router.post("/memory")
    def save_memory(item: MemoryIn) -> dict:
        guard_customer()
        try:
            return memory.remember(db(), item)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.delete("/memory/{mid}")
    def drop_memory(mid: str, confirm: bool = False) -> dict:
        guard_customer()
        if not confirm:
            raise HTTPException(400, "Delete needs confirm=true.")
        try:
            memory.delete_memory(db(), mid)
        except KeyError as exc:
            raise HTTPException(404, "Memory not found") from exc
        return {"deleted": mid}

    @router.post("/customers")
    def add_customer(item: CustomerIn) -> dict:
        guard_customer()
        return memory.add_customer(db(), item)

    @router.get("/customers/{cid}/memory")
    def customer_memory(cid: str) -> list[dict]:
        guard_customer()
        return memory.list_memory(db(), "customer", cid)

    @router.get("/email-drafts")
    def email_drafts() -> list[dict]:
        rows = db().query(
            """SELECT * FROM conversation_artifacts
               WHERE artifact_type IN ('email_template', 'email')
               ORDER BY updated_at DESC LIMIT 50"""
        )
        return [email_workflow.review_payload(row) for row in rows if row.get("workflow_status") or row.get("recipient_email")]

    @router.get("/email-drafts/{artifact_id}")
    def email_draft(artifact_id: str) -> dict:
        try:
            return email_workflow.review_payload(email_workflow.load_draft(db(), artifact_id))
        except KeyError as exc:
            raise HTTPException(404, "Email draft not found") from exc

    @router.post("/email-drafts/{artifact_id}/edit")
    def edit_email_draft(artifact_id: str, body: EmailEditIn) -> dict:
        try:
            return email_workflow.edit_draft(db(), artifact_id, body.subject, body.body)
        except KeyError as exc:
            raise HTTPException(404, "Email draft not found") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/email-drafts/{artifact_id}/approve-send")
    def approve_email_draft(artifact_id: str, body: EmailSendIn) -> dict:
        if not body.confirm or not body.authorized_by.strip():
            raise HTTPException(400, "Sending needs confirm=true and the name of the person approving it.")
        try:
            auth.require(role(), "send")
            return email_workflow.approve_and_send(
                db(), artifact_id, body.authorized_by.strip(), get_settings(), public_demo(),
            )
        except KeyError as exc:
            raise HTTPException(404, "Email draft not found") from exc
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(502, str(exc)) from exc

    @router.post("/email-drafts/{artifact_id}/reject")
    def reject_email_draft(artifact_id: str, body: EmailSendIn) -> dict:
        if not body.authorized_by.strip():
            raise HTTPException(400, "Rejecting needs the name of the person deciding.")
        try:
            return email_workflow.reject_draft(db(), artifact_id, body.authorized_by.strip())
        except KeyError as exc:
            raise HTTPException(404, "Email draft not found") from exc

    @router.get("/approvals")
    def get_approvals(status: str = "") -> list[dict]:
        return approvals.list_approvals(db(), status)

    @router.post("/approvals/{aid}")
    def decide_approval(aid: str, body: ApprovalDecision) -> dict:
        row = db().one("SELECT * FROM approvals WHERE id=?", (aid,))
        if not row:
            raise HTTPException(404, "Approval not found")
        try:
            auth.require(role(), "approve")
            return approvals.decide(db(), aid, body.confirm, body.authorized_by, json.loads(row["content_json"]))
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/analytics")
    def get_analytics() -> dict:
        return analytics.report(db(), get_store())

    @router.get("/workflows")
    def workflows() -> list[dict]:
        return db().query("SELECT * FROM workflows ORDER BY created_at DESC LIMIT 50")

    @router.get("/workflows/{wid}")
    def workflow_detail(wid: str) -> dict:
        row = db().one("SELECT * FROM workflows WHERE id=?", (wid,))
        if not row:
            raise HTTPException(404, "Workflow not found")
        row["steps"] = db().query("SELECT * FROM workflow_steps WHERE workflow_id=? ORDER BY id", (wid,))
        return row

    @router.get("/audit")
    def audit() -> list[dict]:
        guard_customer()
        return db().query("SELECT * FROM audit_log ORDER BY id DESC LIMIT 100")

    app.include_router(router)
