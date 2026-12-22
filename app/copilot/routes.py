"""HTTP API for the Business Head departments. Existing pipeline routes stay in api.py."""
from __future__ import annotations

import json

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import analytics, approvals, auth, growth, inbox, integrations, jobs, knowledge, memory, ops, playground, postgres, support, templates
from .db import CopilotDB
from .models import (
    ApprovalDecision, CampaignIn, CampaignTaskIn, CustomerIn, DocumentIn, InboxIngest,
    KnowledgeIn, MemoryIn, PlaygroundIn, SupportDraftIn, TemplateFill, TemplateIn,
)

router = APIRouter(prefix="/api")


class SequenceIn(BaseModel):
    kind: str = "welcome"


class ReviewIn(BaseModel):
    subject: str
    body: str


class ContentIn(BaseModel):
    brief: str
    format: str = "linkedin"


class TaskIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    due_date: str = ""
    owner: str = ""


class NotesIn(BaseModel):
    notes: str = Field(min_length=1, max_length=8000)


class RefundIn(BaseModel):
    payment_id: str = ""
    amount: str = ""
    approval_id: str = ""
    confirm: bool = False
    authorized_by: str = ""


class SendInboxIn(BaseModel):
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
            "integrations": integrations.status(get_settings()),
            "knowledge": 0 if public_demo() else len(db().query("SELECT id FROM kb_docs")),
            "role": role(),
            "postgres": postgres.ready(),
        }

    @router.get("/health")
    def health() -> dict:
        return {"ok": True, "integrations": integrations.status(get_settings()), "postgres": postgres.ready()}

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
        return templates.generate(db(), item.notes)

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

    @router.post("/refunds/execute")
    def execute_refund(item: RefundIn | None = Body(default=None)) -> dict:
        item = item or RefundIn()
        if not item.confirm or not item.authorized_by.strip() or not item.approval_id:
            raise HTTPException(409, integrations.refuse_refund()["note"])
        row = db().one("SELECT * FROM approvals WHERE id=?", (item.approval_id,))
        if not row or row["status"] != "approved" or row["action"] != "issue_refund":
            raise HTTPException(409, "A named approval for this refund is required. No refund was issued.")
        result = integrations.execute_refund(item.payment_id, item.amount, True)
        if not result.get("executed"):
            raise HTTPException(409, result.get("note") or integrations.refuse_refund()["note"])
        return result

    @router.get("/campaigns")
    def list_campaigns() -> list[dict]:
        return db().query("SELECT * FROM campaigns ORDER BY updated_at DESC")

    @router.post("/campaigns")
    def add_campaign(item: CampaignIn) -> dict:
        try:
            return growth.create_campaign(db(), item)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/campaigns/{cid}/tasks")
    def add_campaign_task(cid: str, item: CampaignTaskIn) -> dict:
        try:
            return growth.add_task(db(), cid, item)
        except KeyError as exc:
            raise HTTPException(404, "Campaign not found") from exc

    @router.post("/campaigns/{cid}/recipients")
    def add_recipients(cid: str, csv_text: str) -> dict:
        try:
            return growth.import_csv(db(), cid, csv_text)
        except KeyError as exc:
            raise HTTPException(404, "Campaign not found") from exc

    @router.post("/campaigns/{cid}/sequence")
    def add_sequence(cid: str, item: SequenceIn) -> dict:
        try:
            return growth.email_sequence(db(), cid, item.kind)
        except KeyError as exc:
            raise HTTPException(404, "Campaign not found") from exc

    @router.post("/campaigns/{cid}/review")
    def add_review(cid: str, item: ReviewIn) -> dict:
        try:
            return growth.review_queue(db(), cid, item.subject, item.body)
        except KeyError as exc:
            raise HTTPException(404, "Campaign not found") from exc

    @router.get("/campaigns/{cid}")
    def get_campaign(cid: str) -> dict:
        try:
            return growth.campaign_summary(db(), cid)
        except KeyError as exc:
            raise HTTPException(404, "Campaign not found") from exc

    @router.post("/campaigns/{cid}/request-send")
    def request_campaign_send(cid: str) -> dict:
        try:
            summary = growth.campaign_summary(db(), cid)
        except KeyError as exc:
            raise HTTPException(404, "Campaign not found") from exc
        return approvals.request(db(), "send_campaign", cid, summary)

    @router.post("/marketing/research")
    def marketing_research(item: NotesIn) -> dict:
        return growth.research(db(), item.notes, getattr(get_head(), "search", None), "api").model_dump()

    @router.post("/marketing/audience")
    def marketing_audience(item: NotesIn) -> dict:
        return growth.audience(db(), item.notes, "api").model_dump()

    @router.post("/marketing/strategy")
    def marketing_strategy(item: NotesIn) -> dict:
        return growth.strategy(db(), item.notes, "api").model_dump()

    @router.post("/marketing/content")
    def marketing_content(item: ContentIn) -> dict:
        return growth.content_piece(db(), item.brief, item.format, "api").model_dump()

    @router.get("/documents")
    def list_documents() -> list[dict]:
        return db().query("SELECT * FROM documents ORDER BY updated_at DESC")

    @router.post("/documents")
    def add_document(item: DocumentIn) -> dict:
        return ops.save(db(), item)

    @router.put("/documents/{did}")
    def edit_document(did: str, item: DocumentIn) -> dict:
        try:
            return ops.update(db(), did, item)
        except KeyError as exc:
            raise HTTPException(404, "Document not found") from exc

    @router.post("/operations/sop")
    def make_sop(topic: str) -> dict:
        return ops.generate_sop(db(), topic, "api").model_dump()

    @router.post("/operations/checklist")
    def make_checklist(item: NotesIn) -> dict:
        return ops.checklist(db(), item.notes, "api").model_dump()

    @router.post("/operations/meeting")
    def make_meeting(item: NotesIn) -> dict:
        return ops.meeting_summary(db(), item.notes, "api").model_dump()

    @router.post("/operations/vendor")
    def make_vendor(item: NotesIn) -> dict:
        return ops.vendor_draft(db(), item.notes, "api").model_dump()

    @router.get("/operations/tasks")
    def list_tasks() -> list[dict]:
        return db().query("SELECT * FROM work_tasks ORDER BY created_at DESC")

    @router.post("/operations/tasks")
    def add_task(item: TaskIn) -> dict:
        return ops.add_task(db(), item.title, due_date=item.due_date, owner=item.owner)

    @router.get("/inbox")
    def inbox_list() -> dict:
        guard_customer()
        return {"status": inbox.gmail_status(), "messages": db().query("SELECT * FROM inbox_messages ORDER BY created_at DESC"),
                "unanswered": inbox.unanswered(db()),
                "sent": db().query("SELECT * FROM sent_log ORDER BY created_at DESC LIMIT 50")}

    @router.post("/inbox/ingest")
    def inbox_ingest(item: InboxIngest) -> dict:
        guard_customer()
        return inbox.ingest(db(), item)

    @router.post("/inbox/sync")
    def inbox_sync() -> dict:
        guard_customer()
        return inbox.sync_gmail(db())

    @router.get("/inbox/thread/{tid}")
    def inbox_thread(tid: str) -> list[dict]:
        guard_customer()
        return inbox.thread(db(), tid)

    @router.post("/inbox/{mid}/draft")
    def inbox_draft(mid: str) -> dict:
        guard_customer()
        try:
            return inbox.draft_reply(db(), mid, "api", llm=getattr(get_head(), "llm", None)).model_dump()
        except KeyError as exc:
            raise HTTPException(404, "Message not found") from exc

    @router.post("/inbox/{mid}/send")
    def inbox_send(mid: str, body: SendInboxIn) -> dict:
        guard_customer()
        if not body.confirm:
            raise HTTPException(400, "Sending needs confirm=true and the name of the person authorising it.")
        try:
            auth.require(role(), "send")
            return inbox.send_approved(db(), mid, body.authorized_by)
        except KeyError as exc:
            raise HTTPException(404, "Message not found") from exc
        except PermissionError as exc:
            raise HTTPException(409, str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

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

    @router.get("/playground/scenarios")
    def playground_scenarios() -> list[dict]:
        return playground.scenarios(db())

    @router.post("/playground/run")
    def playground_run(item: PlaygroundIn) -> dict:
        def handler(text: str):
            result = get_head().handle(text)
            return result.get("reply") or text
        return playground.run_one(db(), item.instruction, item.scenario_id, handler)

    @router.post("/playground/rerun-failed")
    def playground_rerun() -> list[dict]:
        def handler(text: str):
            result = get_head().handle(text)
            return result.get("reply") or text
        return playground.rerun_failed(db(), handler)

    @router.post("/playground/regression")
    def playground_regression() -> list[dict]:
        def handler(text: str):
            result = get_head().handle(text)
            return result.get("reply") or text
        return [playground.run_one(db(), row["instruction"], row["id"], handler) for row in playground.scenarios(db())]

    @router.get("/analytics")
    def get_analytics() -> dict:
        return analytics.report(db(), get_store())

    @router.get("/integrations")
    def get_integrations() -> dict:
        return integrations.status(get_settings())

    @router.get("/integrations/sheets")
    def sheets() -> dict:
        return integrations.read_sheet()

    @router.get("/jobs")
    def get_jobs() -> list[dict]:
        return jobs.list_jobs(db())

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
