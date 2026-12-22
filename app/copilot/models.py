"""Structured contracts for the Business Head and its departments."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Department = Literal[
    "support", "templates", "analytics",
    "knowledge", "approvals", "pipeline",
]
FactKind = Literal["company", "researched", "assumption", "recommendation"]
ApprovalAction = Literal[
    "send_email", "send_campaign", "publish_content", "issue_refund",
    "financial_commitment", "change_policy", "sensitive_customer", "delete_record",
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentResult(BaseModel):
    agent: str
    task_id: str
    status: Literal["ok", "needs_input", "blocked", "error"]
    input_summary: str
    output: dict[str, Any] = Field(default_factory=dict)
    sources: list[dict[str, str]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    uncertainty: str = ""
    duration_ms: int = 0
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class KnowledgeIn(Strict):
    title: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=80)
    body: str = Field(min_length=1, max_length=20000)
    source_kind: FactKind = "company"


class TemplateIn(Strict):
    name: str = Field(min_length=1, max_length=160)
    category: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)
    subject: str = Field(default="", max_length=200)
    body: str = Field(min_length=1, max_length=8000)
    tone: str = Field(default="professional", max_length=80)
    channel: Literal["email", "chat", "linkedin", "instagram", "internal"] = "email"


class TemplateFill(Strict):
    values: dict[str, str] = Field(default_factory=dict)


class CampaignIn(Strict):
    name: str = Field(min_length=1, max_length=160)
    objective: str = Field(min_length=1, max_length=1000)
    channel: str = Field(default="email", max_length=40)
    audience: str = Field(default="", max_length=500)
    budget: str = Field(default="", max_length=80)


class CampaignTaskIn(Strict):
    title: str = Field(min_length=1, max_length=200)
    due_date: str = Field(default="", max_length=20)
    owner: str = Field(default="", max_length=80)


class DocumentIn(Strict):
    title: str = Field(min_length=1, max_length=200)
    kind: Literal["sop", "checklist", "announcement", "notes", "other"] = "sop"
    body: str = Field(min_length=1, max_length=20000)


class MemoryIn(Strict):
    key: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=2000)
    scope: Literal["company", "founder", "customer"] = "company"
    customer_id: Optional[str] = Field(default=None, max_length=40)


class CustomerIn(Strict):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(default="", max_length=254)
    notes: str = Field(default="", max_length=2000)


class ApprovalDecision(Strict):
    confirm: bool
    authorized_by: str = Field(min_length=1, max_length=120)
    reason: str = Field(default="", max_length=500)


class PlaygroundIn(Strict):
    instruction: str = Field(min_length=1, max_length=4000)
    scenario_id: Optional[str] = Field(default=None, max_length=40)


class InboxIngest(Strict):
    sender: str = Field(min_length=1, max_length=254)
    subject: str = Field(default="", max_length=200)
    body: str = Field(min_length=1, max_length=8000)
    thread_id: str = Field(default="", max_length=80)


class SupportDraftIn(Strict):
    situation: str = Field(min_length=1, max_length=2000)
    customer_name: str = Field(default="", max_length=120)
    customer_email: str = Field(default="", max_length=254)
    order_id: str = Field(default="", max_length=80)
    refund_amount: str = Field(default="", max_length=40)
    kind: str = Field(default="refund_delay", max_length=40)


class ConversationArtifact(Strict):
    id: str
    conversation_id: str
    artifact_type: Literal["email_template", "email", "report", "document"]
    title: str = ""
    subject: str = ""
    body: str
    variables: list[str] = Field(default_factory=list)
    recipient_email: str = ""
    recipient_name: str = ""
    status: Literal[
        "draft", "selected", "approval_pending", "approved", "sent",
        "DRAFT", "NEEDS_INFORMATION", "READY_FOR_REVIEW", "APPROVED",
        "SENDING", "SENT", "FAILED", "REJECTED",
    ] = "DRAFT"
    source_id: str = ""
    approval_id: str = ""
    created_at: str
    updated_at: str


class ConversationState(Strict):
    conversation_id: str
    user_id: str = "founder"
    current_task: str = ""
    status: str = "idle"
    selected_artifact_id: str = ""
    recipient_email: str = ""
    recipient_name: str = ""
    subject: str = ""
    pending_actions: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    instructions: list[str] = Field(default_factory=list)
    values: dict[str, str] = Field(default_factory=dict)
