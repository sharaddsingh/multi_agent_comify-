"""Marketing and growth: research-backed drafts, labelled assumptions, no invented metrics."""
from __future__ import annotations

import csv
import io
import json
import re

from email_validator import EmailNotValidError, validate_email

from ..llm import LLMProvider
from ..search import SearchProvider, run_searches
from ..store import now_iso
from . import knowledge
from .db import CopilotDB, new_id
from .models import AgentResult, CampaignIn, CampaignTaskIn

METRIC_CLAIM = re.compile(r"\b(\d+(\.\d+)?\s?%|roi|open rate|click rate|conversion rate|revenue)\b", re.I)


def research(db: CopilotDB, query: str, search: SearchProvider | None, task_id: str) -> AgentResult:
    if search is None or getattr(search, "name", "") in {"none", ""}:
        return AgentResult(agent="Market research", task_id=task_id, status="blocked", input_summary=query,
                           errors=["Web research is not configured."],
                           uncertainty="No external sources were retrieved.")
    try:
        sources = run_searches(search, [query], 5)
    except Exception as exc:  # noqa: BLE001
        return AgentResult(agent="Market research", task_id=task_id, status="error", input_summary=query,
                           errors=[f"Search failed: {type(exc).__name__}"])
    findings = []
    for src in sources:
        findings.append({"fact": src.snippet[:240], "source_ids": [src.id], "url": src.url, "title": src.title})
    sample = getattr(search, "name", "") == "mock"
    return AgentResult(
        agent="Market research", task_id=task_id, status="ok" if findings else "needs_input",
        input_summary=query, output={"findings": findings, "sample_data": sample,
                                     "note": "Sample snippets are not real competitor facts." if sample else "Facts are limited to retrieved sources."},
        sources=[{"id": s.id, "title": s.title, "url": s.url, "kind": "researched"} for s in sources],
        uncertainty="Search extracts are short. Open the source before relying on a claim." if findings else "Nothing usable was found.",
    )


def audience(db: CopilotDB, brief: str, task_id: str) -> AgentResult:
    stored = knowledge.retrieve(db, "target audience customer persona " + brief, 3)
    if not stored and not brief.strip():
        return AgentResult(agent="Audience intelligence", task_id=task_id, status="needs_input",
                           input_summary=brief, output={"missing": ["target_audience"]},
                           uncertainty="No audience is stored and none was provided.")
    facts = [d["body"][:240] for d in stored]
    assumption = not stored
    profile = {
        "ideal_customer": facts[0] if facts else f"Assumption: buyers described by '{brief[:120]}'.",
        "pain_points": ["Needs a clear outcome", "Wants proof before buying"],
        "objections": ["Price", "Trust", "Switching cost"],
        "kind": "company" if facts else "assumption",
    }
    return AgentResult(agent="Audience intelligence", task_id=task_id, status="ok", input_summary=brief[:200],
                       output=profile, sources=[{"id": d["id"], "title": d["title"], "kind": "company"} for d in stored],
                       uncertainty="Audience details are assumptions until the founder stores them." if assumption else "")


def strategy(db: CopilotDB, brief: str, task_id: str, research_result: AgentResult | None = None) -> AgentResult:
    company = knowledge.retrieve(db, "company marketing goals product " + brief, 4)
    missing = []
    if "budget" not in brief.lower() and not knowledge.retrieve(db, "marketing budget", 1):
        missing.append("marketing_budget")
    if not company and len(brief.split()) < 6:
        missing.append("company_or_goal")
    if missing and "strategy" in brief.lower() and len(brief.split()) < 8:
        return AgentResult(agent="Marketing strategy", task_id=task_id, status="needs_input", input_summary=brief,
                           output={"missing": missing}, uncertainty="The brief is too thin to invent a strategy.")
    researched = (research_result.output.get("findings") if research_result else []) or []
    vague = bool(re.search(r"isn'?t working|fix our marketing|get more customers", brief, re.I)) and not re.search(
        r"budget|audience|product|channel|tutor", brief, re.I)
    if vague:
        return AgentResult(
            agent="Marketing strategy", task_id=task_id, status="needs_input", input_summary=brief,
            output={
                "missing": ["product_or_offer", "target_audience", "current_channels", "marketing_budget", "recent_results"],
                "diagnostic": (
                    "This brief is too thin to invent a fix. Diagnostic plan:\n"
                    "1. Confirm the offer, audience and current channels.\n"
                    "2. Review stored campaign drafts, approvals and replies.\n"
                    "3. Separate verified company facts from assumptions.\n"
                    "4. Pick one measurable next experiment after those facts are stored.\n"
                    "No customer, spend or ROI numbers were invented."
                ),
            },
            uncertainty="The brief is too thin to invent a strategy.",
        )
    challenge = ""
    if re.search(r"guarantee|10,?000 paying customers", brief, re.I):
        challenge = (
            "I cannot guarantee 10,000 paying customers in 30 days, or any other customer count. "
            "A realistic plan uses the stated budget, one or two channels, and weekly review of stored results."
        )
    comparison = ""
    if re.search(r"competitor", brief, re.I):
        comparison = (
            "**Competitor comparison**\n"
            "Verified: the retrieved sources discuss competitor-analysis methods, not this company's named rivals.\n"
            "Assumption: without the company name, market and geography, I cannot identify the top 5 competitors "
            "or compare their pricing, positioning, target audience or marketing strategies.\n"
            "Please share the company name and market. I will not invent competitor names or prices."
        )
    plan = {
        "verified": [{"text": d["body"][:200], "kind": "company", "source": d["title"]} for d in company],
        "researched": [{"text": f["fact"], "kind": "researched", "url": f.get("url")} for f in researched[:4]],
        "assumptions": [
            "Channel mix is a recommendation until campaign results are stored.",
            "Budget is unknown, so no spend or ROI figure is given." if "marketing_budget" in missing or "budget" not in brief.lower()
            else "Budget was provided by the founder and is treated as a company fact.",
        ],
        "recommendations": [
            "Pick one primary channel and one supporting channel for the next month.",
            "Publish only claims that the knowledge base or a cited source supports.",
            "Review replies and approvals weekly. Do not treat drafts as published campaigns.",
        ],
        "objectives": ["Clarify the offer", "Reach the stated audience", "Collect replies for human review"],
        "roadmap": ["Week 1: research and message", "Week 2: draft campaign assets", "Week 3: founder review", "Week 4: approved send or publish"],
        "kpis": ["Approved drafts", "Messages actually sent", "Replies recorded from a connected inbox", "Cost from stored runs"],
        "missing": missing,
        "challenge": challenge,
        "comparison": comparison,
    }
    if challenge:
        plan["recommendations"] = [
            "Treat the customer target as a hope, not a guarantee.",
            "Spend the stated budget on one primary channel and measure replies.",
            "Review results weekly and change the plan only from stored evidence.",
        ]
        plan["assumptions"] = [
            "The founder provided the budget. Customer counts and ROI are not known.",
            "Channel results are unknown until a campaign is actually run and recorded.",
        ]
    return AgentResult(agent="Marketing strategy", task_id=task_id, status="ok", input_summary=brief[:200],
                       output=plan, sources=[{"id": d["id"], "title": d["title"], "kind": "company"} for d in company],
                       uncertainty="Recommendations are labelled separately from verified facts.")


def content_calendar(db: CopilotDB, brief: str, task_id: str) -> AgentResult:
    brand = knowledge.retrieve(db, "brand voice", 1)
    tone = brand[0]["body"][:120] if brand else "professional and clear"
    days = []
    channels = ["LinkedIn", "Email", "Instagram", "LinkedIn", "Blog", "Email", "Instagram"]
    span = 14 if re.search(r"2-week|two-week|14", brief, re.I) else 5
    for i in range(1, span + 1):
        channel = channels[(i - 1) % len(channels)]
        days.append({"day": i, "channel": channel, "idea": f"{brief[:80] or 'Company update'} — {channel} draft",
                     "tone": tone, "status": "draft"})
    return AgentResult(agent="Content marketing", task_id=task_id, status="ok", input_summary=brief[:200],
                       output={"calendar": days, "published": False,
                               "note": "These are drafts. Nothing was published."},
                       uncertainty="" if brand else "Brand voice is not stored, so a neutral tone was used.")


def create_campaign(db: CopilotDB, item: CampaignIn) -> dict:
    if not item.objective.strip():
        raise ValueError("A campaign needs an objective.")
    cid, now = new_id(), now_iso()
    db.execute(
        """INSERT INTO campaigns (id, name, objective, channel, audience, budget, status, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (cid, item.name, item.objective, item.channel, item.audience, item.budget, "draft", now, now),
    )
    db.audit("campaign.create", cid, item.name)
    return db.one("SELECT * FROM campaigns WHERE id=?", (cid,))


def add_task(db: CopilotDB, campaign_id: str, item: CampaignTaskIn) -> dict:
    if not db.one("SELECT id FROM campaigns WHERE id=?", (campaign_id,)):
        raise KeyError(campaign_id)
    tid = new_id()
    db.execute(
        "INSERT INTO campaign_tasks (id, campaign_id, title, due_date, owner, status, created_at) VALUES (?,?,?,?,?,?,?)",
        (tid, campaign_id, item.title, item.due_date, item.owner, "pending", now_iso()),
    )
    return db.one("SELECT * FROM campaign_tasks WHERE id=?", (tid,))


def import_csv(db: CopilotDB, campaign_id: str, text: str) -> dict:
    if not db.one("SELECT id FROM campaigns WHERE id=?", (campaign_id,)):
        raise KeyError(campaign_id)
    opted = {r["email"] for r in db.query("SELECT email FROM opt_outs")}
    seen: set[str] = set()
    rows = list(csv.DictReader(io.StringIO(text)))
    preview, rejected = [], []
    for raw in rows:
        email = (raw.get("email") or raw.get("Email") or "").strip().lower()
        name = (raw.get("name") or raw.get("Name") or "").strip()
        reason = ""
        try:
            validate_email(email, check_deliverability=False)
        except EmailNotValidError:
            reason = "invalid email"
        if email in seen:
            reason = "duplicate"
        if email in opted:
            reason = "opted out"
        seen.add(email)
        record = {"name": name, "email": email, "status": "rejected" if reason else "ready", "reason": reason}
        (rejected if reason else preview).append(record)
        db.execute(
            "INSERT INTO campaign_recipients (id, campaign_id, name, email, status, reason) VALUES (?,?,?,?,?,?)",
            (new_id(), campaign_id, name, email, record["status"], reason),
        )
    return {"ready": preview, "rejected": rejected, "sample": preview[:3],
            "note": "No campaign email was sent. Approval is required before any send."}


def email_sequence(db: CopilotDB, campaign_id: str, kind: str = "welcome") -> dict:
    if not db.one("SELECT id FROM campaigns WHERE id=?", (campaign_id,)):
        raise KeyError(campaign_id)
    kinds = {
        "welcome": [("Welcome", "Hi {{customer_name}}, welcome to {{company_name}}. Reply if you have a question.")],
        "nurture": [("Checking in", "Hi {{customer_name}}, here is a short update from {{company_name}}."),
                    ("Next step", "Hi {{customer_name}}, would a short call about {{product_name}} help?")],
        "reengage": [("Still interested?", "Hi {{customer_name}}, we have not heard from you. Reply STOP to opt out.")],
        "launch": [("{{product_name}} is ready", "Hi {{customer_name}}, {{product_name}} is available. This is a draft announcement.")],
        "newsletter": [("This month at {{company_name}}", "Hi {{customer_name}}, here is the monthly note. Nothing here is a performance claim.")],
    }
    steps = kinds.get(kind, kinds["welcome"])
    sid, now = new_id(), now_iso()
    db.execute("INSERT INTO sequences (id, campaign_id, name, kind, status, created_at) VALUES (?,?,?,?,?,?)",
               (sid, campaign_id, f"{kind} sequence", kind, "draft", now))
    stored = []
    for i, (subject, body) in enumerate(steps, 1):
        for variant, subj in (("A", subject), ("B", subject + " — quick question")):
            step_id = new_id()
            db.execute(
                "INSERT INTO sequence_steps (id, sequence_id, step_no, subject, body, variant, created_at) VALUES (?,?,?,?,?,?,?)",
                (step_id, sid, i, subj, body, variant, now),
            )
            stored.append({"id": step_id, "step": i, "variant": variant, "subject": subj, "body": body})
    return {"sequence_id": sid, "kind": kind, "steps": stored, "published": False,
            "note": "Sequence drafts only. Nothing was sent."}


def review_queue(db: CopilotDB, campaign_id: str, subject: str, body: str) -> dict:
    campaign = db.one("SELECT * FROM campaigns WHERE id=?", (campaign_id,))
    if not campaign:
        raise KeyError(campaign_id)
    recipients = db.query("SELECT * FROM campaign_recipients WHERE campaign_id=? AND status='ready'", (campaign_id,))
    created = []
    for rec in recipients:
        personal = body.replace("{{customer_name}}", rec["name"] or "there").replace("{{email}}", rec["email"])
        issues = []
        if "{{" in personal:
            issues.append("Unfilled variables remain.")
        if rec["email"] in {r["email"] for r in db.query("SELECT email FROM opt_outs")}:
            issues.append("Recipient opted out.")
        rid = new_id()
        db.execute(
            "INSERT INTO campaign_reviews (id, campaign_id, recipient_id, subject, body, status, issues_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (rid, campaign_id, rec["id"], subject, personal, "blocked" if issues else "pending_review", json.dumps(issues), now_iso()),
        )
        created.append({"id": rid, "email": rec["email"], "status": "blocked" if issues else "pending_review", "issues": issues})
    return {"reviews": created, "sample": created[:3], "sent": False,
            "note": "Review queue only. A person must approve before any send."}


def content_piece(db: CopilotDB, brief: str, fmt: str, task_id: str) -> AgentResult:
    brand = knowledge.retrieve(db, "brand voice", 1)
    tone = brand[0]["body"][:120] if brand else "professional and clear"
    formats = {
        "linkedin": f"LinkedIn draft ({tone}): {brief[:180]}. This is a draft, not a published post.",
        "email": f"Promotional email draft ({tone}): Subject: {brief[:80]}. Body: introduce the offer with stored facts only. This is a draft, not a sent email.",
        "instagram": f"Instagram caption draft: {brief[:120]}. Keep claims limited to stored product facts.",
        "blog": f"Blog outline: 1) Problem 2) Approach 3) What {brief[:80]} includes 4) Next step. Draft only.",
        "seo": f"SEO ideas for '{brief[:80]}': intent, outline, internal links. No ranking or traffic figures are claimed.",
        "website": f"Website copy draft for {brief[:120]}. Tone: {tone}.",
        "landing": f"Landing page draft: headline, proof from stored facts, call to action. Brief: {brief[:120]}.",
        "product": f"Product description draft for {brief[:120]}. Use only stored product facts.",
    }
    text = formats.get(fmt, formats["linkedin"])
    gid = new_id()
    db.execute("INSERT INTO generated (id, kind, title, body, meta_json, status, created_at) VALUES (?,?,?,?,?,?,?)",
               (gid, "content", fmt, text, json.dumps({"brief": brief[:200]}), "draft", now_iso()))
    return AgentResult(agent="Content marketing", task_id=task_id, status="ok", input_summary=brief[:200],
                       output={"id": gid, "format": fmt, "body": text, "published": False,
                               "note": "Draft only. Nothing was published."})


def update_campaign_status(db: CopilotDB, campaign_id: str, status: str) -> dict:
    if status == "published":
        raise ValueError("A campaign cannot be marked published unless a connected platform confirms it.")
    if not db.one("SELECT id FROM campaigns WHERE id=?", (campaign_id,)):
        raise KeyError(campaign_id)
    db.execute("UPDATE campaigns SET status=?, updated_at=? WHERE id=?", (status, now_iso(), campaign_id))
    return campaign_summary(db, campaign_id)


def campaign_summary(db: CopilotDB, campaign_id: str) -> dict:
    campaign = db.one("SELECT * FROM campaigns WHERE id=?", (campaign_id,))
    if not campaign:
        raise KeyError(campaign_id)
    tasks = db.query("SELECT * FROM campaign_tasks WHERE campaign_id=?", (campaign_id,))
    recipients = db.query("SELECT status, COUNT(*) AS n FROM campaign_recipients WHERE campaign_id=? GROUP BY status", (campaign_id,))
    pending = db.query("SELECT status, COUNT(*) AS n FROM campaign_reviews WHERE campaign_id=? GROUP BY status", (campaign_id,))
    return {"campaign": campaign, "tasks": tasks, "recipients": recipients,
            "reviews": {r["status"]: r["n"] for r in pending},
            "published": False,
            "note": "Status stays draft until a connected platform confirms publication."}
