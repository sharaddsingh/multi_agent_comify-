"""Integration status and live calls. Unconfigured services never report success."""
from __future__ import annotations

import os

import httpx

from .inbox import gmail_status
from .mvp import NOT_ADDED


def status(settings) -> dict:
    def flag(*names: str) -> bool:
        return all(os.getenv(n) for n in names)

    return {
        "gemini": {"available": settings.llm_provider == "gemini" and bool(settings.gemini_api_key),
                   "note": "Used for live model calls when LLM_PROVIDER=gemini."},
        "claude": {"available": settings.llm_provider == "anthropic" and bool(os.getenv("ANTHROPIC_API_KEY")),
                   "note": "Optional. Set LLM_PROVIDER=anthropic and ANTHROPIC_API_KEY."},
        "search": {"available": settings.search_provider not in {"none", ""},
                   "provider": settings.search_provider,
                   "note": "mock search returns sample snippets and cannot be used for sendable claims."},
        "gmail_smtp": {"available": bool(settings.smtp_user and settings.smtp_password),
                       "note": "Sends only after a person approves an APPROVED message."},
        "gmail_inbox": gmail_status(),
        "whatsapp": {"available": flag("WHATSAPP_TOKEN", "WHATSAPP_PHONE_ID"),
                     "note": NOT_ADDED if not flag("WHATSAPP_TOKEN", "WHATSAPP_PHONE_ID")
                     else "Credentials are present; sending still needs approval and a successful API response."},
        "slack": {"available": flag("SLACK_BOT_TOKEN"),
                  "note": NOT_ADDED if not flag("SLACK_BOT_TOKEN") else "Credentials are present; posting still needs approval."},
        "sheets": {"available": flag("GOOGLE_SHEETS_ID", "GOOGLE_SHEETS_TOKEN"),
                   "note": "CSV upload works locally. " + NOT_ADDED if not flag("GOOGLE_SHEETS_ID", "GOOGLE_SHEETS_TOKEN")
                   else "Live sheet reads are available."},
        "calendar": {"available": flag("GOOGLE_CALENDAR_ID", "GOOGLE_CALENDAR_TOKEN"),
                     "note": NOT_ADDED if not flag("GOOGLE_CALENDAR_ID", "GOOGLE_CALENDAR_TOKEN")
                     else "Calendar credentials are present; creating an event still needs approval."},
        "payments": {"available": flag("PAYMENT_PROVIDER", "PAYMENT_API_KEY"),
                     "note": NOT_ADDED if not flag("PAYMENT_PROVIDER", "PAYMENT_API_KEY")
                     else "A provider is configured, but a refund still needs policy checks and explicit approval."},
        "postgres": postgres_status(),
    }


def postgres_status() -> dict:
    url = os.getenv("DATABASE_URL", "")
    if not url.startswith("postgres"):
        return {"available": False, "note": NOT_ADDED}
    try:
        import psycopg  # noqa: F401
    except ImportError:
        return {"available": False, "note": "DATABASE_URL is set, but the psycopg package is not installed."}
    return {"available": True, "note": "PostgreSQL driver is installed. Local development still defaults to SQLite unless DB_PATH is unused."}


def refuse_refund() -> dict:
    return {"executed": False, "status": "unavailable",
            "note": "No refund was issued. This functionality is not added yet."}


def send_whatsapp(to: str, body: str) -> dict:
    token, phone = os.getenv("WHATSAPP_TOKEN"), os.getenv("WHATSAPP_PHONE_ID")
    if not token or not phone:
        return {"sent": False, "status": "unavailable", "note": NOT_ADDED}
    resp = httpx.post(
        f"https://graph.facebook.com/v21.0/{phone}/messages",
        headers={"Authorization": f"Bearer {token}"},
        json={"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": body}},
        timeout=20,
    )
    if resp.status_code >= 400:
        return {"sent": False, "status": "error", "note": f"WhatsApp API returned {resp.status_code}."}
    return {"sent": True, "status": "sent", "provider_id": (resp.json().get("messages") or [{}])[0].get("id")}


def post_slack(channel: str, body: str) -> dict:
    token = os.getenv("SLACK_BOT_TOKEN")
    if not token:
        return {"sent": False, "status": "unavailable", "note": NOT_ADDED}
    resp = httpx.post(
        "https://slack.com/api/chat.postMessage",
        headers={"Authorization": f"Bearer {token}"},
        json={"channel": channel, "text": body}, timeout=20,
    )
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    if not data.get("ok"):
        return {"sent": False, "status": "error", "note": data.get("error") or f"Slack API returned {resp.status_code}."}
    return {"sent": True, "status": "sent", "provider_id": data.get("ts")}


def read_sheet() -> dict:
    sheet_id = os.getenv("GOOGLE_SHEETS_ID")
    token = os.getenv("GOOGLE_SHEETS_TOKEN") or os.getenv("GMAIL_REFRESH_TOKEN")
    if not sheet_id:
        return {"available": False, "rows": [], "note": NOT_ADDED}
    if not os.getenv("GOOGLE_SHEETS_TOKEN"):
        return {"available": False, "rows": [], "note": "GOOGLE_SHEETS_TOKEN is required for a live Sheets read."}
    resp = httpx.get(
        f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values/A1:Z200",
        headers={"Authorization": f"Bearer {token}"}, timeout=20,
    )
    if resp.status_code >= 400:
        return {"available": False, "rows": [], "note": f"Sheets API returned {resp.status_code}."}
    return {"available": True, "rows": resp.json().get("values") or [], "note": "Live sheet values."}


def create_calendar_event(title: str, start: str, end: str) -> dict:
    cal = os.getenv("GOOGLE_CALENDAR_ID")
    token = os.getenv("GOOGLE_CALENDAR_TOKEN")
    if not cal or not token:
        return {"created": False, "status": "unavailable",
                "note": NOT_ADDED}
    resp = httpx.post(
        f"https://www.googleapis.com/calendar/v3/calendars/{cal}/events",
        headers={"Authorization": f"Bearer {token}"},
        json={"summary": title, "start": {"dateTime": start}, "end": {"dateTime": end}},
        timeout=20,
    )
    if resp.status_code >= 400:
        return {"created": False, "status": "error", "note": f"Calendar API returned {resp.status_code}."}
    return {"created": True, "status": "created", "provider_id": resp.json().get("id")}


def execute_refund(payment_id: str, amount: str, approved: bool) -> dict:
    if not approved:
        return {**refuse_refund(), "note": "A named approval is required before any refund call."}
    provider, key = os.getenv("PAYMENT_PROVIDER"), os.getenv("PAYMENT_API_KEY")
    if not provider or not key:
        return refuse_refund()
    if provider.lower() == "stripe":
        resp = httpx.post(
            "https://api.stripe.com/v1/refunds",
            auth=(key, ""),
            data={"payment_intent": payment_id, "amount": amount},
            timeout=20,
        )
        if resp.status_code >= 400:
            return {"executed": False, "status": "error", "note": f"Payment provider returned {resp.status_code}."}
        data = resp.json()
        if data.get("status") not in {"succeeded", "pending"}:
            return {"executed": False, "status": data.get("status") or "error", "note": "The provider did not confirm the refund."}
        return {"executed": data.get("status") == "succeeded", "status": data.get("status"),
                "provider_id": data.get("id"), "note": "Provider response recorded. Pending is not treated as completed."}
    return {"executed": False, "status": "unavailable",
            "note": f"Payment provider {provider} is named, but only a verified Stripe refund call is implemented."}
