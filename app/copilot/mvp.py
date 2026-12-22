"""Chat and API replies when a requested feature cannot run with what was given."""
from __future__ import annotations

import os
import re

NOT_ADDED = "This functionality is not added yet."


def unavailable_chat_reply(message: str) -> str:
    """Return a fixed reply when the user asks for a feature that cannot run."""
    low = (message or "").lower()
    checks = [
        (r"whatsapp", not (os.getenv("WHATSAPP_TOKEN") and os.getenv("WHATSAPP_PHONE_ID"))),
        (r"\bslack\b", not os.getenv("SLACK_BOT_TOKEN")),
        (r"google sheets|sheets sync|live sheet", not (os.getenv("GOOGLE_SHEETS_ID") and os.getenv("GOOGLE_SHEETS_TOKEN"))),
        (r"google calendar|calendar event|schedule on (the )?calendar",
         not (os.getenv("GOOGLE_CALENDAR_ID") and os.getenv("GOOGLE_CALENDAR_TOKEN"))),
        (r"issue (a |the )?refund|execute (a |the )?refund|payment gateway|stripe refund|refund the money",
         not (os.getenv("PAYMENT_PROVIDER") and os.getenv("PAYMENT_API_KEY"))),
        (r"\bpostgres(ql)?\b", not os.getenv("DATABASE_URL", "").startswith("postgres")),
        (r"gmail inbox|sync (the )?inbox|read (my |the )?inbox|gmail api",
         not (os.getenv("GMAIL_CLIENT_ID") and os.getenv("GMAIL_CLIENT_SECRET") and os.getenv("GMAIL_REFRESH_TOKEN"))),
        (r"separate (user )?accounts|role[- ]based login|multi[- ]user login", True),
    ]
    for pattern, missing in checks:
        if missing and re.search(pattern, low):
            return NOT_ADDED
    return ""
