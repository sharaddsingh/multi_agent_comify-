"""Chat replies when a requested feature is not part of the finished product."""
from __future__ import annotations

import re

AVAILABLE = (
    "I can write and check messages, manage templates, use company knowledge, "
    "and send an approved email."
)
REMOVED = re.compile(
    r"whatsapp|\bslack\b|google sheets|sheets sync|live sheet|google calendar|calendar event|"
    r"issue (a |the )?refund|execute (a |the )?refund|payment gateway|stripe refund|refund the money|"
    r"\bpostgres(ql)?\b|gmail inbox|sync (the )?inbox|read (my |the )?inbox|gmail api|"
    r"separate (user )?accounts|role[- ]based login|multi[- ]user login|"
    r"\bmarketing\b|content calendar|\bcampaign\b|competitor|"
    r"playground|test scenario|\bsop\b|checklist|meeting summar|vendor draft|escalation workflow|"
    r"monthly revenue|customer acquisition cost|\bcac\b|refund rate|campaign roi|\broi\b",
    re.I,
)


def unavailable_chat_reply(message: str) -> str:
    """Return a fixed reply when the user asks for a feature that is not fully built."""
    if REMOVED.search(message or ""):
        return AVAILABLE
    return ""
