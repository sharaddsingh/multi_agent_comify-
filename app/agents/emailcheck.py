"""Email check agent: is this address right or wrong? No AI involved.

Checks the format, common typos in the domain, and (when DNS is allowed) whether the domain can
receive mail. It can't prove that the mailbox itself exists: only a delivered message can.
"""
from __future__ import annotations

from typing import Literal, Optional

from email_validator import EmailNotValidError, EmailUndeliverableError, validate_email
from pydantic import BaseModel

from ..nlp import domain_typo

DNS_TIMEOUT_S = 4


class EmailCheck(BaseModel):
    email: str
    status: Literal["ok", "typo", "invalid", "no_mail", "unknown"]
    suggestion: Optional[str] = None
    detail: str

    def line(self) -> str:
        mark = {"ok": "✅", "typo": "⚠️", "unknown": "⚠️"}.get(self.status, "❌")
        return f"{mark} **{self.email}**: {self.detail}"


def check_email(address: str, use_dns: bool = True) -> EmailCheck:
    address = address.strip()
    try:
        validate_email(address, check_deliverability=False)
    except EmailNotValidError as exc:
        return EmailCheck(email=address, status="invalid", detail=f"not a valid address. {exc}")
    if fix := domain_typo(address):
        return EmailCheck(email=address, status="typo", suggestion=fix, detail=f"looks like a typo. Did you mean **{fix}**?")
    if not use_dns:
        return EmailCheck(email=address, status="unknown", detail="the format is right. The domain wasn't looked up.")
    try:
        info = validate_email(address, check_deliverability=True, timeout=DNS_TIMEOUT_S)
    except EmailUndeliverableError as exc:
        return EmailCheck(email=address, status="no_mail", detail=f"the format is right, but it can't receive mail. {exc}")
    if not getattr(info, "mx", None):
        return EmailCheck(email=address, status="unknown", detail="the format is right. The domain lookup didn't answer, so I can't confirm it receives mail.")
    return EmailCheck(email=address, status="ok", detail="the format is right and the domain accepts mail. (Only a delivered email proves the inbox itself exists.)")
