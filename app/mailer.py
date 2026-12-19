"""Real email delivery over SMTP (Gmail by default).

Only `api.authorize_send` calls this, and only for APPROVED runs a person has
authorised. With no SMTP_USER / SMTP_PASSWORD in .env it is switched off and
authorised messages are only saved to the local outbox.

Gmail: turn on 2-Step Verification, create an App Password
(Google Account -> Security -> App passwords) and put it in SMTP_PASSWORD.
Your normal Gmail password will not work.
"""
from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr, make_msgid

from .config import Settings


class SendError(Exception):
    pass


def email_enabled(s: Settings) -> bool:
    return bool(s.smtp_user and s.smtp_password)


def _one_line(v: str | None) -> str:
    # Headers must be a single line (the LLM writes the subject; guard against header injection).
    return " ".join(str(v or "").split())


def build_message(s: Settings, to_addr: str, to_name: str, sender_name: str, subject: str | None, text: str) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = formataddr((_one_line(sender_name) or s.smtp_user, s.smtp_from or s.smtp_user))
    msg["To"] = formataddr((_one_line(to_name), _one_line(to_addr)))
    msg["Subject"] = _one_line(subject) or "(no subject)"
    msg["Message-ID"] = make_msgid(domain=(s.smtp_from or s.smtp_user).split("@")[-1])
    msg.set_content(text)
    return msg


def send_email(s: Settings, msg: EmailMessage) -> None:
    try:
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=30) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(s.smtp_user, s.smtp_password)
            smtp.send_message(msg)
    except smtplib.SMTPAuthenticationError as e:
        raise SendError("Gmail refused the login. Check SMTP_USER and use a Google App Password in SMTP_PASSWORD "
                        "(not your normal password).") from e
    except smtplib.SMTPRecipientsRefused as e:
        raise SendError("The mail server refused the recipient address.") from e
    except (smtplib.SMTPException, OSError) as e:
        raise SendError(f"Couldn't send the email: {e.__class__.__name__}: {e}") from e
