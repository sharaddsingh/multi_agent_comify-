"""Per-channel formatting and validation rules.

Adding a channel (e.g. WhatsApp) means adding one entry here; the validator and
the writer prompt both read from this table.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChannelRules:
    name: str
    requires_subject: bool
    requires_recipient_email: bool
    min_words: int
    max_words: int
    max_chars: int
    max_subject_chars: int
    allow_links: bool
    style_hint: str


CHANNELS: dict[str, ChannelRules] = {
    "email": ChannelRules(
        name="email",
        requires_subject=True,
        requires_recipient_email=True,
        min_words=40,
        max_words=220,
        max_chars=2000,
        max_subject_chars=80,
        allow_links=True,
        style_hint="A short business email: subject line, greeting, 2-3 short paragraphs, one clear call to action, sign-off.",
    ),
    "chat": ChannelRules(
        name="chat",
        requires_subject=False,
        requires_recipient_email=False,
        min_words=8,
        max_words=90,
        max_chars=600,
        max_subject_chars=0,
        allow_links=True,
        style_hint="A chat-support reply: no subject, brief greeting, 1-3 short sentences, conversational, no formal sign-off block.",
    ),
}


def rules_for(channel: str) -> ChannelRules:
    try:
        return CHANNELS[channel]
    except KeyError as exc:
        raise ValueError(f"Unsupported channel: {channel!r}. Known: {sorted(CHANNELS)}") from exc
