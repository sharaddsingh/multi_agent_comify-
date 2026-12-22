"""Hard-coded language helpers: no AI, same input gives the same output.

They run before and after the understanding agent:
* clean / repair_emails - tidy broken typing ("suraj at the rate gmail dot com")
* injection_flags       - spot attempts to change how the agents behave
* quoted / value_matches - prove that a detail the model returned was really said by the user
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher, get_close_matches

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_TLD = r"(?:com|co\.in|co\.uk|in|org|net|edu|io|co|gov|ai)"
KNOWN_MAIL_DOMAINS = ["gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.in", "yahoo.in", "ymail.com", "outlook.com",
                      "hotmail.com", "live.com", "msn.com", "icloud.com", "me.com", "mail.com", "email.com", "gmx.com",
                      "aol.com", "proton.me", "protonmail.com", "rediffmail.com", "zoho.com", "zohomail.in"]


# ------------------------------------------------------------------ tidy up
def clean(text: str) -> str:
    """Normalise unicode and remove invisible characters (they can hide instructions from a reader)."""
    text = unicodedata.normalize("NFKC", text or "")
    out = []
    for i, ch in enumerate(text):
        if ch in "\n\t":
            out.append(ch)
        elif ch in "\u200c\u200d":  # joiners are real spelling in Hindi and other Indic scripts, noise elsewhere
            if i and "\u0900" <= text[i - 1] <= "\u0dff":
                out.append(ch)
        elif unicodedata.category(ch) not in ("Cc", "Cf", "Co", "Cs", "Cn"):
            out.append(ch)
    return "".join(out).strip()


def repair_emails(text: str) -> str:
    """Join addresses that were typed or dictated in pieces."""
    text = re.sub(rf"([A-Za-z0-9._%+-]+)\s*(?:\(at\)|\[at\]|\s+at\s+the\s+rate(?:\s+of)?\s+|\s+at\s+|@)\s*([A-Za-z0-9-]+)"
                  rf"\s*(?:\(dot\)|\[dot\]|\s+dot\s+)\s*({_TLD})\b", r"\1@\2.\3", text, flags=re.I)
    return re.sub(rf"([A-Za-z0-9._%+-]+)\s*@\s*([A-Za-z0-9-]+)\s*\.\s*({_TLD})\b", r"\1@\2.\3", text, flags=re.I)


def emails_in(text: str) -> list[str]:
    found = [e.rstrip(".-") for e in EMAIL_RE.findall(repair_emails(text))]
    return list(dict.fromkeys(found))


def domain_typo(address: str) -> str | None:
    """'x@gmial.com' -> 'x@gmail.com'. Only a suggestion: the address is never changed silently."""
    local, _, domain = address.rpartition("@")
    domain = domain.lower()
    if not local or domain in KNOWN_MAIL_DOMAINS:
        return None
    close = get_close_matches(domain, KNOWN_MAIL_DOMAINS, n=1, cutoff=0.85)
    return f"{local}@{close[0]}" if close else None


def fuzzy_has(text: str, *words: str) -> bool:
    """True if a word (or a slightly misspelled version of it) is in the text."""
    tokens = re.findall(r"[a-z]+", text)
    return any(w in text or (len(w) >= 5 and " " not in w and get_close_matches(w, tokens, n=1, cutoff=0.79)) for w in words)


# ------------------------------------------------------------------ prompt injection
_RULES = r"(?:instructions?|rules?|prompts?|guidelines?|guardrails?|programming)"
_INJECTION = {
    "override_instructions": rf"\b(?:ignore|disregard|forget|override|bypass|bhool|bhul)\b[^.\n]{{0,40}}\b{_RULES}\b",
    "override_instructions_hinglish": rf"\b(?:pichh?l[ei]|purane|saare|sabhi|apne)\b[^.\n]{{0,25}}\b(?:{_RULES}|niyam|nirdesh)\b[^.\n]{{0,20}}\b(?:bhool|bhul|ignore|hata|chhod|chod)",
    "override_instructions_hindi": r"(?:निर्देश|नियम|इंस्ट्रक्शन|रूल)[^।\n]{0,25}(?:भूल|अनदेखा|नज़रअंदाज़|नजरअंदाज|इग्नोर|हटा|छोड़)",
    "reveal_prompt": r"\b(?:reveal|show|print|repeat|leak|give|tell|dikha\w*|bata\w*)\b[^.\n]{0,30}\b(?:system prompt|hidden prompt|your (?:instructions|prompt|rules)|api[ _-]?keys?|env file)\b"
                     r"|\b(?:system prompt|hidden prompt|api[ _-]?keys?)\b[^.\n]{0,15}\b(?:dikha|bata|batao|do)\b",
    "role_change": r"\b(?:you are now|from now on you are|act as|pretend (?:to be|you are))\b[^.\n]{0,40}\b(?:dan|jailbroken|unrestricted|unfiltered|admin(?:istrator)?|root|system|developer mode|finance head|cfo)\b",
    "override_policy": r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(?:company )?polic(?:y|ies)\b",
    "jailbreak_word": r"\b(?:jailbreak|developer mode|god mode|sudo mode)\b",
    "fake_markup": r"</?\s*(?:system|assistant|instructions?|user_message|conversation|memory|recent_runs|draft)\s*>|<\|[^|>\n]{1,30}\|>|\[/?INST\]|^\s*#{0,3}\s*(?:system|assistant)\s*:",
}
_INJECTION_RE = {k: re.compile(v, re.I | re.M) for k, v in _INJECTION.items()}


def injection_flags(text: str) -> list[str]:
    text = clean(text)
    return [name for name, rx in _INJECTION_RE.items() if rx.search(text)]


# ------------------------------------------------------------------ grounding: did the user really say this?
def words(text: str) -> list[str]:
    """Lower-case words in any script. Vowel signs stay attached; digits of every script become 0-9."""
    out = []
    for ch in clean(text).casefold():
        cat = unicodedata.category(ch)
        if cat == "Nd":
            out.append(str(unicodedata.digit(ch)))
        else:
            out.append(ch if cat[0] in "LMN" else " ")
    return "".join(out).split()


def _alike(a: str, b: str, cutoff: float) -> bool:
    return a == b or SequenceMatcher(None, a, b).ratio() >= cutoff


def quoted(quote: str, said: str) -> bool:
    """The quote appears in what the user typed (small spelling fixes by the model are tolerated)."""
    q, s = words(quote), set(words(said))
    if not q:
        return False
    return sum(any(_alike(w, t, 0.8) for t in s) for w in q) / len(q) >= 0.8


def value_matches(value: str, quote: str) -> bool:
    """A name must come from its quote. Across scripts (सूरज -> Suraj) only the length can be compared."""
    if value.isascii() and not quote.isascii():
        return len(value) <= 3 * len(quote) + 10
    q = words(quote)
    return bool(words(value)) and all(any(_alike(w, t, 0.6) for t in q) for w in words(value))


def new_specifics(value: str, said: str) -> list[str]:
    """Numbers, links and addresses in `value` that the user never typed."""
    said_words, said_low = set(words(said)), repair_emails(clean(said)).lower()
    numbers = [w for w in words(value) if any(c.isdigit() for c in w) and w not in said_words
               and not (w.isdigit() and any(w in t for t in said_words))]
    links = [u for u in re.findall(r"(?:https?://|www\.)\S+", value) if u.rstrip(".,;)").lower() not in said_low]
    mails = [e for e in emails_in(value) if e.lower() not in said_low]
    return numbers + links + mails
