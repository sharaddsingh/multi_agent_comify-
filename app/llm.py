"""Model-independent LLM layer.

Agents call `provider.structured(...)` with a Pydantic model and get back a
validated instance plus token usage. Swap providers without touching agents:

* MockLLM       - deterministic, offline, free. Lets you run and test the whole
                  pipeline with no API key.
* GeminiLLM     - Google Gemini via the official `google-genai` SDK, with a
                  JSON response schema so replies match the Pydantic model.
* AnthropicLLM  - Claude via the official `anthropic` SDK, using structured
                  outputs (`messages.parse`) so replies always match the schema.

To add another vendor, implement `LLMProvider.structured` in a new class.
"""
from __future__ import annotations

import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol, TypeVar

from pydantic import BaseModel

from .config import Settings, estimate_cost

T = TypeVar("T", bound=BaseModel)


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    extra_cost_usd: float = 0.0  # costs not priced by token, e.g. web searches made for this step

    @property
    def cost_usd(self) -> float:
        return round(estimate_cost(self.model, self.input_tokens, self.output_tokens) + self.extra_cost_usd, 6)


class LLMError(RuntimeError):
    pass


class BadKeyError(LLMError):
    """The key was refused, so trying other models is pointless."""


class LLMProvider(Protocol):
    name: str

    def structured(
        self, *, model: str, system: str, prompt: str, schema: type[T], max_tokens: int = 4000, task: str = ""
    ) -> tuple[T, Usage]: ...


# --------------------------------------------------------------------------- answers within a time budget
_NO_ACCESS: dict[str, float] = {}  # model -> when we learned this key can't use it
_NO_ACCESS_TTL_S = 3600


def _no_access(exc: Exception) -> bool:
    text = str(exc)
    return "limit: 0" in text or " 404" in text or "no longer available" in text


def fast_structured(llm: LLMProvider, models: list[str], *, system: str, prompt: str, schema: type[T], max_tokens: int,
                    task: str, stagger_s: float = 12, budget_s: float = 25) -> tuple[T, Usage, list[dict]]:
    """Ask the best model first; if it fails, or is still silent after `stagger_s`, also ask the next one.

    The first valid answer wins, and after `budget_s` it gives up with LLMError, so a hanging model can never
    leave the user waiting. Returns (answer, usage, attempts).
    """
    one = getattr(llm, "structured_once", llm.structured)
    now = time.time()
    order = [m for m in models if now - _NO_ACCESS.get(m, 0) > _NO_ACCESS_TTL_S] or list(models)
    results: queue.Queue = queue.Queue()
    attempts: list[dict] = []

    def run(row: dict) -> None:
        t0 = time.perf_counter()
        try:
            answer = one(model=row["model"], system=system, prompt=prompt, schema=schema, max_tokens=max_tokens, task=task)
            results.put((row, answer, None, t0))
        except Exception as exc:  # noqa: BLE001 - reported below
            results.put((row, None, exc, t0))

    def start() -> None:
        row = {"model": order[len(attempts)], "status": "no answer in time", "ms": 0}
        attempts.append(row)
        threading.Thread(target=run, args=(row,), daemon=True).start()

    deadline = time.perf_counter() + budget_s
    start()
    waiting = 1
    last: Exception | None = None
    while (left := deadline - time.perf_counter()) > 0:
        more = len(attempts) < len(order)
        try:
            row, answer, exc, t0 = results.get(timeout=min(left, stagger_s) if more else left)
        except queue.Empty:
            if more:
                start()
                waiting += 1
            continue
        waiting -= 1
        row["ms"] = int((time.perf_counter() - t0) * 1000)
        if exc is None:
            row["status"] = "ok"
            return answer[0], answer[1], attempts
        if isinstance(exc, BadKeyError):
            raise exc
        last = exc
        row["status"] = "not available on this key" if _no_access(exc) else f"failed: {str(exc)[:250]}"
        if _no_access(exc):
            _NO_ACCESS[row["model"]] = time.time()
        if more:
            start()
            waiting += 1
        elif not waiting:
            break
    raise LLMError(f"No model answered {task or 'the request'} within {budget_s:.0f} s ({', '.join(a['model'] for a in attempts)}): {last}")


# --------------------------------------------------------------------------- Anthropic
class AnthropicLLM:
    name = "anthropic"

    def __init__(self) -> None:
        try:
            import anthropic  # imported lazily so mock mode needs no SDK
        except ImportError as exc:  # includes DLL-load failures
            raise LLMError(
                f"The anthropic SDK could not be imported ({exc}). Install it with "
                "`pip install anthropic`, or set LLM_PROVIDER=mock."
            ) from exc
        self._anthropic = anthropic
        # Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
        self._client = anthropic.Anthropic()

    def structured(self, *, model, system, prompt, schema, max_tokens=4000, task=""):
        a = self._anthropic
        try:
            response = self._client.messages.parse(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
            )
        except a.RateLimitError as exc:
            raise LLMError(f"Rate limited by the Claude API: {exc}") from exc
        except a.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except a.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Claude API: {exc}") from exc

        usage = Usage(model, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            raise LLMError(f"Model declined the {task or 'request'}.")
        if response.stop_reason == "max_tokens":
            raise LLMError(f"Output was cut off at max_tokens={max_tokens} during {task or 'request'}.")
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError(f"Model returned no parsable {schema.__name__}.")
        return parsed, usage


# --------------------------------------------------------------------------- Mock
def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockLLM:
    """Deterministic stand-in that fakes each agent's job with simple rules.

    It reads the JSON-ish prompt sections the agents send, so it exercises the
    same contracts as a real model. Tests can register overrides per task to
    simulate bad outputs (hallucinated claims, wrong length...).
    """

    name = "mock"

    def __init__(self) -> None:
        self.overrides: dict[str, Callable[[str, type[BaseModel]], BaseModel]] = {}

    def structured(self, *, model, system, prompt, schema, max_tokens=4000, task=""):
        if task in self.overrides:
            result = self.overrides[task](prompt, schema)
        elif schema.__name__ == "ResearchOutput":
            result = self._research(prompt, schema)
        elif schema.__name__ == "DraftMessage":
            result = self._draft(prompt, schema)
        elif schema.__name__ == "QualityDecision":
            result = self._judge(prompt, schema)
        elif schema.__name__ == "FactCheckOutput":
            result = self._factcheck(prompt, schema)
        else:
            raise LLMError(f"MockLLM has no rule for {schema.__name__}")
        usage = Usage("mock", _approx_tokens(system + prompt), _approx_tokens(result.model_dump_json()))
        return result, usage

    # The mock reads the context blocks the agents embed in their prompts.
    @staticmethod
    def _section(prompt: str, name: str) -> str:
        m = re.search(rf"<{name}>\n?(.*?)\n?</{name}>", prompt, re.S)
        return m.group(1).strip() if m else ""

    def _research(self, prompt, schema):
        import json

        sources = json.loads(self._section(prompt, "search_results") or "[]")
        findings = [
            {"fact": s["snippet"].rstrip("."), "source_ids": [s["id"]], "relevance": "Background on the recipient."}
            for s in sources[:3]
        ]
        summary = " ".join(f["fact"] + "." for f in findings) or "No relevant information found."
        return schema.model_validate({"findings": findings, "summary": summary})

    def _draft(self, prompt, schema):
        import json

        req = json.loads(self._section(prompt, "requirement"))
        research = json.loads(self._section(prompt, "research") or "{}")
        findings = research.get("findings", [])[:2]
        first = req["recipient_name"].split()[0]
        org = req.get("recipient_org") or "your team"
        hooks = " ".join(f"I saw that {f['fact']}." if i == 0 else f"I also noticed that {f['fact']}." for i, f in enumerate(findings))
        purpose = req["purpose"].rstrip(".")
        if req["channel"] == "chat":
            body = f"Thanks for reaching out. {purpose[0].upper() + purpose[1:]}. Happy to help with anything else."
            data = {
                "subject": None,
                "greeting": f"Hi {first},",
                "body": body,
                "closing": "",
                "signature": f"- {req['sender_name']}",
                "claims": [],
                "personalization_points": [f"Addressed {first} by name"],
            }
        else:
            body = (
                f"{hooks} Given that focus, I wanted to reach out with one idea: {purpose}.\n\n"
                f"I think this could be genuinely useful for {org}, and I would be glad to share a short summary "
                f"of how it could fit your current priorities.\n\n"
                f"Would you be open to a 20 minute call next week?"
            )
            data = {
                "subject": f"An idea for {org}",
                "greeting": f"Hi {first},",
                "body": body.strip(),
                "closing": "Best regards,",
                "signature": f"{req['sender_name']}" + (f"\n{req['sender_org']}" if req.get("sender_org") else ""),
                "claims": [{"text": f["fact"], "source_ids": f["source_ids"]} for f in findings],
                "personalization_points": [f["fact"] for f in findings] or [f"Mentions {org}"],
            }
        return schema.model_validate(data)

    def _factcheck(self, prompt, schema):
        """Offline stand-in: a claim is supported when most of its words appear in the sources it cites."""
        import json

        words = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 3}  # noqa: E731
        sources = {s["id"]: s["text"] for s in json.loads(self._section(prompt, "sources") or "[]")}
        verdicts = []
        for c in json.loads(self._section(prompt, "claims") or "[]"):
            cited = " ".join(sources.get(i, "") for i in c["source_ids"])
            cw = words(c["text"])
            overlap = len(cw & words(cited)) / max(1, len(cw))
            verdict = "supported" if overlap >= 0.6 else "not_supported"
            verdicts.append({"claim_index": c["claim_index"], "verdict": verdict,
                             "reason": f"{overlap:.0%} of the claim's key words appear in the cited source."})
        return schema.model_validate({"verdicts": verdicts, "unlisted_claims": []})

    def _judge(self, prompt, schema):
        import json

        req = json.loads(self._section(prompt, "requirement"))
        msg = json.loads(self._section(prompt, "message"))
        text = (msg.get("body") or "").lower()
        purpose_words = {w for w in re.findall(r"[a-z]{5,}", req["purpose"].lower())}
        overlap = sum(1 for w in purpose_words if w in text)
        relevance = 5 if overlap >= 2 else 3 if overlap == 1 else 2
        personal = min(5, 2 + len(msg.get("personalization_points", [])))
        if req["channel"] == "chat":
            personal = max(personal, 3)
        scores = {"relevance": relevance, "personalization": personal, "clarity": 4, "channel_fit": 4}
        ok = min(scores.values()) >= 3
        return schema.model_validate(
            {
                "decision": "APPROVED" if ok else "NEEDS_REVISION",
                "scores": scores,
                "explanation": "Relevant and personalised for the recipient." if ok
                else "The message does not clearly address the stated purpose or recipient.",
                "revision_instructions": [] if ok else ["Tie the body directly to the stated purpose and the research."],
            }
        )


# --------------------------------------------------------------------------- Gemini
class GeminiLLM:
    """Google Gemini via the official `google-genai` SDK, with JSON-schema structured output."""

    name = "gemini"

    # Overloaded / rate-limited: worth trying the next model instead of waiting.
    FALLBACK_CODES = {429, 500, 502, 503, 504}

    # Per-task time budget (seconds) for one model attempt. An overloaded model tends to
    # hang rather than fail fast, so a short budget plus a fallback beats long retries.
    TIMEOUTS = {"research": 45, "judge": 40, "write": 90, "chat": 30, "factcheck": 40, "search": 45, "lookup": 30}

    def __init__(self, api_key: str, fallback_models: list[str] | None = None, default_timeout_s: int = 60) -> None:
        try:
            from google import genai
            from google.genai import errors, types
        except ImportError as exc:
            raise LLMError(
                f"The google-genai SDK could not be imported ({exc}). Install it with "
                "`pip install google-genai`, or set LLM_PROVIDER=mock."
            ) from exc
        if not api_key:
            raise LLMError("LLM_PROVIDER=gemini needs GEMINI_API_KEY (in .env or the environment).")
        self._errors, self._types = errors, types
        self.fallback_models = fallback_models or []
        self.default_timeout_s = default_timeout_s
        # No SDK-level retries: the next model in the fallback list is the retry.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        )

    @staticmethod
    def _is_transport_error(exc: Exception) -> bool:
        """Timeouts / dropped connections from the SDK's HTTP layer (httpx or httpx2)."""
        return type(exc).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "aiohttp")

    def structured(self, *, model, system, prompt, schema, max_tokens=4000, task=""):
        """Try `model`, then the fallback models. A model that hangs is overtaken after 12 seconds."""
        candidates = [model] + [m for m in self.fallback_models if m != model]
        answer, usage, _ = fast_structured(self, candidates, system=system, prompt=prompt, schema=schema, max_tokens=max_tokens,
                                           task=task, stagger_s=12, budget_s=self.TIMEOUTS.get(task, self.default_timeout_s) + 30)
        return answer, usage

    def structured_once(self, *, model, system, prompt, schema, max_tokens=4000, task=""):
        """One attempt on exactly this model; `fast_structured` decides what to try next."""
        try:
            return self._call(model, system, prompt, schema, max_tokens, task)
        except self._errors.APIError as exc:
            if exc.code in (401, 403):
                raise BadKeyError(f"Gemini API error {exc.code} (check GEMINI_API_KEY) on {model}: {exc.message}") from exc
            raise LLMError(f"Gemini API error {exc.code} on {model}: {exc.message}") from exc

    def grounded(self, *, model, prompt, task="search"):
        """Plain-text answer grounded in live Google Search results. Returns (response, usage)."""
        return self._with_fallback(model, task, lambda m: self._grounded_call(m, prompt, task))

    def _grounded_call(self, model, prompt, task):
        types = self._types
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            max_output_tokens=4000,
            http_options=types.HttpOptions(timeout=self.TIMEOUTS.get(task, self.default_timeout_s) * 1000,
                                           retry_options=types.HttpRetryOptions(attempts=1)),
        )
        response = self._client.models.generate_content(model=model, contents=prompt, config=config)
        meta = response.usage_metadata
        usage = Usage(model, (meta.prompt_token_count or 0) if meta else 0,
                      ((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0)
        return response, usage

    def _with_fallback(self, model, task, call):
        errors = self._errors
        candidates = [model] + [m for m in self.fallback_models if m != model]
        last: Exception | None = None
        for current in candidates:
            try:
                return call(current)
            except errors.APIError as exc:
                last = exc
                if exc.code in self.FALLBACK_CODES:
                    continue  # overloaded or rate limited: try the next model
                hint = " (check GEMINI_API_KEY)" if exc.code in (401, 403) else ""
                raise LLMError(f"Gemini API error {exc.code}{hint} on {current}: {exc.message}") from exc
            except Exception as exc:
                if not self._is_transport_error(exc):
                    raise
                last = exc  # timed out or connection dropped: try the next model
        detail = f"{last.code} {last.message}" if isinstance(last, errors.APIError) else f"{type(last).__name__}: {last}"
        raise LLMError(f"All Gemini models were unavailable for {task or 'request'} ({', '.join(candidates)}): {detail}") from last

    def _call(self, model, system, prompt, schema, max_tokens, task):
        types = self._types
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            # Leave room for the model's internal "thinking" tokens on top of the JSON answer.
            max_output_tokens=max_tokens * 4,
            http_options=types.HttpOptions(
                timeout=self.TIMEOUTS.get(task, self.default_timeout_s) * 1000,  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        response = self._client.models.generate_content(model=model, contents=prompt, config=config)

        meta = response.usage_metadata
        usage = Usage(
            model,
            (meta.prompt_token_count or 0) if meta else 0,
            # Thinking tokens are billed as output tokens.
            ((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0,
        )
        if response.prompt_feedback and response.prompt_feedback.block_reason:
            raise LLMError(f"Gemini blocked the {task or 'request'}: {response.prompt_feedback.block_reason}")
        finish = str(response.candidates[0].finish_reason) if response.candidates else "NO_CANDIDATES"
        if "MAX_TOKENS" in finish:
            raise LLMError(f"Gemini output was cut off (MAX_TOKENS) during {task or 'request'}.")
        if not response.text:
            raise LLMError(f"Gemini returned no text for {task or 'request'} (finish reason {finish}).")
        try:
            return schema.model_validate_json(response.text), usage
        except ValueError as exc:
            raise LLMError(f"Gemini returned JSON that does not match {schema.__name__}: {exc}") from exc


def make_llm(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "gemini":
        return GeminiLLM(settings.gemini_api_key, settings.gemini_fallback_models)
    if settings.llm_provider == "anthropic":
        return AnthropicLLM()
    if settings.llm_provider == "mock":
        return MockLLM()
    raise ValueError(f"Unknown LLM_PROVIDER {settings.llm_provider!r} (use 'mock', 'gemini' or 'anthropic').")
