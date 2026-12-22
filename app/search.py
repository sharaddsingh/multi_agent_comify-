"""Pluggable web search used by the research agent."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Protocol
from urllib.parse import urlparse

import httpx

from .config import Settings
from .models import Requirement, SearchResult
from .nlp import injection_flags


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[dict]: ...


class GoogleSearch:
    """Google Programmable Search Engine JSON API (needs GOOGLE_API_KEY + GOOGLE_CSE_ID)."""

    name = "google"
    URL = "https://www.googleapis.com/customsearch/v1"

    def __init__(self, api_key: str, cse_id: str) -> None:
        if not api_key or not cse_id:
            raise ValueError("SEARCH_PROVIDER=google needs GOOGLE_API_KEY and GOOGLE_CSE_ID.")
        self.api_key, self.cse_id = api_key, cse_id

    def search(self, query: str, limit: int) -> list[dict]:
        resp = httpx.get(
            self.URL,
            params={"key": self.api_key, "cx": self.cse_id, "q": query, "num": min(limit, 10)},
            timeout=15,
        )
        resp.raise_for_status()
        return [
            {"title": i.get("title", ""), "url": i.get("link", ""), "snippet": i.get("snippet", "")}
            for i in resp.json().get("items", [])
        ]


class GeminiSearch:
    """Real Google results through Gemini's "Grounding with Google Search" (same GEMINI_API_KEY).

    For each query Gemini searches Google and writes short factual sentences; the grounding
    metadata says which web page backs each sentence. Every page becomes one source whose
    snippet is the sentences it backs, so the citation and fact checks work exactly as with
    any other search provider. Sentences that no page backs are dropped.
    """

    name = "gemini"
    PROMPT = ("Search the web and report what the results say about: {query}\n\n"
              "Write 4-8 short, separate factual sentences, one fact each, using names, dates and figures exactly "
              "as the sources state them. Prefer the most recent information. Do not add anything from memory, "
              "opinions or advice. If nothing relevant is found, say so in one sentence.")

    def __init__(self, llm, model: str, cost_per_search: float = 0.0) -> None:
        if not hasattr(llm, "grounded"):
            raise ValueError("SEARCH_PROVIDER=gemini needs LLM_PROVIDER=gemini and GEMINI_API_KEY.")
        self.llm, self.model, self.cost_per_search = llm, model, cost_per_search
        self.status = "unknown"  # "ok" or "unavailable" after the latest search, shown in the sidebar

    def search_with_usage(self, query: str, limit: int):
        try:
            response, usage = self.llm.grounded(model=self.model, prompt=self.PROMPT.format(query=query))
        except Exception:
            self.status = "unavailable"
            raise
        self.status = "ok"
        cand = response.candidates[0] if response.candidates else None
        gm = getattr(cand, "grounding_metadata", None)
        chunks = list(getattr(gm, "grounding_chunks", None) or [])
        backed: dict[int, list[str]] = {}
        for sup in getattr(gm, "grounding_supports", None) or []:
            text = (sup.segment.text or "").strip() if sup.segment else ""
            for i in sup.grounding_chunk_indices or []:
                if text and text not in backed.setdefault(i, []):
                    backed[i].append(text)
        pages = [(chunks[i].web, backed[i]) for i in sorted(backed) if i < len(chunks) and getattr(chunks[i], "web", None)]
        urls = _resolve_all([w.uri for w, _ in pages[:limit]])
        items = [{"title": w.title or urlparse(u).netloc, "url": u, "snippet": " ".join(texts)[:800]}
                 for (w, texts), u in zip(pages[:limit], urls)]
        searches = len(getattr(gm, "web_search_queries", None) or []) or (1 if chunks else 0)
        usage.extra_cost_usd = round(searches * self.cost_per_search, 6)
        return items, usage

    def search(self, query: str, limit: int) -> list[dict]:
        return self.search_with_usage(query, limit)[0]


def _resolve(url: str) -> str:
    """Grounding links are short-lived Google redirects; store the real page address instead."""
    if "grounding-api-redirect" not in url:
        return url
    try:
        r = httpx.get(url, follow_redirects=False, timeout=5)
        return r.headers.get("location") or url
    except httpx.HTTPError:
        return url


def _resolve_all(urls: list[str]) -> list[str]:
    if not urls:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(urls))) as pool:
        return list(pool.map(_resolve, urls))


class TavilySearch:
    """Tavily web search.

    With TAVILY_API_KEY it uses your account (free plan: 1,000 searches a month). Without a
    key it uses Tavily's keyless mode: no account or card, but with lower, unpublished rate
    limits. Each result's snippet is text taken from the web page itself, which is what the
    citation and fact checks compare claims against.
    """

    name = "tavily"
    URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str = "") -> None:
        self.api_key = api_key
        self.status = "unknown"

    def _headers(self) -> dict:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {"X-Tavily-Access-Mode": "keyless"}

    def search(self, query: str, limit: int) -> list[dict]:
        try:
            resp = httpx.post(
                self.URL,
                headers=self._headers(),
                json={"query": query, "max_results": min(limit, 10), "search_depth": "basic",
                      "include_answer": False, "include_raw_content": False},
                timeout=20,
            )
            if resp.status_code in (401, 403):
                raise RuntimeError(f"Tavily rejected the API key ({resp.status_code}); check TAVILY_API_KEY.")
            if resp.status_code in (429, 432, 433):
                raise RuntimeError(f"Tavily search limit reached ({resp.status_code}); the free plan allows 1,000 a month.")
            resp.raise_for_status()
        except Exception:
            self.status = "unavailable"
            raise
        self.status = "ok"
        return [
            {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": _clean_page_text(r.get("content") or "")}
            for r in resp.json().get("results", [])
            if r.get("url") and _clean_page_text(r.get("content") or "")
        ]


def _clean_page_text(text: str, limit: int = 800) -> str:
    """Page extracts come as rough markdown; keep the words, drop headings marks and boilerplate."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # [link](url) -> link
    text = re.sub(r"(?i)\bskip to (main )?content\b", " ", text)
    text = re.sub(r"[#*_>|`]+", " ", text)
    return " ".join(text.split())[:limit]


class NoSearch:
    """Research turned off: messages are written from the request alone, with no web facts."""

    name = "none"

    def search(self, query: str, limit: int) -> list[dict]:
        return []


class MockSearch:
    """Offline search that returns clearly fake, example.com results for the recipient's organisation."""

    name = "mock"

    def search(self, query: str, limit: int) -> list[dict]:
        topic = query.split(" news")[0].strip() or "the organisation"
        slug = "".join(c for c in topic.lower() if c.isalnum()) or "org"
        canned = [
            (f"{topic} expands its customer support team", f"{topic} is expanding its customer support team to cover new regions"),
            (f"{topic} launches online learning programme", f"{topic} recently launched an online learning programme for working professionals"),
            (f"{topic} focuses on automation in operations", f"{topic} has said that automating routine operations is a priority this year"),
        ]
        return [
            {"title": t, "url": f"https://www.example.com/{slug}/article-{i + 1}", "snippet": s + "."}
            for i, (t, s) in enumerate(canned[:limit])
        ]


def make_search(settings: Settings, llm=None) -> SearchProvider:
    if settings.search_provider == "gemini":
        return GeminiSearch(llm, settings.judge_model, settings.search_cost_usd)
    if settings.search_provider == "google":
        return GoogleSearch(settings.google_api_key, settings.google_cse_id)
    if settings.search_provider == "mock":
        return MockSearch()
    if settings.search_provider == "none":
        return NoSearch()
    if settings.search_provider == "tavily":
        return TavilySearch(settings.tavily_api_key)
    raise ValueError(f"Unknown SEARCH_PROVIDER {settings.search_provider!r} (use 'mock', 'none', 'tavily', 'gemini' or 'google').")


def build_queries(req: Requirement) -> list[str]:
    """Deterministic query planning: no LLM call needed for this step."""
    queries: list[str] = []
    if req.recipient_org:
        queries.append(f"{req.recipient_org} news")
        if req.recipient_role:
            queries.append(f"{req.recipient_org} {req.recipient_role} {req.recipient_name}")
    queries.extend(req.research_topics)
    return queries[:4]


def run_searches(provider: SearchProvider, queries: list[str], limit: int,
                 usages: Optional[list] = None) -> list[SearchResult]:
    """Run queries, de-duplicate by URL and give each result a stable id (S1, S2...).

    Providers that call a model to search (Gemini) also report usage; it is appended to `usages`.
    """
    seen: set[str] = set()
    results: list[SearchResult] = []
    for q in queries:
        if hasattr(provider, "search_with_usage"):
            items, usage = provider.search_with_usage(q, limit)
            if usages is not None:
                usages.append(usage)
        else:
            items = provider.search(q, limit)
        for item in items:
            url = item.get("url", "")
            if not url or url in seen:
                continue
            if injection_flags(f"{item.get('title', '')}\n{item.get('snippet', '')}"):
                continue  # a web page that tries to instruct the agents is not a source
            seen.add(url)
            results.append(SearchResult(id=f"S{len(results) + 1}", **item))
            if len(results) >= limit * 2:
                return results
    return results
