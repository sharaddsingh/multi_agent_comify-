"""Runtime configuration, read from environment variables (or a .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Tiny .env loader so the project has no extra dependency for it."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# USD per 1M tokens (input, output). Used for the dashboard's cost estimates.
PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # Gemini standard paid-tier text prices (prompts <= 200k), checked Dec 2026.
    # Flash 3.8 is $0.75/$3.75 until 2026-12-31, then $1.50/$7.50. Free-tier use costs $0.
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-helium": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "mock": (0.0, 0.0),
}

# Default models per provider: a capable writer and a cheap, fast judge.
DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "gemini": ("gemini-3.8-flash", "gemini-3.5-flash-lite"),
    "anthropic": ("claude-opus-5-5", "claude-haiku-5-5"),
    "mock": ("mock", "mock"),
}

# The understanding agent reads every user message, so it gets the strongest models, best first.
# Models your key can't use (Carbon and Neon need billing) are skipped automatically.
SUPER_MODELS: dict[str, list[str]] = {
    "gemini": ["gemini-4-carbon", "gemini-4-neon", "gemini-helium", "gemini-4-hydrogen"],
    "anthropic": ["claude-opus-5-5"],
    "mock": ["mock"],
}

# Context windows in tokens. The understanding agent never fills more than CONTEXT_SHARE of the smallest
# window among the models it may use; the oldest messages are left out first.
CONTEXT_WINDOW: dict[str, int] = {"gemini": 1_048_576, "anthropic": 200_000}
CONTEXT_SHARE = 0.5


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICING.get(model, (0.0, 0.0))
    return round((input_tokens * inp + output_tokens * out) / 1_000_000, 6)


@dataclass
class Settings:
    # "mock" runs fully offline; "gemini" calls Google Gemini; "anthropic" calls Claude.
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    # Layer 1 (research + writing) uses a capable model; empty = provider default.
    writer_model: str = field(default_factory=lambda: os.getenv("WRITER_MODEL", ""))
    # Layer 3 (quality gate) uses a lightweight, cheap model; empty = provider default.
    judge_model: str = field(default_factory=lambda: os.getenv("JUDGE_MODEL", ""))
    # Understanding agent (reads every chat message). Comma-separated, best first; empty = strongest available.
    super_models: list[str] = field(default_factory=lambda: [m.strip() for m in os.getenv("SUPER_MODEL", "").split(",") if m.strip()])
    # "development" shows the agent-trace button in the chat; anything else hides it.
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "production").strip().lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    # Tried in order when a Gemini model is overloaded (503) or rate limited (429).
    gemini_fallback_models: list[str] = field(default_factory=lambda: [
        m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()
    ])
    # "mock" or "google" (Google Programmable Search JSON API).
    search_provider: str = field(default_factory=lambda: os.getenv("SEARCH_PROVIDER", "mock"))
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    google_cse_id: str = field(default_factory=lambda: os.getenv("GOOGLE_CSE_ID", ""))
    # Gemini Google Search grounding: 5,000 free searches a month, then about $14 per 1,000 (Dec 2026).
    # Set to 0 while you stay inside the free allowance.
    # Tavily search API key (tavily.com; free plan: 1,000 searches a month, no card).
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))
    # Optional password for the dashboard and API (browser login box, any username). Empty = no login.
    dashboard_password: str = field(default_factory=lambda: os.getenv("DASHBOARD_PASSWORD", ""))
    search_cost_usd: float = field(default_factory=lambda: float(os.getenv("SEARCH_COST_USD", "0.014")))
    max_search_results: int = field(default_factory=lambda: int(os.getenv("MAX_SEARCH_RESULTS", "5")))
    # How many times a draft may be sent back to the writer before giving up.
    max_revisions: int = field(default_factory=lambda: int(os.getenv("MAX_REVISIONS", "2")))
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", str(ROOT / "data" / "pipeline.db")))
    outbox_dir: str = field(default_factory=lambda: os.getenv("OUTBOX_DIR", str(ROOT / "data" / "outbox")))
    # Real email sending (off unless SMTP_USER and SMTP_PASSWORD are set). Gmail needs an App Password.
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST", "smtp.gmail.com"))
    smtp_port: int = field(default_factory=lambda: int(os.getenv("SMTP_PORT", "587")))
    smtp_user: str = field(default_factory=lambda: os.getenv("SMTP_USER", "").strip())
    smtp_password: str = field(default_factory=lambda: os.getenv("SMTP_PASSWORD", "").replace(" ", ""))
    smtp_from: str = field(default_factory=lambda: os.getenv("SMTP_FROM", "").strip())  # defaults to SMTP_USER

    def __post_init__(self) -> None:
        writer, judge = DEFAULT_MODELS.get(self.llm_provider, ("", ""))
        self.writer_model = self.writer_model or writer
        self.judge_model = self.judge_model or judge
        self.super_models = self.super_models or list(SUPER_MODELS.get(self.llm_provider, [self.writer_model]))
        if self.llm_provider == "gemini":  # last resort: the general fallback list
            self.super_models += [m for m in self.gemini_fallback_models if m not in self.super_models]
        self.context_window = CONTEXT_WINDOW.get(self.llm_provider, 128_000)


def get_settings() -> Settings:
    return Settings()
