# Multi-Agent Communication Pipeline with Three-Layer Verification

A learning project: specialised agents research, write, verify and approve
personalised email or chat messages. Every hand-off is structured JSON, and every
step is traced to a dashboard. Nothing is sent without explicit human authorisation.

```
           ┌─ Layer 1 ──────────┐   ┌─ Layer 2 ──┐   ┌─ Layer 3 ─────────────────────┐
request →  research  →  writer   →   rule check   →   fact check  →  quality judge   →  APPROVED
           (search +    (draft +     (code, no AI)    (claim vs.     (scores + guard)    REJECTED
            filter)      citations)                    its source)                       NEEDS_REVISION
                          ↑              │ FAIL            │ FAIL          │ NEEDS_REVISION
                          └──────────────┴─────────────────┴───────────────┘
                               feedback to the writer, at most MAX_REVISIONS times
                                                                   ↓ APPROVED only
                                                    human "Authorise send" → email
```

## Use case

AI can write a personalised message in seconds, but on its own it gets names wrong,
invents facts and figures, and ignores what the channel needs. This project puts checks
around the writing, so a message goes out only once it is right **and** a person has
approved it.

**Example.** A tutoring company wants to introduce its service to the head of operations
at a learning company. In the Assistant you write one line, in English or Hinglish:

> Write an email to Priya Sharma (priya@example.com) at Northwind Learning introducing our
> tutor-matching service. I'm Alex from Brightpath Tutors.

1. The assistant fills in the request, asks for anything missing, and shows you a card
   to check before anything runs.
2. **Research** looks up the recipient and keeps only facts it can tie to a source.
3. **Writer** drafts a personal email that cites those sources.
4. **Rule check** (no AI) confirms the names, email address, length, and that there are
   no placeholders and no unsourced claims, links or numbers.
5. **Fact check** compares every claim with the text of the source it cites, and flags
   anything said about the recipient that no source backs.
6. **Quality review** scores relevance, personal touch, clarity and channel fit, then
   approves the draft, sends it back for a rewrite, or rejects it.
7. You read what was checked and what will be sent, optionally send a test to your own
   inbox, then press **Send email**. It goes from your Gmail account.

**Who it suits**
- Sales and partnership outreach that has to be personal, not a mass template.
- Customer support and operations messages: reschedules, reminders, follow-ups.
- Schools, tutoring and service businesses that send the same kinds of messages often.
- Anyone who wants AI-written messages with an audit trail and a human sign-off.

**What you get beyond a chatbot**
- **Verification in three layers:** grounded research, fixed rules, then a fact check and
  an AI review.
- **Traceability:** every agent's input, output, timing, tokens and cost is logged, and
  the dashboard shows why each message was approved or stopped.
- **Human control:** nothing is sent automatically; sending needs a named approver.
- **Learning value:** a compact, working example of a multi-agent system: structured
  JSON contracts, a LangGraph workflow, a revision loop, FastAPI and human-in-the-loop
  safety.

## Using it in practice, from one person to a team

### Day to day (what works today)

1. **Start the app** (see *Run it* / *Running in WSL*) and open the **Assistant**.
2. **Ask in one line**, or pick a template (introduce a service, meeting follow-up,
   reschedule, payment reminder, event invite, thank you) and fill in the `[brackets]`.
   The assistant remembers your name after the first confirmed request.
3. **Check the request card.** Fix anything by typing, e.g. "tone formal karo" or "add
   that we offer a free trial session"; the card updates. Then press **Run the agents**.
4. **Watch Live flow** (about 1½–3½ minutes per message with Gemini today, most of it the
   writer). You can keep asking questions meanwhile: "What's happening now?"
5. **Read the result card:** each check with a tick or cross, the quality scores, and the
   exact text that will be sent.
6. **Send a test to yourself** to see it in a real inbox, then press **Send email**.
   Messages that need review or were rejected show why; fix the request and run again.
7. **Review the week** in **Overview** (approval rate, time, cost, top stop reasons) and
   use **Export to spreadsheet** for reporting. Delete test runs as you go.

Measured cost so far: roughly **$0.004–$0.014 per message** with the Gemini models in
`.env`, so a hundred personalised emails cost about a dollar.

### Growing it: what to change at each stage

| Stage | Volume | What to add | Where in the code |
|---|---|---|---|
| **1. Just you** (today) | a few to ~50 messages a day | Real web research: `SEARCH_PROVIDER=gemini` (turn on billing for the Gemini key; 5,000 searches a month free). Your own templates in `TEMPLATES` (dashboard). | `app/search.py`, `app/static/dashboard.html` |
| **2. Small team** | ~50–300 a day | A login for the dashboard and a named approver per user; a shared sending address (Google Workspace); move off Gemini's free tier so customer data isn't used for training. | `app/api.py` (auth middleware), `.env` |
| **3. Campaigns** | hundreds a day | **Bulk mode:** upload a CSV of recipients, run each row through the pipeline, approve in a review queue (approve many at once only after reading a sample). Add an unsubscribe line and respect opt-outs. | new endpoint next to `POST /api/runs`; `app/mailer.py` |
| **4. Production** | thousands a day | PostgreSQL instead of SQLite; a job queue (Redis + RQ/Celery) instead of FastAPI background tasks; a transactional email service with SPF/DKIM/DMARC on your domain; WhatsApp Business API as a channel; alerts when the error or rejection rate jumps. | `app/store.py`, `app/pipeline.py`, `app/channels.py` |

**Limits to plan around**
- **Gmail sending caps:** a personal Gmail account allows roughly 500 recipients a day
  and Google Workspace roughly 2,000. Past that, use a dedicated email service.
- **Model rate limits:** the free tier throttles bursts. The fallback models help, but
  bulk runs need a paid tier and a queue that limits how many runs execute at once.
- **Deliverability:** many near-identical emails from a new address land in spam.
  Personalisation helps; warming up a domain and authenticating it matter more.
- **Consent and privacy:** email only people who expect to hear from you, include a way
  to opt out, and don't send personal data to a model tier that trains on it.

### Keeping quality up as volume grows

- **Watch the stop reasons** in Overview. If one rule keeps failing (for example
  `UNSUPPORTED_CLAIM`), improve the writer prompt in `app/agents/research.py`, not the rule.
- **Keep a test set:** save 20–30 real requests (with made-up recipients) in `examples/`
  and rerun them after every prompt or model change. Compare approval rate, rewrites and cost.
- **Sample approved messages** every week and read them yourself. The checks catch errors;
  only you can judge whether the message is something you'd be proud to send.

## Multi-agent hallucination, and how this project contains it

**The problem.** A single model can hallucinate: state something false with confidence.
In a chain of agents it gets worse, because each agent treats the previous agent's output
as fact:

- **Propagation:** the researcher misreads a source → the writer builds a paragraph on it →
  the reviewer, seeing a fluent paragraph, approves it. One error becomes three agents'
  "agreement".
- **Fabricated grounding:** models invent citations, URLs and statistics that look real.
- **The judge hallucinates too:** an LLM reviewer can miss a false claim, or approve a
  message while its own scores say it is weak.
- **Feedback loops:** rewrites can introduce new invented details while fixing old ones.

**The rule this project follows:** *no agent is trusted on its word.* Every hand-off is a
typed JSON contract, and the important checks are code, not another model's opinion.

| Risk | Guard in this project | Where |
|---|---|---|
| Researcher invents a fact | Findings must cite the ids (S1, S2…) of results the search really returned; findings citing unknown ids are dropped before the writer sees them. | `app/agents/research.py` |
| Writer states an unsupported fact | Every factual claim must be listed with its source ids; a claim with no source, or a source that doesn't exist, fails `UNSUPPORTED_CLAIM`. | `app/agents/validator.py` |
| Invented link | Any URL in the message must be one of the research sources (`UNSOURCED_URL`). | `app/agents/validator.py` |
| Invented number | Percentages, money and 3+ digit numbers must appear in the search snippets or your request (`UNVERIFIED_FIGURE`). | `app/agents/validator.py` |
| Wrong person or placeholder | The greeting must use the recipient's name, the signature the sender's; `[Name]`-style placeholders fail. | `app/agents/validator.py` |
| Claim cites a real source that doesn't say it | **Fact checker**: a cheap model compares each claim with the text of the sources it cites. "Not supported" sends the draft back to the writer (`UNSUPPORTED_BY_SOURCE`); "unclear" or a skipped claim is a warning, never a pass. | `app/agents/factcheck.py` |
| Fact written into the body but not listed as a claim | The fact checker also reads the whole message and fails statements about the recipient, their organisation or third parties that no source or the request backs (`UNLISTED_CLAIM`). | `app/agents/factcheck.py` |
| Judge approves a weak message | A deterministic guard turns any APPROVED with a score below 3 into NEEDS_REVISION. The judge only runs after the rules and the fact check pass, so it can't wave through either. | `app/agents/quality.py`, `app/pipeline.py` |
| Rewrite loops forever or drifts | Each rewrite is re-checked from scratch; after `MAX_REVISIONS` the run stops as REJECTED or NEEDS_REVISION. | `app/pipeline.py` |
| Assistant invents what happened | Run status, stats and history are read from the trace database; the chat model only classifies your message. | `app/assistant.py` |
| Anything slips through | A person reads the exact text and approves it by name; every step's input and output is stored for audit. | `app/api.py`, `app/store.py` |

**What it does not catch yet, so you know where to look:**
- **The fact checker is a model too.** It can misjudge a paraphrase. Its policy is strict
  (only "supported" passes cleanly, and code, not the model, makes the final decision),
  and every verdict and reason is shown on the run page, so you can audit it.
- **Wrong but sourced.** If a web page is wrong, the message repeats it with a valid
  citation. Real search (`SEARCH_PROVIDER=gemini`) plus reading the sources panel helps.
- **Statements about your own company** are deliberately not fact-checked: you are the
  source for those, so check them when you read the draft.
- **Search snippets are Gemini's sentences.** With Gemini search, each source's text is
  the sentence Gemini wrote and Google's grounding data tied to that page, not text copied
  from the page. Open the source link for anything important.
- **Mock search.** With `SEARCH_PROVIDER=mock`, research uses invented sample snippets.
  Fine for learning, but never send a mock-researched message to a real person. Offline, the mock fact checker uses word overlap
  instead of a model.

The tests in `tests/test_pipeline.py` simulate a claim citing a source that doesn't exist,
and a claim that cites a real source but changes what it says. They check that each is
caught by the right layer, rewritten and recovered, and that a writer who keeps
hallucinating is rejected before the quality judge ever sees the message.

## Run it

Everything works offline by default (mock LLM + mock search), so you can explore the
whole flow without keys or cost.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m app.cli examples\email_outreach.json
.venv\Scripts\python -m uvicorn app.api:app --reload
```

Then open http://127.0.0.1:8000. Start in **Assistant**: write what you want in one line (or pick a template), check the card it shows, press **Run the agents**, and watch each agent in **Live flow**.

To use **Gemini**, copy `.env.example` to `.env`, set `GEMINI_API_KEY` to your key from
Google AI Studio, and keep `LLM_PROVIDER=gemini`. The writer uses `gemini-3.8-flash`, the
judge the cheaper `gemini-3.5-flash-lite` (both on Gemini's free tier); override with
`WRITER_MODEL` / `JUDGE_MODEL`. If a model is overloaded (503) or rate limited (429), the
request is retried once and then moves to the next model in `GEMINI_FALLBACK_MODELS`; the
trace records which model answered. Gemini works on Windows and in WSL. Claude is also
supported (`LLM_PROVIDER=anthropic`).

### Real web research (Google, through Gemini)

Set `SEARCH_PROVIDER=gemini`. The research agent then asks Gemini to search Google for
each query. Google's grounding data says which web page backs each sentence; every page
becomes a source (S1, S2…) with its real address and the sentences it backs, so the
citation rules and the fact checker work as before.

- **Needs billing on the Gemini key's Google project.** Google Search is not included in
  the free tier; a free key gets "429 quota exceeded". Turn on billing in Google AI Studio.
- **Cost (Dec 2026):** 5,000 searches a month free across Gemini 3+ models, then about
  $14 per 1,000, with a default cap of 1,500 a day. A run makes about 2–6 searches. The
  Overview page adds $0.014 per search; set `SEARCH_COST_USD=0` while you're in the
  free 5,000.
- **If search fails** (no billing, quota used up, outage), the run continues with no
  research: the message is less personal but contains no invented facts, and the
  research step says why.
- The old `SEARCH_PROVIDER=google` (Programmable Search JSON API) still works for
  existing keys, but Google closed it to new customers and shuts it down on 1 January 2027.

## Project layout

| Path | Role |
|---|---|
| `app/models.py` | The JSON contracts between agents (Pydantic). `GET /api/schemas` shows them as JSON Schema. |
| `app/channels.py` | Per-channel rules (length, subject, links). Add WhatsApp etc. here. |
| `app/agents/research.py` | **Layer 1.** Deterministic query planning → search → LLM keeps relevant facts with source ids → LLM writes the draft and lists every factual claim with its sources. |
| `app/agents/validator.py` | **Layer 2.** Pure Python, no LLM. Schema, required fields, email syntax, names, length, placeholders, URLs must be research sources, claims must cite retrieved sources, figures must appear in the evidence. |
| `app/agents/quality.py` | **Layer 3.** Cheap LLM scores relevance, personalisation, clarity, channel fit and decides. A deterministic guard overrides any APPROVED with a score below 3. |
| `app/pipeline.py` | The graph, revision loop, and per-step tracing. |
| `app/graph.py` | Compiles the graph with LangGraph if it can be imported, otherwise runs it on a ~40-line built-in runner with the same semantics. |
| `app/llm.py` | Model-independent provider interface: `MockLLM`, `GeminiLLM` (JSON response schema), `AnthropicLLM` (structured outputs). Add a vendor by implementing `structured()`. |
| `app/search.py` | `MockSearch`, `GoogleSearch`. |
| `app/store.py` | SQLite records of runs and agent steps (tokens, cost, timing, full JSON output). |
| `app/api.py` | FastAPI: start runs, list/inspect, stats, schemas, send authorisation. |
| `app/static/dashboard.html` | The web app (no build step): chat assistant with live flow, runs, overview, how it works. |
| `app/mailer.py` | Real email over SMTP (Gmail), used only by the authorise-send step. Off unless `SMTP_USER` and `SMTP_PASSWORD` are set. |
| `app/agents/factcheck.py` | Layer 3 fact check: compares each claim with its cited source and finds unlisted factual statements; code makes the pass/fail decision. |
| `app/assistant.py` | Chat assistant: one small LLM call turns a message into an intent; answers come from the trace store. It fills in a request, shows it for you to confirm, and never sends anything. |

## Design choices worth studying

- **Loose LLM schemas, strict deterministic checks.** The LLM only has to return the
  right shape; correctness rules live in Layer 2, where they are free, instant and testable.
- **Hallucination guards that do not need an LLM.** Facts are tied to search-result ids at
  research time; findings citing unknown ids are dropped; claims, URLs and figures in the
  draft must trace back to retrieved sources.
- **Feedback loop with a budget.** Validator errors and judge instructions go back to the
  writer verbatim. After `MAX_REVISIONS` the run stops as REJECTED (structural) or
  NEEDS_REVISION (quality, for a human to look at).
- **LLM decisions are bounded by code.** The judge cannot approve what it scored poorly.
- **Cost awareness.** Query planning and validation make no LLM calls; the judge runs on
  the cheapest model; each step logs tokens and estimated cost (`app/config.py` → `PRICING`).
- **Send gate.** Only APPROVED runs can be authorised, it needs `confirm: true` plus the
  approver's name. Email runs are then sent over SMTP (Gmail App Password in `.env`); without
  SMTP settings, and for chat runs, the message is only saved to `data/outbox/`. A copy of every
  authorised message is kept there either way, and a failed send can be retried.

## Where to take it next

- A chat sender (WhatsApp / Slack webhook) next to the SMTP email sender in `app/mailer.py`.
- PostgreSQL instead of SQLite (the SQL is portable), and a Redis/RQ or Celery queue instead
  of FastAPI background tasks when runs need to scale out.
- An eval set: a folder of requirements with expected decisions, scored on every change.
- A React dashboard, if you want to learn that stack; the API already serves all the data.
- Server-side refusal fallbacks and prompt caching on the Claude calls once volume grows.

## Running in WSL (needed on this machine for LangGraph and Claude)

Windows Application Control on this machine blocks the compiled DLLs used by `langgraph`
(`uuid_utils`) and `anthropic` (`jiter`). On Windows the project falls back to the built-in
graph runner and the mock LLM; in WSL both libraries work. The venv lives at
`~/.venvs/multi_agent` inside Ubuntu, and WSL runs use their own `data/pipeline_wsl.db`.

```powershell
wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_setup.sh
```

```powershell
wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_run.sh python -m pytest -p no:cacheprovider
```

```powershell
wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_run.sh python -m app.cli examples/email_outreach.json
```

```powershell
wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_run.sh uvicorn app.api:app --host 127.0.0.1 --port 8001
```

Dashboard: http://localhost:8001. Gemini mode works here as well as on Windows; only
Claude mode needs WSL on this machine.
