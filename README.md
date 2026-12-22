# AI Business Head — Founder Copilot

This app started as a **Multi-Agent Communication Pipeline with Three-Layer Verification** and now also acts as a founder's copilot. The original message pipeline is unchanged: agents still **research, write, check and approve** personalised emails and chat messages. Each agent hands structured JSON to the next. Code checks every
draft, and so does a fact checker. Every step is recorded in a dashboard, and **nothing
is sent until a person approves it**.

It's a learning project, and it also works: it runs on Google Gemini, sends from your
Gmail account, and you drive it from a chat-style web app.

```
you → understanding agent ─┬→ research agent (web search, answers only with sources)
      (any language, typos) ├→ email check agent (is this address right or wrong?)
                            └→ message request → you confirm the card
                                                      ↓
         research → writer → ┌ rule check     (code, no AI)          ┐ at the    → APPROVED
                      ↑      ├ fact check     (each claim vs source) ┤ same        NEEDS_REVISION
                      │      └ quality review (scores + code guard)  ┘ time        REJECTED
                      └── one list of fixes, up to MAX_REVISIONS times
                                                      ↓ approved only
                                        a person approves → email is sent
```

**Contents:** [What it's for](#what-its-for) · [Quick start](#quick-start) ·
[Connect Gemini and Gmail](#connect-gemini-and-gmail) · [Daily use](#daily-use) ·
[How the checks work](#how-the-checks-work) · [Hallucination](#multi-agent-hallucination) ·
[Limitations](#known-limitations) · [Testing](#testing-and-evaluation) ·
[Put it online](#put-it-online-render) · [Scaling up](#scaling-up) ·
[Project layout](#project-layout) · [WSL](#running-in-wsl)

---

## What it's for

AI writes a personal message in seconds, but left alone it gets names wrong, invents
facts and numbers, and ignores the channel's style. This project wraps the writing in
checks, so a message goes out only when it is correct **and** a person has signed it off.

**Example.** You type one line in the Assistant (English or Hinglish):

> Write an email to Priya Sharma (priya@example.com) at Northwind Learning introducing our
> tutor-matching service. I'm Alex from Brightpath Tutors.

1. The assistant fills in a request card, asks for anything missing, and waits for you to confirm.
2. **Research** looks up Northwind and keeps only facts tied to a source (S1, S2…).
3. **Writer** drafts the email and lists every fact it used, with its source.
4. **Rule check** (plain code) verifies names, email address, length, placeholders, links and numbers.
5. **Fact check** confirms each fact really says what its source says.
6. **Quality review** scores relevance, personal touch, clarity and fit, then approves,
   asks for a rewrite, or rejects.
7. You read the result card, send a test to yourself if you like, and press **Send email**.

**Good for:** personal sales or partnership outreach, support and operations messages
(reschedules, reminders, follow-ups), schools and service businesses, and anyone who
wants AI-written messages with an audit trail and a human sign-off.

---

## AI Business Head

The chat is the main entry point. Ask in English, Hindi or Hinglish. The understanding agent picks a department: customer support, templates, marketing, inbox, operations, analytics, knowledge or the testing playground. Existing message requests still go through research, writing and the three checks.

The Business Head runs a LangGraph workflow: understand, classify, retrieve company context, plan, execute specialists, then rule check, fact check and quality review. Support drafts cover refund acknowledgement, approval, rejection, confirmation, delay, status, complaints, apologies, payment failures, orders, follow-ups, feedback, escalation and retention. A refund email never issues a refund.

Templates can be created, edited, searched, duplicated, filled, compared across versions and saved from a draft. Marketing can research, outline an audience, write a labelled strategy, draft content, build campaigns, import CSV recipients, create welcome/nurture sequences with A/B subjects, and hold a review queue. Nothing is marked published unless a connected platform confirms it.

Inbox reading uses the Gmail API when `GMAIL_CLIENT_ID`, `GMAIL_CLIENT_SECRET` and `GMAIL_REFRESH_TOKEN` are set. SMTP still only sends approved mail. If Gmail API credentials are missing, sync reports that it is unavailable and imports nothing.

Operations can save SOPs, checklists, meeting summaries, tasks, vendor drafts and escalation notes. The playground stores scenario reports and can rerun failed or regression tests. Analytics uses stored records only. Open rates, revenue and ROI stay unavailable until those sources are connected.

Optional setup:

| Setting | What it does |
|---|---|
| `GMAIL_CLIENT_ID` / `GMAIL_CLIENT_SECRET` / `GMAIL_REFRESH_TOKEN` | Authorised Gmail API inbox access. Without them, inbox sync reports that it is unavailable. |
| `WHATSAPP_TOKEN` / `WHATSAPP_PHONE_ID` | WhatsApp Business sending after approval. Unconfigured WhatsApp stays unavailable. |
| `SLACK_BOT_TOKEN` | Slack posts after approval. Unconfigured Slack stays unavailable. |
| `GOOGLE_SHEETS_ID` / `GOOGLE_SHEETS_TOKEN` | Live sheet reads. CSV upload works without Sheets. |
| `GOOGLE_CALENDAR_ID` / `GOOGLE_CALENDAR_TOKEN` | Calendar events. Unconfigured calendar stays unavailable. |
| `PAYMENT_PROVIDER` / `PAYMENT_API_KEY` | Verified refund execution after policy checks and named approval. Without them, refunds are refused. |
| `COPILOT_ROLE` | `founder`, `approver`, `editor` or `viewer`. Default is founder. |
| `DATABASE_URL` | Optional PostgreSQL URL. Local development keeps SQLite. |

## Quick start

Works offline with no keys or cost (mock AI + sample research):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000, go to **Assistant**, write a request (or pick a template),
check the card and press **Run the agents**. You can watch each agent in **Live flow**.

To run one request from the terminal instead:

```powershell
.venv\Scripts\python -m app.cli examples\email_outreach.json
```

---

## Connect Gemini and Gmail

Copy `.env.example` to `.env` and fill in what you need. `.env` is git-ignored; never commit it.

| Setting | What it does |
|---|---|
| `LLM_PROVIDER` | `mock` (offline), `gemini` or `anthropic` (Claude). |
| `GEMINI_API_KEY` | Your key from Google AI Studio. |
| `WRITER_MODEL` / `JUDGE_MODEL` | Optional. Defaults: writer `gemini-3.8-flash`, checker/judge `gemini-3.5-flash-lite`. |
| `SUPER_MODEL` | Optional. Models for the understanding agent, best first (default: the strongest your key can use). |
| `APP_ENV` | `development` shows the AI button with the agent calls. Default `production`. |
| `GEMINI_FALLBACK_MODELS` | Models to try, in order, when one is overloaded or rate-limited. |
| `SEARCH_PROVIDER` | Where research comes from (see below). |
| `TAVILY_API_KEY` | Optional key from tavily.com for `SEARCH_PROVIDER=tavily`. Without it, keyless mode is used. |
| `SMTP_USER` / `SMTP_PASSWORD` | Gmail address and an **App Password**. When set, approved emails are really sent. |
| `DASHBOARD_PASSWORD` | Optional. The browser asks for it before showing the app or API (any username). Without it, an online deployment runs as a public demo (email off, runs capped). |
| `MAX_REVISIONS` | How many rewrites a draft gets before the run stops (default 2). |
| `SEARCH_COST_USD` | Cost per Google search for the cost estimate (default 0.014; set 0 while you're inside the free allowance). |
| `DB_PATH` / `OUTBOX_DIR` | Where runs and the outbox copies are stored (default `data/`). |

**Research options (`SEARCH_PROVIDER`)**

| Value | What happens | Can the message be sent? |
|---|---|---|
| `mock` | Invented sample snippets, for learning offline. | **No.** The send step refuses messages built on sample facts. |
| `none` | No research. The message is written from your request alone. | Yes. |
| `tavily` | **Real web search, free.** Sources are text taken from each web page, with its address. **Works with no key**: Tavily's keyless mode needs no account or card, with lower rate limits. With an optional `TAVILY_API_KEY` you get 1,000 searches a month on your account. A run uses about 2. | Yes. **Recommended free option.** If searches are refused or run out, research is skipped and the run continues. |
| `gemini` | Real Google results through Gemini, using the same key. Each web page becomes a source with its real address. | Yes. **Needs billing on the key's Google project.** 5,000 searches a month are free, then about $14 per 1,000 (Dec 2026). Without billing, research is skipped and the run continues. |
| `google` | Old Programmable Search API. Existing keys only; Google shuts it down on 1 January 2027. | Yes. |

**Gmail setup:** turn on 2-Step Verification for your Google account, create an App
Password (Google Account → Security → App passwords), put both lines in `.env`, and
restart. The sidebar will say "Email sending is on".

**Privacy:** on Gemini's free tier, Google may use your prompts to improve its products.
Use a paid tier before putting real customer data through it.

---

## Daily use

1. **Ask** in one line, or pick a template (introduce a service, meeting follow-up,
   reschedule, payment reminder, event invite, thank you) and fill in the `[brackets]`.
2. **Check the card.** Fix anything by typing ("tone formal karo", "add that the first
   session is free"). Anything you write in the request counts as a backed fact, so this
   is the way to add details you know.
3. **Run the agents** and watch Live flow (about 1–3 minutes with Gemini). You can ask
   "what's happening now?" while it runs.
4. **Read the result card:** each check, the quality scores, and the exact text to be sent.
5. **Send a test to yourself**, then **Send email**. You type your name and tick a
   confirmation box, and the approval is stored with your name.
6. **Dashboard** (left menu, or the button above the chat) shows a marketing view: emails sent, received and
   replied, cost, cost per reply, budget and campaigns. **It uses made-up sample data for now**
   (`app/marketing.py`): replies and bounces aren't tracked yet.
7. **Review** in **Overview** (approval rate, time, cost, why runs stopped). **Export to
   spreadsheet** for reports, and delete old test runs.

Measured cost: about **$0.004–$0.014 per message** with the default Gemini models.

---

## The understanding agent

Every chat message goes to one agent first (`app/agents/understanding.py`). It works out what you mean and
calls the next agents. If one message asks for several things, those agents run at the same time.

- **Model:** the strongest one your key can use: `gemini-4-carbon`, `gemini-4-neon`, `gemini-helium`, then
  `gemini-4-hydrogen`. Carbon and Neon need billing and are skipped on a free key. Set `SUPER_MODEL` to choose.
- **Speed:** if a model is silent for 12 seconds, the next one is asked too and the first valid answer wins. After
  25 seconds, fixed rules answer instead, so you always get a reply. The chat shows what it is waiting for.
- **Broken language:** the model handles spelling, grammar and mixed languages. Code repairs addresses
  ("suraj at the rate gmail dot com") and takes direct answers ("suraj") as the thing that was just asked.
- **Short-term memory:** recent messages, the half-filled request and a short note stay in your browser
  (localStorage), not on the server. They are used for 24 hours; **Clear** removes them.
- **Context limit:** at most 50% of the model's context window (`CONTEXT_SHARE`). The oldest messages are left out first.
- **Schema and grounding:** unknown fields and oversized input are refused. Each detail the model returns must quote your
  words; code drops names, addresses, numbers and links you never typed.
- **Injection guard:** attempts to change the agents' rules are stopped before any model sees them, in chat, in
  `/api/runs` and in web pages. The patterns can't catch every wording, so the agents' powers are limited too: none of
  them can approve or send a message.

**See the agent calls (development only).** With `APP_ENV=development` in `.env`, an **AI** button appears in the corner
of the chat. It shows what was understood, what was thrown away, and which agent called which, with model and time.
With any other value, and always on a public host, the button is hidden and the server doesn't send this data.

---

## How the checks work

The three checks run at the same time, and the writer gets all their problems in one list.

| Layer | Agent | Uses AI? | Checks |
|---|---|---|---|
| 1 | Research | Yes | Plans search queries in code. Keeps only facts that cite a real search result. |
| 1 | Writer | Yes | Writes for the channel's rules and lists every factual claim with its source ids. |
| 2 | Rule check | **No** | Required fields, email format, correct names in greeting and signature, length, no `[placeholders]`, links must be research sources, claims must cite real sources, numbers must appear in the evidence. |
| 3 | Fact check | Yes (cheap model) | Each claim against the text of its source ("supported / not supported / unclear"), plus any specific fact in the message that nothing backs. **Code** makes the pass/fail decision. |
| 3 | Quality review | Yes (cheap model) | Scores relevance, personalisation, clarity and channel fit from 1–5. Code turns any approval with a score below 3 into a rewrite. |

If a check fails, the writer gets the exact reasons and tries again. After
`MAX_REVISIONS` rewrites the run stops as **REJECTED** (failed a check) or
**NEEDS_REVISION** (quality, for a person to look at). Only **APPROVED** runs can be sent.

---

## Multi-agent hallucination

**The problem.** One model can state something false with confidence. A chain of agents
makes it worse, because each agent trusts the one before it: the researcher misreads a
page, the writer builds on it, and the reviewer approves a fluent paragraph. One mistake
turns into three agents "agreeing". Models also invent citations, links and figures, the
reviewing model can be wrong too, and rewrites can add new mistakes while fixing old ones.

**The rule here: no agent is trusted on its word.** Hand-offs are typed JSON, and the
decisive checks are code.

| Risk | Guard | Where |
|---|---|---|
| Researcher invents a fact | Findings must cite ids of results the search really returned; others are dropped. | `app/agents/research.py` |
| Writer states an unsourced fact | Each claim must cite existing sources (`UNSUPPORTED_CLAIM`). | `app/agents/validator.py` |
| Invented link or number | Links must be research sources (`UNSOURCED_URL`); figures must appear in the evidence (`UNVERIFIED_FIGURE`). | `app/agents/validator.py` |
| Claim cites a real source that doesn't say it | The fact checker marks it "not supported" (`UNSUPPORTED_BY_SOURCE`). | `app/agents/factcheck.py` |
| Fact slipped into the text without a source | The fact checker flags specific facts nothing backs (`UNLISTED_CLAIM`). | `app/agents/factcheck.py` |
| Fake facts reach a real person | Messages built on sample research can't be sent. | `app/api.py` |
| Reviewer approves a weak message | Approvals with any score below 3 are overridden; the reviewer verdict only counts when the draft passed every other check. | `app/agents/quality.py` |
| Endless or drifting rewrites | Every rewrite is re-checked from scratch, within a fixed budget. | `app/pipeline.py` |
| Assistant invents what happened | Status and stats come from the stored trace, not from the model's memory. | `app/assistant.py` |
| Anything else | A person reads the exact text and approves it; every step's input and output is stored. | `app/api.py`, `app/store.py` |

A live test with Gemini: the fact checker passed a true claim, rejected "support team
grew 300% in Asia" (the source only said "new regions"), and flagged an invented
"opened a Singapore campus, hired 200 tutors".

---

## Known limitations

These are by design or need more than code, so check them yourself:

- **The fact checker is a model.** It can misjudge a paraphrase. Its rules are strict and
  every verdict is shown on the run page, but it is not infallible.
- **A wrong web page stays wrong.** If a source is mistaken, the message repeats it with a
  valid citation. Open the source links for anything important.
- **Search results are short extracts.** The fact checker sees a few sentences from each
  page, not the whole page, so a claim needs to match that extract to pass.
- **Gemini search snippets are Gemini's sentences.** Google's grounding data ties each
  sentence to a page, but the text isn't copied from the page.
- **Claims about your own company aren't checked.** You are the source for those; read
  them in the preview.
- **Chat messages aren't delivered.** Approved chat messages are saved to the outbox for
  you to paste; there's no WhatsApp or Slack sender yet.
- **One user at a time.** There are no separate accounts or roles; the optional password is
  shared. Runs execute inside the web server process.

---

## Testing and evaluation

```powershell
.venv\Scripts\python -m pytest
```

109 tests, all offline. They cover every rule, the fact checker's policy, rewrite and
rejection paths (including simulated hallucinations caught by the right layer), the send
gate, Gmail sending against a fake mail server, the chat assistant, the dashboard
password, Gemini fallback, and Gemini and Tavily search parsing.

**Check the understanding agent** on broken language, other languages and attacks, with your real model
(scenarios in `tests/understanding_scenarios.json`; add your own):

```powershell
.venv\Scripts\python -m app.evals understanding
```

**Evaluate after every prompt, rule or model change:**

```powershell
.venv\Scripts\python -m app.evals
```

This re-runs every request in `examples/` with your `.env` settings and prints, per
request, the result, tries, time, cost and the first problem found, then the approval
rate. Runs use a temporary database, so they don't show up in the dashboard. Add your
own requests (with made-up recipients) as `.json` files, or point it at another folder:
`python -m app.evals my_tests`.

---

## Put it online (Render)

The repo includes a `render.yaml`, so Render can deploy it as a free web service with a
fixed link such as `https://multi-agent-pipeline.onrender.com`.

1. Sign in at [render.com](https://render.com) with GitHub.
2. **New → Blueprint**, pick this repository, and confirm the `render.yaml` it finds.
3. Paste your `GEMINI_API_KEY` and `TAVILY_API_KEY` when asked. They are stored in Render,
   never in the repo.
4. Wait for the first deploy (a few minutes), then share the link. It opens directly, with
   no login.

**The online link is a public demo.** Anyone with the link can use it, so:
- **Email sending is always off.** Approved messages are saved to the outbox, even if Gmail
  settings are added.
- **At most 20 runs and 200 chat messages an hour** in total, to protect your free Gemini
  and Tavily quotas (`PUBLIC_RUNS_PER_HOUR`, `PUBLIC_CHATS_PER_HOUR`).
- **Anyone with the link can see the runs**, so demo with public or made-up recipients.
- To make it private instead, add `DASHBOARD_PASSWORD` in Render's Environment tab: the
  browser then asks for it (any username), the limits are lifted, and email can be turned
  on with `SMTP_USER` and `SMTP_PASSWORD`.

**Free plan limits:** the service sleeps after 15 minutes idle, and the first visit takes
30–60 seconds to wake it. **Runs are wiped** on every restart, sleep or redeploy, because
the free plan has no lasting disk. Every push to `main` redeploys automatically.

---

## Scaling up

| Stage | Volume | What to add |
|---|---|---|
| **1. Just you** (today) | up to ~50 a day | Real research: `SEARCH_PROVIDER=tavily` (free, no key needed) or `gemini` with billing. Your own templates in `TEMPLATES` in `app/static/dashboard.html`. |
| **2. Small team** | ~50–300 a day | Separate logins and approvers; a shared Google Workspace sending address; a paid Gemini tier for customer data. |
| **3. Campaigns** | hundreds a day | Bulk mode: upload a CSV of recipients, run each row, approve in a review queue after reading a sample. Unsubscribe line and opt-out list. |
| **4. Production** | thousands a day | PostgreSQL instead of SQLite; a job queue (Redis + RQ or Celery); a transactional email service with SPF/DKIM/DMARC on your domain; WhatsApp Business API; alerts on error and rejection rates. |

**Limits to plan around:** Gmail allows roughly 500 recipients a day (about 2,000 on
Workspace). Gemini's free tier throttles bursts. Many similar emails from a new address
land in spam. Only email people who expect to hear from you, and offer a way to opt out.

---

## Project layout

| Path | Role |
|---|---|
| `app/models.py` | The JSON contracts between agents (Pydantic). `GET /api/schemas` shows them. |
| `app/agents/understanding.py` | Reads every chat message: meaning, details, grounding checks, context limit. |
| `app/agents/lookup.py` / `emailcheck.py` | Web research answers / email address check, called from chat. |
| `app/nlp.py` | Hard-coded language helpers: address repair, typo tolerance, injection patterns. |
| `app/agents/research.py` | Layer 1: query planning, search, fact extraction, writing. |
| `app/agents/validator.py` | Layer 2: the rule check, pure Python. |
| `app/agents/factcheck.py` | Layer 3: claim-versus-source fact check. |
| `app/agents/quality.py` | Layer 3: quality scores and the approval guard. |
| `app/pipeline.py` | The agent graph, rewrite loop and step tracing. |
| `app/graph.py` | Runs the graph on LangGraph, or on a small built-in runner if LangGraph can't load. |
| `app/llm.py` | Model providers: mock, Gemini (with fallback and Google Search grounding), Claude. |
| `app/search.py` | Research sources: mock, none, Tavily, Gemini search, old Google API. |
| `app/channels.py` | Per-channel rules (length, subject, links). |
| `app/assistant.py` | The chat coordinator: calls the right agents in parallel, asks for missing details. Never sends. |
| `app/mailer.py` | Gmail sending over SMTP, used only after approval. |
| `app/store.py` | SQLite storage for runs and steps (tokens, cost, timing, full JSON). |
| `app/api.py` | FastAPI: runs, stats, export, chat, send gate, optional password. |
| `app/cli.py` / `app/evals.py` | Run one request / evaluate a folder of requests. |
| `app/copilot/` | Business Head departments, knowledge, approvals, inbox, playground and integrations. |
| `app/static/dashboard.html` | The web app, one file with no build step. |
| `examples/` | Sample requests, used by the tests and the eval. |
| `render.yaml` | One-click deploy settings for Render. |
| `tests/` | The test suite. |

**Design ideas worth studying:** loose schemas for the model, strict rules in code;
hallucination guards that don't need a model; a rewrite loop with a budget; model
decisions bounded by code; cost logged per step; and a send gate that needs a named
person.

---

## Running in WSL

Some Windows machines block the compiled libraries that `langgraph` and `anthropic` use
(for example through Windows Application Control). The project still runs there, using
its built-in graph runner, and Gemini works. To use LangGraph or Claude, run it in WSL
(Ubuntu). The WSL setup uses its own virtualenv (`~/.venvs/multi_agent`) and database
(`data/pipeline_wsl.db`).

```powershell
wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_setup.sh
```

```powershell
wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_run.sh python -m pytest
```

```powershell
wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_run.sh uvicorn app.api:app --host 127.0.0.1 --port 8001
```

Then open http://localhost:8001. Change `/mnt/d/Multi_agent` if your copy is somewhere else.

---

## What's next

- Authorise Gmail API, WhatsApp, Slack, Sheets, Calendar and a payment provider when those accounts are ready.
- Move a multi-user deployment from SQLite to PostgreSQL with `DATABASE_URL`.
- Keep adding playground scenarios as the company policies change.
