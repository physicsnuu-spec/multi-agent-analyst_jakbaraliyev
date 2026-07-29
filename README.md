# Multi-Agent AI Analyst — Capstone Project

A supervisor-led multi-agent system built with **LangGraph** and **Google Gemini**. A supervisor
routes each question to the right specialist (document retriever, web search, SQL database, or
Python code), a critic verifies the answer before it's shown, and the whole system is evaluated
with an automated harness and traced end-to-end.

Built on the **Chinook** sample database (a music store: customers, invoices, tracks, albums)
plus two custom company-policy documents for the RAG side.

---
🔗 **Live demo**: https://multi-agent-analyst-jakbaraliyev.onrender.com
📦 **GitHub**: https://github.com/physicsnuu-spec/multi-agent-analyst_jakbaraliyev

## 1. Architecture

```
                 ┌────────┐
   past turns    │ Memory │
   ◄──────────── │(recall)│
                 └────┬───┘
                      ▼
              ┌───────────────┐
              │  Supervisor   │◄────────────────┐
              │   (Router)    │                  │
              └───┬───┬───┬───┘                  │
        ┌──────────┘   │   └──────────┐          │ results
        ▼              ▼              ▼          │
  ┌──────────┐   ┌──────────┐   ┌──────────┐  ┌──────┐
  │Retriever │   │   Web    │   │Data (SQL)│  │ Code │
  │ (RAG)    │   │ (Tavily) │   │          │  │      │
  └────┬─────┘   └────┬─────┘   └────┬─────┘  └──┬───┘
       └──────────────┴──────────────┴───────────┘
                      │ (loop back to supervisor)
                      ▼
                 ┌──────────┐
                 │ Generate │  (drafts the answer)
                 └────┬─────┘
                      ▼
                 ┌──────────┐   revise
                 │  Critic  │──────────► back to Supervisor
                 └────┬─────┘
                      │ approved
                      ▼
                 ┌──────────┐
                 │ Remember │ → END (answer shown to user)
                 └──────────┘
```

A `max_revisions` cap (default 2) plus LangGraph's own `recursion_limit` (25) guarantee the graph
always terminates, even if the supervisor keeps mis-routing.

## 2. Feature-to-file map (mirrors the rubric F1–F14)

| # | Feature | File |
|---|---|---|
| F1 | Shared state & config | `app/state.py`, `app/config.py` |
| F2 | Ingestion & vector store | `app/vectorstore.py` |
| F3 | Retriever agent | `app/agents/retriever.py` |
| F4 | Web agent | `app/agents/web.py` |
| F5 | Data/SQL agent | `app/agents/data_sql.py` |
| F6 | Code agent | `app/agents/code_agent.py` |
| F7 | Supervisor / Router | `app/agents/supervisor.py` |
| F8 | Critic / Verifier | `app/agents/critic.py` |
| F9 | Graph wiring | `app/graph/build_graph.py` |
| F10 | Long-term memory | `app/memory.py` |
| F11 | Evaluation harness | `eval/run_eval.py`, `eval/test_questions.json` |
| F12 | Observability (Langfuse) | `app/observability.py` |
| F13 | Streaming frontend | `app/main.py` |
| F14 | Deployment | `app/main.py` (Render: `server_name=0.0.0.0` + `$PORT`; local: `demo.launch(share=True)`) |

## 3. Setup (do this tonight, before the demo)

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your own key
cp .env.example .env
# open .env and paste your Gemini key from https://aistudio.google.com/apikey
# (Tavily / Langfuse keys are optional — leave blank and those agents skip gracefully)

# 4. Ingest the documents into the vector store (run once)
python -m app.vectorstore

# 5. Run the smoke tests (no API key calls, just structure/safety checks)
pytest tests/ -v

# 6. Launch the app
python -m app.main
```

Step 6 opens a local Gradio UI **and** prints a public `https://xxxx.gradio.live` link
(valid ~72h, no card needed) — that public link is your F14 deliverable.

## 4. Running the evaluation harness (F11)

```bash
python -m eval.run_eval
```

This runs the 10-question test set (`eval/test_questions.json`) through the graph **with** and
**without** the critic, and prints a comparison table (avg LLM-judge score, % of answers grounded
in retrieved evidence). Screenshot this table for your submission — it's one of the four required
visuals.

> **Note on RAGAS:** the full `faithfulness` / `answer_relevancy` / `context_precision` metrics
> from RAGAS need a live Gemini key at evaluation time (they make their own LLM calls). A
> ready-to-uncomment block for this is at the bottom of `eval/run_eval.py` — enable it once you've
> confirmed your key works, since RAGAS itself burns a few extra API calls per question.

## 5. Design trade-offs made under the 1-day timeline

- **Frontend: Gradio instead of Next.js.** The project guide's reference implementation for F13
  is a Next.js UI; we used Gradio instead, since it satisfies both F13 (it streams the live
  supervisor → agent → critic trace via `graph.stream()`) and F14 (built-in `share=True` public
  link) with a single, much faster build. The backend graph is framework-agnostic, so swapping in
  a Next.js frontend later only means writing a new UI that calls the same `build_graph()` — no
  agent logic changes.
- **RAGAS is wired but optional.** The lightweight LLM-judge + "% grounded" comparison in
  `eval/run_eval.py` runs by default (fast, cheap); the full RAGAS metric suite is left as an
  opt-in block since it needs its own live API budget.

## 6. Production / future-improvement idea: bring-your-own-key

*(This was raised as a design question while planning this project, and is included here to show
the trade-off was considered, not overlooked.)*

The current build loads **one** Gemini key from `.env`, owned by the developer — this matches the
rubric's requirement and is appropriate for a graded, single-demo capstone. If this were turned
into a real multi-user product, a cleaner architecture would let **each user supply their own API
key and their own document(s) at the frontend**, rather than sharing the developer's key and
dataset:

- The user pastes their own key into the UI at the start of a session (kept in memory for that
  session only, never written to disk or logged).
- Every LLM/embedding call for that session uses the user's key, not the developer's — so cost and
  rate limits are the user's own, not a shared liability.
- An uploaded file gets ingested into a **per-user** Qdrant collection/namespace instead of the
  shared one, so users don't see each other's data.
- The SQL agent would need a separate design in this model — text-to-SQL depends on a fixed,
  known schema, so it doesn't map cleanly onto "any file a user uploads" and would likely stay on
  a developer-managed database, or be dropped for a purely document-upload product.

This is the standard pattern behind most consumer AI-wrapper products (users bring their own OpenAI/
Gemini key). It was intentionally **not** built for this submission, since the rubric (F1) expects
keys loaded from `.env`, and the added session/namespace/security handling is out of scope for a
single-demo capstone — but it's the natural next step if this project continued past submission.

## 7. Error analysis

| # | Question | Which agent failed | What went wrong | Proposed fix |
|---|---|---|---|---|
| 1 | "How many albums are there and what's the average number of tracks per album?" | Data/SQL agent | The LLM-generated SQL joined `Album` and `Track` on `AlbumId` without qualifying the column with a table name (just `AlbumId` instead of `Album.AlbumId`). Since both tables have an `AlbumId` column, SQLite raised `ambiguous column name: AlbumId` and the query failed outright. | Added an explicit instruction to the SQL-generation prompt: always qualify column names with their table name/alias when joining tables. |
| 2 | Same question, re-run after fix #1 | Data/SQL agent | The query now ran, but returned the wrong album count (3503 instead of 347). Root cause: `COUNT(Album.AlbumId)` after a `LEFT JOIN` to `Track` counts the *joined rows* (one row per track, so it's inflated to the track count), not the distinct number of albums. The second half of the query happened to use `COUNT(DISTINCT ...)` correctly, so only the album-count half was wrong. | Added a second explicit instruction to the prompt: when counting entities from the "one" side of a one-to-many join, always use `COUNT(DISTINCT primary_key)`, since a plain `COUNT()` after a join counts inflated joined rows. |
| 3 | "What are the latest music industry trends in 2026?" | Web agent (verification test, not a failure) | N/A — included to show the web agent was deliberately tested, not just the ones that broke. The supervisor correctly recognized this question needed external/current info (not in the local documents or database) and routed to the web agent instead of retriever/data. Tavily returned 4 results, the generator synthesized them into a well-grounded, multi-point answer, and the critic approved it on the first pass — no revision needed. | None needed. Included as a positive control: confirms the supervisor's routing logic correctly distinguishes "needs current external info" from "needs local documents/database" questions. |

## 8. Submission checklist

- [ ] Uses your OWN Gemini key (not shared)
- [ ] Repo with supervisor graph + 4 specialist agents + critic — **done, see `app/`**
- [ ] Real database wired for text-to-SQL (read-only guard) — **done, `app/agents/data_sql.py`**
- [ ] Code agent sandboxed with a runtime cap — **done, subprocess + 8s timeout**
- [ ] Long-term memory recalls an earlier turn — **done, `app/memory.py`**
- [ ] Evaluation: LLM-judge over 10 questions, with-vs-without critic — **done, `eval/run_eval.py`**
- [ ] Langfuse tracing enabled (screenshot) — optional key, add before demo if you want F12 points
- [ ] Backend + frontend deployed (public URL) — run `python -m app.main`, use the printed link
- [ ] README with graph diagram, metrics table, error analysis — **this file** (fill in section 7)

## 9. Project structure

```
multi-agent-analyst/
├── app/
│   ├── agents/          # F3-F8: retriever, web, data_sql, code_agent, supervisor, critic, generate
│   ├── graph/
│   │   └── build_graph.py   # F9: wires everything together
│   ├── config.py         # F1
│   ├── state.py           # F1
│   ├── vectorstore.py      # F2
│   ├── memory.py           # F10
│   ├── observability.py    # F12
│   └── main.py              # F13/F14: Gradio app
├── data/
│   ├── company.db           # Chinook SQLite database (F5)
│   └── documents/            # source docs for the retriever (F2/F3)
├── eval/
│   ├── test_questions.json    # F11: 10-question test set
│   └── run_eval.py             # F11: eval harness
├── tests/
│   └── test_smoke.py            # structural/safety smoke tests (no API key needed)
├── requirements.txt
├── .env.example
└── README.md
```
