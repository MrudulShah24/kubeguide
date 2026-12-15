# PLAN.md — KubeGuide: Self-Evaluating Enterprise Knowledge Agent

## 1. Goal & Targets
Build a cloud-native RAG assistant over Kubernetes & AWS troubleshooting runbooks that grades its own accuracy in CI and traces every request live.
- **MLH × DEV Writing Challenge:** Built inside a December 2026 MLH event window; story centers on failing CI when hallucination rises + Hybrid/Rerank vs. vector-only numbers.
- **College Mini-Project (Dec 2026):** Clean modular backend, reproducible Docker setup, architecture diagram, and quantitative evaluation charts.
- **Armakuni Prep (starts Jan 5, 2027):** TDD (`pytest`), small composable modules, CI quality gates, containers, and telemetry.

## 2. Locked Stack (Do Not Swap Mid-Build)
- **API:** Python 3.12 + FastAPI + Pydantic v2
- **Agent Flow:** LangGraph (explicit state schema, max 1 query rewrite)
- **Vector Store:** Qdrant (Docker) — dense (`BAAI/bge-small-en-v1.5` via `fastembed`) + sparse BM25
- **Reranker:** FlashRank (`ms-marco-MiniLM-L-12-v2`, CPU)
- **LLM:** Gemini API (`google-genai`, model set via `GEMINI_MODEL` env var)
- **Observability:** OpenTelemetry -> Arize Phoenix (Docker)
- **Eval & Tests:** `pytest` + `deepeval` (using Gemini judge)
- **UI:** Streamlit (thin client over HTTP only—zero retrieval logic in UI)
- **Infra:** Docker Compose + GitHub Actions

## 3. Non-Goals (Scope Guardrails)
- No user auth, multi-tenancy, or RBAC.
- No PDF OCR pipeline—ingest `.md` and `.txt` only.
- No cloud deployment required (`docker compose up` is the deliverable).
- No chat memory beyond the current turn (keeps evals deterministic).

## 4. Repository Layout
```text
kubeguide/
├── PLAN.md
├── docker-compose.yml          # api, qdrant, phoenix, ui
├── .env.example
├── .github/workflows/ci.yml    # unit tests + golden eval gate
├── data/
│   ├── runbooks/               # 10-15 curated K8s & AWS markdown runbooks
│   └── golden_eval.json        # 12 Q&A cases (10 answerable, 2 unanswerable)
├── app/
│   ├── main.py                 # FastAPI wiring + OTel init
│   ├── config.py               # pydantic-settings
│   ├── schemas.py              # API + LangGraph state models
│   ├── ingest.py               # heading-aware markdown chunker + Qdrant upsert
│   ├── retrieval.py            # dense-only mode + hybrid+FlashRank mode
│   └── graph.py                # route -> retrieve -> grade -> rewrite/generate
├── ui/
│   └── app.py                  # ask, inspect citations, toggle retrieval mode
├── evals/
│   ├── run_eval.py             # runs golden_eval.json, writes report.json
│   └── compare_modes.py        # dense-only vs hybrid+rerank table
└── tests/
    ├── test_ingest.py
    ├── test_graph.py           # mocked LLM & retriever
    └── test_api.py
```

## 5. Architecture & Contracts
```text
POST /ask ──► LangGraph
               ├─ route_query ──► direct reply (greetings / meta only)
               └─ retrieve (Qdrant dense+BM25 -> FlashRank top-4)
                    └─ grade_docs
                         ├─ relevant ──► generate_cited_answer
                         └─ weak (attempts == 0) ──► rewrite_query ──► retrieve
                         └─ weak (attempts == 1) ──► abstain
```

- `POST /ingest` -> `{"files_indexed": int, "chunks_upserted": int}`
- `POST /ask` body: `{"question": str, "mode": "hybrid_rerank" | "dense_only"}`
- `POST /ask` response:
  ```json
  {
    "answer": "string",
    "abstained": false,
    "rewritten_query": null,
    "citations": [
      {"source": "crashloopbackoff.md", "section": "Exit Code 137", "score": 0.91}
    ],
    "latency_ms": 840
  }
  ```
- `GET /health` -> `{"status": "ok", "qdrant": "ok"}`

## 6. Golden Eval & CI Rules
- Each item in `data/golden_eval.json` has `id`, `question`, `expected_facts` (list), `expected_sources` (list), and `should_abstain` (bool).
- **PRs & pushes run `pytest` with mocks only** (fast, deterministic, zero API flake).
- **Eval gate** runs on `workflow_dispatch` and pushes touching `app/` or `data/`:
  - Mean faithfulness >= `0.85`
  - Mean answer relevancy >= `0.80`
  - `2/2` unanswerable cases return `abstained: true`
- Failure mode to test on purpose for your DEV post: crank chunk size to `2000` or flip to `dense_only`, watch CI fail, capture screenshot, revert.

## 7. Build Schedule (Dec 2026)
- **Milestone 1 (Day 1):** `docker-compose.yml`, `config.py`, `schemas.py`, `ingest.py`, `test_ingest.py`, and 10-15 runbooks.
- **Milestone 2 (Day 2):** `retrieval.py` (both modes), `graph.py`, `main.py`, `test_graph.py`, `test_api.py`.
- **Milestone 3 (Day 3):** Arize Phoenix OTel spans + Streamlit UI. Record your 2-min MLH demo here.
- **Milestone 4 (Days 4-6):** `golden_eval.json`, `run_eval.py`, `compare_modes.py`, `.github/workflows/ci.yml`.
- **Milestone 5 (Days 7-10):** Export architecture diagram + before/after chart for college report; publish DEV post by Dec 31.

## 8. Rules for Coding Agents
1. Read `PLAN.md` first; never add packages outside Section 2 without asking.
2. Keep functions small and pure where possible; isolate Gemini and Qdrant calls behind thin adapters.
3. Every milestone ends with `pytest` passing—never mock away the logic being tested.
4. Never commit `.env` or API keys.
