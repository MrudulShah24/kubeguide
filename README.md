# KubeGuide — Self-Evaluating Enterprise Knowledge Agent

[![KubeGuide CI](https://github.com/MrudulShah24/kubeguide/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MrudulShah24/kubeguide/actions/workflows/ci.yml)

## 1. Project Overview
**KubeGuide** is a cloud-native Retrieval-Augmented Generation (RAG) troubleshooting assistant over curated Kubernetes and AWS incident runbooks. It combines heading-aware Markdown ingestion, hybrid dense + sparse BM25 retrieval with cross-encoder reranking, a stateless single-turn LangGraph agent with bounded query rewriting and abstention, live OpenTelemetry tracing to Arize Phoenix, and an automated DeepEval quality gate in GitHub Actions.

---

## 2. Problem Statement
Infrastructure engineers troubleshooting production Kubernetes and AWS incidents often rely on scattered Markdown runbooks. Naive RAG pipelines frequently suffer from three failure modes:
- **Split CLI blocks & lost context:** Fixed-size character chunking cuts `kubectl`/`aws` code blocks mid-command and detaches section headings.
- **Keyword blind spots & noisy citations:** Vector-only search can miss exact error codes (such as `Exit Code 137` or `FailedToRetrieveImagePullSecret`), while attaching all retrieved chunks as citations exposes irrelevant tail passages.
- **Silent quality regressions:** Prompt, chunk-size, or retrieval changes can degrade faithfulness or cause unsupported answers without failing CI.

---

## 3. Proposed Solution
KubeGuide addresses these issues through a modular, testable pipeline:
1. **Heading-aware ingestion** that preserves `source` filename and `section` heading metadata without splitting fenced CLI code blocks.
2. **Selectable retrieval modes** (`hybrid_rerank` and `dense_only`) over a shared Qdrant collection storing `BAAI/bge-small-en-v1.5` dense vectors and `Qdrant/bm25` sparse vectors with IDF scoring.
3. **Self-evaluating LangGraph agent** that routes greetings directly, grades retrieved evidence before generation, allows at most one query rewrite, enforces structured evidence-ID citation grounding, and abstains cleanly when evidence remains insufficient.
4. **Live observability & CI gates** via OpenTelemetry → Arize Phoenix and DeepEval (`FaithfulnessMetric` and `AnswerRelevancyMetric` with Gemini as judge).

---

## 4. Key Features
- Heading-aware `.md` / `.txt` chunking with atomic fenced code blocks and idempotent Qdrant upserts.
- Dual retrieval modes (`hybrid_rerank` with RRF + FlashRank vs. `dense_only` cosine search).
- Single-turn stateless LangGraph workflow (`route_query` → `retrieve` → `grade_docs` → `rewrite_query` / `generate_cited_answer` / `abstain`).
- Evidence-ID grounded citations validated strictly against retrieved chunk metadata.
- Bounded exponential-backoff retry for transient Gemini `503` responses without inflating query rewrite limits.
- OpenTelemetry span hierarchy exported to Arize Phoenix (`ask_request`, `route_query`, `retrieve`, `dense_search`, `sparse_search`, `reciprocal_rank_fusion`, `flashrank_rerank`, `grade_docs`, `rewrite_query`, `generate_cited_answer`, `abstain`).
- Dark-navy Streamlit UI acting purely as a thin HTTP client.
- Automated offline `pytest` suite and DeepEval CI quality gate.

---

## 5. Technology Stack

| Layer | Technology | Tested Version / Model |
|---|---|---|
| API | Python 3.12+ / FastAPI / Uvicorn / Pydantic v2 | `fastapi 0.168.0`, `uvicorn 0.56.0`, `pydantic 2.14.4`, `pydantic-settings 2.16.4` |
| Agent Flow | LangGraph | `langgraph 1.3.3` |
| Vector Store | Qdrant (Docker) | `qdrant/qdrant:latest`, `qdrant-client 1.20.1` |
| Embeddings | FastEmbed (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25`) | `fastembed 0.9.1` |
| Reranker | FlashRank (CPU) | `flashrank 0.2.10` (`ms-marco-MiniLM-L-12-v2`) |
| LLM & Judge | Google Gemini API (`google-genai`) | `google-genai 3.9.0` (`GEMINI_MODEL=gemini-3.5-flash-lite`) |
| Observability | OpenTelemetry + Arize Phoenix | `opentelemetry-api/sdk/exporter-otlp 1.46.1`, `arizephoenix/phoenix:latest` |
| Evaluation & Tests | Pytest + DeepEval | `pytest 9.2.0`, `deepeval 4.3.7` |
| UI | Streamlit | `streamlit 1.68.0` |
| Infra & CI | Docker Compose + GitHub Actions | `docker-compose.yml`, `.github/workflows/ci.yml` |

---

## 6. System Architecture

![KubeGuide System Architecture](docs/images/Architecture.png)

<details>
<summary>Technical Flowchart (Mermaid): Component Interfaces, Ports &amp; Retrieval Paths</summary>

```mermaid
flowchart TD
    UI["Streamlit UI (ui/app.py)<br/>Thin HTTP Client"] -->|"POST /ask, /ingest, GET /health"| API["FastAPI Backend (app/main.py)"]
    API -->|"OTLP gRPC :4317"| Phoenix["Arize Phoenix (phoenix:6006)"]
    API -->|"POST /ingest"| Ingest["Heading-Aware Chunker (app/ingest.py)"]
    Ingest -->|"Dense 384d + BM25 Upsert"| Qdrant["Qdrant Vector Store (qdrant:6333)"]

    API -->|"POST /ask"| Route{"route_query<br/>(LangGraph)"}
    Route -->|"Greeting / Meta"| Direct["Direct Reply<br/>(citations = [])"]
    Route -->|"Technical / Unsupported"| Retrieve["Retriever (app/retrieval.py)"]

    Retrieve -->|"mode = dense_only"| Dense["Qdrant Dense Search<br/>Top-4 Cosine"]
    Retrieve -->|"mode = hybrid_rerank"| Hybrid["Dense Top-10 + BM25 Top-10<br/>RRF -> FlashRank Top-4"]

    Dense --> Grade{"grade_docs<br/>(Gemini Structured)"}
    Hybrid --> Grade

    Grade -->|"relevant = true"| Gen["generate_cited_answer<br/>Validate evidence_ids"]
    Grade -->|"weak & attempts == 0"| Rewrite["rewrite_query<br/>(max 1 attempt)"]
    Rewrite --> Retrieve
    Grade -->|"weak & attempts == 1"| Abstain["abstain<br/>(abstained = true)"]
```

</details>

---

## 7. Runbook Ingestion Pipeline
Implemented in [app/ingest.py](app/ingest.py):
- Reads `.md` and `.txt` files only from `RUNBOOKS_DIR` (`data/runbooks`, currently `12` Markdown runbooks).
- Parses ATX headings (`#`–`######`) while ignoring `#` comment lines inside fenced code blocks (` ``` ` / `~~~`).
- Splits each section into atomic prose paragraphs and fenced code blocks, packing blocks up to `CHUNK_SIZE` (`800` chars) with `CHUNK_OVERLAP=0` while keeping CLI code blocks intact (`0` split code fences across all `52` chunks; min `106`, max `784`, average `510.5` chars).
- Generates deterministic UUIDv5 point IDs from `source` and `chunk_index`.
- Embeds dense (`BAAI/bge-small-en-v1.5`, `384` dims, Cosine) and sparse (`Qdrant/bm25`, `Modifier.IDF`) vectors **before** any Qdrant mutation, upserts points first, and prunes only stale IDs per `source` afterward so embedding failures never destroy previously indexed data.

---

## 8. Dense-Only Retrieval Workflow
When `mode="dense_only"`:
1. Encodes the active query using `BAAI/bge-small-en-v1.5`.
2. Executes a single Qdrant cosine search (`limit=4`, `using="dense"`).
3. Skips sparse BM25 search, RRF fusion, and FlashRank reranking.
4. Emits `retrieve` → `dense_search` telemetry spans only.

---

## 9. Hybrid Retrieval and Reranking Workflow
When `mode="hybrid_rerank"`:
1. Encodes the active query into both dense (`BAAI/bge-small-en-v1.5`) and sparse (`Qdrant/bm25`) representations.
2. Queries Qdrant independently for top-10 dense candidates and top-10 sparse candidates.
3. Fuses candidate rankings in Python via Reciprocal Rank Fusion (`rrf_k=60`).
4. Reranks fused candidates using FlashRank (`ms-marco-MiniLM-L-12-v2`) on CPU and returns the top-4 chunks.
5. Emits `retrieve` → `dense_search`, `sparse_search`, `reciprocal_rank_fusion`, and `flashrank_rerank` spans.

---

## 10. LangGraph Agent Workflow

![KubeGuide LangGraph Agent Workflow](docs/images/Agent-Workflow.png)

Implemented in [app/graph.py](app/graph.py) using explicit `AgentState` ([app/schemas.py](app/schemas.py)):
1. **`route_query`**: Classifies pure greetings/thanks/assistant-meta queries as `direct`; routes all technical, account-specific, or unknown-service questions to `retrieve`.
2. **`retrieve`**: Queries using `rewritten_query or question`, preserving both the original `question` and `mode`.
3. **`grade_docs`**: Evaluates via Gemini structured output (`GradeDecision`) whether retrieved chunks contain sufficient concrete evidence for the original `question`.
4. **`rewrite_query`**: Rewrites the search query once (`rewrite_attempts == 0` → `1`) and loops back to `retrieve`. Enforces a strict maximum of 1 rewrite.
5. **`generate_cited_answer`** or **`abstain`**: Produces a grounded answer or returns `abstained=True` with empty citations. Transient Gemini `503` errors retry inside `GeminiLLM` (up to 2 retries with exponential backoff, SDK retries disabled) and map to HTTP `503` on exhaustion rather than falsely abstaining.

---

## 11. Citation Grounding and Abstention
- Retrieved chunks are labeled `[E1]`, `[E2]`, ... in the prompt context.
- `GeminiLLM.generate_answer` returns structured `GroundedAnswer(answer, evidence_ids)`.
- `_select_citations` validates every returned ID against the actual `retrieved_docs` lookup, discards invalid/hallucinated IDs, deduplicates by `(source, section)` keeping the highest retrieval score, and constructs `Citation` objects strictly from Qdrant payload metadata—never allowing the LLM to invent filenames, sections, or scores.
- No universal score threshold is applied across `dense_only` (cosine) and `hybrid_rerank` (FlashRank) scores.
- Abstention (`abstained=True`) always returns `citations=[]`.

---

## 12. Observability Using Phoenix
Implemented in [app/telemetry.py](app/telemetry.py):
- Initializes `TracerProvider` once idempotently (`service.name="kubeguide-api"`, `openinference.project.name="kubeguide"`), exporting over OTLP gRPC to `PHOENIX_COLLECTOR_ENDPOINT` (`http://phoenix:4317` in Docker, `http://localhost:4317` locally).
- Emits child spans only for executed steps (`ask_request`, `route_query`, `retrieve`, `dense_search`, `sparse_search`, `reciprocal_rank_fusion`, `flashrank_rerank`, `grade_docs`, `rewrite_query`, `generate_cited_answer`, `abstain`).
- Records retrieval mode, document counts, source filenames, scores, score type, rewrite attempts, abstention status, model name, token counts (`llm.token_count.*`), duration, and error status—never recording API keys or user question text.
- Wraps span processing in `_SafeSpanProcessor` so Phoenix downtime never disrupts API responses.

---

## 13. Evaluation Methodology
Implemented in [evals/run_eval.py](evals/run_eval.py) using [data/golden_eval.json](data/golden_eval.json):
- **Dataset:** `12` unique cases (`10` answerable `KG-01`–`KG-10`, `2` unanswerable `KG-11`–`KG-12`), validated against `data/runbooks/` (`52` indexed chunks across `12` Markdown runbooks) and never ingested into Qdrant.
- **Model & Judge:** `gemini-3.5-flash-lite` serves as both the agent LLM and the DeepEval judge (`GeminiDeepEvalJudge` using `FaithfulnessMetric` and `AnswerRelevancyMetric`, `async_mode=False`, `temperature=0.0`).
- **Warmup:** Preloads FastEmbed/FlashRank models and runs one warmup retrieval query before timing the 12 cases.
- **Scoring Rules:**
  - Faithfulness and Answer Relevancy means are computed over all `10` answerable cases.
  - Unexpected abstentions on answerable cases are **never excluded**; they score `0.0` in both metrics.
  - Unanswerable cases (`KG-11`, `KG-12`) are checked deterministically for `abstained == True`.
  - Any missing judge score, evaluation error, or incomplete run (`< 12` cases) fails the gate automatically.
  - User-facing `answer_latency_ms` is measured separately from `judge_latency_ms`.

---

## 14. Evaluation Results

### Paired Baseline Benchmark Comparison
![Dense and Hybrid Retrieval Benchmark](docs/images/Benchmark.png)

Original paired baseline reports preserved in [evals/reports/dense_only_report.json](evals/reports/dense_only_report.json) and [evals/reports/hybrid_rerank_report.json](evals/reports/hybrid_rerank_report.json) (`gemini-3.5-flash-lite`, `12` cases, `52` chunks, warmup enabled):

| Metric | `dense_only` | `hybrid_rerank` | Delta (`hybrid - dense`) |
|---|---:|---:|---:|
| Faithfulness | `1.0000` | `1.0000` | `+0.0000` |
| Answer Relevancy | `1.0000` | `0.9000` | `-0.1000` |
| Expected-Source Hit@4 | `1.0000` | `1.0000` | `+0.0000` |
| Abstention Accuracy | `2/2 (1.00)` | `2/2 (1.00)` | `+0.00` |
| Answerable Coverage | `1.0000` | `1.0000` | `+0.0000` |
| Average Latency (ms) | `15096.6` | `14093.8` | `-1002.8 ms` |
| Median Latency (ms) | `12619.0` | `12730.0` | `+111.0 ms` |
| P95 Latency (ms) | `33857.0` | `28987.0` | `-4870.0 ms` |

> **Observed note on the paired baseline:** On this initial 12-case comparison run, `dense_only` scored higher Answer Relevancy (`1.0000` vs. `0.9000`) because `KG-02` in `hybrid_rerank` gave a brief answer that omitted mirroring the prompt's phrase *"before rotating credentials"*, receiving `0.0` from DeepEval's `AnswerRelevancyMetric`. Additionally, free-tier Gemini `429` RPM backoff waits inside the eval runner inflated `dense_only` latency on `KG-04` and `KG-11`.

### Latest Successful CI Evaluation (`b1f45bf`)
Following answer-completeness prompt refinements, bounded Gemini `429`/`503` evaluation retry handling, model-cache persistence, and startup warm-up, the latest GitHub Actions CI run on commit `b1f45bf` passed both jobs:

| Gate Check | Result | Threshold / Requirement |
|---|---|---|
| Offline unit tests (`pytest`) | `54 passed` | `0` failures |
| Mean Faithfulness (`hybrid_rerank`) | `1.0000` | `>= 0.85` |
| Mean Answer Relevancy (`hybrid_rerank`) | `1.0000` | `>= 0.80` |
| Unanswerable Abstentions | `2/2` | `2/2` (`abstained: true`) |
| Evaluation Failures | `0` | `0` |

> **Distinction from baseline:** The `1.0` Faithfulness / `1.0` Answer Relevancy result reflects the latest live `hybrid_rerank` Golden Evaluation Gate run in GitHub Actions (`b1f45bf`), whereas the paired `dense_only` vs. `hybrid_rerank` comparison table and `Benchmark.png` document the preserved Milestone 4 baseline reports.

---

## 15. CI Quality Gates
Defined in [.github/workflows/ci.yml](.github/workflows/ci.yml):
- **Job 1 (`unit-tests`)**: Runs on every `pull_request`, `push`, and `workflow_dispatch` on Python `3.12` using mocked unit tests (`pytest -v`) with zero API keys, Docker, or model downloads.
- **Job 2 (`golden-eval-gate`)**: Runs on `workflow_dispatch` and `push` events touching `app/` or `data/` (never on pull requests). Starts Qdrant, waits for readiness, ingests `data/runbooks/`, runs `python -m evals.run_eval --mode hybrid_rerank`, enforces:
  - Mean faithfulness `>= 0.85`
  - Mean answer relevancy `>= 0.80`
  - `2/2` unanswerable abstentions (`abstained: true`)
  - `0` evaluation failures
  and uploads `evals/report.json` and `evals/reports/` even when the gate fails.

---

## 16. Repository Structure

```text
kubeguide/
├── PLAN.md
├── README.md
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .env.example
├── .gitignore
├── .dockerignore
├── .streamlit/config.toml
├── .github/workflows/ci.yml
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── schemas.py
│   ├── telemetry.py
│   ├── ingest.py
│   ├── retrieval.py
│   ├── graph.py
│   └── main.py
├── data/
│   ├── golden_eval.json
│   └── runbooks/               # 12 curated Kubernetes & AWS markdown runbooks
├── docs/
│   └── images/
│       ├── Agent-Workflow.png
│       ├── Architecture.png
│       └── Benchmark.png
├── ui/
│   ├── __init__.py
│   └── app.py
├── evals/
│   ├── __init__.py
│   ├── run_eval.py
│   ├── compare_modes.py
│   ├── report.json
│   └── reports/
│       ├── dense_only_report.json
│       └── hybrid_rerank_report.json
└── tests/
    ├── test_ingest.py
    ├── test_retrieval.py
    ├── test_graph.py
    ├── test_api.py
    ├── test_telemetry.py
    ├── test_ui.py
    └── test_evals.py
```

---

## 17. Prerequisites
- **Docker Desktop** (with Docker Compose v2)
- **Python 3.12+** (for local tests and evaluation scripts)
- **Google Gemini API key** (for live `/ask` and DeepEval evaluation)

---

## 18. Installation Instructions (Local Development)
```powershell
git clone <your-repo-url>
cd kubeguide
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```
*(On Linux/macOS, activate `.venv/bin/activate` and run `pip install -e ".[dev]"`.)*

---

## 19. Environment Configuration
Copy [.env.example](.env.example) to `.env` (never commit `.env`):
```powershell
Copy-Item .env.example .env
```
Key variables:
- `GEMINI_API_KEY`: Your Google AI Studio Gemini API key.
- `GEMINI_MODEL`: Default `gemini-3.5-flash-lite`.
- `QDRANT_URL`: `http://localhost:6333` locally (overridden to `http://qdrant:6333` inside Compose).
- `PHOENIX_COLLECTOR_ENDPOINT`: `http://localhost:4317` locally (overridden to `http://phoenix:4317` inside Compose).
- `PHOENIX_UI_URL`: `http://localhost:6006` (browser-facing link in Streamlit sidebar).
- `CHUNK_SIZE`: `800`, `CHUNK_OVERLAP`: `0`.

---

## 20. Docker Compose Startup
Start all four services (`qdrant`, `phoenix`, `api`, `ui`):
```powershell
docker compose up --build -d
```
Verify container status:
```powershell
docker compose ps
```
Index the 12 runbooks (required once on a fresh Qdrant volume; idempotent thereafter):
```powershell
curl -X POST http://localhost:8000/ingest
```
Accessible local URLs:
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Backend / Swagger:** `http://localhost:8000` / `http://localhost:8000/docs`
- **Arize Phoenix Dashboard:** `http://localhost:6006`
- **Qdrant REST API:** `http://localhost:6333`

To stop containers while preserving Qdrant data and model caches:
```powershell
docker compose down
```

---

## 21. API Endpoints and Example Requests
- **`GET /health`** → `{"status": "ok", "qdrant": "ok"}`
- **`POST /ingest`** → `{"files_indexed": 12, "chunks_upserted": 52}`
- **`POST /ask`**
  ```bash
  curl -X POST http://localhost:8000/ask \
    -H "Content-Type: application/json" \
    -d '{"question": "What does exit code 137 mean?", "mode": "hybrid_rerank"}'
  ```
  Example response shape:
  ```json
  {
    "answer": "Exit code 137 commonly reflects SIGKILL (128 + 9)...",
    "abstained": false,
    "rewritten_query": null,
    "citations": [
      {
        "source": "oomkilled.md",
        "section": "Exit Code 137",
        "score": 0.9986
      }
    ],
    "latency_ms": 8749
  }
  ```

---

## 22. Running Unit Tests
All unit tests run offline using mocks and in-memory Qdrant (`QdrantClient(":memory:")`):
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 23. Running Golden Evaluations
With Qdrant running and indexed (`POST /ingest`) and `.env` containing `GEMINI_API_KEY`:
```powershell
.\.venv\Scripts\python.exe -m evals.run_eval --mode hybrid_rerank --pause-s 1.0
.\.venv\Scripts\python.exe -m evals.run_eval --mode dense_only --pause-s 1.0 --no-gate-exit
.\.venv\Scripts\python.exe -m evals.compare_modes
```

---

## 24. GitHub Actions Configuration
In your GitHub repository:
1. Go to **Settings → Secrets and variables → Actions**.
2. Under **Secrets**, add `GEMINI_API_KEY`.
3. Optionally under **Variables**, add `GEMINI_MODEL` (`gemini-3.5-flash-lite` by default).
4. Pull requests run **Offline Unit Tests** only; pushes modifying `app/` or `data/` and manual `workflow_dispatch` runs execute **Golden Evaluation Gate** and upload reports as workflow artifacts.

---

## 25. Limitations
- **Small evaluation benchmark:** `data/golden_eval.json` contains `12` cases (`10` answerable, `2` unanswerable) over `12` runbooks (`52` chunks), which is a focused mini-project corpus rather than an exhaustive enterprise benchmark.
- **Same-family generator and judge:** Gemini (`gemini-3.5-flash-lite`) acts as both generator and DeepEval judge, which can introduce shared model preferences.
- **Paired baseline relevancy gap:** In the preserved Milestone 4 paired comparison (`Benchmark.png`), `dense_only` scored higher Answer Relevancy (`1.0000`) than `hybrid_rerank` (`0.9000`) due to phrasing on `KG-02`.
- **Rate-limit & API latency sensitivity:** External Gemini API response times and free-tier RPM throttling (`429` / transient `503`) remain the primary source of end-to-end latency variance.
- **Single-turn stateless scope:** No user auth, multi-tenancy, PDF OCR, or multi-turn chat memory (by design).

---

## 26. Future Improvements
- Add an independent cross-provider or human-annotated evaluation pass to remove single-family generator/judge bias.
- Expand the runbook corpus and golden dataset beyond 12 cases (including multi-hop Kubernetes/AWS incidents).
- Run a fresh paired `dense_only` vs. `hybrid_rerank` comparison under controlled non-throttled quotas for latency benchmarking.
