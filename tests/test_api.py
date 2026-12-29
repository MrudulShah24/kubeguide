from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.config import Settings
from app.graph import GradeDecision, GroundedAnswer, RouteDecision
from app.main import create_app
from app.schemas import ExternalServiceError, RetrievalMode, RetrievedChunk
from tests.test_ingest import FakeEmbedder


class _MockRetriever:
    def __init__(self, docs: list[RetrievedChunk] | None = None, fail: bool = False) -> None:
        self.docs = docs or []
        self.fail = fail
        self.last_call: tuple[str, RetrievalMode] | None = None

    def retrieve(self, query: str, mode: RetrievalMode = "hybrid_rerank") -> list[RetrievedChunk]:
        self.last_call = (query, mode)
        if self.fail:
            raise ExternalServiceError("Qdrant search failed")
        return list(self.docs)


class _MockLLM:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def route_query(self, question: str) -> RouteDecision:
        if self.fail:
            raise ExternalServiceError("Gemini API unreachable")
        return RouteDecision(route="retrieve")

    def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision:
        return GradeDecision(relevant=bool(docs), reason="ok")

    def rewrite_query(self, question: str) -> str:
        return question

    def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer:
        return GroundedAnswer(
            answer="Check container exit code 137 for OOMKilled.",
            evidence_ids=["E1"] if docs else [],
        )


class _FailingHealthQdrant:
    def get_collections(self) -> object:
        raise ConnectionError("Qdrant down")


def test_health_endpoint_ok_and_failure() -> None:
    ok_app = create_app(
        settings=Settings(),
        qdrant_client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
        retriever=_MockRetriever(),
        llm=_MockLLM(),
        enable_telemetry=False,
    )
    with TestClient(ok_app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "qdrant": "ok"}

    bad_app = create_app(
        settings=Settings(),
        qdrant_client=_FailingHealthQdrant(),
        embedder=FakeEmbedder(),
        retriever=_MockRetriever(),
        llm=_MockLLM(),
        enable_telemetry=False,
    )
    with TestClient(bad_app) as client:
        resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["qdrant"] == "error"


def test_ingest_endpoint_indexes_runbooks(tmp_path: Path) -> None:
    (tmp_path / "sample.md").write_text("# Title\n\n## Sec\n\nBody text.\n", encoding="utf-8")
    app = create_app(
        settings=Settings(runbooks_dir=tmp_path, qdrant_collection="api_test"),
        qdrant_client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
        retriever=_MockRetriever(),
        llm=_MockLLM(),
        enable_telemetry=False,
    )
    with TestClient(app) as client:
        resp = client.post("/ingest")
    assert resp.status_code == 200
    assert resp.json() == {"files_indexed": 1, "chunks_upserted": 1}


def test_ask_endpoint_validates_payload_and_returns_citations() -> None:
    docs = [
        RetrievedChunk(
            source="oomkilled.md",
            section="Exit Code 137",
            text="Exit 137 reflects SIGKILL.",
            score=0.94,
        )
    ]
    retriever = _MockRetriever(docs=docs)
    app = create_app(
        settings=Settings(),
        qdrant_client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
        retriever=retriever,
        llm=_MockLLM(),
        enable_telemetry=False,
    )
    with TestClient(app) as client:
        bad_mode = client.post("/ask", json={"question": "test", "mode": "invalid_mode"})
        empty_q = client.post("/ask", json={"question": "", "mode": "dense_only"})
        ok = client.post(
            "/ask",
            json={"question": "What does exit code 137 mean?", "mode": "dense_only"},
        )

    assert bad_mode.status_code == 422
    assert empty_q.status_code == 422
    assert ok.status_code == 200
    body = ok.json()
    assert body["abstained"] is False
    assert body["rewritten_query"] is None
    assert isinstance(body["latency_ms"], int)
    assert body["latency_ms"] >= 0
    assert body["citations"] == [
        {"source": "oomkilled.md", "section": "Exit Code 137", "score": 0.94}
    ]
    assert retriever.last_call == ("What does exit code 137 mean?", "dense_only")


def test_ask_endpoint_returns_503_on_external_service_failure() -> None:
    app = create_app(
        settings=Settings(),
        qdrant_client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
        retriever=_MockRetriever(fail=True),
        llm=_MockLLM(),
        enable_telemetry=False,
    )
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "crashloop", "mode": "hybrid_rerank"})

    assert resp.status_code == 503
    assert "External service error" in resp.json()["detail"]


def test_ask_reuses_container_across_requests() -> None:
    docs = [
        RetrievedChunk(
            source="oomkilled.md",
            section="Exit Code 137",
            text="Exit 137 reflects SIGKILL.",
            score=0.9,
        )
    ]
    retriever = _MockRetriever(docs=docs)
    llm = _MockLLM()
    app = create_app(
        settings=Settings(),
        qdrant_client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
        retriever=retriever,
        llm=llm,
        enable_telemetry=False,
    )
    with TestClient(app) as client:
        first_graph = app.state.container.get_graph()
        resp1 = client.post("/ask", json={"question": "q1", "mode": "hybrid_rerank"})
        resp2 = client.post("/ask", json={"question": "q2", "mode": "dense_only"})
        second_graph = app.state.container.get_graph()

    assert resp1.status_code == 200
    assert resp2.status_code == 200
    assert first_graph is second_graph
    assert app.state.container.retriever is retriever
    assert app.state.container.llm is llm


class _CountingWarmupReranker:
    def __init__(self) -> None:
        self.calls = 0

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        self.calls += 1
        return list(chunks[:top_k])


def test_app_startup_warmup_preinitializes_and_reuses_dependencies() -> None:
    embedder = FakeEmbedder()
    reranker = _CountingWarmupReranker()
    llm = _MockLLM()
    app = create_app(
        settings=Settings(),
        qdrant_client=QdrantClient(":memory:"),
        embedder=embedder,
        reranker=reranker,
        llm=llm,
        enable_telemetry=False,
        warm_up=True,
    )
    with TestClient(app) as client:
        assert app.state.container.graph is not None
        assert reranker.calls == 1
        warm_graph = app.state.container.graph
        resp = client.get("/health")

    assert resp.status_code == 200
    assert app.state.container.get_graph() is warm_graph
    assert app.state.container.embedder is embedder
    assert app.state.container.reranker is reranker
