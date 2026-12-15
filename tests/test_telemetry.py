from __future__ import annotations

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from qdrant_client import QdrantClient

from app.config import Settings
from app.graph import GradeDecision, GroundedAnswer, RouteDecision
from app.main import create_app
from app.retrieval import Retriever
from app.schemas import RetrievalMode, RetrievedChunk
from app.telemetry import init_telemetry
from tests.test_ingest import FakeEmbedder
from tests.test_retrieval import _FakeEmbedder as _FakeQueryEmbedder
from tests.test_retrieval import _FakeQdrantClient, _FakeReranker, _point


class _BrokenExporter(SpanExporter):
    def export(self, spans):  # type: ignore[override]
        raise RuntimeError("phoenix unreachable")

    def shutdown(self) -> None:
        return None


class _MockLLM:
    def __init__(
        self,
        route: RouteDecision | None = None,
        grades: list[bool] | None = None,
        evidence_ids: list[str] | None = None,
    ) -> None:
        self.route = route or RouteDecision(route="retrieve")
        self.grades = list(grades if grades is not None else [True])
        self.evidence_ids = ["E1"] if evidence_ids is None else evidence_ids

    def route_query(self, question: str) -> RouteDecision:
        return self.route

    def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision:
        relevant = self.grades.pop(0) if self.grades else False
        return GradeDecision(relevant=relevant, reason="ok")

    def rewrite_query(self, question: str) -> str:
        return "rewritten troubleshooting query"

    def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer:
        return GroundedAnswer(answer="Grounded answer.", evidence_ids=list(self.evidence_ids))


def test_init_telemetry_is_idempotent() -> None:
    exporter = InMemorySpanExporter()
    first = init_telemetry(Settings(), span_exporter=exporter, force_reset=True)
    second = init_telemetry(Settings(), span_exporter=exporter, force_reset=False)

    assert first is True
    assert second is False


def test_telemetry_export_failure_does_not_break_ask() -> None:
    init_telemetry(Settings(), span_exporter=_BrokenExporter(), force_reset=True)
    app = create_app(
        settings=Settings(gemini_api_key="secret-test-key"),
        qdrant_client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
        retriever=Retriever(
            settings=Settings(),
            client=_FakeQdrantClient(
                dense_points=[_point("1", "oomkilled.md", "Exit Code 137", "SIGKILL", 0.91)]
            ),
            embedder=_FakeQueryEmbedder(),
            reranker=_FakeReranker(),
        ),
        llm=_MockLLM(),
        enable_telemetry=False,
    )

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "exit 137", "mode": "dense_only"})

    assert resp.status_code == 200
    assert resp.json()["abstained"] is False


def test_dense_only_trace_creates_only_executed_spans_and_hides_secrets() -> None:
    exporter = InMemorySpanExporter()
    init_telemetry(Settings(gemini_api_key="super-secret-key"), span_exporter=exporter, force_reset=True)

    retriever = Retriever(
        settings=Settings(),
        client=_FakeQdrantClient(
            dense_points=[_point("1", "oomkilled.md", "Exit Code 137", "SIGKILL", 0.91)]
        ),
        embedder=_FakeQueryEmbedder(),
        reranker=_FakeReranker(),
    )
    app = create_app(
        settings=Settings(gemini_api_key="super-secret-key", gemini_model="gemini-2.5-flash"),
        qdrant_client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
        retriever=retriever,
        llm=_MockLLM(grades=[True], evidence_ids=["E1"]),
        enable_telemetry=False,
    )

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "What is exit code 137?", "mode": "dense_only"})

    assert resp.status_code == 200
    spans = exporter.get_finished_spans()
    names = [s.name for s in spans]

    assert "ask_request" in names
    assert "route_query" in names
    assert "retrieve" in names
    assert "dense_search" in names
    assert "grade_docs" in names
    assert "generate_cited_answer" in names

    # Unexecuted paths must not emit spans
    assert "sparse_search" not in names
    assert "reciprocal_rank_fusion" not in names
    assert "flashrank_rerank" not in names
    assert "rewrite_query" not in names
    assert "abstain" not in names

    ask_span = next(s for s in spans if s.name == "ask_request")
    assert ask_span.attributes["kubeguide.retrieval.mode"] == "dense_only"
    assert ask_span.attributes["kubeguide.agent.abstained"] is False
    assert ask_span.attributes["kubeguide.llm.model"] == "gemini-2.5-flash"

    # Never leak user question text or API key in span attributes
    all_attr_values = " ".join(str(v) for s in spans for v in s.attributes.values())
    assert "super-secret-key" not in all_attr_values
    assert "What is exit code 137?" not in all_attr_values


def test_hybrid_rewrite_abstain_trace_covers_full_lifecycle() -> None:
    exporter = InMemorySpanExporter()
    init_telemetry(Settings(), span_exporter=exporter, force_reset=True)

    dense_pts = [_point("1", "crashloopbackoff.md", "Exit code 1 or 0 during startup", "text", 0.6)]
    sparse_pts = [_point("2", "oomkilled.md", "Exit Code 137", "SIGKILL", 5.0)]
    retriever = Retriever(
        settings=Settings(),
        client=_FakeQdrantClient(dense_points=dense_pts, sparse_points=sparse_pts),
        embedder=_FakeQueryEmbedder(),
        reranker=_FakeReranker(),
    )
    app = create_app(
        settings=Settings(),
        qdrant_client=QdrantClient(":memory:"),
        embedder=FakeEmbedder(),
        retriever=retriever,
        llm=_MockLLM(grades=[False, False]),
        enable_telemetry=False,
    )

    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Configure Juniper BGP", "mode": "hybrid_rerank"})

    assert resp.status_code == 200
    assert resp.json()["abstained"] is True

    names = [s.name for s in exporter.get_finished_spans()]
    for expected in (
        "ask_request",
        "route_query",
        "retrieve",
        "dense_search",
        "sparse_search",
        "reciprocal_rank_fusion",
        "flashrank_rerank",
        "grade_docs",
        "rewrite_query",
        "abstain",
    ):
        assert expected in names
    assert "generate_cited_answer" not in names

    ask_span = next(s for s in exporter.get_finished_spans() if s.name == "ask_request")
    assert ask_span.attributes["kubeguide.agent.rewrite_attempts"] == 1
    assert ask_span.attributes["kubeguide.agent.abstained"] is True
