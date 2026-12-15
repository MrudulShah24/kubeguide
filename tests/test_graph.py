from __future__ import annotations

import pytest

from app.config import Settings
from app.graph import (
    GeminiLLM,
    GradeDecision,
    GroundedAnswer,
    RouteDecision,
    build_graph,
    run_agent,
)
from app.schemas import ExternalServiceError, RetrievalMode, RetrievedChunk


class _FakeRetriever:
    def __init__(
        self,
        responses_by_query: dict[str, list[RetrievedChunk]] | None = None,
        fail: bool = False,
    ) -> None:
        self.responses_by_query = responses_by_query or {}
        self.fail = fail
        self.calls: list[tuple[str, RetrievalMode]] = []

    def retrieve(self, query: str, mode: RetrievalMode = "hybrid_rerank") -> list[RetrievedChunk]:
        self.calls.append((query, mode))
        if self.fail:
            raise ExternalServiceError("Qdrant unavailable")
        return list(self.responses_by_query.get(query, []))


class _FakeLLM:
    def __init__(
        self,
        route: RouteDecision | None = None,
        grades: list[bool] | None = None,
        rewritten: str = "kubernetes exit code 137 oomkilled",
        answer: str = "Exit code 137 indicates SIGKILL, often due to OOMKilled.",
        evidence_ids: list[str] | None = None,
        fail_on: str | None = None,
    ) -> None:
        self.route = route or RouteDecision(route="retrieve")
        self.grades = list(grades if grades is not None else [True])
        self.rewritten = rewritten
        self.answer = answer
        self.evidence_ids = ["E1"] if evidence_ids is None else evidence_ids
        self.fail_on = fail_on
        self.route_calls: list[str] = []
        self.grade_calls: list[tuple[str, list[str]]] = []
        self.rewrite_calls: list[str] = []
        self.generate_calls: list[tuple[str, list[str]]] = []

    def route_query(self, question: str) -> RouteDecision:
        self.route_calls.append(question)
        if self.fail_on == "route":
            raise ExternalServiceError("Gemini route error")
        return self.route

    def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision:
        self.grade_calls.append((question, [d.source for d in docs]))
        if self.fail_on == "grade":
            raise ExternalServiceError("Gemini grade error")
        relevant = self.grades.pop(0) if self.grades else False
        return GradeDecision(relevant=relevant, reason="mocked")

    def rewrite_query(self, question: str) -> str:
        self.rewrite_calls.append(question)
        if self.fail_on == "rewrite":
            raise ExternalServiceError("Gemini rewrite error")
        return self.rewritten

    def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer:
        self.generate_calls.append((question, [d.source for d in docs]))
        if self.fail_on == "generate":
            raise ExternalServiceError("Gemini generate error")
        return GroundedAnswer(answer=self.answer, evidence_ids=list(self.evidence_ids))


def _chunk(source: str, section: str, text: str, score: float = 0.91) -> RetrievedChunk:
    return RetrievedChunk(source=source, section=section, text=text, score=score)


def test_greeting_routes_directly_without_retrieval() -> None:
    retriever = _FakeRetriever()
    llm = _FakeLLM(
        route=RouteDecision(
            route="direct",
            direct_reply="Hello! Ask me about Kubernetes or AWS troubleshooting runbooks.",
        )
    )
    graph = build_graph(retriever=retriever, llm=llm)

    state = run_agent(graph, "Hi there!", mode="hybrid_rerank")

    assert state.route == "direct"
    assert "Kubernetes" in state.answer
    assert state.abstained is False
    assert state.citations == []
    assert state.rewritten_query is None
    assert retriever.calls == []


def test_irrelevant_documents_excluded_from_citations() -> None:
    docs = [
        _chunk("oomkilled.md", "Exit Code 137", "Exit 137 commonly reflects SIGKILL.", 0.99),
        _chunk("pod-pending.md", "Official reference", "Operator guide", 0.003),
        _chunk("aws-s3-access-denied.md", "Official reference", "S3 guide", 0.001),
    ]
    retriever = _FakeRetriever(responses_by_query={"What is exit code 137?": docs})
    llm = _FakeLLM(grades=[True], evidence_ids=["E1"])
    graph = build_graph(retriever=retriever, llm=llm)

    state = run_agent(graph, "What is exit code 137?", mode="hybrid_rerank")

    assert state.abstained is False
    assert [(c.source, c.section, c.score) for c in state.citations] == [
        ("oomkilled.md", "Exit Code 137", 0.99),
    ]


def test_invalid_evidence_identifiers_are_rejected() -> None:
    docs = [
        _chunk("oomkilled.md", "Exit Code 137", "Exit 137 reflects SIGKILL.", 0.93),
        _chunk("crashloopbackoff.md", "Probe failures versus exit code 137", "Check OOMKilled.", 0.87),
    ]
    retriever = _FakeRetriever(responses_by_query={"What is exit code 137?": docs})
    llm = _FakeLLM(grades=[True], evidence_ids=["E99", "bogus.md", "e2"])
    graph = build_graph(retriever=retriever, llm=llm)

    state = run_agent(graph, "What is exit code 137?", mode="dense_only")

    assert [(c.source, c.section, c.score) for c in state.citations] == [
        ("crashloopbackoff.md", "Probe failures versus exit code 137", 0.87),
    ]


def test_valid_multiple_source_citations_deduplicate_by_source_and_section() -> None:
    docs = [
        _chunk("oomkilled.md", "Exit Code 137", "Exit 137 reflects SIGKILL.", 0.95),
        _chunk("oomkilled.md", "Exit Code 137", "Additional detail in same section.", 0.80),
        _chunk("crashloopbackoff.md", "Probe failures versus exit code 137", "Check OOMKilled.", 0.89),
    ]
    retriever = _FakeRetriever(responses_by_query={"What is exit code 137?": docs})
    llm = _FakeLLM(grades=[True], evidence_ids=["E1", "E2", "E3"])
    graph = build_graph(retriever=retriever, llm=llm)

    state = run_agent(graph, "What is exit code 137?", mode="hybrid_rerank")

    assert [(c.source, c.section, c.score) for c in state.citations] == [
        ("oomkilled.md", "Exit Code 137", 0.95),
        ("crashloopbackoff.md", "Probe failures versus exit code 137", 0.89),
    ]


def test_weak_docs_trigger_one_rewrite_and_preserve_original_question_and_mode() -> None:
    original_q = "pod dying 137"
    rewritten_q = "kubernetes exit code 137 oomkilled"
    weak_docs = [_chunk("pod-pending.md", "Pending", "Scheduling delay", 0.25)]
    strong_docs = [_chunk("oomkilled.md", "Exit Code 137", "Exit 137 is SIGKILL.", 0.92)]

    retriever = _FakeRetriever(
        responses_by_query={
            original_q: weak_docs,
            rewritten_q: strong_docs,
        }
    )
    llm = _FakeLLM(grades=[False, True], rewritten=rewritten_q, evidence_ids=["E1"])
    graph = build_graph(retriever=retriever, llm=llm)

    state = run_agent(graph, original_q, mode="dense_only")

    assert state.question == original_q
    assert state.mode == "dense_only"
    assert state.rewritten_query == rewritten_q
    assert state.rewrite_attempts == 1
    assert state.abstained is False
    assert retriever.calls == [
        (original_q, "dense_only"),
        (rewritten_q, "dense_only"),
    ]
    assert llm.grade_calls[1][0] == original_q
    assert llm.generate_calls[0][0] == original_q
    assert [(c.source, c.section) for c in state.citations] == [
        ("oomkilled.md", "Exit Code 137")
    ]


def test_weak_docs_twice_abstain_with_empty_citations_and_max_one_rewrite() -> None:
    original_q = "How do I configure BGP on Juniper?"
    rewritten_q = "juniper bgp configuration"
    weak_docs = [_chunk("aws-ec2-connectivity.md", "Connection timed out on port 22", "SSH", 0.1)]

    retriever = _FakeRetriever(
        responses_by_query={
            original_q: weak_docs,
            rewritten_q: weak_docs,
        }
    )
    llm = _FakeLLM(grades=[False, False, True], rewritten=rewritten_q)
    graph = build_graph(retriever=retriever, llm=llm)

    state = run_agent(graph, original_q, mode="hybrid_rerank")

    assert state.abstained is True
    assert state.rewrite_attempts == 1
    assert len(llm.rewrite_calls) == 1
    assert len(retriever.calls) == 2
    assert state.citations == []
    assert llm.generate_calls == []


def test_external_service_failure_raises_instead_of_abstaining() -> None:
    retriever = _FakeRetriever(fail=True)
    llm = _FakeLLM()
    graph = build_graph(retriever=retriever, llm=llm)

    with pytest.raises(ExternalServiceError, match="Qdrant"):
        run_agent(graph, "What is exit code 137?", mode="hybrid_rerank")

    llm_fail_graph = build_graph(
        retriever=_FakeRetriever(
            responses_by_query={"What is exit code 137?": [_chunk("oomkilled.md", "Exit Code 137", "x")]}
        ),
        llm=_FakeLLM(fail_on="grade"),
    )
    with pytest.raises(ExternalServiceError, match="Gemini"):
        run_agent(llm_fail_graph, "What is exit code 137?", mode="hybrid_rerank")


def test_gemini_llm_rejects_missing_api_key_without_leaking() -> None:
    llm = GeminiLLM(settings=Settings(gemini_api_key=""))
    with pytest.raises(ExternalServiceError, match="GEMINI_API_KEY is not configured"):
        llm.route_query("hi")


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str = "error") -> None:
        super().__init__(message)
        self.code = code


class _FakeResponse:
    def __init__(self, text: str = "ok", parsed: object = None) -> None:
        self.text = text
        self.parsed = parsed
        self.usage_metadata = None


def _inject_fake_gemini_client(llm: GeminiLLM, side_effects: list[object]) -> list[int]:
    calls: list[int] = []

    class _Models:
        def generate_content(self, **kwargs: object) -> object:
            calls.append(1)
            item = side_effects.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    class _Client:
        models = _Models()

    llm._client = _Client()  # noqa: SLF001
    return calls


def test_gemini_llm_retries_transient_503_with_exponential_backoff() -> None:
    delays: list[float] = []
    llm = GeminiLLM(
        settings=Settings(gemini_api_key="test-key"),
        max_retries=2,
        base_delay_s=0.5,
        sleep_fn=delays.append,
    )
    calls = _inject_fake_gemini_client(
        llm,
        [
            _FakeAPIError(503, "Service Unavailable"),
            _FakeAPIError(503, "Service Unavailable"),
            _FakeResponse(parsed=RouteDecision(route="retrieve")),
        ],
    )

    decision = llm.route_query("What does exit code 137 mean?")

    assert decision.route == "retrieve"
    assert len(calls) == 3
    assert delays == [0.5, 1.0]


def test_gemini_llm_does_not_retry_401_or_400_errors() -> None:
    for code in (400, 401, 403, 404):
        delays: list[float] = []
        llm = GeminiLLM(
            settings=Settings(gemini_api_key="test-key"),
            max_retries=2,
            base_delay_s=0.5,
            sleep_fn=delays.append,
        )
        calls = _inject_fake_gemini_client(llm, [_FakeAPIError(code, "client error")])

        with pytest.raises(ExternalServiceError):
            llm.route_query("What does exit code 137 mean?")

        assert len(calls) == 1
        assert delays == []


def test_gemini_llm_503_exhaustion_preserves_external_error_and_rewrite_limit() -> None:
    delays: list[float] = []
    llm = GeminiLLM(
        settings=Settings(gemini_api_key="test-key"),
        max_retries=2,
        base_delay_s=0.25,
        sleep_fn=delays.append,
    )
    _inject_fake_gemini_client(
        llm,
        [
            _FakeAPIError(503, "unavailable"),
            _FakeAPIError(503, "unavailable"),
            _FakeAPIError(503, "unavailable"),
        ],
    )
    retriever = _FakeRetriever()
    graph = build_graph(retriever=retriever, llm=llm)

    with pytest.raises(ExternalServiceError, match="503|failed"):
        run_agent(graph, "What does exit code 137 mean?", mode="hybrid_rerank")

    assert delays == [0.25, 0.5]
    assert retriever.calls == []
