from __future__ import annotations

import time
from typing import Any, Callable, Literal, Protocol, TypeVar

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import Settings
from app.schemas import AgentState, Citation, ExternalServiceError, RetrievalMode, RetrievedChunk
from app.telemetry import record_llm_usage, set_span_attributes, traced_span

TModel = TypeVar("TModel", bound=BaseModel)

ABSTAIN_MESSAGE = (
    "I could not find sufficient evidence in the indexed Kubernetes and AWS "
    "troubleshooting runbooks to answer this question reliably."
)


class RouteDecision(BaseModel):
    """Structured routing output for route_query."""

    route: Literal["direct", "retrieve"]
    direct_reply: str = ""


class GradeDecision(BaseModel):
    """Structured relevance grading output for grade_docs."""

    relevant: bool
    reason: str = ""


class GroundedAnswer(BaseModel):
    """Structured answer with internal evidence IDs actually used."""

    answer: str
    evidence_ids: list[str] = Field(default_factory=list)


class RetrieverProtocol(Protocol):
    """Interface for document retrieval."""

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
    ) -> list[RetrievedChunk]: ...


class AgentLLM(Protocol):
    """Thin LLM interface isolated behind adapters for testability."""

    def route_query(self, question: str) -> RouteDecision: ...

    def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision: ...

    def rewrite_query(self, question: str) -> str: ...

    def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer: ...


def _format_evidence_context(docs: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[E{i}] source={d.source} | section={d.section}\n{d.text}"
        for i, d in enumerate(docs, start=1)
    )


def _is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True only for transient HTTP 503 service-unavailable errors."""
    status_code = getattr(exc, "code", None)
    if status_code is None:
        status_code = getattr(exc, "status_code", None)
    return status_code == 503


class GeminiLLM:
    """Thin adapter around the google-genai SDK."""

    def __init__(
        self,
        settings: Settings,
        max_retries: int = 2,
        base_delay_s: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._max_retries = max(0, max_retries)
        self._base_delay_s = max(0.0, base_delay_s)
        self._sleep_fn = sleep_fn
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = self._settings.gemini_api_key.strip()
        if not api_key or api_key == "your-gemini-api-key-here":
            raise ExternalServiceError("GEMINI_API_KEY is not configured")

        from google import genai
        from google.genai import types

        # Disable SDK-level retries so our bounded 503 backoff never stacks nested retries.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        return self._client

    def _call_with_retry(self, fn: Callable[[], Any], operation: str) -> Any:
        for attempt in range(self._max_retries + 1):
            try:
                return fn()
            except ExternalServiceError:
                raise
            except Exception as exc:
                if _is_retryable_gemini_error(exc) and attempt < self._max_retries:
                    delay = self._base_delay_s * (2**attempt)
                    if delay > 0:
                        self._sleep_fn(delay)
                    continue
                raise ExternalServiceError(
                    f"{operation} failed: {type(exc).__name__}"
                ) from exc

    def _generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        schema: type[TModel],
        temperature: float = 0.0,
    ) -> TModel:
        from google.genai import types

        client = self._get_client()

        def _invoke() -> TModel:
            response = client.models.generate_content(
                model=self._settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            record_llm_usage(response, self._settings.gemini_model)
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, schema):
                return parsed
            return schema.model_validate_json(response.text)

        return self._call_with_retry(_invoke, "Gemini structured call")

    def _generate_text(
        self,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.0,
    ) -> str:
        from google.genai import types

        client = self._get_client()

        def _invoke() -> str:
            response = client.models.generate_content(
                model=self._settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                ),
            )
            record_llm_usage(response, self._settings.gemini_model)
            return (response.text or "").strip()

        return self._call_with_retry(_invoke, "Gemini text generation")

    def generate_raw(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
    ) -> BaseModel | str:
        """Execute a generic text or schema-constrained generation (used by eval judge)."""
        if schema is not None:
            return self._generate_structured(
                prompt=prompt,
                system_instruction="Follow the instructions and return valid JSON matching the schema.",
                schema=schema,
                temperature=temperature,
            )
        return self._generate_text(
            prompt=prompt,
            system_instruction="Follow the instructions carefully.",
            temperature=temperature,
        )

    def route_query(self, question: str) -> RouteDecision:
        system = (
            "Classify the user message for KubeGuide, a Kubernetes & AWS troubleshooting assistant. "
            "Return route='direct' ONLY for pure greetings, farewells, thanks, or meta questions "
            "asking what KubeGuide is or what topics it supports (for example: 'Hello', 'Thanks', "
            "'What can you do?'), and provide a brief direct_reply. "
            "All other messages—including technical troubleshooting, account-specific or personal "
            "billing queries, or unsupported cloud/platform questions—MUST return route='retrieve' "
            "with an empty direct_reply so the retrieval and abstention pipeline handles them."
        )
        return self._generate_structured(
            prompt=f"User message: {question}",
            system_instruction=system,
            schema=RouteDecision,
        )

    def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision:
        context = _format_evidence_context(docs)
        system = (
            "Determine whether the retrieved runbook excerpts contain sufficient concrete "
            "evidence to answer the user's question accurately without guessing. "
            "Return relevant=true only if the excerpts directly address the question."
        )
        return self._generate_structured(
            prompt=f"Question: {question}\n\nRetrieved excerpts:\n{context}",
            system_instruction=system,
            schema=GradeDecision,
        )

    def rewrite_query(self, question: str) -> str:
        system = (
            "Rewrite the troubleshooting question into a concise search query optimized "
            "for Kubernetes and AWS runbook retrieval. Preserve error codes, CLI terms, "
            "and service names. Return only the rewritten query text."
        )
        rewritten = self._generate_text(
            prompt=f"Original question: {question}",
            system_instruction=system,
            temperature=0.0,
        )
        return rewritten or question

    def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer:
        context = _format_evidence_context(docs)
        system = (
            "You are KubeGuide, a Kubernetes and AWS troubleshooting assistant. "
            "Answer the question strictly using the provided runbook excerpts labeled [E1], [E2], etc. "
            "Do not invent commands, thresholds, or facts not present in the context. "
            "In evidence_ids, return ONLY the exact excerpt IDs (such as 'E1', 'E2') that "
            "directly support your answer. Exclude irrelevant or unused excerpts."
        )
        return self._generate_structured(
            prompt=f"Question: {question}\n\nRunbook context:\n{context}",
            system_instruction=system,
            schema=GroundedAnswer,
            temperature=0.1,
        )


def _select_citations(
    docs: list[RetrievedChunk],
    evidence_ids: list[str],
) -> list[Citation]:
    """Validate evidence IDs against retrieved docs and build deduplicated citations."""
    evidence_map = {f"E{i}": doc for i, doc in enumerate(docs, start=1)}
    best_by_key: dict[tuple[str, str], Citation] = {}

    for raw_id in evidence_ids:
        normalized = raw_id.strip().upper()
        doc = evidence_map.get(normalized)
        if doc is None:
            continue

        key = (doc.source, doc.section)
        existing = best_by_key.get(key)
        if existing is None or doc.score > existing.score:
            best_by_key[key] = Citation(
                source=doc.source,
                section=doc.section,
                score=doc.score,
            )

    return list(best_by_key.values())


def build_graph(
    retriever: RetrieverProtocol,
    llm: AgentLLM,
    model_name: str | None = None,
) -> Any:
    """Build and compile the single-turn KubeGuide LangGraph workflow."""

    def route_query(state: AgentState) -> dict[str, Any]:
        with traced_span(
            "route_query",
            {
                "kubeguide.retrieval.mode": state.mode,
                "kubeguide.llm.model": model_name,
            },
        ) as span:
            decision = llm.route_query(state.question)
            set_span_attributes(span, {"kubeguide.agent.route": decision.route})
            if decision.route == "direct":
                reply = decision.direct_reply.strip() or (
                    "Hello! I am KubeGuide. Ask me troubleshooting questions about "
                    "Kubernetes and AWS runbooks."
                )
                return {
                    "route": "direct",
                    "answer": reply,
                    "abstained": False,
                    "citations": [],
                }
            return {"route": "retrieve"}

    def retrieve(state: AgentState) -> dict[str, Any]:
        active_query = state.rewritten_query or state.question
        docs = retriever.retrieve(active_query, mode=state.mode)
        return {"retrieved_docs": docs}

    def grade_docs(state: AgentState) -> dict[str, Any]:
        with traced_span(
            "grade_docs",
            {
                "kubeguide.retrieval.mode": state.mode,
                "kubeguide.retrieval.doc_count": len(state.retrieved_docs),
                "kubeguide.agent.rewrite_attempts": state.rewrite_attempts,
                "kubeguide.llm.model": model_name,
            },
        ) as span:
            if not state.retrieved_docs:
                set_span_attributes(span, {"kubeguide.agent.docs_relevant": False})
                return {"docs_relevant": False}
            decision = llm.grade_documents(state.question, state.retrieved_docs)
            set_span_attributes(span, {"kubeguide.agent.docs_relevant": decision.relevant})
            return {"docs_relevant": decision.relevant}

    def rewrite_query(state: AgentState) -> dict[str, Any]:
        next_attempt = state.rewrite_attempts + 1
        with traced_span(
            "rewrite_query",
            {
                "kubeguide.retrieval.mode": state.mode,
                "kubeguide.agent.rewrite_attempts": next_attempt,
                "kubeguide.llm.model": model_name,
            },
        ):
            rewritten = llm.rewrite_query(state.question)
            return {
                "rewritten_query": rewritten,
                "rewrite_attempts": next_attempt,
            }

    def generate_cited_answer(state: AgentState) -> dict[str, Any]:
        with traced_span(
            "generate_cited_answer",
            {
                "kubeguide.retrieval.mode": state.mode,
                "kubeguide.retrieval.doc_count": len(state.retrieved_docs),
                "kubeguide.agent.rewrite_attempts": state.rewrite_attempts,
                "kubeguide.llm.model": model_name,
            },
        ) as span:
            grounded = llm.generate_answer(state.question, state.retrieved_docs)
            citations = _select_citations(state.retrieved_docs, grounded.evidence_ids)
            set_span_attributes(
                span,
                {
                    "kubeguide.citation.count": len(citations),
                    "kubeguide.citation.sources": [c.source for c in citations],
                    "kubeguide.agent.abstained": False,
                },
            )
            return {
                "answer": grounded.answer.strip(),
                "abstained": False,
                "citations": citations,
            }

    def abstain(state: AgentState) -> dict[str, Any]:
        with traced_span(
            "abstain",
            {
                "kubeguide.retrieval.mode": state.mode,
                "kubeguide.agent.rewrite_attempts": state.rewrite_attempts,
                "kubeguide.agent.abstained": True,
            },
        ):
            return {
                "answer": ABSTAIN_MESSAGE,
                "abstained": True,
                "citations": [],
            }

    def _after_route(state: AgentState) -> str:
        return "direct" if state.route == "direct" else "retrieve"

    def _after_grade(state: AgentState) -> str:
        if state.docs_relevant:
            return "generate"
        if state.rewrite_attempts == 0:
            return "rewrite"
        return "abstain"

    builder = StateGraph(AgentState)
    builder.add_node("route_query", route_query)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_docs", grade_docs)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("generate_cited_answer", generate_cited_answer)
    builder.add_node("abstain", abstain)

    builder.add_edge(START, "route_query")
    builder.add_conditional_edges(
        "route_query",
        _after_route,
        {"direct": END, "retrieve": "retrieve"},
    )
    builder.add_edge("retrieve", "grade_docs")
    builder.add_conditional_edges(
        "grade_docs",
        _after_grade,
        {
            "generate": "generate_cited_answer",
            "rewrite": "rewrite_query",
            "abstain": "abstain",
        },
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate_cited_answer", END)
    builder.add_edge("abstain", END)

    return builder.compile()


def run_agent(
    compiled_graph: Any,
    question: str,
    mode: RetrievalMode = "hybrid_rerank",
) -> AgentState:
    """Execute one stateless turn of the KubeGuide agent."""
    result = compiled_graph.invoke(AgentState(question=question, mode=mode))
    return AgentState.model_validate(result)
