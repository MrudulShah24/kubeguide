from __future__ import annotations

from dataclasses import dataclass
import logging
import random
import re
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


logger = logging.getLogger(__name__)

_DAILY_QUOTA_MARKERS = (
    "requestsperday",
    "generaterequestsperday",
    "perday",
    "daily limit",
    '"quota_limit_value": "0"',
)
_RETRY_DELAY_RE = re.compile(r"retry(?:\s+in|\s*delay['\":\s]+)(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retry configuration for Gemini API calls."""

    max_attempts: int = 3
    retryable_status_codes: tuple[int, ...] = (503,)
    base_delay_s: float = 0.5
    max_delay_s: float = 5.0
    retry_connection_errors: bool = False
    use_jitter: bool = False


def _default_jitter(delay_s: float) -> float:
    return delay_s * random.uniform(0.8, 1.2)


def _extract_status_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    resp_code = getattr(response, "status_code", None)
    return resp_code if isinstance(resp_code, int) else None


def _is_daily_quota_exhausted(exc: Exception) -> bool:
    text = f"{exc} {getattr(exc, 'details', '')}".lower()
    return any(marker in text for marker in _DAILY_QUOTA_MARKERS)


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers and hasattr(headers, "get"):
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                val = float(str(raw).strip())
                if val > 0:
                    return val
            except ValueError:
                pass

    text = f"{exc} {getattr(exc, 'details', '')}"
    match = _RETRY_DELAY_RE.search(text)
    if match:
        try:
            val = float(match.group(1))
            if val > 0:
                return val
        except ValueError:
            pass
    return None


def _is_transient_connection_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    name = type(exc).__name__.lower()
    return "timeout" in name or "connect" in name or "transport" in name


def _categorize_gemini_error(
    status_code: int | None,
    exc: Exception,
    daily_quota_exhausted: bool,
) -> str:
    if daily_quota_exhausted:
        return "daily_quota_exhausted"
    if status_code == 429:
        return "rate_limit"
    if status_code in (401, 403):
        return "auth_error"
    if status_code is not None and 400 <= status_code < 500:
        return "client_error"
    if status_code in (500, 502, 503, 504) or _is_transient_connection_error(exc):
        return "transient_provider"
    return "provider_error"


class GeminiLLM:
    """Thin adapter around the google-genai SDK."""

    def __init__(
        self,
        settings: Settings,
        max_retries: int | None = None,
        base_delay_s: float | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        retry_policy: RetryPolicy | None = None,
        jitter_fn: Callable[[float], float] | None = None,
    ) -> None:
        self._settings = settings
        if retry_policy is not None:
            self._retry_policy = retry_policy
        else:
            resolved_attempts = (
                max(1, max_retries + 1) if max_retries is not None else 3
            )
            resolved_base = max(0.0, base_delay_s) if base_delay_s is not None else 0.5
            self._retry_policy = RetryPolicy(
                max_attempts=resolved_attempts,
                retryable_status_codes=(503,),
                base_delay_s=resolved_base,
                max_delay_s=max(resolved_base * 8, 5.0),
                retry_connection_errors=False,
                use_jitter=False,
            )
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn or _default_jitter
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = self._settings.gemini_api_key.strip()
        if not api_key or api_key == "your-gemini-api-key-here":
            raise ExternalServiceError(
                "GEMINI_API_KEY is not configured",
                operation="gemini.init",
                error_category="auth_error",
            )

        from google import genai
        from google.genai import types

        # Disable SDK-level retries so application retry policies never stack nested attempts.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        return self._client

    def _is_retryable(self, exc: Exception, status_code: int | None) -> bool:
        if status_code == 429 and _is_daily_quota_exhausted(exc):
            return False
        if status_code is not None and status_code in self._retry_policy.retryable_status_codes:
            return True
        if self._retry_policy.retry_connection_errors and _is_transient_connection_error(exc):
            return True
        return False

    def _compute_delay(self, attempt_idx: int, exc: Exception) -> float:
        exp_delay = min(
            self._retry_policy.max_delay_s,
            self._retry_policy.base_delay_s * (2**attempt_idx),
        )
        delay = self._jitter_fn(exp_delay) if self._retry_policy.use_jitter else exp_delay
        delay = min(self._retry_policy.max_delay_s, max(0.0, delay))

        retry_after = _extract_retry_after_seconds(exc)
        if retry_after is not None:
            delay = min(self._retry_policy.max_delay_s, max(delay, retry_after))
        return delay

    def _call_with_retry(self, fn: Callable[[], Any], operation: str) -> Any:
        max_attempts = max(1, self._retry_policy.max_attempts)
        for attempt_idx in range(max_attempts):
            try:
                return fn()
            except ExternalServiceError:
                raise
            except Exception as exc:
                status_code = _extract_status_code(exc)
                daily_exhausted = status_code == 429 and _is_daily_quota_exhausted(exc)
                attempts_used = attempt_idx + 1
                if self._is_retryable(exc, status_code) and attempts_used < max_attempts:
                    delay = self._compute_delay(attempt_idx, exc)
                    tag = "[RATE_LIMIT]" if status_code == 429 else "[PROVIDER_FAILURE]"
                    logger.warning(
                        "%s %s transient error (status=%s, attempt=%d/%d); retrying in %.2fs",
                        tag,
                        operation,
                        status_code,
                        attempts_used,
                        max_attempts,
                        delay,
                    )
                    if delay > 0:
                        self._sleep_fn(delay)
                    continue

                category = _categorize_gemini_error(status_code, exc, daily_exhausted)
                raise ExternalServiceError(
                    f"{operation} failed: {type(exc).__name__}",
                    operation=operation,
                    status_code=status_code,
                    attempts=attempts_used,
                    error_category=category,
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
            "You are KubeGuide, an enterprise Kubernetes and AWS troubleshooting assistant. "
            "Answer strictly using the provided runbook excerpts labeled [E1], [E2], etc. "
            "Requirements:\n"
            "1. Explicitly address every part and sub-question of the user's question.\n"
            "2. Preserve exact technical terminology, CLI commands/flags, IAM actions, "
            "Kubernetes resource fields, and metric names from the excerpts.\n"
            "3. Include relevant diagnostic or verification steps supported by the excerpts.\n"
            "4. Clearly distinguish confirmed facts from possible causes or caveats.\n"
            "5. Avoid unsupported assumptions and never invent facts, thresholds, or commands.\n"
            "6. Keep the answer concise, structured, and easy to read.\n"
            "7. In evidence_ids, return ONLY the exact excerpt IDs (such as 'E1', 'E2') that "
            "directly support statements in your answer; exclude irrelevant or unused excerpts."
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
