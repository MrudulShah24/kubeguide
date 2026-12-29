from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable, Literal

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.graph import GeminiLLM, RetryPolicy, build_graph, run_agent
from app.ingest import FastEmbedder
from app.retrieval import FlashRankReranker, Retriever
from app.schemas import AgentState, Citation, ExternalServiceError, RetrievalMode

FAITHFULNESS_THRESHOLD = 0.85
RELEVANCY_THRESHOLD = 0.80
REQUIRED_UNANSWERABLE_ABSTENTIONS = 2
EXPECTED_TOTAL_CASES = 12
EXPECTED_ANSWERABLE_CASES = 10
EXPECTED_UNANSWERABLE_CASES = 2
WARMUP_QUERY = "kubernetes pod exit code 137"

EVAL_RETRY_POLICY = RetryPolicy(
    max_attempts=6,
    retryable_status_codes=(429, 500, 502, 503, 504),
    base_delay_s=5.0,
    max_delay_s=60.0,
    retry_connection_errors=True,
    use_jitter=True,
)


class DatasetValidationError(ValueError):
    """Raised when golden_eval.json fails structural or corpus consistency checks."""


class GoldenEvalCase(BaseModel):
    """Single golden evaluation item matching PLAN.md Section 6."""

    id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    expected_facts: list[str]
    expected_sources: list[str]
    should_abstain: bool


class CaseDiagnostics(BaseModel):
    """Sanitized operational failure & recovery diagnostics for a single case."""

    case_id: str
    failed_operation: str | None = None
    http_status_code: int | None = None
    attempts: int = 1
    recovery_status: Literal["not_needed", "recovered", "failed"] = "not_needed"
    final_error_reason: str | None = None


class EvalCaseResult(BaseModel):
    """Per-case evaluation output."""

    id: str
    question: str
    mode: RetrievalMode
    answer: str
    expected_facts: list[str]
    expected_sources: list[str]
    retrieved_sources: list[str]
    citations: list[Citation]
    faithfulness_score: float | None = None
    answer_relevancy_score: float | None = None
    faithfulness_reason: str | None = None
    answer_relevancy_reason: str | None = None
    expected_abstention: bool
    actual_abstention: bool
    rewritten_query: str | None = None
    answer_latency_ms: int
    judge_latency_ms: int = 0
    eval_errors: list[str] = Field(default_factory=list)
    diagnostics: CaseDiagnostics | None = None


class GateResult(BaseModel):
    """CI quality gate evaluation decision."""

    passed: bool
    faithfulness_threshold: float = FAITHFULNESS_THRESHOLD
    relevancy_threshold: float = RELEVANCY_THRESHOLD
    required_abstentions: int = REQUIRED_UNANSWERABLE_ABSTENTIONS
    failure_reasons: list[str] = Field(default_factory=list)


class EvalReportSummary(BaseModel):
    """Aggregate benchmark report persisted to JSON."""

    mode: RetrievalMode
    model_name: str = ""
    judge_model_name: str = ""
    warmup_performed: bool = False
    warmup_methodology: str = (
        "Preload FastEmbed dense/sparse and FlashRank models and run one warmup "
        "retrieval query before timing the 12 evaluation cases."
    )
    unexpected_abstention_policy: str = (
        "Unexpected abstentions on answerable cases are never excluded; they are "
        "scored 0.0 for faithfulness and answer relevancy and counted in the 10-case mean."
    )
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    mean_faithfulness: float | None
    mean_answer_relevancy: float | None
    correct_abstentions: int
    missed_unanswerable_abstentions: int
    unexpected_answerable_abstentions: int
    incorrect_abstentions: int
    answerable_case_coverage: float
    expected_source_hit_at_4: float
    mean_answer_latency_ms: float
    median_answer_latency_ms: float
    p95_answer_latency_ms: float
    total_evaluation_failures: int
    recovery_attempted_cases: int = 0
    recovered_cases: int = 0
    gate: GateResult
    cases: list[EvalCaseResult] = Field(default_factory=list)


def create_eval_llm(
    settings: Settings,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[float], float] | None = None,
) -> GeminiLLM:
    """Create a GeminiLLM using the unified bounded evaluation retry policy."""
    return GeminiLLM(
        settings=settings,
        retry_policy=EVAL_RETRY_POLICY,
        sleep_fn=sleep_fn,
        jitter_fn=jitter_fn,
    )


class GeminiDeepEvalJudge(DeepEvalBaseLLM):
    """DeepEval judge adapter backed by the project's google-genai GeminiLLM."""

    def __init__(self, llm: GeminiLLM, model_name: str) -> None:
        self._llm = llm
        self._model_name = model_name
        super().__init__(model=model_name)

    def load_model(self) -> GeminiLLM:
        return self._llm

    def get_model_name(self) -> str:
        return self._model_name

    def supports_structured_outputs(self) -> bool:
        return True

    def supports_json_mode(self) -> bool:
        return True

    def supports_temperature(self) -> bool:
        return True

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> BaseModel | str:
        return self._llm.generate_raw(prompt=prompt, schema=schema, temperature=0.0)

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> BaseModel | str:
        return self.generate(prompt=prompt, schema=schema)


def load_and_validate_dataset(
    dataset_path: Path,
    runbooks_dir: Path,
) -> list[GoldenEvalCase]:
    """Load golden_eval.json and enforce PLAN.md structural and corpus rules."""
    if not dataset_path.exists():
        raise DatasetValidationError(f"Dataset file not found: {dataset_path}")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise DatasetValidationError("Dataset must be a JSON array of cases.")

    cases = [GoldenEvalCase.model_validate(item) for item in raw]
    if len(cases) != EXPECTED_TOTAL_CASES:
        raise DatasetValidationError(
            f"Expected {EXPECTED_TOTAL_CASES} cases, found {len(cases)}."
        )

    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise DatasetValidationError("Duplicate case IDs found in golden_eval.json.")

    answerable = [c for c in cases if not c.should_abstain]
    unanswerable = [c for c in cases if c.should_abstain]
    if len(answerable) != EXPECTED_ANSWERABLE_CASES:
        raise DatasetValidationError(
            f"Expected {EXPECTED_ANSWERABLE_CASES} answerable cases, found {len(answerable)}."
        )
    if len(unanswerable) != EXPECTED_UNANSWERABLE_CASES:
        raise DatasetValidationError(
            f"Expected {EXPECTED_UNANSWERABLE_CASES} unanswerable cases, found {len(unanswerable)}."
        )

    available_runbooks = (
        {p.name for p in runbooks_dir.iterdir() if p.is_file()}
        if runbooks_dir.exists()
        else set()
    )

    for case in answerable:
        if not case.expected_facts:
            raise DatasetValidationError(
                f"Answerable case {case.id} must have non-empty expected_facts."
            )
        if not case.expected_sources:
            raise DatasetValidationError(
                f"Answerable case {case.id} must have non-empty expected_sources."
            )
        missing = [src for src in case.expected_sources if src not in available_runbooks]
        if missing:
            raise DatasetValidationError(
                f"Case {case.id} references missing runbooks: {missing}"
            )

    for case in unanswerable:
        if case.expected_facts:
            raise DatasetValidationError(
                f"Unanswerable case {case.id} must have empty expected_facts."
            )
        if case.expected_sources:
            raise DatasetValidationError(
                f"Unanswerable case {case.id} must have empty expected_sources."
            )

    return cases


def _percentile(sorted_values: list[int], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = max(0, math.ceil((pct / 100.0) * len(sorted_values)) - 1)
    return float(sorted_values[min(rank, len(sorted_values) - 1)])


def evaluate_gate(summary: EvalReportSummary) -> GateResult:
    """Enforce PLAN.md CI quality gate thresholds without silent overrides."""
    reasons: list[str] = []

    if (
        summary.total_cases != EXPECTED_TOTAL_CASES
        or summary.answerable_cases != EXPECTED_ANSWERABLE_CASES
        or summary.unanswerable_cases != EXPECTED_UNANSWERABLE_CASES
    ):
        reasons.append(
            f"Incomplete evaluation: {summary.total_cases}/{EXPECTED_TOTAL_CASES} cases "
            f"({summary.answerable_cases} answerable, {summary.unanswerable_cases} unanswerable)."
        )

    if summary.total_evaluation_failures > 0:
        reasons.append(
            f"Evaluation had {summary.total_evaluation_failures} failed or ungraded cases."
        )

    if summary.mean_faithfulness is None:
        reasons.append("Mean faithfulness is missing due to failed or ungraded answerable cases.")
    elif summary.mean_faithfulness < FAITHFULNESS_THRESHOLD:
        reasons.append(
            f"Mean faithfulness {summary.mean_faithfulness:.4f} < {FAITHFULNESS_THRESHOLD:.2f}."
        )

    if summary.mean_answer_relevancy is None:
        reasons.append("Mean answer relevancy is missing due to failed or ungraded answerable cases.")
    elif summary.mean_answer_relevancy < RELEVANCY_THRESHOLD:
        reasons.append(
            f"Mean answer relevancy {summary.mean_answer_relevancy:.4f} < {RELEVANCY_THRESHOLD:.2f}."
        )

    if summary.correct_abstentions != REQUIRED_UNANSWERABLE_ABSTENTIONS:
        reasons.append(
            f"Correct unanswerable abstentions {summary.correct_abstentions}/"
            f"{REQUIRED_UNANSWERABLE_ABSTENTIONS} != {REQUIRED_UNANSWERABLE_ABSTENTIONS}/"
            f"{REQUIRED_UNANSWERABLE_ABSTENTIONS}."
        )

    return GateResult(passed=len(reasons) == 0, failure_reasons=reasons)


def aggregate_results(
    cases: list[EvalCaseResult],
    mode: RetrievalMode,
    warmup_performed: bool,
    model_name: str = "",
    judge_model_name: str = "",
) -> EvalReportSummary:
    """Compute aggregate benchmark metrics and CI gate result."""
    answerable = [c for c in cases if not c.expected_abstention]
    unanswerable = [c for c in cases if c.expected_abstention]

    faithfulness_scores = [c.faithfulness_score for c in answerable]
    relevancy_scores = [c.answer_relevancy_score for c in answerable]

    mean_faithfulness = (
        round(sum(s for s in faithfulness_scores if s is not None) / len(answerable), 4)
        if answerable and all(s is not None for s in faithfulness_scores)
        else None
    )
    mean_relevancy = (
        round(sum(s for s in relevancy_scores if s is not None) / len(answerable), 4)
        if answerable and all(s is not None for s in relevancy_scores)
        else None
    )

    correct_abstentions = sum(1 for c in unanswerable if c.actual_abstention)
    missed_unanswerable = sum(1 for c in unanswerable if not c.actual_abstention)
    unexpected_answerable = sum(1 for c in answerable if c.actual_abstention)
    incorrect_abstentions = missed_unanswerable + unexpected_answerable

    answered_count = sum(1 for c in answerable if not c.actual_abstention)
    coverage = round(answered_count / len(answerable), 4) if answerable else 0.0

    hit_count = sum(
        1
        for c in answerable
        if any(src in c.retrieved_sources[:4] for src in c.expected_sources)
    )
    hit_at_4 = round(hit_count / len(answerable), 4) if answerable else 0.0

    latencies = sorted(c.answer_latency_ms for c in cases)
    mean_latency = round(statistics.mean(latencies), 2) if latencies else 0.0
    median_latency = round(float(statistics.median(latencies)), 2) if latencies else 0.0
    p95_latency = round(_percentile(latencies, 95.0), 2)

    eval_failures = sum(
        1
        for c in cases
        if c.eval_errors
        or (
            not c.expected_abstention
            and (c.faithfulness_score is None or c.answer_relevancy_score is None)
        )
    )

    recovery_attempted = sum(
        1
        for c in cases
        if c.diagnostics is not None and c.diagnostics.recovery_status in ("recovered", "failed")
    )
    recovered_count = sum(
        1
        for c in cases
        if c.diagnostics is not None and c.diagnostics.recovery_status == "recovered"
    )

    summary = EvalReportSummary(
        mode=mode,
        model_name=model_name,
        judge_model_name=judge_model_name,
        warmup_performed=warmup_performed,
        total_cases=len(cases),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        mean_faithfulness=mean_faithfulness,
        mean_answer_relevancy=mean_relevancy,
        correct_abstentions=correct_abstentions,
        missed_unanswerable_abstentions=missed_unanswerable,
        unexpected_answerable_abstentions=unexpected_answerable,
        incorrect_abstentions=incorrect_abstentions,
        answerable_case_coverage=coverage,
        expected_source_hit_at_4=hit_at_4,
        mean_answer_latency_ms=mean_latency,
        median_answer_latency_ms=median_latency,
        p95_answer_latency_ms=p95_latency,
        total_evaluation_failures=eval_failures,
        recovery_attempted_cases=recovery_attempted,
        recovered_cases=recovered_count,
        gate=GateResult(passed=False),
        cases=cases,
    )
    summary.gate = evaluate_gate(summary)
    return summary


def warm_up_retriever(retriever: Retriever, mode: RetrievalMode) -> None:
    """Warm up embedding and reranking models before timed benchmark cases."""
    _ = retriever.retrieve(WARMUP_QUERY, mode=mode)


def _extract_error_meta(exc: Exception, default_op: str) -> tuple[str, int | None, int, bool]:
    """Return sanitized (operation, status_code, attempts, is_transient)."""
    if isinstance(exc, ExternalServiceError):
        op = exc.operation or default_op
        code = exc.status_code
        attempts = exc.attempts
        is_transient = exc.error_category in ("transient_provider", "rate_limit") or (
            code in EVAL_RETRY_POLICY.retryable_status_codes
            and exc.error_category != "daily_quota_exhausted"
        )
        return op, code, attempts, is_transient

    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    is_transient = isinstance(exc, (ConnectionError, TimeoutError)) or (
        isinstance(code, int) and code in EVAL_RETRY_POLICY.retryable_status_codes
    )
    return default_op, code if isinstance(code, int) else None, 1, is_transient


def _measure_metrics(
    case: GoldenEvalCase,
    answer: str,
    retrieval_context: list[str],
    faithfulness_metric: FaithfulnessMetric,
    relevancy_metric: AnswerRelevancyMetric,
    existing_faithfulness: tuple[float | None, str | None] = (None, None),
    existing_relevancy: tuple[float | None, str | None] = (None, None),
) -> tuple[
    float | None,
    str | None,
    float | None,
    str | None,
    int,
    list[str],
    str | None,
    int | None,
    int,
    bool,
]:
    """Measure missing DeepEval metrics using existing answer & retrieved context."""
    test_case = LLMTestCase(
        input=case.question,
        actual_output=answer,
        retrieval_context=retrieval_context,
    )
    f_score, f_reason = existing_faithfulness
    r_score, r_reason = existing_relevancy
    errors: list[str] = []
    failed_op: str | None = None
    failed_code: int | None = None
    max_attempts = 1
    transient_only = True

    j0 = time.perf_counter()
    if f_score is None:
        try:
            faithfulness_metric.measure(test_case)
            if faithfulness_metric.score is None:
                errors.append("[JUDGE_FAILURE] FaithfulnessMetric returned None score.")
                failed_op = failed_op or "judge.faithfulness"
                transient_only = False
            else:
                f_score = float(faithfulness_metric.score)
                f_reason = faithfulness_metric.reason
        except Exception as exc:
            op, code, attempts, is_tr = _extract_error_meta(exc, "judge.faithfulness")
            failed_op = failed_op or op
            failed_code = failed_code or code
            max_attempts = max(max_attempts, attempts)
            transient_only = transient_only and is_tr
            tag = "[RATE_LIMIT]" if code == 429 else "[JUDGE_FAILURE]"
            errors.append(f"{tag} FaithfulnessMetric failed: {type(exc).__name__}: {exc}")

    if r_score is None:
        try:
            relevancy_metric.measure(test_case)
            if relevancy_metric.score is None:
                errors.append("[JUDGE_FAILURE] AnswerRelevancyMetric returned None score.")
                failed_op = failed_op or "judge.answer_relevancy"
                transient_only = False
            else:
                r_score = float(relevancy_metric.score)
                r_reason = relevancy_metric.reason
        except Exception as exc:
            op, code, attempts, is_tr = _extract_error_meta(exc, "judge.answer_relevancy")
            failed_op = failed_op or op
            failed_code = failed_code or code
            max_attempts = max(max_attempts, attempts)
            transient_only = transient_only and is_tr
            tag = "[RATE_LIMIT]" if code == 429 else "[JUDGE_FAILURE]"
            errors.append(f"{tag} AnswerRelevancyMetric failed: {type(exc).__name__}: {exc}")

    judge_latency_ms = int((time.perf_counter() - j0) * 1000)
    return (
        f_score,
        f_reason,
        r_score,
        r_reason,
        judge_latency_ms,
        errors,
        failed_op,
        failed_code,
        max_attempts,
        transient_only,
    )


def _evaluate_case_internal(
    case: GoldenEvalCase,
    graph: Any,
    mode: RetrievalMode,
    faithfulness_metric: FaithfulnessMetric,
    relevancy_metric: AnswerRelevancyMetric,
) -> tuple[EvalCaseResult, AgentState | None, bool]:
    """Run one case and return (result, agent_state_if_ok, eligible_for_recovery)."""
    t0 = time.perf_counter()
    try:
        state = run_agent(graph, case.question, mode=mode)
    except Exception as exc:
        answer_latency_ms = int((time.perf_counter() - t0) * 1000)
        op, code, attempts, is_transient = _extract_error_meta(exc, "agent.run")
        tag = "[RATE_LIMIT]" if code == 429 else "[PROVIDER_FAILURE]"
        reason = f"{tag} Agent execution failed: {type(exc).__name__}: {exc}"
        result = EvalCaseResult(
            id=case.id,
            question=case.question,
            mode=mode,
            answer="",
            expected_facts=case.expected_facts,
            expected_sources=case.expected_sources,
            retrieved_sources=[],
            citations=[],
            expected_abstention=case.should_abstain,
            actual_abstention=False,
            rewritten_query=None,
            answer_latency_ms=answer_latency_ms,
            eval_errors=[reason],
            diagnostics=CaseDiagnostics(
                case_id=case.id,
                failed_operation=op,
                http_status_code=code,
                attempts=attempts,
                recovery_status="not_needed",
                final_error_reason=reason,
            ),
        )
        return result, None, is_transient

    answer_latency_ms = int((time.perf_counter() - t0) * 1000)
    retrieved_sources = [doc.source for doc in state.retrieved_docs]
    retrieval_context = [doc.text for doc in state.retrieved_docs]

    if case.should_abstain:
        return (
            EvalCaseResult(
                id=case.id,
                question=case.question,
                mode=mode,
                answer=state.answer,
                expected_facts=case.expected_facts,
                expected_sources=case.expected_sources,
                retrieved_sources=retrieved_sources,
                citations=state.citations,
                expected_abstention=True,
                actual_abstention=state.abstained,
                rewritten_query=state.rewritten_query,
                answer_latency_ms=answer_latency_ms,
                judge_latency_ms=0,
                eval_errors=[],
                diagnostics=CaseDiagnostics(case_id=case.id, attempts=1, recovery_status="not_needed"),
            ),
            state,
            False,
        )

    if state.abstained:
        return (
            EvalCaseResult(
                id=case.id,
                question=case.question,
                mode=mode,
                answer=state.answer,
                expected_facts=case.expected_facts,
                expected_sources=case.expected_sources,
                retrieved_sources=retrieved_sources,
                citations=state.citations,
                faithfulness_score=0.0,
                answer_relevancy_score=0.0,
                faithfulness_reason="Unexpected abstention on answerable case (scored 0.0).",
                answer_relevancy_reason="Unexpected abstention on answerable case (scored 0.0).",
                expected_abstention=False,
                actual_abstention=True,
                rewritten_query=state.rewritten_query,
                answer_latency_ms=answer_latency_ms,
                judge_latency_ms=0,
                eval_errors=[],
                diagnostics=CaseDiagnostics(case_id=case.id, attempts=1, recovery_status="not_needed"),
            ),
            state,
            False,
        )

    (
        f_score,
        f_reason,
        r_score,
        r_reason,
        judge_latency_ms,
        errors,
        failed_op,
        failed_code,
        attempts,
        transient_only,
    ) = _measure_metrics(
        case=case,
        answer=state.answer,
        retrieval_context=retrieval_context,
        faithfulness_metric=faithfulness_metric,
        relevancy_metric=relevancy_metric,
    )

    eligible = bool(errors) and transient_only
    diag = CaseDiagnostics(
        case_id=case.id,
        failed_operation=failed_op,
        http_status_code=failed_code,
        attempts=attempts,
        recovery_status="not_needed",
        final_error_reason="; ".join(errors) if errors else None,
    )

    return (
        EvalCaseResult(
            id=case.id,
            question=case.question,
            mode=mode,
            answer=state.answer,
            expected_facts=case.expected_facts,
            expected_sources=case.expected_sources,
            retrieved_sources=retrieved_sources,
            citations=state.citations,
            faithfulness_score=f_score,
            answer_relevancy_score=r_score,
            faithfulness_reason=f_reason,
            answer_relevancy_reason=r_reason,
            expected_abstention=False,
            actual_abstention=state.abstained,
            rewritten_query=state.rewritten_query,
            answer_latency_ms=answer_latency_ms,
            judge_latency_ms=judge_latency_ms,
            eval_errors=errors,
            diagnostics=diag,
        ),
        state,
        eligible,
    )


def evaluate_case(
    case: GoldenEvalCase,
    graph: Any,
    mode: RetrievalMode,
    faithfulness_metric: FaithfulnessMetric,
    relevancy_metric: AnswerRelevancyMetric,
) -> EvalCaseResult:
    """Run one golden case through the real agent and score it with DeepEval."""
    result, _, _ = _evaluate_case_internal(
        case=case,
        graph=graph,
        mode=mode,
        faithfulness_metric=faithfulness_metric,
        relevancy_metric=relevancy_metric,
    )
    return result


def evaluate_cases_with_recovery(
    cases: list[GoldenEvalCase],
    graph: Any,
    mode: RetrievalMode,
    faithfulness_metric: FaithfulnessMetric,
    relevancy_metric: AnswerRelevancyMetric,
    pause_s: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[EvalCaseResult]:
    """Run all cases once, then perform at most one recovery pass for transient failures."""
    pass1_records: list[tuple[GoldenEvalCase, EvalCaseResult, AgentState | None, bool]] = []

    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] Evaluating {case.id} ({mode})...", flush=True)
        res, state, eligible = _evaluate_case_internal(
            case=case,
            graph=graph,
            mode=mode,
            faithfulness_metric=faithfulness_metric,
            relevancy_metric=relevancy_metric,
        )
        pass1_records.append((case, res, state, eligible))
        status_note = f" errors={res.eval_errors}" if res.eval_errors else ""
        print(
            f"[{idx}/{len(cases)}] {case.id} done: "
            f"abstained={res.actual_abstention}, "
            f"faithfulness={res.faithfulness_score}, "
            f"relevancy={res.answer_relevancy_score}, "
            f"answer_ms={res.answer_latency_ms}{status_note}",
            flush=True,
        )
        if pause_s > 0 and idx < len(cases):
            sleep_fn(pause_s)

    final_results: list[EvalCaseResult] = []
    for case, res, state, eligible in pass1_records:
        if not eligible:
            final_results.append(res)
            continue

        orig_diag = res.diagnostics or CaseDiagnostics(case_id=case.id)
        print(
            f"[RECOVERY] Retrying {case.id} (failed_operation={orig_diag.failed_operation}, "
            f"status={orig_diag.http_status_code})...",
            flush=True,
        )
        if pause_s > 0:
            sleep_fn(pause_s)

        if state is None:
            recovered_res, _, _ = _evaluate_case_internal(
                case=case,
                graph=graph,
                mode=mode,
                faithfulness_metric=faithfulness_metric,
                relevancy_metric=relevancy_metric,
            )
            rec_attempts = (orig_diag.attempts or 1) + (
                recovered_res.diagnostics.attempts if recovered_res.diagnostics else 1
            )
            if not recovered_res.eval_errors:
                recovered_res.diagnostics = CaseDiagnostics(
                    case_id=case.id,
                    failed_operation=orig_diag.failed_operation,
                    http_status_code=orig_diag.http_status_code,
                    attempts=rec_attempts,
                    recovery_status="recovered",
                    final_error_reason=None,
                )
            else:
                recovered_res.diagnostics = CaseDiagnostics(
                    case_id=case.id,
                    failed_operation=orig_diag.failed_operation,
                    http_status_code=(
                        recovered_res.diagnostics.http_status_code
                        if recovered_res.diagnostics
                        else orig_diag.http_status_code
                    ),
                    attempts=rec_attempts,
                    recovery_status="failed",
                    final_error_reason="; ".join(recovered_res.eval_errors),
                )
            final_results.append(recovered_res)
            continue

        # Agent succeeded in Pass 1: retry only the missing metric(s) using original answer/context
        retrieval_context = [doc.text for doc in state.retrieved_docs]
        (
            f_score,
            f_reason,
            r_score,
            r_reason,
            extra_judge_ms,
            errors,
            _op,
            new_code,
            new_attempts,
            _is_tr,
        ) = _measure_metrics(
            case=case,
            answer=state.answer,
            retrieval_context=retrieval_context,
            faithfulness_metric=faithfulness_metric,
            relevancy_metric=relevancy_metric,
            existing_faithfulness=(res.faithfulness_score, res.faithfulness_reason),
            existing_relevancy=(res.answer_relevancy_score, res.answer_relevancy_reason),
        )
        total_attempts = (orig_diag.attempts or 1) + new_attempts
        recovered_res = res.model_copy(
            update={
                "faithfulness_score": f_score,
                "faithfulness_reason": f_reason,
                "answer_relevancy_score": r_score,
                "answer_relevancy_reason": r_reason,
                "judge_latency_ms": res.judge_latency_ms + extra_judge_ms,
                "eval_errors": errors,
                "diagnostics": CaseDiagnostics(
                    case_id=case.id,
                    failed_operation=orig_diag.failed_operation,
                    http_status_code=new_code if errors and new_code is not None else orig_diag.http_status_code,
                    attempts=total_attempts,
                    recovery_status="recovered" if not errors else "failed",
                    final_error_reason="; ".join(errors) if errors else None,
                ),
            }
        )
        final_results.append(recovered_res)

    return final_results


def run_benchmark(
    settings: Settings,
    mode: RetrievalMode,
    dataset_path: Path = Path("data/golden_eval.json"),
    case_id: str | None = None,
    limit: int | None = None,
    pause_s: float = 0.5,
) -> EvalReportSummary:
    """Execute full or partial benchmark using the real pipeline and Gemini judge."""
    all_cases = load_and_validate_dataset(dataset_path, settings.runbooks_dir)
    selected = all_cases
    if case_id is not None:
        selected = [c for c in all_cases if c.id == case_id]
        if not selected:
            raise DatasetValidationError(f"Case ID '{case_id}' not found.")
    elif limit is not None:
        selected = all_cases[:limit]

    from qdrant_client import QdrantClient

    client = QdrantClient(url=settings.qdrant_url)
    embedder = FastEmbedder(
        dense_model=settings.dense_model,
        sparse_model=settings.sparse_model,
    )
    reranker = FlashRankReranker(model_name=settings.rerank_model)
    retriever = Retriever(
        settings=settings,
        client=client,
        embedder=embedder,
        reranker=reranker,
    )

    llm = create_eval_llm(settings=settings)
    judge_llm = GeminiDeepEvalJudge(llm=llm, model_name=settings.gemini_model)
    faithfulness_metric = FaithfulnessMetric(
        threshold=FAITHFULNESS_THRESHOLD,
        model=judge_llm,
        async_mode=False,
        include_reason=True,
    )
    relevancy_metric = AnswerRelevancyMetric(
        threshold=RELEVANCY_THRESHOLD,
        model=judge_llm,
        async_mode=False,
        include_reason=True,
    )

    graph = build_graph(
        retriever=retriever,
        llm=llm,
        model_name=settings.gemini_model,
    )

    warm_up_retriever(retriever, mode=mode)

    results = evaluate_cases_with_recovery(
        cases=selected,
        graph=graph,
        mode=mode,
        faithfulness_metric=faithfulness_metric,
        relevancy_metric=relevancy_metric,
        pause_s=pause_s,
    )

    return aggregate_results(
        cases=results,
        mode=mode,
        warmup_performed=True,
        model_name=settings.gemini_model,
        judge_model_name=settings.gemini_model,
    )


def save_reports(
    summary: EvalReportSummary,
    mode: RetrievalMode,
    output_path: Path | None = None,
    is_partial: bool = False,
) -> list[Path]:
    """Persist mode-specific report and PLAN.md's evals/report.json cleanly."""
    written: list[Path] = []
    payload = summary.model_dump_json(indent=2)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")
        written.append(output_path)
        return written

    reports_dir = Path("evals/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    if is_partial:
        smoke_path = reports_dir / f"smoke_{mode}_report.json"
        smoke_path.write_text(payload, encoding="utf-8")
        written.append(smoke_path)
        return written

    mode_path = reports_dir / f"{mode}_report.json"
    mode_path.write_text(payload, encoding="utf-8")
    written.append(mode_path)

    latest_path = Path("evals/report.json")
    latest_path.write_text(payload, encoding="utf-8")
    written.append(latest_path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run KubeGuide DeepEval benchmark.")
    parser.add_argument(
        "--mode",
        choices=["hybrid_rerank", "dense_only"],
        default="hybrid_rerank",
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/golden_eval.json"))
    parser.add_argument("--case-id", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pause-s", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--no-gate-exit",
        action="store_true",
        help="Always exit 0 even if CI quality gate fails (report still records pass/fail).",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    summary = run_benchmark(
        settings=settings,
        mode=args.mode,
        dataset_path=args.dataset,
        case_id=args.case_id,
        limit=args.limit,
        pause_s=args.pause_s,
    )
    is_partial = args.case_id is not None or args.limit is not None
    paths = save_reports(
        summary=summary,
        mode=args.mode,
        output_path=args.output,
        is_partial=is_partial,
    )

    if summary.gate.passed:
        print("[EVAL_SUCCESS] Golden evaluation quality gate PASSED.", flush=True)
    else:
        if summary.total_evaluation_failures > 0:
            print(
                f"[PROVIDER_FAILURE] Evaluation recorded {summary.total_evaluation_failures} "
                "failed or ungraded cases.",
                flush=True,
            )
        else:
            print(
                "[QUALITY_THRESHOLD_FAILURE] Golden evaluation failed quality thresholds.",
                flush=True,
            )

    print(
        json.dumps(
            {
                "mode": summary.mode,
                "total_cases": summary.total_cases,
                "mean_faithfulness": summary.mean_faithfulness,
                "mean_answer_relevancy": summary.mean_answer_relevancy,
                "correct_abstentions": summary.correct_abstentions,
                "expected_source_hit_at_4": summary.expected_source_hit_at_4,
                "mean_answer_latency_ms": summary.mean_answer_latency_ms,
                "median_answer_latency_ms": summary.median_answer_latency_ms,
                "p95_answer_latency_ms": summary.p95_answer_latency_ms,
                "total_evaluation_failures": summary.total_evaluation_failures,
                "recovery_attempted_cases": summary.recovery_attempted_cases,
                "recovered_cases": summary.recovered_cases,
                "gate_passed": summary.gate.passed,
                "failure_reasons": summary.gate.failure_reasons,
                "reports": [str(p) for p in paths],
            },
            indent=2,
        )
    )

    if not args.no_gate_exit and not is_partial and not summary.gate.passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
