from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.compare_modes import compare_reports, format_comparison_table
from evals.run_eval import (
    FAITHFULNESS_THRESHOLD,
    RELEVANCY_THRESHOLD,
    REQUIRED_UNANSWERABLE_ABSTENTIONS,
    DatasetValidationError,
    EvalCaseResult,
    GoldenEvalCase,
    aggregate_results,
    evaluate_case,
    evaluate_cases_with_recovery,
    evaluate_gate,
    load_and_validate_dataset,
)


def _make_case_result(
    case_id: str,
    should_abstain: bool = False,
    actual_abstained: bool = False,
    faithfulness: float | None = 0.9,
    relevancy: float | None = 0.85,
    expected_sources: list[str] | None = None,
    retrieved_sources: list[str] | None = None,
    latency_ms: int = 1000,
    eval_errors: list[str] | None = None,
) -> EvalCaseResult:
    exp_src = [] if should_abstain else (expected_sources or ["oomkilled.md"])
    ret_src = retrieved_sources if retrieved_sources is not None else ["oomkilled.md"]
    return EvalCaseResult(
        id=case_id,
        question=f"Question {case_id}",
        mode="hybrid_rerank",
        answer="Abstained" if actual_abstained else "Answer",
        expected_facts=[] if should_abstain else ["Fact 1"],
        expected_sources=exp_src,
        retrieved_sources=ret_src,
        citations=[],
        faithfulness_score=None if should_abstain else faithfulness,
        answer_relevancy_score=None if should_abstain else relevancy,
        faithfulness_reason=None if should_abstain else "ok",
        answer_relevancy_reason=None if should_abstain else "ok",
        expected_abstention=should_abstain,
        actual_abstention=actual_abstained,
        rewritten_query=None,
        answer_latency_ms=latency_ms,
        judge_latency_ms=0 if should_abstain else 500,
        eval_errors=eval_errors or [],
    )


def _twelve_cases(
    faithfulness: float = 0.90,
    relevancy: float = 0.85,
    unanswerable_abstained: tuple[bool, bool] = (True, True),
) -> list[EvalCaseResult]:
    cases = [
        _make_case_result(
            f"KG-{i:02d}",
            faithfulness=faithfulness,
            relevancy=relevancy,
            latency_ms=800 + i * 50,
        )
        for i in range(1, 11)
    ]
    cases.append(
        _make_case_result(
            "KG-11",
            should_abstain=True,
            actual_abstained=unanswerable_abstained[0],
            latency_ms=600,
        )
    )
    cases.append(
        _make_case_result(
            "KG-12",
            should_abstain=True,
            actual_abstained=unanswerable_abstained[1],
            latency_ms=700,
        )
    )
    return cases


def test_real_golden_dataset_passes_validation() -> None:
    cases = load_and_validate_dataset(
        dataset_path=Path("data/golden_eval.json"),
        runbooks_dir=Path("data/runbooks"),
    )
    assert len(cases) == 12
    assert sum(1 for c in cases if not c.should_abstain) == 10
    assert sum(1 for c in cases if c.should_abstain) == 2


def test_dataset_validation_rejects_inconsistent_datasets(tmp_path: Path) -> None:
    runbooks = tmp_path / "runbooks"
    runbooks.mkdir()
    (runbooks / "a.md").write_text("# A\n", encoding="utf-8")

    # Wrong count / missing file / non-empty unanswerable facts
    bad_path = tmp_path / "golden_eval.json"
    bad_path.write_text(
        json.dumps(
            [
                {
                    "id": "KG-01",
                    "question": "Q1",
                    "expected_facts": ["f1"],
                    "expected_sources": ["missing.md"],
                    "should_abstain": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError):
        load_and_validate_dataset(bad_path, runbooks)


def test_gate_passes_when_thresholds_exact() -> None:
    summary = aggregate_results(
        _twelve_cases(faithfulness=0.85, relevancy=0.80, unanswerable_abstained=(True, True)),
        mode="hybrid_rerank",
        warmup_performed=True,
    )
    gate = evaluate_gate(summary)
    assert gate.passed is True
    assert summary.mean_faithfulness == pytest.approx(0.85)
    assert summary.mean_answer_relevancy == pytest.approx(0.80)
    assert summary.correct_abstentions == 2


def test_gate_fails_when_faithfulness_below_threshold() -> None:
    cases = _twelve_cases(faithfulness=0.85, relevancy=0.85)
    cases[0] = _make_case_result("KG-01", faithfulness=0.84, relevancy=0.85)
    summary = aggregate_results(cases, mode="hybrid_rerank", warmup_performed=True)
    gate = evaluate_gate(summary)
    assert gate.passed is False
    assert any("faithfulness" in r.lower() for r in gate.failure_reasons)


def test_gate_fails_when_relevancy_below_threshold() -> None:
    cases = _twelve_cases(faithfulness=0.90, relevancy=0.80)
    cases[0] = _make_case_result("KG-01", faithfulness=0.90, relevancy=0.79)
    summary = aggregate_results(cases, mode="hybrid_rerank", warmup_performed=True)
    gate = evaluate_gate(summary)
    assert gate.passed is False
    assert any("relevancy" in r.lower() for r in gate.failure_reasons)


def test_gate_fails_on_incorrect_abstention() -> None:
    summary = aggregate_results(
        _twelve_cases(faithfulness=0.95, relevancy=0.95, unanswerable_abstained=(True, False)),
        mode="hybrid_rerank",
        warmup_performed=True,
    )
    gate = evaluate_gate(summary)
    assert gate.passed is False
    assert summary.correct_abstentions == 1
    assert summary.incorrect_abstentions == 1


def test_unexpected_answerable_abstention_scores_zero_and_is_not_excluded() -> None:
    cases = _twelve_cases(faithfulness=0.90, relevancy=0.90)
    # 2 unexpected abstentions lower mean from 0.90 to (8 * 0.90 + 2 * 0.0) / 10 = 0.72
    cases[0] = _make_case_result(
        "KG-01",
        should_abstain=False,
        actual_abstained=True,
        faithfulness=0.0,
        relevancy=0.0,
    )
    cases[1] = _make_case_result(
        "KG-02",
        should_abstain=False,
        actual_abstained=True,
        faithfulness=0.0,
        relevancy=0.0,
    )
    summary = aggregate_results(cases, mode="hybrid_rerank", warmup_performed=True)
    gate = evaluate_gate(summary)

    assert summary.answerable_case_coverage == pytest.approx(0.8)
    assert summary.unexpected_answerable_abstentions == 2
    assert summary.mean_faithfulness == pytest.approx(0.72)
    assert gate.passed is False


def test_gate_fails_on_missing_judge_scores_incomplete_eval_or_provider_errors() -> None:
    missing_score = _twelve_cases()
    missing_score[0] = _make_case_result("KG-01", faithfulness=None, relevancy=0.9)
    gate_missing = evaluate_gate(aggregate_results(missing_score, "hybrid_rerank", True))
    assert gate_missing.passed is False

    incomplete = _twelve_cases()[:11]
    gate_incomplete = evaluate_gate(aggregate_results(incomplete, "hybrid_rerank", True))
    assert gate_incomplete.passed is False

    errored = _twelve_cases()
    errored[0] = _make_case_result("KG-01", eval_errors=["Gemini 503 exhausted"])
    gate_err = evaluate_gate(aggregate_results(errored, "hybrid_rerank", True))
    assert gate_err.passed is False


def test_compare_modes_builds_comparison_table(tmp_path: Path) -> None:
    dense_report = aggregate_results(
        _twelve_cases(faithfulness=0.80, relevancy=0.75),
        mode="dense_only",
        warmup_performed=True,
    )
    hybrid_report = aggregate_results(
        _twelve_cases(faithfulness=0.92, relevancy=0.88),
        mode="hybrid_rerank",
        warmup_performed=True,
    )

    dense_path = tmp_path / "dense_only_report.json"
    hybrid_path = tmp_path / "hybrid_rerank_report.json"
    dense_path.write_text(dense_report.model_dump_json(indent=2), encoding="utf-8")
    hybrid_path.write_text(hybrid_report.model_dump_json(indent=2), encoding="utf-8")

    comparison = compare_reports(dense_path, hybrid_path)
    table = format_comparison_table(comparison)

    assert "Faithfulness" in table
    assert "Answer Relevancy" in table
    assert "Hit@4" in table
    assert "0.8000" in table
    assert "0.9200" in table
    assert "+0.1200" in table


def test_evaluate_case_collects_retrieval_context_and_handles_judge_error() -> None:
    from app.graph import GradeDecision, GroundedAnswer, RouteDecision, build_graph
    from app.schemas import RetrievedChunk

    class _FakeRet:
        def retrieve(self, query: str, mode: str = "hybrid_rerank") -> list[RetrievedChunk]:
            return [
                RetrievedChunk(
                    source="oomkilled.md",
                    section="Exit Code 137",
                    text="Exit 137 alone cannot establish memory exhaustion.",
                    score=0.98,
                )
            ]

    class _FakeLLM:
        def route_query(self, question: str) -> RouteDecision:
            return RouteDecision(route="retrieve")

        def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision:
            return GradeDecision(relevant=True)

        def rewrite_query(self, question: str) -> str:
            return question

        def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer:
            return GroundedAnswer(
                answer="Exit 137 alone does not prove OOMKilled.",
                evidence_ids=["E1"],
            )

    class _MetricOk:
        def __init__(self, score: float, reason: str) -> None:
            self.score = score
            self.reason = reason

        def measure(self, test_case: object) -> None:
            assert getattr(test_case, "retrieval_context") == [
                "Exit 137 alone cannot establish memory exhaustion."
            ]

    class _MetricFail:
        score = None
        reason = None

        def measure(self, test_case: object) -> None:
            raise RuntimeError("judge quota exceeded")

    graph = build_graph(retriever=_FakeRet(), llm=_FakeLLM())
    case = GoldenEvalCase(
        id="KG-01",
        question="Does exit 137 prove OOM?",
        expected_facts=["Exit 137 alone does not establish memory exhaustion."],
        expected_sources=["oomkilled.md"],
        should_abstain=False,
    )

    ok_res = evaluate_case(case, graph, "hybrid_rerank", _MetricOk(0.95, "faithful"), _MetricOk(0.9, "relevant"))
    assert ok_res.faithfulness_score == pytest.approx(0.95)
    assert ok_res.answer_relevancy_score == pytest.approx(0.9)
    assert ok_res.eval_errors == []

    err_res = evaluate_case(case, graph, "hybrid_rerank", _MetricOk(0.95, "faithful"), _MetricFail())
    assert err_res.answer_relevancy_score is None
    assert any("AnswerRelevancyMetric failed" in e for e in err_res.eval_errors)


def test_recovery_pass_skips_successful_and_low_scoring_cases() -> None:
    from app.graph import GradeDecision, GroundedAnswer, RouteDecision, build_graph
    from app.schemas import ExternalServiceError, RetrievedChunk

    agent_calls: list[str] = []

    class _Ret:
        def retrieve(self, query: str, mode: str = "hybrid_rerank") -> list[RetrievedChunk]:
            return [RetrievedChunk(source="oomkilled.md", section="Exit Code 137", text="fact", score=0.9)]

    class _LLM:
        def route_query(self, question: str) -> RouteDecision:
            agent_calls.append(question)
            return RouteDecision(route="retrieve")

        def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision:
            return GradeDecision(relevant=True)

        def rewrite_query(self, question: str) -> str:
            return question

        def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer:
            return GroundedAnswer(answer="Answer", evidence_ids=["E1"])

    class _LowScoreMetric:
        def __init__(self) -> None:
            self.calls = 0
            self.score = 0.2
            self.reason = "low score"

        def measure(self, test_case: object) -> None:
            self.calls += 1

    graph = build_graph(retriever=_Ret(), llm=_LLM())
    f_metric = _LowScoreMetric()
    r_metric = _LowScoreMetric()
    cases = [
        GoldenEvalCase(
            id="KG-01",
            question="Q1",
            expected_facts=["f1"],
            expected_sources=["oomkilled.md"],
            should_abstain=False,
        ),
        GoldenEvalCase(
            id="KG-02",
            question="Q2",
            expected_facts=["f2"],
            expected_sources=["oomkilled.md"],
            should_abstain=False,
        ),
    ]

    results = evaluate_cases_with_recovery(
        cases=cases,
        graph=graph,
        mode="hybrid_rerank",
        faithfulness_metric=f_metric,  # type: ignore[arg-type]
        relevancy_metric=r_metric,  # type: ignore[arg-type]
        pause_s=0.0,
        sleep_fn=lambda _: None,
    )

    assert len(agent_calls) == 2
    assert f_metric.calls == 2
    assert r_metric.calls == 2
    assert all(r.diagnostics.recovery_status == "not_needed" for r in results)
    assert all(r.faithfulness_score == pytest.approx(0.2) for r in results)


def test_recovery_pass_retries_only_missing_metric_or_transient_agent_failure() -> None:
    from app.graph import GradeDecision, GroundedAnswer, RouteDecision, build_graph
    from app.schemas import ExternalServiceError, RetrievedChunk

    agent_attempts_by_q: dict[str, int] = {}

    class _Ret:
        def retrieve(self, query: str, mode: str = "hybrid_rerank") -> list[RetrievedChunk]:
            return [RetrievedChunk(source="oomkilled.md", section="Exit Code 137", text="fact", score=0.9)]

    class _LLM:
        def route_query(self, question: str) -> RouteDecision:
            agent_attempts_by_q[question] = agent_attempts_by_q.get(question, 0) + 1
            if question == "Q-agent-fail" and agent_attempts_by_q[question] == 1:
                raise ExternalServiceError(
                    "Gemini structured call failed: ServerError",
                    operation="route_query",
                    status_code=503,
                    attempts=6,
                    error_category="transient_provider",
                )
            return RouteDecision(route="retrieve")

        def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision:
            return GradeDecision(relevant=True)

        def rewrite_query(self, question: str) -> str:
            return question

        def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer:
            return GroundedAnswer(answer=f"Answer for {question}", evidence_ids=["E1"])

    class _FaithMetric:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.score: float | None = 0.95
            self.reason: str | None = "ok"

        def measure(self, test_case: object) -> None:
            self.calls.append(getattr(test_case, "input"))
            self.score = 0.95

    class _RelMetric:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.score: float | None = None
            self.reason: str | None = None
            self._failed_once = False

        def measure(self, test_case: object) -> None:
            q = getattr(test_case, "input")
            self.calls.append(q)
            if q == "Q-judge-fail" and not self._failed_once:
                self._failed_once = True
                raise ExternalServiceError(
                    "Gemini structured call failed: ServerError",
                    operation="judge.answer_relevancy",
                    status_code=503,
                    attempts=6,
                    error_category="transient_provider",
                )
            self.score = 0.90
            self.reason = "recovered"

    graph = build_graph(retriever=_Ret(), llm=_LLM())
    f_metric = _FaithMetric()
    r_metric = _RelMetric()

    cases = [
        GoldenEvalCase(
            id="KG-01",
            question="Q-agent-fail",
            expected_facts=["f1"],
            expected_sources=["oomkilled.md"],
            should_abstain=False,
        ),
        GoldenEvalCase(
            id="KG-02",
            question="Q-judge-fail",
            expected_facts=["f2"],
            expected_sources=["oomkilled.md"],
            should_abstain=False,
        ),
    ]

    results = evaluate_cases_with_recovery(
        cases=cases,
        graph=graph,
        mode="hybrid_rerank",
        faithfulness_metric=f_metric,  # type: ignore[arg-type]
        relevancy_metric=r_metric,  # type: ignore[arg-type]
        pause_s=0.0,
        sleep_fn=lambda _: None,
    )

    by_id = {r.id: r for r in results}
    # KG-01 recovered on agent re-run
    assert by_id["KG-01"].faithfulness_score == pytest.approx(0.95)
    assert by_id["KG-01"].answer_relevancy_score == pytest.approx(0.90)
    assert by_id["KG-01"].diagnostics.recovery_status == "recovered"
    assert by_id["KG-01"].diagnostics.http_status_code == 503

    # KG-02 kept original answer and did NOT rerun agent or faithfulness metric
    assert agent_attempts_by_q["Q-judge-fail"] == 1
    assert f_metric.calls.count("Q-judge-fail") == 1
    assert r_metric.calls.count("Q-judge-fail") == 2
    assert by_id["KG-02"].answer_relevancy_score == pytest.approx(0.90)
    assert by_id["KG-02"].diagnostics.recovery_status == "recovered"


def test_persistent_failure_after_recovery_fails_gate_and_thresholds_unchanged() -> None:
    from app.graph import GradeDecision, GroundedAnswer, RouteDecision, build_graph
    from app.schemas import ExternalServiceError, RetrievedChunk

    assert FAITHFULNESS_THRESHOLD == pytest.approx(0.85)
    assert RELEVANCY_THRESHOLD == pytest.approx(0.80)
    assert REQUIRED_UNANSWERABLE_ABSTENTIONS == 2

    class _Ret:
        def retrieve(self, query: str, mode: str = "hybrid_rerank") -> list[RetrievedChunk]:
            return [RetrievedChunk(source="oomkilled.md", section="Exit Code 137", text="fact", score=0.9)]

    class _AlwaysFailLLM:
        def route_query(self, question: str) -> RouteDecision:
            raise ExternalServiceError(
                "Gemini structured call failed: ServerError",
                operation="route_query",
                status_code=503,
                attempts=6,
                error_category="transient_provider",
            )

        def grade_documents(self, question: str, docs: list[RetrievedChunk]) -> GradeDecision:
            return GradeDecision(relevant=True)

        def rewrite_query(self, question: str) -> str:
            return question

        def generate_answer(self, question: str, docs: list[RetrievedChunk]) -> GroundedAnswer:
            return GroundedAnswer(answer="x", evidence_ids=["E1"])

    class _MetricOk:
        score = 1.0
        reason = "ok"

        def measure(self, test_case: object) -> None:
            return None

    graph = build_graph(retriever=_Ret(), llm=_AlwaysFailLLM())
    case = GoldenEvalCase(
        id="KG-03",
        question="Q3",
        expected_facts=["f3"],
        expected_sources=["oomkilled.md"],
        should_abstain=False,
    )
    results = evaluate_cases_with_recovery(
        cases=[case],
        graph=graph,
        mode="hybrid_rerank",
        faithfulness_metric=_MetricOk(),  # type: ignore[arg-type]
        relevancy_metric=_MetricOk(),  # type: ignore[arg-type]
        pause_s=0.0,
        sleep_fn=lambda _: None,
    )
    assert results[0].diagnostics.recovery_status == "failed"
    assert results[0].diagnostics.http_status_code == 503
    assert results[0].eval_errors

    summary = aggregate_results(results, mode="hybrid_rerank", warmup_performed=True)
    gate = evaluate_gate(summary)
    assert gate.passed is False
