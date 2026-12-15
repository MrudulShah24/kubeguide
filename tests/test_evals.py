from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.compare_modes import compare_reports, format_comparison_table
from evals.run_eval import (
    DatasetValidationError,
    EvalCaseResult,
    GoldenEvalCase,
    aggregate_results,
    evaluate_case,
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
