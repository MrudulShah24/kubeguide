from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from evals.run_eval import EvalReportSummary


@dataclass(frozen=True)
class ComparisonRow:
    """Single row comparing dense_only vs hybrid_rerank."""

    metric: str
    dense_only: str
    hybrid_rerank: str
    delta: str


def _fmt_float(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def _fmt_delta(dense_val: float | None, hybrid_val: float | None, decimals: int = 4, suffix: str = "") -> str:
    if dense_val is None or hybrid_val is None:
        return "N/A"
    diff = hybrid_val - dense_val
    return f"{diff:+.{decimals}f}{suffix}"


def compare_reports(
    dense_path: Path,
    hybrid_path: Path,
) -> list[ComparisonRow]:
    """Compare saved dense_only and hybrid_rerank benchmark JSON reports."""
    dense = EvalReportSummary.model_validate_json(dense_path.read_text(encoding="utf-8"))
    hybrid = EvalReportSummary.model_validate_json(hybrid_path.read_text(encoding="utf-8"))

    dense_abs_acc = (
        dense.correct_abstentions / dense.unanswerable_cases
        if dense.unanswerable_cases
        else 0.0
    )
    hybrid_abs_acc = (
        hybrid.correct_abstentions / hybrid.unanswerable_cases
        if hybrid.unanswerable_cases
        else 0.0
    )

    return [
        ComparisonRow(
            metric="Faithfulness",
            dense_only=_fmt_float(dense.mean_faithfulness),
            hybrid_rerank=_fmt_float(hybrid.mean_faithfulness),
            delta=_fmt_delta(dense.mean_faithfulness, hybrid.mean_faithfulness),
        ),
        ComparisonRow(
            metric="Answer Relevancy",
            dense_only=_fmt_float(dense.mean_answer_relevancy),
            hybrid_rerank=_fmt_float(hybrid.mean_answer_relevancy),
            delta=_fmt_delta(dense.mean_answer_relevancy, hybrid.mean_answer_relevancy),
        ),
        ComparisonRow(
            metric="Expected-Source Hit@4",
            dense_only=_fmt_float(dense.expected_source_hit_at_4),
            hybrid_rerank=_fmt_float(hybrid.expected_source_hit_at_4),
            delta=_fmt_delta(dense.expected_source_hit_at_4, hybrid.expected_source_hit_at_4),
        ),
        ComparisonRow(
            metric="Abstention Accuracy",
            dense_only=f"{dense.correct_abstentions}/{dense.unanswerable_cases} ({dense_abs_acc:.2f})",
            hybrid_rerank=f"{hybrid.correct_abstentions}/{hybrid.unanswerable_cases} ({hybrid_abs_acc:.2f})",
            delta=_fmt_delta(dense_abs_acc, hybrid_abs_acc, decimals=2),
        ),
        ComparisonRow(
            metric="Answerable Coverage",
            dense_only=_fmt_float(dense.answerable_case_coverage),
            hybrid_rerank=_fmt_float(hybrid.answerable_case_coverage),
            delta=_fmt_delta(dense.answerable_case_coverage, hybrid.answerable_case_coverage),
        ),
        ComparisonRow(
            metric="Average Latency (ms)",
            dense_only=_fmt_float(dense.mean_answer_latency_ms, 1),
            hybrid_rerank=_fmt_float(hybrid.mean_answer_latency_ms, 1),
            delta=_fmt_delta(dense.mean_answer_latency_ms, hybrid.mean_answer_latency_ms, 1, " ms"),
        ),
        ComparisonRow(
            metric="Median Latency (ms)",
            dense_only=_fmt_float(dense.median_answer_latency_ms, 1),
            hybrid_rerank=_fmt_float(hybrid.median_answer_latency_ms, 1),
            delta=_fmt_delta(dense.median_answer_latency_ms, hybrid.median_answer_latency_ms, 1, " ms"),
        ),
        ComparisonRow(
            metric="P95 Latency (ms)",
            dense_only=_fmt_float(dense.p95_answer_latency_ms, 1),
            hybrid_rerank=_fmt_float(hybrid.p95_answer_latency_ms, 1),
            delta=_fmt_delta(dense.p95_answer_latency_ms, hybrid.p95_answer_latency_ms, 1, " ms"),
        ),
    ]


def format_comparison_table(rows: list[ComparisonRow]) -> str:
    """Format comparison rows as a clean Markdown table."""
    lines = [
        "| Metric | dense_only | hybrid_rerank | Delta (hybrid - dense) |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r.metric} | {r.dense_only} | {r.hybrid_rerank} | {r.delta} |")
    lines.append("")
    lines.append(
        "_Warmup methodology: both modes preload FastEmbed/FlashRank models and "
        "execute one warmup retrieval query before timing the 12 evaluation cases._"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare dense_only vs hybrid_rerank reports.")
    parser.add_argument(
        "--dense",
        type=Path,
        default=Path("evals/reports/dense_only_report.json"),
    )
    parser.add_argument(
        "--hybrid",
        type=Path,
        default=Path("evals/reports/hybrid_rerank_report.json"),
    )
    args = parser.parse_args(argv)

    rows = compare_reports(args.dense, args.hybrid)
    print(format_comparison_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
