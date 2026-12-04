"""Evaluation and failure-analysis package."""

from evaluation.evaluator import (
    aggregate_multi_seed,
    analyze_failures,
    compare_reports,
    evaluate_agent,
    summarize_rows,
)

__all__ = [
    "aggregate_multi_seed",
    "analyze_failures",
    "compare_reports",
    "evaluate_agent",
    "summarize_rows",
]
