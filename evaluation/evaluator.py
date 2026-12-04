"""Fixed-protocol pass@1 evaluation, failure analysis, and model comparison (Sections 5, 6, 15)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from agent.coding_agent import AgentAttemptResult, CodingAgent, SelfCorrectionTrace
from benchmarks.schema import CodingTask


def _classify_attempt_failure(attempt: AgentAttemptResult) -> str:
    if not attempt.extraction.extracted:
        return "extraction_failure"
    fb = attempt.feedback
    if fb is None:
        return "unknown"
    if fb.all_passed:
        return "passed"
    if fb.security_violation:
        return "security_violation"
    if fb.timeout:
        return "timeout_failure"
    if fb.resource_limit_hit:
        return "resource_limit_failure"
    if fb.compile_status != "passed":
        return "compile_failure"
    if fb.stderr_category == "assertion_error":
        return "assertion_failure"
    return "runtime_failure"


def _row_from_attempt(task: CodingTask, attempt: AgentAttemptResult, *, total_tokens: int | None = None, total_latency: float | None = None, num_attempts: int = 1) -> dict[str, Any]:
    fb = attempt.feedback
    outcome = _classify_attempt_failure(attempt)
    prompt_tok = attempt.generation.prompt_tokens
    comp_tok = attempt.generation.completion_tokens
    gen_time = attempt.generation.generation_time
    exec_time = fb.execution_time if fb else 0.0
    return {
        "task_id": task.task_id,
        "category": task.category,
        "difficulty": task.difficulty,
        "outcome": outcome,
        "passed": outcome == "passed",
        "extracted": attempt.extraction.extracted,
        "compiled": fb is not None and fb.compile_status == "passed",
        "runtime_ok": fb is not None and fb.runtime_status == "passed",
        "tests_passed": fb.tests_passed if fb else 0,
        "total_tests": fb.total_tests if fb else len(task.hidden_tests),
        "test_pass_fraction": fb.test_pass_fraction if fb else 0.0,
        "stderr_category": fb.stderr_category if fb else "extraction_error",
        "stderr": fb.stderr[:400] if fb else (attempt.extraction.error or ""),
        "reward": attempt.reward.reward,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "total_tokens": total_tokens if total_tokens is not None else (prompt_tok + comp_tok),
        "generation_time": gen_time,
        "execution_time": exec_time,
        "total_latency": total_latency if total_latency is not None else (gen_time + exec_time),
        "num_attempts": num_attempts,
    }


def summarize_rows(
    rows: list[dict[str, Any]],
    *,
    label: str,
    split: str,
    self_correction: bool = False,
) -> dict[str, Any]:
    """Compute aggregate correctness, failure, efficiency, and robustness metrics."""
    n = len(rows)
    if n == 0:
        return {"label": label, "split": split, "n": 0, "pass_at_1": 0.0}

    def rate(pred) -> float:
        return sum(1 for r in rows if pred(r)) / n

    fail_dist: dict[str, int] = {}
    for r in rows:
        out = r["outcome"]
        fail_dist[out] = fail_dist.get(out, 0) + 1

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_category[cat] = {
            "n": len(sub),
            "pass_at_1": sum(1 for r in sub if r["passed"]) / len(sub),
        }

    by_difficulty: dict[str, dict[str, Any]] = {}
    for diff in sorted({r["difficulty"] for r in rows}):
        sub = [r for r in rows if r["difficulty"] == diff]
        by_difficulty[diff] = {
            "n": len(sub),
            "pass_at_1": sum(1 for r in sub if r["passed"]) / len(sub),
        }

    return {
        "label": label,
        "split": split,
        "self_correction": self_correction,
        "n": n,
        "pass_at_1": rate(lambda r: r["passed"]),
        "full_task_success_rate": rate(lambda r: r["passed"]),
        "mean_test_pass_fraction": statistics.fmean(r["test_pass_fraction"] for r in rows),
        "compile_success_rate": rate(lambda r: r["compiled"]),
        "compile_failure_rate": rate(lambda r: r["outcome"] == "compile_failure"),
        "runtime_failure_rate": rate(lambda r: r["outcome"] == "runtime_failure"),
        "assertion_failure_rate": rate(lambda r: r["outcome"] == "assertion_failure"),
        "timeout_rate": rate(lambda r: r["outcome"] == "timeout_failure"),
        "extraction_failure_rate": rate(lambda r: r["outcome"] == "extraction_failure"),
        "resource_limit_rate": rate(lambda r: r["outcome"] == "resource_limit_failure"),
        "mean_reward": statistics.fmean(r["reward"] for r in rows),
        "mean_completion_tokens": statistics.fmean(r["completion_tokens"] for r in rows),
        "mean_total_tokens": statistics.fmean(r["total_tokens"] for r in rows),
        "mean_generation_time": statistics.fmean(r["generation_time"] for r in rows),
        "mean_execution_time": statistics.fmean(r["execution_time"] for r in rows),
        "mean_total_latency": statistics.fmean(r["total_latency"] for r in rows),
        "failure_distribution": fail_dist,
        "by_category": by_category,
        "by_difficulty": by_difficulty,
    }


def evaluate_agent(
    agent: CodingAgent,
    tasks: list[CodingTask],
    *,
    label: str = "model",
    split: str = "test",
    self_correction: bool = False,
    max_attempts: int = 3,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a coding agent under fixed deterministic generation settings."""
    rows: list[dict[str, Any]] = []
    for task in tasks:
        if not self_correction:
            attempt = agent.solve_single_shot(task)
            rows.append(_row_from_attempt(task, attempt))
        else:
            trace: SelfCorrectionTrace = agent.solve_with_self_correction(
                task, max_attempts=max_attempts
            )
            rows.append(
                _row_from_attempt(
                    task,
                    trace.final_attempt,
                    total_tokens=trace.total_tokens,
                    total_latency=trace.total_latency,
                    num_attempts=len(trace.attempts),
                )
            )

    summary = summarize_rows(rows, label=label, split=split, self_correction=self_correction)
    report = {"summary": summary, "rows": rows}
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def compare_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a side-by-side comparison across evaluated models or configurations."""
    entries = []
    for rep in reports:
        s = rep["summary"]
        entries.append(
            {
                "label": s["label"],
                "split": s["split"],
                "n": s["n"],
                "pass_at_1": s["pass_at_1"],
                "mean_test_pass_fraction": s["mean_test_pass_fraction"],
                "compile_success_rate": s["compile_success_rate"],
                "timeout_rate": s["timeout_rate"],
                "mean_total_tokens": s["mean_total_tokens"],
                "mean_total_latency": s["mean_total_latency"],
            }
        )
    delta_pass = None
    if len(entries) >= 2:
        delta_pass = entries[-1]["pass_at_1"] - entries[0]["pass_at_1"]
    return {"models": entries, "pass_at_1_delta": delta_pass}


def analyze_failures(report: dict[str, Any]) -> dict[str, Any]:
    """Group failing tasks by outcome and stderr category for diagnostics."""
    rows = report.get("rows", [])
    failing = [r for r in rows if not r.get("passed", False)]
    by_outcome: dict[str, list[dict[str, Any]]] = {}
    for r in failing:
        by_outcome.setdefault(r["outcome"], []).append(
            {
                "task_id": r["task_id"],
                "category": r["category"],
                "difficulty": r["difficulty"],
                "stderr_category": r["stderr_category"],
                "tests_passed": r["tests_passed"],
                "total_tests": r["total_tests"],
                "stderr": r.get("stderr", ""),
            }
        )
    return {
        "total_tasks": len(rows),
        "total_failures": len(failing),
        "failure_rate": len(failing) / max(len(rows), 1),
        "counts_by_outcome": {k: len(v) for k, v in by_outcome.items()},
        "failures": by_outcome,
    }


def aggregate_multi_seed(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean and standard deviation across multiple random seeds (Section 20)."""
    if not summaries:
        return {}
    metrics = ["pass_at_1", "mean_test_pass_fraction", "compile_success_rate", "mean_total_latency"]
    agg: dict[str, Any] = {"num_seeds": len(summaries)}
    for m in metrics:
        vals = [float(s[m]) for s in summaries if m in s]
        agg[m] = {
            "mean": statistics.fmean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        }
    return agg
