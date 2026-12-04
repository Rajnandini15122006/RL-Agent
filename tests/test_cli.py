"""CLI tests covering Section 22 entry points."""

from __future__ import annotations

import json
from pathlib import Path

from coding_rl import analyze_failures, compare, security_audit


def test_security_audit_cli() -> None:
    rc = security_audit.main(["--benchmark", "benchmarks/test"])
    assert rc == 0


def test_compare_and_analyze_failures_cli(tmp_path: Path) -> None:
    rep_base = {
        "summary": {
            "label": "base",
            "split": "test",
            "n": 2,
            "pass_at_1": 0.5,
            "mean_test_pass_fraction": 0.5,
            "compile_success_rate": 1.0,
            "timeout_rate": 0.0,
            "mean_total_tokens": 50,
            "mean_total_latency": 0.1,
            "mean_reward": 0.5,
            "failure_distribution": {"passed": 1, "assertion_failure": 1},
            "by_category": {"algorithmic": {"n": 2, "pass_at_1": 0.5}},
            "by_difficulty": {"easy": {"n": 2, "pass_at_1": 0.5}},
        },
        "rows": [
            {"task_id": "t1", "category": "algorithmic", "difficulty": "easy", "outcome": "passed", "passed": True, "stderr_category": "none", "tests_passed": 2, "total_tests": 2},
            {"task_id": "t2", "category": "algorithmic", "difficulty": "easy", "outcome": "assertion_failure", "passed": False, "stderr_category": "assertion_error", "tests_passed": 0, "total_tests": 2, "stderr": "AssertionError"},
        ],
    }
    rep_rl = {
        "summary": {**rep_base["summary"], "label": "rlhf", "pass_at_1": 1.0, "mean_test_pass_fraction": 1.0, "mean_reward": 1.0, "failure_distribution": {"passed": 2}},
        "rows": [rep_base["rows"][0], {**rep_base["rows"][1], "outcome": "passed", "passed": True, "tests_passed": 2}],
    }
    p_base = tmp_path / "base.json"
    p_rl = tmp_path / "rlhf.json"
    p_base.write_text(json.dumps(rep_base), encoding="utf-8")
    p_rl.write_text(json.dumps(rep_rl), encoding="utf-8")

    out_cmp = tmp_path / "cmp.json"
    plots_dir = tmp_path / "plots"
    assert compare.main(["--models", str(p_base), str(p_rl), "--split", "test", "--plots-dir", str(plots_dir), "--out", str(out_cmp)]) == 0
    assert json.loads(out_cmp.read_text(encoding="utf-8"))["pass_at_1_delta"] == 0.5
    assert len(list(plots_dir.glob("*.png"))) == 10

    out_fail = tmp_path / "failures.json"
    assert analyze_failures.main(["--run", str(p_base), "--out", str(out_fail)]) == 0
    assert json.loads(out_fail.read_text(encoding="utf-8"))["total_failures"] == 1
