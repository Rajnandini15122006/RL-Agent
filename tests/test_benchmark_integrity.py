"""Benchmark schema, reference-solution solvability, and leakage prevention tests."""

from __future__ import annotations

import json
from pathlib import Path

from agent.prompts import build_single_shot_prompt
from benchmarks.schema import (
    VALID_CATEGORIES,
    VALID_DIFFICULTIES,
    check_split_leakage,
    load_all_splits,
)

ROOT = Path(__file__).resolve().parents[1]


def test_all_splits_load_and_have_no_leakage() -> None:
    splits = load_all_splits(ROOT / "benchmarks")
    assert len(splits["train"]) >= 20
    assert len(splits["val"]) >= 8
    assert len(splits["test"]) >= 12

    report = check_split_leakage(splits, jaccard_threshold=0.85)
    assert report.is_clean, f"Cross-split leakage detected: {report}"


def test_benchmark_covers_all_categories_and_difficulties() -> None:
    splits = load_all_splits(ROOT / "benchmarks")
    all_tasks = [t for tasks in splits.values() for t in tasks]
    assert {t.category for t in all_tasks} == set(VALID_CATEGORIES)
    assert {t.difficulty for t in all_tasks} == set(VALID_DIFFICULTIES)


def test_prompts_never_expose_hidden_tests() -> None:
    splits = load_all_splits(ROOT / "benchmarks")
    for tasks in splits.values():
        for task in tasks:
            pub = task.to_public_dict()
            assert "hidden_tests" not in pub
            prompt_blob = json.dumps(build_single_shot_prompt(task))
            for assertion in task.hidden_tests:
                assert assertion not in prompt_blob


def test_reference_solutions_pass_all_hidden_tests() -> None:
    splits = load_all_splits(ROOT / "benchmarks")
    refs = json.loads((ROOT / "benchmarks" / "reference_solutions.json").read_text(encoding="utf-8"))
    for tasks in splits.values():
        for task in tasks:
            assert task.task_id in refs
            ns: dict = {}
            exec(compile(refs[task.task_id], f"<{task.task_id}>", "exec"), ns)
            for test_src in task.hidden_tests:
                exec(compile(test_src, f"<{task.task_id}_test>", "exec"), dict(ns))
