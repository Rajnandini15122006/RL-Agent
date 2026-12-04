"""Unit tests for code extraction and sparse/shaped execution rewards."""

from __future__ import annotations

import pytest

from agent.extractor import extract_and_validate
from rewards.reward_fn import RewardConfig, compute_reward
from sandbox.feedback import ExecutionFeedback


def _fb(**overrides) -> ExecutionFeedback:
    base = dict(
        compile_status="passed",
        runtime_status="passed",
        tests_passed=4,
        tests_failed=0,
        total_tests=4,
        timeout=False,
        exit_code=0,
        stderr_category="none",
        execution_time=0.05,
        resource_limit_hit=False,
    )
    base.update(overrides)
    return ExecutionFeedback(**base)


def test_extractor_handles_json_fenced_and_raw_python() -> None:
    r1 = extract_and_validate('{"code": "def foo(x):\\n    return x + 1"}', expected_entrypoint="foo")
    assert r1.extracted and r1.valid_syntax and r1.has_entrypoint

    r2 = extract_and_validate("Here is the code:\n```python\ndef foo(x):\n    return x * 2\n```", expected_entrypoint="foo")
    assert r2.extracted and r2.valid_syntax and r2.has_entrypoint

    r3 = extract_and_validate("I cannot answer that.", expected_entrypoint="foo")
    assert not r3.extracted and r3.code is None

    r4 = extract_and_validate("```python\ndef foo(:\n```", expected_entrypoint="foo")
    assert r4.extracted and not r4.valid_syntax


def test_reward_hierarchy_and_dominance() -> None:
    cfg = RewardConfig(mode="shaped")
    r_full = compute_reward(_fb(tests_passed=4, tests_failed=0, total_tests=4), config=cfg)
    r_partial = compute_reward(
        _fb(runtime_status="failed", tests_passed=3, tests_failed=1, total_tests=4, stderr_category="assertion_error"),
        config=cfg,
    )
    r_zero_tests = compute_reward(
        _fb(runtime_status="failed", tests_passed=0, tests_failed=4, total_tests=4, stderr_category="runtime_error"),
        config=cfg,
    )
    r_syntax = compute_reward(
        _fb(compile_status="failed", runtime_status="not_run", tests_passed=0, tests_failed=4, stderr_category="syntax_error"),
        config=cfg,
    )
    r_extract = compute_reward(None, extracted=False, config=cfg)
    r_timeout = compute_reward(_fb(runtime_status="timeout", timeout=True, tests_passed=0, tests_failed=4), config=cfg)

    assert r_full.reward == 1.0
    assert r_full.reward > r_partial.reward > r_zero_tests.reward > r_timeout.reward > r_syntax.reward > r_extract.reward


def test_sparse_reward_mode() -> None:
    cfg = RewardConfig(mode="sparse")
    assert compute_reward(_fb(), config=cfg).reward == 1.0
    assert compute_reward(_fb(runtime_status="failed", tests_passed=3, tests_failed=1), config=cfg).reward == 0.0
    assert compute_reward(None, extracted=False, config=cfg).reward == 0.0


def test_rejects_length_reward_and_unbounded_partial() -> None:
    with pytest.raises(ValueError):
        RewardConfig(length_bonus_weight=0.05)
    with pytest.raises(ValueError):
        RewardConfig(full_pass_reward=1.0, max_partial_reward=1.0)
