"""Execution-derived reward computation (Sections 10, 18)."""

from __future__ import annotations

import dataclasses
from typing import Any

from sandbox.feedback import ExecutionFeedback


@dataclasses.dataclass(frozen=True)
class RewardConfig:
    """Configuration for sparse and shaped execution rewards."""

    mode: str = "shaped"  # "sparse" | "shaped"
    pass_all_reward: float = 1.0
    fail_reward: float = 0.0
    full_pass_reward: float = 1.0
    compile_weight: float = 0.10
    execution_success_weight: float = 0.10
    test_fraction_weight: float = 0.45
    max_partial_reward: float = 0.65
    syntax_error_penalty: float = -0.20
    extraction_failure_penalty: float = -0.30
    timeout_penalty: float = -0.15
    resource_violation_penalty: float = -0.25
    length_bonus_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in {"sparse", "shaped"}:
            raise ValueError(f"Unsupported reward mode: {self.mode}")
        if self.length_bonus_weight != 0.0:
            raise ValueError("Superficial properties such as code length must not be rewarded.")
        if self.max_partial_reward >= self.full_pass_reward:
            raise ValueError("max_partial_reward must remain strictly below full_pass_reward.")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RewardConfig":
        if not data:
            return cls()
        sparse = data.get("sparse", {})
        shaped = data.get("shaped", {})
        return cls(
            mode=str(data.get("mode", "shaped")),
            pass_all_reward=float(sparse.get("pass_all_reward", 1.0)),
            fail_reward=float(sparse.get("fail_reward", 0.0)),
            full_pass_reward=float(shaped.get("full_pass_reward", 1.0)),
            compile_weight=float(shaped.get("compile_weight", 0.10)),
            execution_success_weight=float(shaped.get("execution_success_weight", 0.10)),
            test_fraction_weight=float(shaped.get("test_fraction_weight", 0.45)),
            max_partial_reward=float(shaped.get("max_partial_reward", 0.65)),
            syntax_error_penalty=float(shaped.get("syntax_error_penalty", -0.20)),
            extraction_failure_penalty=float(shaped.get("extraction_failure_penalty", -0.30)),
            timeout_penalty=float(shaped.get("timeout_penalty", -0.15)),
            resource_violation_penalty=float(shaped.get("resource_violation_penalty", -0.25)),
            length_bonus_weight=float(shaped.get("length_bonus_weight", 0.0)),
        )


@dataclasses.dataclass(frozen=True)
class RewardResult:
    """Decomposed reward output separate from ExecutionFeedback (Section 3)."""

    reward: float
    terminal_correct: bool
    test_fraction: float
    compile_bonus: float
    exec_bonus: float
    penalty: float
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def compute_reward(
    feedback: ExecutionFeedback | None,
    *,
    extracted: bool = True,
    config: RewardConfig | None = None,
) -> RewardResult:
    """Compute scalar RL reward solely from objective execution outcomes."""
    cfg = config or RewardConfig()

    if not extracted or feedback is None:
        penalty = 0.0 if cfg.mode == "sparse" else cfg.extraction_failure_penalty
        return RewardResult(
            reward=cfg.fail_reward if cfg.mode == "sparse" else penalty,
            terminal_correct=False,
            test_fraction=0.0,
            compile_bonus=0.0,
            exec_bonus=0.0,
            penalty=penalty,
            mode=cfg.mode,
        )

    if cfg.mode == "sparse":
        passed = feedback.all_passed
        return RewardResult(
            reward=cfg.pass_all_reward if passed else cfg.fail_reward,
            terminal_correct=passed,
            test_fraction=feedback.test_pass_fraction,
            compile_bonus=0.0,
            exec_bonus=0.0,
            penalty=0.0,
            mode="sparse",
        )

    # Shaped mode: full hidden-test pass dominates all intermediate execution signals
    if feedback.all_passed:
        return RewardResult(
            reward=cfg.full_pass_reward,
            terminal_correct=True,
            test_fraction=1.0,
            compile_bonus=cfg.compile_weight,
            exec_bonus=cfg.execution_success_weight,
            penalty=0.0,
            mode="shaped",
        )

    if feedback.security_violation or feedback.resource_limit_hit:
        return RewardResult(
            reward=cfg.resource_violation_penalty,
            terminal_correct=False,
            test_fraction=0.0,
            compile_bonus=0.0,
            exec_bonus=0.0,
            penalty=cfg.resource_violation_penalty,
            mode="shaped",
        )

    if feedback.timeout:
        return RewardResult(
            reward=cfg.timeout_penalty,
            terminal_correct=False,
            test_fraction=0.0,
            compile_bonus=cfg.compile_weight if feedback.compile_status == "passed" else 0.0,
            exec_bonus=0.0,
            penalty=cfg.timeout_penalty,
            mode="shaped",
        )

    if feedback.compile_status != "passed":
        return RewardResult(
            reward=cfg.syntax_error_penalty,
            terminal_correct=False,
            test_fraction=0.0,
            compile_bonus=0.0,
            exec_bonus=0.0,
            penalty=cfg.syntax_error_penalty,
            mode="shaped",
        )

    compile_bonus = cfg.compile_weight
    exec_bonus = cfg.execution_success_weight if feedback.runtime_status == "passed" else 0.0
    test_frac = feedback.test_pass_fraction
    partial = compile_bonus + exec_bonus + cfg.test_fraction_weight * test_frac
    bounded_partial = min(cfg.max_partial_reward, partial)

    return RewardResult(
        reward=bounded_partial,
        terminal_correct=False,
        test_fraction=test_frac,
        compile_bonus=compile_bonus,
        exec_bonus=exec_bonus,
        penalty=0.0,
        mode="shaped",
    )
