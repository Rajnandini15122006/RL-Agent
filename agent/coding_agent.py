"""Coding agent interface: single-shot generation and iterative self-correction (Sections 7, 14)."""

from __future__ import annotations

import dataclasses
from typing import Protocol

from agent.extractor import CodeExtractionResult, extract_and_validate
from agent.policy import CodePolicy, GenerationOutput
from agent.prompts import build_self_correction_prompt, build_single_shot_prompt
from benchmarks.schema import CodingTask
from rewards.reward_fn import RewardConfig, RewardResult, compute_reward
from sandbox.feedback import ExecutionFeedback


class SandboxRunner(Protocol):
    """Execution sandbox interface."""

    def execute(
        self,
        code: str,
        hidden_tests: list[str],
        *,
        limits=None,
    ) -> ExecutionFeedback:
        ...


@dataclasses.dataclass(frozen=True)
class AgentAttemptResult:
    """Outcome of a single generate -> extract -> execute -> reward pass."""

    task_id: str
    attempt: int
    generation: GenerationOutput
    extraction: CodeExtractionResult
    feedback: ExecutionFeedback | None
    reward: RewardResult

    @property
    def passed(self) -> bool:
        return self.feedback is not None and self.feedback.all_passed


@dataclasses.dataclass(frozen=True)
class SelfCorrectionTrace:
    """Multi-attempt iterative feedback loop trace (Section 14)."""

    task_id: str
    attempts: list[AgentAttemptResult]

    @property
    def final_attempt(self) -> AgentAttemptResult:
        return self.attempts[-1]

    @property
    def passed(self) -> bool:
        return any(a.passed for a in self.attempts)

    @property
    def total_tokens(self) -> int:
        return sum(a.generation.prompt_tokens + a.generation.completion_tokens for a in self.attempts)

    @property
    def total_latency(self) -> float:
        return sum(
            a.generation.generation_time + (a.feedback.execution_time if a.feedback else 0.0)
            for a in self.attempts
        )


class CodingAgent:
    """Task -> Prompt -> Policy -> Extract/Validate -> Sandbox -> Structured Feedback."""

    def __init__(
        self,
        policy: CodePolicy,
        sandbox: SandboxRunner,
        *,
        reward_config: RewardConfig | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: bool = False,
    ) -> None:
        self.policy = policy
        self.sandbox = sandbox
        self.reward_config = reward_config or RewardConfig()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample

    def _run_attempt(
        self,
        task: CodingTask,
        messages: list[dict[str, str]],
        attempt: int,
    ) -> AgentAttemptResult:
        gen = self.policy.generate(
            messages,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            do_sample=self.do_sample,
        )
        extraction = extract_and_validate(gen.text, expected_entrypoint=task.entrypoint)
        if not extraction.extracted or extraction.code is None:
            reward = compute_reward(None, extracted=False, config=self.reward_config)
            return AgentAttemptResult(
                task_id=task.task_id,
                attempt=attempt,
                generation=gen,
                extraction=extraction,
                feedback=None,
                reward=reward,
            )

        feedback = self.sandbox.execute(
            extraction.code,
            task.hidden_tests,
            limits=task.resource_limits,
        )
        reward = compute_reward(feedback, extracted=True, config=self.reward_config)
        return AgentAttemptResult(
            task_id=task.task_id,
            attempt=attempt,
            generation=gen,
            extraction=extraction,
            feedback=feedback,
            reward=reward,
        )

    def solve_single_shot(self, task: CodingTask) -> AgentAttemptResult:
        """Execute deterministic single-attempt coding pipeline (Sections 5, 7)."""
        messages = build_single_shot_prompt(task)
        return self._run_attempt(task, messages, attempt=1)

    def solve_with_self_correction(
        self,
        task: CodingTask,
        *,
        max_attempts: int = 3,
        include_stderr: bool = True,
        include_test_counts: bool = True,
    ) -> SelfCorrectionTrace:
        """Iterative loop: generate -> execute -> inspect feedback -> revise -> execute."""
        attempts: list[AgentAttemptResult] = []
        first = self.solve_single_shot(task)
        attempts.append(first)
        if first.passed or max_attempts <= 1:
            return SelfCorrectionTrace(task_id=task.task_id, attempts=attempts)

        for idx in range(2, max_attempts + 1):
            prev = attempts[-1]
            prev_code = prev.extraction.code or prev.generation.text
            if prev.feedback is None:
                # Extraction failed; fall back to single-shot prompt with reminder
                messages = build_single_shot_prompt(task)
            else:
                messages = build_self_correction_prompt(
                    task,
                    prev_code,
                    prev.feedback,
                    include_stderr=include_stderr,
                    include_test_counts=include_test_counts,
                )
            nxt = self._run_attempt(task, messages, attempt=idx)
            attempts.append(nxt)
            if nxt.passed:
                break
        return SelfCorrectionTrace(task_id=task.task_id, attempts=attempts)
