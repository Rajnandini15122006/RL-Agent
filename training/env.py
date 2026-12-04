"""RL environment formulation preserving separation of code, execution, tests, and reward (Sections 3, 13)."""

from __future__ import annotations

import dataclasses
from typing import Protocol

from agent.extractor import CodeExtractionResult, extract_and_validate
from agent.prompts import build_self_correction_prompt, build_single_shot_prompt
from benchmarks.schema import CodingTask
from rewards.reward_fn import RewardConfig, RewardResult, compute_reward
from sandbox.feedback import ExecutionFeedback


class SandboxBackend(Protocol):
    def execute(self, code: str, hidden_tests: list[str], *, limits=None) -> ExecutionFeedback:
        ...


@dataclasses.dataclass(frozen=True)
class CodingEnvState:
    """Environment state passed to the coding policy."""

    task: CodingTask
    attempt: int
    messages: list[dict[str, str]]
    previous_code: str | None = None
    previous_feedback: ExecutionFeedback | None = None


@dataclasses.dataclass(frozen=True)
class CodingEnvStepResult:
    """Explicit transition output separating code, feedback, reward, and termination."""

    next_state: CodingEnvState
    extraction: CodeExtractionResult
    observation: ExecutionFeedback | None
    reward_info: RewardResult
    reward: float
    done: bool
    terminal_reason: str


class CodingRLEnv:
    """Gym-style episodic environment for execution-feedback coding RL (Section 13)."""

    def __init__(
        self,
        sandbox: SandboxBackend,
        *,
        reward_config: RewardConfig | None = None,
        max_attempts: int = 1,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.sandbox = sandbox
        self.reward_config = reward_config or RewardConfig()
        self.max_attempts = max_attempts
        self._state: CodingEnvState | None = None

    def reset(self, task: CodingTask) -> CodingEnvState:
        """Start a new coding episode from a task specification."""
        state = CodingEnvState(
            task=task,
            attempt=1,
            messages=build_single_shot_prompt(task),
        )
        self._state = state
        return state

    def step(self, action_text: str) -> CodingEnvStepResult:
        """Execute generated program in sandbox and return observation + reward."""
        if self._state is None:
            raise RuntimeError("Call reset(task) before step().")

        cur = self._state
        extraction = extract_and_validate(action_text, expected_entrypoint=cur.task.entrypoint)

        if not extraction.extracted or extraction.code is None:
            reward_info = compute_reward(None, extracted=False, config=self.reward_config)
            done = cur.attempt >= self.max_attempts
            reason = "extraction_failure_limit" if done else "continue"
            next_state = CodingEnvState(
                task=cur.task,
                attempt=cur.attempt + 1,
                messages=build_single_shot_prompt(cur.task),
                previous_code=None,
                previous_feedback=None,
            )
            self._state = next_state
            return CodingEnvStepResult(
                next_state=next_state,
                extraction=extraction,
                observation=None,
                reward_info=reward_info,
                reward=reward_info.reward,
                done=done,
                terminal_reason=reason,
            )

        feedback = self.sandbox.execute(
            extraction.code,
            cur.task.hidden_tests,
            limits=cur.task.resource_limits,
        )
        reward_info = compute_reward(feedback, extracted=True, config=self.reward_config)

        if feedback.all_passed:
            done = True
            reason = "passed_all_tests"
        elif feedback.security_violation or feedback.resource_limit_hit:
            done = True
            reason = "unrecoverable_violation"
        elif feedback.timeout and cur.attempt >= self.max_attempts:
            done = True
            reason = "timeout"
        elif cur.attempt >= self.max_attempts:
            done = True
            reason = "episode_limit"
        else:
            done = False
            reason = "continue"

        next_messages = (
            cur.messages
            if done
            else build_self_correction_prompt(cur.task, extraction.code, feedback)
        )
        next_state = CodingEnvState(
            task=cur.task,
            attempt=cur.attempt + 1,
            messages=next_messages,
            previous_code=extraction.code,
            previous_feedback=feedback,
        )
        self._state = next_state
        return CodingEnvStepResult(
            next_state=next_state,
            extraction=extraction,
            observation=feedback,
            reward_info=reward_info,
            reward=reward_info.reward,
            done=done,
            terminal_reason=reason,
        )
