"""Prompt construction using only public task specifications (never hidden tests)."""

from __future__ import annotations

from benchmarks.schema import CodingTask
from sandbox.feedback import ExecutionFeedback

SYSTEM_PROMPT = (
    "You are a careful Python software engineer. Write clean, correct, deterministic "
    "Python 3 code that strictly satisfies the requested function signature and handles "
    "all edge cases. Return only executable Python code inside a ```python code block."
)


def build_single_shot_prompt(task: CodingTask) -> list[dict[str, str]]:
    """Build chat messages for single-attempt code generation."""
    pub = task.to_public_dict()
    starter = (
        f"\nStarter / buggy code to fix:\n```python\n{pub['starter_code'].strip()}\n```\n"
        if pub["starter_code"].strip()
        else ""
    )
    user_msg = (
        f"Task ID: {pub['task_id']}\n"
        f"Category: {pub['category']} | Difficulty: {pub['difficulty']}\n"
        f"Title: {pub['title']}\n\n"
        f"Problem:\n{pub['prompt']}\n\n"
        f"Input specification: {pub['input_spec']}\n"
        f"Required interface:\n{pub['expected_interface']}\n"
        f"{starter}\n"
        "Respond with a complete Python solution inside a single ```python ... ``` block."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_self_correction_prompt(
    task: CodingTask,
    previous_code: str,
    feedback: ExecutionFeedback,
    *,
    include_stderr: bool = True,
    include_test_counts: bool = True,
) -> list[dict[str, str]]:
    """Build revision prompt from structured execution feedback without leaking hidden tests."""
    base_messages = build_single_shot_prompt(task)
    diag_lines = [
        f"- compile_status: {feedback.compile_status}",
        f"- runtime_status: {feedback.runtime_status}",
        f"- stderr_category: {feedback.stderr_category}",
        f"- timeout: {feedback.timeout}",
        f"- resource_limit_hit: {feedback.resource_limit_hit}",
    ]
    if include_test_counts:
        diag_lines.append(
            f"- tests_passed: {feedback.tests_passed}/{feedback.total_tests}"
        )
    if include_stderr and feedback.stderr.strip():
        excerpt = feedback.stderr.strip()[:600]
        diag_lines.append(f"- error_excerpt:\n{excerpt}")

    revision_msg = (
        "Your previous attempt failed execution verification.\n\n"
        f"Previous code:\n```python\n{previous_code.strip()}\n```\n\n"
        "Execution feedback:\n"
        + "\n".join(diag_lines)
        + "\n\nProvide a corrected, complete implementation inside a single ```python ... ``` block."
    )
    return [
        *base_messages,
        {"role": "assistant", "content": f"```python\n{previous_code.strip()}\n```"},
        {"role": "user", "content": revision_msg},
    ]
