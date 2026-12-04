"""Structured execution feedback schema and error categorization (Section 9)."""

from __future__ import annotations

import dataclasses
from typing import Any


def classify_stderr(stderr: str, exit_code: int | None, timeout: bool, resource_limit_hit: bool) -> str:
    """Map raw runtime/compiler stderr and exit codes to canonical error categories."""
    if timeout:
        return "timeout"
    if resource_limit_hit or exit_code == 137:
        return "resource_limit"
    lowered = stderr.lower()
    if not lowered.strip():
        return "none" if exit_code == 0 else "runtime_error"
    if "syntaxerror" in lowered or "indentationerror" in lowered or "taberror" in lowered:
        return "syntax_error"
    if "importerror" in lowered or "modulenotfounderror" in lowered:
        return "import_error"
    if "nameerror" in lowered:
        return "name_error"
    if "typeerror" in lowered:
        return "type_error"
    if "valueerror" in lowered:
        return "value_error"
    if "assertionerror" in lowered:
        return "assertion_error"
    if "memoryerror" in lowered:
        return "resource_limit"
    if "recursionerror" in lowered:
        return "recursion_error"
    if "zerodivisionerror" in lowered or "indexerror" in lowered or "keyerror" in lowered:
        return "runtime_error"
    return "runtime_error"


@dataclasses.dataclass(frozen=True)
class ExecutionFeedback:
    """Structured execution outcome separated from generated code and reward (Sections 3, 9)."""

    compile_status: str          # "passed" | "failed" | "not_run"
    runtime_status: str          # "passed" | "failed" | "timeout" | "resource_limit" | "not_run"
    tests_passed: int
    tests_failed: int
    total_tests: int
    timeout: bool
    exit_code: int | None
    stderr_category: str
    execution_time: float
    resource_limit_hit: bool
    stdout: str = ""
    stderr: str = ""
    security_violation: bool = False
    sandbox_mode: str = "docker"

    @property
    def all_passed(self) -> bool:
        return (
            self.compile_status == "passed"
            and self.runtime_status == "passed"
            and not self.timeout
            and not self.resource_limit_hit
            and not self.security_violation
            and self.total_tests > 0
            and self.tests_passed == self.total_tests
            and self.tests_failed == 0
        )

    @property
    def test_pass_fraction(self) -> float:
        if self.total_tests <= 0:
            return 0.0
        return self.tests_passed / self.total_tests

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["all_passed"] = self.all_passed
        return data
