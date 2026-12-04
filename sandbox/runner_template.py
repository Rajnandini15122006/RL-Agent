"""Isolated container entrypoint executed inside the Docker sandbox.

Reads candidate code and hidden tests from read-only mounted files,
compiles the candidate separately from test execution, runs each hidden
test independently, and emits a single structured JSON summary on stdout.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print(json.dumps({"error": "invalid runner arguments"}))
        return 2

    code_path = Path(sys.argv[1])
    tests_path = Path(sys.argv[2])

    candidate_code = code_path.read_text(encoding="utf-8")
    hidden_tests: list[str] = json.loads(tests_path.read_text(encoding="utf-8"))
    total_tests = len(hidden_tests)

    t0 = time.perf_counter()
    try:
        compiled_code = compile(candidate_code, "candidate_solution.py", "exec")
    except SyntaxError as exc:
        elapsed = time.perf_counter() - t0
        payload = {
            "compile_status": "failed",
            "runtime_status": "not_run",
            "tests_passed": 0,
            "tests_failed": total_tests,
            "total_tests": total_tests,
            "stderr_category": "syntax_error",
            "stderr": f"SyntaxError: {exc.msg} (line {exc.lineno})",
            "execution_time": elapsed,
        }
        print(json.dumps(payload))
        return 0

    namespace: dict = {}
    try:
        exec(compiled_code, namespace)
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        tb = traceback.format_exc(limit=3)
        payload = {
            "compile_status": "passed",
            "runtime_status": "failed",
            "tests_passed": 0,
            "tests_failed": total_tests,
            "total_tests": total_tests,
            "stderr_category": type(exc).__name__.lower(),
            "stderr": tb,
            "execution_time": elapsed,
        }
        print(json.dumps(payload))
        return 0

    passed = 0
    failed = 0
    errors: list[str] = []
    last_err_type = "none"

    for idx, test_src in enumerate(hidden_tests):
        # Copy top-level definitions into a fresh dict per test for isolation
        test_ns = dict(namespace)
        try:
            exec(compile(test_src, f"<hidden_test_{idx}>", "exec"), test_ns)
            passed += 1
        except AssertionError:
            failed += 1
            last_err_type = "assertion_error"
            errors.append(f"test[{idx}]: AssertionError")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            last_err_type = type(exc).__name__.lower()
            errors.append(f"test[{idx}]: {type(exc).__name__}: {exc}")

    elapsed = time.perf_counter() - t0
    runtime_status = "passed" if failed == 0 and total_tests > 0 else "failed"
    payload = {
        "compile_status": "passed",
        "runtime_status": runtime_status,
        "tests_passed": passed,
        "tests_failed": failed,
        "total_tests": total_tests,
        "stderr_category": "none" if failed == 0 else last_err_type,
        "stderr": "\n".join(errors[:5]),
        "execution_time": elapsed,
    }
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
