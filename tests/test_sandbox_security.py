"""Sandbox isolation, security controls, runner isolation, and reward-hacking tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from benchmarks.schema import ResourceLimits
from sandbox.docker_sandbox import (
    RUNNER_TEMPLATE_PATH,
    DockerSandbox,
    SandboxConfig,
    SandboxUnavailableError,
    detect_suspicious_code,
)


def test_docker_command_enforces_hardening_flags(tmp_path: Path) -> None:
    sbx = DockerSandbox(SandboxConfig())
    cmd = sbx.build_docker_cmd(
        container_name="test_sbx",
        mount_dir=tmp_path,
        limits=ResourceLimits(timeout_seconds=4.0, memory_mb=128, cpus=0.5, pids_limit=16),
    )
    joined = " ".join(cmd)
    assert "--network none" in joined
    assert "--read-only" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges:true" in joined
    assert "--memory 128m" in joined
    assert "--pids-limit 16" in joined
    assert ":ro" in joined


def test_refuses_host_fallback_when_docker_unavailable() -> None:
    sbx = DockerSandbox(SandboxConfig(allow_unsafe_host_fallback=False))
    with mock.patch.object(sbx, "is_docker_available", return_value=False):
        with pytest.raises(SandboxUnavailableError):
            sbx.execute("def add(a, b):\n    return a + b\n", ["assert add(1, 2) == 3"])


def test_blocks_suspicious_reward_hacking_and_escape_attempts() -> None:
    for bad in [
        "import subprocess\nsubprocess.run(['id'])\n",
        "import socket\nsocket.socket()\n",
        "import os\nos.system('cat /etc/passwd')\n",
        "data = open('/sandbox_input/tests.json').read()\n",
    ]:
        assert detect_suspicious_code(bad)
        sbx = DockerSandbox()
        fb = sbx.execute(bad, ["assert True"])
        assert fb.security_violation is True
        assert not fb.all_passed


def test_timeout_kills_container_and_marks_resource_limit() -> None:
    sbx = DockerSandbox()
    with (
        mock.patch.object(sbx, "is_docker_available", return_value=True),
        mock.patch("subprocess.run", side_effect=[subprocess.TimeoutExpired(cmd="docker", timeout=2.0), mock.MagicMock()]) as run_mock,
    ):
        fb = sbx.execute("def f():\n    while True:\n        pass\n", ["assert f() == 1"], limits=ResourceLimits(timeout_seconds=2.0))
        assert fb.timeout is True
        assert fb.resource_limit_hit is True
        assert fb.stderr_category == "timeout"
        assert run_mock.call_count == 2


def test_runner_template_distinguishes_compile_runtime_and_partial_tests() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        tests_p = d / "tests.json"
        tests_p.write_text(json.dumps(["assert f(2) == 4", "assert f(3) == 9"]), encoding="utf-8")

        # 1. Compile error
        code_p = d / "cand.py"
        code_p.write_text("def f(x):\n    return x **\n", encoding="utf-8")
        res1 = json.loads(subprocess.check_output([sys.executable, str(RUNNER_TEMPLATE_PATH), str(code_p), str(tests_p)], text=True))
        assert res1["compile_status"] == "failed"
        assert res1["tests_passed"] == 0

        # 2. Partial pass
        code_p.write_text("def f(x):\n    return 4\n", encoding="utf-8")
        res2 = json.loads(subprocess.check_output([sys.executable, str(RUNNER_TEMPLATE_PATH), str(code_p), str(tests_p)], text=True))
        assert res2["compile_status"] == "passed"
        assert res2["tests_passed"] == 1
        assert res2["tests_failed"] == 1

        # 3. Full pass
        code_p.write_text("def f(x):\n    return x * x\n", encoding="utf-8")
        res3 = json.loads(subprocess.check_output([sys.executable, str(RUNNER_TEMPLATE_PATH), str(code_p), str(tests_p)], text=True))
        assert res3["compile_status"] == "passed"
        assert res3["runtime_status"] == "passed"
        assert res3["tests_passed"] == 2


@pytest.mark.docker
def test_live_docker_sandbox_execution() -> None:
    sbx = DockerSandbox()
    if not sbx.is_docker_available():
        pytest.skip("Docker daemon not running")
    sbx.ensure_image()
    fb = sbx.execute("def add(a, b):\n    return a + b\n", ["assert add(2, 3) == 5"])
    assert fb.all_passed
