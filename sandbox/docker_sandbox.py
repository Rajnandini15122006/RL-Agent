"""Docker sandbox execution and security controls (Sections 8, 11, 19)."""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from benchmarks.schema import ResourceLimits
from sandbox.feedback import ExecutionFeedback, classify_stderr

RUNNER_TEMPLATE_PATH = Path(__file__).resolve().parent / "runner_template.py"

# Heuristic static patterns flagged as suspicious evaluator/sandbox violations
_SUSPICIOUS_PATTERNS = (
    re.compile(r"\bsubprocess\b"),
    re.compile(r"\bos\.system\b"),
    re.compile(r"\bos\.popen\b"),
    re.compile(r"\bos\.fork\b"),
    re.compile(r"\bsocket\b"),
    re.compile(r"/sandbox_input"),
    re.compile(r"hidden_tests"),
)


class SandboxUnavailableError(RuntimeError):
    """Raised when Docker sandboxing is required but the Docker daemon is unreachable."""


@dataclasses.dataclass(frozen=True)
class SandboxConfig:
    """Container isolation and resource limits."""

    image: str = "coding-rl-sandbox:python3.12"
    dockerfile: str = "sandbox/Dockerfile.python"
    network_disabled: bool = True
    read_only_root: bool = True
    drop_all_capabilities: bool = True
    no_new_privileges: bool = True
    memory_limit: str = "256m"
    cpus: str = "1.0"
    pids_limit: int = 32
    timeout_seconds: float = 5.0
    tmpfs_size: str = "32m"
    user: str = "65534:65534"
    allow_unsafe_host_fallback: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SandboxConfig":
        if not data:
            return cls()
        return cls(
            image=str(data.get("image", "coding-rl-sandbox:python3.12")),
            dockerfile=str(data.get("dockerfile", "sandbox/Dockerfile.python")),
            network_disabled=bool(data.get("network_disabled", True)),
            read_only_root=bool(data.get("read_only_root", True)),
            drop_all_capabilities=bool(data.get("drop_all_capabilities", True)),
            no_new_privileges=bool(data.get("no_new_privileges", True)),
            memory_limit=str(data.get("memory_limit", "256m")),
            cpus=str(data.get("cpus", "1.0")),
            pids_limit=int(data.get("pids_limit", 32)),
            timeout_seconds=float(data.get("timeout_seconds", 5.0)),
            tmpfs_size=str(data.get("tmpfs_size", "32m")),
            user=str(data.get("user", "65534:65534")),
            allow_unsafe_host_fallback=bool(data.get("allow_unsafe_host_fallback", False)),
        )


def detect_suspicious_code(code: str) -> list[str]:
    """Flag potential reward-hacking or sandbox-escape patterns before execution."""
    hits: list[str] = []
    for pat in _SUSPICIOUS_PATTERNS:
        if pat.search(code):
            hits.append(pat.pattern)
    return hits


class DockerSandbox:
    """Least-privilege Docker sandbox for untrusted generated programs."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def is_docker_available(self) -> bool:
        if shutil.which("docker") is None:
            return False
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def ensure_image(self) -> None:
        """Build the pinned sandbox Docker image if it does not yet exist locally."""
        inspect = subprocess.run(
            ["docker", "image", "inspect", self.config.image],
            capture_output=True,
            text=True,
            check=False,
        )
        if inspect.returncode == 0:
            return
        dockerfile = Path(self.config.dockerfile)
        subprocess.run(
            ["docker", "build", "-t", self.config.image, "-f", str(dockerfile), str(dockerfile.parent)],
            check=True,
        )

    def build_docker_cmd(
        self,
        *,
        container_name: str,
        mount_dir: Path,
        limits: ResourceLimits | None = None,
    ) -> list[str]:
        """Construct a hardened `docker run` invocation."""
        mem = f"{limits.memory_mb}m" if limits else self.config.memory_limit
        cpus = str(limits.cpus) if limits else self.config.cpus
        pids = str(limits.pids_limit) if limits else str(self.config.pids_limit)

        cmd = ["docker", "run", "--rm", "--name", container_name]
        if self.config.network_disabled:
            cmd.extend(["--network", "none"])
        if self.config.read_only_root:
            cmd.append("--read-only")
        if self.config.drop_all_capabilities:
            cmd.extend(["--cap-drop", "ALL"])
        if self.config.no_new_privileges:
            cmd.extend(["--security-opt", "no-new-privileges:true"])
        cmd.extend(
            [
                "--memory",
                mem,
                "--memory-swap",
                mem,
                "--cpus",
                cpus,
                "--pids-limit",
                pids,
                "--user",
                self.config.user,
                "--tmpfs",
                f"/tmp:rw,noexec,nosuid,size={self.config.tmpfs_size}",
                "-v",
                f"{mount_dir.resolve()}:/sandbox_input:ro",
                self.config.image,
                "/sandbox_input/runner.py",
                "/sandbox_input/candidate.py",
                "/sandbox_input/tests.json",
            ]
        )
        return cmd

    def _cleanup_container(self, container_name: str) -> None:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            check=False,
            timeout=5,
        )

    def execute(
        self,
        code: str,
        hidden_tests: list[str],
        *,
        limits: ResourceLimits | None = None,
    ) -> ExecutionFeedback:
        """Execute untrusted candidate code against hidden tests inside Docker."""
        total_tests = len(hidden_tests)
        suspicious = detect_suspicious_code(code)
        if suspicious:
            return ExecutionFeedback(
                compile_status="not_run",
                runtime_status="failed",
                tests_passed=0,
                tests_failed=total_tests,
                total_tests=total_tests,
                timeout=False,
                exit_code=1,
                stderr_category="security_violation",
                execution_time=0.0,
                resource_limit_hit=False,
                stderr=f"Blocked suspicious operations: {', '.join(suspicious)}",
                security_violation=True,
                sandbox_mode="docker",
            )

        if not self.is_docker_available():
            raise SandboxUnavailableError(
                "Docker daemon is not reachable. Start Docker Desktop / dockerd; "
                "host execution of untrusted model code is disabled by policy."
            )

        timeout_sec = limits.timeout_seconds if limits else self.config.timeout_seconds
        container_name = f"coding_rl_{uuid.uuid4().hex[:12]}"

        with tempfile.TemporaryDirectory(prefix="coding_rl_sbx_") as tmp_dir:
            mount_dir = Path(tmp_dir)
            (mount_dir / "runner.py").write_text(
                RUNNER_TEMPLATE_PATH.read_text(encoding="utf-8"), encoding="utf-8"
            )
            (mount_dir / "candidate.py").write_text(code, encoding="utf-8")
            (mount_dir / "tests.json").write_text(json.dumps(hidden_tests), encoding="utf-8")

            cmd = self.build_docker_cmd(
                container_name=container_name,
                mount_dir=mount_dir,
                limits=limits,
            )
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                self._cleanup_container(container_name)
                elapsed = time.perf_counter() - t0
                return ExecutionFeedback(
                    compile_status="passed",
                    runtime_status="timeout",
                    tests_passed=0,
                    tests_failed=total_tests,
                    total_tests=total_tests,
                    timeout=True,
                    exit_code=None,
                    stderr_category="timeout",
                    execution_time=elapsed,
                    resource_limit_hit=True,
                    stderr=str(exc),
                    sandbox_mode="docker",
                )

            elapsed = time.perf_counter() - t0
            return self._parse_process_result(proc, total_tests, elapsed)

    @staticmethod
    def _parse_process_result(
        proc: subprocess.CompletedProcess[str],
        total_tests: int,
        elapsed: float,
    ) -> ExecutionFeedback:
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
        oom_or_killed = proc.returncode in (137, 139)

        if proc.returncode == 0 and stdout:
            try:
                last_line = stdout.splitlines()[-1]
                payload = json.loads(last_line)
                return ExecutionFeedback(
                    compile_status=str(payload["compile_status"]),
                    runtime_status=str(payload["runtime_status"]),
                    tests_passed=int(payload["tests_passed"]),
                    tests_failed=int(payload["tests_failed"]),
                    total_tests=int(payload["total_tests"]),
                    timeout=False,
                    exit_code=0,
                    stderr_category=str(payload["stderr_category"]),
                    execution_time=float(payload.get("execution_time", elapsed)),
                    resource_limit_hit=False,
                    stdout=stdout,
                    stderr=str(payload.get("stderr", "")),
                    sandbox_mode="docker",
                )
            except (json.JSONDecodeError, KeyError, ValueError):
                pass

        category = classify_stderr(stderr, proc.returncode, timeout=False, resource_limit_hit=oom_or_killed)
        return ExecutionFeedback(
            compile_status="passed" if oom_or_killed else "not_run",
            runtime_status="resource_limit" if oom_or_killed else "failed",
            tests_passed=0,
            tests_failed=total_tests,
            total_tests=total_tests,
            timeout=False,
            exit_code=proc.returncode,
            stderr_category=category,
            execution_time=elapsed,
            resource_limit_hit=oom_or_killed,
            stdout=stdout,
            stderr=stderr,
            sandbox_mode="docker",
        )
