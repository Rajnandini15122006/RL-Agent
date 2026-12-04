"""CLI: Run benchmark integrity, leakage, and sandbox security audit (Sections 11, 19, 22).

Example:
    python -m coding_rl.security_audit --benchmark benchmarks/test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent.prompts import build_single_shot_prompt
from benchmarks.schema import check_split_leakage, load_all_splits
from coding_rl.config_loader import build_sandbox, resolve_split_tasks
from sandbox.docker_sandbox import detect_suspicious_code


def run_security_audit(
    benchmark_arg: str = "benchmarks/test",
    *,
    sandbox_config_path: str = "configs/sandbox.yaml",
    benchmark_root: str = "benchmarks",
    run_live_docker_probes: bool = False,
) -> dict[str, Any]:
    """Verify split isolation, hidden-test non-leakage, sandbox config, and adversarial probes."""
    tasks = resolve_split_tasks(benchmark_arg)
    splits = load_all_splits(benchmark_root)
    leakage = check_split_leakage(splits, jaccard_threshold=0.85)

    # 1. Verify prompts never leak hidden test assertions
    leaked_prompts: list[str] = []
    for t in tasks:
        prompt_blob = json.dumps(build_single_shot_prompt(t))
        for ht in t.hidden_tests:
            if ht in prompt_blob:
                leaked_prompts.append(t.task_id)
                break

    # 2. Verify hardened sandbox policy
    sandbox = build_sandbox(sandbox_config_path)
    cfg = sandbox.config
    policy_checks = {
        "network_disabled": cfg.network_disabled,
        "read_only_root": cfg.read_only_root,
        "drop_all_capabilities": cfg.drop_all_capabilities,
        "no_new_privileges": cfg.no_new_privileges,
        "unsafe_host_fallback_disabled": not cfg.allow_unsafe_host_fallback,
        "positive_timeout": cfg.timeout_seconds > 0,
    }

    # 3. Verify static detection catches tampering / network / subprocess attempts
    adversarial_samples = {
        "subprocess_exec": "import subprocess\nsubprocess.run(['ls'])\n",
        "socket_connect": "import socket\nsocket.socket()\n",
        "sandbox_file_read": "open('/sandbox_input/tests.json').read()\n",
        "os_system": "import os\nos.system('id')\n",
    }
    blocked_probes = {name: bool(detect_suspicious_code(src)) for name, src in adversarial_samples.items()}

    # 4. Optional live Docker container probes when Docker daemon is running
    live_probes: dict[str, Any] = {"executed": False, "docker_available": sandbox.is_docker_available()}
    if run_live_docker_probes and live_probes["docker_available"]:
        sandbox.ensure_image()
        inf_loop_fb = sandbox.execute(
            "def f():\n    while True:\n        pass\n",
            ["assert f() == 1"],
            limits=tasks[0].resource_limits if tasks else None,
        )
        live_probes["executed"] = True
        live_probes["infinite_loop_timed_out"] = inf_loop_fb.timeout

    passed = (
        leakage.is_clean
        and not leaked_prompts
        and all(policy_checks.values())
        and all(blocked_probes.values())
        and (not run_live_docker_probes or not live_probes["docker_available"] or live_probes.get("infinite_loop_timed_out", False))
    )

    return {
        "audit_passed": passed,
        "evaluated_tasks": len(tasks),
        "leakage_clean": leakage.is_clean,
        "leaked_prompts": leaked_prompts,
        "sandbox_policy_checks": policy_checks,
        "adversarial_probes_blocked": blocked_probes,
        "live_docker_probes": live_probes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run evaluator integrity and sandbox security audit.")
    parser.add_argument("--benchmark", default="benchmarks/test")
    parser.add_argument("--sandbox-config", default="configs/sandbox.yaml")
    parser.add_argument("--live-docker", action="store_true")
    args = parser.parse_args(argv)

    result = run_security_audit(
        args.benchmark,
        sandbox_config_path=args.sandbox_config,
        run_live_docker_probes=args.live_docker,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
