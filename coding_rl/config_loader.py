"""Shared YAML configuration and component factory helpers for coding_rl CLIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from benchmarks.schema import CodingTask, load_split
from rewards.reward_fn import RewardConfig
from sandbox.docker_sandbox import DockerSandbox, SandboxConfig


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def resolve_split_tasks(split_or_path: str, benchmark_cfg_path: str | Path = "configs/benchmark.yaml") -> list[CodingTask]:
    candidate = Path(split_or_path)
    if candidate.is_file():
        return load_split(candidate)
    if candidate.is_dir() and (candidate / "tasks.jsonl").exists():
        return load_split(candidate / "tasks.jsonl")

    cfg = load_yaml(benchmark_cfg_path)
    splits = cfg.get("splits", {})
    if split_or_path in splits:
        return load_split(splits[split_or_path])
    return load_split(Path(cfg.get("root_dir", "benchmarks")) / split_or_path / "tasks.jsonl")


def build_sandbox(sandbox_cfg_path: str | Path = "configs/sandbox.yaml") -> DockerSandbox:
    cfg = SandboxConfig.from_dict(load_yaml(sandbox_cfg_path))
    return DockerSandbox(cfg)


def build_reward_config(reward_cfg_path: str | Path = "configs/reward.yaml") -> RewardConfig:
    return RewardConfig.from_dict(load_yaml(reward_cfg_path))
