"""Task schema, split loading, and duplicate/near-duplicate leakage detection."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any

VALID_CATEGORIES = frozenset(
    {
        "function_implementation",
        "debugging",
        "algorithmic",
        "data_processing",
        "edge_case",
    }
)
VALID_DIFFICULTIES = frozenset({"easy", "medium", "hard"})

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclasses.dataclass(frozen=True)
class ResourceLimits:
    """Execution resource bounds enforced per task inside the sandbox."""

    timeout_seconds: float = 5.0
    memory_mb: int = 256
    cpus: float = 1.0
    pids_limit: int = 32

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ResourceLimits":
        if not data:
            return cls()
        return cls(
            timeout_seconds=float(data.get("timeout_seconds", 5.0)),
            memory_mb=int(data.get("memory_mb", 256)),
            cpus=float(data.get("cpus", 1.0)),
            pids_limit=int(data.get("pids_limit", 32)),
        )


@dataclasses.dataclass(frozen=True)
class CodingTask:
    """Single coding benchmark task with separated public spec and hidden tests."""

    task_id: str
    split: str
    category: str
    difficulty: str
    title: str
    prompt: str
    input_spec: str
    expected_interface: str
    entrypoint: str
    starter_code: str
    hidden_tests: list[str]
    resource_limits: ResourceLimits = dataclasses.field(default_factory=ResourceLimits)
    deterministic: bool = True
    tags: list[str] = dataclasses.field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CodingTask":
        return cls(
            task_id=str(data["task_id"]),
            split=str(data["split"]),
            category=str(data["category"]),
            difficulty=str(data["difficulty"]),
            title=str(data["title"]),
            prompt=str(data["prompt"]),
            input_spec=str(data["input_spec"]),
            expected_interface=str(data["expected_interface"]),
            entrypoint=str(data["entrypoint"]),
            starter_code=str(data.get("starter_code", "")),
            hidden_tests=[str(t) for t in data["hidden_tests"]],
            resource_limits=ResourceLimits.from_dict(data.get("resource_limits")),
            deterministic=bool(data.get("deterministic", True)),
            tags=[str(t) for t in data.get("tags", [])],
        )

    def to_public_dict(self) -> dict[str, Any]:
        """Return only agent-visible task fields; never expose hidden_tests."""
        return {
            "task_id": self.task_id,
            "category": self.category,
            "difficulty": self.difficulty,
            "title": self.title,
            "prompt": self.prompt,
            "input_spec": self.input_spec,
            "expected_interface": self.expected_interface,
            "entrypoint": self.entrypoint,
            "starter_code": self.starter_code,
        }


@dataclasses.dataclass(frozen=True)
class LeakageReport:
    """Cross-split duplicate and near-duplicate check summary."""

    duplicate_ids: list[tuple[str, str, str]]
    exact_prompt_hashes: list[tuple[str, str]]
    near_duplicates: list[tuple[str, str, float]]

    @property
    def is_clean(self) -> bool:
        return not (self.duplicate_ids or self.exact_prompt_hashes or self.near_duplicates)


def validate_task(task: CodingTask) -> list[str]:
    """Validate required fields, categories, interface, and hidden tests."""
    errors: list[str] = []
    if not task.task_id.strip():
        errors.append("task_id must be non-empty")
    if task.split not in {"train", "val", "test"}:
        errors.append(f"{task.task_id}: invalid split '{task.split}'")
    if task.category not in VALID_CATEGORIES:
        errors.append(f"{task.task_id}: invalid category '{task.category}'")
    if task.difficulty not in VALID_DIFFICULTIES:
        errors.append(f"{task.task_id}: invalid difficulty '{task.difficulty}'")
    if not task.prompt.strip():
        errors.append(f"{task.task_id}: prompt must be non-empty")
    if not task.input_spec.strip():
        errors.append(f"{task.task_id}: input_spec must be non-empty")
    if not task.expected_interface.strip():
        errors.append(f"{task.task_id}: expected_interface must be non-empty")
    if not task.entrypoint.strip():
        errors.append(f"{task.task_id}: entrypoint must be non-empty")
    if not task.hidden_tests:
        errors.append(f"{task.task_id}: hidden_tests must be non-empty")
    if task.resource_limits.timeout_seconds <= 0:
        errors.append(f"{task.task_id}: timeout_seconds must be positive")
    if task.resource_limits.memory_mb <= 0:
        errors.append(f"{task.task_id}: memory_mb must be positive")
    if task.entrypoint and task.entrypoint not in task.expected_interface:
        errors.append(f"{task.task_id}: entrypoint '{task.entrypoint}' missing in expected_interface")
    return errors


def _normalize_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _ngrams(tokens: list[str], n: int = 3) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def check_split_leakage(
    splits: dict[str, list[CodingTask]],
    *,
    jaccard_threshold: float = 0.85,
) -> LeakageReport:
    """Detect duplicate IDs, identical prompts, or near-duplicate tasks across splits."""
    duplicate_ids: list[tuple[str, str, str]] = []
    exact_prompt_hashes: list[tuple[str, str]] = []
    near_duplicates: list[tuple[str, str, float]] = []

    seen_ids: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    split_items: list[tuple[str, CodingTask, set[tuple[str, ...]]]] = []

    for split_name, tasks in splits.items():
        for task in tasks:
            if task.task_id in seen_ids:
                duplicate_ids.append((task.task_id, seen_ids[task.task_id], split_name))
            else:
                seen_ids[task.task_id] = split_name

            norm = _normalize_text(f"{task.title} {task.prompt} {task.expected_interface}")
            digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
            label = f"{split_name}:{task.task_id}"
            if digest in seen_hashes:
                exact_prompt_hashes.append((seen_hashes[digest], label))
            else:
                seen_hashes[digest] = label

            tokens = norm.split()
            split_items.append((split_name, task, _ngrams(tokens, n=3)))

    for i in range(len(split_items)):
        split_a, task_a, grams_a = split_items[i]
        for j in range(i + 1, len(split_items)):
            split_b, task_b, grams_b = split_items[j]
            if split_a == split_b:
                continue
            sim = _jaccard(grams_a, grams_b)
            if sim >= jaccard_threshold:
                near_duplicates.append(
                    (f"{split_a}:{task_a.task_id}", f"{split_b}:{task_b.task_id}", round(sim, 4))
                )

    return LeakageReport(
        duplicate_ids=duplicate_ids,
        exact_prompt_hashes=exact_prompt_hashes,
        near_duplicates=near_duplicates,
    )


def load_split(split_path: str | Path) -> list[CodingTask]:
    """Load tasks from a JSONL file and validate every entry."""
    path = Path(split_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark split not found: {path}")
    tasks: list[CodingTask] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
        task = CodingTask.from_dict(payload)
        errs = validate_task(task)
        if errs:
            raise ValueError(f"Invalid task at {path}:{line_no}: {'; '.join(errs)}")
        tasks.append(task)
    return tasks


def load_all_splits(root_dir: str | Path = "benchmarks") -> dict[str, list[CodingTask]]:
    """Load train, val, and test splits from the benchmark root directory."""
    root = Path(root_dir)
    return {
        split: load_split(root / split / "tasks.jsonl")
        for split in ("train", "val", "test")
    }
