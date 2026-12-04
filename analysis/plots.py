"""Generate the 10 required evaluation and training graphs (Section 17)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_training_metrics(metrics_path: str | Path) -> list[dict[str, Any]]:
    path = Path(metrics_path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_all_plots(
    *,
    base_report: dict[str, Any],
    rl_report: dict[str, Any],
    training_metrics: list[dict[str, Any]],
    out_dir: str | Path = "runs/plots",
) -> list[Path]:
    """Render all 10 Section 17 plots from evaluation and training logs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    base_sum = base_report["summary"]
    rl_sum = rl_report["summary"]

    # 1. Pass@1: base vs. RL
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar([base_sum["label"], rl_sum["label"]], [base_sum["pass_at_1"], rl_sum["pass_at_1"]], color=["#6c757d", "#1f77b4"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Pass@1")
    ax.set_title("Pass@1: Base vs. RL")
    saved.append(_save_fig(fig, out / "01_pass_at_1_base_vs_rl.png"))

    steps = [m["step"] for m in training_metrics]
    # 2. Pass@1 (full_pass_rate) vs. training steps
    fig, ax = plt.subplots(figsize=(6, 4))
    if steps:
        ax.plot(steps, [m.get("full_pass_rate", 0.0) for m in training_metrics], marker="o", label="Train rollout pass@1")
        val_pts = [(m["step"], m["val_pass_at_1"]) for m in training_metrics if "val_pass_at_1" in m]
        if val_pts:
            ax.plot([p[0] for p in val_pts], [p[1] for p in val_pts], marker="s", label="Val pass@1")
        ax.legend()
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Pass@1")
    ax.set_title("Pass@1 vs. Training Steps")
    saved.append(_save_fig(fig, out / "02_pass_at_1_vs_steps.png"))

    # 3. Average tests passed vs. training steps
    fig, ax = plt.subplots(figsize=(6, 4))
    if steps:
        ax.plot(steps, [m.get("test_pass_rate", 0.0) for m in training_metrics], marker="o", color="#2ca02c")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Average Test Pass Fraction")
    ax.set_title("Average Tests Passed vs. Training Steps")
    saved.append(_save_fig(fig, out / "03_avg_tests_passed_vs_steps.png"))

    # 4. Reward vs. training steps
    fig, ax = plt.subplots(figsize=(6, 4))
    if steps:
        ax.plot(steps, [m.get("episode_reward", 0.0) for m in training_metrics], marker="o", color="#ff7f0e")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title("Reward vs. Training Steps")
    saved.append(_save_fig(fig, out / "04_reward_vs_steps.png"))

    # 5. PPO KL divergence over training
    fig, ax = plt.subplots(figsize=(6, 4))
    if steps:
        ax.plot(steps, [m.get("kl_divergence", 0.0) for m in training_metrics], marker="o", color="#9467bd")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("KL Divergence")
    ax.set_title("PPO KL Divergence Over Training")
    saved.append(_save_fig(fig, out / "05_ppo_kl_over_training.png"))

    # 6. Failure-category distribution before and after RL
    cats = sorted(set(base_sum.get("failure_distribution", {})) | set(rl_sum.get("failure_distribution", {})))
    fig, ax = plt.subplots(figsize=(7, 4))
    if cats:
        x = list(range(len(cats)))
        w = 0.35
        ax.bar([i - w / 2 for i in x], [base_sum["failure_distribution"].get(c, 0) for c in cats], width=w, label="Base")
        ax.bar([i + w / 2 for i in x], [rl_sum["failure_distribution"].get(c, 0) for c in cats], width=w, label="RL")
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=25, ha="right")
        ax.legend()
    ax.set_ylabel("Task Count")
    ax.set_title("Outcome Distribution Before and After RL")
    saved.append(_save_fig(fig, out / "06_failure_distribution_before_after.png"))

    # 7. Pass@1 by task difficulty
    diffs = sorted(set(base_sum.get("by_difficulty", {})) | set(rl_sum.get("by_difficulty", {})))
    fig, ax = plt.subplots(figsize=(6, 4))
    if diffs:
        x = list(range(len(diffs)))
        w = 0.35
        ax.bar([i - w / 2 for i in x], [base_sum["by_difficulty"].get(d, {}).get("pass_at_1", 0.0) for d in diffs], width=w, label="Base")
        ax.bar([i + w / 2 for i in x], [rl_sum["by_difficulty"].get(d, {}).get("pass_at_1", 0.0) for d in diffs], width=w, label="RL")
        ax.set_xticks(x)
        ax.set_xticklabels(diffs)
        ax.set_ylim(0, 1.05)
        ax.legend()
    ax.set_ylabel("Pass@1")
    ax.set_title("Pass@1 by Task Difficulty")
    saved.append(_save_fig(fig, out / "07_pass_at_1_by_difficulty.png"))

    # 8. Pass@1 by task category
    tcats = sorted(set(base_sum.get("by_category", {})) | set(rl_sum.get("by_category", {})))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    if tcats:
        x = list(range(len(tcats)))
        w = 0.35
        ax.bar([i - w / 2 for i in x], [base_sum["by_category"].get(c, {}).get("pass_at_1", 0.0) for c in tcats], width=w, label="Base")
        ax.bar([i + w / 2 for i in x], [rl_sum["by_category"].get(c, {}).get("pass_at_1", 0.0) for c in tcats], width=w, label="RL")
        ax.set_xticks(x)
        ax.set_xticklabels(tcats, rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.legend()
    ax.set_ylabel("Pass@1")
    ax.set_title("Pass@1 by Task Category")
    saved.append(_save_fig(fig, out / "08_pass_at_1_by_category.png"))

    # 9. Latency vs. success rate
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for s, marker in [(base_sum, "o"), (rl_sum, "s")]:
        ax.scatter([s.get("mean_total_latency", 0.0)], [s["pass_at_1"]], s=90, marker=marker, label=s["label"])
    ax.set_xlabel("Mean Total Latency (s)")
    ax.set_ylabel("Pass@1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Latency vs. Success Rate")
    ax.legend()
    saved.append(_save_fig(fig, out / "09_latency_vs_success_rate.png"))

    # 10. Training reward vs. actual held-out pass@1
    fig, ax = plt.subplots(figsize=(5.5, 4))
    final_train_reward = training_metrics[-1]["episode_reward"] if training_metrics else rl_sum.get("mean_reward", 0.0)
    ax.scatter([final_train_reward], [rl_sum["pass_at_1"]], s=100, color="#d62728", label=rl_sum["label"])
    ax.set_xlabel("Final Training Episode Reward")
    ax.set_ylabel("Held-Out Test Pass@1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Training Reward vs. Held-Out Pass@1")
    ax.legend()
    saved.append(_save_fig(fig, out / "10_training_reward_vs_heldout_pass1.png"))

    return saved
