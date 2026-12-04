"""Programmatic ablation matrix runner covering Sections 16 & 18."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def build_ablation_configs(base_ppo_cfg: dict, base_reward_cfg: dict) -> list[tuple[str, dict, dict]]:
    """Generate configurations for required reward & PPO ablations (Sections 16, 18)."""
    suite: list[tuple[str, dict, dict]] = []

    # 1. Sparse terminal reward
    r_sparse = copy.deepcopy(base_reward_cfg)
    r_sparse["mode"] = "sparse"
    suite.append(("ablation_sparse_reward", copy.deepcopy(base_ppo_cfg), r_sparse))

    # 2. Remove compile/execution-success component
    r_no_exec = copy.deepcopy(base_reward_cfg)
    r_no_exec["shaped"]["compile_weight"] = 0.0
    r_no_exec["shaped"]["execution_success_weight"] = 0.0
    suite.append(("ablation_no_exec_success", copy.deepcopy(base_ppo_cfg), r_no_exec))

    # 3. Remove test-fraction component
    r_no_frac = copy.deepcopy(base_reward_cfg)
    r_no_frac["shaped"]["test_fraction_weight"] = 0.0
    suite.append(("ablation_no_test_fraction", copy.deepcopy(base_ppo_cfg), r_no_frac))

    # 4. Lower PPO learning rate
    p_lr = copy.deepcopy(base_ppo_cfg)
    p_lr["ppo"]["learning_rate"] = float(base_ppo_cfg["ppo"]["learning_rate"]) * 0.5
    suite.append(("ablation_low_lr", p_lr, copy.deepcopy(base_reward_cfg)))

    # 5. Larger rollout batch size
    p_roll = copy.deepcopy(base_ppo_cfg)
    p_roll["ppo"]["rollout_batch_size"] = int(base_ppo_cfg["ppo"]["rollout_batch_size"]) * 2
    suite.append(("ablation_large_rollout", p_roll, copy.deepcopy(base_reward_cfg)))

    return suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare or run PPO & reward ablations.")
    parser.add_argument("--ppo-config", default="configs/ppo.yaml")
    parser.add_argument("--reward-config", default="configs/reward.yaml")
    parser.add_argument("--execute", action="store_true", help="Actually launch training runs")
    args = parser.parse_args(argv)

    base_ppo = yaml.safe_load(Path(args.ppo_config).read_text(encoding="utf-8"))
    base_rew = yaml.safe_load(Path(args.reward_config).read_text(encoding="utf-8"))
    ablations = build_ablation_configs(base_ppo, base_rew)

    if not args.execute:
        print(json.dumps([name for name, _, _ in ablations], indent=2))
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, p_cfg, r_cfg in ablations:
            r_path = tmp_dir / f"{name}_reward.yaml"
            p_path = tmp_dir / f"{name}_ppo.yaml"
            p_cfg["experiment_name"] = name
            p_cfg["training"]["output_dir"] = f"runs/{name}"
            p_cfg["reward_config"] = str(r_path)
            r_path.write_text(yaml.safe_dump(r_cfg), encoding="utf-8")
            p_path.write_text(yaml.safe_dump(p_cfg), encoding="utf-8")
            subprocess.run(
                [sys.executable, "-m", "coding_rl.train", "--config", str(p_path)],
                check=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
