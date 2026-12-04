"""CLI: Evaluate a base or RL-trained coding agent on a benchmark split.

Example:
    python -m coding_rl.evaluate --model base --split test
    python -m coding_rl.evaluate --model runs/ppo/best --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.coding_agent import CodingAgent
from agent.policy import HFCodePolicy
from coding_rl.config_loader import (
    build_reward_config,
    build_sandbox,
    load_yaml,
    resolve_split_tasks,
)
from evaluation.evaluator import evaluate_agent
from training.ppo_trainer import set_global_seeds


def _resolve_model_path(model_arg: str, ppo_cfg: dict) -> str:
    if model_arg == "base":
        return str(ppo_cfg["model"]["name_or_path"])
    return model_arg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate coding agent pass@1 on a split.")
    parser.add_argument("--model", required=True, help="'base' or path to saved checkpoint")
    parser.add_argument("--split", default="test", help="train | val | test | path")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--ppo-config", default="configs/ppo.yaml")
    parser.add_argument("--self-correction", action="store_true", help="Enable iterative revision")
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    eval_cfg = load_yaml(args.eval_config)
    ppo_cfg = load_yaml(args.ppo_config)
    set_global_seeds(int(eval_cfg.get("seed", 20260515)))

    tasks = resolve_split_tasks(args.split, eval_cfg.get("benchmark_config", "configs/benchmark.yaml"))
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    model_path = _resolve_model_path(args.model, ppo_cfg)
    model_cfg = ppo_cfg.get("model", {})
    policy = HFCodePolicy(
        model_path,
        dtype=str(model_cfg.get("dtype", "float32")),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        revision=model_cfg.get("revision") if args.model == "base" else None,
    )
    sandbox = build_sandbox(eval_cfg.get("sandbox_config", "configs/sandbox.yaml"))
    reward_cfg = build_reward_config(eval_cfg.get("reward_config", "configs/reward.yaml"))

    sc_cfg = eval_cfg.get("self_correction", {})
    use_sc = args.self_correction or bool(sc_cfg.get("enabled", False))
    max_attempts = args.max_attempts or int(sc_cfg.get("max_attempts", 3))

    agent = CodingAgent(
        policy,
        sandbox,
        reward_config=reward_cfg,
        max_new_tokens=int(eval_cfg.get("max_new_tokens", 384)),
        temperature=float(eval_cfg.get("temperature", 0.0)),
        top_p=float(eval_cfg.get("top_p", 1.0)),
        do_sample=bool(eval_cfg.get("do_sample", False)),
    )

    label = args.model.replace("/", "_")
    out_path = args.out or (Path("runs/eval") / f"{label}__{args.split}.json")
    report = evaluate_agent(
        agent,
        tasks,
        label=args.model,
        split=args.split,
        self_correction=use_sc,
        max_attempts=max_attempts,
        out_path=out_path,
    )
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
