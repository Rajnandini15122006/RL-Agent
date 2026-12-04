"""CLI: Train the coding agent with PPO using execution-derived rewards.

Example:
    python -m coding_rl.train --config configs/ppo.yaml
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
from training.env import CodingRLEnv
from training.ppo_trainer import PPOHyperParams, PPOTrainer, set_global_seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PPO training with execution feedback.")
    parser.add_argument("--config", default="configs/ppo.yaml")
    parser.add_argument("--reward-mode", choices=["sparse", "shaped"], default=None)
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    hparams = PPOHyperParams.from_dict(cfg)
    set_global_seeds(hparams.seed)

    reward_cfg = build_reward_config(cfg.get("reward_config", "configs/reward.yaml"))
    if args.reward_mode is not None:
        reward_cfg = type(reward_cfg)(**{**reward_cfg.__dict__, "mode": args.reward_mode})

    sandbox = build_sandbox(cfg.get("sandbox_config", "configs/sandbox.yaml"))
    bench_cfg = cfg.get("benchmark_config", "configs/benchmark.yaml")

    train_cfg = cfg.get("training", {})
    train_tasks = resolve_split_tasks(train_cfg.get("train_split", "train"), bench_cfg)
    val_tasks = resolve_split_tasks(train_cfg.get("val_split", "val"), bench_cfg)
    if args.max_tasks > 0:
        train_tasks = train_tasks[: args.max_tasks]

    model_cfg = cfg["model"]
    policy_wrapper = HFCodePolicy(
        model_cfg["name_or_path"],
        dtype=str(model_cfg.get("dtype", "float32")),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        revision=model_cfg.get("revision"),
    )

    if bool(model_cfg.get("use_lora", False)):
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=int(model_cfg.get("lora_r", 16)),
            lora_alpha=int(model_cfg.get("lora_alpha", 32)),
            lora_dropout=float(model_cfg.get("lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
        )
        policy_wrapper.model = get_peft_model(policy_wrapper.model, lora_cfg)

    env = CodingRLEnv(sandbox, reward_config=reward_cfg, max_attempts=1)
    output_dir = Path(train_cfg.get("output_dir", "runs/ppo"))
    trainer = PPOTrainer(
        policy_wrapper.model,
        policy_wrapper.tokenizer,
        env,
        hparams,
        output_dir=output_dir,
    )

    def _val_cb(tr: PPOTrainer) -> float:
        eval_agent = CodingAgent(
            policy_wrapper,
            sandbox,
            reward_config=reward_cfg,
            max_new_tokens=hparams.max_new_tokens,
            temperature=0.0,
            do_sample=False,
        )
        rep = evaluate_agent(eval_agent, val_tasks, label="val", split="val")
        return float(rep["summary"]["pass_at_1"])

    history = trainer.train(
        train_tasks,
        save_every_steps=int(train_cfg.get("save_every_steps", 10)),
        eval_callback=_val_cb,
        eval_every_steps=int(train_cfg.get("eval_every_steps", 5)),
    )
    print(json.dumps({"steps": len(history), "output_dir": str(output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
