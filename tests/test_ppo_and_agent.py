"""End-to-end tests for CodingRLEnv, PPO updates, self-correction, evaluation, and plotting."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from agent.coding_agent import CodingAgent
from agent.policy import ScriptedPolicy
from analysis.plots import generate_all_plots
from benchmarks.schema import CodingTask, load_split
from evaluation.evaluator import analyze_failures, compare_reports, evaluate_agent
from rewards.reward_fn import RewardConfig
from sandbox.docker_sandbox import RUNNER_TEMPLATE_PATH
from sandbox.feedback import ExecutionFeedback
from training.env import CodingRLEnv
from training.ppo_trainer import PPOHyperParams, PPOTrainer

ROOT = Path(__file__).resolve().parents[1]


class LocalRunnerTestSandbox:
    """In-test runner calling runner_template.py (NEVER used in production CLI)."""

    def execute(self, code: str, hidden_tests: list[str], *, limits=None) -> ExecutionFeedback:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            c = d / "c.py"
            t = d / "t.json"
            c.write_text(code, encoding="utf-8")
            t.write_text(json.dumps(hidden_tests), encoding="utf-8")
            out = subprocess.check_output(
                [sys.executable, str(RUNNER_TEMPLATE_PATH), str(c), str(t)],
                text=True,
            )
            payload = json.loads(out)
            return ExecutionFeedback(
                compile_status=payload["compile_status"],
                runtime_status=payload["runtime_status"],
                tests_passed=payload["tests_passed"],
                tests_failed=payload["tests_failed"],
                total_tests=payload["total_tests"],
                timeout=False,
                exit_code=0,
                stderr_category=payload["stderr_category"],
                execution_time=payload["execution_time"],
                resource_limit_hit=False,
                stderr=payload["stderr"],
                sandbox_mode="test_harness",
            )


class _TinyTokenizer:
    """Minimal deterministic tokenizer for offline GPT2 PPO smoke testing."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.chat_template = None

    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64):
        ids = [((ord(ch) % (self.vocab_size - 4)) + 2) for ch in text[:max_length]]
        if not ids:
            ids = [2]
        tensor = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return "```python\ndef safe_div(a: int, b: int, default=None):\n    return default if b == 0 else a // b\n```"

    def save_pretrained(self, out_dir: str | Path) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "tiny_tok.json").write_text("{}", encoding="utf-8")


def test_ppo_rollout_update_and_checkpoint(tmp_path: Path) -> None:
    tasks = load_split(ROOT / "benchmarks" / "train" / "tasks.jsonl")[:2]
    cfg = GPT2Config(
        vocab_size=128,
        n_positions=128,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
    )
    model = GPT2LMHeadModel(cfg)
    tok = _TinyTokenizer(vocab_size=128)
    env = CodingRLEnv(LocalRunnerTestSandbox(), reward_config=RewardConfig(mode="shaped"))
    hparams = PPOHyperParams(
        num_epochs=1,
        rollout_batch_size=2,
        mini_batch_size=2,
        ppo_epochs=1,
        max_prompt_length=32,
        max_new_tokens=6,
        seed=20260515,
    )
    trainer = PPOTrainer(model, tok, env, hparams, device="cpu", output_dir=tmp_path / "ppo")

    before_weight = next(model.parameters()).detach().clone()
    history = trainer.train(tasks, save_every_steps=1)
    after_weight = next(model.parameters()).detach().clone()

    assert len(history) == 1
    m = history[0]
    for key in ("policy_loss", "value_loss", "entropy", "kl_divergence", "episode_reward", "test_pass_rate"):
        assert key in m
    assert not torch.equal(before_weight, after_weight)
    assert (tmp_path / "ppo" / "best" / "value_head.pt").exists()
    assert (tmp_path / "ppo" / "training_metrics.jsonl").exists()


def test_self_correction_evaluation_and_all_10_plots(tmp_path: Path) -> None:
    test_tasks = load_split(ROOT / "benchmarks" / "test" / "tasks.jsonl")[:3]
    refs = json.loads((ROOT / "benchmarks" / "reference_solutions.json").read_text(encoding="utf-8"))

    # Base policy gets task 0 wrong on attempt 1, RL / self-correction passes more
    base_policy = ScriptedPolicy(
        {
            test_tasks[0].task_id: ["```python\ndef caesar_shift(text, k):\n    return text\n```"],
            test_tasks[1].task_id: ["```python\ndef spiral_order(matrix):\n    return []\n```"],
            test_tasks[2].task_id: [f"```python\n{refs[test_tasks[2].task_id]}\n```"],
        }
    )
    sc_policy = ScriptedPolicy(
        {
            test_tasks[0].task_id: [
                "```python\ndef caesar_shift(text, k):\n    return text\n```",
                f"```python\n{refs[test_tasks[0].task_id]}\n```",
            ],
            test_tasks[1].task_id: [f"```python\n{refs[test_tasks[1].task_id]}\n```"],
            test_tasks[2].task_id: [f"```python\n{refs[test_tasks[2].task_id]}\n```"],
        }
    )

    sbx = LocalRunnerTestSandbox()
    base_agent = CodingAgent(base_policy, sbx)
    sc_agent = CodingAgent(sc_policy, sbx)

    base_rep = evaluate_agent(base_agent, test_tasks, label="base", split="test", out_path=tmp_path / "base.json")
    rl_rep = evaluate_agent(sc_agent, test_tasks, label="rl_sc", split="test", self_correction=True, max_attempts=2, out_path=tmp_path / "rl.json")

    assert base_rep["summary"]["pass_at_1"] < rl_rep["summary"]["pass_at_1"]
    comp = compare_reports([base_rep, rl_rep])
    assert comp["pass_at_1_delta"] > 0

    fail_info = analyze_failures(base_rep)
    assert fail_info["total_failures"] == 2

    metrics = [
        {"step": 1, "episode_reward": 0.2, "test_pass_rate": 0.4, "full_pass_rate": 0.3, "kl_divergence": 0.01, "val_pass_at_1": 0.3},
        {"step": 2, "episode_reward": 0.7, "test_pass_rate": 0.8, "full_pass_rate": 0.7, "kl_divergence": 0.03, "val_pass_at_1": 0.7},
    ]
    plots = generate_all_plots(base_report=base_rep, rl_report=rl_rep, training_metrics=metrics, out_dir=tmp_path / "plots")
    assert len(plots) == 10
    for p in plots:
        assert p.exists() and p.stat().st_size > 0
