# Self-Improving Coding Agent via RL from Execution Feedback

End-to-end reinforcement learning pipeline that trains and evaluates a code-generation policy using **real sandboxed execution and unit-test feedback** via **PPO** (Proximal Policy Optimization) with a frozen KL reference policy, least-privilege **Docker sandboxing**, structured execution telemetry, iterative self-correction evaluation, and full reproducibility.

## Architecture

```text
Coding Task ─▶ Policy ─▶ Code Extraction/AST Check ─▶ Docker Sandbox
    ─▶ Compile & Hidden Unit Tests ─▶ Structured ExecutionFeedback
    ─▶ Execution Reward (Sparse / Shaped) ─▶ PPO Update ─▶ Improved Policy
```

## Repository Layout

* `configs/` — YAML configs for PPO (`ppo.yaml`), rewards (`reward.yaml`), benchmark (`benchmark.yaml`), Docker sandbox (`sandbox.yaml`), and evaluation (`eval.yaml`).
* `benchmarks/` — Curated multi-category (`function_implementation`, `debugging`, `algorithmic`, `data_processing`, `edge_case`) train/val/test JSONL splits with hidden tests and cross-split leakage checks (`schema.py`).
* `agent/` — HuggingFace causal-LM policy (`HFCodePolicy`), deterministic prompt builders (`prompts.py`), AST-validated code extractor (`extractor.py`), and single-shot + iterative self-correction agent (`CodingAgent`).
* `sandbox/` — Hardened Docker runner (`Dockerfile.python`, `docker_sandbox.py`, `runner_template.py`) enforcing `--network none`, `--read-only`, `--cap-drop ALL`, `--security-opt no-new-privileges`, memory/CPU/PID limits, wall-clock timeouts, and `ExecutionFeedback` schema (`feedback.py`).
* `rewards/` — Sparse and shaped execution-derived rewards (`reward_fn.py`) keeping full hidden-test success strictly dominant with zero superficial length incentives.
* `training/` — Episodic `CodingRLEnv` MDP formulation (`env.py`) and pure PyTorch/Transformers `PPOTrainer` with value head, GAE, clipped surrogate objective, KL divergence regularization, and checkpointing (`ppo_trainer.py`).
* `evaluation/` — Fixed-protocol `pass@1`, failure categorization, efficiency metrics (tokens, latency), category/difficulty breakdowns, and multi-seed aggregation (`evaluator.py`).
* `analysis/` — Plotting suite (`plots.py`) generating all 10 evaluation and training diagnostics curves.
* `coding_rl/` — CLI entry points (`evaluate`, `train`, `compare`, `analyze_failures`, `security_audit`).
* `tests/` — Unit, integration, PPO-step, leakage, and sandbox security tests.
* `scripts/` — Benchmark generation/verification and ablation runner scripts.
* `runs/` — Checkpoints, evaluation reports, logs, and generated plots.

## Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Build the isolated Python sandbox image (requires running Docker daemon):

```bash
docker build -t coding-rl-sandbox:python3.12 -f sandbox/Dockerfile.python sandbox/
```

## CLI Usage

```bash
# 1. Security & benchmark integrity audit
python -m coding_rl.security_audit --benchmark benchmarks/test

# 2. Establish base-agent pass@1 baseline (deterministic greedy)
python -m coding_rl.evaluate --model base --split test

# 3. Train PPO policy with execution feedback
python -m coding_rl.train --config configs/ppo.yaml

# 4. Evaluate trained checkpoint on held-out test set
python -m coding_rl.evaluate --model runs/ppo/best --split test

# 5. Compare base vs RL models and generate all 10 diagnostic plots
python -m coding_rl.compare --models base rlhf --split test --plots-dir runs/plots

# 6. Failure-category breakdown
python -m coding_rl.analyze_failures --run runs/ppo/best

# 7. Iterative self-correction evaluation (benchmarked separately from single-shot)
python -m coding_rl.evaluate --model runs/ppo/best --split test --self-correction --max-attempts 3
```

## Running Tests

```bash
pytest -q
```

To also run live container execution tests when Docker is active:

```bash
pytest -m docker -v
```
