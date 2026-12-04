"""PPO trainer with frozen reference policy, value head, and execution rewards (Section 12)."""

from __future__ import annotations

import copy
import dataclasses
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.schema import CodingTask
from training.env import CodingRLEnv


@dataclasses.dataclass(frozen=True)
class PPOHyperParams:
    """PPO optimization hyperparameters."""

    num_epochs: int = 4
    rollout_batch_size: int = 8
    mini_batch_size: int = 4
    ppo_epochs: int = 2
    learning_rate: float = 1e-5
    value_learning_rate: float = 5e-5
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    kl_coef: float = 0.05
    target_kl: float = 0.15
    max_grad_norm: float = 1.0
    max_prompt_length: int = 1024
    max_new_tokens: int = 384
    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = 20260515

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "PPOHyperParams":
        ppo = cfg.get("ppo", {})
        gen = cfg.get("generation", {})
        return cls(
            num_epochs=int(ppo.get("num_epochs", 4)),
            rollout_batch_size=int(ppo.get("rollout_batch_size", 8)),
            mini_batch_size=int(ppo.get("mini_batch_size", 4)),
            ppo_epochs=int(ppo.get("ppo_epochs", 2)),
            learning_rate=float(ppo.get("learning_rate", 1e-5)),
            value_learning_rate=float(ppo.get("value_learning_rate", 5e-5)),
            gamma=float(ppo.get("gamma", 1.0)),
            gae_lambda=float(ppo.get("gae_lambda", 0.95)),
            clip_epsilon=float(ppo.get("clip_epsilon", 0.2)),
            value_clip_epsilon=float(ppo.get("value_clip_epsilon", 0.2)),
            value_loss_coef=float(ppo.get("value_loss_coef", 0.5)),
            entropy_coef=float(ppo.get("entropy_coef", 0.01)),
            kl_coef=float(ppo.get("kl_coef", 0.05)),
            target_kl=float(ppo.get("target_kl", 0.15)),
            max_grad_norm=float(ppo.get("max_grad_norm", 1.0)),
            max_prompt_length=int(gen.get("max_prompt_length", 1024)),
            max_new_tokens=int(gen.get("max_new_tokens", 384)),
            temperature=float(gen.get("temperature", 0.7)),
            top_p=float(gen.get("top_p", 0.95)),
            seed=int(cfg.get("seed", 20260515)),
        )


def set_global_seeds(seed: int) -> None:
    """Pin Python, NumPy, and PyTorch RNG state for reproducibility (Section 20)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ValueHead(nn.Module):
    """Scalar value head attached to causal-LM hidden states for PPO advantage estimation."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states).squeeze(-1)


@dataclasses.dataclass
class RolloutSample:
    """Single trajectory collected during PPO rollout."""

    task_id: str
    full_ids: torch.Tensor        # [seq_len]
    action_mask: torch.Tensor     # [seq_len - 1] bool mask over next-token predictions
    old_logprobs: torch.Tensor    # [seq_len - 1]
    ref_logprobs: torch.Tensor    # [seq_len - 1]
    old_values: torch.Tensor      # [seq_len - 1]
    terminal_reward: float
    passed: bool
    test_fraction: float
    failure_category: str


def _format_chat(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except TypeError:
            pass
    return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages) + "\n\n[ASSISTANT]\n"


def _gather_token_logprobs_and_entropy(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities and distribution entropy."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)
    token_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return token_lp, entropy


class PPOTrainer:
    """Self-contained PPO loop with frozen reference policy and execution rewards."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        env: CodingRLEnv,
        hparams: PPOHyperParams,
        *,
        ref_model: nn.Module | None = None,
        device: str | None = None,
        output_dir: str | Path = "runs/ppo",
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if ref_model is None:
            self.ref_model = copy.deepcopy(self.model).to(self.device)
        else:
            self.ref_model = ref_model.to(self.device)
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad_(False)

        hidden_size = int(getattr(self.model.config, "hidden_size", getattr(self.model.config, "n_embd")))
        self.value_head = ValueHead(hidden_size).to(self.device)

        self.env = env
        self.hparams = hparams
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": [p for p in self.model.parameters() if p.requires_grad], "lr": hparams.learning_rate},
                {"params": self.value_head.parameters(), "lr": hparams.value_learning_rate},
            ]
        )
        self.global_step = 0
        self.best_val_score = -1.0

    def _forward_policy_and_value(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        last_hidden = outputs.hidden_states[-1]
        values = self.value_head(last_hidden.float())
        return outputs.logits, values

    @torch.no_grad()
    def collect_rollouts(self, tasks: list[CodingTask]) -> list[RolloutSample]:
        """Sample completions for tasks, execute in sandbox, and record old/ref logprobs."""
        self.model.eval()
        self.value_head.eval()
        samples: list[RolloutSample] = []

        for task in tasks:
            state = self.env.reset(task)
            prompt_str = _format_chat(self.tokenizer, state.messages)
            enc = {
                k: v.to(self.device)
                for k, v in self.tokenizer(
                    prompt_str,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.hparams.max_prompt_length,
                ).items()
            }
            prompt_len = int(enc["input_ids"].shape[1])

            gen_ids = self.model.generate(
                **enc,
                max_new_tokens=self.hparams.max_new_tokens,
                do_sample=True,
                temperature=max(self.hparams.temperature, 1e-4),
                top_p=self.hparams.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            completion_ids = gen_ids[0, prompt_len:]
            if completion_ids.numel() == 0:
                eos_id = self.tokenizer.eos_token_id or 0
                gen_ids = torch.cat(
                    [gen_ids, torch.tensor([[eos_id]], device=self.device, dtype=gen_ids.dtype)],
                    dim=1,
                )
                completion_ids = gen_ids[0, prompt_len:]

            action_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
            step_res = self.env.step(action_text)

            logits, values = self._forward_policy_and_value(gen_ids)
            ref_logits = self.ref_model(input_ids=gen_ids, use_cache=False).logits

            shift_targets = gen_ids[:, 1:]
            old_lp, _ = _gather_token_logprobs_and_entropy(logits[:, :-1, :], shift_targets)
            ref_lp, _ = _gather_token_logprobs_and_entropy(ref_logits[:, :-1, :], shift_targets)

            seq_len_minus_1 = shift_targets.shape[1]
            action_mask = torch.zeros(seq_len_minus_1, dtype=torch.bool, device=self.device)
            action_mask[prompt_len - 1 :] = True

            obs = step_res.observation
            if not step_res.extraction.extracted:
                fail_cat = "extraction_error"
            elif obs is None:
                fail_cat = "unknown"
            elif obs.all_passed:
                fail_cat = "none"
            else:
                fail_cat = obs.stderr_category

            samples.append(
                RolloutSample(
                    task_id=task.task_id,
                    full_ids=gen_ids[0].detach().cpu(),
                    action_mask=action_mask.detach().cpu(),
                    old_logprobs=old_lp[0].detach().cpu(),
                    ref_logprobs=ref_lp[0].detach().cpu(),
                    old_values=values[0, :-1].detach().cpu(),
                    terminal_reward=float(step_res.reward),
                    passed=bool(obs.all_passed) if obs else False,
                    test_fraction=float(obs.test_pass_fraction) if obs else 0.0,
                    failure_category=fail_cat,
                )
            )
        return samples

    def _compute_gae(self, sample: RolloutSample) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-token rewards (KL penalty + terminal reward) and GAE advantages."""
        mask = sample.action_mask
        kl_per_token = sample.old_logprobs - sample.ref_logprobs
        token_rewards = -self.hparams.kl_coef * kl_per_token
        token_rewards = token_rewards * mask.float()

        action_indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        last_idx = int(action_indices[-1].item())
        token_rewards[last_idx] += sample.terminal_reward

        T = token_rewards.shape[0]
        advantages = torch.zeros(T, dtype=torch.float32)
        gae = 0.0
        next_val = 0.0
        for t in reversed(range(T)):
            if not mask[t]:
                continue
            delta = token_rewards[t] + self.hparams.gamma * next_val - sample.old_values[t]
            gae = delta + self.hparams.gamma * self.hparams.gae_lambda * gae
            advantages[t] = gae
            next_val = float(sample.old_values[t].item())

        returns = advantages + sample.old_values
        return advantages, returns

    def update_step(self, samples: list[RolloutSample]) -> dict[str, Any]:
        """Perform clipped PPO policy + value updates and return tracked metrics."""
        if not samples:
            raise ValueError("Cannot run PPO update on an empty rollout batch.")

        self.model.train()
        self.value_head.train()

        # Precompute advantages and normalize across active action tokens
        adv_list: list[torch.Tensor] = []
        ret_list: list[torch.Tensor] = []
        active_advs: list[torch.Tensor] = []
        for s in samples:
            adv, ret = self._compute_gae(s)
            adv_list.append(adv)
            ret_list.append(ret)
            active_advs.append(adv[s.action_mask])

        flat_adv = torch.cat(active_advs)
        adv_mean = flat_adv.mean()
        adv_std = flat_adv.std(unbiased=False).clamp(min=1e-6)
        norm_adv_list = [(adv - adv_mean) / adv_std for adv in adv_list]

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []

        indices = list(range(len(samples)))
        for _ in range(self.hparams.ppo_epochs):
            random.shuffle(indices)
            for start in range(0, len(indices), self.hparams.mini_batch_size):
                batch_idx = indices[start : start + self.hparams.mini_batch_size]
                self.optimizer.zero_grad()

                batch_p_loss = torch.tensor(0.0, device=self.device)
                batch_v_loss = torch.tensor(0.0, device=self.device)
                batch_ent = torch.tensor(0.0, device=self.device)
                batch_kl = torch.tensor(0.0, device=self.device)

                for idx in batch_idx:
                    s = samples[idx]
                    full_ids = s.full_ids.unsqueeze(0).to(self.device)
                    mask = s.action_mask.to(self.device)
                    old_lp = s.old_logprobs.to(self.device)
                    ref_lp = s.ref_logprobs.to(self.device)
                    old_val = s.old_values.to(self.device)
                    adv = norm_adv_list[idx].to(self.device)
                    ret = ret_list[idx].to(self.device)

                    logits, values = self._forward_policy_and_value(full_ids)
                    new_lp, ent = _gather_token_logprobs_and_entropy(logits[:, :-1, :], full_ids[:, 1:])
                    new_lp = new_lp[0]
                    ent = ent[0]
                    new_val = values[0, :-1]

                    m_lp = new_lp[mask]
                    m_old_lp = old_lp[mask]
                    m_ref_lp = ref_lp[mask]
                    m_adv = adv[mask]
                    m_ret = ret[mask]
                    m_val = new_val[mask]
                    m_old_val = old_val[mask]
                    m_ent = ent[mask]

                    ratio = torch.exp(m_lp - m_old_lp)
                    surr1 = ratio * m_adv
                    surr2 = torch.clamp(
                        ratio,
                        1.0 - self.hparams.clip_epsilon,
                        1.0 + self.hparams.clip_epsilon,
                    ) * m_adv
                    p_loss = -torch.min(surr1, surr2).mean()

                    v_clipped = m_old_val + torch.clamp(
                        m_val - m_old_val,
                        -self.hparams.value_clip_epsilon,
                        self.hparams.value_clip_epsilon,
                    )
                    v_loss = 0.5 * torch.max(
                        (m_val - m_ret) ** 2,
                        (v_clipped - m_ret) ** 2,
                    ).mean()

                    ent_mean = m_ent.mean()
                    kl_mean = (m_lp - m_ref_lp).mean()

                    batch_p_loss = batch_p_loss + p_loss
                    batch_v_loss = batch_v_loss + v_loss
                    batch_ent = batch_ent + ent_mean
                    batch_kl = batch_kl + kl_mean

                denom = float(len(batch_idx))
                total_loss = (
                    (batch_p_loss / denom)
                    + self.hparams.value_loss_coef * (batch_v_loss / denom)
                    - self.hparams.entropy_coef * (batch_ent / denom)
                )
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + list(self.value_head.parameters()),
                    self.hparams.max_grad_norm,
                )
                self.optimizer.step()

                policy_losses.append(float((batch_p_loss / denom).item()))
                value_losses.append(float((batch_v_loss / denom).item()))
                entropies.append(float((batch_ent / denom).item()))
                kls.append(float((batch_kl / denom).item()))

            if kls and abs(float(np.mean(kls))) > self.hparams.target_kl * 1.5:
                break

        self.global_step += 1
        fail_counts: dict[str, int] = {}
        for s in samples:
            fail_counts[s.failure_category] = fail_counts.get(s.failure_category, 0) + 1

        metrics = {
            "step": self.global_step,
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "kl_divergence": float(np.mean(kls)),
            "episode_reward": float(np.mean([s.terminal_reward for s in samples])),
            "test_pass_rate": float(np.mean([s.test_fraction for s in samples])),
            "full_pass_rate": float(np.mean([1.0 if s.passed else 0.0 for s in samples])),
            "failure_categories": fail_counts,
        }
        self._append_metrics(metrics)
        return metrics

    def _append_metrics(self, metrics: dict[str, Any]) -> None:
        log_path = self.output_dir / "training_metrics.jsonl"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(metrics) + "\n")

    def save_checkpoint(self, tag: str) -> Path:
        """Persist model, tokenizer, value head, and trainer metadata."""
        ckpt_dir = self.output_dir / tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        torch.save(self.value_head.state_dict(), ckpt_dir / "value_head.pt")
        meta = {
            "global_step": self.global_step,
            "hparams": dataclasses.asdict(self.hparams),
        }
        (ckpt_dir / "ppo_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ckpt_dir

    def train(
        self,
        train_tasks: list[CodingTask],
        *,
        save_every_steps: int = 10,
        eval_callback: Any | None = None,
        eval_every_steps: int = 5,
    ) -> list[dict[str, Any]]:
        """Run multi-epoch PPO optimization over training tasks."""
        set_global_seeds(self.hparams.seed)
        history: list[dict[str, Any]] = []
        pool = list(train_tasks)

        for _epoch in range(self.hparams.num_epochs):
            random.shuffle(pool)
            for start in range(0, len(pool), self.hparams.rollout_batch_size):
                batch = pool[start : start + self.hparams.rollout_batch_size]
                rollouts = self.collect_rollouts(batch)
                metrics = self.update_step(rollouts)

                if eval_callback is not None and (self.global_step % eval_every_steps == 0):
                    val_pass = float(eval_callback(self))
                    metrics["val_pass_at_1"] = val_pass
                    if val_pass >= self.best_val_score:
                        self.best_val_score = val_pass
                        self.save_checkpoint("best")

                history.append(metrics)
                if self.global_step % save_every_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step}")

        self.save_checkpoint("final")
        if not (self.output_dir / "best").exists():
            self.save_checkpoint("best")
        return history
