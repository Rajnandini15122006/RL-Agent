"""Policy abstractions for HuggingFace causal LMs and deterministic test policies."""

from __future__ import annotations

import dataclasses
import time
from typing import Protocol, Sequence


@dataclasses.dataclass(frozen=True)
class GenerationOutput:
    """Raw generation text plus efficiency telemetry."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    generation_time: float


class CodePolicy(Protocol):
    """Protocol implemented by trainable HF policies and deterministic test policies."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: bool = False,
    ) -> GenerationOutput:
        ...


class HFCodePolicy:
    """HuggingFace causal-LM wrapper supporting fixed greedy eval and sampled RL rollouts."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str | None = None,
        dtype: str = "float32",
        trust_remote_code: bool = False,
        revision: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = getattr(torch, dtype, torch.float32)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            revision=revision,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        ).to(self.device)
        self.model.eval()

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except TypeError:
                pass
        return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages) + "\n\n[ASSISTANT]\n"

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: bool = False,
    ) -> GenerationOutput:
        import torch

        prompt = self.format_messages(messages)
        inputs = {
            k: v.to(self.device)
            for k, v in self.tokenizer(prompt, return_tensors="pt").items()
        }
        prompt_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample and temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - t0

        new_ids = output_ids[0, prompt_tokens:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return GenerationOutput(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_ids.shape[0]),
            generation_time=elapsed,
        )


class ScriptedPolicy:
    """Deterministic sequence policy for reproducible unit and integration tests."""

    def __init__(self, responses: dict[str, Sequence[str]]) -> None:
        self._responses = responses
        self._call_counts: dict[str, int] = {}

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: bool = False,
    ) -> GenerationOutput:
        user_text = messages[1]["content"] if len(messages) > 1 else messages[-1]["content"]
        task_id = "default"
        for line in user_text.splitlines():
            if line.startswith("Task ID:"):
                task_id = line.split(":", 1)[1].strip()
                break
        seq = self._responses.get(task_id, self._responses.get("default", ["```python\npass\n```"]))
        idx = self._call_counts.get(task_id, 0)
        self._call_counts[task_id] = idx + 1
        chosen = seq[min(idx, len(seq) - 1)]
        return GenerationOutput(
            text=chosen,
            prompt_tokens=max(1, len(user_text.split())),
            completion_tokens=max(1, len(chosen.split())),
            generation_time=0.001,
        )
