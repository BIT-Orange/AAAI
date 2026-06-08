"""Cache-aware GRPO reward functions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

from .kv import KVConfig, estimate_kv_cache
from .verifier import extract_final_number, extract_gsm8k_gold, is_correct_completion


@dataclass
class RewardConfig:
    lambda_token: float = 0.15
    mu_kv_page: float = 0.10
    page_size: int = 16
    max_completion_tokens: int = 256
    max_prompt_tokens: int = 512
    correctness_reward: float = 1.0
    incorrect_reward: float = 0.0


def text_from_model_io(value: Any) -> str:
    """Convert TRL standard or conversational prompt/completion objects to text."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("content", ""))
    if isinstance(value, (list, tuple)):
        parts: List[str] = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("content", "")))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(value)


def count_tokens(text: str, tokenizer: Any = None) -> int:
    """Count tokens with a tokenizer when available, else use a whitespace proxy."""

    if tokenizer is not None:
        encoded = tokenizer(text, add_special_tokens=False)
        input_ids = encoded.get("input_ids", [])
        return len(input_ids)
    stripped = text.strip()
    return len(stripped.split()) if stripped else 0


class CacheAwareReward:
    """Callable reward function compatible with TRL GRPOTrainer."""

    def __init__(
        self,
        config: Optional[RewardConfig] = None,
        tokenizer: Any = None,
        kv_config: Optional[KVConfig] = None,
    ) -> None:
        self.config = config or RewardConfig()
        self.tokenizer = tokenizer
        self.kv_config = kv_config or KVConfig(page_size=self.config.page_size)
        self.last_details: List[Dict[str, Any]] = []

    @classmethod
    def from_dict(
        cls,
        config: Dict[str, Any],
        tokenizer: Any = None,
        kv_config: Optional[KVConfig] = None,
    ) -> "CacheAwareReward":
        reward_config = RewardConfig(
            lambda_token=float(config.get("lambda_token", 0.15)),
            mu_kv_page=float(config.get("mu_kv_page", 0.10)),
            page_size=int(config.get("page_size", 16)),
            max_completion_tokens=int(config.get("max_completion_tokens", 256)),
            max_prompt_tokens=int(config.get("max_prompt_tokens", 512)),
            correctness_reward=float(config.get("correctness_reward", 1.0)),
            incorrect_reward=float(config.get("incorrect_reward", 0.0)),
        )
        if kv_config is None:
            kv_config = KVConfig(page_size=reward_config.page_size)
        return cls(reward_config, tokenizer=tokenizer, kv_config=kv_config)

    def __call__(self, prompts: Sequence[Any], completions: Sequence[Any], **kwargs: Any) -> List[float]:
        """Return scalar rewards for TRL GRPOTrainer."""

        answers = kwargs.get("answer")
        if answers is None:
            answers = kwargs.get("answers")
        if answers is None:
            answers = [None] * len(completions)
        elif isinstance(answers, (str, bytes)) or not isinstance(answers, (list, tuple)):
            answers = [answers] * len(completions)

        details = self.score_batch(prompts, completions, answers)
        self.last_details = details
        return [float(item["reward"]) for item in details]

    def score_batch(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        answers: Sequence[Any],
    ) -> List[Dict[str, Any]]:
        """Score a batch and return detailed reward components."""

        output: List[Dict[str, Any]] = []
        for prompt, completion, answer in zip(prompts, completions, answers):
            output.append(self.score_one(prompt, completion, answer))
        return output

    def score_one(self, prompt: Any, completion: Any, answer: Any) -> Dict[str, Any]:
        """Score one sample and expose the full accounting record."""

        prompt_text = text_from_model_io(prompt)
        completion_text = text_from_model_io(completion)
        prompt_tokens = count_tokens(prompt_text, self.tokenizer)
        completion_tokens = count_tokens(completion_text, self.tokenizer)
        kv_estimate = estimate_kv_cache(prompt_tokens, completion_tokens, self.kv_config)

        correct = is_correct_completion(completion_text, answer)
        correctness = self.config.correctness_reward if correct else self.config.incorrect_reward
        token_cost = completion_tokens / float(max(1, self.config.max_completion_tokens))
        max_total_tokens = max(1, self.config.max_prompt_tokens + self.config.max_completion_tokens)
        max_pages = max(1, (max_total_tokens + self.config.page_size - 1) // self.config.page_size)
        kv_page_cost = kv_estimate.pages / float(max_pages)
        reward = correctness - self.config.lambda_token * token_cost - self.config.mu_kv_page * kv_page_cost

        return {
            "reward": reward,
            "correct": bool(correct),
            "correctness_reward": correctness,
            "token_cost": token_cost,
            "kv_page_cost": kv_page_cost,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": kv_estimate.total_tokens,
            "kv_pages": kv_estimate.pages,
            "kv_reserved_tokens": kv_estimate.reserved_tokens,
            "kv_bytes": kv_estimate.kv_bytes,
            "predicted_answer": extract_final_number(completion_text),
            "gold_answer": extract_gsm8k_gold(answer),
            "reward_config": asdict(self.config),
        }
