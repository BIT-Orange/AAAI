"""Reward and metrics for PAGE-RLVR page-selection experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Set

from .page_data import PageSample, selected_page_text, token_count


@dataclass
class PageRewardConfig:
    answer_reward: float = 1.0
    page_penalty: float = 0.10
    token_penalty: float = 0.03
    invalid_penalty: float = 0.0
    max_decode_tokens: int = 64


def _as_set(values: Iterable[int]) -> Set[int]:
    return set(int(value) for value in values)


class PageSelectionReward:
    """Verifiable reward proxy for selected KV pages."""

    def __init__(self, config: PageRewardConfig) -> None:
        self.config = config

    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "PageSelectionReward":
        return cls(
            PageRewardConfig(
                answer_reward=float(config.get("answer_reward", config.get("answer", 1.0))),
                page_penalty=float(config.get("page_penalty", 0.10)),
                token_penalty=float(config.get("token_penalty", 0.03)),
                invalid_penalty=float(config.get("invalid_penalty", 0.0)),
                max_decode_tokens=int(config.get("max_decode_tokens", 64)),
            )
        )

    def score(self, sample: PageSample, selected_page_ids: Iterable[int]) -> Dict[str, Any]:
        selected = sorted(_as_set(selected_page_ids))
        support = _as_set(sample.support_page_ids)
        selected_set = _as_set(selected)
        support_hits = len(support.intersection(selected_set))
        support_recall = support_hits / float(max(1, len(support)))
        correct = support.issubset(selected_set)

        selected_text = selected_page_text(sample, selected)
        evidence_tokens = token_count(selected_text)
        completion_tokens = 12 if correct else 32
        page_ratio = len(selected) / float(max(1, len(sample.pages)))
        token_cost = completion_tokens / float(max(1, self.config.max_decode_tokens))
        answer_score = self.config.answer_reward if correct else 0.0
        invalid_cost = 0.0 if selected else 1.0
        reward = (
            answer_score
            - self.config.page_penalty * page_ratio
            - self.config.token_penalty * token_cost
            - self.config.invalid_penalty * invalid_cost
        )

        return {
            "reward": reward,
            "correct": bool(correct),
            "answer_score": answer_score,
            "page_cost": page_ratio,
            "token_cost": token_cost,
            "invalid_cost": invalid_cost,
            "completion_tokens": completion_tokens,
            "selected_pages": len(selected),
            "total_pages": len(sample.pages),
            "page_ratio": page_ratio,
            "support_hits": support_hits,
            "support_recall": support_recall,
            "estimated_kv_pages": len(selected),
            "estimated_kv_bytes": estimate_page_kv_bytes(len(selected)),
            "evidence_tokens": evidence_tokens,
            "predicted_answer": sample.answer if correct else "UNKNOWN",
            "gold_answer": sample.answer,
        }


def estimate_page_kv_bytes(selected_pages: int, page_size: int = 16) -> int:
    # Qwen2.5-3B-ish proxy: 36 layers, 2 KV heads, 128-d head, bf16 K+V.
    return int(selected_pages) * page_size * 36 * 2 * 128 * 2 * 2


def normalize_advantages(rewards: List[float], epsilon: float = 1e-6) -> List[float]:
    if not rewards:
        return []
    mean_reward = sum(rewards) / float(len(rewards))
    variance = sum((reward - mean_reward) ** 2 for reward in rewards) / float(len(rewards))
    std = variance ** 0.5
    return [(reward - mean_reward) / (std + epsilon) for reward in rewards]
