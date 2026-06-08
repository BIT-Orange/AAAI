"""Page-selection policies and baseline selectors."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from .page_data import PageSample
from .page_features import FEATURE_NAMES, mean_feature_vector, page_feature_vector, sample_feature_matrix


def total_budget(sample: PageSample, budget_ratio: float) -> int:
    """Convert a page ratio to a page count while respecting forced pages."""

    requested = int(math.ceil(len(sample.pages) * float(budget_ratio)))
    return min(len(sample.pages), max(len(sample.forced_page_ids), requested))


def split_forced_candidates(sample: PageSample) -> Dict[str, List[int]]:
    forced = sorted(set(sample.forced_page_ids))
    forced_set = set(forced)
    candidates = [page.page_id for page in sample.pages if page.page_id not in forced_set]
    return {"forced": forced, "candidates": candidates}


def complete_selection(sample: PageSample, selected: Iterable[int], budget_ratio: float, fill: str = "recent") -> List[int]:
    """Add forced pages and fill to budget using a simple strategy."""

    target = total_budget(sample, budget_ratio)
    selected_set: Set[int] = set(int(page_id) for page_id in selected)
    selected_set.update(sample.forced_page_ids)
    if len(selected_set) >= target:
        return sorted(selected_set)

    remaining = [page.page_id for page in sample.pages if page.page_id not in selected_set]
    if fill == "recent":
        remaining = sorted(remaining, reverse=True)
    else:
        remaining = sorted(remaining)
    for page_id in remaining:
        if len(selected_set) >= target:
            break
        selected_set.add(page_id)
    return sorted(selected_set)


def select_full(sample: PageSample, budget_ratio: float = 1.0, rng: Optional[random.Random] = None) -> List[int]:
    return [page.page_id for page in sample.pages]


def select_sliding(sample: PageSample, budget_ratio: float, rng: Optional[random.Random] = None) -> List[int]:
    return complete_selection(sample, [], budget_ratio, fill="recent")


def select_random(sample: PageSample, budget_ratio: float, rng: Optional[random.Random] = None) -> List[int]:
    local_rng = rng or random.Random()
    parts = split_forced_candidates(sample)
    target = total_budget(sample, budget_ratio)
    need = max(0, target - len(parts["forced"]))
    selected = list(parts["forced"])
    if need:
        selected.extend(local_rng.sample(parts["candidates"], min(need, len(parts["candidates"]))))
    return sorted(selected)


def select_oracle(sample: PageSample, budget_ratio: float, rng: Optional[random.Random] = None) -> List[int]:
    return complete_selection(sample, sample.support_page_ids, budget_ratio, fill="recent")


def select_lexical(sample: PageSample, budget_ratio: float, rng: Optional[random.Random] = None) -> List[int]:
    parts = split_forced_candidates(sample)
    target = total_budget(sample, budget_ratio)
    need = max(0, target - len(parts["forced"]))
    scored = []
    for page_id in parts["candidates"]:
        page = sample.pages[page_id]
        features = page_feature_vector(sample, page, budget_ratio)
        score = features[5] + 0.25 * features[7] + 0.10 * features[6]
        scored.append((score, -page_id, page_id))
    scored.sort(reverse=True)
    selected = list(parts["forced"]) + [page_id for _, _, page_id in scored[:need]]
    return sorted(selected)


BASELINE_SELECTORS = {
    "full": select_full,
    "sliding": select_sliding,
    "random": select_random,
    "lexical": select_lexical,
    "oracle": select_oracle,
}


@dataclass
class SelectionTrace:
    selected_page_ids: List[int]
    candidate_page_ids: List[int]
    forced_page_ids: List[int]
    scores: Dict[int, float]
    selected_feature_mean: List[float]


class LinearPagePolicy:
    """Small linear page scorer used for the first PAGE-RLVR prototype.

    It is intentionally dependency-free so the synthetic RL loop can run in
    local tests and Colab before adding real LLM/vLLM integration.
    """

    def __init__(self, weights: Optional[Sequence[float]] = None, feature_names: Optional[Sequence[str]] = None) -> None:
        self.feature_names = list(feature_names or FEATURE_NAMES)
        self.weights = [float(value) for value in (weights or [0.0] * len(self.feature_names))]

    def score_vector(self, vector: Sequence[float]) -> float:
        return sum(weight * float(value) for weight, value in zip(self.weights, vector))

    def select(
        self,
        sample: PageSample,
        budget_ratio: float,
        rng: Optional[random.Random] = None,
        stochastic: bool = False,
        temperature: float = 0.25,
    ) -> SelectionTrace:
        local_rng = rng or random.Random()
        parts = split_forced_candidates(sample)
        target = total_budget(sample, budget_ratio)
        need = max(0, target - len(parts["forced"]))
        features = sample_feature_matrix(sample, budget_ratio)
        scores: Dict[int, float] = {}
        scored = []
        for page_id in parts["candidates"]:
            score = self.score_vector(features[page_id])
            if stochastic:
                u = min(1.0 - 1e-9, max(1e-9, local_rng.random()))
                score += -math.log(-math.log(u)) * max(1e-6, temperature)
            scores[page_id] = score
            scored.append((score, -page_id, page_id))
        scored.sort(reverse=True)
        chosen_candidates = [page_id for _, _, page_id in scored[:need]]
        selected = sorted(parts["forced"] + chosen_candidates)
        candidate_features = [features[page_id] for page_id in chosen_candidates]
        return SelectionTrace(
            selected_page_ids=selected,
            candidate_page_ids=parts["candidates"],
            forced_page_ids=parts["forced"],
            scores=scores,
            selected_feature_mean=mean_feature_vector(candidate_features),
        )

    def update(self, gradient: Sequence[float], learning_rate: float, l2: float = 0.0) -> None:
        for index, value in enumerate(gradient):
            self.weights[index] += learning_rate * float(value)
            if l2:
                self.weights[index] -= learning_rate * l2 * self.weights[index]

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "linear_page_policy", "feature_names": self.feature_names, "weights": self.weights}

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "LinearPagePolicy":
        return cls(weights=row["weights"], feature_names=row.get("feature_names", FEATURE_NAMES))

    def save(self, path: str) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "LinearPagePolicy":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def select_by_label(
    label: str,
    sample: PageSample,
    budget_ratio: float,
    rng: Optional[random.Random] = None,
    policy: Optional[LinearPagePolicy] = None,
) -> List[int]:
    if label == "page_rlvr":
        if policy is None:
            raise ValueError("policy is required for label page_rlvr")
        return policy.select(sample, budget_ratio, rng=rng, stochastic=False).selected_page_ids
    if label not in BASELINE_SELECTORS:
        raise ValueError("Unknown page selector: %s" % label)
    return BASELINE_SELECTORS[label](sample, budget_ratio, rng=rng)
