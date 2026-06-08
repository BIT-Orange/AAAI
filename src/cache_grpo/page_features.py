"""Feature extraction for synthetic PAGE-RLVR page policies."""

from __future__ import annotations

from typing import Dict, List, Sequence

from .page_data import Page, PageSample, tokenize


FEATURE_NAMES = [
    "bias",
    "position",
    "recency",
    "is_system",
    "is_recent",
    "query_overlap",
    "numeric_density",
    "attention_proxy",
    "token_count_norm",
    "budget_ratio",
]


def feature_dim() -> int:
    return len(FEATURE_NAMES)


def page_feature_vector(sample: PageSample, page: Page, budget_ratio: float) -> List[float]:
    """Return a stable numeric feature vector for one page."""

    num_pages = max(1, len(sample.pages))
    question_tokens = tokenize(sample.question)
    page_tokens = tokenize(page.text)
    overlap = len(question_tokens.intersection(page_tokens)) / float(max(1, len(question_tokens)))
    digit_count = sum(1 for ch in page.text if ch.isdigit())
    numeric_density = min(1.0, digit_count / float(max(1, len(page.text))))
    position = page.page_id / float(max(1, num_pages - 1))
    recency = 1.0 - position
    token_count_norm = min(1.0, page.token_count / 64.0)
    attention_proxy = float(page.metadata.get("attention_proxy", 0.0))
    return [
        1.0,
        position,
        recency,
        1.0 if page.kind == "system" else 0.0,
        1.0 if page.kind == "recent" else 0.0,
        overlap,
        numeric_density,
        attention_proxy,
        token_count_norm,
        float(budget_ratio),
    ]


def sample_feature_matrix(sample: PageSample, budget_ratio: float) -> Dict[int, List[float]]:
    """Return features keyed by page id."""

    return {page.page_id: page_feature_vector(sample, page, budget_ratio) for page in sample.pages}


def mean_feature_vector(vectors: Sequence[Sequence[float]]) -> List[float]:
    if not vectors:
        return [0.0] * feature_dim()
    totals = [0.0] * len(vectors[0])
    for vector in vectors:
        for index, value in enumerate(vector):
            totals[index] += float(value)
    return [value / float(len(vectors)) for value in totals]
