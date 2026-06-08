"""Synthetic long-context page-selection data for PAGE-RLVR smoke experiments."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Set


_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


@dataclass
class Page:
    page_id: int
    text: str
    kind: str
    doc_id: int
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_id": self.page_id,
            "text": self.text,
            "kind": self.kind,
            "doc_id": self.doc_id,
            "token_count": self.token_count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Page":
        return cls(
            page_id=int(row["page_id"]),
            text=str(row["text"]),
            kind=str(row["kind"]),
            doc_id=int(row.get("doc_id", row["page_id"])),
            token_count=int(row.get("token_count", len(str(row["text"]).split()))),
            metadata=dict(row.get("metadata", {})),
        )


@dataclass
class PageSample:
    sample_id: str
    question: str
    answer: str
    pages: List[Page]
    support_page_ids: List[int]
    forced_page_ids: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "question": self.question,
            "answer": self.answer,
            "pages": [page.to_dict() for page in self.pages],
            "support_page_ids": self.support_page_ids,
            "forced_page_ids": self.forced_page_ids,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "PageSample":
        return cls(
            sample_id=str(row["sample_id"]),
            question=str(row["question"]),
            answer=str(row["answer"]),
            pages=[Page.from_dict(page) for page in row["pages"]],
            support_page_ids=[int(value) for value in row["support_page_ids"]],
            forced_page_ids=[int(value) for value in row["forced_page_ids"]],
            metadata=dict(row.get("metadata", {})),
        )


def tokenize(text: str) -> Set[str]:
    return set(_TOKEN_PATTERN.findall(text.lower()))


def token_count(text: str) -> int:
    return len(_TOKEN_PATTERN.findall(text.lower()))


def _make_distractor_text(rng: random.Random, topic: str, overlap_prob: float) -> str:
    a = rng.randint(2, 90)
    b = rng.randint(2, 90)
    distractor_topic = topic if rng.random() < overlap_prob else "topic_%04d" % rng.randint(0, 9999)
    return (
        "Document note about %s. It mentions an unrelated arithmetic clue: "
        "%d plus %d equals %d. This page is a distractor."
        % (distractor_topic, a, b, a + b)
    )


def generate_synthetic_page_sample(
    index: int,
    rng: random.Random,
    num_pages: int = 32,
    num_support_pages: int = 1,
    forced_system_pages: int = 1,
    forced_recent_pages: int = 2,
    distractor_overlap_prob: float = 0.25,
) -> PageSample:
    """Generate one verifiable page-selection sample.

    The answer is recoverable if and only if all support pages are selected.
    Support pages are intentionally placed away from the recent window so that
    sliding-window baselines do not solve the task by construction.
    """

    if num_pages < forced_system_pages + forced_recent_pages + num_support_pages + 2:
        raise ValueError("num_pages is too small for the requested forced/support pages")

    topic = "topic_%04d" % index
    a = rng.randint(10, 99)
    b = rng.randint(10, 99)
    answer = str(a + b)
    bridge = "bridge_%04d" % rng.randint(0, 9999)
    question = (
        "Use the relevant page about %s. What is the final checksum? "
        "Return only the numeric answer." % topic
    )

    recent_start = num_pages - forced_recent_pages
    candidate_ids = list(range(forced_system_pages, recent_start))
    support_ids = sorted(rng.sample(candidate_ids, num_support_pages))
    forced_ids = list(range(forced_system_pages)) + list(range(recent_start, num_pages))

    pages: List[Page] = []
    for page_id in range(num_pages):
        if page_id < forced_system_pages:
            text = (
                "System instructions. Answer the user using only selected context pages. "
                "Do not use distractor arithmetic facts."
            )
            kind = "system"
            attention_proxy = 0.2
        elif page_id in support_ids:
            support_rank = support_ids.index(page_id)
            if len(support_ids) == 1:
                text = (
                    "Supporting document for %s. The checksum is computed as %d plus %d. "
                    "The final checksum answer is %s."
                    % (topic, a, b, answer)
                )
            elif support_rank == 0:
                text = (
                    "Bridge document for %s. The relevant hidden evidence key is %s. "
                    "Use that key to locate the checksum page."
                    % (topic, bridge)
                )
            elif support_rank == len(support_ids) - 1:
                text = (
                    "Evidence document keyed by %s. The checksum is computed as %d plus %d. "
                    "The final checksum answer is %s."
                    % (bridge, a, b, answer)
                )
            else:
                text = (
                    "Intermediate evidence document keyed by %s. Continue following the support chain "
                    "before answering the checksum question."
                    % bridge
                )
            kind = "support"
            attention_proxy = rng.uniform(0.70, 1.00)
        elif page_id >= recent_start:
            text = (
                "Recent working-memory note. It is near the query but does not contain "
                "the checksum for %s." % topic
            )
            kind = "recent"
            attention_proxy = rng.uniform(0.15, 0.55)
        else:
            text = _make_distractor_text(rng, topic, distractor_overlap_prob)
            kind = "distractor"
            attention_proxy = rng.uniform(0.00, 0.75)

        pages.append(
            Page(
                page_id=page_id,
                text=text,
                kind=kind,
                doc_id=page_id,
                token_count=token_count(text),
                metadata={
                    "attention_proxy": attention_proxy,
                    "is_support": page_id in support_ids,
                    "topic": topic,
                },
            )
        )

    return PageSample(
        sample_id="synthetic_%06d" % index,
        question=question,
        answer=answer,
        pages=pages,
        support_page_ids=support_ids,
        forced_page_ids=forced_ids,
        metadata={
            "topic": topic,
            "bridge": bridge,
            "num_pages": num_pages,
            "num_support_pages": num_support_pages,
            "forced_system_pages": forced_system_pages,
            "forced_recent_pages": forced_recent_pages,
        },
    )


def generate_synthetic_dataset(config: Dict[str, Any], split: str) -> List[PageSample]:
    """Generate deterministic synthetic train/eval samples from config."""

    page_cfg = config.get("page", {})
    data_cfg = config.get("data", {})
    run_cfg = config.get("run", {})
    split_cfg = data_cfg.get(split, {})
    seed = int(split_cfg.get("seed", int(run_cfg.get("seed", 42)) + (0 if split == "train" else 10000)))
    count = int(split_cfg.get("samples", data_cfg.get("%s_samples" % split, 100)))
    rng = random.Random(seed)

    return [
        generate_synthetic_page_sample(
            index=(seed * 100000) + i,
            rng=rng,
            num_pages=int(page_cfg.get("num_pages", 32)),
            num_support_pages=int(page_cfg.get("num_support_pages", 1)),
            forced_system_pages=int(page_cfg.get("forced_system_pages", 1)),
            forced_recent_pages=int(page_cfg.get("forced_recent_pages", 2)),
            distractor_overlap_prob=float(data_cfg.get("distractor_overlap_prob", 0.25)),
        )
        for i in range(count)
    ]


def page_lookup(sample: PageSample) -> Dict[int, Page]:
    return {page.page_id: page for page in sample.pages}


def selected_page_text(sample: PageSample, selected_page_ids: Iterable[int]) -> str:
    lookup = page_lookup(sample)
    return "\n".join(lookup[page_id].text for page_id in sorted(selected_page_ids) if page_id in lookup)
