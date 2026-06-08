"""Prompt construction for PAGE-RLVR real-LLM evaluation."""

from __future__ import annotations

from typing import Iterable, List

from .page_data import PageSample, page_lookup


def build_selected_context(sample: PageSample, selected_page_ids: Iterable[int]) -> str:
    """Render selected pages in a stable page-id order."""

    lookup = page_lookup(sample)
    blocks: List[str] = []
    for page_id in sorted(int(value) for value in selected_page_ids):
        page = lookup.get(page_id)
        if page is None:
            continue
        blocks.append("[Page %03d | %s]\n%s" % (page.page_id, page.kind, page.text))
    return "\n\n".join(blocks)


def build_page_selection_prompt(sample: PageSample, selected_page_ids: Iterable[int]) -> str:
    """Build a real-LLM prompt using only selected context pages."""

    context = build_selected_context(sample, selected_page_ids)
    return (
        "You are evaluating a long-context reasoning system with selected context pages only.\n"
        "Use only the context below. If the required evidence is missing, make your best attempt but do not invent context.\n"
        "Return the final numeric answer on the last line in the form: #### <number>\n\n"
        "Selected context pages:\n"
        "%s\n\n"
        "Question:\n"
        "%s\n\n"
        "Answer:" % (context, sample.question)
    )

