"""Small JSONL helpers for experiment logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    """Write rows to a JSONL file."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a JSONL file into memory."""

    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows

