"""Aggregate sample-level evaluation logs into compact metrics."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional

from .io_utils import read_jsonl


METRIC_FIELDS = [
    "label",
    "num_samples",
    "accuracy",
    "mean_reward",
    "mean_completion_tokens",
    "mean_kv_pages",
    "mean_kv_bytes",
    "mean_generation_seconds",
]


def _mean_or_zero(values: Iterable[float]) -> float:
    values = list(values)
    return float(mean(values)) if values else 0.0


def aggregate_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate sample records by label."""

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get("label", "model"))].append(record)

    rows: List[Dict[str, Any]] = []
    for label in sorted(grouped.keys()):
        items = grouped[label]
        rows.append(
            {
                "label": label,
                "num_samples": len(items),
                "accuracy": _mean_or_zero(1.0 if item.get("correct") else 0.0 for item in items),
                "mean_reward": _mean_or_zero(float(item.get("reward", 0.0)) for item in items),
                "mean_completion_tokens": _mean_or_zero(float(item.get("completion_tokens", 0.0)) for item in items),
                "mean_kv_pages": _mean_or_zero(float(item.get("kv_pages", 0.0)) for item in items),
                "mean_kv_bytes": _mean_or_zero(float(item.get("kv_bytes", 0.0)) for item in items),
                "mean_generation_seconds": _mean_or_zero(
                    float(item.get("generation_seconds", 0.0)) for item in items
                ),
            }
        )
    return rows


def load_run_records(run_dir: str) -> List[Dict[str, Any]]:
    """Load all samples.*.jsonl files from a run directory."""

    path = Path(run_dir)
    records: List[Dict[str, Any]] = []
    for samples_path in sorted(path.glob("samples.*.jsonl")):
        label = samples_path.name[len("samples.") : -len(".jsonl")]
        for record in read_jsonl(str(samples_path)):
            record.setdefault("label", label)
            records.append(record)
    return records


def write_metrics(run_dir: str, rows: List[Dict[str, Any]]) -> None:
    """Write CSV and JSON metric summaries."""

    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    csv_path = path / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in METRIC_FIELDS})
    with (path / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


def aggregate_run(run_dir: str) -> List[Dict[str, Any]]:
    """Aggregate one run directory and write metrics files."""

    records = load_run_records(run_dir)
    rows = aggregate_records(records)
    write_metrics(run_dir, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate cache-aware GRPO eval logs.")
    parser.add_argument("--run-dir", required=True, help="Run directory containing samples.*.jsonl files.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    rows = aggregate_run(args.run_dir)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":  # pragma: no cover
    main()

