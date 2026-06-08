"""Aggregation for PAGE-RLVR logs."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List

from .io_utils import read_jsonl


PAGE_METRIC_FIELDS = [
    "label",
    "budget_ratio",
    "num_samples",
    "accuracy",
    "mean_reward",
    "mean_page_ratio",
    "mean_selected_pages",
    "mean_support_recall",
    "mean_token_cost",
    "mean_estimated_kv_pages",
    "mean_estimated_kv_bytes",
]


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(mean(values)) if values else 0.0


def aggregate_page_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = "%s\t%s" % (record.get("label", "unknown"), record.get("budget_ratio", ""))
        grouped[key].append(record)

    rows: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        label, budget_ratio = key.split("\t", 1)
        items = grouped[key]
        rows.append(
            {
                "label": label,
                "budget_ratio": float(budget_ratio),
                "num_samples": len(items),
                "accuracy": _mean(1.0 if item.get("correct") else 0.0 for item in items),
                "mean_reward": _mean(float(item.get("reward", 0.0)) for item in items),
                "mean_page_ratio": _mean(float(item.get("page_ratio", 0.0)) for item in items),
                "mean_selected_pages": _mean(float(item.get("selected_pages", 0.0)) for item in items),
                "mean_support_recall": _mean(float(item.get("support_recall", 0.0)) for item in items),
                "mean_token_cost": _mean(float(item.get("token_cost", 0.0)) for item in items),
                "mean_estimated_kv_pages": _mean(float(item.get("estimated_kv_pages", 0.0)) for item in items),
                "mean_estimated_kv_bytes": _mean(float(item.get("estimated_kv_bytes", 0.0)) for item in items),
            }
        )
    return rows


def load_page_records(run_dir: str) -> List[Dict[str, Any]]:
    path = Path(run_dir)
    rows: List[Dict[str, Any]] = []
    for samples_path in sorted(path.glob("page_samples.*.jsonl")):
        label = samples_path.name[len("page_samples.") : -len(".jsonl")]
        for row in read_jsonl(str(samples_path)):
            row.setdefault("label", label)
            rows.append(row)
    return rows


def write_page_metrics(run_dir: str, rows: List[Dict[str, Any]]) -> None:
    path = Path(run_dir)
    csv_path = path / "page_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAGE_METRIC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in PAGE_METRIC_FIELDS})
    with (path / "page_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


def aggregate_page_run(run_dir: str) -> List[Dict[str, Any]]:
    rows = aggregate_page_records(load_page_records(run_dir))
    write_page_metrics(run_dir, rows)
    return rows

