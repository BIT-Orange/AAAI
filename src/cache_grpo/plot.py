"""Plot aggregate metrics for cache-aware GRPO runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional


def read_metrics_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_run(run_dir: str) -> Path:
    """Create a simple comparison plot from metrics.csv."""

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - dependency message
        raise RuntimeError("Install matplotlib to plot metrics.") from exc

    path = Path(run_dir)
    rows = read_metrics_csv(str(path / "metrics.csv"))
    if not rows:
        raise RuntimeError("No metric rows found in %s" % (path / "metrics.csv"))

    labels = [row["label"] for row in rows]
    accuracy = [float(row["accuracy"]) for row in rows]
    tokens = [float(row["mean_completion_tokens"]) for row in rows]
    pages = [float(row["mean_kv_pages"]) for row in rows]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    metrics = [
        ("Accuracy", accuracy, "higher is better"),
        ("Completion tokens", tokens, "lower is better"),
        ("KV pages", pages, "lower is better"),
    ]
    colors = ["#2b6cb0", "#718096", "#38a169"]
    for axis, (title, values, ylabel), color in zip(axes, metrics, colors):
        axis.bar(labels, values, color=color)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_dir = path / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "metrics_comparison.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot cache-aware GRPO metrics.")
    parser.add_argument("--run-dir", required=True, help="Run directory containing metrics.csv.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = plot_run(args.run_dir)
    print("figure=%s" % output_path)


if __name__ == "__main__":  # pragma: no cover
    main()

