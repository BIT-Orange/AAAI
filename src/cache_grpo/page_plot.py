"""Plot PAGE-RLVR budget/accuracy Pareto curves."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional


def _read_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_page_run(run_dir: str) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install matplotlib to plot PAGE-RLVR metrics.") from exc

    path = Path(run_dir)
    rows = _read_rows(str(path / "page_metrics.csv"))
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["label"]].append(row)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label in sorted(grouped.keys()):
        items = sorted(grouped[label], key=lambda row: float(row["budget_ratio"]))
        xs = [float(row["mean_page_ratio"]) for row in items]
        acc = [float(row["accuracy"]) for row in items]
        rew = [float(row["mean_reward"]) for row in items]
        axes[0].plot(xs, acc, marker="o", label=label)
        axes[1].plot(xs, rew, marker="o", label=label)

    axes[0].set_title("Accuracy vs selected page ratio")
    axes[0].set_xlabel("Selected page ratio")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.25)
    axes[1].set_title("Reward vs selected page ratio")
    axes[1].set_xlabel("Selected page ratio")
    axes[1].set_ylabel("Mean reward")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()

    output_dir = path / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "page_pareto.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot PAGE-RLVR page metrics.")
    parser.add_argument("--run-dir", required=True, help="Run directory containing page_metrics.csv.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    print("figure=%s" % plot_page_run(args.run_dir))


if __name__ == "__main__":  # pragma: no cover
    main()

