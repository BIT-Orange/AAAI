"""CLI wrapper for PAGE-RLVR metric aggregation."""

from __future__ import annotations

import argparse
import json
from typing import List, Optional

from .page_metrics import aggregate_page_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate PAGE-RLVR page-selection logs.")
    parser.add_argument("--run-dir", required=True, help="Run directory containing page_samples.*.jsonl files.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    rows = aggregate_page_run(args.run_dir)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":  # pragma: no cover
    main()

