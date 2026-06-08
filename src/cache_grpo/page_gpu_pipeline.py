"""One-command PAGE-RLVR policy training plus LLM evaluation pipeline."""

from __future__ import annotations

import argparse
from typing import List, Optional

from .config import apply_overrides, load_config
from .page_llm_eval import evaluate_page_llm
from .page_train import train_page_rlvr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PAGE-RLVR policy and run LLM evaluation.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--run-dir", default=None, help="Output run directory.")
    parser.add_argument("--override", action="append", default=[], help="Dotted key=value config override.")
    parser.add_argument("--skip-train", action="store_true", help="Use --policy without retraining page policy.")
    parser.add_argument("--policy", default=None, help="Existing page_policy.json when --skip-train is used.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    config = apply_overrides(load_config(args.config), args.override)
    if args.skip_train:
        if not args.policy:
            raise ValueError("--policy is required with --skip-train")
        run_dir = evaluate_page_llm(config, args.policy, args.run_dir)
    else:
        run_dir = train_page_rlvr(config, run_dir_arg=args.run_dir)
        policy_path = str(run_dir / "page_policy.json")
        run_dir = evaluate_page_llm(config, policy_path, str(run_dir))
    print("run_dir=%s" % run_dir)


if __name__ == "__main__":  # pragma: no cover
    main()

