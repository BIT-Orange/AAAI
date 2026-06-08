"""Evaluate PAGE-RLVR policies and page-selection baselines."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

from .config import apply_overrides, deep_get, load_config, prepare_run_dir, save_config
from .io_utils import write_jsonl
from .page_data import generate_synthetic_dataset
from .page_metrics import aggregate_page_run
from .page_policy import LinearPagePolicy
from .page_reward import PageSelectionReward
from .page_train import _budget_ratios, evaluate_policy_records


def evaluate_page_policy(
    config: Dict,
    policy_path: Optional[str],
    run_dir_arg: Optional[str],
    labels: Optional[List[str]] = None,
) -> Path:
    run_dir = prepare_run_dir(config, run_dir_arg)
    resolved_config = run_dir / "resolved_config.yaml"
    if not resolved_config.exists():
        save_config(config, str(resolved_config))

    policy = LinearPagePolicy.load(policy_path) if policy_path else None
    if labels is None:
        labels = list(config.get("eval", {}).get("labels", ["full", "sliding", "random", "lexical", "page_rlvr", "oracle"]))
    if "page_rlvr" in labels and policy is None:
        raise ValueError("--policy is required when labels include page_rlvr")

    eval_samples = generate_synthetic_dataset(config, "eval")
    reward_fn = PageSelectionReward.from_dict(config.get("reward", {}))
    records_by_label = evaluate_policy_records(
        eval_samples,
        reward_fn,
        budget_ratios=_budget_ratios(config),
        labels=labels,
        seed=int(deep_get(config, "run.seed", 42)) + 999,
        policy=policy,
    )
    for label, rows in records_by_label.items():
        write_jsonl(str(run_dir / ("page_samples.%s.jsonl" % label)), rows)
    aggregate_page_run(str(run_dir))
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate PAGE-RLVR page-selection policy.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--policy", default=None, help="Path to page_policy.json.")
    parser.add_argument("--run-dir", default=None, help="Run directory to write outputs.")
    parser.add_argument("--labels", default=None, help="Comma-separated labels to evaluate.")
    parser.add_argument("--override", action="append", default=[], help="Dotted key=value config override.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    config = apply_overrides(load_config(args.config), args.override)
    labels = args.labels.split(",") if args.labels else None
    run_dir = evaluate_page_policy(config, args.policy, args.run_dir, labels=labels)
    print("run_dir=%s" % run_dir)


if __name__ == "__main__":  # pragma: no cover
    main()

