"""Train the dependency-free PAGE-RLVR page policy."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import apply_overrides, deep_get, load_config, prepare_run_dir, save_config
from .io_utils import write_jsonl
from .page_data import PageSample, generate_synthetic_dataset
from .page_metrics import aggregate_page_run
from .page_policy import LinearPagePolicy, select_by_label
from .page_reward import PageSelectionReward, normalize_advantages


def _budget_ratios(config: Dict[str, Any]) -> List[float]:
    ratios = deep_get(config, "page.budget_ratios", None)
    if ratios is None:
        ratios = [deep_get(config, "page.budget_ratio", 0.5)]
    return [float(value) for value in ratios]


def _vector_add_inplace(target: List[float], vector: List[float], scale: float) -> None:
    for index, value in enumerate(vector):
        target[index] += scale * value


def _train_one_sample(
    policy: LinearPagePolicy,
    reward_fn: PageSelectionReward,
    sample: PageSample,
    budget_ratio: float,
    rng: random.Random,
    group_size: int,
    temperature: float,
) -> Dict[str, Any]:
    rollouts: List[Dict[str, Any]] = []
    for _ in range(group_size):
        trace = policy.select(sample, budget_ratio, rng=rng, stochastic=True, temperature=temperature)
        reward = reward_fn.score(sample, trace.selected_page_ids)
        rollouts.append({"trace": trace, "reward": reward})

    rewards = [float(item["reward"]["reward"]) for item in rollouts]
    advantages = normalize_advantages(rewards)
    gradient = [0.0] * len(policy.weights)
    for item, advantage in zip(rollouts, advantages):
        _vector_add_inplace(gradient, item["trace"].selected_feature_mean, advantage / float(max(1, group_size)))

    best_index = max(range(len(rollouts)), key=lambda idx: rewards[idx])
    return {
        "gradient": gradient,
        "mean_reward": sum(rewards) / float(max(1, len(rewards))),
        "best_reward": rewards[best_index],
        "best_correct": bool(rollouts[best_index]["reward"]["correct"]),
        "best_selected_pages": rollouts[best_index]["reward"]["selected_pages"],
    }


def evaluate_policy_records(
    samples: List[PageSample],
    reward_fn: PageSelectionReward,
    budget_ratios: List[float],
    labels: List[str],
    seed: int,
    policy: Optional[LinearPagePolicy] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    by_label: Dict[str, List[Dict[str, Any]]] = {label: [] for label in labels}
    for budget_ratio in budget_ratios:
        for label in labels:
            for sample in samples:
                selected = select_by_label(label, sample, budget_ratio, rng=rng, policy=policy)
                reward = reward_fn.score(sample, selected)
                by_label[label].append(
                    {
                        "sample_id": sample.sample_id,
                        "label": label,
                        "budget_ratio": budget_ratio,
                        "question": sample.question,
                        "answer": sample.answer,
                        "selected_page_ids": selected,
                        "support_page_ids": sample.support_page_ids,
                        "forced_page_ids": sample.forced_page_ids,
                        "num_pages": len(sample.pages),
                        "support_kinds": [sample.pages[page_id].kind for page_id in sample.support_page_ids],
                        **reward,
                    }
                )
    return by_label


def train_page_rlvr(config: Dict[str, Any], run_dir_arg: Optional[str] = None, dry_run: bool = False) -> Path:
    run_dir = prepare_run_dir(config, run_dir_arg)
    save_config(config, str(run_dir / "resolved_config.yaml"))
    if dry_run:
        print(json.dumps({"run_dir": str(run_dir), "config": config}, indent=2, ensure_ascii=False))
        return run_dir

    seed = int(deep_get(config, "run.seed", 42))
    rng = random.Random(seed)
    train_samples = generate_synthetic_dataset(config, "train")
    eval_samples = generate_synthetic_dataset(config, "eval")
    reward_fn = PageSelectionReward.from_dict(config.get("reward", {}))
    policy = LinearPagePolicy()
    budget_ratios = _budget_ratios(config)
    train_budget = float(deep_get(config, "page.train_budget_ratio", budget_ratios[0]))

    rl_cfg = config.get("rl", {})
    max_steps = int(rl_cfg.get("max_steps", 200))
    group_size = int(rl_cfg.get("group_size", 4))
    learning_rate = float(rl_cfg.get("learning_rate", 0.05))
    temperature = float(rl_cfg.get("temperature", 0.25))
    l2 = float(rl_cfg.get("l2", 0.001))
    logging_steps = int(rl_cfg.get("logging_steps", 20))

    train_rows: List[Dict[str, Any]] = []
    for step in range(1, max_steps + 1):
        sample = train_samples[(step - 1) % len(train_samples)]
        result = _train_one_sample(policy, reward_fn, sample, train_budget, rng, group_size, temperature)
        policy.update(result["gradient"], learning_rate=learning_rate, l2=l2)
        if step == 1 or step % logging_steps == 0 or step == max_steps:
            train_rows.append(
                {
                    "step": step,
                    "budget_ratio": train_budget,
                    "mean_reward": result["mean_reward"],
                    "best_reward": result["best_reward"],
                    "best_correct": result["best_correct"],
                    "best_selected_pages": result["best_selected_pages"],
                    "weights": list(policy.weights),
                }
            )

    write_jsonl(str(run_dir / "page_train_log.jsonl"), train_rows)
    policy_path = run_dir / "page_policy.json"
    policy.save(str(policy_path))

    labels = list(config.get("eval", {}).get("labels", ["full", "sliding", "random", "lexical", "page_rlvr", "oracle"]))
    records_by_label = evaluate_policy_records(
        eval_samples,
        reward_fn,
        budget_ratios=budget_ratios,
        labels=labels,
        seed=seed + 777,
        policy=policy,
    )
    for label, rows in records_by_label.items():
        write_jsonl(str(run_dir / ("page_samples.%s.jsonl" % label)), rows)
    aggregate_page_run(str(run_dir))
    with (run_dir / "page_train_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "run_dir": str(run_dir),
                "policy_path": str(policy_path),
                "train_samples": len(train_samples),
                "eval_samples": len(eval_samples),
                "budget_ratios": budget_ratios,
                "labels": labels,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PAGE-RLVR synthetic page-selection policy.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--run-dir", default=None, help="Optional run directory.")
    parser.add_argument("--override", action="append", default=[], help="Dotted key=value config override.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve config without training.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    config = apply_overrides(load_config(args.config), args.override)
    run_dir = train_page_rlvr(config, run_dir_arg=args.run_dir, dry_run=args.dry_run)
    print("run_dir=%s" % run_dir)


if __name__ == "__main__":  # pragma: no cover
    main()

