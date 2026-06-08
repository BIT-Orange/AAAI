"""Dataset loading and prompt formatting."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from .verifier import extract_gsm8k_gold


def format_gsm8k_prompt(question: str) -> str:
    """Format a GSM8K question as a reasoning prompt."""

    return (
        "You are a careful math solver. Solve the problem step by step. "
        "End your response with the final answer in the form '#### <answer>'.\n\n"
        "Problem:\n%s\n\nSolution:" % question
    )


def _format_example(example: Dict[str, Any]) -> Dict[str, Any]:
    question = str(example["question"])
    raw_answer = str(example["answer"])
    return {
        "prompt": format_gsm8k_prompt(question),
        "answer": extract_gsm8k_gold(raw_answer),
        "question": question,
        "raw_answer": raw_answer,
    }


def _select_count(dataset: Any, count: int, seed: int) -> Any:
    if count is None or count <= 0:
        return dataset
    count = min(int(count), len(dataset))
    return dataset.shuffle(seed=seed).select(range(count))


def load_gsm8k_datasets(config: Dict[str, Any]) -> Tuple[Any, Any]:
    """Load and format GSM8K train/eval datasets for GRPO."""

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - heavy dependency path
        raise RuntimeError("Install the 'datasets' package to load GSM8K.") from exc

    dataset_cfg = config.get("dataset", {})
    run_cfg = config.get("run", {})
    name = dataset_cfg.get("name", "openai/gsm8k")
    subset = dataset_cfg.get("subset", "main")
    seed = int(run_cfg.get("seed", 42))

    raw = load_dataset(name, subset)
    train = raw[dataset_cfg.get("train_split", "train")]
    eval_dataset = raw[dataset_cfg.get("eval_split", "test")]
    train = _select_count(train, int(dataset_cfg.get("train_samples", 200)), seed)
    eval_dataset = _select_count(eval_dataset, int(dataset_cfg.get("eval_samples", 100)), seed)

    keep_columns = ["prompt", "answer", "question", "raw_answer"]
    train = train.map(_format_example, remove_columns=train.column_names)
    eval_dataset = eval_dataset.map(_format_example, remove_columns=eval_dataset.column_names)
    return train.select_columns(keep_columns), eval_dataset.select_columns(keep_columns)

