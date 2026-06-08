"""GPU-ready PAGE-RLVR evaluation with real LLM generation."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .config import apply_overrides, deep_get, load_config, prepare_run_dir, save_config
from .io_utils import write_jsonl
from .page_data import PageSample, generate_synthetic_dataset
from .page_policy import LinearPagePolicy, select_by_label
from .page_prompt import build_page_selection_prompt
from .page_reward import estimate_page_kv_bytes
from .page_train import _budget_ratios
from .reward import count_tokens
from .verifier import extract_final_number, is_correct_completion


LLM_METRIC_FIELDS = [
    "label",
    "budget_ratio",
    "num_samples",
    "accuracy",
    "mean_page_ratio",
    "mean_selected_pages",
    "mean_support_recall",
    "mean_completion_tokens",
    "mean_generation_seconds",
    "mean_estimated_kv_pages",
    "mean_estimated_kv_bytes",
]


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(mean(values)) if values else 0.0


class MockLLMBackend:
    """Rule-based backend for local verification without model downloads."""

    def generate(self, prompt: str, sample: PageSample, selected_page_ids: List[int]) -> Tuple[str, Dict[str, Any]]:
        support = set(sample.support_page_ids)
        selected = set(selected_page_ids)
        if support.issubset(selected):
            completion = "The selected context contains the checksum evidence.\n#### %s" % sample.answer
        else:
            completion = "The selected context is missing evidence.\n#### 0"
        return completion, {"generation_seconds": 0.0, "backend": "mock"}

    def count_completion_tokens(self, text: str) -> int:
        return count_tokens(text, tokenizer=None)


class TransformersLLMBackend:
    """Hugging Face generation backend for Colab/AutoDL GPU runs."""

    def __init__(self, config: Dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        llm_cfg = config.get("llm", {})
        model_name = llm_cfg.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct")
        dtype_name = str(llm_cfg.get("torch_dtype", "bfloat16"))
        if dtype_name == "float16":
            dtype = torch.float16
        elif dtype_name == "float32":
            dtype = torch.float32
        else:
            dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=bool(llm_cfg.get("trust_remote_code", True)),
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        model_kwargs: Dict[str, Any] = {
            "trust_remote_code": bool(llm_cfg.get("trust_remote_code", True)),
            "torch_dtype": dtype,
            "device_map": llm_cfg.get("device_map", "auto"),
        }
        if bool(llm_cfg.get("load_in_4bit", True)):
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self.model.eval()
        self.max_prompt_tokens = int(llm_cfg.get("max_prompt_tokens", 4096))
        self.max_new_tokens = int(llm_cfg.get("max_new_tokens", 64))
        self.temperature = float(llm_cfg.get("temperature", 0.0))
        self.top_p = float(llm_cfg.get("top_p", 1.0))

    def _device(self) -> Any:
        return next(self.model.parameters()).device

    def generate(self, prompt: str, sample: PageSample, selected_page_ids: List[int]) -> Tuple[str, Dict[str, Any]]:
        import torch

        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_prompt_tokens,
            add_special_tokens=True,
        )
        prompt_length = encoded["input_ids"].shape[-1]
        encoded = {key: value.to(self._device()) for key, value in encoded.items()}
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "temperature": self.temperature if self.temperature > 0 else None,
            "top_p": self.top_p,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        generation_kwargs = {key: value for key, value in generation_kwargs.items() if value is not None}
        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(**encoded, **generation_kwargs)
        elapsed = time.perf_counter() - start
        completion_ids = output_ids[0][prompt_length:]
        completion = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        return completion, {"generation_seconds": elapsed, "backend": "transformers"}

    def count_completion_tokens(self, text: str) -> int:
        return count_tokens(text, tokenizer=self.tokenizer)


def build_backend(config: Dict[str, Any]) -> Any:
    if bool(deep_get(config, "llm.mock", False)):
        return MockLLMBackend()
    return TransformersLLMBackend(config)


def _score_completion(
    sample: PageSample,
    selected_page_ids: List[int],
    completion: str,
    completion_tokens: int,
    generation_meta: Dict[str, Any],
    label: str,
    budget_ratio: float,
) -> Dict[str, Any]:
    selected_set = set(selected_page_ids)
    support_set = set(sample.support_page_ids)
    support_hits = len(selected_set.intersection(support_set))
    support_recall = support_hits / float(max(1, len(support_set)))
    correct = is_correct_completion(completion, sample.answer)
    page_ratio = len(selected_page_ids) / float(max(1, len(sample.pages)))
    return {
        "sample_id": sample.sample_id,
        "label": label,
        "budget_ratio": budget_ratio,
        "question": sample.question,
        "answer": sample.answer,
        "completion": completion,
        "predicted_answer": extract_final_number(completion),
        "correct": bool(correct),
        "selected_page_ids": selected_page_ids,
        "support_page_ids": sample.support_page_ids,
        "forced_page_ids": sample.forced_page_ids,
        "num_pages": len(sample.pages),
        "selected_pages": len(selected_page_ids),
        "page_ratio": page_ratio,
        "support_hits": support_hits,
        "support_recall": support_recall,
        "completion_tokens": completion_tokens,
        "estimated_kv_pages": len(selected_page_ids),
        "estimated_kv_bytes": estimate_page_kv_bytes(len(selected_page_ids)),
        "generation_seconds": float(generation_meta.get("generation_seconds", 0.0)),
        "backend": generation_meta.get("backend", "unknown"),
    }


def aggregate_llm_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = "%s\t%s" % (row["label"], row["budget_ratio"])
        grouped[key].append(row)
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
                "mean_page_ratio": _mean(float(item.get("page_ratio", 0.0)) for item in items),
                "mean_selected_pages": _mean(float(item.get("selected_pages", 0.0)) for item in items),
                "mean_support_recall": _mean(float(item.get("support_recall", 0.0)) for item in items),
                "mean_completion_tokens": _mean(float(item.get("completion_tokens", 0.0)) for item in items),
                "mean_generation_seconds": _mean(float(item.get("generation_seconds", 0.0)) for item in items),
                "mean_estimated_kv_pages": _mean(float(item.get("estimated_kv_pages", 0.0)) for item in items),
                "mean_estimated_kv_bytes": _mean(float(item.get("estimated_kv_bytes", 0.0)) for item in items),
            }
        )
    return rows


def write_llm_metrics(run_dir: str, rows: List[Dict[str, Any]]) -> None:
    path = Path(run_dir)
    with (path / "page_llm_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LLM_METRIC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in LLM_METRIC_FIELDS})
    with (path / "page_llm_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


def evaluate_page_llm(config: Dict[str, Any], policy_path: Optional[str], run_dir_arg: Optional[str]) -> Path:
    run_dir = prepare_run_dir(config, run_dir_arg)
    save_config(config, str(run_dir / "resolved_config.yaml"))
    labels = list(deep_get(config, "llm.labels", ["full", "sliding", "random", "lexical", "page_rlvr"]))
    if "page_rlvr" in labels and not policy_path:
        raise ValueError("--policy is required when llm.labels includes page_rlvr")

    policy = LinearPagePolicy.load(policy_path) if policy_path else None
    samples = generate_synthetic_dataset(config, "eval")
    budget_ratios = _budget_ratios(config)
    seed = int(deep_get(config, "run.seed", 42))
    rng = random.Random(seed + 2026)
    backend = build_backend(config)

    all_rows: List[Dict[str, Any]] = []
    by_label: Dict[str, List[Dict[str, Any]]] = {label: [] for label in labels}
    for budget_ratio in budget_ratios:
        for label in labels:
            for sample in samples:
                selected = select_by_label(label, sample, budget_ratio, rng=rng, policy=policy)
                prompt = build_page_selection_prompt(sample, selected)
                completion, generation_meta = backend.generate(prompt, sample, selected)
                completion_tokens = backend.count_completion_tokens(completion)
                row = _score_completion(
                    sample,
                    selected,
                    completion,
                    completion_tokens,
                    generation_meta,
                    label,
                    budget_ratio,
                )
                by_label[label].append(row)
                all_rows.append(row)

    for label, rows in by_label.items():
        write_jsonl(str(run_dir / ("page_llm_samples.%s.jsonl" % label)), rows)
    write_llm_metrics(str(run_dir), aggregate_llm_records(all_rows))
    with (run_dir / "page_llm_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "run_dir": str(run_dir),
                "policy_path": policy_path,
                "labels": labels,
                "budget_ratios": budget_ratios,
                "eval_samples": len(samples),
                "mock": bool(deep_get(config, "llm.mock", False)),
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run real-LLM PAGE-RLVR evaluation on selected pages.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--policy", default=None, help="Path to page_policy.json for page_rlvr label.")
    parser.add_argument("--run-dir", default=None, help="Output run directory.")
    parser.add_argument("--override", action="append", default=[], help="Dotted key=value config override.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    config = apply_overrides(load_config(args.config), args.override)
    run_dir = evaluate_page_llm(config, args.policy, args.run_dir)
    print("run_dir=%s" % run_dir)


if __name__ == "__main__":  # pragma: no cover
    main()

