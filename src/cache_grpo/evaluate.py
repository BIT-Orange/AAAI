"""Evaluation entrypoint for baseline and adapter checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .aggregate import aggregate_run
from .config import apply_overrides, deep_get, load_config, prepare_run_dir, save_config
from .data import load_gsm8k_datasets
from .io_utils import write_jsonl
from .kv import kv_config_from_transformers_config
from .reward import CacheAwareReward


def _torch_dtype(name: str) -> Any:
    import torch

    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    return torch.bfloat16


def _load_model_tokenizer(config: Dict[str, Any], checkpoint: Optional[str] = None) -> Any:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_cfg = config.get("model", {})
    model_name = model_cfg.get("name", "Qwen/Qwen2.5-1.5B-Instruct")
    dtype = _torch_dtype(str(model_cfg.get("torch_dtype", "bfloat16")))
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    tokenizer_source = checkpoint if checkpoint else model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "torch_dtype": dtype,
        "device_map": model_cfg.get("device_map", "auto"),
    }
    if bool(model_cfg.get("load_in_4bit", True)):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    auto_config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if checkpoint:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, checkpoint)
    model.eval()
    return model, tokenizer, auto_config


def _model_device(model: Any) -> Any:
    return next(model.parameters()).device


def _generate_one(model: Any, tokenizer: Any, prompt: str, generation_cfg: Dict[str, Any], max_prompt_length: int) -> Any:
    import torch

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_length,
        add_special_tokens=True,
    )
    device = _model_device(model)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    prompt_length = encoded["input_ids"].shape[-1]
    generate_kwargs = {
        "max_new_tokens": int(generation_cfg.get("max_new_tokens", 256)),
        "do_sample": bool(generation_cfg.get("do_sample", True)),
        "temperature": float(generation_cfg.get("temperature", 0.7)),
        "top_p": float(generation_cfg.get("top_p", 0.95)),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**encoded, **generate_kwargs)
    elapsed = time.perf_counter() - start
    completion_ids = output_ids[0][prompt_length:]
    completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
    return completion, elapsed


def evaluate(config: Dict[str, Any], checkpoint: Optional[str], label: str, run_dir_arg: Optional[str]) -> Path:
    """Evaluate a baseline model or LoRA adapter and write sample logs."""

    run_dir = prepare_run_dir(config, run_dir_arg)
    resolved_config_path = run_dir / "resolved_config.yaml"
    if not resolved_config_path.exists():
        save_config(config, str(resolved_config_path))

    model, tokenizer, auto_config = _load_model_tokenizer(config, checkpoint=checkpoint)
    _, eval_dataset = load_gsm8k_datasets(config)
    max_prompt_length = int(deep_get(config, "training.max_prompt_length", 512))
    generation_cfg = config.get("generation", {})
    kv_config = kv_config_from_transformers_config(
        auto_config,
        dtype_bytes=int(deep_get(config, "kv.dtype_bytes", 2)),
        page_size=int(deep_get(config, "reward.page_size", 16)),
    )
    reward = CacheAwareReward.from_dict(config.get("reward", {}), tokenizer=tokenizer, kv_config=kv_config)

    rows: List[Dict[str, Any]] = []
    for index, example in enumerate(eval_dataset):
        prompt = example["prompt"]
        completion, elapsed = _generate_one(model, tokenizer, prompt, generation_cfg, max_prompt_length)
        detail = reward.score_one(prompt, completion, example["answer"])
        row = {
            "index": index,
            "label": label,
            "prompt": prompt,
            "completion": completion,
            "answer": example["answer"],
            "question": example["question"],
            "generation_seconds": elapsed,
        }
        row.update(detail)
        rows.append(row)

    samples_path = run_dir / ("samples.%s.jsonl" % label)
    write_jsonl(str(samples_path), rows)
    aggregate_run(str(run_dir))
    with (run_dir / ("eval_summary.%s.json" % label)).open("w", encoding="utf-8") as handle:
        json.dump({"label": label, "checkpoint": checkpoint, "samples_path": str(samples_path)}, handle, indent=2)
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate cache-aware GRPO checkpoints.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Optional LoRA adapter checkpoint.")
    parser.add_argument("--label", default="model", help="Metric label, e.g. baseline or cache_grpo.")
    parser.add_argument("--run-dir", default=None, help="Run directory to write samples into.")
    parser.add_argument("--override", action="append", default=[], help="Dotted key=value config override.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = apply_overrides(load_config(args.config), args.override)
    run_dir = evaluate(config, checkpoint=args.checkpoint, label=args.label, run_dir_arg=args.run_dir)
    print("run_dir=%s" % run_dir)


if __name__ == "__main__":  # pragma: no cover
    main()

