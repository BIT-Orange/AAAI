"""GRPO training entrypoint."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import apply_overrides, deep_get, load_config, prepare_run_dir, save_config
from .data import load_gsm8k_datasets
from .kv import kv_config_from_transformers_config
from .reward import CacheAwareReward


def _filter_kwargs(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    signature = inspect.signature(callable_obj)
    allowed = set(signature.parameters.keys())
    return {key: value for key, value in kwargs.items() if key in allowed}


def _torch_dtype(name: str) -> Any:
    import torch

    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    return torch.bfloat16


def _build_lora_config(config: Dict[str, Any]) -> Any:
    from peft import LoraConfig

    lora_cfg = config.get("lora", {})
    return LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
        task_type="CAUSAL_LM",
    )


def _load_model_and_tokenizer(config: Dict[str, Any]) -> Any:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_cfg = config.get("model", {})
    model_name = model_cfg.get("name", "Qwen/Qwen2.5-1.5B-Instruct")
    dtype = _torch_dtype(str(model_cfg.get("torch_dtype", "bfloat16")))
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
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
    if bool(model_cfg.get("load_in_4bit", True)):
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(deep_get(config, "training.gradient_checkpointing", True)),
        )
    if bool(deep_get(config, "training.gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model, tokenizer, auto_config


def _build_grpo_args(config: Dict[str, Any], run_dir: Path) -> Any:
    from trl import GRPOConfig

    training_cfg = dict(config.get("training", {}))
    candidate_kwargs: Dict[str, Any] = {
        "output_dir": str(run_dir),
        "run_name": deep_get(config, "run.run_name", "cache_grpo"),
        "seed": int(deep_get(config, "run.seed", 42)),
        "remove_unused_columns": False,
        "save_strategy": "steps",
    }
    candidate_kwargs.update(training_cfg)
    filtered = _filter_kwargs(GRPOConfig.__init__, candidate_kwargs)
    return GRPOConfig(**filtered)


def train(config: Dict[str, Any], run_dir_arg: Optional[str] = None, dry_run: bool = False) -> Path:
    """Run GRPO training and save an adapter checkpoint."""

    run_dir = prepare_run_dir(config, run_dir_arg)
    save_config(config, str(run_dir / "resolved_config.yaml"))
    if dry_run:
        summary = {
            "run_dir": str(run_dir),
            "model": deep_get(config, "model.name"),
            "train_samples": deep_get(config, "dataset.train_samples"),
            "eval_samples": deep_get(config, "dataset.eval_samples"),
            "reward": config.get("reward", {}),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return run_dir

    from transformers import set_seed
    from trl import GRPOTrainer

    set_seed(int(deep_get(config, "run.seed", 42)))
    model, tokenizer, auto_config = _load_model_and_tokenizer(config)
    train_dataset, eval_dataset = load_gsm8k_datasets(config)
    kv_config = kv_config_from_transformers_config(
        auto_config,
        dtype_bytes=int(deep_get(config, "kv.dtype_bytes", 2)),
        page_size=int(deep_get(config, "reward.page_size", 16)),
    )
    reward_func = CacheAwareReward.from_dict(config.get("reward", {}), tokenizer=tokenizer, kv_config=kv_config)
    grpo_args = _build_grpo_args(config, run_dir)
    peft_config = _build_lora_config(config)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "reward_funcs": reward_func,
        "args": grpo_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": peft_config,
    }
    signature = inspect.signature(GRPOTrainer.__init__)
    if "processing_class" in signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    trainer.train()
    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    with (run_dir / "train_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"adapter_dir": str(adapter_dir), "run_dir": str(run_dir)}, handle, indent=2)
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train cache-aware GRPO.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--run-dir", default=None, help="Optional existing/new run directory.")
    parser.add_argument("--override", action="append", default=[], help="Dotted key=value config override.")
    parser.add_argument("--dry-run", action="store_true", help="Load config and print run summary without training.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = apply_overrides(load_config(args.config), args.override)
    run_dir = train(config, run_dir_arg=args.run_dir, dry_run=args.dry_run)
    print("run_dir=%s" % run_dir)


if __name__ == "__main__":  # pragma: no cover
    main()
