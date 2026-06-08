"""KV-cache page and byte proxy accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class KVConfig:
    """Minimal model shape needed to estimate KV-cache memory."""

    num_hidden_layers: int = 28
    num_key_value_heads: int = 2
    head_dim: int = 128
    dtype_bytes: int = 2
    page_size: int = 16


@dataclass(frozen=True)
class KVEstimate:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    page_size: int
    pages: int
    reserved_tokens: int
    kv_bytes: int


def estimate_kv_cache(
    prompt_tokens: int,
    completion_tokens: int,
    kv_config: Optional[KVConfig] = None,
) -> KVEstimate:
    """Estimate KV pages and bytes for a prompt/completion pair."""

    spec = kv_config or KVConfig()
    prompt_tokens = max(0, int(prompt_tokens))
    completion_tokens = max(0, int(completion_tokens))
    total_tokens = prompt_tokens + completion_tokens
    page_size = max(1, int(spec.page_size))
    pages = int(math.ceil(float(total_tokens) / float(page_size))) if total_tokens else 0
    reserved_tokens = pages * page_size
    kv_bytes = (
        reserved_tokens
        * int(spec.num_hidden_layers)
        * int(spec.num_key_value_heads)
        * int(spec.head_dim)
        * 2
        * int(spec.dtype_bytes)
    )
    return KVEstimate(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        page_size=page_size,
        pages=pages,
        reserved_tokens=reserved_tokens,
        kv_bytes=kv_bytes,
    )


def kv_config_from_transformers_config(model_config: Any, dtype_bytes: int = 2, page_size: int = 16) -> KVConfig:
    """Create a KVConfig from a Hugging Face model config."""

    hidden_size = int(getattr(model_config, "hidden_size", 3584))
    num_attention_heads = int(getattr(model_config, "num_attention_heads", 28))
    head_dim = int(getattr(model_config, "head_dim", hidden_size // max(1, num_attention_heads)))
    num_key_value_heads = int(getattr(model_config, "num_key_value_heads", num_attention_heads))
    num_hidden_layers = int(getattr(model_config, "num_hidden_layers", 28))
    return KVConfig(
        num_hidden_layers=num_hidden_layers,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        dtype_bytes=int(dtype_bytes),
        page_size=int(page_size),
    )


def kv_config_from_dict(config: Dict[str, Any], page_size: int = 16) -> KVConfig:
    """Create a KVConfig from a plain mapping for tests and offline scoring."""

    return KVConfig(
        num_hidden_layers=int(config.get("num_hidden_layers", 28)),
        num_key_value_heads=int(config.get("num_key_value_heads", 2)),
        head_dim=int(config.get("head_dim", 128)),
        dtype_bytes=int(config.get("dtype_bytes", 2)),
        page_size=int(config.get("page_size", page_size)),
    )

