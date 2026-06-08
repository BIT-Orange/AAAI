"""Configuration helpers for YAML-driven experiments."""

from __future__ import annotations

import copy
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, MutableMapping, Optional


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file."""

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency message
        raise RuntimeError("PyYAML is required to load experiment configs.") from exc

    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config["_config_path"] = str(Path(path).resolve())
    return config


def save_config(config: Dict[str, Any], path: str) -> None:
    """Write a resolved config to YAML."""

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency message
        raise RuntimeError("PyYAML is required to save experiment configs.") from exc

    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def deep_get(config: Dict[str, Any], path: str, default: Any = None) -> Any:
    """Get a dotted path from a nested mapping."""

    cursor: Any = config
    for part in path.split("."):
        if not isinstance(cursor, MutableMapping) or part not in cursor:
            return default
        cursor = cursor[part]
    return cursor


def deep_set(config: Dict[str, Any], path: str, value: Any) -> None:
    """Set a dotted path in a nested mapping, creating intermediate dicts."""

    cursor: MutableMapping[str, Any] = config
    parts = path.split(".")
    for part in parts[:-1]:
        next_value = cursor.get(part)
        if not isinstance(next_value, MutableMapping):
            next_value = {}
            cursor[part] = next_value
        cursor = next_value
    cursor[parts[-1]] = value


def parse_override_value(raw: str) -> Any:
    """Parse a CLI override value while keeping plain strings convenient."""

    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def apply_overrides(config: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Apply key=value overrides to a config and return a copied config."""

    resolved = copy.deepcopy(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError("Override must use key=value syntax: %s" % override)
        key, raw_value = override.split("=", 1)
        deep_set(resolved, key.strip(), parse_override_value(raw_value.strip()))
    return resolved


def make_run_id(run_name: str) -> str:
    """Build a filesystem-safe run id."""

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", run_name.strip()).strip("-")
    return "%s_%s" % (stamp, safe_name or "cache_grpo")


def prepare_run_dir(config: Dict[str, Any], run_dir: Optional[str] = None) -> Path:
    """Create and return the run directory."""

    if run_dir:
        path = Path(run_dir)
    else:
        output_dir = deep_get(config, "run.output_dir", "results/runs")
        run_name = deep_get(config, "run.run_name", "cache_grpo")
        path = Path(output_dir) / make_run_id(str(run_name))
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_repo_path(path: str) -> Path:
    """Resolve a path while preserving Colab/AutoDL relative paths."""

    expanded = os.path.expanduser(path)
    return Path(expanded).resolve()
