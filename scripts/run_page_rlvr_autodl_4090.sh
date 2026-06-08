#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="src:${PYTHONPATH:-}"

python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_autodl_4090.yaml "$@"
