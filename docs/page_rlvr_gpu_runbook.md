# PAGE-RLVR GPU Runbook

This runbook moves the project from synthetic policy debugging to GPU-backed LLM evaluation.

The GPU experiment still uses synthetic long-context pages, but correctness is measured from real model generations:

1. Train a PAGE-RLVR page policy on the synthetic page-selection reward.
2. Select context pages with `full`, `sliding`, `random`, `lexical`, and `page_rlvr`.
3. Build a prompt containing only the selected pages.
4. Generate with a Qwen model on GPU.
5. Verify the final numeric answer and record page ratio, latency, completion tokens, and KV proxy.

## Local Mock Check

Run this before using GPU resources:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_mock.yaml \
  --run-dir /tmp/page_rlvr_llm_mock
```

Expected files:

- `page_policy.json`
- `page_llm_samples.<label>.jsonl`
- `page_llm_metrics.csv`
- `page_llm_metrics.json`
- `page_train_log.jsonl`
- `page_metrics.csv`

## Colab Pro L4/A100

Install:

```bash
pip install -U pip
pip install -r requirements-colab.txt
```

Run:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_colab.yaml
```

Tiny smoke override:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_colab.yaml \
  --override data.train.samples=40 \
  --override data.eval.samples=8 \
  --override rl.max_steps=80 \
  --override page.budget_ratios='[0.5]' \
  --override llm.labels='["full","sliding","page_rlvr"]'
```

## AutoDL 4090

Recommended environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-colab.txt
```

First smoke:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_autodl_4090.yaml \
  --override data.train.samples=100 \
  --override data.eval.samples=20 \
  --override rl.max_steps=200 \
  --override page.budget_ratios='[0.25,0.5]' \
  --override llm.labels='["full","sliding","random","page_rlvr"]'
```

Main 4090 run:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_autodl_4090.yaml
```

## AutoDL A100

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_autodl_a100.yaml
```

## Re-run Only LLM Evaluation

Use this if policy training succeeded but the LLM evaluation was interrupted:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_autodl_4090.yaml \
  --skip-train \
  --policy results/runs/<run_id>/page_policy.json \
  --run-dir results/runs/<run_id>
```

Or directly:

```bash
PYTHONPATH=src python -m cache_grpo.page_llm_eval \
  --config configs/page_rlvr_llm_autodl_4090.yaml \
  --policy results/runs/<run_id>/page_policy.json \
  --run-dir results/runs/<run_id>
```

## Results to Inspect

Primary file:

```text
results/runs/<run_id>/page_llm_metrics.csv
```

Important columns:

- `accuracy`
- `mean_page_ratio`
- `mean_selected_pages`
- `mean_support_recall`
- `mean_completion_tokens`
- `mean_generation_seconds`
- `mean_estimated_kv_pages`
- `mean_estimated_kv_bytes`

Raw samples:

```text
results/runs/<run_id>/page_llm_samples.page_rlvr.jsonl
```

Each row contains the selected pages, support pages, generated completion, extracted answer, correctness, and latency.

## Minimum Gate Before Scaling

For the first GPU smoke, require:

- all labels finish without OOM;
- `page_llm_metrics.csv` exists;
- `page_rlvr` has higher accuracy than `random` and `sliding` at at least one budget;
- completions use the requested `#### <number>` format often enough for the verifier;
- `full` accuracy is high enough to show the model can solve the synthetic task when all evidence is present.

If `full` accuracy is poor, fix prompting/model size before interpreting page-policy results.

