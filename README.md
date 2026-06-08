# Cache-aware GRPO Prototype

This repository is a Colab-first prototype for testing whether GRPO-style reasoning training can optimize not only final-answer correctness, but also token and KV-cache footprint.

It now includes the selected paper direction:

```text
PAGE-RLVR = verifiable-reward learning for KV-cache page selection
```

The PAGE-RLVR first milestone is a synthetic long-context page-selection benchmark. It does not require a CUDA GPU: a page policy selects context/KV pages under a budget, the environment verifies whether the selected pages contain the support evidence, and the reward combines correctness with page/token costs. This is the fast experimental loop to debug the research idea before connecting real LLM/vLLM serving.

The first experiment uses GSM8K and a cache proxy:

```text
reward = correctness - lambda_token * token_cost - mu_kv_page * kv_page_cost
```

The implementation is deliberately split so the same code path works in Colab first and AutoDL later.

## Quick Start: Colab

1. Open `notebooks/cache_aware_grpo_colab.ipynb` from the repo root.
2. Use a Colab Pro L4 or A100 runtime.
3. Run the setup cell, then the smoke-test cells.

Default profiles:

- L4: `Qwen/Qwen2.5-1.5B-Instruct` with QLoRA.
- A100: `Qwen/Qwen2.5-3B-Instruct` with QLoRA.

The notebook starts with tiny smoke runs. Increase `TRAIN_SAMPLES`, `EVAL_SAMPLES`, and `MAX_STEPS` only after the smoke path writes valid logs.

## Quick Start: PAGE-RLVR Direction 1

Local smoke run:

```bash
PYTHONPATH=src python -m cache_grpo.page_train --config configs/page_rlvr_smoke.yaml
```

The run writes:

- `page_policy.json`
- `page_train_log.jsonl`
- `page_samples.<label>.jsonl`
- `page_metrics.csv`
- `page_metrics.json`

Evaluate a saved policy again:

```bash
PYTHONPATH=src python -m cache_grpo.page_eval \
  --config configs/page_rlvr_smoke.yaml \
  --policy results/runs/<run_id>/page_policy.json \
  --run-dir results/runs/<run_id>
```

Plot the budget/accuracy Pareto curve when `matplotlib` is installed:

```bash
PYTHONPATH=src python -m cache_grpo.page_plot --run-dir results/runs/<run_id>
```

Recommended scale-up configs:

- Colab: `configs/page_rlvr_colab.yaml`
- AutoDL 4090: `configs/page_rlvr_autodl_4090.yaml`
- AutoDL A100: `configs/page_rlvr_autodl_a100.yaml`

This first PAGE-RLVR implementation compares:

- `full`
- `sliding`
- `random`
- `lexical`
- `page_rlvr`
- `oracle`

The output metrics are accuracy, reward, selected page ratio, selected pages, support recall, token cost, estimated KV pages, and estimated KV bytes.

## PAGE-RLVR GPU LLM Evaluation

After the synthetic policy loop works, run the GPU-backed LLM evaluation. This still uses generated long-context page samples, but correctness comes from a real model completion rather than the synthetic oracle.

Local mock check, no GPU or model download:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_mock.yaml \
  --run-dir /tmp/page_rlvr_llm_mock
```

Colab:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_colab.yaml
```

AutoDL 4090:

```bash
PYTHONPATH=src python -m cache_grpo.page_gpu_pipeline \
  --config configs/page_rlvr_llm_autodl_4090.yaml
```

The GPU path writes `page_llm_samples.<label>.jsonl`, `page_llm_metrics.csv`, and `page_llm_metrics.json`. See [docs/page_rlvr_gpu_runbook.md](/Users/jiyuan/Desktop/AAAI/docs/page_rlvr_gpu_runbook.md) for smoke-test overrides and recovery commands.

## Quick Start: AutoDL

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-colab.txt

python -m cache_grpo.train --config configs/autodl_4090.yaml
python -m cache_grpo.eval --config configs/autodl_4090.yaml --checkpoint results/runs/<run_id>/adapter --label cache_grpo
python -m cache_grpo.aggregate --run-dir results/runs/<run_id>
python -m cache_grpo.plot --run-dir results/runs/<run_id>
```

## Local Tests

The local unit tests avoid heavyweight model dependencies:

```bash
python -m unittest discover -s tests
```

## Outputs

Each run writes to `results/runs/<run_id>/`:

- `resolved_config.yaml`
- `adapter/` after training
- `samples.<label>.jsonl` after evaluation
- `metrics.csv` and `metrics.json` after aggregation
- `figures/metrics_comparison.png` after plotting

## Research Status

The first version is exploratory. It is intended to verify the reward and logging pipeline, not to support a paper claim yet. For AAAI-facing results, rerun larger datasets, multiple seeds, stronger baselines, and reward-weight ablations on AutoDL or equivalent GPUs.
