# RLVR for KV/Page Selection Literature Bundle

This folder collects the core PDFs for the paper direction:

> Learn which KV-cache pages to attend/retain during long-context reasoning using verifiable rewards.

The source manifest is `papers.tsv`. Each row records the local filename, category, priority, title, arXiv page, PDF URL, and why it matters.

## Reading Order

### 1. System Foundation

- `2309.06180_vllm_pagedattention.pdf`  
  PagedAttention/vLLM. This is the main systems abstraction: KV cache is divided into blocks/pages, which makes page-level selection a natural control problem.
- `2205.14135_flashattention.pdf`, `2307.08691_flashattention2.pdf`, `2407.08608_flashattention3.pdf`  
  Background for exact attention kernels and memory-bound attention. Useful for positioning, but the proposed paper should not be framed as a new kernel paper.

### 2. KV Cache Eviction, Compression, and Page Selection

High-priority baselines:

- `2306.14048_h2o.pdf`
- `2305.17118_scissorhands.pdf`
- `2309.17453_streamingllm.pdf`
- `2310.01801_fastgen.pdf`
- `2404.14469_snapkv.pdf`
- `2406.02069_pyramidkv.pdf`
- `2406.10774_quest.pdf`
- `2407.11550_adakv.pdf`
- `2506.05345_dms.pdf`

These papers define the main non-RL competitors: attention-heavy-hitter eviction, attention sinks, prompt-aware compression, pyramidal/layer budgets, query-aware page sparsity, and learned sparsification.

### 3. Closest Learned/RL Competitors

- `2602.03203_foresightkv.pdf`
- `2602.10238_kv_policy.pdf`
- `2605.06676_lkv.pdf`

Treat these as the closest threat to novelty. The proposal should explicitly distinguish itself by using verifiable task rewards, page-level serving compatibility, and reasoning-context tasks rather than only token-level eviction proxies.

### 4. RLVR / GRPO / Reasoning-RL

- `2402.03300_deepseekmath_grpo.pdf`
- `2501.12948_deepseek_r1.pdf`
- `2603.02146_longrlvr.pdf`
- `2504.13837_rlvr_reasoning_capacity.pdf`

These support the RLVR formulation and the need for verifiable rewards in reasoning. `LongRLVR` is especially important because this paper direction is about context/page decisions, not just shorter chain-of-thought.

### 5. RLHF / Preference Background

- `2305.18290_dpo.pdf`
- `2203.02155_instructgpt_rlhf.pdf`

These are lower priority for implementation, but useful in related work.

## Verification

The local bundle was checked with `file literature/rlvr_kv_page_selection/*.pdf`; all 27 downloaded files were recognized as PDF documents.

