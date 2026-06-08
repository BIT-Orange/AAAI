# Direction 1 Paper Plan: RLVR for KV Page Selection

Working title:

> **PAGE-RLVR: Verifiable-Reward Learning for KV-Cache Page Selection in Long-Context Reasoning**

## 1. Core Thesis

The paper should not be sold as "another faster attention implementation." The AAAI-friendly claim is:

> Long-context reasoning models should learn which KV-cache pages are worth attending to under a memory/latency budget, and verifiable task rewards provide a cleaner training signal than heuristic attention scores alone.

PagedAttention makes the KV cache naturally page/block structured. Existing KV compression methods mostly use attention statistics, recency, fixed budgets, layer heuristics, or learned proxy labels. The proposed direction trains a page-selection policy with verifiable end-task reward:

- keep the final answer correct;
- use fewer KV pages during decoding;
- expose a budget/accuracy Pareto frontier;
- remain compatible with page/block serving systems such as vLLM-style inference.

The first paper version should target **method + evidence**, not a new CUDA kernel. Real latency can be a second-stage validation after the reward and page-selection behavior are convincing.

## 2. Research Gap

Existing lines of work:

- **PagedAttention/vLLM**: manages KV cache as pages but does not learn which pages matter for reasoning.
- **FlashAttention**: optimizes exact attention IO, but does not decide which historical KV pages to skip.
- **H2O/Scissorhands/StreamingLLM/FastGen/SnapKV/PyramidKV/Ada-KV/Quest**: compress or select KV cache using attention, recency, query-aware sparsity, or adaptive budgets.
- **GRPO/RLVR**: improves reasoning with verifiable rewards, but usually optimizes token generation rather than context/page access.
- **ForesightKV/KVP/LKV-style learned cache policies**: closest competitors; the proposal needs a clear difference around verifiable page-level task reward and long-context reasoning evaluation.

Proposed gap:

> Existing KV-cache policies generally optimize local salience or proxy labels. They do not directly optimize the final verifiable reasoning outcome under a page budget.

## 3. Formal Problem

Let a prompt be \(x\), a generated answer be \(y=(y_1,\ldots,y_T)\), and the gold/verifiable target be \(z\). During decoding, the model has a KV cache grouped into pages:

\[
\mathcal{P}_t = \{P_{t,1}, P_{t,2}, \ldots, P_{t,N_t}\},
\]

where each page contains \(B\) tokens, e.g. \(B=16\). At decoding step \(t\), a policy \(\pi_\phi\) selects a subset of pages:

\[
S_t \subseteq \mathcal{P}_t,\quad |S_t| \le K_t.
\]

The base LLM then computes attention only over the selected pages plus mandatory safety pages:

\[
\tilde{S}_t = S_t \cup S_{\text{recent}} \cup S_{\text{sink}} \cup S_{\text{system}}.
\]

The generated token distribution becomes:

\[
p_{\theta,\phi}(y_t \mid x,y_{<t}) =
p_\theta(y_t \mid Q_t, K_{\tilde{S}_t}, V_{\tilde{S}_t}).
\]

For a first paper, keep \(\theta\) frozen or LoRA-frozen after SFT and train only \(\phi\). This avoids the ambiguity of whether gains come from better reasoning or just model fine-tuning.

## 4. Page Policy Design

Recommended first implementation:

- Page unit: contiguous KV page of \(B=16\) or \(B=32\) tokens.
- Always keep:
  - system/instruction pages;
  - the most recent \(W\) tokens/pages;
  - attention sink pages, if present;
  - pages containing retrieved document titles or delimiters for RAG tasks.
- Learn a score for each candidate page:

\[
s_{t,i} = f_\phi(h_t, g(P_{t,i}), m_{t,i}),
\]

where:

- \(h_t\): current query/decoder hidden state summary;
- \(g(P_{t,i})\): page feature vector;
- \(m_{t,i}\): metadata features such as recency, page index, document id, current budget, historical attention mass.

The selected pages are:

\[
S_t = \operatorname{TopK}_{i}(s_{t,i}, K_t).
\]

For RL training, use a stochastic relaxation:

\[
a_{t,i} \sim \operatorname{Bernoulli}(\sigma(s_{t,i}/\tau))
\]

or Gumbel-TopK. At inference, use deterministic TopK.

## 5. Reward and Objective

Per rollout \(i\), compute:

\[
R_i =
r_{\text{ans}}(y_i,z)
- \lambda C_{\text{page}}(i)
- \mu C_{\text{token}}(i)
- \eta C_{\text{latency}}(i)
- \rho C_{\text{invalid}}(i).
\]

Recommended first version:

\[
r_{\text{ans}}(y,z)=
\begin{cases}
1, & \text{verifier}(y,z)=\text{true}\\
0, & \text{otherwise}
\end{cases}
\]

Page cost:

\[
C_{\text{page}} =
\frac{1}{T}\sum_{t=1}^{T}
\frac{|\tilde{S}_t|}{N_t}.
\]

Token cost:

\[
C_{\text{token}} =
\frac{T}{T_{\max}}.
\]

Latency proxy:

\[
C_{\text{latency}} =
\alpha \cdot C_{\text{page}} + (1-\alpha)\cdot C_{\text{token}},
\]

until vLLM/FlashInfer real measurements are available.

If using a constrained form:

\[
\max_\phi \mathbb{E}[r_{\text{ans}}]
\quad \text{s.t.} \quad
\mathbb{E}[C_{\text{page}}] \le b.
\]

Use a Lagrangian:

\[
\mathcal{L}(\phi,\lambda)=
\mathbb{E}[r_{\text{ans}} - \lambda(C_{\text{page}}-b)].
\]

This makes the budget story cleaner than manually choosing many penalty weights.

### GRPO-Style Policy Objective

For each prompt, sample \(G\) rollouts. Let rewards be \(R_1,\ldots,R_G\). Normalize group-relative advantages:

\[
A_i =
\frac{R_i - \operatorname{mean}(R_1,\ldots,R_G)}
{\operatorname{std}(R_1,\ldots,R_G)+\epsilon}.
\]

For a page-policy action sequence \(a_i\), define:

\[
r_i(\phi)=
\frac{\pi_\phi(a_i \mid x,y_i)}
{\pi_{\phi_{\text{old}}}(a_i \mid x,y_i)}.
\]

The clipped GRPO/PPO-style objective is:

\[
\mathcal{J}(\phi)=
\mathbb{E}\left[
\frac{1}{G}\sum_{i=1}^{G}
\min\left(
r_i(\phi)A_i,
\operatorname{clip}(r_i(\phi),1-\epsilon,1+\epsilon)A_i
\right)
- \beta D_{\mathrm{KL}}(\pi_\phi \Vert \pi_{\text{ref}})
\right].
\]

For the first experimental version, compute log-probabilities only for page actions. Keep the base model fixed; otherwise the paper becomes a joint reasoning-model training paper and the attribution gets muddy.

## 6. Algorithm Sketch

```text
Input: base LLM theta, page policy phi, verifier V, budget b
for each training prompt x with target z:
    sample G decoding rollouts
    for each rollout i:
        for each decode step t:
            build candidate KV pages P_t
            force keep system/recent/sink pages
            sample remaining pages with pi_phi under budget b
            decode next token with selected pages
        compute correctness with V(y_i, z)
        compute page/token/latency costs
        compute reward R_i
    normalize group advantages A_i
    update phi with clipped GRPO objective
```

## 7. Experimental Plan

### Stage A: Colab / Small Feasibility

Purpose: prove the page-selection reward loop works and produces interpretable logs.

| Item | Setting |
|---|---|
| GPU | Colab Pro L4/A100 |
| Model | Qwen2.5-1.5B-Instruct or Qwen2.5-3B-Instruct |
| Context | 2k-4k tokens |
| Page size | 16 tokens |
| Budget ratios | 25%, 50%, 75% pages |
| Train samples | 200-500 |
| Eval samples | 100-200 |
| Rollouts per prompt | 4 |
| Trainable params | Page policy only; optional LoRA later |
| Tasks | GSM8K with distractor context, HotpotQA-small, synthetic Needle/RULER subset |
| Main metric | accuracy vs mean selected pages |

Minimum acceptance criteria:

- The policy learns non-random page preferences.
- Accuracy at 50% page budget beats random/sliding-window selection.
- Logs contain per-sample reward, selected-page ratio, correctness, and output length.

### Stage B: AutoDL 4090 / Main Prototype

Purpose: produce the first credible paper table.

| Item | Setting |
|---|---|
| GPU | RTX 4090 24GB |
| Model | Qwen2.5-3B-Instruct, optionally 7B with 4-bit inference |
| Context | 8k tokens |
| Tasks | HotpotQA, 2WikiMultihopQA, MuSiQue, LongBench QA subset, RULER/Needle |
| Baselines | full KV, sliding window, random, H2O, Scissorhands, StreamingLLM, SnapKV, PyramidKV, Quest, Ada-KV |
| Budgets | 25%, 50%, 75% selected pages |
| Metrics | EM/F1/accuracy, page ratio, estimated KV bytes, decode latency, throughput |

### Stage C: AutoDL A100 / Paper-Facing Run

Purpose: stronger evidence and real serving metrics.

| Item | Setting |
|---|---|
| GPU | A100 40GB/80GB |
| Model | Qwen2.5-7B-Instruct; optional DeepSeek-R1-Distill-Qwen-7B |
| Context | 16k-32k tokens |
| Serving | vLLM/FlashInfer-style page cache if feasible |
| Metrics | real TTFT, decode tokens/sec, peak KV memory, answer accuracy |
| Repeats | 3 seeds for key tables |

## 8. Baselines and Comparisons

Must-have baselines:

- Full attention / full KV.
- Sliding window with same page budget.
- Random page selection.
- Recency + attention sink.
- H2O.
- Scissorhands.
- StreamingLLM.
- SnapKV.
- PyramidKV.
- Quest.
- Ada-KV.

If implementation time allows:

- ForesightKV.
- KVP / Learning to Evict from KV Cache.
- LKV.
- DMS.

Important: for AAAI, do not compare only against weak baselines. The novelty must survive Quest/Ada-KV/SnapKV-style baselines.

## 9. Metrics

Task quality:

- Exact Match / F1 for QA.
- Accuracy/pass@1 for math and synthetic retrieval.
- Refusal/invalid answer rate.

Efficiency:

- Selected page ratio:

\[
\text{PageRatio} =
\frac{\sum_t |\tilde{S}_t|}
{\sum_t N_t}.
\]

- Estimated KV bytes:

\[
\text{KVBytes} =
2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{dtype}}
\cdot B \cdot \sum_t |\tilde{S}_t|.
\]

- Decode latency and tokens/sec.
- Peak GPU memory, if measured.

Policy diagnostics:

- Page-selection entropy.
- Fraction of pages from supporting documents.
- Fraction of recent/sink/system pages.
- Overlap with oracle pages computed from full-attention attribution.

## 10. Ablations

Reward terms:

- correctness only;
- correctness + page cost;
- correctness + token cost;
- correctness + page + token;
- constrained budget version vs fixed penalty.

Policy inputs:

- recency only;
- hidden-query feature only;
- attention-history feature only;
- document metadata only;
- all features.

Page mechanics:

- page size 8/16/32/64;
- fixed budget vs adaptive budget;
- deterministic TopK vs stochastic sampling at training;
- with vs without forced recent pages;
- with vs without attention-sink pages.

Generalization:

- train on synthetic distractor GSM8K, test on HotpotQA/2Wiki;
- train at 4k context, test at 8k/16k;
- train on one model size, test policy transfer to another model size if feature design permits.

## 11. Concrete Configs

### Colab Smoke Config

```yaml
model:
  name: Qwen/Qwen2.5-1.5B-Instruct
  load_in_4bit: true
context:
  max_length: 4096
page:
  size: 16
  forced_recent_pages: 8
  forced_sink_pages: 1
policy:
  type: mlp_page_scorer
  hidden_size: 256
  train_base_model: false
rl:
  algorithm: grpo
  group_size: 4
  clip_epsilon: 0.2
  kl_beta: 0.01
reward:
  answer: 1.0
  page_penalty: 0.15
  token_penalty: 0.05
data:
  train_samples: 200
  eval_samples: 100
```

### AutoDL 4090 Config

```yaml
model:
  name: Qwen/Qwen2.5-3B-Instruct
  load_in_4bit: true
context:
  max_length: 8192
page:
  size: 16
  budget_ratios: [0.25, 0.5, 0.75]
policy:
  type: mlp_page_scorer
  hidden_size: 512
  train_base_model: false
rl:
  algorithm: grpo
  group_size: 4
  max_steps: 1000
  learning_rate: 1.0e-5
reward:
  answer: 1.0
  page_penalty: 0.10
  token_penalty: 0.03
data:
  train_tasks: [gsm8k_distractor, hotpotqa, 2wikimultihopqa]
  eval_tasks: [hotpotqa, 2wikimultihopqa, musique, ruler]
```

### AutoDL A100 Config

```yaml
model:
  name: Qwen/Qwen2.5-7B-Instruct
  load_in_4bit: true
context:
  max_length: 16384
page:
  size: 16
  budget_ratios: [0.25, 0.5, 0.75]
serving:
  backend: vllm_or_flashinfer
  collect_real_latency: true
rl:
  algorithm: grpo
  group_size: 8
  max_steps: 3000
reward:
  answer: 1.0
  page_penalty: 0.10
  latency_penalty: 0.05
paper:
  seeds: [1, 2, 3]
```

## 12. Expected Main Tables and Figures

Table 1: Long-context QA accuracy and efficiency.

- Rows: Full KV, Sliding Window, H2O, SnapKV, PyramidKV, Quest, Ada-KV, PAGE-RLVR.
- Columns: EM/F1, selected page ratio, estimated KV bytes, latency.

Figure 1: Accuracy vs page budget Pareto curve.

- x-axis: selected page ratio.
- y-axis: task accuracy.
- PAGE-RLVR should dominate random/sliding and ideally improve over heuristic KV baselines at 25%-50% budget.

Figure 2: Page-selection behavior.

- Heatmap over prompt pages/documents.
- Show that PAGE-RLVR learns to keep support-document pages and discard distractors.

Figure 3: Ablation over reward terms.

- correctness only vs page penalty vs constrained budget.

## 13. Implementation Roadmap

Start from the current repo, but treat the existing Cache-aware GRPO prototype as Stage 0 infrastructure. New modules should be added rather than overloading the current reward-only experiment.

Suggested modules:

- `src/cache_grpo/page_policy.py`: MLP scorer, TopK/Gumbel selection, log-prob accounting.
- `src/cache_grpo/page_features.py`: recency, document id, attention history, hidden-state summary.
- `src/cache_grpo/page_masking.py`: attention mask construction for simulated page selection.
- `src/cache_grpo/page_reward.py`: page-level RLVR reward and cost terms.
- `src/cache_grpo/page_eval.py`: LongBench/RULER/Hotpot evaluation with page metrics.

First milestone:

- implement simulated page masking without custom CUDA;
- train/evaluate on a synthetic distractor GSM8K or HotpotQA-small task;
- output per-step selected pages and final reward.

Second milestone:

- add strong heuristic baselines;
- run budget sweeps;
- produce the Pareto figure.

Third milestone:

- integrate vLLM/FlashInfer real latency on AutoDL;
- rerun the strongest configuration with 3 seeds.

## 14. Novelty Positioning

Good framing:

> PAGE-RLVR converts KV page selection from a local salience heuristic into a verifiable-reward decision problem.

Avoid claiming:

- a new exact-attention kernel;
- universal KV compression for all tasks;
- RL improves reasoning ability by itself without evidence.

The most defensible contribution set:

1. A page-level RLVR formulation for long-context reasoning.
2. A practical policy that selects KV pages under explicit budgets.
3. Evidence that verifiable reward selects task-supporting pages better than attention/recency heuristics.
4. A measured accuracy-memory-latency Pareto frontier.

## 15. Risks and Mitigations

Risk: learned page policy collapses to recency.

Mitigation: include distractor documents and multi-hop tasks where support pages are not always recent.

Risk: reward is too sparse.

Mitigation: add verifier sub-rewards such as support-page hit, retrieval evidence overlap, or answer-format reward, but keep final answer correctness as the main reward.

Risk: competitors like ForesightKV/KVP are too close.

Mitigation: emphasize page-level serving compatibility, verifiable task reward, long-context multi-document reasoning, and direct page-budget Pareto comparisons.

Risk: simulated masks do not translate to real latency.

Mitigation: keep simulation for learning and add vLLM/FlashInfer latency validation as a separate paper-facing experiment.

## 16. Paper Claim Checklist

Before writing AAAI claims, require:

- at least one strong long-context QA task, not only GSM8K;
- comparison against Quest, SnapKV, PyramidKV, and Ada-KV;
- 3 budget ratios;
- per-sample logs with page selection and reward components;
- at least one real-latency validation run;
- no hand-edited generated results;
- explicit statement whether KV savings are proxy-estimated or measured.

## 17. Local Literature Bundle

PDFs are stored in:

```text
literature/rlvr_kv_page_selection/
```

The manifest is:

```text
literature/rlvr_kv_page_selection/papers.tsv
```

The highest-priority papers to read first are:

1. `2309.06180_vllm_pagedattention.pdf`
2. `2406.10774_quest.pdf`
3. `2404.14469_snapkv.pdf`
4. `2406.02069_pyramidkv.pdf`
5. `2407.11550_adakv.pdf`
6. `2602.03203_foresightkv.pdf`
7. `2602.10238_kv_policy.pdf`
8. `2603.02146_longrlvr.pdf`
9. `2402.03300_deepseekmath_grpo.pdf`

## 18. Implemented Stage A Prototype

The repository now contains a runnable first implementation of the Stage A idea:

```text
configs/page_rlvr_smoke.yaml
configs/page_rlvr_colab.yaml
configs/page_rlvr_autodl_4090.yaml
configs/page_rlvr_autodl_a100.yaml
src/cache_grpo/page_data.py
src/cache_grpo/page_features.py
src/cache_grpo/page_policy.py
src/cache_grpo/page_reward.py
src/cache_grpo/page_train.py
src/cache_grpo/page_eval.py
src/cache_grpo/page_metrics.py
src/cache_grpo/page_plot.py
```

Current implementation scope:

- Uses a synthetic long-context environment with pages, forced pages, support pages, and distractors.
- Supports multi-hop synthetic samples when `page.num_support_pages > 1`.
- Trains a dependency-free linear page policy with group-relative reward advantages.
- Evaluates `full`, `sliding`, `random`, `lexical`, `page_rlvr`, and `oracle` selectors.
- Writes `page_samples.<label>.jsonl`, `page_metrics.csv`, `page_metrics.json`, `page_policy.json`, and `page_train_log.jsonl`.

Run the local smoke experiment:

```bash
PYTHONPATH=src python -m cache_grpo.page_train --config configs/page_rlvr_smoke.yaml
```

The first implementation is intentionally not a real LLM attention-mask integration. It is the fast verifiable reward loop for debugging the PAGE-RLVR formulation before replacing the synthetic verifier with real long-context LLM inference and vLLM/FlashInfer page metrics.
