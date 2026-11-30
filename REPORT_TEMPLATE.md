# Week 8 Report — LoRA RL: TinyZero and Search-R1

Group members:  ·  Course repo rev: `3659acfad61dab2f90fa46294566ff6808452e87`  ·  This repo rev:

## 1. Stage A — TinyZero-LoRA (Countdown)

| Item | Value |
|---|---|
| GPU / training time / peak memory | |
| LoRA r / alpha / dropout / targets | 16 / 32 / 0.05 / q,k,v,o,gate,up,down |
| Trainable / total params | (from `provenance.json`) |
| LR, batch, grad accum, generations, max completion | |
| Held-out equation accuracy (start → end) | |
| Format compliance (start → end) | |

Example outputs before / after training:

LoRA questions: why fewer trainable params; why the frozen bf16 base (~6 GB) + activations + vLLM KV cache still
dominate memory; which modules have adapters; how r and alpha/r scale the update.

## 2. Stage B — Search-R1 setup

| Item | Paper | Ours |
|---|---|---|
| Model | Qwen2.5-3B-Instruct (full FT) | Qwen2.5-3B-Instruct + LoRA r16 |
| Train data | NQ + HotpotQA train | same (FlashRAG rev: `manifest.json`) |
| Retriever | E5, wiki-18, top-3 | |
| Steps × prompts/step | 1005 × 512 | |
| Actor / critic LR | 1e-6 / 1e-5 | |
| GRPO n / KL | 5 / 0.001 low_var_kl | |
| Max turns / response / obs / context | 4 / 500 / 500 / 4096 | |
| GPUs | 8 × H100 | |
| Runtime / approx. cost | — | |

Deviations (from `deviations.json` plus anything changed later):

Mask verification (`modal run modal_app.py::inspect_mask` output excerpt):

## 3. Results — Bamboogle (125 questions, EM)

| Experiment | Paper EM | Your EM | Correct / total | Notes |
|---|---:|---:|---:|---|
| Direct inference | 0.024 | | | No search |
| Search-R1 + GRPO | 0.232 | | | LoRA, search enabled, checkpoint step _ (best val EM) |
| Search-R1 + PPO | 0.264 | | | LoRA, search enabled, checkpoint step _ (best val EM) |

Training curves (`scripts/plot_metrics.py`):

Representative trajectories (2 successes, 2 failures per method):

## 4. Analysis

1. What did LoRA save, and what memory costs remained?
2. Did the model learn to make useful search calls? (searches/question, query quality)
3. GRPO vs PPO: convergence speed, stability, zero-variance groups, response length, collapse?
4. Where did the setup differ from the paper?
5. Most plausible explanations for the performance gap.
