# LoRA + GRPO/PPO Search-R1 on Modal

Implementation of the Week 8 assignment: TinyZero-LoRA, then Search-R1 (Qwen2.5-3B-Instruct + LoRA, GRPO and PPO) evaluated on Bamboogle.

```
tiny-zero-lora/        Stage A: course repo (rev 3659acf) + fixes: /data output path, smoke mode, provenance, adapter reload check
search_r1_lora/        Stage B: Search-R1 with LoRA policies
  prompts.py           official Search-R1 prompt, direct-inference prompt, <information> formatting
  reward.py            official qa_em normalisation + EM, last-<answer> extraction, 0/1 outcome reward
  retriever.py         E5 + FAISS flat engine (wiki-18), HTTP client (official server), mock (smoke only)
  rollout.py           multi-turn generate -> search -> <information> loop with token-level loss mask
  algorithms.py        GRPO group advantages, GAE over generated tokens only, PPO/value losses, KL estimators
  models.py            LoRA policy / LoRA+head critic, chunked log-probs (no full-vocab logits in memory)
  vllm_engine.py       colocated vLLM serving the live LoRA adapter (re-synced every step)
  trainer.py           GRPO / PPO training loop, validation, best-checkpoint selection, resumable checkpoints
  evaluate.py          Bamboogle evaluation, one record per question + summary
modal_app.py           Modal entry points (data, wiki index, retriever, train, evaluate, results table)
tests/                 CPU unit tests (reward, mask, rollout control flow, GRPO/GAE, log-probs)
scripts/plot_metrics.py
REPORT_TEMPLATE.md     results / provenance / deviations / analysis skeleton
```

## 0. Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install modal && modal setup          # browser login; set a workspace budget first
uv venv .venv-test --python 3.11 && uv pip install --python .venv-test torch pytest numpy
uv pip install --python .venv-test "transformers==5.19.0" "peft==0.21.2"
.venv-test/bin/python -m pytest -q tests  # 134 CPU tests, no GPU needed
```

## 1. Stage A — TinyZero-LoRA (Countdown)

```bash
cd tiny-zero-lora
TZ_SMOKE=1 modal run modal_train.py::train          # L40S, 2 steps, 8 eval prompts, writes /data/qwen-r1-aha-moment-smoke
TZ_SMOKE=1 modal run modal_train.py::check_adapter  # fresh container: lists files, loads adapter, solves 3 prompts
# full run once the smoke test passes (knobs: TZ_MAX_STEPS, TZ_NUM_GENERATIONS, TZ_BATCH_SIZE, TZ_EVAL_SIZE, ...)
TZ_GPU=A100-80GB TZ_TIMEOUT=43200 TZ_MAX_STEPS=300 modal run --detach modal_train.py::train
modal volume get llm-post-training qwen-r1-aha-moment/log_history.json .
```

Changes vs. the course repo: output under `/data` (Volume), checkpoint every `TZ_SAVE_STEPS` with `TZ_RESUME=1`
resume, smoke-mode sizes respecting TRL's `batch × grad_accum % num_generations == 0`, provenance
(`provenance.json`: LoRA config, trainable/total params, GPU, peak memory, git rev) and `log_history.json`.
Reward check: the prompt and `equation_reward_func` agree — **every** number must be used exactly once.

## 2. Stage B — Search-R1

### One-time setup
```bash
modal run modal_app.py::prepare_data      # FlashRAG NQ+HotpotQA train, 1000-q NQ/HotpotQA dev val, Bamboogle test (125)
modal run --detach modal_app.py::download_wiki   # ~65 GB E5 flat index + ~14 GB wiki-18 corpus into Volume search-r1-wiki
modal run modal_app.py::inspect_mask      # prints every response token with its mask; asserts passages are masked
modal run modal_app.py::retriever_check   # loads the index (several minutes, 160 GB RAM container) and runs 2 queries
```
The retriever runs as its own CPU container (exact flat search, same as the paper). For faster search use an
fp16 GPU index: `RETRIEVER_GPU=L40S modal run ...` (prefix every command that starts the retriever).

### Train (smoke → pilot → main)
```bash
modal run modal_app.py::train --algo grpo --preset smoke     # mock retriever, 2 steps — control flow only
modal run modal_app.py::train --algo ppo  --preset smoke
modal run modal_app.py::train --algo grpo --preset pilot     # real retriever, 30 steps — watch gpu/peak_gib, time/step_s
modal run --detach modal_app.py::train --algo grpo --preset main
modal run --detach modal_app.py::train --algo ppo  --preset main
# any field can be overridden:  --overrides "total_steps=150,micro_batch_size=2,vllm_sleep=true"
```
Runs write to `/data/runs/<algo>-<preset>/`: `config.json`, `deviations.json`, `param_counts.json`,
`metrics.jsonl`, `trajectories/{train,val}_step_N.jsonl`, `checkpoints/step_N/` (policy + critic adapters,
optimizer/scheduler, RNG, step), `best/` (max validation EM; `selection.json`), `final/`.
Re-running the same command resumes from the latest complete checkpoint (Modal's 24 h function limit).
Resuming is refused if the config differs from the checkpointed run (except bookkeeping fields such as
`total_steps`, `val_every`, `micro_batch_size`; those changes go to `config_history.jsonl`). To change
hyper-parameters use a new `run_name=...`, or `overwrite=true` to delete the old run directory.
`config.validate()` rejects `top_p != 1` and `lora_dropout != 0` (all dropout, including the critic head's
default p=0.1, is disabled so eval-mode scoring and train-mode updates compute the same function).

### Evaluate on Bamboogle
```bash
modal run modal_app.py::evaluate --mode direct --name direct
modal run modal_app.py::evaluate --mode search --adapter /data/runs/grpo-main/best --name grpo
modal run modal_app.py::evaluate --mode search --adapter /data/runs/ppo-main/best  --name ppo
modal run modal_app.py::results_table
modal volume get search-r1-lora eval ./eval    # records.jsonl (per question) + summary.json
```
`--retriever` accepts only `modal` (E5 wiki-18) or `mock`; mock runs are renamed `*-MOCK`, labelled
`paper_comparable_retrieval: false` in `summary.json` (which also records index/corpus size, mtime and
vector count) and left out of `results_table`. All three use greedy decoding, the same file order, extraction and normalisation; search runs share retriever,
top-3, 4-search budget and length limits (`search_r1_lora/evaluate.py: EVAL_SETTINGS`).

### Curves
```bash
modal volume get search-r1-lora runs/grpo-main/metrics.jsonl runs/grpo-main/
modal volume get search-r1-lora runs/ppo-main/metrics.jsonl  runs/ppo-main/
python scripts/plot_metrics.py runs/grpo-main runs/ppo-main -o curves.png
```

## Design notes

- **Masking.** `rollout.Trajectory.loss_mask` is 1 only for tokens sampled by the policy; `<information>`
  blocks and invalid-action feedback are 0. The mask gates the policy loss, the KL term, GAE (observation
  positions are skipped, so the value bootstrap jumps across them) and the value loss.
- **Reward.** 0/1 exact match of the last `<answer>` in the model's own text; no format reward.
- **GRPO.** n=5 per prompt, `(r−mean)/(std+ε)` per group, clipped surrogate (ε=0.2) + 0.001·low-var-KL loss
  against the base model (adapter disabled — no extra reference copy in memory).
- **PPO.** n=1, critic = second base copy + LoRA + scalar head, GAE γ=λ=1 with advantage whitening,
  0.001·k1 KL penalty in the token reward, value clipping 0.5.
- **Memory.** vLLM takes `vllm_gpu_memory_utilization` (0.35) of the GPU; log-probs are computed in
  checkpointed sequence chunks so the 152k-vocab logits are never materialised for the whole sequence.
  If PPO OOMs: `micro_batch_size=2` (or 1), `vllm_sleep=true`, or `vllm_gpu_memory_utilization=0.25`.
- **Not run here.** This code was unit-tested on CPU; nothing has been executed on Modal yet. Expect to fix
  small API mismatches in the first smoke runs (vLLM / PEFT / TRL versions are pinned to the course stack).
