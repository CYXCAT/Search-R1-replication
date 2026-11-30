"""Training configuration and the smoke / pilot / main presets.

Paper values (Search-R1, Qwen2.5-3B, train_ppo.sh / train_grpo.sh) are noted next to each
field. Deliberate deviations are listed in DEVIATIONS and written into every run directory.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    algo: str = "grpo"                         # "grpo" | "ppo"
    preset: str = "pilot"
    run_name: str = ""
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    output_root: str = "/data/runs"
    data_dir: str = "/data/datasets"
    seed: int = 42

    # retrieval (paper: 2018 Wikipedia, E5, top-3)
    retriever: str = "modal"                   # "modal" | "http" | "mock"
    retriever_url: str = "http://127.0.0.1:8000/retrieve"
    retriever_app: str = "search-r1-lora"
    topk: int = 3

    # rollout (paper: 500 / 500 / 4096, temperature 1)
    max_turns: int = 4                         # search rounds before a forced final round
    max_response_length: int = 500             # per model turn
    max_obs_length: int = 500                  # per <information> block
    max_context_length: int = 4096
    temperature: float = 1.0
    top_p: float = 1.0

    # batch (paper: 512 prompts/step, mini-batch 256 -> 2 updates/step; GRPO n=5, PPO n=1)
    prompts_per_step: int = 64
    n_samples: int = 0                         # 0 -> 5 for GRPO, 1 for PPO
    updates_per_step: int = 2
    micro_batch_size: int = 4
    ppo_epochs: int = 1
    total_steps: int = 200

    # optimisation (paper full-FT actor lr 1e-6; LoRA typically needs ~10x the FullFT LR)
    actor_lr: float = 1e-5
    critic_lr: float = 1e-4
    actor_warmup_ratio: float = 0.285          # paper PPO/GRPO actor warmup
    critic_warmup_ratio: float = 0.015
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    clip_ratio: float = 0.2
    value_clip: float = 0.5
    gamma: float = 1.0
    lam: float = 1.0
    kl_coef: float = 0.001                     # GRPO: KL loss (low_var_kl); PPO: KL penalty in reward
    kl_loss_type: str = "low_var_kl"

    # LoRA (course config)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0                  # must stay 0: all dropout is disabled (see models.disable_dropout)
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    gradient_checkpointing: bool = True

    # vLLM (colocated on the training GPU)
    vllm_gpu_memory_utilization: float = 0.35
    vllm_sleep: bool = False                   # free vLLM KV cache during the update phase

    # bookkeeping
    val_size: int = 200
    val_every: int = 25
    save_every: int = 25
    keep_checkpoints: int = 2
    log_trajectories: int = 8
    resume: bool = True                        # continue the latest checkpoint of a same-named run
    overwrite: bool = False                    # delete an existing run directory and start fresh

    @property
    def samples_per_prompt(self) -> int:
        if self.n_samples:
            return self.n_samples
        return 5 if self.algo == "grpo" else 1

    @property
    def name(self) -> str:
        return self.run_name or f"{self.algo}-{self.preset}"

    def validate(self) -> None:
        if self.algo not in ("grpo", "ppo"):
            raise ValueError("algo must be grpo or ppo")
        if self.top_p != 1.0:
            raise ValueError("top_p must be 1.0: vLLM would sample from the truncated distribution while the "
                             "PPO/GRPO ratio uses full-vocabulary log-probs")
        if self.lora_dropout != 0.0:
            raise ValueError("lora_dropout must be 0.0: dropout is disabled in every module so that old "
                             "log-probs (eval mode) and update log-probs (train mode) match")
        if self.retriever not in ("modal", "http", "mock"):
            raise ValueError(f"retriever must be modal, http or mock, got {self.retriever!r}")

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)


PRESETS: dict[str, dict] = {
    # Control flow only: mock retriever, 2 updates, tiny validation. NOT a result.
    "smoke": dict(retriever="mock", total_steps=2, prompts_per_step=4, updates_per_step=1, micro_batch_size=2,
                  max_turns=2, max_response_length=256, max_context_length=2048,
                  val_size=8, val_every=2, save_every=1, log_trajectories=4),
    # Memory/runtime probe with the real retriever.
    "pilot": dict(total_steps=30, prompts_per_step=32, val_size=100, val_every=15, save_every=10),
    # Assignment run (sized for one A100-80GB; far below the paper's 1005 x 512 budget).
    "main": dict(total_steps=300, prompts_per_step=64, val_size=300, val_every=25, save_every=25),
}


def make_config(algo: str, preset: str, overrides: dict | None = None) -> TrainConfig:
    cfg = TrainConfig(algo=algo, preset=preset)
    for k, v in {**PRESETS[preset], **(overrides or {})}.items():
        if not hasattr(cfg, k):
            raise KeyError(f"unknown config field {k!r}")
        cur = getattr(cfg, k)
        if isinstance(cur, bool) and isinstance(v, str):
            v = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, list) and isinstance(v, str):
            v = v.split("+")
        elif cur is not None and not isinstance(cur, (list, bool)) and isinstance(v, str):
            v = type(cur)(v)
        setattr(cfg, k, v)
    cfg.validate()
    return cfg


def parse_overrides(text: str) -> dict:
    """'actor_lr=2e-5,total_steps=100' -> dict of strings (typed later by make_config)."""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


DEVIATIONS = [
    "PEFT: LoRA r=16, alpha=32 on all attention+MLP projections for actor (and critic); the paper fine-tunes all weights.",
    "All dropout disabled: LoRA dropout 0.0 (course TinyZero config uses 0.05) and the critic head's default "
    "p=0.1 dropout, so the PPO ratio is exactly 1 and new == old values before the first update.",
    "Actor LR 1e-5 (paper 1e-6 full FT) and critic LR 1e-4 (paper 1e-5), following the ~10x LoRA LR rule of thumb.",
    "Training budget: see total_steps x prompts_per_step vs the paper's 1005 steps x 512 prompts on 8 GPUs.",
    "Single GPU with vLLM colocated; LoRA weights synced to vLLM every step by saving the adapter.",
    "Critic: separate base-model copy + LoRA + scalar head (TOKEN_CLS); the paper trains a full critic. "
    "The value head is zero-initialised (verl keeps the default random init).",
    "Rollout stops generation at </search> or </answer> (vLLM stop strings) instead of truncating after the fact; "
    "the sampled token ids are trained directly (no re-tokenization).",
    "Validation: held-out NQ/HotpotQA dev subset (not the paper's merged test set, which contains Bamboogle).",
]
