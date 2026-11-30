"""Search-R1 RL trainer (GRPO or PPO) with LoRA policies on a single GPU.

One step:
  1. sample `prompts_per_step` questions (x n for GRPO) and roll them out with vLLM + retriever
  2. outcome reward = exact match of the final <answer>
  3. old log-probs (policy), reference log-probs (adapter disabled), values (PPO critic)
  4. advantages: GRPO group-normalised / PPO GAE over generated tokens only
  5. `updates_per_step` optimizer steps on shuffled mini-batches (clipped surrogate;
     GRPO adds a low-variance KL loss, PPO also updates the critic)
  6. sync the adapter into vLLM, log, validate, checkpoint
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import torch

from . import algorithms as A
from .config import DEVIATIONS, TrainConfig
from .data import load_jsonl
from .models import collate, load_critic, load_policy, param_counts, token_logprobs, token_values
from .prompts import build_prompt
from .retriever import build_retriever, describe_retriever
from .reward import extract_answer, outcome_reward
from .rollout import Trajectory, run_rollouts


# Fields that may change when a run is resumed (bookkeeping, or extending the run). Everything else
# must match the checkpoint's config, otherwise the resumed run would silently mix two experiments.
RESUMABLE_CHANGES = {"total_steps", "val_every", "save_every", "keep_checkpoints", "log_trajectories",
                     "resume", "overwrite", "output_root", "data_dir", "retriever_url", "vllm_sleep",
                     "vllm_gpu_memory_utilization", "micro_batch_size"}


def config_diff(old: dict, new: dict) -> dict:
    keys = set(old) | set(new)
    return {k: (old.get(k), new.get(k)) for k in sorted(keys) if old.get(k) != new.get(k)}


def prepare_run_dir(cfg: TrainConfig) -> Path | None:
    """Create/validate the run directory. Returns the checkpoint to resume from, or None for a fresh run.

    * existing run + checkpoint + resume  -> config must match (except RESUMABLE_CHANGES), changes logged
    * existing run + overwrite            -> directory deleted, fresh run
    * existing run otherwise              -> error (pick another run_name, or overwrite=true)
    """
    run_dir = Path(cfg.output_root) / cfg.name
    new = json.loads(cfg.to_json())
    if run_dir.exists() and any(run_dir.iterdir()):
        if cfg.overwrite:
            shutil.rmtree(run_dir)
        else:
            ckpts = sorted((d for d in (run_dir / "checkpoints").glob("step_*") if (d / "state.json").exists()),
                           key=lambda d: int(d.name.split("_")[1])) if (run_dir / "checkpoints").exists() else []
            if not ckpts or not cfg.resume:
                why = "has no complete checkpoint" if not ckpts else "exists and resume=false"
                raise RuntimeError(f"{run_dir} {why}. Use a different run_name or pass overwrite=true.")
            old = json.loads((run_dir / "config.json").read_text())
            diff = config_diff(old, new)
            bad = {k: v for k, v in diff.items() if k not in RESUMABLE_CHANGES}
            if bad:
                raise RuntimeError(f"Cannot resume {run_dir}: config differs from the checkpointed run in "
                                   f"{bad}. Use a different run_name or pass overwrite=true.")
            if diff:
                with open(run_dir / "config_history.jsonl", "a") as f:
                    f.write(json.dumps({"resumed_at_step": int(ckpts[-1].name.split("_")[1]), "changes": diff,
                                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
                (run_dir / "config.json").write_text(cfg.to_json())
            return ckpts[-1]
    (run_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(cfg.to_json())
    return None


def _lr_lambda(warmup: int):
    return lambda step: min(1.0, (step + 1) / max(warmup, 1))  # verl: linear warmup then constant


def trajectory_record(t: Trajectory, ex: dict, reward: float, decode) -> dict:
    return {
        "id": ex["id"], "question": ex["question"], "golden_answers": ex["golden_answers"],
        "reward": reward, "extracted_answer": extract_answer(t.model_text), "termination": t.termination,
        "n_search": t.n_search, "n_invalid": t.n_invalid,
        "search_queries": [e["query"] for e in t.events if e["type"] == "search"],
        "retrieved": [[d.get("contents", "")[:300] for d in e["docs"]] for e in t.events if e["type"] == "search"],
        "generated_tokens": sum(t.loss_mask), "observation_tokens": len(t.loss_mask) - sum(t.loss_mask),
        "response": decode(t.response_ids),
    }


class _TimedRetriever:
    """Wall-clock time spent waiting for the retriever (the training GPU is idle meanwhile)."""

    def __init__(self, inner):
        self.inner, self.seconds, self.queries = inner, 0.0, 0

    def search(self, queries, topk):
        t0 = time.time()
        out = self.inner.search(queries, topk)
        self.seconds += time.time() - t0
        self.queries += len(queries)
        return out


class Trainer:
    def __init__(self, cfg: TrainConfig, on_save: Callable[[], None] = lambda: None, retriever=None):
        from transformers import AutoTokenizer

        cfg.validate()
        self.cfg = cfg
        self.on_save = on_save
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        self.run_dir = Path(cfg.output_root) / cfg.name
        ckpt = prepare_run_dir(cfg)
        (self.run_dir / "deviations.json").write_text(json.dumps(DEVIATIONS, indent=2))
        self.adapter_tmp = Path("/tmp/search_r1_adapters") / cfg.name

        self.tok = AutoTokenizer.from_pretrained(cfg.model_id)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.train_data = load_jsonl(Path(cfg.data_dir) / "train.jsonl")
        self.val_data = load_jsonl(Path(cfg.data_dir) / "val.jsonl")[: cfg.val_size]
        self.retriever = retriever or build_retriever(cfg.retriever, cfg.retriever_url, cfg.retriever_app)
        (self.run_dir / "retriever.json").write_text(json.dumps(describe_retriever(self.retriever), indent=2))

        # vLLM first: it sizes its KV cache from the free memory at start-up.
        from .vllm_engine import VLLMGenerator

        self.engine = VLLMGenerator(cfg.model_id, cfg.max_context_length, cfg.vllm_gpu_memory_utilization,
                                    max_lora_rank=cfg.lora_r, seed=cfg.seed, sleep_mode=cfg.vllm_sleep)

        self.step = 0
        self.best_val = -1.0
        self.policy = load_policy(cfg, str(ckpt / "policy") if ckpt else None)
        self.critic = load_critic(cfg, str(ckpt / "critic") if ckpt else None) if cfg.algo == "ppo" else None

        updates = cfg.total_steps * cfg.updates_per_step * cfg.ppo_epochs
        self.opt = torch.optim.AdamW([p for p in self.policy.parameters() if p.requires_grad], lr=cfg.actor_lr,
                                     weight_decay=cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, _lr_lambda(int(cfg.actor_warmup_ratio * updates)))
        if self.critic is not None:
            self.copt = torch.optim.AdamW([p for p in self.critic.parameters() if p.requires_grad],
                                          lr=cfg.critic_lr, weight_decay=cfg.weight_decay)
            self.csched = torch.optim.lr_scheduler.LambdaLR(self.copt,
                                                            _lr_lambda(int(cfg.critic_warmup_ratio * updates)))
        if ckpt:
            self._load_state(ckpt)

        counts = {"policy": param_counts(self.policy)}
        if self.critic is not None:
            counts["critic"] = param_counts(self.critic)
        (self.run_dir / "param_counts.json").write_text(json.dumps(counts, indent=2))
        print("Parameter counts:", json.dumps(counts), flush=True)
        self._sync_adapter()

    # ------------------------------------------------------------------ data
    def _batch(self, step: int) -> list[dict]:
        n = self.cfg.prompts_per_step
        per_epoch = len(self.train_data) // n
        epoch, k = divmod(step, per_epoch)
        order = list(range(len(self.train_data)))
        random.Random(self.cfg.seed + epoch).shuffle(order)
        return [self.train_data[i] for i in order[k * n:(k + 1) * n]]

    def _prompt_ids(self, ex: dict) -> list[int]:
        return self.tok.encode(build_prompt(self.tok, ex["question"], "search"), add_special_tokens=False)

    # ------------------------------------------------------------------ rollout
    def _sync_adapter(self) -> None:
        path = self.adapter_tmp / f"step_{self.step}"
        self.policy.save_pretrained(str(path))
        self.engine.set_adapter(str(path))
        for old in self.adapter_tmp.glob("step_*"):
            if old != path:
                shutil.rmtree(old, ignore_errors=True)

    def _rollout(self, examples: list[dict], temperature: float) -> list[Trajectory]:
        c = self.cfg
        self.engine.wake()
        timed = _TimedRetriever(self.retriever)
        trajs = run_rollouts(
            [self._prompt_ids(ex) for ex in examples], self.engine.make_generate(temperature, c.top_p),
            timed, lambda s: self.tok.encode(s, add_special_tokens=False), self.tok.decode,
            max_turns=c.max_turns, max_response_length=c.max_response_length, max_obs_length=c.max_obs_length,
            max_context_length=c.max_context_length, topk=c.topk)
        if c.vllm_sleep:
            self.engine.sleep()
        self.last_search_s, self.last_search_queries = timed.seconds, timed.queries
        return trajs

    # ------------------------------------------------------------------ scoring passes
    def _plan(self, items: list[dict]) -> list[list[list[int]]]:
        """Shuffled mini-batches, each sorted by length and cut into micro-batches (lists of item indices).

        The same plan is used for the scoring pass and the first update epoch, so the first mini-batch's
        forward pass sees exactly the same padded shapes as the one that produced old_logp/old_values.
        Different batch composition changes the padded length and therefore the bf16 kernels' results."""
        c = self.cfg
        order = list(range(len(items)))
        random.shuffle(order)
        mb_size = math.ceil(len(items) / c.updates_per_step)
        plan = []
        for s in range(0, len(order), mb_size):
            mb = sorted(order[s:s + mb_size], key=lambda i: len(items[i]["input_ids"]))
            plan.append([mb[k:k + c.micro_batch_size] for k in range(0, len(mb), c.micro_batch_size)])
        return plan

    @torch.no_grad()
    def _score_passes(self, items: list[dict], plan: list[list[list[int]]]) -> dict:
        """old_logp, ref_logp, entropy (+ values) for every item, using the update's micro-batches."""
        self.policy.eval()
        if self.critic is not None:
            self.critic.eval()
        ent_sum, ent_n = 0.0, 0.0
        for micro in (mi for mb in plan for mi in mb):
            chunk = [items[i] for i in micro]
            b = collate(chunk, self.pad_id)
            ids, am, m = b["input_ids"].cuda(), b["attention_mask"].cuda(), b["loss_mask"]
            logp, ent = token_logprobs(self.policy, ids, am, self.cfg.temperature or 1.0, with_entropy=True)
            with self.policy.disable_adapter():
                ref = token_logprobs(self.policy, ids, am, self.cfg.temperature or 1.0)
            vals = token_values(self.critic, ids, am).cpu() if self.critic is not None else None
            logp, ref, ent = logp.float().cpu(), ref.float().cpu(), ent.float().cpu()
            ent_sum += (ent * m).sum().item()
            ent_n += m.sum().item()
            for j, it in enumerate(chunk):
                n = len(it["input_ids"])
                it["old_logp"], it["ref_logp"] = logp[j, :n], ref[j, :n]
                if vals is not None:
                    it["old_values"] = vals[j, :n]
        self.policy.train()
        if self.critic is not None:
            self.critic.train()
        return {"policy/entropy": ent_sum / max(ent_n, 1)}

    # ------------------------------------------------------------------ advantages
    def _advantages(self, items: list[dict], rewards: torch.Tensor, groups: list) -> dict:
        c = self.cfg
        if c.algo == "grpo":
            adv, stats = A.grpo_advantages(rewards, groups)
            for it, a in zip(items, adv):
                it["advantages"] = torch.as_tensor(it["loss_mask"], dtype=torch.float32) * a
            return stats
        keys = ("old_logp", "ref_logp", "old_values")
        b = collate(items, self.pad_id, keys)
        m = b["loss_mask"]
        tr = A.ppo_token_rewards(rewards, b["old_logp"], b["ref_logp"], m, c.kl_coef)
        adv, ret = A.gae_advantages(tr, b["old_values"] * m, m, c.gamma, c.lam)
        for j, it in enumerate(items):
            n = len(it["input_ids"])
            it["advantages"], it["returns"] = adv[j, :n], ret[j, :n]
        return {"critic/value_mean": A.masked_mean(b["old_values"], m).item(),
                "critic/explained_var": A.explained_variance(b["old_values"], ret, m),
                "ppo/kl_penalty_mean": A.masked_mean(A.kl_estimate(b["old_logp"], b["ref_logp"], "k1"), m).item()}

    # ------------------------------------------------------------------ update
    def _update(self, items: list[dict], plan: list[list[list[int]]]) -> dict:
        c = self.cfg
        keys = ("old_logp", "ref_logp", "advantages") + (("returns", "old_values") if self.critic else ())
        agg = Counter()
        n_updates = 0
        first_check: dict = {}
        for epoch in range(c.ppo_epochs):
            for mb_plan in plan if epoch == 0 else self._plan(items):
                total_tokens = max(sum(sum(items[i]["loss_mask"]) for mi in mb_plan for i in mi), 1)
                self.opt.zero_grad(set_to_none=True)
                if self.critic is not None:
                    self.copt.zero_grad(set_to_none=True)
                for micro in mb_plan:
                    b = {key: v.cuda() for key, v in collate([items[i] for i in micro], self.pad_id, keys).items()}
                    m = b["loss_mask"]
                    logp = token_logprobs(self.policy, b["input_ids"], b["attention_mask"], c.temperature or 1.0)
                    if not first_check:  # nothing has been updated yet: new must equal old exactly
                        first_check["train/pre_update_max_logp_diff"] = (
                            ((logp - b["old_logp"]).abs() * m).max().item())
                    pg_sum, st = A.policy_loss_terms(logp, b["old_logp"], b["advantages"], m, c.clip_ratio)
                    loss = pg_sum / total_tokens
                    agg["pg_loss"] += pg_sum.item() / total_tokens
                    agg["clipfrac"] += st["clipfrac_sum"] / total_tokens
                    agg["approx_kl"] += st["approx_kl_sum"] / total_tokens
                    if c.algo == "grpo":
                        kl_sum = (A.kl_estimate(logp, b["ref_logp"], c.kl_loss_type) * m).sum()
                        loss = loss + c.kl_coef * kl_sum / total_tokens
                        agg["kl_loss"] += kl_sum.item() / total_tokens
                    loss.backward()
                    if self.critic is not None:
                        v = token_values(self.critic, b["input_ids"], b["attention_mask"])
                        if "train/pre_update_max_value_diff" not in first_check:
                            first_check["train/pre_update_max_value_diff"] = (
                                ((v - b["old_values"]).abs() * m).max().item())
                        vl = A.value_loss_terms(v, b["old_values"], b["returns"], m, c.value_clip) / total_tokens
                        vl.backward()
                        agg["value_loss"] += vl.item()
                gn = torch.nn.utils.clip_grad_norm_([p for p in self.policy.parameters() if p.requires_grad], c.grad_clip)
                self.opt.step()
                self.sched.step()
                agg["grad_norm"] += gn.item()
                if self.critic is not None:
                    cgn = torch.nn.utils.clip_grad_norm_([p for p in self.critic.parameters() if p.requires_grad],
                                                         c.grad_clip)
                    self.copt.step()
                    self.csched.step()
                    agg["critic_grad_norm"] += cgn.item()
                n_updates += 1
        return ({f"train/{k}": v / n_updates for k, v in agg.items()} | first_check
                | {"train/lr": self.sched.get_last_lr()[0]})

    # ------------------------------------------------------------------ validation
    def validate(self) -> dict:
        trajs = self._rollout(self.val_data, temperature=0.0)
        ems = [outcome_reward(t.model_text, ex["golden_answers"]) for t, ex in zip(trajs, self.val_data)]
        by_src: dict[str, list[float]] = {}
        for ex, e in zip(self.val_data, ems):
            by_src.setdefault(ex["data_source"], []).append(e)
        out = {"val/em": sum(ems) / len(ems), "val/n_search": sum(t.n_search for t in trajs) / len(trajs)}
        out |= {f"val/em_{k}": sum(v) / len(v) for k, v in by_src.items()}
        with open(self.run_dir / "trajectories" / f"val_step_{self.step}.jsonl", "w") as f:
            for t, ex, r in zip(trajs, self.val_data, ems):
                f.write(json.dumps(trajectory_record(t, ex, r, self.tok.decode)) + "\n")
        return out

    # ------------------------------------------------------------------ checkpointing
    def _ckpt_dirs(self) -> list[Path]:
        root = self.run_dir / "checkpoints"
        dirs = [d for d in root.glob("step_*") if (d / "state.json").exists()] if root.exists() else []
        return sorted(dirs, key=lambda d: int(d.name.split("_")[1]))

    def save_checkpoint(self) -> Path:
        d = self.run_dir / "checkpoints" / f"step_{self.step}"
        d.mkdir(parents=True, exist_ok=True)
        self.policy.save_pretrained(str(d / "policy"))
        self.tok.save_pretrained(str(d / "policy"))
        opt = {"opt": self.opt.state_dict(), "sched": self.sched.state_dict()}
        if self.critic is not None:
            self.critic.save_pretrained(str(d / "critic"))
            opt |= {"copt": self.copt.state_dict(), "csched": self.csched.state_dict()}
        torch.save(opt, d / "optim.pt")
        state = {"step": self.step, "best_val": self.best_val, "torch_rng": torch.get_rng_state().tolist(),
                 "py_rng": repr(random.getstate())}
        (d / "state.json").write_text(json.dumps(state))  # written last: marks the checkpoint complete
        for old in self._ckpt_dirs()[:-self.cfg.keep_checkpoints]:
            shutil.rmtree(old, ignore_errors=True)
        self.on_save()
        return d

    def _load_state(self, d: Path) -> None:
        state = json.loads((d / "state.json").read_text())
        opt = torch.load(d / "optim.pt", map_location="cpu", weights_only=False)
        self.opt.load_state_dict(opt["opt"])
        self.sched.load_state_dict(opt["sched"])
        if self.critic is not None:
            self.copt.load_state_dict(opt["copt"])
            self.csched.load_state_dict(opt["csched"])
        self.step, self.best_val = state["step"], state["best_val"]
        torch.set_rng_state(torch.tensor(state["torch_rng"], dtype=torch.uint8))
        random.setstate(eval(state["py_rng"]))  # noqa: S307 - our own file
        print(f"Resumed from {d} at step {self.step}", flush=True)

    def _save_best(self, val_em: float) -> None:
        if val_em > self.best_val:
            self.best_val = val_em
            best = self.run_dir / "best"
            shutil.rmtree(best, ignore_errors=True)
            self.policy.save_pretrained(str(best))
            self.tok.save_pretrained(str(best))
            (best / "selection.json").write_text(json.dumps({"step": self.step, "val_em": val_em,
                                                            "criterion": "max val/em (NQ+HotpotQA dev)"}))
            self.on_save()

    # ------------------------------------------------------------------ main loop
    def _log(self, metrics: dict) -> None:
        with open(self.run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(metrics) + "\n")
        keys = ["step", "reward/mean", "val/em", "grpo/zero_std_frac", "rollout/n_search", "rollout/gen_len",
                "rollout/truncated_frac", "policy/entropy", "train/kl_loss", "ppo/kl_penalty_mean", "train/grad_norm",
                "train/value_loss", "train/pre_update_max_logp_diff", "train/pre_update_max_value_diff", "gpu/peak_gib", "time/search_s", "time/rollout_s", "time/step_s"]
        print(" | ".join(f"{k}={metrics[k]:.4g}" if isinstance(metrics[k], float) else f"{k}={metrics[k]}"
                         for k in keys if k in metrics), flush=True)

    def train(self) -> None:
        c = self.cfg
        if self.step == 0:
            self._log({"step": 0, **self.validate()})
        while self.step < c.total_steps:
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            examples = self._batch(self.step)
            expanded = [ex for ex in examples for _ in range(c.samples_per_prompt)]
            groups = [i for i in range(len(examples)) for _ in range(c.samples_per_prompt)]
            trajs = self._rollout(expanded, c.temperature)
            t_roll = time.time() - t0
            rewards = torch.tensor([outcome_reward(t.model_text, ex["golden_answers"])
                                    for t, ex in zip(trajs, expanded)], dtype=torch.float32)
            items = [{"input_ids": t.prompt_ids + t.response_ids, "loss_mask": [0] * len(t.prompt_ids) + t.loss_mask}
                     for t in trajs]

            metrics = {"step": self.step + 1, "reward/mean": rewards.mean().item()}
            plan = self._plan(items)
            metrics |= self._score_passes(items, plan)
            metrics |= self._advantages(items, rewards, groups)
            metrics |= self._update(items, plan)
            gen = [sum(t.loss_mask) for t in trajs]
            term = Counter(t.termination for t in trajs)
            metrics |= {
                "rollout/n_search": sum(t.n_search for t in trajs) / len(trajs),
                "rollout/invalid_frac": sum(t.n_invalid > 0 for t in trajs) / len(trajs),
                "rollout/gen_len": sum(gen) / len(gen), "rollout/gen_len_max": max(gen),
                "rollout/total_len": sum(len(it["input_ids"]) for it in items) / len(items),
                "rollout/obs_len": sum(len(t.loss_mask) - sum(t.loss_mask) for t in trajs) / len(trajs),
                "rollout/truncated_frac": (term["context_limit"] + term["max_turns"]) / len(trajs),
                **{f"rollout/term_{k}": v / len(trajs) for k, v in term.items()},
                "gpu/peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "time/rollout_s": t_roll,
                "time/search_s": self.last_search_s, "rollout/search_queries": self.last_search_queries,
            }
            self.step += 1
            self._sync_adapter()
            with open(self.run_dir / "trajectories" / f"train_step_{self.step}.jsonl", "w") as f:
                for t, ex, r in list(zip(trajs, expanded, rewards.tolist()))[: c.log_trajectories]:
                    f.write(json.dumps(trajectory_record(t, ex, r, self.tok.decode)) + "\n")
            if self.step % c.val_every == 0 or self.step == c.total_steps:
                metrics |= self.validate()
                self._save_best(metrics["val/em"])
            metrics["time/step_s"] = time.time() - t0
            self._log(metrics)
            if self.step % c.save_every == 0 or self.step == c.total_steps:
                self.save_checkpoint()
        final = self.run_dir / "final"
        self.policy.save_pretrained(str(final))
        self.tok.save_pretrained(str(final))
        self.on_save()

