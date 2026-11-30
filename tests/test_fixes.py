"""Regression tests for the review findings (dropout, context limit, resume safety, retriever labels, config)."""
import dataclasses
import json
from pathlib import Path

import pytest
import torch

from search_r1_lora.config import TrainConfig, make_config
from search_r1_lora.models import token_logprobs, token_values, wrap_critic, wrap_policy
from search_r1_lora.prompts import INVALID_ACTION_FEEDBACK
from search_r1_lora.retriever import MockRetriever, describe_retriever
from search_r1_lora.rollout import run_rollouts
from search_r1_lora.trainer import prepare_run_dir


# ---------------------------------------------------------------- 1. dropout
def _tiny_qwen_config():
    from transformers import Qwen2Config

    return Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128, num_labels=1)


def _inputs():
    torch.manual_seed(0)
    ids = torch.randint(0, 64, (2, 12))
    return ids, torch.ones_like(ids)


def test_qwen_token_cls_head_has_default_dropout():
    """Documents the bug: without the fix the critic head applies p=0.1 dropout in train mode."""
    from transformers import Qwen2ForTokenClassification

    m = Qwen2ForTokenClassification(_tiny_qwen_config())
    assert m.dropout.p == 0.1


def test_critic_values_identical_in_train_and_eval_mode():
    from transformers import Qwen2ForTokenClassification

    torch.manual_seed(0)
    critic = wrap_critic(Qwen2ForTokenClassification(_tiny_qwen_config()), TrainConfig())
    assert all(m.p == 0 for m in critic.modules() if isinstance(m, torch.nn.Dropout))
    ids, am = _inputs()
    critic.eval()
    with torch.no_grad():
        old = token_values(critic, ids, am)
    critic.train()
    new = token_values(critic, ids, am)
    assert torch.equal(old, new.detach())  # new == old before any update -> value clipping sees no noise


def test_policy_logprobs_identical_in_train_and_eval_mode_even_with_lora_dropout():
    from transformers import Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = dataclasses.replace(TrainConfig(), lora_dropout=0.3)  # bypasses validate() on purpose
    policy = wrap_policy(Qwen2ForCausalLM(_tiny_qwen_config()), cfg)
    with torch.no_grad():  # a trained adapter: B != 0, so LoRA dropout would change the output
        for name, p in policy.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.5)
    ids, am = _inputs()
    policy.eval()
    with torch.no_grad():
        old = token_logprobs(policy, ids, am)
    policy.train()
    assert torch.equal(old, token_logprobs(policy, ids, am).detach())  # PPO ratio exactly 1 before update


# ---------------------------------------------------------------- 5. config validation
@pytest.mark.parametrize("override,msg", [({"top_p": "0.9"}, "top_p"), ({"lora_dropout": "0.05"}, "lora_dropout"),
                                          ({"retriever": "Modal"}, "retriever")])
def test_config_rejects_inconsistent_settings(override, msg):
    with pytest.raises(ValueError, match=msg):
        make_config("ppo", "smoke", override)


# ---------------------------------------------------------------- 2. context limit
enc = lambda s: [ord(c) for c in s]  # noqa: E731
dec = lambda ids: "".join(chr(i) for i in ids)  # noqa: E731


@pytest.mark.parametrize("limit", list(range(15, 400, 7)))
@pytest.mark.parametrize("action", ["<search> paris </search>", "nonsense"])
def test_trajectory_never_exceeds_context(limit, action):
    gen = lambda prompts, max_tokens: [enc(action)[:m] for m in max_tokens]  # noqa: E731
    (t,) = run_rollouts([[1] * 10], gen, MockRetriever(), enc, dec, max_turns=4, max_obs_length=500,
                        max_context_length=limit, topk=2)
    assert t.total_len <= limit
    assert t.done and t.termination in ("context_limit", "max_turns")
    text = dec(t.response_ids)
    # every appended observation is complete (never cut by the context limit)
    assert text.count("<information>") == text.count("</information>")
    if action == "nonsense":  # feedback is appended whole or not at all
        assert t.n_invalid - 1 <= text.count(INVALID_ACTION_FEEDBACK) <= t.n_invalid


# ---------------------------------------------------------------- 3. resume safety
def _cfg(tmp_path, **kw):
    return make_config("ppo", "smoke", {"output_root": str(tmp_path), **kw})


def _fake_checkpoint(cfg, step=2):
    d = Path(cfg.output_root) / cfg.name / "checkpoints" / f"step_{step}"
    d.mkdir(parents=True)
    (d / "state.json").write_text("{}")


def test_fresh_run_writes_config(tmp_path):
    cfg = _cfg(tmp_path)
    assert prepare_run_dir(cfg) is None
    assert json.loads((tmp_path / cfg.name / "config.json").read_text())["algo"] == "ppo"


def test_existing_dir_without_checkpoint_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    prepare_run_dir(cfg)
    (tmp_path / cfg.name / "metrics.jsonl").write_text("{}\n")
    with pytest.raises(RuntimeError, match="no complete checkpoint"):
        prepare_run_dir(cfg)


def test_resume_same_config_and_allowed_change(tmp_path):
    cfg = _cfg(tmp_path)
    prepare_run_dir(cfg)
    _fake_checkpoint(cfg)
    assert prepare_run_dir(cfg).name == "step_2"
    longer = _cfg(tmp_path, total_steps="10")
    assert prepare_run_dir(longer).name == "step_2"
    hist = [json.loads(line) for line in open(tmp_path / cfg.name / "config_history.jsonl")]
    assert hist[-1]["changes"] == {"total_steps": [2, 10]}


def test_resume_with_changed_hyperparameter_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    prepare_run_dir(cfg)
    _fake_checkpoint(cfg)
    with pytest.raises(RuntimeError, match="actor_lr"):
        prepare_run_dir(_cfg(tmp_path, actor_lr="3e-5"))
    with pytest.raises(RuntimeError, match="resume=false"):
        prepare_run_dir(_cfg(tmp_path, resume="false"))
    # the original config was not overwritten
    assert json.loads((tmp_path / cfg.name / "config.json").read_text())["actor_lr"] == cfg.actor_lr


def test_overwrite_starts_fresh(tmp_path):
    cfg = _cfg(tmp_path)
    prepare_run_dir(cfg)
    _fake_checkpoint(cfg)
    assert prepare_run_dir(_cfg(tmp_path, overwrite="true", actor_lr="3e-5")) is None
    assert not (tmp_path / cfg.name / "checkpoints").exists()


# ---------------------------------------------------------------- 4. retriever labelling
def test_mock_retriever_is_labelled_not_paper_comparable():
    info = describe_retriever(MockRetriever())
    assert info["kind"] == "mock" and info["paper_comparable"] is False


# ---------------------------------------------------------------- follow-ups from the PPO smoke run
def test_explained_variance_nan_for_constant_returns():
    import math

    from search_r1_lora.algorithms import explained_variance

    mask = torch.ones(2, 3)
    assert math.isnan(explained_variance(torch.randn(2, 3), torch.zeros(2, 3), mask))
    ret = torch.tensor([[0.0, 0, 0], [1, 1, 1]])
    assert explained_variance(ret.clone(), ret, mask) == 1.0


def test_critic_head_zero_initialised():
    from transformers import Qwen2ForTokenClassification

    critic = wrap_critic(Qwen2ForTokenClassification(_tiny_qwen_config()), TrainConfig())
    ids, am = _inputs()
    assert torch.count_nonzero(token_values(critic, ids, am)) == 0
    # the head is still trainable (modules_to_save copy)
    assert any(p.requires_grad for n, p in critic.named_parameters() if "score" in n)


def test_plan_partitions_items_into_sorted_minibatches():
    import types

    from search_r1_lora.trainer import Trainer

    items = [{"input_ids": [0] * n} for n in [5, 1, 9, 3, 7, 2, 8]]
    fake = types.SimpleNamespace(cfg=types.SimpleNamespace(updates_per_step=2, micro_batch_size=2))
    plan = Trainer._plan(fake, items)
    assert len(plan) == 2
    flat = [i for mb in plan for mi in mb for i in mi]
    assert sorted(flat) == list(range(len(items)))
    for mb in plan:
        lens = [len(items[i]["input_ids"]) for mi in mb for i in mi]
        assert lens == sorted(lens) and all(len(mi) <= 2 for mi in mb)
