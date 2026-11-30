"""Policy / critic construction, batching and memory-lean log-prob computation."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def _lora_config(cfg, task_type: str, **extra):
    from peft import LoraConfig

    return LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=list(cfg.lora_target_modules), task_type=task_type, **extra)


def disable_dropout(model) -> int:
    """Set p=0 on every nn.Dropout (LoRA dropout, the token-classification head's default p=0.1, ...).

    Old log-probs / values are computed in eval() mode and updates run in train() mode (gradient
    checkpointing only works with model.training=True). Without dropout both modes compute the same
    function, so the PPO ratio is exactly 1 and new == old values before the first update."""
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
            n += 1
    return n


def wrap_policy(base, cfg, adapter_path: str | None = None):
    from peft import PeftModel, get_peft_model

    model = (PeftModel.from_pretrained(base, adapter_path, is_trainable=True) if adapter_path
             else get_peft_model(base, _lora_config(cfg, "CAUSAL_LM")))
    disable_dropout(model)
    return model


def wrap_critic(base, cfg, adapter_path: str | None = None):
    from peft import PeftModel, get_peft_model

    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    else:
        # Zero-init the value head so V(s)=0 at the start (returns are in [0, 1]); with the default random
        # init the initial values are ~±3 and the clipped critic gradient needs many steps to undo that.
        with torch.no_grad():
            base.score.weight.zero_()
            if base.score.bias is not None:
                base.score.bias.zero_()
        model = get_peft_model(base, _lora_config(cfg, "TOKEN_CLS", modules_to_save=["score"]))
    disable_dropout(model)
    return model


def _prep(model, cfg):
    model.config.use_cache = False
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def load_policy(cfg, adapter_path: str | None = None):
    """bf16 base + LoRA adapter (adapter weights are upcast to fp32 by PEFT); dropout disabled."""
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                device_map="cuda")
    return wrap_policy(_prep(base, cfg), cfg, adapter_path)


def load_critic(cfg, adapter_path: str | None = None):
    """Separate base copy with a scalar token head (verl-style critic) + LoRA; head fully trainable;
    dropout disabled (Qwen2ForTokenClassification defaults to p=0.1 before the head)."""
    from transformers import AutoModelForTokenClassification

    base = AutoModelForTokenClassification.from_pretrained(cfg.model_id, num_labels=1, dtype=torch.bfloat16,
                                                           attn_implementation="sdpa", device_map="cuda")
    base.config.pad_token_id = base.config.pad_token_id or base.config.eos_token_id
    return wrap_critic(_prep(base, cfg), cfg, adapter_path)


def param_counts(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total, "trainable_frac": trainable / total}


def collate(items: list[dict], pad_id: int, keys: tuple[str, ...] = ()) -> dict:
    """Right-pad full sequences. Each item has 'input_ids' and 'loss_mask' (same length) plus optional
    per-token float tensors named in `keys`."""
    L = max(len(it["input_ids"]) for it in items)
    B = len(items)
    out = {"input_ids": torch.full((B, L), pad_id, dtype=torch.long),
           "attention_mask": torch.zeros(B, L, dtype=torch.long),
           "loss_mask": torch.zeros(B, L, dtype=torch.float32)}
    for k in keys:
        out[k] = torch.zeros(B, L, dtype=torch.float32)
    for i, it in enumerate(items):
        n = len(it["input_ids"])
        out["input_ids"][i, :n] = torch.as_tensor(it["input_ids"])
        out["attention_mask"][i, :n] = 1
        out["loss_mask"][i, :n] = torch.as_tensor(it["loss_mask"], dtype=torch.float32)
        for k in keys:
            out[k][i, :n] = torch.as_tensor(it[k], dtype=torch.float32)
    return out


def _chunk_logp(hidden: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor, temperature: float):
    logits = (hidden @ weight.T).float() / temperature
    return torch.gather(logits.log_softmax(-1), -1, targets.unsqueeze(-1)).squeeze(-1)


def _chunk_entropy(hidden, weight, temperature):
    logits = (hidden @ weight.T).float() / temperature
    p = logits.softmax(-1)
    return -(p * logits.log_softmax(-1)).sum(-1)


def token_logprobs(peft_causal_lm, input_ids, attention_mask, temperature: float = 1.0, chunk: int = 512,
                   with_entropy: bool = False):
    """[B, L] log p(x_t | x_<t) (position 0 is 0). Never materialises the full [B, L, V] logits:
    the LM head runs in sequence chunks, each re-computed in backward via checkpointing."""
    lm = peft_causal_lm.get_base_model()
    hidden = lm.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    weight = lm.lm_head.weight
    h, tgt = hidden[:, :-1], input_ids[:, 1:]
    parts, ents = [], []
    for s in range(0, h.shape[1], chunk):
        hc, tc = h[:, s:s + chunk], tgt[:, s:s + chunk]
        if torch.is_grad_enabled():
            parts.append(checkpoint(_chunk_logp, hc, tc, weight, temperature, use_reentrant=False))
        else:
            parts.append(_chunk_logp(hc, tc, weight, temperature))
            if with_entropy:
                ents.append(_chunk_entropy(hc, weight, temperature))
    zeros = torch.zeros(input_ids.shape[0], 1, device=input_ids.device)
    logp = torch.cat([zeros, torch.cat(parts, 1)], 1)
    if with_entropy:
        return logp, torch.cat([zeros, torch.cat(ents, 1)], 1)
    return logp


def token_values(critic, input_ids, attention_mask):
    """[B, L] value of the state *before* token t (shifted so values[t] pairs with logp[t])."""
    out = critic(input_ids=input_ids, attention_mask=attention_mask).logits[..., 0].float()
    zeros = torch.zeros(input_ids.shape[0], 1, device=input_ids.device)
    return torch.cat([zeros, out[:, :-1]], 1)
