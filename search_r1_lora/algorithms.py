"""Advantage estimators and losses (pure torch, unit-tested on CPU).

All per-token tensors are [B, L] aligned with input_ids, and `mask` is the loss mask
(1 = policy-generated token). Observation and padding tokens have mask 0 and never
contribute to any loss or statistic.
"""
from __future__ import annotations

import torch


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1)


def masked_whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean = masked_mean(x, mask)
    var = masked_mean((x - mean) ** 2, mask)
    return (x - mean) * torch.rsqrt(var + eps) * mask


def grpo_advantages(rewards: torch.Tensor, group_ids: list, eps: float = 1e-6) -> tuple[torch.Tensor, dict]:
    """Outcome-supervised GRPO: (r - mean_group) / (std_group + eps), one scalar per trajectory."""
    adv = torch.zeros_like(rewards)
    zero_std, variances = 0, []
    groups: dict = {}
    for i, g in enumerate(group_ids):
        groups.setdefault(g, []).append(i)
    for idx in groups.values():
        r = rewards[idx]
        std = r.std(unbiased=True) if len(idx) > 1 else torch.tensor(0.0)
        variances.append(r.var(unbiased=False).item())
        zero_std += int(std.item() < 1e-8)
        adv[idx] = (r - r.mean()) / (std + eps)
    stats = {"grpo/zero_std_frac": zero_std / max(len(groups), 1),
             "grpo/group_reward_var": sum(variances) / max(len(variances), 1)}
    return adv, stats


def gae_advantages(token_rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor,
                   gamma: float = 1.0, lam: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE over the policy-generated tokens only.

    Observation tokens are skipped: the 'next state' of the last token before an
    <information> block is the first generated token after it. Returns (advantages, returns),
    with advantages whitened over masked tokens (as in verl).
    """
    B, L = mask.shape
    lengths = mask.sum(1).long()
    T = int(lengths.max().item()) if B else 0
    pos = torch.zeros(B, max(T, 1), dtype=torch.long)
    valid = torch.zeros(B, max(T, 1), dtype=torch.bool)
    for b in range(B):
        idx = mask[b].nonzero(as_tuple=True)[0]
        pos[b, : len(idx)] = idx
        valid[b, : len(idx)] = True
    r = torch.gather(token_rewards, 1, pos) * valid
    v = torch.gather(values, 1, pos) * valid

    adv_c = torch.zeros_like(r)
    last = torch.zeros(B)
    for t in reversed(range(T)):
        next_v = v[:, t + 1] if t + 1 < T else torch.zeros(B)
        next_v = next_v * valid[:, t + 1] if t + 1 < T else next_v
        delta = r[:, t] + gamma * next_v - v[:, t]
        last = (delta + gamma * lam * last) * valid[:, t]
        adv_c[:, t] = last
    ret_c = adv_c + v

    adv = torch.zeros_like(values)
    ret = torch.zeros_like(values)
    adv.scatter_(1, pos, adv_c * valid)
    ret.scatter_(1, pos, ret_c * valid)
    adv = adv * mask
    ret = ret * mask
    return masked_whiten(adv, mask), ret


def kl_estimate(logp: torch.Tensor, ref_logp: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "k1":
        return logp - ref_logp
    if kind == "low_var_kl":  # k3, as in verl
        kl = (ref_logp - logp).clamp(-20, 20)
        return (kl.exp() - kl - 1).clamp(-10, 10)
    raise ValueError(kind)


def ppo_token_rewards(scores: torch.Tensor, logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor,
                      kl_coef: float) -> torch.Tensor:
    """Outcome score on the last generated token, minus a per-token k1 KL penalty (verl kl_ctrl)."""
    rewards = -kl_coef * kl_estimate(logp, ref_logp, "k1") * mask
    last = (mask * torch.arange(mask.shape[1])).argmax(1)
    rewards[torch.arange(mask.shape[0]), last] += scores
    return rewards


def policy_loss_terms(logp, old_logp, adv, mask, clip_ratio: float):
    """Sum (not mean) of the clipped PPO surrogate over masked tokens, plus stats."""
    ratio = (logp - old_logp).exp()
    loss1 = -adv * ratio
    loss2 = -adv * ratio.clamp(1 - clip_ratio, 1 + clip_ratio)
    loss = torch.maximum(loss1, loss2)
    with torch.no_grad():
        clipfrac = ((loss2 > loss1).float() * mask).sum()
        approx_kl = ((old_logp - logp) * mask).sum()
    return (loss * mask).sum(), {"clipfrac_sum": clipfrac.item(), "approx_kl_sum": approx_kl.item()}


def value_loss_terms(values, old_values, returns, mask, value_clip: float):
    clipped = old_values + (values - old_values).clamp(-value_clip, value_clip)
    loss = 0.5 * torch.maximum((values - returns) ** 2, (clipped - returns) ** 2)
    return (loss * mask).sum()


def explained_variance(values: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor,
                       min_var: float = 1e-6) -> float:
    """1 - Var(returns - values) / Var(returns); NaN when the returns are (almost) constant, e.g. a batch in
    which every reward is 0, where the ratio is dominated by a near-zero denominator and is meaningless."""
    var_r = masked_mean((returns - masked_mean(returns, mask)) ** 2, mask)
    if var_r.item() < min_var:
        return float("nan")
    resid = returns - values
    var_e = masked_mean((resid - masked_mean(resid, mask)) ** 2, mask)
    return float(1 - var_e / var_r)
