import torch

from search_r1_lora import algorithms as A


def test_grpo_advantages_and_zero_std():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    adv, st = A.grpo_advantages(r, [0, 0, 0, 1, 1, 1])
    assert adv[0] > 0 > adv[1]
    assert abs(adv[:3].sum()) < 1e-5
    assert st["grpo/zero_std_frac"] == 0.0
    adv, st = A.grpo_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]), [0, 0, 1, 1])
    assert st["grpo/zero_std_frac"] == 1.0 and torch.all(adv == 0)


def test_gae_skips_observation_tokens():
    # tokens: [gen, gen, obs, obs, gen]; terminal reward 1, gamma=lam=1, zero values
    mask = torch.tensor([[1.0, 1, 0, 0, 1]])
    rewards = torch.tensor([[0.0, 0, 5, 5, 1]])  # obs rewards must be ignored
    values = torch.tensor([[0.2, 0.4, 9.0, 9.0, 0.6]])
    adv, ret = A.gae_advantages(rewards, values * mask, mask, 1.0, 1.0)
    # with gamma=lam=1 the return of every generated token is the terminal reward
    assert torch.allclose(ret[0, [0, 1, 4]], torch.ones(3))
    assert ret[0, 2] == 0 and ret[0, 3] == 0 and adv[0, 2] == 0


def test_policy_loss_ratio_one_gradient():
    logp = torch.zeros(1, 4, requires_grad=True)
    mask = torch.tensor([[0.0, 1, 1, 0]])
    loss, st = A.policy_loss_terms(logp, torch.zeros(1, 4), torch.ones(1, 4), mask, 0.2)
    loss.backward()
    assert torch.equal(logp.grad, -mask)
    assert st["clipfrac_sum"] == 0


def test_kl_estimators():
    a, b = torch.tensor([-1.0]), torch.tensor([-1.0])
    assert A.kl_estimate(a, b, "low_var_kl").item() == 0
    assert A.kl_estimate(torch.tensor([-0.5]), b, "low_var_kl").item() > 0


def test_ppo_token_rewards_last_generated_token():
    mask = torch.tensor([[0.0, 1, 1, 0]])
    r = A.ppo_token_rewards(torch.tensor([1.0]), torch.zeros(1, 4), torch.zeros(1, 4), mask, 0.001)
    assert r.tolist() == [[0.0, 0.0, 1.0, 0.0]]
