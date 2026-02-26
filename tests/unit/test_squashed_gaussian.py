import torch
from torch.distributions import Independent, kl_divergence

from posterior_rl.distributions import SquashedGaussian


def test_sampling_range() -> None:
    dist = SquashedGaussian(torch.zeros(3), torch.ones(3))
    samples = dist.rsample((1000,))
    assert torch.all(samples <= 1.0)
    assert torch.all(samples >= -1.0)


def test_log_prob_finite_near_bounds() -> None:
    dist = SquashedGaussian(torch.zeros(2), torch.ones(2))
    values = torch.tensor([[0.999, -0.999], [0.5, -0.5]])
    log_prob = dist.log_prob(values)
    assert torch.isfinite(log_prob).all()


def test_kl_registered() -> None:
    qa = Independent(SquashedGaussian(torch.zeros(2), torch.ones(2)), 1)
    qb = Independent(SquashedGaussian(torch.zeros(2), torch.ones(2) * 1.5), 1)
    kl = kl_divergence(qa, qb)
    assert torch.isfinite(kl).all()
