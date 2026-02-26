from __future__ import annotations

import torch
from torch.distributions import Distribution, Normal, constraints, kl_divergence, register_kl


class SquashedGaussian(Distribution):
    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "eps": constraints.interval(0, 1),
    }
    support = constraints.interval(-1.0, 1.0)
    has_rsample = True

    def __init__(self, loc: torch.Tensor, scale: torch.Tensor, eps: float = 1e-4, validate_args=None):
        self.loc = loc
        self.scale = scale
        self.eps = torch.as_tensor(eps, device=loc.device, dtype=loc.dtype)
        self.normal = Normal(loc, scale, validate_args=validate_args)
        super().__init__(self.normal.batch_shape, validate_args=validate_args)

    def _squash(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.tanh(raw)

    def _unsquash(self, value: torch.Tensor) -> torch.Tensor:
        clamped = torch.clamp(value, -1 + self.eps, 1 - self.eps)
        return torch.arctanh(clamped)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        return self._squash(self.normal.sample(sample_shape))

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        return self._squash(self.normal.rsample(sample_shape))

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        raw = self._unsquash(value)
        log_prob = self.normal.log_prob(raw)
        jac = torch.log(1 - torch.tanh(raw).pow(2) + self.eps)
        return log_prob - jac


@register_kl(SquashedGaussian, SquashedGaussian)
def kl_squashed_gaussian(a: SquashedGaussian, b: SquashedGaussian) -> torch.Tensor:
    return kl_divergence(a.normal, b.normal)
