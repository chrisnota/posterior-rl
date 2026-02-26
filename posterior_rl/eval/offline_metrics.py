from __future__ import annotations

import torch


def masked_variance(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = x[mask]
    if valid.numel() == 0:
        return torch.zeros((), dtype=x.dtype, device=x.device)
    return torch.var(valid, unbiased=False)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = (pred - target)[mask]
    if valid.numel() == 0:
        return torch.zeros((), dtype=pred.dtype, device=pred.device)
    return (valid * valid).mean()


def masked_r2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid_target = target[mask]
    if valid_target.numel() <= 1:
        return torch.zeros((), dtype=target.dtype, device=target.device)
    var_target = torch.var(valid_target, unbiased=False)
    if torch.isclose(var_target, torch.zeros_like(var_target)):
        return torch.zeros((), dtype=target.dtype, device=target.device)
    residual_var = torch.var((target - pred)[mask], unbiased=False)
    return 1.0 - (residual_var / (var_target + 1e-8))
