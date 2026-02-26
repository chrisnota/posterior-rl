from __future__ import annotations

import torch


def masked_variance(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = x[mask]
    if valid.numel() == 0:
        return torch.zeros((), dtype=x.dtype, device=x.device)
    return torch.var(valid, unbiased=False)
