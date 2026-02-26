from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer


class VAdam(Optimizer):
    """Variance Adam optimizer mirroring the kinesis sequence-model implementation."""

    def __init__(self, params, lr=1e-3, betas=(0.99, 0.99), eps=1e-8, weight_decay=0.0, warmup=0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if warmup < 0:
            raise ValueError(f"Invalid warmup value: {warmup}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, warmup=warmup)
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            warmup = group["warmup"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data.float()
                if grad.is_sparse:
                    raise RuntimeError("VAdam does not support sparse gradients")

                p_data_fp32 = p.data.float()
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p_data_fp32)
                    state["exp_var"] = (grad**2).float()
                else:
                    err_squared = (state["exp_avg"] - grad) ** 2
                    state["exp_avg"].mul_(beta1).add_(grad, alpha=1 - beta1)
                    state["exp_var"].mul_(beta2).add_(err_squared, alpha=1 - beta2)

                state["step"] += 1
                denom = state["exp_var"].sqrt() + eps

                if warmup > state["step"]:
                    scheduled_lr = 1e-8 + state["step"] * lr / warmup
                else:
                    scheduled_lr = lr

                if weight_decay != 0:
                    p_data_fp32.add_(p_data_fp32, alpha=-weight_decay * scheduled_lr)

                p_data_fp32.addcdiv_(state["exp_avg"], denom, value=-scheduled_lr)
                p.data.copy_(p_data_fp32)

        return loss
