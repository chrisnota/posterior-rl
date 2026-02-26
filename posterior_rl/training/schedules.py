from __future__ import annotations

import math


class LinearKLSchedule:
    def __init__(self, beta_final: float, warmup_steps: int):
        self.beta_final = float(beta_final)
        self.warmup_steps = max(0, int(warmup_steps))

    def beta(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return self.beta_final
        frac = min(1.0, float(step + 1) / float(self.warmup_steps))
        return self.beta_final * frac


class AdaptiveKLController:
    def __init__(self, *, weight: float, target: float, lr: float, minimum: float, maximum: float):
        self.weight = float(weight)
        self.target = float(target)
        self.lr = float(lr)
        self.minimum = float(minimum)
        self.maximum = float(maximum)

    def update(self, kl_value: float) -> float:
        err = float(kl_value) - self.target
        self.weight *= math.exp(self.lr * err)
        self.weight = max(self.minimum, min(self.maximum, self.weight))
        return self.weight
