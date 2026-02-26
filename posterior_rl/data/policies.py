from __future__ import annotations

import numpy as np


class RandomPolicy:
    def __init__(self, n_actions: int, epsilon: float = 1.0):
        self.n_actions = int(n_actions)
        self.epsilon = float(epsilon)

    def act(self, _obs: int, _rng: np.random.Generator) -> int:
        return int(_rng.integers(0, self.n_actions))
