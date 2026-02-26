from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Figure2State:
    obs: str
    reward: float
    terminated: bool


class Figure2POMDP:
    """Figure-2 toy POMDP from the paper.

    Dynamics:
    - start at o0
    - forced transition to o1 with hidden z in {z1, z2} (50/50)
    - terminal reward distribution depends on z:
      z1 -> {-100, 0} with 50/50
      z2 -> {0, +100} with 50/50
    """

    def __init__(self):
        self.n_actions = 1
        self.n_latents = 2

        self._rng = np.random.default_rng(0)
        self._latent = 0
        self._state = "o0"
        self._done = False

        self.z_prior = np.array([0.5, 0.5], dtype=np.float64)

    @property
    def state(self) -> str:
        return self._state

    @property
    def done(self) -> bool:
        return self._done

    def seed(self, seed: int | None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

    def reset(self, seed: int | None = None) -> tuple[str, dict]:
        self.seed(seed)
        self._latent = int(self._rng.choice([0, 1], p=self.z_prior))
        self._state = "o0"
        self._done = False
        info = {
            "latent_world": self._latent,
            "posterior_prefix": self.z_prior.copy(),
        }
        return self._state, info

    def _sample_terminal_reward(self) -> float:
        if self._latent == 0:
            return float(self._rng.choice([-100.0, 0.0]))
        return float(self._rng.choice([0.0, 100.0]))

    def step(self, action: int) -> tuple[str | None, float, bool, bool, dict]:
        if self._done:
            raise RuntimeError("step() called after termination")
        if int(action) != 0:
            raise ValueError("Figure2POMDP has one valid action: 0")

        if self._state == "o0":
            self._state = "o1"
            info = {
                "latent_world": self._latent,
                "posterior_prefix": self.z_prior.copy(),
            }
            return self._state, 0.0, False, False, info

        if self._state != "o1":
            raise RuntimeError(f"Invalid state {self._state}")

        reward = self._sample_terminal_reward()
        self._done = True
        if self._latent == 0:
            posterior = np.array([1.0, 0.0], dtype=np.float64) if reward == -100.0 else self.z_prior.copy()
        else:
            posterior = np.array([0.0, 1.0], dtype=np.float64) if reward == 100.0 else self.z_prior.copy()
        info = {
            "latent_world": self._latent,
            "posterior_prefix": posterior,
        }
        return None, reward, True, False, info
