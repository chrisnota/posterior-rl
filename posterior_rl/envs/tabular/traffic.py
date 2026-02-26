from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrafficState:
    obs: str
    reward: float
    terminated: bool


class TrafficPOMDP:
    """Traffic environment from the paper/legacy tabular setup.

    Hidden latent z in {0,1,2,3} corresponds to:
      0: (TrafficA, TrafficB)
      1: (TrafficA, NoTrafficB)
      2: (NoTrafficA, TrafficB)
      3: (NoTrafficA, NoTrafficB)
    """

    def __init__(self):
        self.n_actions = 2
        self.n_latents = 4
        self.z_init_dist = np.array([0.05, 0.45, 0.05, 0.45], dtype=np.float64)

        self.z_dist_road_a_traffic = np.array([0.1, 0.9, 0.0, 0.0], dtype=np.float64)
        self.z_dist_road_a_clear = np.array([0.0, 0.0, 0.1, 0.9], dtype=np.float64)
        self.z_dist_road_b_traffic = np.array([0.5, 0.0, 0.5, 0.0], dtype=np.float64)
        self.z_dist_road_b_clear = np.array([0.0, 0.5, 0.0, 0.5], dtype=np.float64)

        self._rng = np.random.default_rng(0)
        self._latent = 0
        self._state = "Home"
        self._done = False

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
        self._state = "Home"
        self._done = False
        self._latent = int(self._rng.choice([0, 1, 2, 3], p=self.z_init_dist))
        info = {
            "latent_world": self._latent,
            "posterior_prefix": self.z_init_dist.copy(),
        }
        return self._state, info

    def _posterior_for_intermediate_state(self) -> np.ndarray:
        if self._state == "RoadA,TrafficA":
            return self.z_dist_road_a_traffic
        if self._state == "RoadA,NoTrafficA":
            return self.z_dist_road_a_clear
        if self._state == "RoadB,TrafficB":
            return self.z_dist_road_b_traffic
        if self._state == "RoadB,NoTrafficB":
            return self.z_dist_road_b_clear
        if self._state == "Home":
            return self.z_init_dist
        raise RuntimeError(f"Invalid state {self._state}")

    def step(self, action: int) -> tuple[str | None, float, bool, bool, dict]:
        if self._done:
            raise RuntimeError("step() called after termination")

        action = int(action)
        if action not in {0, 1}:
            raise ValueError(f"Invalid action {action}")

        if self._state == "Home":
            if action == 0:
                if self._latent in {0, 1}:
                    self._state = "RoadA,TrafficA"
                else:
                    self._state = "RoadA,NoTrafficA"
            else:
                if self._latent in {0, 2}:
                    self._state = "RoadB,TrafficB"
                else:
                    self._state = "RoadB,NoTrafficB"

            posterior = self._posterior_for_intermediate_state().copy()
            info = {"latent_world": self._latent, "posterior_prefix": posterior}
            return self._state, 0.0, False, False, info

        self._done = True
        if self._state == "RoadA,TrafficA":
            reward = -1.0
        elif self._state == "RoadA,NoTrafficA":
            reward = 1.0
        elif self._state == "RoadB,TrafficB":
            reward = -2.0
        elif self._state == "RoadB,NoTrafficB":
            reward = 0.0
        else:
            raise RuntimeError(f"Invalid state {self._state}")

        posterior = self._posterior_for_intermediate_state().copy()
        info = {"latent_world": self._latent, "posterior_prefix": posterior}
        return None, float(reward), True, False, info

    def posterior_from_history(self, states: list[str]) -> np.ndarray:
        if "RoadA,TrafficA" in states:
            return self.z_dist_road_a_traffic.copy()
        if "RoadA,NoTrafficA" in states:
            return self.z_dist_road_a_clear.copy()
        if "RoadB,TrafficB" in states:
            return self.z_dist_road_b_traffic.copy()
        if "RoadB,NoTrafficB" in states:
            return self.z_dist_road_b_clear.copy()
        if "Home" in states:
            return self.z_init_dist.copy()
        raise ValueError(f"Invalid state history: {states}")
