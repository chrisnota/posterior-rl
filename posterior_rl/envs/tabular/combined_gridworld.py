from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from posterior_rl.envs.tabular.gridworld import StepResult
from posterior_rl.envs.tabular.legacy_compat import make_legacy_worlds, make_paper_worlds


@dataclass
class EpisodePrefix:
    obs: list[int]
    actions: list[int]
    rewards: list[float]
    terminated: list[bool]
    truncated: list[bool]


class CombinedGridworld:
    """Hidden-world combiner environment for paper-style tabular experiments."""

    def __init__(
        self,
        *,
        variant_mode: str = "paper4",
        horizon: int = 30,
        timeout_penalty: float = -10.0,
        latent_probs: list[float] | None = None,
    ):
        if variant_mode not in {"paper4", "legacy2"}:
            raise ValueError("variant_mode must be one of {'paper4','legacy2'}")
        self.variant_mode = variant_mode
        self.worlds = make_paper_worlds() if variant_mode == "paper4" else make_legacy_worlds()
        self.horizon = int(horizon)
        self.timeout_penalty = float(timeout_penalty)

        n_worlds = len(self.worlds)
        if latent_probs is None:
            latent_probs = [1.0 / n_worlds] * n_worlds
        if len(latent_probs) != n_worlds:
            raise ValueError("latent_probs length must match number of worlds")
        probs = np.asarray(latent_probs, dtype=np.float64)
        if np.any(probs < 0):
            raise ValueError("latent_probs must be non-negative")
        probs_sum = probs.sum()
        if probs_sum <= 0:
            raise ValueError("latent_probs must sum to > 0")
        self.latent_probs = probs / probs_sum

        self.n_actions = self.worlds[0].n_actions
        self.n_obs = self.worlds[0].n_obs
        self.n_latents = n_worlds

        self._rng = np.random.default_rng(0)
        self._latent_world = 0
        self._step_count = 0
        self._done = False
        self._prefix = EpisodePrefix(obs=[], actions=[], rewards=[], terminated=[], truncated=[])
        self._consistent = np.ones(self.n_latents, dtype=np.float64)

    def seed(self, seed: int | None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

    def _normalize(self, weights: np.ndarray) -> np.ndarray:
        total = float(weights.sum())
        if total <= 0:
            return np.ones_like(weights, dtype=np.float64) / float(len(weights))
        return weights / total

    def reset(self, seed: int | None = None) -> tuple[int, dict]:
        self.seed(seed)
        self._latent_world = int(self._rng.choice(self.n_latents, p=self.latent_probs))
        self._step_count = 0
        self._done = False
        self._prefix = EpisodePrefix(obs=[], actions=[], rewards=[], terminated=[], truncated=[])

        observations = [world.reset() for world in self.worlds]
        chosen_obs = observations[self._latent_world]
        self._consistent = np.array([1.0 if obs == chosen_obs else 0.0 for obs in observations], dtype=np.float64)
        posterior = self._normalize(self._consistent)

        info = {
            "latent_world": self._latent_world,
            "posterior_prefix": posterior.copy(),
            "step": self._step_count,
            "state_coord": (chosen_obs // 5, chosen_obs % 5),
        }
        return int(chosen_obs), info

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        if self._done:
            raise RuntimeError("step() called after episode completion")

        action = int(action)
        self._step_count += 1

        results = []
        for world in self.worlds:
            if world.done:
                results.append(
                    StepResult(
                        obs_id=world.encode_state(world.state),
                        reward=0.0,
                        terminated=True,
                    )
                )
            else:
                results.append(world.step(action))
        chosen = results[self._latent_world]

        terminated = bool(chosen.terminated)
        truncated = False
        reward = float(chosen.reward)

        if not terminated and self._step_count >= self.horizon:
            truncated = True
            reward += self.timeout_penalty

        self._done = terminated or truncated

        for world_id, result in enumerate(results):
            compatible = (
                int(result.obs_id) == int(chosen.obs_id)
                and float(result.reward) == float(chosen.reward)
                and bool(result.terminated) == bool(chosen.terminated)
            )
            self._consistent[world_id] *= float(compatible)

        posterior = self._normalize(self._consistent)

        self._prefix.obs.append(int(chosen.obs_id))
        self._prefix.actions.append(action)
        self._prefix.rewards.append(float(reward))
        self._prefix.terminated.append(terminated)
        self._prefix.truncated.append(truncated)

        info = {
            "latent_world": self._latent_world,
            "posterior_prefix": posterior.copy(),
            "step": self._step_count,
            "state_coord": (chosen.obs_id // 5, chosen.obs_id % 5),
        }
        return int(chosen.obs_id), float(reward), terminated, truncated, info

    def compute_posterior_from_prefix(
        self,
        obs_history: list[int],
        action_history: list[int],
        reward_history: list[float],
        terminated_history: list[bool],
        truncated_history: list[bool],
    ) -> np.ndarray:
        """Oracle posterior over hidden worlds given full prefix history."""
        compatible = np.zeros(self.n_latents, dtype=np.float64)
        for world_idx, world in enumerate(self.worlds):
            world.reset()
            is_valid = True
            for t, action in enumerate(action_history):
                result = world.step(action)
                term = bool(result.terminated)
                trunc = False
                reward = float(result.reward)
                if (not term) and (t + 1 >= self.horizon):
                    trunc = True
                    reward += self.timeout_penalty

                if (
                    int(result.obs_id) != int(obs_history[t])
                    or float(reward) != float(reward_history[t])
                    or term != bool(terminated_history[t])
                    or trunc != bool(truncated_history[t])
                ):
                    is_valid = False
                    break
                if term or trunc:
                    break
            compatible[world_idx] = 1.0 if is_valid else 0.0
        return self._normalize(compatible)
