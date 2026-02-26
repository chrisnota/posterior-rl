from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset

from posterior_rl.data.policies import RandomPolicy
from posterior_rl.envs.tabular.combined_gridworld import CombinedGridworld


@dataclass
class EpisodeSample:
    obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    returns: torch.Tensor
    latent_world: int


class InfiniteTabularRolloutDataset(IterableDataset[EpisodeSample]):
    """Infinite online trajectory generator for tabular environments."""

    def __init__(
        self,
        env: CombinedGridworld,
        *,
        max_seq_len: int,
        random_policy_epsilon: float = 1.0,
        seed: int = 0,
    ):
        self.env = env
        self.max_seq_len = int(max_seq_len)
        self.policy = RandomPolicy(env.n_actions, epsilon=random_policy_epsilon)
        self.seed = int(seed)

    def _roll_episode(self, rng: np.random.Generator) -> EpisodeSample:
        obs0, info = self.env.reset(seed=int(rng.integers(0, 2**31 - 1)))

        obs: list[int] = []
        actions: list[int] = []
        rewards: list[float] = []
        dones: list[bool] = []

        current_obs = int(obs0)
        for _ in range(self.max_seq_len):
            action = self.policy.act(current_obs, rng)
            next_obs, reward, terminated, truncated, _info = self.env.step(action)

            obs.append(int(next_obs))
            actions.append(int(action))
            rewards.append(float(reward))
            dones.append(bool(terminated or truncated))

            current_obs = int(next_obs)
            if terminated or truncated:
                break

        returns = []
        running = 0.0
        for reward in reversed(rewards):
            running += float(reward)
            returns.append(running)
        returns.reverse()

        return EpisodeSample(
            obs=torch.as_tensor(obs, dtype=torch.long),
            actions=torch.as_tensor(actions, dtype=torch.long),
            rewards=torch.as_tensor(rewards, dtype=torch.float32),
            dones=torch.as_tensor(dones, dtype=torch.bool),
            returns=torch.as_tensor(returns, dtype=torch.float32),
            latent_world=int(info["latent_world"]),
        )

    def __iter__(self) -> Iterator[EpisodeSample]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else int(worker_info.id)
        base_seed = self.seed + (worker_id * 100_003)
        rng = np.random.default_rng(base_seed)
        while True:
            yield self._roll_episode(rng)
