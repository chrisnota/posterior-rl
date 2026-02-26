from __future__ import annotations

from dataclasses import dataclass

import torch

from posterior_rl.data.infinite_rollouts import EpisodeSample


@dataclass
class EpisodeBatch:
    obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    returns: torch.Tensor
    mask: torch.Tensor
    latent_world: torch.Tensor


def build_batch_from_episodes(episodes: list[EpisodeSample], *, max_seq_len: int) -> EpisodeBatch:
    if not episodes:
        raise ValueError("episodes must be non-empty")

    batch_size = len(episodes)
    max_t = int(max_seq_len)

    obs = torch.zeros(batch_size, max_t, dtype=torch.long)
    actions = torch.zeros(batch_size, max_t, dtype=torch.long)
    rewards = torch.zeros(batch_size, max_t, dtype=torch.float32)
    dones = torch.zeros(batch_size, max_t, dtype=torch.bool)
    returns = torch.zeros(batch_size, max_t, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_t, dtype=torch.bool)
    latent_world = torch.zeros(batch_size, dtype=torch.long)

    for b, episode in enumerate(episodes):
        length = min(int(episode.obs.shape[0]), max_t)
        obs[b, :length] = episode.obs[:length]
        actions[b, :length] = episode.actions[:length]
        rewards[b, :length] = episode.rewards[:length]
        dones[b, :length] = episode.dones[:length]
        returns[b, :length] = episode.returns[:length]
        mask[b, :length] = True
        latent_world[b] = int(episode.latent_world)

    return EpisodeBatch(
        obs=obs,
        actions=actions,
        rewards=rewards,
        dones=dones,
        returns=returns,
        mask=mask,
        latent_world=latent_world,
    )
