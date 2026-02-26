from __future__ import annotations

import torch
from torch import nn


class OARTokenizer(nn.Module):
    def __init__(self, *, n_obs: int, n_actions: int, d_obs: int, d_act: int, d_rew: int, d_model: int):
        super().__init__()
        self.n_obs = int(n_obs)
        self.n_actions = int(n_actions)
        self.bos_action_id = int(n_actions)

        self.obs_embed = nn.Embedding(self.n_obs, d_obs)
        self.action_embed = nn.Embedding(self.n_actions + 1, d_act)
        self.reward_proj = nn.Linear(1, d_rew)
        self.token_proj = nn.Linear(d_obs + d_act + d_rew, d_model)

    def _encode(self, obs: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
        reward = rewards.unsqueeze(-1)
        obs_e = self.obs_embed(obs)
        act_e = self.action_embed(actions)
        rew_e = self.reward_proj(reward)
        return self.token_proj(torch.cat([obs_e, act_e, rew_e], dim=-1))

    def encode_encoder_tokens(self, obs: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
        return self._encode(obs, actions, rewards)

    def encode_decoder_context(
        self, obs: torch.Tensor, prev_actions: torch.Tensor, prev_rewards: torch.Tensor
    ) -> torch.Tensor:
        return self._encode(obs, prev_actions, prev_rewards)
