from __future__ import annotations

import copy

import torch
from torch import nn

from posterior_rl.models.transformer_vae import TransformerVAE


class ValueDecoder(nn.Module):
    def __init__(self, vae: TransformerVAE, *, finetune_trunk: bool = False):
        super().__init__()
        self.tokenizer = copy.deepcopy(vae.tokenizer)
        self.decoder = copy.deepcopy(vae.decoder)
        self.z_proj = copy.deepcopy(vae.z_proj)
        self.value_head = nn.Linear(vae.d_model, 1)

        if not finetune_trunk:
            for module in (self.tokenizer, self.decoder, self.z_proj):
                for param in module.parameters():
                    param.requires_grad = False

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def _build_prev_context(
        self, actions: torch.Tensor, rewards: torch.Tensor, bos_action_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_actions = torch.roll(actions, shifts=1, dims=1)
        prev_actions[:, 0] = bos_action_id
        prev_rewards = torch.roll(rewards, shifts=1, dims=1)
        prev_rewards[:, 0] = 0.0
        return prev_actions, prev_rewards

    def forward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        latent: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        prev_actions, prev_rewards = self._build_prev_context(actions, rewards, self.tokenizer.bos_action_id)
        ctx = self.tokenizer.encode_decoder_context(obs, prev_actions, prev_rewards)
        decoder_input = ctx + self.z_proj(latent)
        dec_h = self.decoder(
            decoder_input,
            mask=self._causal_mask(obs.shape[1], obs.device),
            src_key_padding_mask=~mask,
        )
        return self.value_head(dec_h).squeeze(-1)
