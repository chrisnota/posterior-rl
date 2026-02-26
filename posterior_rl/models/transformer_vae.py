from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Independent, kl_divergence

from posterior_rl.distributions import SquashedGaussian
from posterior_rl.models.tokenizers import OARTokenizer


@dataclass
class VAELossOutput:
    loss: torch.Tensor
    recon_loss: torch.Tensor
    kl_loss: torch.Tensor
    obs_ce: torch.Tensor
    action_ce: torch.Tensor
    reward_loss: torch.Tensor
    obs_acc: torch.Tensor
    action_acc: torch.Tensor


class TransformerVAE(nn.Module):
    def __init__(
        self,
        *,
        n_obs: int,
        n_actions: int,
        d_model: int,
        d_obs: int,
        d_act: int,
        d_rew: int,
        latent_dim: int,
        nhead: int,
        encoder_layers: int,
        decoder_layers: int,
        ff_dim: int,
        dropout: float,
        log_std_min: float,
        log_std_max: float,
    ):
        super().__init__()
        self.n_obs = int(n_obs)
        self.n_actions = int(n_actions)
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.tokenizer = OARTokenizer(
            n_obs=n_obs,
            n_actions=n_actions,
            d_obs=d_obs,
            d_act=d_act,
            d_rew=d_rew,
            d_model=d_model,
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=encoder_layers)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=decoder_layers)

        self.posterior_mu = nn.Linear(d_model, latent_dim)
        self.posterior_log_std = nn.Linear(d_model, latent_dim)

        self.prior_mu = nn.Parameter(torch.zeros(latent_dim))
        self.prior_log_std = nn.Parameter(torch.zeros(latent_dim))

        self.z_proj = nn.Linear(latent_dim, d_model)
        self.obs_head = nn.Linear(d_model, n_obs)
        self.action_head = nn.Linear(d_model, n_actions)
        self.reward_head = nn.Linear(d_model, 1)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def _build_prev_context(self, actions: torch.Tensor, rewards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prev_actions = torch.roll(actions, shifts=1, dims=1)
        prev_actions[:, 0] = self.tokenizer.bos_action_id

        prev_rewards = torch.roll(rewards, shifts=1, dims=1)
        prev_rewards[:, 0] = 0.0
        return prev_actions, prev_rewards

    def encode(
        self, obs: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        padding_mask = ~mask
        enc_tokens = self.tokenizer.encode_encoder_tokens(obs, actions, rewards)
        enc_hidden = self.encoder(enc_tokens, src_key_padding_mask=padding_mask)

        mu = self.posterior_mu(enc_hidden)
        log_std = torch.clamp(self.posterior_log_std(enc_hidden), self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        q = Independent(SquashedGaussian(mu, std), 1)

        prior_mu = self.prior_mu.view(1, 1, -1).expand_as(mu)
        prior_log_std = torch.clamp(self.prior_log_std, self.log_std_min, self.log_std_max)
        prior_std = torch.exp(prior_log_std).view(1, 1, -1).expand_as(mu)
        p = Independent(SquashedGaussian(prior_mu, prior_std), 1)

        return {
            "enc_hidden": enc_hidden,
            "posterior_mu": mu,
            "posterior_log_std": log_std,
            "prior_mu": prior_mu,
            "prior_log_std": prior_log_std.expand_as(mu),
            "q": q,
            "p": p,
        }

    def decode(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        latent: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        prev_actions, prev_rewards = self._build_prev_context(actions, rewards)
        ctx_tokens = self.tokenizer.encode_decoder_context(obs, prev_actions, prev_rewards)
        dec_input = ctx_tokens + self.z_proj(latent)

        seq_len = obs.shape[1]
        padding_mask = ~mask
        causal = self._causal_mask(seq_len, obs.device)
        dec_hidden = self.decoder(dec_input, mask=causal, src_key_padding_mask=padding_mask)

        return {
            "dec_hidden": dec_hidden,
            "obs_logits": self.obs_head(dec_hidden),
            "action_logits": self.action_head(dec_hidden),
            "reward_pred": self.reward_head(dec_hidden).squeeze(-1),
        }

    def forward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        mask: torch.Tensor,
        *,
        sample_posterior: bool = True,
    ) -> dict[str, torch.Tensor]:
        encoded = self.encode(obs, actions, rewards, mask)
        q = encoded["q"]

        if sample_posterior:
            latent = q.rsample()
        else:
            latent = torch.tanh(encoded["posterior_mu"])

        decoded = self.decode(obs, actions, rewards, latent, mask)
        return {**encoded, **decoded, "latent": latent}


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(value.dtype)
    return (value * mask_f).sum() / mask_f.sum().clamp_min(1.0)


def compute_vae_loss(
    outputs: dict[str, torch.Tensor],
    obs_target: torch.Tensor,
    action_target: torch.Tensor,
    reward_target: torch.Tensor,
    mask: torch.Tensor,
    *,
    beta_kl: float,
    rew_loss: str,
    w_obs: float,
    w_act: float,
    w_rew: float,
) -> VAELossOutput:
    obs_logits = outputs["obs_logits"]
    action_logits = outputs["action_logits"]
    reward_pred = outputs["reward_pred"]

    obs_ce = F.cross_entropy(obs_logits.reshape(-1, obs_logits.shape[-1]), obs_target.reshape(-1), reduction="none")
    obs_ce = obs_ce.reshape(obs_target.shape)

    action_ce = F.cross_entropy(
        action_logits.reshape(-1, action_logits.shape[-1]), action_target.reshape(-1), reduction="none"
    )
    action_ce = action_ce.reshape(action_target.shape)

    if rew_loss == "mse":
        rew = F.mse_loss(reward_pred, reward_target, reduction="none")
    elif rew_loss == "huber":
        rew = F.smooth_l1_loss(reward_pred, reward_target, reduction="none")
    else:
        raise ValueError(f"Unsupported rew_loss: {rew_loss}")

    kl = kl_divergence(outputs["q"], outputs["p"])

    mean_obs = _masked_mean(obs_ce, mask)
    mean_act = _masked_mean(action_ce, mask)
    mean_rew = _masked_mean(rew, mask)
    mean_kl = _masked_mean(kl, mask)

    recon = (w_obs * mean_obs) + (w_act * mean_act) + (w_rew * mean_rew)
    total = recon + (float(beta_kl) * mean_kl)

    obs_pred = torch.argmax(obs_logits, dim=-1)
    action_pred = torch.argmax(action_logits, dim=-1)
    obs_acc = _masked_mean((obs_pred == obs_target).to(torch.float32), mask)
    act_acc = _masked_mean((action_pred == action_target).to(torch.float32), mask)

    return VAELossOutput(
        loss=total,
        recon_loss=recon,
        kl_loss=mean_kl,
        obs_ce=mean_obs,
        action_ce=mean_act,
        reward_loss=mean_rew,
        obs_acc=obs_acc,
        action_acc=act_acc,
    )
