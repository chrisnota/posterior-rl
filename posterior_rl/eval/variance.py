from __future__ import annotations

from dataclasses import dataclass

import torch

from posterior_rl.data.collate import EpisodeBatch
from posterior_rl.eval.offline_metrics import masked_variance
from posterior_rl.models import TransformerVAE, ValueDecoder


@dataclass
class VarianceResult:
    var_g: float
    var_obs: float
    var_prior: float
    var_post: float
    var_oracle: float

    def to_dict(self) -> dict[str, float]:
        return {
            "var_g": self.var_g,
            "var_obs": self.var_obs,
            "var_prior": self.var_prior,
            "var_post": self.var_post,
            "var_oracle": self.var_oracle,
            "reduction_post_vs_obs": self.var_obs - self.var_post,
        }


@torch.no_grad()
def evaluate_baseline_variance(
    *,
    vae: TransformerVAE,
    value_model: ValueDecoder,
    batch: EpisodeBatch,
    device: torch.device,
) -> VarianceResult:
    vae = vae.to(device)
    value_model = value_model.to(device)
    vae.train(False)
    value_model.train(False)

    obs = batch.obs.to(device)
    actions = batch.actions.to(device)
    rewards = batch.rewards.to(device)
    returns = batch.returns.to(device)
    mask = batch.mask.to(device)
    latent_world = batch.latent_world.to(device)

    encoded = vae.encode(obs, actions, rewards, mask)
    z_post = torch.tanh(encoded["posterior_mu"])

    prior_mu = torch.tanh(vae.prior_mu).view(1, 1, -1).expand_as(z_post)
    z_obs = torch.zeros_like(z_post)

    b_post = value_model(obs, actions, rewards, z_post, mask)
    b_prior = value_model(obs, actions, rewards, prior_mu, mask)
    b_obs = value_model(obs, actions, rewards, z_obs, mask)

    # Oracle table: mean return grouped by (obs_id, latent_world)
    table = {}
    for b in range(obs.shape[0]):
        for t in range(obs.shape[1]):
            if not bool(mask[b, t]):
                continue
            key = (int(obs[b, t].item()), int(latent_world[b].item()))
            table.setdefault(key, []).append(float(returns[b, t].item()))
    oracle_pred = torch.zeros_like(returns)
    for b in range(obs.shape[0]):
        for t in range(obs.shape[1]):
            if not bool(mask[b, t]):
                continue
            key = (int(obs[b, t].item()), int(latent_world[b].item()))
            oracle_pred[b, t] = float(sum(table[key]) / len(table[key]))

    var_g = masked_variance(returns, mask)
    var_obs = masked_variance(returns - b_obs, mask)
    var_prior = masked_variance(returns - b_prior, mask)
    var_post = masked_variance(returns - b_post, mask)
    var_oracle = masked_variance(returns - oracle_pred, mask)

    return VarianceResult(
        var_g=float(var_g.item()),
        var_obs=float(var_obs.item()),
        var_prior=float(var_prior.item()),
        var_post=float(var_post.item()),
        var_oracle=float(var_oracle.item()),
    )
