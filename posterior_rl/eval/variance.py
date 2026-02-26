from __future__ import annotations

from dataclasses import dataclass

import torch

from posterior_rl.data.collate import EpisodeBatch
from posterior_rl.envs.tabular.combined_gridworld import CombinedGridworld
from posterior_rl.eval.offline_metrics import masked_mse, masked_r2, masked_variance
from posterior_rl.models import TransformerVAE, ValueDecoder


@dataclass
class VarianceResult:
    var_g: float
    var_obs: float
    var_prior: float
    var_post: float
    var_oracle: float
    oracle_mse_obs: float
    oracle_mse_prior: float
    oracle_mse_post: float
    oracle_r2_obs: float
    oracle_r2_prior: float
    oracle_r2_post: float

    def to_dict(self) -> dict[str, float]:
        oracle_gap_den = max(self.var_obs - self.var_oracle, 1e-8)
        oracle_mse_obs_den = max(self.oracle_mse_obs, 1e-8)
        return {
            "var_g": self.var_g,
            "var_obs": self.var_obs,
            "var_prior": self.var_prior,
            "var_post": self.var_post,
            "var_oracle": self.var_oracle,
            "reduction_post_vs_obs": self.var_obs - self.var_post,
            "oracle_gap_closed_post_vs_obs": (self.var_obs - self.var_post) / oracle_gap_den,
            "oracle_mse_obs": self.oracle_mse_obs,
            "oracle_mse_prior": self.oracle_mse_prior,
            "oracle_mse_post": self.oracle_mse_post,
            "oracle_mse_reduction_post_vs_obs": (self.oracle_mse_obs - self.oracle_mse_post) / oracle_mse_obs_den,
            "oracle_r2_obs": self.oracle_r2_obs,
            "oracle_r2_prior": self.oracle_r2_prior,
            "oracle_r2_post": self.oracle_r2_post,
        }


def _world_is_prefix_compatible(
    *,
    obs_history: list[int],
    action_history: list[int],
    reward_history: list[float],
    done_history: list[bool],
    world,
    horizon: int,
    timeout_penalty: float,
) -> bool:
    state = world.initial_state
    done = False
    for t, action in enumerate(action_history):
        if done:
            pred_obs = int(world.encode_state(state))
            pred_reward = 0.0
            pred_done = True
        else:
            next_state = world._transition(state, int(action))
            pred_obs = int(world.encode_state(next_state))
            terminated = next_state == world.terminal_state
            pred_reward = float(world.rewards[next_state])
            pred_done = bool(terminated)
            if (not terminated) and (t + 1 >= horizon):
                pred_reward += float(timeout_penalty)
                pred_done = True
            state = next_state
            done = pred_done

        if pred_obs != int(obs_history[t]):
            return False
        if abs(pred_reward - float(reward_history[t])) > 1e-6:
            return False
        if bool(pred_done) != bool(done_history[t]):
            return False
    return True


def _normalize(weights: torch.Tensor) -> torch.Tensor:
    total = float(weights.sum().item())
    if total <= 0.0:
        return torch.ones_like(weights) / float(weights.numel())
    return weights / total


def _posterior_for_prefix(
    *,
    env: CombinedGridworld,
    obs_history: list[int],
    action_history: list[int],
    reward_history: list[float],
    done_history: list[bool],
) -> torch.Tensor:
    weights = torch.zeros(env.n_latents, dtype=torch.float32)
    prior = torch.as_tensor(env.latent_probs, dtype=torch.float32)
    for world_idx, world in enumerate(env.worlds):
        compatible = _world_is_prefix_compatible(
            obs_history=obs_history,
            action_history=action_history,
            reward_history=reward_history,
            done_history=done_history,
            world=world,
            horizon=env.horizon,
            timeout_penalty=env.timeout_penalty,
        )
        if compatible:
            weights[world_idx] = prior[world_idx]
    return _normalize(weights)


def _future_value_tables(env: CombinedGridworld) -> torch.Tensor:
    tables = []
    for world in env.worlds:
        table = torch.zeros((env.horizon + 1, world.n_obs), dtype=torch.float32)
        for steps_left in range(1, env.horizon + 1):
            for obs_id in range(world.n_obs):
                state = (obs_id // world.width, obs_id % world.width)
                if state == world.terminal_state:
                    table[steps_left, obs_id] = 0.0
                    continue

                expected = 0.0
                for action in range(env.n_actions):
                    next_state = world._transition(state, action)
                    reward = float(world.rewards[next_state])
                    terminated = next_state == world.terminal_state
                    if terminated:
                        future = 0.0
                    elif steps_left == 1:
                        future = float(env.timeout_penalty)
                    else:
                        next_obs_id = int(world.encode_state(next_state))
                        future = float(table[steps_left - 1, next_obs_id].item())
                    expected += reward + future
                table[steps_left, obs_id] = expected / float(env.n_actions)
        tables.append(table)
    return torch.stack(tables, dim=0)


def _oracle_value_targets(batch: EpisodeBatch, env: CombinedGridworld, device: torch.device) -> torch.Tensor:
    value_tables = _future_value_tables(env)
    oracle = torch.zeros_like(batch.returns, dtype=torch.float32)

    batch_size, _max_seq = batch.obs.shape
    for b in range(batch_size):
        valid_len = int(batch.mask[b].sum().item())
        if valid_len <= 0:
            continue
        obs_hist = [int(v) for v in batch.obs[b, :valid_len].tolist()]
        act_hist = [int(v) for v in batch.actions[b, :valid_len].tolist()]
        rew_hist = [float(v) for v in batch.rewards[b, :valid_len].tolist()]
        done_hist = [bool(v) for v in batch.dones[b, :valid_len].tolist()]

        for t in range(valid_len):
            posterior = _posterior_for_prefix(
                env=env,
                obs_history=obs_hist[: t + 1],
                action_history=act_hist[: t + 1],
                reward_history=rew_hist[: t + 1],
                done_history=done_hist[: t + 1],
            )
            reward_t = float(rew_hist[t])
            if done_hist[t]:
                oracle[b, t] = reward_t
                continue

            steps_remaining = max(0, int(env.horizon - (t + 1)))
            obs_t = int(obs_hist[t])
            future = torch.dot(posterior, value_tables[:, steps_remaining, obs_t]).item()
            oracle[b, t] = reward_t + float(future)

    return oracle.to(device=device)


@torch.no_grad()
def evaluate_baseline_variance(
    *,
    vae: TransformerVAE,
    value_model: ValueDecoder,
    batch: EpisodeBatch,
    device: torch.device,
    env: CombinedGridworld | None = None,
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

    encoded = vae.encode(obs, actions, rewards, mask)
    z_post = torch.tanh(encoded["posterior_mu"])

    prior_mu = torch.tanh(vae.prior_mu).view(1, 1, -1).expand_as(z_post)
    z_obs = torch.zeros_like(z_post)

    b_post = value_model(obs, actions, rewards, z_post, mask)
    b_prior = value_model(obs, actions, rewards, prior_mu, mask)
    b_obs = value_model(obs, actions, rewards, z_obs, mask)

    if env is None:
        # Backward-compatible fallback when oracle dynamics are not provided.
        oracle_pred = torch.zeros_like(returns)
        latent_world = batch.latent_world.to(device)
        table = {}
        for b in range(obs.shape[0]):
            for t in range(obs.shape[1]):
                if not bool(mask[b, t]):
                    continue
                key = (int(obs[b, t].item()), int(latent_world[b].item()))
                table.setdefault(key, []).append(float(returns[b, t].item()))
        for b in range(obs.shape[0]):
            for t in range(obs.shape[1]):
                if not bool(mask[b, t]):
                    continue
                key = (int(obs[b, t].item()), int(latent_world[b].item()))
                oracle_pred[b, t] = float(sum(table[key]) / len(table[key]))
    else:
        oracle_pred = _oracle_value_targets(batch=batch, env=env, device=device)

    var_g = masked_variance(returns, mask)
    var_obs = masked_variance(returns - b_obs, mask)
    var_prior = masked_variance(returns - b_prior, mask)
    var_post = masked_variance(returns - b_post, mask)
    var_oracle = masked_variance(returns - oracle_pred, mask)
    oracle_mse_obs = masked_mse(b_obs, oracle_pred, mask)
    oracle_mse_prior = masked_mse(b_prior, oracle_pred, mask)
    oracle_mse_post = masked_mse(b_post, oracle_pred, mask)
    oracle_r2_obs = masked_r2(b_obs, oracle_pred, mask)
    oracle_r2_prior = masked_r2(b_prior, oracle_pred, mask)
    oracle_r2_post = masked_r2(b_post, oracle_pred, mask)

    return VarianceResult(
        var_g=float(var_g.item()),
        var_obs=float(var_obs.item()),
        var_prior=float(var_prior.item()),
        var_post=float(var_post.item()),
        var_oracle=float(var_oracle.item()),
        oracle_mse_obs=float(oracle_mse_obs.item()),
        oracle_mse_prior=float(oracle_mse_prior.item()),
        oracle_mse_post=float(oracle_mse_post.item()),
        oracle_r2_obs=float(oracle_r2_obs.item()),
        oracle_r2_prior=float(oracle_r2_prior.item()),
        oracle_r2_post=float(oracle_r2_post.item()),
    )
