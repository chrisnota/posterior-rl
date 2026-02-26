# Posterior-RL Transformer VAE Design Overview

## 1. Objective

Build a self-contained implementation of posterior value estimation with transformers, following the Posterior Value Functions paper and your requested workflow:

1. Train a transformer-VAE on `(observation, action, reward)` trajectories.
2. Use a transformer encoder posterior `q(z_t | trajectory)` with per-timestep squashed-Gaussian latents.
3. Use a decoder conditioned on `(observation_t, action_{t-1}, reward_{t-1})` to reconstruct/predict `(observation_t, action_t, reward_t)` autoregressively.
4. Use a learnable input-free prior `p(z_t)` (shared params, independent dimensions).
5. Train in an infinite-data regime via on-the-fly environment rollout generation.
6. Freeze encoder, then train a value decoder head to predict return-to-go from latent-conditioned state.
7. Track experiments with WandB.

## 2. Sources Studied

This design is grounded in:

- Paper PDFs in this repo:
  - `docs/nota21a.pdf`
  - `docs/nota21a-supp.pdf`
- Kinesis sequence-model reference recipe:
  - `/home/cnota/Projects/familiars/kinesis/kinesis/sequence_models/`
  - Key files used: `config.py`, `data.py`, `lstm_vae.py`, `trainer.py`, `logging.py`, `checkpoints.py`, `scripts/train.py`, docs under `sequence_models/docs/`
- Legacy posterior RL tabular environment implementation:
  - `/home/cnota/Projects/posterior/posterior-rl-legacy/prl/tabular/`
  - Key files used: `envs/gridworld*.py`, `envs/combiner.py`, `envs/combined_gridworld.py`, `runner.py`, tabular policy/critic classes
  - Experiment wiring in `slurm/gridworld/main.py`

## 3. Design Principles

1. Preserve the kinesis sequence-model operational recipe:
   - Dataclass config blocks
   - Trainer object with `train_step`, `evaluate`, `fit`
   - Timestamped run dirs
   - `best.pt` / `latest.pt` / `final.pt`
   - WandB logger abstraction
2. Replace recurrent model core with transformer architecture.
3. Keep everything self-contained in this repo (no runtime dependency on `kinesis` internals).
4. Start with the tabular gridworld domain from the paper/legacy code before scaling up.
5. Explicitly support infinite data generation (IterableDataset / rollout stream).

## 4. Environment Plan (Paper-First, Legacy-Compatible)

### 4.1 Canonical environment

Implement a modernized `CombinedGridworld` matching the paper setup:

- Episode sampled from one of four hidden gridworld variants (latent world ID).
- 5x5 coordinates, deterministic transitions, obstacles vary by world.
- Action space: `{down, up, right, left}` (size 4).
- Start state fixed at `(0, 0)`.
- Terminal goal fixed at `(4, 4)`.
- Episode timeout at 30 steps with timeout penalty `-10`.
- Reward structure follows paper setup (including world-specific penalties/goal reward).

### 4.2 Compatibility mode

Legacy code currently comments out worlds 3 and 4 in `combined_gridworld.py` and effectively trains on 2 worlds. We will support:

- `env.variant_mode="paper4"` (default; four worlds)
- `env.variant_mode="legacy2"` (parity mode)

### 4.3 API

Use a minimal Gymnasium-like API:

- `reset(seed=None) -> obs, info`
- `step(action) -> obs, reward, terminated, truncated, info`

`info` contains:

- `latent_world` (hidden ID, for diagnostics only)
- `posterior_prefix` (oracle posterior over worlds given prefix, optional for eval)

## 5. Data Pipeline (Infinite Data Regime)

### 5.1 Trajectory representation

At each timestep `t` store:

- `o_t`: observed state ID (0..24)
- `a_t`: action ID (0..3)
- `r_t`: reward scalar
- `done_t`: termination flag

Derived targets:

- `G_t = sum_{k=t}^{T-1} r_k` (undiscounted return-to-go, matching paper convention)

### 5.2 Online generator

Implement `InfiniteTabularRolloutDataset` (IterableDataset):

- Continuously samples episodes from `CombinedGridworld`.
- Uses behavior policy for coverage:
  - default: random policy
  - optional: epsilon-greedy around learned policy later
- Emits padded batches with masks:
  - `obs[B,T]`, `act[B,T]`, `rew[B,T]`, `done[B,T]`, `mask[B,T]`, `returns[B,T]`

### 5.3 Collation and masks

- `mask[b,t]=1` for valid timesteps; `0` for padding.
- Losses and metrics always mask padded steps.
- Max horizon default `T=30`.

## 6. Model Architecture

## 6.1 Tokenization and context

Define per-step tuple:

- Encoder input token uses current tuple `x_t = (o_t, a_t, r_t)`.
- Decoder context token uses `c_t = (o_t, a_{t-1}, r_{t-1})`.

Implementation details:

- `obs_embed`: `nn.Embedding(n_obs, d_obs)`
- `act_embed`: `nn.Embedding(n_actions + 1, d_act)` (`+1` for BOS/NULL previous action)
- `rew_proj`: `nn.Linear(1, d_rew)` (scalar reward projection)
- Concatenate and project to `d_model` with `token_proj`.

## 6.2 Encoder (TransformerEncoder)

- Non-causal self-attention over full sequence with padding mask.
- Output hidden `h_t`.
- Posterior head per timestep:
  - `mu_t = W_mu h_t`
  - `log_sigma_t = clamp(W_logsigma h_t, min, max)`
- Posterior distribution:
  - `q_t = Independent(SquashedGaussian(mu_t, exp(log_sigma_t)), 1)`

This gives hindsight-enabled per-timestep latents from full trajectory context.

## 6.3 Learnable input-free prior

Per your request, prior has no inputs:

- Trainable parameters:
  - `prior_mu` with shape `[latent_dim]`
  - `prior_log_sigma` with shape `[latent_dim]`
- Shared across all timesteps and samples.
- Prior distribution for every step:
  - `p_t = Independent(SquashedGaussian(prior_mu, exp(prior_log_sigma)), 1)`

KL uses the same practical approach as kinesis:

- Use KL between underlying Gaussians (stable and efficient), while sampling from squashed form.

## 6.4 Decoder (TransformerDecoder-style causal block)

Input to decoder at each `t`:

- Context token embedding from `c_t`
- Plus latent injection from `z_t`

Latent injection design:

- `z_proj = Linear(latent_dim, d_model)`
- Decoder input token = `context_embed + z_proj(z_t)`

Decoder uses causal mask to preserve autoregressive semantics.

## 6.5 Output heads

From decoder hidden `d_t`, predict:

- `obs_logits_t` over observation IDs
- `act_logits_t` over action IDs
- `rew_pred_t` scalar reward (regression)

Rationale:

- Observations/actions are discrete in tabular domain.
- Reward is simple scalar and generalizes cleanly to future non-tabular settings.

## 6.6 VAE loss

Per valid timestep:

- `L_obs = CE(obs_logits_t, o_t)`
- `L_act = CE(act_logits_t, a_t)`
- `L_rew = Huber(rew_pred_t, r_t)` (or MSE toggle)
- `L_kl = KL(q_t || p_t)`

Total:

- `L = mean_masked( w_obs*L_obs + w_act*L_act + w_rew*L_rew + beta_kl*L_kl )`

KL scheduling:

- Start with linear warmup + optional adaptive controller (kinesis-style constraint model port).

## 7. Stage 1 Training: Transformer-VAE

### 7.1 Loop

For each training step:

1. Sample online batch of episodes.
2. Build encoder tokens `x_t` and decoder context `c_t`.
3. Encoder produces `q_t`; sample `z_t = q_t.rsample()`.
4. Decoder predicts `o_t, a_t, r_t`.
5. Compute masked recon + KL losses.
6. Backprop and optimizer step.
7. Log metrics to WandB.
8. Save checkpoints by interval and best selection rule.

### 7.2 Metrics

Log at minimum:

- `train/loss`, `train/recon_loss`, `train/kl_loss`, `train/beta_kl`
- `train/obs_ce`, `train/action_ce`, `train/reward_loss`
- `train/obs_acc`, `train/action_acc`
- `train/grad_norm`
- posterior/prior stats: mean abs loc, mean scale

Validation (optional fixed-seed eval batches):

- same metrics prefixed `val/*`

Checkpoint selection metric:

- default `val/recon_loss` (fallback `train/recon_loss` if no val stream)

## 8. Stage 2 Training: Latent-Conditioned Value Network

### 8.1 Objective

Predict return-to-go `G_t` using posterior latent and decoder context.

### 8.2 Initialization path

1. Load best Stage-1 checkpoint.
2. Freeze encoder parameters.
3. Initialize value decoder trunk from pretrained decoder trunk.
4. Replace reconstruction heads with value head:
   - `value_head: Linear(d_model, 1)`

### 8.3 Inputs and target

- Inputs: `c_t` and latent summary from encoder posterior.
- Latent for value:
  - default deterministic: `z_t = tanh(mu_t)` (lower variance)
  - optional stochastic: `z_t ~ q_t`
- Target: Monte Carlo undiscounted return-to-go `G_t`.

Loss:

- `L_value = mean_masked( Huber(v_t, G_t) )`

### 8.4 Training policy

- Freeze encoder always.
- Decoder trunk options:
  - `frozen` (probe latent quality)
  - `finetune_trunk` (default after probe)

Metrics:

- `value/mse`, `value/huber`, `value/explained_variance`
- `value/corr_with_returns`

## 9. Baseline and Variance Evaluation

Core paper-aligned evaluation:

- Estimate variance of advantage estimator under different baselines:
  - `Var(G_t - b_t)`

Planned baselines:

1. `b_obs`: value from observation/context without hindsight latent.
2. `b_prior`: value using prior sample/mean instead of posterior latent.
3. `b_post`: value using encoder posterior latent (our method).
4. `b_oracle`: oracle posterior baseline using true latent world ID (upper bound diagnostic).

Report:

- Mean over timesteps/episodes
- Per-timestep curves
- Relative reduction vs `b_obs`

This directly tests whether learned posterior latents reduce estimator variance.

## 10. Repository Module Layout

Planned structure:

```text
posterior_rl/
  configs/
    base.py
    transformer_vae_gridworld.yaml
    value_head_gridworld.yaml
  envs/
    tabular/
      gridworld.py
      combined_gridworld.py
      legacy_compat.py
  data/
    infinite_rollouts.py
    collate.py
  distributions/
    squashed_gaussian.py
  models/
    tokenizers.py
    transformer_vae.py
    value_decoder.py
  training/
    vae_trainer.py
    value_trainer.py
    checkpointing.py
    schedules.py
  eval/
    variance.py
    offline_metrics.py
  tracking/
    wandb_logger.py
  scripts/
    train_vae.py
    train_value.py
    eval_variance.py
tests/
  unit/
  integration/
```

## 11. Config and CLI Contract

Use kinesis-style dataclass config sections:

- `DataConfig`
- `EnvConfig`
- `ModelConfig`
- `TrainingConfig`
- `WandbConfig`
- `CheckpointConfig`
- top-level `ExperimentConfig`

CLI scripts:

- `python -m posterior_rl.scripts.train_vae --config ...`
- `python -m posterior_rl.scripts.train_value --config ... --resume <vae_ckpt>`
- `python -m posterior_rl.scripts.eval_variance --config ... --checkpoint <value_ckpt>`

WandB defaults:

- `project=posterior-rl`
- mode `online|offline|disabled`

## 12. Testing Plan

### 12.1 Unit tests

- Tokenization shapes and BOS handling for `(a_{t-1}, r_{t-1})`.
- SquashedGaussian sampling and KL finite checks.
- Encoder/decoder masking correctness.
- Prior broadcast semantics (input-free prior applied per timestep).
- Loss masking (padding not counted).

### 12.2 Integration tests

- Infinite rollout generator returns valid batches.
- Short VAE train smoke run reduces reconstruction loss.
- Stage-1 checkpoint load and Stage-2 head swap works.
- Variance evaluator produces finite metrics for all baselines.

### 12.3 Reproducibility tests

- Fixed seed gives reproducible short-run metrics within tolerance.

## 13. Milestones

### Milestone 0: Environment + data stream

- Implement `paper4` combined gridworld + `legacy2` mode.
- Implement infinite online rollout dataset and masked batch collation.

### Milestone 1: Stage-1 transformer VAE

- Implement model, trainer, checkpoints, WandB.
- Achieve stable reconstruction on tabular trajectories.

### Milestone 2: Stage-2 value head

- Freeze encoder, transplant decoder trunk, train return head.
- Validate return prediction quality (MSE, explained variance).

### Milestone 3: Variance reduction report

- Compute `Var(G_t - b_t)` for `obs/prior/posterior/oracle`.
- Confirm posterior baseline reduction over observation/prior baselines.

## 14. Important Implementation Notes

1. Self-contained requirement:
   - Reimplement needed utilities locally (`SquashedGaussian`, KL helpers, checkpoint helpers, minimal WandB logger).
   - Do not import `kinesis.*` in runtime code.
2. Legacy environment caveat:
   - Legacy `CombinedGridworld()` currently uses only two worlds; paper mode must restore four-world setup.
3. Sequence masking:
   - Keep strict masked loss semantics to avoid padded tail bias.
4. Stage separation:
   - Stage 1 learns latent posterior; Stage 2 evaluates value utility from that latent.
5. Evaluation honesty:
   - Keep oracle latent baseline strictly diagnostic; never feed oracle latent into training model.

## 15. Immediate Next Implementation Step

Implement Milestone 0 first (`env + infinite rollout dataset`) because all later stages depend on stable, well-tested trajectory generation and masking.
