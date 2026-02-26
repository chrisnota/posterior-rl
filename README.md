# posterior-rl

Self-contained posterior value-function research stack with:

- Transformer-VAE posterior modeling on `(observation, action, reward)` sequences.
- Infinite-data tabular rollout generation.
- Frozen-encoder latent-conditioned value head training.
- Baseline variance + oracle-value evaluation (`Var(G_t - b_t)`, oracle MSE/R2).

## Quickstart

```bash
conda env create -f environment.yml
conda activate posterior-rl
make install
make format
make test
```

## Train Stage 1 (Transformer VAE)

```bash
python -m posterior_rl.scripts.train_vae \
  --config posterior_rl/configs/transformer_vae_gridworld.yaml \
  --wandb-mode disabled
```

## Train Stage 2 (Value Head)

```bash
python -m posterior_rl.scripts.train_value \
  --config posterior_rl/configs/value_head_gridworld.yaml \
  --vae-checkpoint runs/transformer_vae_gridworld/<timestamp>/best.pt \
  --wandb-mode disabled
```

## Evaluate Variance

```bash
python -m posterior_rl.scripts.eval_variance \
  --config posterior_rl/configs/value_head_gridworld.yaml \
  --vae-checkpoint runs/transformer_vae_gridworld/<timestamp>/best.pt \
  --value-checkpoint runs/value_head_gridworld/<timestamp>/best.pt \
  --episodes 1024
```

This prints JSON metrics plus a compact `oracle_eval_summary` line with:
- `oracle_mse_post`
- `oracle_r2_post`
- `oracle_mse_reduction_post_vs_obs`
- `oracle_gap_closed_post_vs_obs`

## Oracle-Tuned Recipe (Current Best)

The current best sweep result vs oracle used:
- `training.max_steps=5000`
- `training.adaptive_kl_target=0.99`
- `value.max_steps=3000`

```bash
python -m posterior_rl.scripts.train_vae \
  --config posterior_rl/configs/transformer_vae_gridworld.yaml \
  --override training.max_steps=5000 \
  --override training.adaptive_kl_target=0.99 \
  --wandb-mode online

python -m posterior_rl.scripts.train_value \
  --config posterior_rl/configs/value_head_gridworld.yaml \
  --vae-checkpoint runs/transformer_vae_gridworld/<timestamp>/best.pt \
  --override value.max_steps=3000 \
  --wandb-mode online
```

Model-selection guidance:
- Primary: minimize `oracle_mse_post`
- Secondary: maximize `oracle_r2_post` and `oracle_gap_closed_post_vs_obs`
