# posterior-rl

Self-contained posterior value-function research stack with:

- Transformer-VAE posterior modeling on `(observation, action, reward)` sequences.
- Infinite-data tabular rollout generation.
- Frozen-encoder latent-conditioned value head training.
- Baseline variance evaluation (`Var(G_t - b_t)`).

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
  --value-checkpoint runs/value_head_gridworld/<timestamp>/best.pt
```
