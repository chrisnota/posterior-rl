# Overview

This repo is for posterior value function research and implementation with modern transformer-era RL tooling.

# Environment

- Use the conda environment `posterior-rl`.
- Create it with `conda env create -f environment.yml` (or `conda create --name posterior-rl python=3.11`).
- Activate it before any repo commands: `conda activate posterior-rl`.
- Run `make install` after activation to install the package and dev tooling.

# Primary Commands

- `make install` installs editable package + dev dependencies.
- `make format` runs `isort`, `black`, and `flake8`.
- `make test` runs the full pytest suite.
- `make test-unit` / `make test-integration` / `make test-fast` run targeted test slices.
- `make test-cov` emits terminal + XML coverage reports.
- Stage-1 training (VAE):
  - `python -m posterior_rl.scripts.train_vae --config posterior_rl/configs/transformer_vae_gridworld.yaml`
- Stage-2 training (value head):
  - `python -m posterior_rl.scripts.train_value --config posterior_rl/configs/value_head_gridworld.yaml --vae-checkpoint <path>`
- Variance evaluation:
  - `python -m posterior_rl.scripts.eval_variance --config posterior_rl/configs/value_head_gridworld.yaml --vae-checkpoint <path> --value-checkpoint <path> --episodes 1024`
- Oracle-tuned training overrides (current best from sweep):
  - Stage-1: `--override training.max_steps=5000 --override training.adaptive_kl_target=0.99`
  - Stage-2: `--override value.max_steps=3000`
- Oracle selection metrics (from eval output):
  - prioritize lower `oracle_mse_post`, then higher `oracle_r2_post` and `oracle_gap_closed_post_vs_obs`

# Agent Rules

- Keep this file updated whenever commands or environment setup change.
- Do not run `make install` without an active conda environment.
- Prefer make targets over ad hoc commands so workflow stays standardized.
- Keep dependencies lightweight unless maintainers request otherwise.
- Use `--wandb-mode disabled` for local smoke tests unless explicitly running tracked experiments.
- Always commit and push your changes when you are done with a requested implementation task.
