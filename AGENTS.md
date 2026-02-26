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

# Agent Rules

- Keep this file updated whenever commands or environment setup change.
- Do not run `make install` without an active conda environment.
- Prefer make targets over ad hoc commands so workflow stays standardized.
- Keep dependencies lightweight unless maintainers request otherwise.
