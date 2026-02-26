from __future__ import annotations

import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from posterior_rl.configs import ExperimentConfig
from posterior_rl.data import InfiniteTabularRolloutDataset, build_batch_from_episodes
from posterior_rl.envs.tabular.combined_gridworld import CombinedGridworld


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_run_dir(output_dir: str, experiment_name: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    path = Path(output_dir) / experiment_name / stamp
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_env(config: ExperimentConfig) -> CombinedGridworld:
    probs = config.env.latent_probs
    if config.env.variant_mode == "legacy2" and len(probs) >= 2:
        probs = probs[:2]
    return CombinedGridworld(
        variant_mode=config.env.variant_mode,
        horizon=config.env.horizon,
        timeout_penalty=config.env.timeout_penalty,
        latent_probs=probs,
    )


def build_dataloaders(config: ExperimentConfig) -> tuple[DataLoader, DataLoader]:
    env_train = build_env(config)
    env_eval = build_env(config)

    train_dataset = InfiniteTabularRolloutDataset(
        env_train,
        max_seq_len=config.data.max_seq_len,
        random_policy_epsilon=config.data.random_policy_epsilon,
        seed=config.training.seed,
    )
    eval_dataset = InfiniteTabularRolloutDataset(
        env_eval,
        max_seq_len=config.data.max_seq_len,
        random_policy_epsilon=config.data.random_policy_epsilon,
        seed=config.training.seed + 999,
    )

    def collate(episodes):
        return build_batch_from_episodes(episodes, max_seq_len=config.data.max_seq_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        collate_fn=collate,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        collate_fn=collate,
    )
    return train_loader, eval_loader
