import math
from pathlib import Path

import torch

from posterior_rl.configs import ExperimentConfig
from posterior_rl.data.collate import EpisodeBatch
from posterior_rl.models import TransformerVAE
from posterior_rl.tracking.wandb_logger import WandbLogger
from posterior_rl.training.vae_trainer import VAETrainer


class RecorderController:
    def __init__(self, weight: float):
        self.weight = weight
        self.last_value = None

    def update(self, value: float) -> float:
        self.last_value = float(value)
        return self.weight


def test_vae_trainer_adaptive_kl_uses_recon_accuracy(tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    cfg.training.adaptive_kl = True
    cfg.training.adaptive_kl_target = 1e-6
    cfg.training.max_steps = 1
    cfg.training.grad_clip = 1.0

    model = TransformerVAE(
        n_obs=cfg.model.n_obs,
        n_actions=cfg.model.n_actions,
        d_model=32,
        d_obs=8,
        d_act=8,
        d_rew=4,
        latent_dim=6,
        nhead=4,
        encoder_layers=1,
        decoder_layers=1,
        ff_dim=64,
        dropout=0.0,
        log_std_min=cfg.model.log_std_min,
        log_std_max=cfg.model.log_std_max,
    )

    trainer = VAETrainer(model=model, config=cfg, run_dir=str(tmp_path), logger=WandbLogger(run=None))
    trainer.kl_controller = RecorderController(weight=cfg.training.beta_kl)

    batch = EpisodeBatch(
        obs=torch.randint(0, cfg.model.n_obs, (4, 8), dtype=torch.long),
        actions=torch.randint(0, cfg.model.n_actions, (4, 8), dtype=torch.long),
        rewards=torch.randn(4, 8),
        dones=torch.zeros(4, 8, dtype=torch.bool),
        returns=torch.zeros(4, 8),
        mask=torch.ones(4, 8, dtype=torch.bool),
        latent_world=torch.zeros(4, dtype=torch.long),
    )

    metrics = trainer.train_step(batch)
    assert trainer.kl_controller.last_value is not None
    assert math.isclose(trainer.kl_controller.last_value, metrics["recon_acc"], rel_tol=1e-6, abs_tol=1e-6)
