from pathlib import Path

from torch.utils.data import DataLoader

from posterior_rl.configs import ExperimentConfig
from posterior_rl.data import InfiniteTabularRolloutDataset, build_batch_from_episodes
from posterior_rl.envs.tabular.combined_gridworld import CombinedGridworld
from posterior_rl.models import TransformerVAE, ValueDecoder
from posterior_rl.tracking.wandb_logger import WandbLogger
from posterior_rl.training import VAETrainer, ValueTrainer


def _loaders(cfg: ExperimentConfig):
    env1 = CombinedGridworld(variant_mode="legacy2", horizon=8)
    env2 = CombinedGridworld(variant_mode="legacy2", horizon=8)
    ds1 = InfiniteTabularRolloutDataset(env1, max_seq_len=8, seed=10)
    ds2 = InfiniteTabularRolloutDataset(env2, max_seq_len=8, seed=20)

    def collate(episodes):
        return build_batch_from_episodes(episodes, max_seq_len=8)

    train_loader = DataLoader(ds1, batch_size=8, collate_fn=collate)
    eval_loader = DataLoader(ds2, batch_size=8, collate_fn=collate)
    return train_loader, eval_loader


def test_vae_and_value_trainers_smoke(tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    cfg.env.variant_mode = "legacy2"
    cfg.data.batch_size = 8
    cfg.data.max_seq_len = 8
    cfg.training.max_steps = 4
    cfg.training.eval_interval = 2
    cfg.training.save_interval = 2
    cfg.training.log_interval = 1
    cfg.training.eval_batches = 1
    cfg.wandb.enabled = False
    cfg.wandb.mode = "disabled"

    train_loader, eval_loader = _loaders(cfg)

    model = TransformerVAE(
        n_obs=25,
        n_actions=4,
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
        log_std_min=-6.0,
        log_std_max=2.0,
    )
    logger = WandbLogger(run=None)
    vae_trainer = VAETrainer(model=model, config=cfg, run_dir=str(tmp_path / "vae"), logger=logger)
    vae_summary = vae_trainer.fit(train_loader, eval_loader)
    assert vae_summary["step"] == 4

    value_cfg = ExperimentConfig()
    value_cfg.env.variant_mode = "legacy2"
    value_cfg.data.batch_size = 8
    value_cfg.data.max_seq_len = 8
    value_cfg.value.max_steps = 4
    value_cfg.value.eval_interval = 2
    value_cfg.value.save_interval = 2
    value_cfg.value.log_interval = 1
    value_cfg.value.eval_batches = 1
    value_cfg.wandb.enabled = False
    value_cfg.wandb.mode = "disabled"

    value_train_loader, value_eval_loader = _loaders(value_cfg)
    value_model = ValueDecoder(model, finetune_trunk=False)
    value_trainer = ValueTrainer(
        vae=model,
        value_model=value_model,
        config=value_cfg,
        run_dir=str(tmp_path / "value"),
        logger=logger,
    )
    value_summary = value_trainer.fit(value_train_loader, value_eval_loader)
    assert value_summary["step"] == 4
