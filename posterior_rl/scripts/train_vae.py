from __future__ import annotations

import argparse
import json
from pathlib import Path

from posterior_rl.configs import load_experiment_config
from posterior_rl.models import TransformerVAE
from posterior_rl.scripts.common import build_dataloaders, make_run_dir, set_seed
from posterior_rl.tracking import WandbLogger
from posterior_rl.training import VAETrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train transformer VAE on infinite tabular rollouts.")
    parser.add_argument(
        "--config",
        type=str,
        default="posterior_rl/configs/transformer_vae_gridworld.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override KEY=VALUE (can be provided multiple times)",
    )
    parser.add_argument("--wandb-mode", type=str, default=None, choices=["online", "offline", "disabled"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config, overrides=args.override)
    if args.wandb_mode is not None:
        cfg.wandb.mode = args.wandb_mode
    cfg.validate()

    set_seed(cfg.training.seed)
    run_dir = make_run_dir(cfg.checkpoint.output_dir, cfg.checkpoint.experiment_name)

    train_loader, eval_loader = build_dataloaders(cfg)

    model = TransformerVAE(
        n_obs=cfg.model.n_obs,
        n_actions=cfg.model.n_actions,
        d_model=cfg.model.d_model,
        d_obs=cfg.model.d_obs,
        d_act=cfg.model.d_act,
        d_rew=cfg.model.d_rew,
        latent_dim=cfg.model.latent_dim,
        nhead=cfg.model.nhead,
        encoder_layers=cfg.model.encoder_layers,
        decoder_layers=cfg.model.decoder_layers,
        ff_dim=cfg.model.ff_dim,
        dropout=cfg.model.dropout,
        log_std_min=cfg.model.log_std_min,
        log_std_max=cfg.model.log_std_max,
    )

    logger = WandbLogger.create(
        enabled=cfg.wandb.enabled,
        mode=cfg.wandb.mode,
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        group=cfg.wandb.group,
        run_name=cfg.wandb.run_name,
        tags=cfg.wandb.tags,
        run_dir=str(run_dir),
    )

    trainer = VAETrainer(model=model, config=cfg, run_dir=str(run_dir), logger=logger)
    summary = trainer.fit(train_loader, eval_loader)

    summary_path = Path(run_dir) / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    logger.close()


if __name__ == "__main__":
    main()
