from __future__ import annotations

import argparse
import json
from pathlib import Path

from posterior_rl.configs import load_experiment_config
from posterior_rl.models import TransformerVAE, ValueDecoder
from posterior_rl.scripts.common import build_dataloaders, make_run_dir, set_seed
from posterior_rl.tracking import WandbLogger
from posterior_rl.training import ValueTrainer, load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train latent-conditioned value decoder using frozen VAE encoder.")
    parser.add_argument(
        "--config",
        type=str,
        default="posterior_rl/configs/value_head_gridworld.yaml",
        help="Path to YAML config",
    )
    parser.add_argument("--vae-checkpoint", type=str, required=True, help="Path to Stage-1 VAE checkpoint")
    parser.add_argument("--override", action="append", default=[], help="Config override KEY=VALUE")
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

    ckpt = load_checkpoint(args.vae_checkpoint)
    model_cfg = ckpt["config"]["model"]

    vae = TransformerVAE(
        n_obs=model_cfg["n_obs"],
        n_actions=model_cfg["n_actions"],
        d_model=model_cfg["d_model"],
        d_obs=model_cfg["d_obs"],
        d_act=model_cfg["d_act"],
        d_rew=model_cfg["d_rew"],
        latent_dim=model_cfg["latent_dim"],
        nhead=model_cfg["nhead"],
        encoder_layers=model_cfg["encoder_layers"],
        decoder_layers=model_cfg["decoder_layers"],
        ff_dim=model_cfg["ff_dim"],
        dropout=model_cfg["dropout"],
        log_std_min=model_cfg["log_std_min"],
        log_std_max=model_cfg["log_std_max"],
    )
    vae.load_state_dict(ckpt["model_state"])

    value_model = ValueDecoder(vae, finetune_trunk=cfg.value.finetune_trunk)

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

    trainer = ValueTrainer(vae=vae, value_model=value_model, config=cfg, run_dir=str(run_dir), logger=logger)
    summary = trainer.fit(train_loader, eval_loader)

    summary_path = Path(run_dir) / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    logger.close()


if __name__ == "__main__":
    main()
