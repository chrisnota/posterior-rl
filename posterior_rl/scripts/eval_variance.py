from __future__ import annotations

import argparse
import json

import torch

from posterior_rl.configs import load_experiment_config
from posterior_rl.data import build_batch_from_episodes
from posterior_rl.data.infinite_rollouts import InfiniteTabularRolloutDataset
from posterior_rl.eval import evaluate_baseline_variance
from posterior_rl.models import TransformerVAE, ValueDecoder
from posterior_rl.scripts.common import build_env, set_seed
from posterior_rl.training import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline variance metrics from trained checkpoints.")
    parser.add_argument(
        "--config",
        type=str,
        default="posterior_rl/configs/value_head_gridworld.yaml",
        help="Path to YAML config",
    )
    parser.add_argument("--vae-checkpoint", type=str, required=True)
    parser.add_argument("--value-checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--override", action="append", default=[])
    return parser.parse_args()


def _load_vae(path: str) -> TransformerVAE:
    ckpt = load_checkpoint(path)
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
    return vae


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config, overrides=args.override)
    set_seed(cfg.training.seed)

    vae = _load_vae(args.vae_checkpoint)
    value_model = ValueDecoder(vae, finetune_trunk=True)
    value_ckpt = load_checkpoint(args.value_checkpoint)
    value_model.load_state_dict(value_ckpt["value_model_state"])

    env = build_env(cfg)
    dataset = InfiniteTabularRolloutDataset(
        env,
        max_seq_len=cfg.data.max_seq_len,
        random_policy_epsilon=cfg.data.random_policy_epsilon,
        seed=cfg.training.seed + 333,
    )

    iterator = iter(dataset)
    episodes = [next(iterator) for _ in range(args.episodes)]
    batch = build_batch_from_episodes(episodes, max_seq_len=cfg.data.max_seq_len)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = evaluate_baseline_variance(vae=vae, value_model=value_model, batch=batch, device=device, env=env)
    metrics = result.to_dict()
    print(json.dumps(metrics, indent=2))
    print(
        "oracle_eval_summary: "
        f"oracle_mse_post={metrics['oracle_mse_post']:.6f}, "
        f"oracle_r2_post={metrics['oracle_r2_post']:.6f}, "
        f"oracle_mse_reduction_post_vs_obs={metrics['oracle_mse_reduction_post_vs_obs']:.6f}, "
        f"oracle_gap_closed_post_vs_obs={metrics['oracle_gap_closed_post_vs_obs']:.6f}"
    )


if __name__ == "__main__":
    main()
