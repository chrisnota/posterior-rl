from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    variant_mode: str = "paper4"
    horizon: int = 30
    timeout_penalty: float = -10.0
    latent_probs: list[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])


@dataclass
class DataConfig:
    batch_size: int = 64
    num_workers: int = 0
    prefetch_factor: int = 2
    max_seq_len: int = 30
    random_policy_epsilon: float = 1.0


@dataclass
class ModelConfig:
    n_obs: int = 25
    n_actions: int = 4
    d_model: int = 128
    d_obs: int = 32
    d_act: int = 16
    d_rew: int = 8
    latent_dim: int = 16
    nhead: int = 4
    encoder_layers: int = 3
    decoder_layers: int = 3
    ff_dim: int = 256
    dropout: float = 0.1
    log_std_min: float = -6.0
    log_std_max: float = 2.0
    rew_loss: str = "huber"
    w_obs: float = 1.0
    w_act: float = 1.0
    w_rew: float = 1.0


@dataclass
class TrainingConfig:
    seed: int = 0
    device: str = "auto"
    max_steps: int = 2000
    lr: float = 3e-4
    beta1: float = 0.99
    beta2: float = 0.99
    eps: float = 1e-8
    weight_decay: float = 0.0
    warmup: int = 0
    grad_clip: float = 1.0
    beta_kl: float = 0.01
    kl_warmup_steps: int = 500
    adaptive_kl: bool = True
    adaptive_kl_target: float = 0.995
    adaptive_kl_lr: float = 1.0
    adaptive_kl_min: float = 1e-5
    adaptive_kl_max: float = 1.0
    log_interval: int = 50
    eval_interval: int = 200
    save_interval: int = 500
    eval_batches: int = 8


@dataclass
class ValueConfig:
    max_steps: int = 1500
    lr: float = 3e-4
    beta1: float = 0.99
    beta2: float = 0.99
    eps: float = 1e-8
    weight_decay: float = 0.0
    warmup: int = 0
    grad_clip: float = 1.0
    stochastic_latent: bool = False
    finetune_trunk: bool = False
    loss: str = "huber"
    log_interval: int = 50
    eval_interval: int = 200
    save_interval: int = 500
    eval_batches: int = 8


@dataclass
class WandbConfig:
    enabled: bool = True
    mode: str = "online"
    entity: str | None = None
    project: str = "posterior-rl"
    group: str | None = None
    run_name: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class CheckpointConfig:
    output_dir: str = "runs"
    experiment_name: str = "transformer_vae_gridworld"
    resume_path: str | None = None
    save_best: bool = True


@dataclass
class ExperimentConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    value: ValueConfig = field(default_factory=ValueConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.env.variant_mode not in {"paper4", "legacy2"}:
            raise ValueError("env.variant_mode must be one of {'paper4', 'legacy2'}")
        if self.env.horizon <= 0:
            raise ValueError("env.horizon must be > 0")
        if self.data.batch_size <= 0:
            raise ValueError("data.batch_size must be > 0")
        if self.data.max_seq_len <= 0:
            raise ValueError("data.max_seq_len must be > 0")
        if self.model.n_obs <= 0 or self.model.n_actions <= 0:
            raise ValueError("model.n_obs and model.n_actions must be > 0")
        if self.model.d_model <= 0 or self.model.latent_dim <= 0:
            raise ValueError("model.d_model and model.latent_dim must be > 0")
        if self.training.max_steps <= 0:
            raise ValueError("training.max_steps must be > 0")
        if self.training.lr <= 0:
            raise ValueError("training.lr must be > 0")
        if not (0 < self.training.beta1 < 1):
            raise ValueError("training.beta1 must be in (0, 1)")
        if not (0 < self.training.beta2 < 1):
            raise ValueError("training.beta2 must be in (0, 1)")
        if self.training.eps <= 0:
            raise ValueError("training.eps must be > 0")
        if self.training.warmup < 0:
            raise ValueError("training.warmup must be >= 0")
        if self.value.max_steps <= 0:
            raise ValueError("value.max_steps must be > 0")
        if self.value.lr <= 0:
            raise ValueError("value.lr must be > 0")
        if not (0 < self.value.beta1 < 1):
            raise ValueError("value.beta1 must be in (0, 1)")
        if not (0 < self.value.beta2 < 1):
            raise ValueError("value.beta2 must be in (0, 1)")
        if self.value.eps <= 0:
            raise ValueError("value.eps must be > 0")
        if self.value.warmup < 0:
            raise ValueError("value.warmup must be >= 0")
        if self.training.beta_kl < 0.0:
            raise ValueError("training.beta_kl must be >= 0")
        if not (0.0 < self.training.adaptive_kl_target <= 1.0):
            raise ValueError("training.adaptive_kl_target must be in (0, 1]")
        if self.training.adaptive_kl_lr <= 0:
            raise ValueError("training.adaptive_kl_lr must be > 0")
        if self.training.adaptive_kl_min <= 0:
            raise ValueError("training.adaptive_kl_min must be > 0")
        if self.training.adaptive_kl_max <= 0:
            raise ValueError("training.adaptive_kl_max must be > 0")
        if self.training.adaptive_kl_min > self.training.adaptive_kl_max:
            raise ValueError("training.adaptive_kl_min must be <= training.adaptive_kl_max")
        if self.wandb.mode not in {"online", "offline", "disabled"}:
            raise ValueError("wandb.mode must be one of {'online','offline','disabled'}")


def _coerce_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered == "none" or lowered == "null":
        return None
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        pass
    if raw.startswith("[") and raw.endswith("]"):
        return yaml.safe_load(raw)
    return raw


def apply_overrides(config_dict: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    updated = dict(config_dict)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must be KEY=VALUE, got: {override}")
        key, value = override.split("=", 1)
        parts = key.split(".")
        cursor = updated
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = _coerce_value(value)
    return updated


def _from_mapping(payload: dict[str, Any]) -> ExperimentConfig:
    cfg = ExperimentConfig(
        env=EnvConfig(**payload.get("env", {})),
        data=DataConfig(**payload.get("data", {})),
        model=ModelConfig(**payload.get("model", {})),
        training=TrainingConfig(**payload.get("training", {})),
        value=ValueConfig(**payload.get("value", {})),
        wandb=WandbConfig(**payload.get("wandb", {})),
        checkpoint=CheckpointConfig(**payload.get("checkpoint", {})),
    )
    cfg.validate()
    return cfg


def load_experiment_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("Config file must decode to a mapping")
    if overrides:
        payload = apply_overrides(payload, overrides)
    return _from_mapping(payload)
