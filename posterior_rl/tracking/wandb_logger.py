from __future__ import annotations

from numbers import Number
from pathlib import Path
from typing import Any

try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None


class WandbLogger:
    def __init__(self, run=None):
        self._run = run

    @classmethod
    def create(
        cls,
        *,
        enabled: bool,
        mode: str,
        project: str,
        entity: str | None,
        group: str | None,
        run_name: str | None,
        tags: list[str],
        run_dir: str,
    ) -> "WandbLogger":
        if not enabled or mode == "disabled":
            return cls(run=None)
        if wandb is None:
            raise RuntimeError("wandb is not installed but wandb logging was enabled")

        Path(run_dir).mkdir(parents=True, exist_ok=True)
        run = wandb.init(
            mode=mode,
            project=project,
            entity=entity,
            group=group,
            name=run_name,
            tags=tags,
            dir=run_dir,
            job_type="train",
        )
        return cls(run=run)

    @property
    def active(self) -> bool:
        return self._run is not None

    def log_config(self, config: dict[str, Any]) -> None:
        if self.active:
            self._run.config.update(config, allow_val_change=True)

    def log_metrics(self, metrics: dict[str, Any], *, step: int, prefix: str) -> None:
        if not self.active:
            return
        payload = {}
        for key, value in metrics.items():
            if isinstance(value, (str, bool)):
                coerced = value
            elif isinstance(value, Number):
                coerced = float(value)
            else:
                try:
                    coerced = float(value)
                except (TypeError, ValueError):
                    coerced = str(value)
            payload[f"{prefix}/{key}"] = coerced
        self._run.log(payload, step=int(step))

    def log_artifact_file(self, *, name: str, path: str) -> None:
        if not self.active:
            return
        artifact = wandb.Artifact(name=name, type="model")
        artifact.add_file(path)
        self._run.log_artifact(artifact)

    def close(self) -> None:
        if self.active:
            self._run.finish()
