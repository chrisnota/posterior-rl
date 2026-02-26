from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from posterior_rl.configs import ExperimentConfig
from posterior_rl.models import TransformerVAE, ValueDecoder
from posterior_rl.optim import VAdam
from posterior_rl.tracking import WandbLogger
from posterior_rl.training.checkpointing import save_checkpoint


@dataclass
class ValueTrainerState:
    step: int = 0
    best_metric: float = float("inf")


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(x.dtype)
    return (x * mask_f).sum() / mask_f.sum().clamp_min(1.0)


class ValueTrainer:
    def __init__(
        self,
        *,
        vae: TransformerVAE,
        value_model: ValueDecoder,
        config: ExperimentConfig,
        run_dir: str,
        logger: WandbLogger,
    ):
        self.config = config
        self.device = torch.device(self._resolve_device(config.training.device))
        self.vae = vae.to(self.device)
        self.value_model = value_model.to(self.device)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

        for param in self.vae.parameters():
            param.requires_grad = False
        self.vae.train(False)

        optim_params = [p for p in self.value_model.parameters() if p.requires_grad]
        self.optimizer = VAdam(
            optim_params,
            lr=config.value.lr,
            betas=(config.value.beta1, config.value.beta2),
            eps=config.value.eps,
            weight_decay=config.value.weight_decay,
            warmup=config.value.warmup,
        )

        self.state = ValueTrainerState()

    def _resolve_device(self, raw: str) -> str:
        if raw != "auto":
            return raw
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _prepare(self, batch):
        obs = batch.obs.to(self.device)
        actions = batch.actions.to(self.device)
        rewards = batch.rewards.to(self.device)
        returns = batch.returns.to(self.device)
        mask = batch.mask.to(self.device)
        return obs, actions, rewards, returns, mask

    def _latent(
        self, obs: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            encoded = self.vae.encode(obs, actions, rewards, mask)
            if self.config.value.stochastic_latent:
                latent = encoded["q"].rsample()
            else:
                latent = torch.tanh(encoded["posterior_mu"])
        return latent

    def _compute_metrics(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, loss: torch.Tensor
    ) -> dict[str, float]:
        mse = _masked_mean((pred - target) ** 2, mask)

        mask_f = mask.to(torch.float32)
        y = target[mask]
        y_hat = pred[mask]
        if y.numel() > 1:
            var_y = torch.var(y, unbiased=False)
            explained = 1.0 - (torch.var(y - y_hat, unbiased=False) / (var_y + 1e-8))
            corr = torch.corrcoef(torch.stack([y, y_hat], dim=0))[0, 1]
            if torch.isnan(corr):
                corr = torch.zeros((), device=pred.device)
        else:
            explained = torch.zeros((), device=pred.device)
            corr = torch.zeros((), device=pred.device)

        return {
            "loss": float(loss.detach().item()),
            "mse": float(mse.detach().item()),
            "explained_variance": float(explained.detach().item()),
            "corr_with_returns": float(corr.detach().item()),
            "valid_count": float(mask_f.sum().detach().item()),
        }

    def train_step(self, batch) -> dict[str, float]:
        self.value_model.train(True)
        obs, actions, rewards, returns, mask = self._prepare(batch)
        latent = self._latent(obs, actions, rewards, mask)
        pred = self.value_model(obs, actions, rewards, latent, mask)

        if self.config.value.loss == "mse":
            per = F.mse_loss(pred, returns, reduction="none")
        elif self.config.value.loss == "huber":
            per = F.smooth_l1_loss(pred, returns, reduction="none")
        else:
            raise ValueError(f"Unsupported value.loss: {self.config.value.loss}")
        loss = _masked_mean(per, mask)

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.value_model.parameters() if p.requires_grad], self.config.value.grad_clip
        )
        self.optimizer.step()

        self.state.step += 1
        metrics = self._compute_metrics(pred, returns, mask, loss)
        metrics["grad_norm"] = (
            float(grad_norm.detach().item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
        )
        return metrics

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, max_batches: int) -> dict[str, float]:
        self.value_model.train(False)
        totals = {
            "loss": 0.0,
            "mse": 0.0,
            "explained_variance": 0.0,
            "corr_with_returns": 0.0,
        }
        count = 0
        for batch in loader:
            obs, actions, rewards, returns, mask = self._prepare(batch)
            latent = self._latent(obs, actions, rewards, mask)
            pred = self.value_model(obs, actions, rewards, latent, mask)
            if self.config.value.loss == "mse":
                per = F.mse_loss(pred, returns, reduction="none")
            else:
                per = F.smooth_l1_loss(pred, returns, reduction="none")
            loss = _masked_mean(per, mask)
            metrics = self._compute_metrics(pred, returns, mask, loss)
            for key in totals:
                totals[key] += metrics[key]
            count += 1
            if count >= max_batches:
                break
        if count == 0:
            return {k: 0.0 for k in totals}
        return {k: v / float(count) for k, v in totals.items()}

    def save(self, filename: str, *, metrics: dict[str, float]) -> Path:
        payload = {
            "value_model_state": self.value_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": self.config.to_dict(),
            "step": self.state.step,
            "best_metric": self.state.best_metric,
            "metrics": metrics,
        }
        return save_checkpoint(self.run_dir / filename, payload)

    def fit(self, train_loader: DataLoader, eval_loader: DataLoader) -> dict[str, float]:
        if self.logger.active:
            self.logger.log_config(self.config.to_dict())

        train_iter = iter(train_loader)
        t0 = time()
        last_metrics: dict[str, float] = {}

        while self.state.step < self.config.value.max_steps:
            batch = next(train_iter)
            train_metrics = self.train_step(batch)
            last_metrics = train_metrics

            if self.state.step % self.config.value.log_interval == 0:
                if self.logger.active:
                    self.logger.log_metrics(train_metrics, step=self.state.step, prefix="train_value")

            if self.state.step % self.config.value.eval_interval == 0:
                eval_metrics = self.evaluate(eval_loader, self.config.value.eval_batches)
                if self.logger.active:
                    self.logger.log_metrics(eval_metrics, step=self.state.step, prefix="val_value")
                selection = eval_metrics["mse"]
                if selection < self.state.best_metric:
                    self.state.best_metric = selection
                    self.save("best.pt", metrics=eval_metrics)

            if self.state.step % self.config.value.save_interval == 0:
                self.save("latest.pt", metrics=train_metrics)

        final_path = self.save("final.pt", metrics=last_metrics)
        elapsed = time() - t0
        summary = {
            "step": float(self.state.step),
            "best_metric": float(self.state.best_metric),
            "final_loss": float(last_metrics.get("loss", 0.0)),
            "elapsed_sec": float(elapsed),
            "final_checkpoint": str(final_path),
        }
        if self.logger.active:
            self.logger.log_metrics(summary, step=self.state.step, prefix="summary_value")
            self.logger.log_artifact_file(name="value-final", path=str(final_path))
        return summary
