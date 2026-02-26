from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import time

import torch
from torch.utils.data import DataLoader

from posterior_rl.configs import ExperimentConfig
from posterior_rl.models import TransformerVAE, compute_vae_loss
from posterior_rl.optim import VAdam
from posterior_rl.tracking import WandbLogger
from posterior_rl.training.checkpointing import save_checkpoint
from posterior_rl.training.schedules import AdaptiveKLController, LinearKLSchedule


@dataclass
class TrainerState:
    step: int = 0
    best_metric: float = float("inf")


class VAETrainer:
    def __init__(self, *, model: TransformerVAE, config: ExperimentConfig, run_dir: str, logger: WandbLogger):
        self.config = config
        self.device = torch.device(self._resolve_device(config.training.device))
        self.model = model.to(self.device)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

        self.optimizer = VAdam(
            self.model.parameters(),
            lr=config.training.lr,
            betas=(config.training.beta1, config.training.beta2),
            eps=config.training.eps,
            weight_decay=config.training.weight_decay,
            warmup=config.training.warmup,
        )
        self.schedule = LinearKLSchedule(config.training.beta_kl, config.training.kl_warmup_steps)
        self.kl_controller = None
        if config.training.adaptive_kl:
            self.kl_controller = AdaptiveKLController(
                weight=config.training.beta_kl,
                target=config.training.adaptive_kl_target,
                lr=config.training.adaptive_kl_lr,
                minimum=config.training.adaptive_kl_min,
                maximum=config.training.adaptive_kl_max,
            )
        self.state = TrainerState()

    def _resolve_device(self, raw: str) -> str:
        if raw != "auto":
            return raw
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _prepare(self, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = batch.obs.to(self.device)
        act = batch.actions.to(self.device)
        rew = batch.rewards.to(self.device)
        mask = batch.mask.to(self.device)
        return obs, act, rew, mask

    def _beta_kl(self) -> float:
        if self.kl_controller is not None:
            return float(self.kl_controller.weight)
        return self.schedule.beta(self.state.step)

    def train_step(self, batch) -> dict[str, float]:
        self.model.train(True)
        obs, act, rew, mask = self._prepare(batch)

        beta_kl = self._beta_kl()
        outputs = self.model(obs, act, rew, mask, sample_posterior=True)
        loss = compute_vae_loss(
            outputs,
            obs,
            act,
            rew,
            mask,
            beta_kl=beta_kl,
            rew_loss=self.config.model.rew_loss,
            w_obs=self.config.model.w_obs,
            w_act=self.config.model.w_act,
            w_rew=self.config.model.w_rew,
        )

        self.optimizer.zero_grad()
        loss.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.grad_clip)
        self.optimizer.step()

        if self.kl_controller is not None:
            # Increase beta once reconstruction quality saturates (high accuracy).
            recon_acc = 0.5 * (float(loss.obs_acc.detach().item()) + float(loss.action_acc.detach().item()))
            # We use a one-sided schedule to avoid early collapse of beta to its minimum.
            # Once reconstruction reaches the target threshold, beta increases toward max.
            if recon_acc >= self.config.training.adaptive_kl_target:
                self.kl_controller.update(recon_acc)

        self.state.step += 1

        posterior_scale = torch.exp(outputs["posterior_log_std"]).mean()
        prior_scale = torch.exp(outputs["prior_log_std"]).mean()

        return {
            "loss": float(loss.loss.detach().item()),
            "recon_loss": float(loss.recon_loss.detach().item()),
            "kl_loss": float(loss.kl_loss.detach().item()),
            "beta_kl": float(beta_kl),
            "obs_ce": float(loss.obs_ce.detach().item()),
            "action_ce": float(loss.action_ce.detach().item()),
            "reward_loss": float(loss.reward_loss.detach().item()),
            "obs_acc": float(loss.obs_acc.detach().item()),
            "action_acc": float(loss.action_acc.detach().item()),
            "recon_acc": float(0.5 * (loss.obs_acc.detach().item() + loss.action_acc.detach().item())),
            "grad_norm": float(grad_norm.detach().item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm),
            "posterior_loc_abs": float(outputs["posterior_mu"].abs().mean().detach().item()),
            "posterior_scale": float(posterior_scale.detach().item()),
            "prior_loc_abs": float(outputs["prior_mu"].abs().mean().detach().item()),
            "prior_scale": float(prior_scale.detach().item()),
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, max_batches: int) -> dict[str, float]:
        self.model.train(False)

        totals: dict[str, float] = {
            "loss": 0.0,
            "recon_loss": 0.0,
            "kl_loss": 0.0,
            "obs_ce": 0.0,
            "action_ce": 0.0,
            "reward_loss": 0.0,
            "obs_acc": 0.0,
            "action_acc": 0.0,
        }
        count = 0

        for batch in loader:
            obs, act, rew, mask = self._prepare(batch)
            outputs = self.model(obs, act, rew, mask, sample_posterior=False)
            loss = compute_vae_loss(
                outputs,
                obs,
                act,
                rew,
                mask,
                beta_kl=self._beta_kl(),
                rew_loss=self.config.model.rew_loss,
                w_obs=self.config.model.w_obs,
                w_act=self.config.model.w_act,
                w_rew=self.config.model.w_rew,
            )
            totals["loss"] += float(loss.loss.item())
            totals["recon_loss"] += float(loss.recon_loss.item())
            totals["kl_loss"] += float(loss.kl_loss.item())
            totals["obs_ce"] += float(loss.obs_ce.item())
            totals["action_ce"] += float(loss.action_ce.item())
            totals["reward_loss"] += float(loss.reward_loss.item())
            totals["obs_acc"] += float(loss.obs_acc.item())
            totals["action_acc"] += float(loss.action_acc.item())
            count += 1
            if count >= max_batches:
                break

        if count == 0:
            empty = {k: 0.0 for k in totals}
            empty["recon_acc"] = 0.0
            return empty
        averaged = {k: v / float(count) for k, v in totals.items()}
        averaged["recon_acc"] = 0.5 * (averaged["obs_acc"] + averaged["action_acc"])
        return averaged

    def save(self, filename: str, *, metrics: dict[str, float]) -> Path:
        payload = {
            "model_state": self.model.state_dict(),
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

        while self.state.step < self.config.training.max_steps:
            batch = next(train_iter)
            train_metrics = self.train_step(batch)
            last_metrics = train_metrics

            if self.state.step % self.config.training.log_interval == 0:
                if self.logger.active:
                    self.logger.log_metrics(train_metrics, step=self.state.step, prefix="train")

            if self.state.step % self.config.training.eval_interval == 0:
                eval_metrics = self.evaluate(eval_loader, self.config.training.eval_batches)
                if self.logger.active:
                    self.logger.log_metrics(eval_metrics, step=self.state.step, prefix="val")
                selection = eval_metrics["recon_loss"]
                if selection < self.state.best_metric:
                    self.state.best_metric = selection
                    self.save("best.pt", metrics=eval_metrics)

            if self.state.step % self.config.training.save_interval == 0:
                self.save("latest.pt", metrics=train_metrics)

        final_path = self.save("final.pt", metrics=last_metrics)
        elapsed = time() - t0
        summary = {
            "step": float(self.state.step),
            "best_metric": float(self.state.best_metric),
            "final_loss": float(last_metrics.get("loss", 0.0)),
            "final_beta_kl": float(last_metrics.get("beta_kl", self._beta_kl())),
            "elapsed_sec": float(elapsed),
            "final_checkpoint": str(final_path),
        }
        if self.logger.active:
            self.logger.log_metrics(summary, step=self.state.step, prefix="summary")
            self.logger.log_artifact_file(name="vae-final", path=str(final_path))
        return summary
