import torch

from posterior_rl.models import TransformerVAE, compute_vae_loss


def _make_model() -> TransformerVAE:
    return TransformerVAE(
        n_obs=25,
        n_actions=4,
        d_model=64,
        d_obs=16,
        d_act=8,
        d_rew=4,
        latent_dim=8,
        nhead=4,
        encoder_layers=2,
        decoder_layers=2,
        ff_dim=128,
        dropout=0.0,
        log_std_min=-6.0,
        log_std_max=2.0,
    )


def test_forward_shapes() -> None:
    model = _make_model()
    obs = torch.randint(0, 25, (3, 7))
    actions = torch.randint(0, 4, (3, 7))
    rewards = torch.randn(3, 7)
    mask = torch.ones(3, 7, dtype=torch.bool)

    out = model(obs, actions, rewards, mask)
    assert out["obs_logits"].shape == (3, 7, 25)
    assert out["action_logits"].shape == (3, 7, 4)
    assert out["reward_pred"].shape == (3, 7)
    assert out["posterior_mu"].shape == (3, 7, 8)


def test_loss_computation() -> None:
    model = _make_model()
    obs = torch.randint(0, 25, (2, 5))
    actions = torch.randint(0, 4, (2, 5))
    rewards = torch.randn(2, 5)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)

    out = model(obs, actions, rewards, mask)
    loss = compute_vae_loss(
        out,
        obs,
        actions,
        rewards,
        mask,
        beta_kl=0.01,
        rew_loss="huber",
        w_obs=1.0,
        w_act=1.0,
        w_rew=1.0,
    )
    assert torch.isfinite(loss.loss)
    assert loss.loss.item() > 0
