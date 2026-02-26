import torch

from posterior_rl.models import TransformerVAE, ValueDecoder


def test_value_decoder_forward() -> None:
    vae = TransformerVAE(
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
    value_model = ValueDecoder(vae, finetune_trunk=False)

    obs = torch.randint(0, 25, (4, 6))
    actions = torch.randint(0, 4, (4, 6))
    rewards = torch.randn(4, 6)
    mask = torch.ones(4, 6, dtype=torch.bool)

    encoded = vae.encode(obs, actions, rewards, mask)
    latent = torch.tanh(encoded["posterior_mu"])
    value = value_model(obs, actions, rewards, latent, mask)
    assert value.shape == (4, 6)
