from posterior_rl.data import build_batch_from_episodes
from posterior_rl.data.infinite_rollouts import InfiniteTabularRolloutDataset
from posterior_rl.envs.tabular.combined_gridworld import CombinedGridworld
from posterior_rl.eval import evaluate_baseline_variance
from posterior_rl.models import TransformerVAE, ValueDecoder


def test_variance_eval_outputs() -> None:
    env = CombinedGridworld(variant_mode="legacy2", horizon=8)
    ds = InfiniteTabularRolloutDataset(env, max_seq_len=8, seed=3)
    episodes = [next(iter(ds)) for _ in range(16)]
    batch = build_batch_from_episodes(episodes, max_seq_len=8)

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
    value_model = ValueDecoder(vae, finetune_trunk=True)

    result = evaluate_baseline_variance(vae=vae, value_model=value_model, batch=batch, device=vae.prior_mu.device)
    metrics = result.to_dict()
    assert "var_post" in metrics
    assert metrics["var_post"] >= 0.0
