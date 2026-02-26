import numpy as np

from posterior_rl.envs.tabular.combined_gridworld import CombinedGridworld


def test_variant_world_counts() -> None:
    env4 = CombinedGridworld(variant_mode="paper4")
    env2 = CombinedGridworld(variant_mode="legacy2")
    assert env4.n_latents == 4
    assert env2.n_latents == 2


def test_reset_and_step_shapes() -> None:
    env = CombinedGridworld(variant_mode="paper4", horizon=5)
    obs, info = env.reset(seed=0)
    assert isinstance(obs, int)
    assert info["posterior_prefix"].shape == (4,)

    obs1, reward, terminated, truncated, info1 = env.step(0)
    assert isinstance(obs1, int)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info1["posterior_prefix"].shape == (4,)


def test_timeout_penalty_applies() -> None:
    env = CombinedGridworld(variant_mode="legacy2", horizon=1, timeout_penalty=-10.0)
    env.reset(seed=1)
    _obs, reward, terminated, truncated, _info = env.step(0)
    if not terminated:
        assert truncated
        assert reward <= -10.0


def test_oracle_posterior_is_valid_distribution() -> None:
    env = CombinedGridworld(variant_mode="paper4", horizon=10)
    _obs, _ = env.reset(seed=2)

    obs_hist = []
    act_hist = []
    rew_hist = []
    term_hist = []
    trunc_hist = []

    for action in [0, 2, 2]:
        obs, rew, term, trunc, _ = env.step(action)
        obs_hist.append(obs)
        act_hist.append(action)
        rew_hist.append(rew)
        term_hist.append(term)
        trunc_hist.append(trunc)
        if term or trunc:
            break

    posterior = env.compute_posterior_from_prefix(obs_hist, act_hist, rew_hist, term_hist, trunc_hist)
    assert posterior.shape == (env.n_latents,)
    assert np.isclose(float(posterior.sum()), 1.0)
    assert np.all(posterior >= 0)
