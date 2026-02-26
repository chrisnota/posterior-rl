import numpy as np

from posterior_rl.envs.tabular.figure2 import Figure2POMDP


def test_figure2_reset() -> None:
    env = Figure2POMDP()
    state, info = env.reset(seed=0)
    assert state == "o0"
    assert info["posterior_prefix"].shape == (2,)
    assert np.isclose(float(info["posterior_prefix"].sum()), 1.0)


def test_figure2_transition_sequence() -> None:
    env = Figure2POMDP()
    env.reset(seed=2)

    s1, r1, term1, trunc1, info1 = env.step(0)
    assert s1 == "o1"
    assert r1 == 0.0
    assert not term1
    assert not trunc1
    assert np.allclose(info1["posterior_prefix"], np.array([0.5, 0.5]))

    s2, r2, term2, trunc2, info2 = env.step(0)
    assert s2 is None
    assert term2
    assert not trunc2
    assert r2 in {-100.0, 0.0, 100.0}
    assert info2["posterior_prefix"].shape == (2,)
    assert np.isclose(float(info2["posterior_prefix"].sum()), 1.0)


def test_figure2_single_action_constraint() -> None:
    env = Figure2POMDP()
    env.reset(seed=3)
    try:
        env.step(1)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid action")
