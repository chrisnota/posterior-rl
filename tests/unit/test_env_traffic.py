import numpy as np

from posterior_rl.envs.tabular.traffic import TrafficPOMDP


def test_traffic_reset() -> None:
    env = TrafficPOMDP()
    state, info = env.reset(seed=0)
    assert state == "Home"
    assert info["posterior_prefix"].shape == (4,)
    assert np.isclose(float(info["posterior_prefix"].sum()), 1.0)


def test_traffic_two_step_episode() -> None:
    env = TrafficPOMDP()
    env.reset(seed=1)

    s1, r1, term1, trunc1, info1 = env.step(0)
    assert s1 in {"RoadA,TrafficA", "RoadA,NoTrafficA"}
    assert r1 == 0.0
    assert not term1
    assert not trunc1
    assert info1["posterior_prefix"].shape == (4,)

    s2, r2, term2, trunc2, info2 = env.step(0)
    assert s2 is None
    assert term2
    assert not trunc2
    assert r2 in {-1.0, 1.0}
    assert info2["posterior_prefix"].shape == (4,)


def test_traffic_posterior_from_history() -> None:
    env = TrafficPOMDP()
    posterior = env.posterior_from_history(["Home", "RoadB,TrafficB"])
    assert posterior.shape == (4,)
    assert np.isclose(float(posterior.sum()), 1.0)
