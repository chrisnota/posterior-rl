import torch

from posterior_rl.data import InfiniteTabularRolloutDataset, build_batch_from_episodes
from posterior_rl.envs.tabular.combined_gridworld import CombinedGridworld


def test_infinite_dataset_sample_shapes() -> None:
    env = CombinedGridworld(variant_mode="paper4", horizon=10)
    ds = InfiniteTabularRolloutDataset(env, max_seq_len=10, seed=0)
    sample = next(iter(ds))

    assert sample.obs.ndim == 1
    assert sample.actions.ndim == 1
    assert sample.rewards.ndim == 1
    assert sample.returns.ndim == 1
    assert sample.dones.ndim == 1


def test_collate_masks_and_padding() -> None:
    env = CombinedGridworld(variant_mode="legacy2", horizon=8)
    ds = InfiniteTabularRolloutDataset(env, max_seq_len=8, seed=1)
    episodes = [next(iter(ds)) for _ in range(4)]
    batch = build_batch_from_episodes(episodes, max_seq_len=8)

    assert batch.obs.shape == (4, 8)
    assert batch.mask.shape == (4, 8)
    assert batch.actions.shape == (4, 8)
    assert batch.rewards.shape == (4, 8)
    assert batch.returns.shape == (4, 8)

    for b in range(4):
        valid = int(batch.mask[b].sum().item())
        assert valid > 0
        assert torch.all(batch.mask[b, :valid])
