from __future__ import annotations

import numpy as np

from posterior_rl.envs.tabular.gridworld import Gridworld


def make_paper_worlds() -> list[Gridworld]:
    world1 = Gridworld(
        rewards=np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, -10, 0, 10],
            ],
            dtype=np.float32,
        ),
        valid=np.array(
            [
                [1, 1, 1, 1, 1],
                [1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1],
            ],
            dtype=np.int64,
        ),
    )
    world2 = Gridworld(
        rewards=np.array(
            [
                [0, 0, -20, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, -10, 0, 10],
            ],
            dtype=np.float32,
        ),
        valid=np.array(
            [
                [1, 1, 1, 1, 1],
                [1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1],
            ],
            dtype=np.int64,
        ),
    )
    world3 = Gridworld(
        rewards=np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 10],
            ],
            dtype=np.float32,
        ),
        valid=np.array(
            [
                [1, 1, 1, 0, 1],
                [1, 0, 0, 0, 1],
                [1, 0, 1, 1, 1],
                [1, 1, 1, 0, 1],
                [1, 1, 1, 0, 1],
            ],
            dtype=np.int64,
        ),
    )
    world4 = Gridworld(
        rewards=np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, -1, -1, -1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 4],
            ],
            dtype=np.float32,
        ),
        valid=np.array(
            [
                [1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1],
                [1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1],
            ],
            dtype=np.int64,
        ),
    )
    return [world1, world2, world3, world4]


def make_legacy_worlds() -> list[Gridworld]:
    worlds = make_paper_worlds()
    return worlds[:2]
