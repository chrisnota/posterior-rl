from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StepResult:
    obs_id: int
    reward: float
    terminated: bool


class Gridworld:
    """Deterministic tabular gridworld with fixed obstacles and reward map."""

    def __init__(
        self,
        rewards: np.ndarray,
        valid: np.ndarray,
        *,
        initial_state: tuple[int, int] = (0, 0),
        terminal_state: tuple[int, int] = (4, 4),
    ):
        rewards = np.asarray(rewards, dtype=np.float32)
        valid = np.asarray(valid, dtype=np.int64)
        if rewards.shape != valid.shape:
            raise ValueError("rewards and valid must have the same shape")
        if rewards.ndim != 2:
            raise ValueError("rewards must be 2D")

        self.rewards = rewards
        self.valid = valid.astype(bool)
        self.height, self.width = rewards.shape
        self.initial_state = initial_state
        self.terminal_state = terminal_state

        self.state = initial_state
        self.done = False

    @property
    def n_actions(self) -> int:
        return 4

    @property
    def n_obs(self) -> int:
        return self.height * self.width

    def encode_state(self, state: tuple[int, int]) -> int:
        return state[0] * self.width + state[1]

    def reset(self) -> int:
        self.state = self.initial_state
        self.done = False
        return self.encode_state(self.state)

    def _is_valid(self, state: tuple[int, int]) -> bool:
        row, col = state
        if row < 0 or row >= self.height or col < 0 or col >= self.width:
            return False
        return bool(self.valid[row, col])

    def _transition(self, state: tuple[int, int], action: int) -> tuple[int, int]:
        row, col = state
        if action == 0:
            candidate = (row + 1, col)
        elif action == 1:
            candidate = (row - 1, col)
        elif action == 2:
            candidate = (row, col + 1)
        elif action == 3:
            candidate = (row, col - 1)
        else:
            raise ValueError(f"Invalid action {action}")
        return candidate if self._is_valid(candidate) else state

    def step(self, action: int) -> StepResult:
        if self.done:
            raise RuntimeError("step() called after episode termination")

        next_state = self._transition(self.state, int(action))
        self.state = next_state
        terminated = next_state == self.terminal_state
        self.done = terminated
        reward = float(self.rewards[next_state])
        return StepResult(obs_id=self.encode_state(next_state), reward=reward, terminated=terminated)
