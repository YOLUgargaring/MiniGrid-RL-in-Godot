from typing import NamedTuple

import numpy as np


class ReplayBatch(NamedTuple):
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminated: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int, observation_size: int, rng: np.random.Generator):
        self.states = np.empty((capacity, observation_size), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.rng = rng
        self.next_index = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, terminated: bool
    ) -> None:
        index = self.next_index
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.terminated[index] = terminated
        capacity = len(self.actions)
        self.next_index = (index + 1) % capacity
        self.size = min(self.size + 1, capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return self._batch(indices)

    def _batch(self, indices: np.ndarray) -> ReplayBatch:
        return ReplayBatch(
            self.states[indices], self.actions[indices], self.rewards[indices],
            self.next_states[indices], self.terminated[indices],
        )
