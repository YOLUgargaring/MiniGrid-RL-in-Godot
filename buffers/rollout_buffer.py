from typing import NamedTuple

import numpy as np


class RolloutBatch(NamedTuple):
    states: np.ndarray
    actions: np.ndarray
    old_log_probs: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray


def generalized_advantages(
    rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray,
    terminated: np.ndarray, truncated: np.ndarray, gamma: float, gae_lambda: float,
) -> np.ndarray:
    # Timeouts keep the value of the last observation, but end the GAE recursion.
    deltas = rewards + gamma * np.where(terminated, 0.0, next_values) - values
    episode_ends = terminated | truncated
    advantages = np.empty_like(deltas)
    following = 0.0
    for step in range(len(deltas) - 1, -1, -1):
        following = float(deltas[step]) + (
            0.0 if episode_ends[step] else gamma * gae_lambda * following
        )
        advantages[step] = following
    return advantages


class RolloutBuffer:
    def __init__(self, capacity: int, observation_size: int):
        self.states = np.empty((capacity, observation_size), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.old_log_probs = np.empty(capacity, dtype=np.float32)
        self.values = np.empty(capacity, dtype=np.float32)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_values = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.truncated = np.empty(capacity, dtype=np.bool_)
        self.size = 0

    def add(
        self, state: np.ndarray, action: int, log_prob: float, value: float, reward: float,
        next_value: float, terminated: bool, truncated: bool,
    ) -> None:
        index = self.size
        self.states[index] = state
        self.actions[index] = action
        self.old_log_probs[index] = log_prob
        self.values[index] = value
        self.rewards[index] = reward
        self.next_values[index] = next_value
        self.terminated[index] = terminated
        self.truncated[index] = truncated
        self.size += 1

    def finish(self, gamma: float, gae_lambda: float) -> RolloutBatch:
        used = slice(self.size)
        values = self.values[used]
        advantages = generalized_advantages(
            self.rewards[used], values, self.next_values[used], self.terminated[used],
            self.truncated[used], gamma, gae_lambda,
        )
        return RolloutBatch(
            self.states[used], self.actions[used], self.old_log_probs[used],
            advantages, advantages + values,
        )
