from typing import NamedTuple

import numpy as np

from buffers.replay_buffer import ReplayBatch, ReplayBuffer


class SumTree:
    """A padded segment tree for prefix sampling and the minimum active mass."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.leaf_start = 1 << (capacity - 1).bit_length()
        self.sums = np.zeros(2 * self.leaf_start, dtype=np.float64)
        self.minimums = np.full_like(self.sums, np.inf)

    @property
    def total(self) -> float:
        return float(self.sums[1])

    @property
    def minimum(self) -> float:
        return float(self.minimums[1])

    def set(self, index: int, mass: float) -> None:
        node = self.leaf_start + index
        self.sums[node] = self.minimums[node] = mass
        while node > 1:
            node //= 2
            left = 2 * node
            self.sums[node] = self.sums[left] + self.sums[left + 1]
            self.minimums[node] = min(self.minimums[left], self.minimums[left + 1])

    def set_many(self, indices: np.ndarray, masses: np.ndarray) -> None:
        nodes = self.leaf_start + indices
        self.sums[nodes] = self.minimums[nodes] = masses
        for _ in range(self.leaf_start.bit_length() - 1):
            nodes = nodes // 2
            left = 2 * nodes
            self.sums[nodes] = self.sums[left] + self.sums[left + 1]
            self.minimums[nodes] = np.minimum(self.minimums[left], self.minimums[left + 1])

    def find(self, prefixes: np.ndarray) -> np.ndarray:
        remaining = np.minimum(prefixes, np.nextafter(self.total, 0.0))
        nodes = np.ones(remaining.shape, dtype=np.intp)
        for _ in range(self.leaf_start.bit_length() - 1):
            left = 2 * nodes
            left_mass = self.sums[left]
            go_right = remaining >= left_mass
            remaining -= left_mass * go_right
            nodes = left + go_right
        return nodes - self.leaf_start


class PrioritizedSample(NamedTuple):
    batch: ReplayBatch
    indices: np.ndarray
    weights: np.ndarray


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(
        self, capacity: int, observation_size: int, rng: np.random.Generator, *, alpha: float, epsilon: float,
    ) -> None:
        super().__init__(capacity, observation_size, rng)
        self.alpha = alpha
        self.epsilon = epsilon
        self.tree = SumTree(capacity)
        self.max_priority = 1.0
        self.positive_count = 0

    def add(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, terminated: bool,
    ) -> None:
        index = self.next_index
        overwritten_positive = self.size == len(self.rewards) and self.rewards[index] > 0
        super().add(state, action, reward, next_state, terminated)
        self.positive_count += int(self.rewards[index] > 0) - int(overwritten_positive)
        self.tree.set(index, self.max_priority ** self.alpha)

    def sample_prioritized(self, batch_size: int, beta: float) -> PrioritizedSample:
        if self.size == 0 or batch_size <= 0:
            raise ValueError("prioritized sampling needs a nonempty buffer and positive batch size")
        interval = self.tree.total / batch_size
        prefixes = (np.arange(batch_size) + self.rng.random(batch_size)) * interval
        indices = self.tree.find(prefixes)
        masses = self.tree.sums[self.tree.leaf_start + indices]
        # Normalizing by the largest IS weight in the buffer cancels N and the total mass.
        weights = (self.tree.minimum / masses) ** beta
        return PrioritizedSample(self._batch(indices), indices, weights.astype(np.float32))

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        priorities = np.abs(np.asarray(td_errors, dtype=np.float64)) + self.epsilon
        if not np.isfinite(priorities).all():
            raise ValueError("TD errors must be finite to update priorities")
        unique_indices, groups = np.unique(indices, return_inverse=True)
        combined = np.zeros(len(unique_indices), dtype=np.float64)
        # A high-priority transition can appear more than once in a stratified batch.
        np.maximum.at(combined, groups, priorities)
        self.max_priority = max(self.max_priority, float(combined.max()))
        self.tree.set_many(unique_indices, combined ** self.alpha)
