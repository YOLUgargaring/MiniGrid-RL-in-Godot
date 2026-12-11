import numpy as np


State = tuple[int, int, int]
DEFAULT_ALPHA = 0.1
DEFAULT_GAMMA = 0.99


class QLearningAgent:
    """Keep one Q-value for each (x, y, direction, action)."""

    def __init__(
        self,
        shape: tuple[int, int, int, int],
        *,
        seed: int,
        alpha: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_GAMMA,
    ):
        self.q_table = np.zeros(shape, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.alpha = alpha
        self.gamma = gamma

    def act(self, state: State, epsilon: float = 0.0) -> int:
        values = self.q_table[state]
        if epsilon == 0:
            return int(values.argmax())
        if self.rng.random() < epsilon:
            return int(self.rng.integers(values.size))
        # During training, break ties at random so zero-initialized states explore.
        best_actions = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best_actions))

    def update(
        self, state: State, action: int, reward: float, next_state: State, *, terminated: bool
    ) -> None:
        target = reward
        # A time-limit truncation can still use the value of the state before reset.
        if not terminated:
            target += self.gamma * float(self.q_table[next_state].max())
        values = self.q_table[state]
        values[action] += self.alpha * (target - values[action])
