from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from buffers.replay_buffer import ReplayBatch
from configs.dqn import DQN_ENVIRONMENTS
from environments.dqn_observation import ACTION_COUNT, OBSERVATION_SIZE
from networks.q_network import QNetwork
from utils.model_checkpoint import read_checkpoint, write_checkpoint


CHECKPOINT_FORMAT = "minigrid-mlp-dqn-v1"


def td_targets(
    rewards: torch.Tensor, next_values: torch.Tensor, terminated: torch.Tensor, gamma: float,
) -> torch.Tensor:
    # A truncated transition still uses the last observation before reset.
    return rewards + gamma * next_values.masked_fill(terminated, 0)


@torch.inference_mode()
def greedy_action(network: QNetwork, features: np.ndarray) -> int:
    device = next(network.parameters()).device
    inputs = torch.as_tensor(features, device=device)
    return int(network(inputs).argmax().item())


class DQNAgent:
    def __init__(
        self, *, hidden_size: int, learning_rate: float, gamma: float,
        device: torch.device, rng: np.random.Generator, observation_size: int = OBSERVATION_SIZE,
    ):
        self.online = QNetwork(observation_size, hidden_size, ACTION_COUNT).to(device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.device = device
        self.rng = rng

    def act(self, features: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(ACTION_COUNT))
        return greedy_action(self.online, features)

    def learn(self, batch: ReplayBatch) -> float:
        loss, _ = self._learn(batch, weights=None)
        return loss

    def learn_prioritized(self, batch: ReplayBatch, weights: np.ndarray) -> tuple[float, np.ndarray]:
        loss, errors = self._learn(batch, weights)
        assert errors is not None
        return loss, errors

    def _learn(self, batch: ReplayBatch, weights: np.ndarray | None) -> tuple[float, np.ndarray | None]:
        states, actions, rewards, next_states, terminated = (
            torch.as_tensor(values, device=self.device) for values in batch
        )
        predictions = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_values = self.target(next_states).max(dim=1).values
            targets = td_targets(rewards, next_values, terminated, self.gamma)

        errors = None
        if weights is None:
            loss = F.smooth_l1_loss(predictions, targets)
        else:
            individual_losses = F.smooth_l1_loss(predictions, targets, reduction="none")
            loss = (individual_losses * torch.as_tensor(weights, device=self.device)).mean()
            errors = (targets - predictions.detach()).cpu().numpy()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().item()), errors

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())


def save_checkpoint(path: Path, network: QNetwork, environment: str, train_steps: int) -> None:
    write_checkpoint(path, network, CHECKPOINT_FORMAT, environment, train_steps)


def load_checkpoint(
    path: Path, *, device: torch.device | str = "cpu", expected_env: str | None = None,
) -> tuple[QNetwork, str, int]:
    return read_checkpoint(
        path, QNetwork, CHECKPOINT_FORMAT, DQN_ENVIRONMENTS, device=device, expected_env=expected_env,
    )
