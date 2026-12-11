from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F

from buffers.rollout_buffer import RolloutBatch
from configs.ppo import PPO_ENVIRONMENTS
from environments.dqn_observation import ACTION_COUNT, OBSERVATION_SIZE
from networks.actor_critic import ActorCritic
from utils.model_checkpoint import read_checkpoint, write_checkpoint


CHECKPOINT_FORMAT = "minigrid-mlp-ppo-v1"


def clipped_policy_loss(
    log_probs: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor, clip_ratio: float,
) -> torch.Tensor:
    ratio = (log_probs - old_log_probs).exp()
    return _clipped_loss_from_ratio(ratio, advantages, clip_ratio)


def _clipped_loss_from_ratio(ratio: torch.Tensor, advantages: torch.Tensor, clip_ratio: float) -> torch.Tensor:
    clipped_ratio = ratio.clamp(1.0 - clip_ratio, 1.0 + clip_ratio)
    return -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()


@torch.inference_mode()
def greedy_action(model: ActorCritic, features: np.ndarray) -> int:
    device = next(model.parameters()).device
    logits, _ = model(torch.as_tensor(features, device=device))
    return int(logits.argmax().item())


class PPOAgent:
    def __init__(
        self, *, hidden_size: int, learning_rate: float, clip_ratio: float, value_coef: float,
        entropy_coef: float, max_grad_norm: float, device: torch.device, rng: np.random.Generator,
        observation_size: int = OBSERVATION_SIZE,
    ):
        self.model = ActorCritic(observation_size, hidden_size, ACTION_COUNT).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.rng = rng

    @torch.inference_mode()
    def act(self, features: np.ndarray) -> tuple[int, float, float]:
        logits, value = self.model(torch.as_tensor(features, device=self.device))
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())

    @torch.inference_mode()
    def value(self, features: np.ndarray) -> float:
        _, value = self.model(torch.as_tensor(features, device=self.device))
        return float(value.item())

    def learn(self, batch: RolloutBatch, *, epochs: int, batch_size: int) -> dict[str, int | float | None]:
        # GAE targets are saved values plus raw advantages, so advantages are the old critic's residuals.
        target_variance = np.var(batch.returns, dtype=np.float64)
        explained_variance = (
            float(1 - np.var(batch.advantages, dtype=np.float64) / target_variance)
            if target_variance > 0 else None
        )
        states, actions, old_log_probs, advantages, returns = (
            torch.as_tensor(field, device=self.device) for field in batch
        )
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        totals = torch.zeros(5, dtype=torch.float64, device=self.device)
        minibatches = 0
        count = len(batch.actions)

        for _ in range(epochs):
            order = self.rng.permutation(count)
            for start in range(0, count, batch_size):
                indices = torch.as_tensor(order[start:start + batch_size], device=self.device)
                logits, values = self.model(states[indices])
                distribution = Categorical(logits=logits)
                log_ratio = distribution.log_prob(actions[indices]) - old_log_probs[indices]
                ratio = log_ratio.exp()
                policy_loss = _clipped_loss_from_ratio(ratio, advantages[indices], self.clip_ratio)
                value_loss = F.mse_loss(values, returns[indices])
                entropy = distribution.entropy().mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                with torch.no_grad():
                    approx_kl = (log_ratio.expm1() - log_ratio).mean()
                    outside_clip = (ratio < 1.0 - self.clip_ratio) | (ratio > 1.0 + self.clip_ratio)
                    clip_fraction = outside_clip.float().mean()
                    # Weight partial minibatches by samples and transfer metrics together at the end.
                    metrics = torch.stack((policy_loss, value_loss, entropy, approx_kl, clip_fraction))
                    totals.add_(metrics, alpha=len(indices))

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                minibatches += 1

        policy_mean, value_mean, entropy_mean, kl_mean, clip_mean = (totals / (count * epochs)).cpu().tolist()
        return {
            "minibatches": minibatches,
            "policy_loss": policy_mean,
            "value_loss": value_mean,
            "entropy": entropy_mean,
            "approx_kl": kl_mean,
            "clip_fraction": clip_mean,
            "explained_variance": explained_variance,
        }


def save_checkpoint(path: Path, model: ActorCritic, environment: str, train_steps: int) -> None:
    write_checkpoint(path, model, CHECKPOINT_FORMAT, environment, train_steps)


def load_checkpoint(
    path: Path, *, device: torch.device | str = "cpu", expected_env: str | None = None,
) -> tuple[ActorCritic, str, int]:
    return read_checkpoint(
        path, ActorCritic, CHECKPOINT_FORMAT, PPO_ENVIRONMENTS, device=device, expected_env=expected_env,
    )
