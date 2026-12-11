import math

import torch
from torch import nn


class ActorCritic(nn.Module):
    def __init__(self, observation_size: int, hidden_size: int, action_count: int):
        super().__init__()
        self.observation_size = observation_size
        self.hidden_size = hidden_size
        first = nn.Linear(observation_size, hidden_size)
        second = nn.Linear(hidden_size, hidden_size)
        self.features = nn.Sequential(first, nn.Tanh(), second, nn.Tanh())
        self.actor = nn.Linear(hidden_size, action_count)
        self.critic = nn.Linear(hidden_size, 1)
        for layer, gain in ((first, math.sqrt(2)), (second, math.sqrt(2)), (self.actor, 0.01), (self.critic, 1.0)):
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(observation)
        return self.actor(features), self.critic(features).squeeze(-1)
