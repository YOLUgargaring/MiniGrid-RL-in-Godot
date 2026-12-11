import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, observation_size: int, hidden_size: int, action_count: int):
        super().__init__()
        self.observation_size = observation_size
        self.hidden_size = hidden_size
        self.layers = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.layers(observation)
