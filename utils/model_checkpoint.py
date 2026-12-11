from pathlib import Path
import pickle
from typing import TypeVar

import torch
from torch import nn

from environments.dqn_observation import ACTION_COUNT
from environments.learning_observation import observation_spec


Network = TypeVar("Network", bound=nn.Module)


def write_checkpoint(path: Path, network: nn.Module, model_format: str, environment: str, train_steps: int) -> None:
    spec = observation_spec(environment)
    if network.observation_size != spec.size:
        raise ValueError(f"network observation size must be {spec.size} for {environment}")
    staging = path.with_suffix(".pt.tmp")
    try:
        torch.save({
            "format": model_format,
            "encoding": spec.encoding,
            "environment": environment,
            "hidden_size": network.hidden_size,
            "train_steps": train_steps,
            "state_dict": network.state_dict(),
        }, staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def read_checkpoint(
    path: Path, network_type: type[Network], model_format: str, environments: tuple[str, ...],
    *, device: torch.device | str, expected_env: str | None,
) -> tuple[Network, str, int]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (RuntimeError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f"could not load checkpoint {path}: {error}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != model_format:
        raise ValueError(f"incompatible checkpoint: {path}")

    environment = checkpoint.get("environment")
    if environment not in environments or (expected_env is not None and environment != expected_env):
        raise ValueError(f"checkpoint {path} is for {environment}, expected {expected_env or environments}")
    spec = observation_spec(environment)
    if checkpoint.get("encoding") != spec.encoding:
        raise ValueError(f"incompatible observation encoding in checkpoint: {path}")

    hidden_size = checkpoint.get("hidden_size")
    train_steps = checkpoint.get("train_steps")
    weights = checkpoint.get("state_dict")
    if (type(hidden_size) is not int or hidden_size < 1 or type(train_steps) is not int
            or train_steps < 0 or not isinstance(weights, dict)):
        raise ValueError(f"incomplete checkpoint: {path}")
    network = network_type(spec.size, hidden_size, ACTION_COUNT)
    try:
        network.load_state_dict(weights)
    except RuntimeError as error:
        raise ValueError(f"checkpoint weights do not match the network architecture: {path}") from error
    if not all(torch.isfinite(parameter).all().item() for parameter in network.parameters()):
        raise ValueError(f"non-finite network weights: {path}")
    return network.to(device).eval(), environment, train_steps
