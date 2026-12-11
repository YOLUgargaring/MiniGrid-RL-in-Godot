from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from configs import doorkey
from configs.dqn import EMPTY_ENVIRONMENTS
from environments import doorkey_observation, dqn_observation
from environments.minigrid_episode import MiniGridEpisode


class ObservationSpec(NamedTuple):
    encoding: str
    size: int
    encode: Callable[[MiniGridEpisode], np.ndarray]


def encode_empty(episode: MiniGridEpisode) -> np.ndarray:
    return dqn_observation.encode_observation(episode.observation)


EMPTY = ObservationSpec(dqn_observation.OBSERVATION_ENCODING, dqn_observation.OBSERVATION_SIZE, encode_empty)
DOORKEY_SPECS = {
    env_id: ObservationSpec(
        f"minigrid-doorkey-{size}x{size}-global-planes-v1",
        doorkey_observation.observation_size(size),
        doorkey_observation.encode_doorkey,
    )
    for env_id, size in doorkey.MAP_SIZES.items()
}


def observation_spec(env_id: str) -> ObservationSpec:
    if env_id in DOORKEY_SPECS:
        return DOORKEY_SPECS[env_id]
    if env_id in EMPTY_ENVIRONMENTS:
        return EMPTY
    raise ValueError(f"no learning observation for {env_id}")
