import numpy as np
from minigrid.core.actions import Actions
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX, STATE_TO_IDX


OBSERVATION_ENCODING = "minigrid-symbolic-7x7-plus-direction-v1"
IMAGE_SHAPE = (7, 7, 3)
OBSERVATION_SIZE = 7 * 7 * 3 + 4
ACTION_COUNT = len(Actions)
CHANNEL_SCALE = np.array(
    [max(OBJECT_TO_IDX.values()), max(COLOR_TO_IDX.values()), max(STATE_TO_IDX.values())],
    dtype=np.float32,
)
DIRECTION_CODES = np.eye(4, dtype=np.float32)


def encode_observation(observation: dict) -> np.ndarray:
    """Flatten the symbolic tiles and append the one-hot absolute direction."""
    image = np.asarray(observation["image"], dtype=np.float32)
    if image.shape != IMAGE_SHAPE:
        raise ValueError(f"expected a MiniGrid image with shape {IMAGE_SHAPE}, got {image.shape}")
    direction = int(observation["direction"])
    return np.concatenate(((image / CHANNEL_SCALE).ravel(), DIRECTION_CODES[direction]))
