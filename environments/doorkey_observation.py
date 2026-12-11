import numpy as np

from configs.doorkey import ENVIRONMENT, MAP_SIZES, STAGES
from environments.dqn_observation import DIRECTION_CODES
from environments.minigrid_episode import MiniGridEpisode


ENCODING = "minigrid-doorkey-5x5-global-planes-v1"
INTERIOR_SIZE = MAP_SIZES[ENVIRONMENT] - 2
DOOR_PLANES = ("open_door", "closed_door", "locked_door")
GRID_PLANES = ("agent", "wall", "key", "goal", *DOOR_PLANES)
PLANE_INDEX = {name: index for index, name in enumerate(GRID_PLANES)}
GRID_FEATURES = len(GRID_PLANES) * INTERIOR_SIZE**2
OBSERVATION_SIZE = GRID_FEATURES + len(DIRECTION_CODES) + 2


def observation_size(map_size: int) -> int:
    return len(GRID_PLANES) * (map_size - 2)**2 + len(DIRECTION_CODES) + 2


def encode_doorkey(episode: MiniGridEpisode) -> np.ndarray:
    """Encode the full DoorKey map, agent pose, inventory and time."""
    world = episode.env.unwrapped
    map_size = MAP_SIZES.get(episode.env_id)
    if map_size is None or (world.width, world.height) != (map_size, map_size):
        raise ValueError(f"invalid DoorKey grid for {episode.env_id}")

    interior_size = map_size - 2
    features = np.zeros(observation_size(map_size), dtype=np.float32)
    grid_features = features.size - len(DIRECTION_CODES) - 2
    planes = features[:grid_features].reshape(len(GRID_PLANES), interior_size, interior_size)
    for x in range(interior_size):
        for y in range(interior_size):
            tile = world.grid.get(x + 1, y + 1)
            if tile is not None:
                name = DOOR_PLANES[tile.encode()[2]] if tile.type == "door" else tile.type
                planes[PLANE_INDEX[name], x, y] = 1

    x, y = episode.position
    planes[PLANE_INDEX["agent"], x - 1, y - 1] = 1
    features[grid_features:-2] = DIRECTION_CODES[world.agent_dir]
    features[-2:] = (world.carrying is not None, episode.steps / world.max_steps)
    return features


class DoorKeyProgress:
    """Record the first step at each milestone during an evaluated episode."""

    def __init__(self, episode: MiniGridEpisode):
        world = episode.env.unwrapped
        self.door = next(tile for tile in world.grid.grid if tile and tile.type == "door")
        key = next(tile for tile in world.grid.grid if tile and tile.type == "key")
        self.door_position = tuple(map(int, self.door.cur_pos))
        self.key_position = tuple(map(int, key.cur_pos))
        self.start_state = (episode.position, int(world.agent_dir), self.key_position, self.door_position)
        self.milestones = dict.fromkeys((*STAGES, "goal"))

    def observe(self, episode: MiniGridEpisode) -> None:
        carrying = episode.env.unwrapped.carrying
        for stage, reached in (
            ("pickup", carrying is not None and carrying.type == "key"),
            ("door_open", self.door.is_open),
            ("door_cross", episode.position[0] > self.door_position[0]),
            ("goal", episode.success),
        ):
            if reached and self.milestones[stage] is None:
                self.milestones[stage] = episode.steps
