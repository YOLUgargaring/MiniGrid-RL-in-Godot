from dataclasses import dataclass

from environments.minigrid_episode import MiniGridEpisode


@dataclass(frozen=True)
class DoorKeyPBRS:
    gamma: float
    phi_no_key: float
    phi_has_key: float
    phi_unlocked: float

    def potential(self, episode: MiniGridEpisode) -> float:
        # PPO bootstraps a timeout from its last observation, so keep Phi there as well.
        if episode.terminated:
            return 0.0
        world = episode.env.unwrapped
        door = next((tile for tile in world.grid.grid if tile is not None and tile.type == "door"), None)
        if door is None:
            raise ValueError("DoorKey PBRS requires a door")
        if not door.is_locked:
            return self.phi_unlocked
        if world.carrying is not None and world.carrying.type == "key":
            return self.phi_has_key
        return self.phi_no_key

    def shape(self, episode: MiniGridEpisode, previous_potential: float) -> tuple[float, float]:
        next_potential = self.potential(episode)
        return episode.reward + self.gamma * next_potential - previous_potential, next_potential
