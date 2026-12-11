import gymnasium as gym
import minigrid  # Registers the official MiniGrid environments with Gymnasium.
from minigrid.core.actions import Actions
from minigrid.core.constants import STATE_TO_IDX

from agents.random_agent import RandomAgent


ENVIRONMENT_IDS = (
    "MiniGrid-Empty-5x5-v0",
    "MiniGrid-Empty-Random-6x6-v0",
    "MiniGrid-DoorKey-5x5-v0",
    "MiniGrid-DoorKey-6x6-v0",
)
MAX_SEED = 2**32 - 1
DOOR_STATES = {index: name for name, index in STATE_TO_IDX.items()}


class MiniGridEpisode:
    """Run one official MiniGrid environment and expose its state for display."""

    def __init__(self, env_id: str, seed: int):
        self.env_id = env_id
        self.env = gym.make(env_id)
        self.agent = RandomAgent(self.env.action_space)
        try:
            self.reset(seed)
        except Exception:
            self.env.close()
            raise

    @property
    def position(self) -> tuple[int, int]:
        x, y = self.env.unwrapped.agent_pos
        return int(x), int(y)

    @property
    def steps(self) -> int:
        return int(self.env.unwrapped.step_count)

    @property
    def finished(self) -> bool:
        return self.terminated or self.truncated

    @property
    def success(self) -> bool:
        # In the four study environments, reaching the goal gives the positive reward.
        return self.terminated and self.total_reward > 0

    def reset(self, seed: int) -> None:
        self.observation, _ = self.env.reset(seed=seed)
        self.env.action_space.seed(seed)
        self.seed = seed
        self.last_action = None
        self.reward = self.total_reward = 0.0
        self.terminated = self.truncated = False
        self.path = [self.position]

    def step(self, action: int | None = None) -> None:
        if self.finished:
            raise RuntimeError("Reset the finished episode before stepping.")

        if action is None:
            action = self.agent.act(self.observation)
        selected_action = Actions(action)
        self.observation, reward, self.terminated, self.truncated, _ = self.env.step(int(selected_action))
        self.last_action = selected_action
        self.reward = float(reward)
        self.total_reward += self.reward

        position = self.position
        if position != self.path[-1]:
            self.path.append(position)

    def snapshot(self) -> dict:
        world = self.env.unwrapped
        carrying = world.carrying
        door = next((cell for cell in world.grid.grid if cell and cell.type == "door"), None)
        action = self.last_action
        return {
            "environment": self.env_id,
            "seed": self.seed,
            "step": self.steps,
            "max_steps": int(world.max_steps),
            "action": {"id": int(action), "name": action.name} if action is not None else None,
            "reward": self.reward,
            "total_reward": self.total_reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
            "door": DOOR_STATES[door.encode()[2]] if door is not None else None,
            "agent": {
                "position": list(self.position),
                "direction": int(world.agent_dir),
                "carrying": carrying.type if carrying is not None else None,
            },
            "grid": world.grid.encode().tolist(),
            "observation": {
                "image": self.observation["image"].tolist(),
                "direction": int(self.observation["direction"]),
                "mission": self.observation["mission"],
            },
            "path": [list(position) for position in self.path],
        }

    def close(self) -> None:
        self.env.close()
