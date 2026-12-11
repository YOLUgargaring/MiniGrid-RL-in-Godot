from gymnasium.spaces import Discrete


class RandomAgent:
    """Sample uniformly from the environment's discrete action space."""

    def __init__(self, action_space: Discrete):
        self.action_space = action_space

    def act(self, _observation: dict) -> int:
        # Later policies can use the same observation argument to decide what to do.
        return int(self.action_space.sample())
