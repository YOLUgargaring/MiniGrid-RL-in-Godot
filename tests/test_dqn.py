from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from agents.dqn import DQNAgent, load_checkpoint, save_checkpoint, td_targets
from buffers.replay_buffer import ReplayBuffer
from configs.dqn import DQN_ENVIRONMENTS
from environments.dqn_observation import OBSERVATION_SIZE, encode_observation
from environments.minigrid_episode import MiniGridEpisode


class DQNTests(unittest.TestCase):
    def test_shared_observation_shape_and_direction(self):
        for environment in DQN_ENVIRONMENTS:
            with self.subTest(environment=environment), closing(MiniGridEpisode(environment, 42)) as episode:
                features = encode_observation(episode.observation)
                direction = int(episode.observation["direction"])
                self.assertEqual(features.shape, (OBSERVATION_SIZE,))
                self.assertEqual(features.dtype, np.float32)
                np.testing.assert_array_equal(features[-4:], np.eye(4)[direction])
                episode.step(1)
                turned = encode_observation(episode.observation)
                np.testing.assert_array_equal(turned[-4:], np.eye(4)[(direction + 1) % 4])

    def test_replay_overwrites_the_oldest_transition(self):
        replay = ReplayBuffer(2, 3, np.random.default_rng(42))
        for step in range(3):
            current = np.full(3, step, dtype=np.float32)
            replay.add(current, step, float(step), current + 1, step == 2)
            current.fill(-1)

        batch = replay.sample(2)

        self.assertEqual(len(replay), 2)
        self.assertEqual(set(batch.actions.tolist()), {1, 2})
        np.testing.assert_array_equal(batch.states[:, 0], batch.actions)
        np.testing.assert_array_equal(batch.next_states[:, 0], batch.actions + 1)
        np.testing.assert_array_equal(batch.terminated, batch.actions == 2)

    def test_only_a_real_terminal_state_masks_bootstrapping(self):
        rewards = torch.tensor([0.4, 0.4])
        next_values = torch.tensor([2.0, 2.0])
        terminated = torch.tensor([True, False])

        actual = td_targets(rewards, next_values, terminated, gamma=0.5)

        torch.testing.assert_close(actual, torch.tensor([0.4, 1.4]))

    def test_training_updates_online_weights_then_syncs_the_target(self):
        agent = self.make_agent()
        replay = ReplayBuffer(2, OBSERVATION_SIZE, np.random.default_rng(42))
        state = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        replay.add(state, 2, 1.0, state, True)
        before = [value.detach().clone() for value in agent.target.parameters()]

        loss = agent.learn(replay.sample(1))

        self.assertGreater(loss, 0)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, agent.online.parameters())))
        for old, new in zip(before, agent.target.parameters()):
            torch.testing.assert_close(old, new)
        agent.sync_target()
        for online, target in zip(agent.online.parameters(), agent.target.parameters()):
            torch.testing.assert_close(online, target)
            self.assertIsNone(target.grad)

    def test_checkpoint_reloads_the_policy_for_its_bound_environment(self):
        agent = self.make_agent()
        inputs = torch.ones(OBSERVATION_SIZE)
        with TemporaryDirectory(dir=".") as scratch:
            path = Path(scratch) / "checkpoint.pt"
            save_checkpoint(path, agent.online, DQN_ENVIRONMENTS[0], 12)
            loaded, environment, train_steps = load_checkpoint(path)
            self.assertEqual((environment, train_steps), (DQN_ENVIRONMENTS[0], 12))
            torch.testing.assert_close(loaded(inputs), agent.online(inputs))
            with self.assertRaises(ValueError):
                load_checkpoint(path, expected_env=DQN_ENVIRONMENTS[1])

    @staticmethod
    def make_agent():
        torch.manual_seed(42)
        return DQNAgent(
            hidden_size=16, learning_rate=0.001, gamma=0.99, device=torch.device("cpu"),
            rng=np.random.default_rng(42),
        )


if __name__ == "__main__":
    unittest.main()
