from contextlib import closing
import unittest

from minigrid.core.actions import Actions
import numpy as np
import torch

from agents.dqn import DQNAgent
from buffers.prioritized_replay import PrioritizedReplayBuffer, SumTree
from buffers.replay_buffer import ReplayBatch
from environments.doorkey_pbrs import DoorKeyPBRS
from environments.minigrid_episode import MiniGridEpisode
from environments.shortest_path import shortest_path


class PrioritizedReplayTests(unittest.TestCase):
    def test_prefix_search_skips_empty_leaves_and_updates_parent_totals(self):
        tree = SumTree(5)
        tree.set(0, 1.0)
        tree.set(2, 2.0)
        tree.set(4, 4.0)
        self.assertEqual(tree.total, 7.0)
        np.testing.assert_array_equal(tree.find(np.array([0., 1., 2.5, 3., 6.999])), [0, 2, 2, 4, 4])
        tree.set(2, 0.5)
        self.assertEqual(tree.total, 5.5)
        self.assertEqual(tree.minimum, 0.5)

    def test_proportional_sampling_and_importance_weights(self):
        replay = PrioritizedReplayBuffer(5, 1, np.random.default_rng(42), alpha=1.0, epsilon=0.1)
        observation = np.zeros(1, dtype=np.float32)
        for index in range(3):
            replay.add(observation, index, float(index == 1), observation, False)
        replay.update_priorities(np.array([0, 1, 2, 2]), np.array([-0.9, 1.9, 1.0, 3.9]))
        sample = replay.sample_prioritized(700, beta=1.0)
        np.testing.assert_array_equal(np.bincount(sample.indices), [100, 200, 400])
        np.testing.assert_allclose(sample.weights, np.array([1.0, 0.5, 0.25])[sample.indices])
        np.testing.assert_array_equal(replay.sample_prioritized(32, beta=0.0).weights, np.ones(32))
        self.assertEqual(replay.positive_count, 1)

    def test_uniform_alpha_and_circular_overwrite(self):
        replay = PrioritizedReplayBuffer(3, 1, np.random.default_rng(4), alpha=0.0, epsilon=1e-5)
        observation = np.zeros(1, dtype=np.float32)
        for index in range(3):
            replay.add(observation, index, float(index == 0), observation, False)
        replay.update_priorities(np.array([0, 1, 2]), np.array([0., 10., 100.]))
        replay.add(observation, 3, 0., observation, False)
        sample = replay.sample_prioritized(30, beta=1.0)
        np.testing.assert_array_equal(np.bincount(sample.batch.actions), [0, 10, 10, 10])
        np.testing.assert_array_equal(sample.weights, np.ones(30))
        self.assertEqual(replay.positive_count, 0)

    def test_new_transition_uses_the_maximum_seen_priority(self):
        replay = PrioritizedReplayBuffer(2, 1, np.random.default_rng(3), alpha=1.0, epsilon=0.1)
        observation = np.zeros(1, dtype=np.float32)
        replay.add(observation, 0, 0., observation, False)
        replay.add(observation, 1, 0., observation, False)
        replay.update_priorities(np.array([0, 1]), np.array([1.9, 4.9]))
        replay.add(observation, 2, 1., observation, True)
        sample = replay.sample_prioritized(20, beta=1.0)
        np.testing.assert_array_equal(np.bincount(sample.batch.actions), [0, 10, 10])
        self.assertEqual(replay.positive_count, 1)

    def test_dqn_uses_per_sample_huber_and_returns_pre_update_td_errors(self):
        agent = DQNAgent(hidden_size=8, learning_rate=1e-3, gamma=0.99, device=torch.device("cpu"),
                         rng=np.random.default_rng(1), observation_size=1)
        with torch.no_grad():
            for parameter in agent.online.parameters():
                parameter.zero_()
        features = np.zeros((2, 1), dtype=np.float32)
        batch = ReplayBatch(features, np.array([0, 0]), np.array([0.5, -2.0], dtype=np.float32),
                            features, np.array([True, True]))
        loss, td_errors = agent.learn_prioritized(batch, np.array([1.0, 0.25], dtype=np.float32))
        self.assertAlmostEqual(loss, (0.125 + 0.25 * 1.5) / 2)
        np.testing.assert_allclose(td_errors, [0.5, -2.0])


class DoorKeyPBRSTests(unittest.TestCase):
    environment = "MiniGrid-DoorKey-6x6-v0"
    shaping = DoorKeyPBRS(gamma=0.98, phi_no_key=-0.30, phi_has_key=-0.20, phi_unlocked=-0.05)

    def test_stage_follows_current_inventory_and_unlocked_door(self):
        with closing(MiniGridEpisode(self.environment, 69)) as episode:
            route = shortest_path(episode)
            pick_step = route.index(Actions.pickup) + 1
            open_step = route.index(Actions.toggle) + 1
            self.assertEqual(self.shaping.potential(episode), -0.30)
            for action in route[:pick_step]:
                episode.step(int(action))
            self.assertEqual(self.shaping.potential(episode), -0.20)
            episode.step(int(Actions.drop))
            self.assertEqual(self.shaping.potential(episode), -0.30)
            episode.step(int(Actions.pickup))
            for action in route[pick_step:open_step]:
                episode.step(int(action))
            self.assertEqual(self.shaping.potential(episode), -0.05)
            episode.step(int(Actions.toggle))
            self.assertEqual(episode.snapshot()["door"], "closed")
            self.assertEqual(self.shaping.potential(episode), -0.05)

    def test_discounted_reward_telescopes_on_a_successful_episode(self):
        with closing(MiniGridEpisode(self.environment, 69)) as episode:
            initial = potential = self.shaping.potential(episode)
            difference = 0.0
            route = shortest_path(episode)
            for step, action in enumerate(route):
                episode.step(int(action))
                reward, potential = self.shaping.shape(episode, potential)
                difference += self.shaping.gamma ** step * (reward - episode.reward)
            self.assertTrue(episode.success)
            self.assertEqual(potential, 0.0)
            self.assertAlmostEqual(difference, -initial)
            self.assertAlmostEqual(episode.total_reward, 1.0 - 0.9 * len(route) / 360)

    def test_timeouts_keep_the_final_state_potential_for_value_bootstrap(self):
        for stage, expected_final in ((None, -0.30), (Actions.pickup, -0.20), (Actions.toggle, -0.05)):
            with self.subTest(stage=stage), closing(MiniGridEpisode(self.environment, 69)) as episode:
                route = shortest_path(episode)
                prefix = () if stage is None else route[:route.index(stage) + 1]
                initial = potential = self.shaping.potential(episode)
                difference = 0.0
                for step in range(360):
                    episode.step(int(prefix[step] if step < len(prefix) else Actions.done))
                    reward, potential = self.shaping.shape(episode, potential)
                    difference += self.shaping.gamma ** step * (reward - episode.reward)
                self.assertTrue(episode.truncated)
                self.assertFalse(episode.terminated)
                self.assertEqual(episode.total_reward, 0.0)
                self.assertEqual(potential, expected_final)
                self.assertAlmostEqual(difference, -initial + self.shaping.gamma ** 360 * potential)


if __name__ == "__main__":
    unittest.main()
