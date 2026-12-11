import unittest

import numpy as np

from agents.q_learning import QLearningAgent
from environments.minigrid_episode import MiniGridEpisode
from scripts.q_learning import EMPTY_ENV, q_shape, run_episode


class QLearningTests(unittest.TestCase):
    def make_empty(self):
        episode = MiniGridEpisode(EMPTY_ENV, seed=42)
        self.addCleanup(episode.close)
        return episode

    def test_terminal_update_uses_only_immediate_reward(self):
        agent = QLearningAgent((5, 5, 4, 7), seed=42, alpha=0.5, gamma=0.5)
        state = (3, 2, 1)
        goal = (3, 3, 1)
        agent.q_table[goal][0] = 4.0

        agent.update(state, 2, 1.0, goal, terminated=True)

        self.assertAlmostEqual(agent.q_table[state][2], 0.5)
        self.assertAlmostEqual(agent.q_table[goal][0], 4.0)

    def test_timeout_uses_the_final_observation_to_bootstrap(self):
        episode = self.make_empty()
        episode.env.unwrapped.max_steps = 1
        agent = QLearningAgent(q_shape(episode), seed=42, alpha=0.5, gamma=0.5)
        agent.q_table[1, 1, 0, 2] = 1.0
        agent.q_table[2, 1, 0, 1] = 4.0

        result = run_episode(episode, agent, learn=True)

        self.assertFalse(result["terminated"])
        self.assertTrue(result["truncated"])
        self.assertAlmostEqual(agent.q_table[1, 1, 0, 2], 1.5)

    def test_invalid_explicit_action_does_not_advance_the_environment(self):
        episode = self.make_empty()
        initial = episode.snapshot()

        with self.assertRaises(ValueError):
            episode.step(7)

        self.assertEqual(episode.snapshot(), initial)

    def test_greedy_rollout_includes_turns_and_preserves_the_table(self):
        episode = self.make_empty()
        agent = QLearningAgent(q_shape(episode), seed=42)
        self.assertEqual(agent.q_table.shape, (5, 5, 4, 7))
        agent.q_table[1, 1, 0, 2] = 1
        agent.q_table[2, 1, 0, 2] = 1
        agent.q_table[3, 1, 0, 1] = 1
        agent.q_table[3, 1, 1, 2] = 1
        agent.q_table[3, 2, 1, 2] = 1
        previous = agent.q_table.copy()
        trace = []

        result = run_episode(episode, agent, trace=trace)

        self.assertTrue(result["success"])
        self.assertEqual(result["steps"], 5)
        self.assertAlmostEqual(result["return"], 0.955)
        self.assertEqual([step["action"] for step in trace], [2, 2, 1, 2, 2])
        self.assertEqual(episode.path, [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)])
        np.testing.assert_array_equal(agent.q_table, previous)

    def test_exploration_covers_all_official_actions_reproducibly(self):
        first = QLearningAgent((5, 5, 4, 7), seed=42)
        second = QLearningAgent((5, 5, 4, 7), seed=42)
        sample = [first.act((1, 1, 0), epsilon=1.0) for _ in range(80)]

        self.assertEqual(sample, [second.act((1, 1, 0), epsilon=1.0) for _ in sample])
        self.assertEqual(set(sample), set(range(7)))


if __name__ == "__main__":
    unittest.main()
