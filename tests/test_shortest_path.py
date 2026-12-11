from contextlib import closing
import unittest

from minigrid.core.actions import Actions

from environments.minigrid_episode import MiniGridEpisode
from environments.shortest_path import shortest_path


class ShortestPathTests(unittest.TestCase):
    def assert_reaches_goal(self, episode: MiniGridEpisode, actions: tuple[Actions, ...]):
        steps_before = episode.steps
        for action in actions:
            self.assertIsInstance(action, Actions)
            self.assertFalse(episode.finished)
            episode.step(action)
        self.assertTrue(episode.success)
        self.assertEqual(episode.steps - steps_before, len(actions))

    def test_empty_fixed_route_counts_the_turn(self):
        with closing(MiniGridEpisode("MiniGrid-Empty-5x5-v0", seed=42)) as episode:
            actions = shortest_path(episode)
            self.assertEqual(actions, (Actions.forward, Actions.forward, Actions.right,
                                       Actions.forward, Actions.forward))
            self.assert_reaches_goal(episode, actions)
            self.assertEqual(shortest_path(episode), ())

    def test_empty_random_route_uses_the_current_pose(self):
        with closing(MiniGridEpisode("MiniGrid-Empty-Random-6x6-v0", seed=42)) as episode:
            for seed, expected_steps in ((42, 4), (7, 2), (422, 5)):
                with self.subTest(seed=seed):
                    episode.reset(seed)
                    actions = shortest_path(episode)
                    self.assertEqual(len(actions), expected_steps)
                    self.assert_reaches_goal(episode, actions)

    def test_locked_door_routes_pick_up_key_before_opening_door(self):
        with closing(MiniGridEpisode("MiniGrid-DoorKey-5x5-v0", seed=42)) as episode:
            for seed, expected_steps in ((42, 7), (422, 12)):
                with self.subTest(seed=seed):
                    episode.reset(seed)
                    before = episode.snapshot()
                    actions = shortest_path(episode)
                    self.assertEqual(episode.snapshot(), before)
                    self.assertEqual(len(actions), expected_steps)
                    self.assertLess(actions.index(Actions.pickup), actions.index(Actions.toggle))
                    self.assert_reaches_goal(episode, actions)

    def test_closed_unlocked_door_opens_after_key_is_dropped(self):
        with closing(MiniGridEpisode("MiniGrid-DoorKey-5x5-v0", seed=42)) as episode:
            for action in (Actions.pickup, Actions.left, Actions.toggle, Actions.toggle,
                           Actions.left, Actions.drop, Actions.right):
                episode.step(action)

            actions = shortest_path(episode)
            self.assertEqual(actions, (Actions.toggle, Actions.forward, Actions.forward,
                                       Actions.right, Actions.forward))
            self.assert_reaches_goal(episode, actions)


if __name__ == "__main__":
    unittest.main()
