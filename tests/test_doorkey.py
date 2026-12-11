from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from minigrid.core.actions import Actions

from agents import dqn, ppo
from configs import dqn as dqn_defaults, ppo as ppo_defaults
from configs.doorkey import ENVIRONMENT
from environments.doorkey_observation import GRID_PLANES, INTERIOR_SIZE, encode_doorkey
from environments.learning_observation import observation_spec
from environments.minigrid_episode import MiniGridEpisode
from environments.shortest_path import shortest_path
from networks.actor_critic import ActorCritic
from networks.q_network import QNetwork
from scripts.dqn import evaluate_policy


LARGER_MAP = "MiniGrid-DoorKey-6x6-v0"


class DoorKeyTests(unittest.TestCase):
    def test_larger_map_inherits_the_door_key_baseline(self):
        for defaults, environments in ((dqn_defaults, dqn_defaults.DQN_ENVIRONMENTS),
                                       (ppo_defaults, ppo_defaults.PPO_ENVIRONMENTS)):
            with self.subTest(algorithm=defaults.__name__):
                self.assertIn(LARGER_MAP, environments)
                self.assertEqual(defaults.ENVIRONMENT_DEFAULTS[LARGER_MAP], defaults.ENVIRONMENT_DEFAULTS[ENVIRONMENT])
                self.assertEqual(defaults.EVAL_EPISODES[LARGER_MAP], 96)
                self.assertEqual(defaults.TEST_EPISODES[LARGER_MAP], 512)

    def test_larger_map_encodes_both_divider_columns(self):
        spec = observation_spec(LARGER_MAP)
        self.assertEqual(spec.encoding, "minigrid-doorkey-6x6-global-planes-v1")
        with closing(MiniGridEpisode(LARGER_MAP, seed=0)) as episode:
            for seed, position, key, door, direction in (
                (0, (1, 3), (2, 3), (3, 1), 1),
                (1, (1, 4), (1, 1), (2, 1), 3),
            ):
                with self.subTest(seed=seed):
                    episode.reset(seed)
                    features = spec.encode(episode)
                    self.assertEqual((spec.size, features.shape, features.dtype), (118, (118,), np.float32))
                    planes = dict(zip(GRID_PLANES, features[:-6].reshape(7, 4, 4)))
                    for name, (x, y) in (("agent", position), ("key", key), ("locked_door", door), ("goal", (4, 4))):
                        self.assertEqual(planes[name][x - 1, y - 1], 1)
                    self.assertEqual(planes["wall"][door[0] - 1].sum(), 3)
                    np.testing.assert_array_equal(features[-6:], [*np.eye(4)[direction], 0, 0])
                    episode.step(Actions.done)
                    self.assertAlmostEqual(float(spec.encode(episode)[-1]), 1 / 360)

    def test_larger_map_evaluates_shortest_routes_and_records_stages(self):
        with closing(MiniGridEpisode(LARGER_MAP, seed=0)) as episode:
            for seed, expected_steps, milestones in (
                (0, 14, {"pickup": 2, "door_open": 8, "door_cross": 10, "goal": 14}),
                (1, 13, {"pickup": 3, "door_open": 6, "door_cross": 8, "goal": 13}),
            ):
                with self.subTest(seed=seed):
                    episode.reset(seed)
                    route = shortest_path(episode)
                    self.assertEqual(len(route), expected_steps)
                    actions = iter(route)
                    metrics, example = evaluate_policy(episode, None, seed, 1, action_fn=lambda *_: next(actions))
                    self.assertEqual(metrics["distinct_start_states"], 1)
                    for field in ("pickup_rate", "door_open_rate", "door_cross_rate", "success_rate", "optimal_path_rate"):
                        self.assertEqual(metrics[field], 1)
                    self.assertEqual(example["milestones"], milestones)
                    self.assertAlmostEqual(metrics["mean_return"], 1 - 0.9 * expected_steps / 360)

    def test_encoder_distinguishes_ground_key_and_three_door_states(self):
        with closing(MiniGridEpisode(ENVIRONMENT, seed=42)) as episode:
            def read():
                observation = encode_doorkey(episode)
                self.assertEqual(observation.shape, (observation_spec(ENVIRONMENT).size,))
                self.assertEqual(observation.dtype, np.float32)
                planes = observation[:-6].reshape(len(GRID_PLANES), INTERIOR_SIZE, INTERIOR_SIZE)
                return dict(zip(GRID_PLANES, planes)), observation[-2:]

            planes, scalars = read()
            self.assertEqual((planes["agent"][0, 1], planes["key"][0, 2], planes["locked_door"][1, 1]), (1, 1, 1))
            np.testing.assert_array_equal(scalars, [0, 0])

            episode.step(Actions.pickup)
            planes, scalars = read()
            self.assertEqual(planes["key"].sum(), 0)
            np.testing.assert_allclose(scalars, [1, 1 / 250])
            episode.step(Actions.left)
            episode.step(Actions.toggle)
            planes, _ = read()
            self.assertEqual((planes["open_door"][1, 1], planes["locked_door"].sum()), (1, 0))
            episode.step(Actions.toggle)
            planes, _ = read()
            self.assertEqual((planes["closed_door"][1, 1], planes["open_door"].sum()), (1, 0))

    def test_evaluation_records_ordered_milestones_and_native_reward(self):
        actions = iter((Actions.pickup, Actions.left, Actions.toggle, Actions.forward,
                        Actions.forward, Actions.right, Actions.forward))
        with closing(MiniGridEpisode(ENVIRONMENT, seed=42)) as episode:
            metrics, example = evaluate_policy(episode, None, 42, 1, action_fn=lambda *_: next(actions))

        self.assertEqual(metrics["distinct_start_states"], 1)
        for field in ("pickup_rate", "door_open_rate", "door_cross_rate", "success_rate"):
            self.assertEqual(metrics[field], 1)
        self.assertEqual(metrics["optimal_path_rate"], 1.0)
        self.assertEqual(metrics["mean_optimal_steps"], 7.0)
        self.assertEqual(metrics["mean_excess_steps"], 0.0)
        self.assertAlmostEqual(metrics["mean_return"], 1 - 0.9 * 7 / 250)
        self.assertEqual(example["milestones"], {"pickup": 1, "door_open": 3, "door_cross": 5, "goal": 7})
        self.assertEqual(example["key_position"], (1, 3))
        self.assertEqual(example["door_position"], (2, 2))

    def test_optimality_includes_failures_and_counts_extra_successful_steps(self):
        route = (Actions.pickup, Actions.left, Actions.toggle, Actions.forward,
                 Actions.forward, Actions.right, Actions.forward)
        for prefix, optimal_rate in (((), 0.5), ((Actions.right, Actions.left), 0.0)):
            with self.subTest(extra=len(prefix)), closing(MiniGridEpisode(ENVIRONMENT, seed=42)) as episode:
                actions = iter(prefix + route + (Actions.done,) * 250)
                metrics, example = evaluate_policy(episode, None, 42, 2, action_fn=lambda *_: next(actions))

                self.assertEqual(metrics["success_rate"], 0.5)
                self.assertEqual(metrics["optimal_path_rate"], optimal_rate)
                self.assertEqual(metrics["mean_excess_steps"], len(prefix))
                self.assertEqual(example["optimal_steps"], 7)
                self.assertEqual(len(example["optimal_actions"]), 7)
                self.assertEqual(example["excess_steps"], len(prefix))

    def test_checkpoint_round_trip_uses_the_doorkey_input_and_checks_the_map(self):
        spec = observation_spec(ENVIRONMENT)
        with TemporaryDirectory(dir=".") as scratch, closing(MiniGridEpisode(ENVIRONMENT, 42)) as episode:
            for agent, network in ((dqn, QNetwork), (ppo, ActorCritic)):
                with self.subTest(algorithm=agent.__name__):
                    path = Path(scratch) / (agent.__name__ + ".pt")
                    model = network(spec.size, 16, 7)
                    agent.save_checkpoint(path, model, ENVIRONMENT, 10)
                    record = torch.load(path, weights_only=True)
                    self.assertEqual(record["encoding"], spec.encoding)
                    loaded, env_id, steps = agent.load_checkpoint(path, expected_env=ENVIRONMENT)
                    self.assertEqual((env_id, steps), (ENVIRONMENT, 10))
                    features = spec.encode(episode)
                    self.assertEqual(agent.greedy_action(model, features), agent.greedy_action(loaded, features))
                    with self.assertRaises(ValueError):
                        agent.load_checkpoint(path, expected_env="MiniGrid-Empty-5x5-v0")
                    original = path.read_bytes()
                    with self.assertRaisesRegex(ValueError, "observation size"):
                        agent.save_checkpoint(path, network(151, 16, 7), ENVIRONMENT, 20)
                    self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
