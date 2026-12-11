import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from minigrid.core.actions import Actions
import torch

from agents import dqn, ppo
from configs import doorkey
from environments.dqn_observation import ACTION_COUNT
from environments.learning_observation import observation_spec
from networks.actor_critic import ActorCritic
from networks.q_network import QNetwork


FIXED = "MiniGrid-Empty-5x5-v0"
RANDOM = "MiniGrid-Empty-Random-6x6-v0"
VERSIONS = {"gymnasium": "1.2.3", "minigrid": "3.1.0", "numpy": "2.2.6", "torch": "2.9.1"}


def write_checkpoint(path, *, algorithm="dqn", environment=FIXED, steps=10, hidden_size=2, succeeds=False):
    size = observation_spec(environment).size
    model = QNetwork if algorithm == "dqn" else ActorCritic
    network = model(size, hidden_size, ACTION_COUNT)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        if succeeds:
            # On fixed Empty, go forward and turn right only when facing east at the east wall.
            ahead_object = (3 * 7 + 5) * 3
            network.layers[0].weight[0, ahead_object] = 1.0
            network.layers[0].weight[0, -4] = 1.0
            network.layers[0].bias[0] = -1.15
            network.layers[2].weight[0, 0] = 1.0
            network.layers[4].weight[Actions.right, 0] = 1.0
            network.layers[4].bias[Actions.forward] = 0.01
    agent = dqn if algorithm == "dqn" else ppo
    agent.save_checkpoint(path, network, environment, steps)


def write_run(path, seed, *, algorithm=None, environment=FIXED, succeeds=False):
    path.mkdir()
    summary = {
        "environment": environment,
        "encoding": observation_spec(environment).encoding,
        "versions": VERSIONS,
        "config": {
            "env": environment, "seed": seed, "steps": 10, "hidden_size": 2, "gamma": 0.9,
            "eval_seed": 20011, "eval_episodes": 1,
        },
    }
    if algorithm is not None:
        summary["algorithm"] = algorithm
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    write_checkpoint(path / "final.pt", algorithm=algorithm or "dqn", environment=environment, succeeds=succeeds)


def stats_args(output, *runs, episodes=2, seed=20010):
    return ["--runs", *map(str, runs), "--episodes", str(episodes), "--eval-seed", str(seed), "--output", str(output)]


class SeedStatisticsTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir=".")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.first, self.second, self.output = (self.root / name for name in ("seed 42", "seed 43", "report"))

    def assert_cli_error(self, message, *runs, **args):
        from scripts.seed_statistics import main

        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main(stats_args(self.output, *runs, **args))
        self.assertEqual(error.exception.code, 2)
        self.assertIn(message, stderr.getvalue())

    def test_reloads_legacy_dqn_runs_and_summarizes_per_seed_scores(self):
        write_run(self.first, 42, succeeds=True)
        write_run(self.second, 43, algorithm="dqn")
        command = [sys.executable, "-B", "-m", "scripts.seed_statistics",
                   *stats_args(self.output, self.first, self.second)]

        result = subprocess.run(command, capture_output=True, timeout=45)

        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["algorithm"], "dqn")
        self.assertEqual(summary["training_seeds"], [42, 43])
        self.assertEqual(summary["train_steps"], 10)
        evaluation = summary["evaluation"]
        self.assertEqual(evaluation["episodes"], 2)
        self.assertEqual((evaluation["first_seed"], evaluation["last_seed"]), (20010, 20011))
        self.assertEqual(evaluation["distinct_start_poses"], 1)
        self.assertEqual(evaluation["device"], "cpu")
        self.assertEqual(evaluation["periodic_eval_seed_overlap"], 1)
        self.assertEqual(evaluation["versions"]["torch"], torch.__version__)
        metrics = summary["metrics"]
        for field in ("success_rate", "optimal_path_rate"):
            stat = metrics[field]
            self.assertEqual(stat["count"], 2)
            self.assertEqual((stat["mean"], stat["min"], stat["max"]), (0.5, 0.0, 1.0))
            self.assertAlmostEqual(stat["sample_std"], 0.7071067812)
        self.assertAlmostEqual(metrics["mean_return"]["mean"], 0.4775)
        self.assertEqual(metrics["mean_optimal_steps"]["mean"], 5.0)
        for field, expected in (("mean_success_steps", 5.0), ("mean_excess_steps", 0.0)):
            self.assertEqual(metrics[field], {
                "count": 1, "mean": expected, "sample_std": None, "min": expected, "max": expected,
            })
        with (self.output / "runs.csv").open(encoding="utf-8", newline="") as file:
            success, failure = list(csv.DictReader(file))
        self.assertEqual((success["training_seed"], failure["training_seed"]), ("42", "43"))
        self.assertEqual((success["first_seed"], failure["last_seed"]), ("20010", "20011"))
        self.assertEqual(success["run_path"], str(self.first.resolve()))
        self.assertEqual((failure["mean_success_steps"], failure["mean_excess_steps"]), ("", ""))

    def test_summarizes_ppo_door_key_stages_when_all_runs_fail(self):
        from scripts.seed_statistics import main

        write_run(self.first, 42, algorithm="ppo", environment=doorkey.ENVIRONMENT)
        write_run(self.second, 43, algorithm="ppo", environment=doorkey.ENVIRONMENT)

        with redirect_stdout(io.StringIO()):
            main(stats_args(self.output, self.first, self.second))

        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["algorithm"], "ppo")
        for field in ("success_rate", "pickup_rate", "door_open_rate", "door_cross_rate", "optimal_path_rate"):
            self.assertEqual(summary["metrics"][field], {
                "count": 2, "mean": 0.0, "sample_std": 0.0, "min": 0.0, "max": 0.0,
            })
        for field in ("mean_success_steps", "mean_excess_steps"):
            self.assertEqual(summary["metrics"][field], {
                "count": 0, "mean": None, "sample_std": None, "min": None, "max": None,
            })

    def test_requires_two_distinct_training_seeds(self):
        write_run(self.first, 42)
        write_run(self.second, 42)

        self.assert_cli_error("at least two", self.first)
        self.assert_cli_error("duplicate training seed 42", self.first, self.second)
        self.assertFalse(self.output.exists())

    def test_larger_door_key_summary_includes_start_states_and_stages(self):
        from scripts.seed_statistics import main

        environment = "MiniGrid-DoorKey-6x6-v0"
        write_run(self.first, 42, algorithm="ppo", environment=environment)
        write_run(self.second, 43, algorithm="ppo", environment=environment)
        with redirect_stdout(io.StringIO()):
            main(stats_args(self.output, self.first, self.second))

        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["evaluation"]["distinct_start_states"], 2)
        for stage in ("pickup_rate", "door_open_rate", "door_cross_rate"):
            self.assertEqual(summary["metrics"][stage]["count"], 2)

    def test_rejects_incomparable_training_runs(self):
        write_run(self.first, 42)
        write_run(self.second, 43)
        path = self.second / "summary.json"
        original = path.read_text(encoding="utf-8")
        config = json.loads(original)["config"]
        for message, changes in (
            ("algorithm", {"algorithm": "ppo"}),
            ("environment", {"environment": RANDOM, "config": config | {"env": RANDOM}}),
            ("encoding", {"encoding": "unrelated-encoding"}),
            ("config.steps", {"config": config | {"steps": 9}}),
            ("config.gamma", {"config": config | {"gamma": 0.98}}),
            ("versions", {"versions": VERSIONS | {"torch": "2.9.0"}}),
        ):
            with self.subTest(message=message):
                path.write_text(json.dumps(json.loads(original) | changes), encoding="utf-8")
                self.assert_cli_error(message, self.first, self.second)
                self.assertFalse(self.output.exists())

    def test_rejects_final_checkpoint_inconsistent_with_its_metadata(self):
        write_run(self.first, 42)
        write_run(self.second, 43)
        for message, parameters in (
            ("incompatible checkpoint", {"algorithm": "ppo"}),
            ("expected MiniGrid-Empty-5x5-v0", {"environment": RANDOM}),
            ("expected 10 training steps", {"steps": 9}),
            ("expected hidden size 2", {"hidden_size": 3}),
        ):
            with self.subTest(message=message):
                write_checkpoint(self.second / "final.pt", **parameters)
                self.assert_cli_error(message, self.first, self.second)
                self.assertFalse(self.output.exists())

    def test_rejects_evaluation_seed_window_overflow(self):
        write_run(self.first, 42)
        write_run(self.second, 43)

        self.assert_cli_error("evaluation seeds", self.first, self.second, seed=2**32 - 1)
        self.assertFalse(self.output.exists())

    def test_keeps_existing_report_intact(self):
        write_run(self.first, 42)
        write_run(self.second, 43)
        self.output.mkdir()
        report = self.output / "summary.json"
        report.write_text("original report", encoding="utf-8")

        self.assert_cli_error("already exists", self.first, self.second)
        self.assertEqual(report.read_text(encoding="utf-8"), "original report")
        self.assertFalse((self.output / "runs.csv").exists())


if __name__ == "__main__":
    unittest.main()
