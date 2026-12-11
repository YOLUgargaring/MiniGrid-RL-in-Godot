import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image


FIXED = "MiniGrid-Empty-5x5-v0"
RANDOM = "MiniGrid-Empty-Random-6x6-v0"


def write_run(path, environment, evaluations, *, algorithm=None, first_seed=10000, distinct_poses=None):
    episodes = 1 if environment == FIXED else 2
    poses = episodes if distinct_poses is None else distinct_poses
    path.mkdir()
    summary = {
        "environment": environment,
        "encoding": "minigrid-symbolic-7x7-plus-direction-v1",
        "versions": {"gymnasium": "1.2.3", "minigrid": "3.1.0", "numpy": "2.2.6", "torch": "2.9.1"},
        "config": {"seed": 42, "steps": 10, "eval_seed": first_seed, "eval_episodes": episodes, "eval_every": 5},
    }
    if algorithm is not None:
        summary["algorithm"] = algorithm
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with (path / "evaluation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "train_steps", "episodes", "first_seed", "last_seed", "distinct_start_poses",
            "success_rate", "mean_return", "mean_success_steps",
        ])
        for steps, success, mean_return, mean_success_steps in evaluations:
            writer.writerow([
                steps, episodes, first_seed, first_seed + episodes - 1, poses,
                success, mean_return, mean_success_steps,
            ])


def run_comparison(output, *paths):
    command = [sys.executable, "-B", "-m", "scripts.compare_empty", "--output", str(output)]
    for dqn, ppo in paths:
        command.extend(["--pair", str(dqn), str(ppo)])
    return subprocess.run(command, capture_output=True, timeout=30)


class CompareEmptyTests(unittest.TestCase):
    def test_rejects_runs_with_different_evaluation_seeds(self):
        with TemporaryDirectory(dir=".") as scratch:
            root = Path(scratch)
            dqn, ppo, output = (root / name for name in ("dqn", "ppo", "comparison"))
            evaluations = [(0, 0, 0, None), (5, 1, 0.955, 5), (10, 1, 0.955, 5)]
            write_run(dqn, FIXED, evaluations)
            write_run(ppo, FIXED, evaluations, algorithm="ppo", first_seed=10001)

            result = run_comparison(output, (dqn, ppo))

            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(b"evaluation seeds", result.stderr)
            self.assertFalse(output.exists())

    def test_rejects_runs_with_different_measured_checkpoints(self):
        with TemporaryDirectory(dir=".") as scratch:
            root = Path(scratch)
            dqn, ppo, output = (root / name for name in ("dqn", "ppo", "comparison"))
            write_run(dqn, FIXED, [(0, 0, 0, None), (5, 1, 0.955, 5), (10, 1, 0.955, 5)])
            write_run(ppo, FIXED, [(0, 0, 0, None), (10, 1, 0.955, 5)], algorithm="ppo")

            result = run_comparison(output, (dqn, ppo))

            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(b"checkpoint grid", result.stderr)
            self.assertFalse(output.exists())

    def test_rejects_runs_with_different_evaluation_start_pose_counts(self):
        with TemporaryDirectory(dir=".") as scratch:
            root = Path(scratch)
            dqn, ppo, output = (root / name for name in ("dqn", "ppo", "comparison"))
            evaluations = [(0, 0, 0, None), (10, 1, 0.96, 4)]
            write_run(dqn, RANDOM, evaluations)
            write_run(ppo, RANDOM, evaluations, algorithm="ppo", distinct_poses=1)

            result = run_comparison(output, (dqn, ppo))
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(b"evaluation start-pose count", result.stderr)
            self.assertFalse(output.exists())

    def test_renders_two_maps_and_summarizes_measured_evaluations(self):
        with TemporaryDirectory(dir=".") as scratch:
            root = Path(scratch)
            dqn_fixed, ppo_fixed, dqn_random, ppo_random = (root / name for name in (
                "dqn fixed", "ppo fixed", "dqn random", "ppo random",
            ))
            output = root / "comparison"
            write_run(dqn_fixed, FIXED, [(0, 0, 0, None), (5, 1, 0.955, 5), (10, 1, 0.955, 5)])
            write_run(ppo_fixed, FIXED, [(0, 0, 0, None), (5, 1, 0.946, 6), (10, 0, 0, None)], algorithm="ppo")
            write_run(dqn_random, RANDOM, [(0, 0, 0, None), (5, 0.5, 0.4875, 4), (10, 1, 0.9625, 6)])
            write_run(ppo_random, RANDOM, [(0, 0, 0, None), (5, 0.5, 0.4875, 4), (10, 0.5, 0.4875, 4)], algorithm="ppo")

            result = run_comparison(output, (dqn_fixed, ppo_fixed), (dqn_random, ppo_random))

            self.assertEqual(result.returncode, 0, result.stderr)
            with Image.open(output / "comparison.png") as chart:
                self.assertEqual(chart.format, "PNG")
                self.assertGreater(chart.width, chart.height)
                chart.verify()
            pairs = json.loads((output / "summary.json").read_text(encoding="utf-8"))["pairs"]
            self.assertEqual([pair["environment"] for pair in pairs], [FIXED, RANDOM])
            fixed, random = pairs
            self.assertEqual(random["checkpoints"], [0, 5, 10])
            self.assertEqual(random["evaluation"], {"episodes": 2, "first_seed": 10000, "last_seed": 10001})
            self.assertEqual(random["dqn"]["run_path"], str(dqn_random.resolve()))
            self.assertEqual(random["dqn"]["final_evaluation"]["mean_return"], 0.9625)
            self.assertEqual(random["ppo"]["final_evaluation"]["success_rate"], 0.5)
            self.assertEqual(random["dqn"]["first_full_success_train_steps"], 10)
            self.assertEqual(fixed["ppo"]["first_full_success_train_steps"], 5)
            self.assertIsNone(random["ppo"]["first_full_success_train_steps"])
            self.assertIsNone(fixed["ppo"]["final_evaluation"]["mean_success_steps"])


if __name__ == "__main__":
    unittest.main()
