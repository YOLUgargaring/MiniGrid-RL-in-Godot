import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from configs.doorkey import ENVIRONMENT
from scripts.compare_doorkey import read_doorkey_run, save_doorkey_plot
from scripts.compare_empty import Run


class DoorKeyComparisonTests(unittest.TestCase):
    def test_reads_larger_map_with_required_stage_columns(self):
        with TemporaryDirectory(dir=".") as scratch:
            path = Path(scratch)
            (path / "summary.json").write_text(json.dumps({
                "environment": "MiniGrid-DoorKey-6x6-v0",
                "encoding": "minigrid-doorkey-6x6-global-planes-v1",
                "versions": {"gymnasium": "1.2.3", "minigrid": "3.1.0", "numpy": "2.2.6", "torch": "2.9.1"},
                "config": {"steps": 1000, "seed": 42, "eval_every": 1000, "eval_seed": 10000, "eval_episodes": 2},
            }), encoding="utf-8")
            (path / "evaluation.csv").write_text(
                "train_steps,episodes,first_seed,last_seed,distinct_start_poses,mean_return,mean_success_steps,"
                "distinct_start_states,pickup_rate,door_open_rate,door_cross_rate,success_rate\n"
                "0,2,10000,10001,1,0,,2,0,0,0,0\n"
                "1000,2,10000,10001,1,0.5,12,2,1,1,1,0.5\n",
                encoding="utf-8",
            )
            run = read_doorkey_run(path, "dqn")
        self.assertEqual(run.points[-1]["distinct_start_states"], 2)
        self.assertEqual(run.points[-1]["door_cross_rate"], 1.0)

    def test_plot_keeps_long_successful_rollouts_visible(self):
        run = Run(Path("."), {"environment": ENVIRONMENT}, [
            {"train_steps": 10_000, "episodes": 2, "pickup_rate": 1.0, "door_open_rate": 1.0,
             "door_cross_rate": 1.0, "success_rate": 1.0, "mean_return": 0.46, "mean_success_steps": 150.0},
        ])
        with patch("matplotlib.figure.Figure.savefig", autospec=True) as save:
            save_doorkey_plot(Path("comparison.png"), run, run)
        length_axis = save.call_args.args[0].axes[-1]
        self.assertLessEqual(length_axis.get_ylim()[0], 0)
        self.assertGreaterEqual(length_axis.get_ylim()[1], 150)


if __name__ == "__main__":
    unittest.main()
