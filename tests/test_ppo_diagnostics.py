import csv
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from agents.ppo import PPOAgent
from buffers.rollout_buffer import RolloutBatch
from environments.dqn_observation import ACTION_COUNT, OBSERVATION_SIZE


class PPODiagnosticsTests(unittest.TestCase):
    def test_metrics_weight_partial_minibatches_and_use_raw_advantages(self):
        agent = PPOAgent(
            hidden_size=8, learning_rate=0.0, clip_ratio=0.2, value_coef=0.5,
            entropy_coef=0.01, max_grad_norm=0.5, device=torch.device("cpu"),
            rng=np.random.default_rng(0),
        )
        with torch.no_grad():
            agent.model.actor.weight.zero_()
            agent.model.actor.bias.zero_()
        ratios = np.array([1.25, 0.75, 1.0], dtype=np.float32)
        batch = RolloutBatch(
            states=np.zeros((3, OBSERVATION_SIZE), dtype=np.float32),
            actions=np.zeros(3, dtype=np.int64),
            old_log_probs=-math.log(ACTION_COUNT) - np.log(ratios),
            advantages=np.array([0.0, 1.0, 2.0], dtype=np.float32),
            returns=np.array([0.0, 2.0, 4.0], dtype=np.float32),
        )

        metrics = agent.learn(batch, epochs=2, batch_size=2)

        self.assertEqual(metrics["minibatches"], 4)
        self.assertAlmostEqual(metrics["entropy"], math.log(ACTION_COUNT), places=6)
        self.assertIn("approx_kl", metrics)
        self.assertAlmostEqual(metrics["approx_kl"], -math.log(15 / 16) / 3, places=6)
        self.assertAlmostEqual(metrics["clip_fraction"], 2 / 3, places=6)
        self.assertAlmostEqual(metrics["explained_variance"], 0.75, places=6)

    def test_training_writes_diagnostics_with_a_blank_for_undefined_variance(self):
        project = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(dir=project) as directory:
            output = Path(directory) / "ppo"
            process = subprocess.run(
                [sys.executable, "-m", "scripts.ppo", "train", "--steps", "3", "--eval-every", "3",
                 "--eval-episodes", "1", "--rollout-steps", "2", "--epochs", "2", "--batch-size", "2",
                 "--hidden-size", "8", "--device", "cpu", "--output", str(output)],
                cwd=project, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            with (output / "updates.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            self.assertEqual([row["train_steps"] for row in rows], ["2", "3"])
            self.assertTrue({"entropy", "approx_kl", "clip_fraction", "explained_variance"} <= rows[0].keys())
            self.assertEqual(rows[1]["explained_variance"], "")
            diagnostic_plot = output / "ppo_diagnostics.png"
            self.assertTrue(diagnostic_plot.is_file())
            self.assertTrue(diagnostic_plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
