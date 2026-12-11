import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from configs.dqn import DQN_ENVIRONMENTS
from environments.minigrid_episode import ENVIRONMENT_IDS, MiniGridEpisode
from scripts.demo_policies import load_demo_policies


class DemoPolicyTests(unittest.TestCase):
    def test_q_table_loads_only_for_fixed_empty(self):
        fixed = DQN_ENVIRONMENTS[0]
        with TemporaryDirectory(dir=".") as scratch:
            manifest = Path(scratch) / "models.json"
            checkpoint = (Path(scratch) / "q_table.npy").resolve()
            table = np.zeros((5, 5, 4, 7))
            table[1, 1, 0, 2] = 1.0
            np.save(checkpoint, table, allow_pickle=False)
            manifest.write_text(json.dumps({fixed: {"q_table": str(checkpoint)}}), encoding="utf-8")

            policies = load_demo_policies(manifest)
            episode = MiniGridEpisode(fixed, seed=42)
            try:
                self.assertEqual(policies[fixed]["q_table"].act(episode), 2)
            finally:
                episode.close()
            for environment in ENVIRONMENT_IDS[1:]:
                self.assertEqual(set(policies[environment]), {"random"})

    def test_q_table_cannot_be_registered_for_random_empty(self):
        with TemporaryDirectory(dir=".") as scratch:
            manifest = Path(scratch) / "models.json"
            manifest.write_text(json.dumps({
                DQN_ENVIRONMENTS[1]: {"q_table": "missing.npy"},
            }), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Q-table"):
                load_demo_policies(manifest)


if __name__ == "__main__":
    unittest.main()
