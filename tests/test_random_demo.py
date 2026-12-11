import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from environments.minigrid_episode import ENVIRONMENT_IDS, MiniGridEpisode
from scripts.demo_policies import DemoPolicy
from scripts.serve_demo import DemoServer


class EpisodeTests(unittest.TestCase):
    def test_snapshot_matches_all_four_official_environments(self):
        for env_id in ENVIRONMENT_IDS:
            with self.subTest(env_id=env_id):
                episode = MiniGridEpisode(env_id, seed=42)
                try:
                    state = episode.snapshot()
                    self.assertEqual(state["step"], 0)
                    self.assertEqual(state["path"], [state["agent"]["position"]])
                    self.assertEqual(state["grid"], episode.env.unwrapped.grid.encode().tolist())
                    self.assertEqual(state["observation"]["image"], episode.observation["image"].tolist())
                    self.assertEqual(state["observation"]["direction"], state["agent"]["direction"])
                    episode.step()
                    self.assertEqual(episode.snapshot()["step"], 1)
                    self.assertIn(episode.snapshot()["action"]["id"], range(7))
                finally:
                    episode.close()

    def set_up_empty(self):
        episode = MiniGridEpisode(ENVIRONMENT_IDS[0], seed=42)
        self.addCleanup(episode.close)
        return episode

    def test_reseeding_repeats_the_random_trajectory(self):
        episode = self.set_up_empty()

        def trace():
            episode.reset(seed=42)
            result = [episode.snapshot()]
            for _ in range(12):
                episode.step()
                result.append(episode.snapshot())
            return result

        self.assertEqual(trace(), trace())

    def test_reaching_goal_marks_success_and_stops(self):
        episode = self.set_up_empty()
        with patch.object(episode.agent, "act", side_effect=(2, 2, 1, 2, 2)):
            for _ in range(5):
                episode.step()

        state = episode.snapshot()
        self.assertTrue(state["terminated"])
        self.assertFalse(state["truncated"])
        self.assertTrue(state["success"])
        self.assertAlmostEqual(state["total_reward"], 1 - 0.9 * 5 / state["max_steps"])
        self.assertEqual(state["path"], [[1, 1], [2, 1], [3, 1], [3, 2], [3, 3]])
        with self.assertRaises(RuntimeError):
            episode.step()

    def test_time_limit_marks_truncation(self):
        episode = self.set_up_empty()
        with patch.object(episode.agent, "act", return_value=6):
            for _ in range(episode.snapshot()["max_steps"]):
                episode.step()

        state = episode.snapshot()
        self.assertFalse(state["terminated"])
        self.assertTrue(state["truncated"])
        self.assertFalse(state["success"])
        self.assertEqual(state["path"], [[1, 1]])


class DemoHttpTests(unittest.TestCase):
    def setUp(self):
        self.server = DemoServer(port=0, env_id=ENVIRONMENT_IDS[0], seed=42)
        thread = threading.Thread(target=self.server.serve_forever)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def request(self, endpoint, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(self.base + endpoint, data, {"Content-Type": "application/json"})
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as error:
            response = error
        with response:
            return response.code, json.load(response)

    def test_reset_and_stale_step_do_not_advance_the_wrong_episode(self):
        code, first = self.request("/api/state")
        self.assertEqual(code, 200)
        self.assertEqual(first["environments"], list(ENVIRONMENT_IDS))
        code, stepped = self.request("/api/step", {"revision": first["revision"]})
        self.assertEqual((code, stepped["step"]), (200, 1))
        code, conflict = self.request("/api/step", {"revision": first["revision"]})
        self.assertEqual((code, conflict["state"]), (409, stepped))

        code, reset = self.request("/api/reset", {
            "revision": stepped["revision"],
            "environment": ENVIRONMENT_IDS[-1],
            "seed": 7,
        })
        self.assertEqual((code, reset["environment"], reset["seed"], reset["step"]),
                         (200, ENVIRONMENT_IDS[-1], 7, 0))
        self.assertEqual(reset["door"], "locked")
        self.assertNotEqual(reset["revision"], stepped["revision"])

    def test_invalid_reset_leaves_the_live_state_unchanged(self):
        _, first = self.request("/api/state")
        for env_id, seed in (("unknown", 4), (ENVIRONMENT_IDS[0], True), (ENVIRONMENT_IDS[0], -1)):
            code, _ = self.request("/api/reset", {
                "revision": first["revision"], "environment": env_id, "seed": seed,
            })
            self.assertEqual(code, 400)
        self.assertEqual(self.request("/api/state"), (200, first))

    def test_policy_selection_is_scoped_to_the_map_and_used_for_the_step(self):
        fixed, randomized = ENVIRONMENT_IDS[:2]
        self.server.policies[fixed]["q_table"] = DemoPolicy("Q-table", lambda _episode: 2)
        _, first = self.request("/api/state")
        self.assertEqual([item["id"] for item in first["policies"][fixed]], ["random", "q_table"])
        self.assertEqual([item["id"] for item in first["policies"][randomized]], ["random"])
        payload = {"revision": first["revision"], "environment": fixed, "seed": 42, "policy": "q_table"}
        code, selected = self.request("/api/reset", payload)
        self.assertEqual((code, selected["policy"]), (200, "q_table"))
        code, stepped = self.request("/api/step", {"revision": selected["revision"]})
        self.assertEqual((code, stepped["action"]["id"], stepped["agent"]["position"]), (200, 2, [2, 1]))

        code, error = self.request("/api/reset", payload | {
            "revision": stepped["revision"], "environment": randomized,
        })
        self.assertEqual((code, error["error"], error["state"]), (400, "invalid_policy", stepped))
        self.assertEqual(self.request("/api/state"), (200, stepped))

    def test_end_of_episode_is_visible_to_the_client(self):
        _, first = self.request("/api/state")
        with patch.object(self.server.episode.agent, "act", side_effect=(2, 2, 1, 2, 2)):
            state = first
            for _ in range(5):
                code, state = self.request("/api/step", {"revision": state["revision"]})
                self.assertEqual(code, 200)

        code, error = self.request("/api/step", {"revision": state["revision"]})
        self.assertEqual(code, 409)
        self.assertEqual(error["error"], "episode_finished")
        self.assertEqual(error["state"], state)


if __name__ == "__main__":
    unittest.main()
