from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from agents.ppo import PPOAgent, clipped_policy_loss, greedy_action, load_checkpoint, save_checkpoint
from buffers.rollout_buffer import RolloutBuffer, generalized_advantages
from configs.ppo import PPO_ENVIRONMENTS
from environments.dqn_observation import OBSERVATION_SIZE


class PPOTests(unittest.TestCase):
    def test_gae_bootstraps_timeouts_and_cuts_both_episode_boundaries(self):
        advantages = generalized_advantages(
            rewards=np.array([1, 2, 3, 4], dtype=np.float32),
            values=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
            next_values=np.array([0.2, 5, 7, 0.8], dtype=np.float32),
            terminated=np.array([False, False, True, False]),
            truncated=np.array([False, True, False, False]),
            gamma=0.9,
            gae_lambda=0.8,
        )

        np.testing.assert_allclose(advantages, [5.616, 6.3, 2.7, 4.32], rtol=1e-6)

    def test_clipped_loss_handles_positive_and_negative_advantages(self):
        loss = clipped_policy_loss(
            torch.log(torch.tensor([1.4, 0.6])), torch.zeros(2),
            torch.tensor([1.0, -1.0]), clip_ratio=0.2,
        )

        torch.testing.assert_close(loss, torch.tensor(-0.2))

    def test_rollout_uses_recorded_value_and_log_probability(self):
        buffer = RolloutBuffer(2, OBSERVATION_SIZE)
        inputs = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        buffer.add(inputs, 2, -1.5, 0.2, 1.0, 4.0, True, False)
        inputs.fill(8.0)
        buffer.add(inputs, 1, -2.0, 0.3, 1.0, 5.0, False, True)

        batch = buffer.finish(gamma=0.9, gae_lambda=0.95)

        np.testing.assert_array_equal(batch.states[:, 0], [0.0, 8.0])
        np.testing.assert_allclose(batch.old_log_probs, [-1.5, -2.0])
        np.testing.assert_allclose(batch.advantages, [0.8, 5.2])
        np.testing.assert_allclose(batch.returns, [1.0, 5.5])

    def test_optimizer_updates_both_actor_and_critic_with_partial_batches(self):
        agent = self.make_agent()
        buffer = RolloutBuffer(3, OBSERVATION_SIZE)
        for index in range(3):
            state = np.full(OBSERVATION_SIZE, index / 2, dtype=np.float32)
            action, log_prob, value = agent.act(state)
            buffer.add(state, action, log_prob, value, float(index), 0.0, True, False)
        batch = buffer.finish(gamma=0.9, gae_lambda=0.95)
        before = {name: weight.detach().clone() for name, weight in agent.model.named_parameters()}

        metrics = agent.learn(batch, epochs=2, batch_size=2)

        self.assertEqual(metrics["minibatches"], 4)
        self.assertTrue(np.isfinite(metrics["value_loss"]))
        params = dict(agent.model.named_parameters())
        self.assertFalse(torch.equal(before["actor.weight"], params["actor.weight"]))
        self.assertFalse(torch.equal(before["critic.weight"], params["critic.weight"]))

    def test_single_transition_keeps_the_policy_gradient(self):
        agent = self.make_agent()
        agent.entropy_coef = 0.0
        state = np.ones(OBSERVATION_SIZE, dtype=np.float32)
        buffer = RolloutBuffer(1, OBSERVATION_SIZE)
        action, log_prob, value = agent.act(state)
        buffer.add(state, action, log_prob, value, value + 1.0, 0.0, True, False)
        before = agent.model.actor.bias.detach().clone()

        agent.learn(buffer.finish(gamma=0.9, gae_lambda=0.95), epochs=1, batch_size=1)

        self.assertGreater(agent.model.actor.bias[action].item(), before[action].item())

    def test_checkpoint_reloads_actor_and_critic_for_the_trained_map(self):
        agent = self.make_agent()
        inputs = np.ones(OBSERVATION_SIZE, dtype=np.float32)
        with TemporaryDirectory(dir=".") as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, agent.model, PPO_ENVIRONMENTS[0], 50)
            model, environment, steps = load_checkpoint(path)
            self.assertEqual((environment, steps), (PPO_ENVIRONMENTS[0], 50))
            self.assertEqual(greedy_action(model, inputs), greedy_action(agent.model, inputs))
            for actual, expected in zip(model(torch.from_numpy(inputs)), agent.model(torch.from_numpy(inputs))):
                torch.testing.assert_close(actual, expected)
            with self.assertRaises(ValueError):
                load_checkpoint(path, expected_env=PPO_ENVIRONMENTS[1])

    @staticmethod
    def make_agent():
        torch.manual_seed(42)
        return PPOAgent(
            hidden_size=16, learning_rate=0.001, clip_ratio=0.2, value_coef=0.5,
            entropy_coef=0.01, max_grad_norm=0.5, device=torch.device("cpu"),
            rng=np.random.default_rng(42),
        )


if __name__ == "__main__":
    unittest.main()
