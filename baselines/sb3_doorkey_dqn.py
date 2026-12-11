"""Run the ARM-FM Table 5 parameters with SB3 on the project's DoorKey-6x6 observations."""

import argparse
from contextlib import closing
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from configs import dqn as defaults
from configs import doorkey
from environments.learning_observation import observation_spec
from environments.minigrid_episode import MAX_SEED, MiniGridEpisode
from scripts.dqn import evaluate_policy
from scripts.q_learning import positive_int, seed_value, write_csv


ENVIRONMENT = "MiniGrid-DoorKey-6x6-v0"
OBSERVATION = observation_spec(ENVIRONMENT)
FULL_TRAIN_STEPS = 10_000_000
HIDDEN_SIZE = 128
ARM_FM_DQN_PARAMS = {
    "learning_rate": 1e-4,
    "buffer_size": 1_000_000,
    "learning_starts": 80_000,
    "batch_size": 32,
    "gamma": 0.99,
    "train_freq": 4,
    "gradient_steps": 1,
    "target_update_interval": 2_500,
    "tau": 1.0,
    "exploration_initial_eps": 1.0,
    "exploration_final_eps": 0.01,
    "exploration_fraction": 0.35,
    "n_steps": 1,
}


class DoorKeySB3Env(gym.Env):
    def __init__(self) -> None:
        self.episode = MiniGridEpisode(ENVIRONMENT, 0)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(OBSERVATION.size,), dtype=np.float32)
        self.action_space = self.episode.env.action_space
        self.layout_rng = np.random.default_rng()

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.layout_rng.integers(0, MAX_SEED + 1, dtype=np.uint64))
        else:
            # Match the layout-seed stream used by the project's DQN trainer.
            layout_seed = np.random.SeedSequence(seed).spawn(3)[2]
            self.layout_rng = np.random.default_rng(layout_seed)
        self.episode.reset(seed)
        return OBSERVATION.encode(self.episode), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        episode = self.episode
        episode.step(int(action))
        return (
            OBSERVATION.encode(episode), episode.reward, episode.terminated, episode.truncated,
            {"is_success": episode.success},
        )

    def close(self) -> None:
        self.episode.close()


def predict_action(model: DQN, features: np.ndarray) -> int:
    action, _ = model.predict(features, deterministic=True)
    return int(action.item())


class FixedSeedEvaluation(BaseCallback):
    def __init__(self, episode: MiniGridEpisode, output: Path, interval: int, seed: int, episodes: int) -> None:
        super().__init__()
        self.episode = episode
        self.output = output
        self.interval = interval
        self.seed = seed
        self.episodes = episodes
        self.rows: list[dict] = []
        self.best: dict = {}
        self.best_score = (-1.0, -1.0)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        # At this point the previous rollout's optimizer update has completed.
        if self.num_timesteps % self.interval == 0:
            self.record()

    def record(self) -> None:
        step = self.model.num_timesteps
        metrics, _ = evaluate_policy(self.episode, self.model, self.seed, self.episodes, action_fn=predict_action)
        row = {"train_steps": step, **metrics}
        self.rows.append(row)
        pending_csv = self.output / "evaluation.tmp"
        write_csv(pending_csv, self.rows)
        pending_csv.replace(self.output / "evaluation.csv")

        score = (row["success_rate"], row["mean_return"])
        if score > self.best_score:
            pending_model = self.output / "best.tmp.zip"
            self.model.save(pending_model)
            pending_model.replace(self.output / "best.zip")
            self.best, self.best_score = row, score

        print(f"step={step:8,} success={score[0]:.1%} mean_return={score[1]:.4f}", flush=True)


def train(args: argparse.Namespace) -> None:
    from utils.dqn_plot import save_learning_plot

    start = perf_counter()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    print(f"{ENVIRONMENT} | SB3 DQN | seed={args.seed} | {args.device} | {args.steps:,} steps", flush=True)
    with (
        closing(Monitor(DoorKeySB3Env(), str(output / "training"), info_keywords=("is_success",))) as training,
        closing(MiniGridEpisode(ENVIRONMENT, args.eval_seed)) as episode,
    ):
        model = DQN(
            "MlpPolicy", training, seed=args.seed, device=args.device,
            policy_kwargs={"net_arch": [HIDDEN_SIZE, HIDDEN_SIZE]}, max_grad_norm=10.0,
            **ARM_FM_DQN_PARAMS,
        )
        evaluations = FixedSeedEvaluation(episode, output, args.eval_every, args.eval_seed, args.eval_episodes)
        model.learn(total_timesteps=args.steps, callback=evaluations)
        model.save(output / "final.zip")
        evaluations.record()

    save_learning_plot(output / "learning_curve.png", evaluations.rows, ENVIRONMENT, args.seed, algorithm="SB3 DQN")
    summary = {
        "algorithm": "dqn",
        "implementation": "stable-baselines3",
        "environment": ENVIRONMENT,
        "encoding": OBSERVATION.encoding,
        "versions": {name: version(name) for name in ("torch", "gymnasium", "minigrid", "numpy", "stable-baselines3")},
        "config": {
            **ARM_FM_DQN_PARAMS, "steps": model.num_timesteps, "seed": args.seed, "device": args.device,
            "hidden_size": HIDDEN_SIZE, "max_grad_norm": 10.0,
            "eval_every": args.eval_every, "eval_episodes": args.eval_episodes, "eval_seed": args.eval_seed,
        },
        "best_evaluation": evaluations.best,
        "final_evaluation": evaluations.rows[-1],
        "elapsed_seconds": round(perf_counter() - start, 2),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output.resolve()}")


def evaluate(args: argparse.Namespace) -> None:
    model = DQN.load(args.checkpoint, device=args.device)
    with closing(MiniGridEpisode(ENVIRONMENT, args.seed)) as episode:
        metrics, example = evaluate_policy(episode, model, args.seed, args.episodes, action_fn=predict_action)
    report = {
        "algorithm": "dqn", "implementation": "stable-baselines3", "environment": ENVIRONMENT,
        "checkpoint": str(args.checkpoint), "train_steps": model.num_timesteps,
        "evaluation": metrics, "example": example,
    }
    content = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        args.output.write_text(content, encoding="utf-8")
        print(f"success={metrics['success_rate']:.2%} | {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train DQN with the ARM-FM reference parameters.")
    training.add_argument("--steps", type=positive_int, default=FULL_TRAIN_STEPS)
    training.add_argument("--seed", type=seed_value, default=defaults.SEED)
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    training.add_argument("--eval-every", type=positive_int, default=100_000)
    training.add_argument("--eval-episodes", type=positive_int, default=doorkey.EVAL_EPISODES)
    training.add_argument("--eval-seed", type=seed_value, default=defaults.EVAL_SEED)
    training.add_argument("--output", type=Path, required=True, help="A new run directory.")

    evaluation = commands.add_parser("evaluate", help="Evaluate a saved SB3 .zip on fixed opening seeds.")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--episodes", type=positive_int, default=doorkey.HOLDOUT_EPISODES)
    evaluation.add_argument("--seed", type=seed_value, default=defaults.TEST_SEED)
    evaluation.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluation.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    torch.set_num_threads(defaults.CPU_THREADS)
    if args.command == "train":
        frequency = ARM_FM_DQN_PARAMS["train_freq"]
        if args.steps % frequency or args.eval_every % frequency:
            training.error(f"--steps and --eval-every must be multiples of {frequency}.")
        if args.eval_seed + args.eval_episodes - 1 > MAX_SEED:
            training.error(f"evaluation seeds must stay in 0..{MAX_SEED}")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
