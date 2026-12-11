import argparse
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
import torch

from agents.ppo import PPOAgent, greedy_action, load_checkpoint, save_checkpoint
from buffers.rollout_buffer import RolloutBuffer
from configs import ppo as defaults
from configs.doorkey import ENVIRONMENTS as DOORKEY_ENVIRONMENTS
from environments.doorkey_pbrs import DoorKeyPBRS
from environments.learning_observation import observation_spec
from environments.minigrid_episode import MAX_SEED, MiniGridEpisode
from scripts.dqn import evaluate_policy
from scripts.q_learning import positive_int, seed_value, write_csv


def train(args: argparse.Namespace, device: torch.device) -> None:
    from utils.dqn_plot import save_learning_plot
    from utils.ppo_diagnostics_plot import save_ppo_diagnostics

    if args.eval_seed + args.eval_episodes - 1 > MAX_SEED:
        raise ValueError(f"evaluation seeds must stay in 0..{MAX_SEED}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    output = args.output or Path(defaults.OUTPUT_ROOT) / f"{args.env}-s{args.seed}-{stamp}"
    output.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(args.seed)
    shuffle_seed, environment_seed = np.random.SeedSequence(args.seed).spawn(2)
    spec = observation_spec(args.env)
    agent = PPOAgent(
        hidden_size=args.hidden_size, learning_rate=args.learning_rate, clip_ratio=args.clip_ratio,
        value_coef=args.value_coef, entropy_coef=args.entropy_coef, max_grad_norm=args.max_grad_norm,
        device=device, rng=np.random.default_rng(shuffle_seed), observation_size=spec.size,
    )
    environment_rng = np.random.default_rng(environment_seed)
    train_rows, update_rows, eval_rows = [], [], []
    train_steps = 0
    best_score = (-1.0, -1.0)
    best_result, best_example = {}, {}
    checkpoints = list(range(0, args.steps, args.eval_every)) + [args.steps]
    shaping = None
    if args.reward_shaping == "pbrs":
        shaping = DoorKeyPBRS(args.gamma, args.pbrs_phi_no_key, args.pbrs_phi_has_key, args.pbrs_phi_unlocked)
    algorithm = "MLP-PPO-PBRS" if shaping is not None else "MLP-PPO"
    print(f"{args.env} | {algorithm} | seed={args.seed} | device={device}", flush=True)

    with (
        closing(MiniGridEpisode(args.env, args.seed)) as training,
        closing(MiniGridEpisode(args.env, args.eval_seed)) as evaluation,
    ):
        features = spec.encode(training)
        if shaping is not None:
            potential = shaping.potential(training)
            shaped_return = 0.0
        for checkpoint in checkpoints:
            while train_steps < checkpoint:
                size = min(args.rollout_steps, checkpoint - train_steps)
                rollout = RolloutBuffer(size, spec.size)
                for _ in range(size):
                    action, log_prob, value = agent.act(features)
                    training.step(action)
                    next_features = spec.encode(training)
                    next_value = 0.0 if training.terminated else agent.value(next_features)
                    reward = training.reward
                    if shaping is not None:
                        reward, potential = shaping.shape(training, potential)
                        shaped_return += reward
                    rollout.add(
                        features, action, log_prob, value, reward, next_value,
                        training.terminated, training.truncated,
                    )
                    train_steps += 1
                    features = next_features

                    if training.finished or train_steps == args.steps:
                        row = {
                            "episode": len(train_rows) + 1,
                            "train_steps": train_steps,
                            "seed": training.seed,
                            "steps": training.steps,
                            "return": training.total_reward,
                            "success": training.success,
                            "terminated": training.terminated,
                            "truncated": training.truncated,
                        }
                        if shaping is not None:
                            row["shaped_return"] = shaped_return
                        train_rows.append(row)
                        if train_steps < args.steps:
                            training.reset(int(environment_rng.integers(0, MAX_SEED + 1, dtype=np.uint64)))
                            features = spec.encode(training)
                            if shaping is not None:
                                potential = shaping.potential(training)
                                shaped_return = 0.0

                batch = rollout.finish(args.gamma, args.gae_lambda)
                update_metrics = agent.learn(batch, epochs=args.epochs, batch_size=args.batch_size)
                update_rows.append({"train_steps": train_steps, "rollout_steps": size, **update_metrics})

            metrics, example = evaluate_policy(
                evaluation, agent.model, args.eval_seed, args.eval_episodes, action_fn=greedy_action,
            )
            result = {"train_steps": train_steps, **metrics}
            eval_rows.append(result)
            score = (metrics["success_rate"], metrics["mean_return"])
            if score > best_score:
                best_score, best_result, best_example = score, result, example
                save_checkpoint(output / "best.pt", agent.model, args.env, train_steps)
            print(
                f"step={train_steps:6}  success={metrics['success_rate']:.1%}  "
                f"return={metrics['mean_return']:.3f}  mean_success_steps={metrics['mean_success_steps']}",
                flush=True,
            )

    save_checkpoint(output / "final.pt", agent.model, args.env, train_steps)
    write_csv(output / "training.csv", train_rows)
    write_csv(output / "updates.csv", update_rows)
    write_csv(output / "evaluation.csv", eval_rows)
    excluded = {"command", "output"}
    if shaping is None:
        excluded.update(("reward_shaping", "pbrs_phi_no_key", "pbrs_phi_has_key", "pbrs_phi_unlocked"))
    summary = {
        "algorithm": "ppo",
        "environment": args.env,
        "encoding": spec.encoding,
        "versions": {package: version(package) for package in ("torch", "gymnasium", "minigrid", "numpy")},
        "config": {key: value for key, value in vars(args).items() if key not in excluded},
        "optimizer_updates": sum(row["minibatches"] for row in update_rows),
        "best_evaluation": best_result,
        "best_example": best_example,
        "final_evaluation": eval_rows[-1],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_learning_plot(output / "learning_curve.png", eval_rows, args.env, args.seed, algorithm=algorithm)
    save_ppo_diagnostics(output / "ppo_diagnostics.png", update_rows, args.env, args.seed)
    print(f"Results: {output.resolve()}")


def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    model, environment, train_steps = load_checkpoint(args.checkpoint, device=device)
    with closing(MiniGridEpisode(environment, args.seed)) as episode:
        metrics, example = evaluate_policy(
            episode, model, args.seed, args.episodes or defaults.TEST_EPISODES[environment],
            action_fn=greedy_action,
        )
    result = {
        "algorithm": "ppo",
        "environment": environment,
        "checkpoint": str(args.checkpoint),
        "train_steps": train_steps,
        "evaluation": metrics,
        "example": example,
    }
    report = json.dumps(result, indent=2)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(report + "\n")
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description="MLP Actor-Critic PPO for MiniGrid Empty and DoorKey.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Collect rollouts, optimize PPO, and save evaluations.")
    training.add_argument("--env", choices=defaults.PPO_ENVIRONMENTS, default=defaults.PPO_ENVIRONMENTS[0])
    training.add_argument("--steps", type=positive_int, help="Training environment steps. Default depends on the map.")
    training.add_argument("--seed", type=seed_value, default=defaults.SEED)
    training.add_argument("--hidden-size", type=positive_int, default=defaults.HIDDEN_SIZE)
    training.add_argument("--rollout-steps", type=positive_int, default=defaults.ROLLOUT_STEPS)
    training.add_argument("--batch-size", type=positive_int, default=defaults.BATCH_SIZE)
    training.add_argument("--epochs", type=positive_int, default=defaults.EPOCHS)
    training.add_argument("--learning-rate", type=float, help="Adam learning rate. Default depends on the map.")
    training.add_argument("--gamma", type=float, help="Discount factor. Default depends on the map.")
    training.add_argument("--gae-lambda", type=float, default=defaults.GAE_LAMBDA)
    training.add_argument("--clip-ratio", type=float, help="PPO probability-ratio clip. Default depends on the map.")
    training.add_argument("--value-coef", type=float, default=defaults.VALUE_COEF)
    training.add_argument("--entropy-coef", type=float, default=defaults.ENTROPY_COEF)
    training.add_argument("--max-grad-norm", type=float, default=defaults.MAX_GRAD_NORM)
    training.add_argument("--reward-shaping", choices=("none", "pbrs"), default="none", help="Optional DoorKey training reward shaping.")
    training.add_argument("--pbrs-phi-no-key", type=float, default=defaults.PBRS_PHI_NO_KEY)
    training.add_argument("--pbrs-phi-has-key", type=float, default=defaults.PBRS_PHI_HAS_KEY)
    training.add_argument("--pbrs-phi-unlocked", type=float, default=defaults.PBRS_PHI_UNLOCKED)
    training.add_argument("--eval-every", type=positive_int)
    training.add_argument("--eval-episodes", type=positive_int, help="Defaults to the evaluation count for the map.")
    training.add_argument("--eval-seed", type=seed_value, default=defaults.EVAL_SEED)
    training.add_argument("--device", choices=("cpu", "cuda"), default=defaults.DEVICE)
    training.add_argument("--output", type=Path, help="New run directory under experiments/ppo by default.")

    evaluation = commands.add_parser("evaluate", help="Evaluate a saved actor with a greedy policy.")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--episodes", type=positive_int, help="Defaults to 512 on DoorKey and the training count on Empty.")
    evaluation.add_argument("--seed", type=seed_value, default=defaults.TEST_SEED)
    evaluation.add_argument("--device", choices=("cpu", "cuda"), default=defaults.DEVICE)
    evaluation.add_argument("--output", type=Path, help="Optional new JSON report file.")
    args = parser.parse_args()

    if args.command == "train":
        train_defaults = defaults.TRAIN_DEFAULTS | defaults.ENVIRONMENT_DEFAULTS.get(args.env, {})
        for name, value in train_defaults.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
        if not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1 or not 0 < args.clip_ratio < 1:
            training.error("gamma and gae-lambda must be in [0, 1]; clip-ratio must be in (0, 1)")
        if any(not math.isfinite(value) or value <= 0 for value in (args.learning_rate, args.max_grad_norm)):
            training.error("learning-rate and max-grad-norm must be finite and positive")
        if any(not math.isfinite(value) or value < 0 for value in (args.value_coef, args.entropy_coef)):
            training.error("value-coef and entropy-coef must be finite and nonnegative")
        if args.reward_shaping == "pbrs" and args.env not in DOORKEY_ENVIRONMENTS:
            training.error("PBRS is supported on DoorKey environments")
        if not all(math.isfinite(phi) for phi in (args.pbrs_phi_no_key, args.pbrs_phi_has_key, args.pbrs_phi_unlocked)):
            training.error("PBRS potentials must be finite")
        args.eval_episodes = args.eval_episodes or defaults.EVAL_EPISODES[args.env]
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    torch.set_num_threads(defaults.CPU_THREADS)
    device = torch.device(args.device)
    try:
        if args.command == "train":
            train(args, device)
        else:
            evaluate(args, device)
    except (OSError, ValueError) as error:
        parser.exit(2, f"PPO: {error}\n")


if __name__ == "__main__":
    main()
