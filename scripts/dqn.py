import argparse
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent, greedy_action, load_checkpoint, save_checkpoint
from buffers.prioritized_replay import PrioritizedReplayBuffer
from buffers.replay_buffer import ReplayBuffer
from configs import dqn as defaults
from configs.doorkey import ENVIRONMENTS as DOORKEY_ENVIRONMENTS, STAGES
from environments.doorkey_observation import DoorKeyProgress
from environments.learning_observation import observation_spec
from environments.minigrid_episode import MAX_SEED, MiniGridEpisode
from environments.shortest_path import shortest_path
from scripts.q_learning import positive_int, seed_value, write_csv


def epsilon_at(step: int, warmup: int, decay_steps: int, minimum: float) -> float:
    remaining = max(0.0, 1.0 - max(0, step - warmup) / decay_steps)
    return minimum + (1.0 - minimum) * remaining


def evaluate_policy(
    episode: MiniGridEpisode, network: torch.nn.Module, seed: int, episodes: int, *, action_fn: Callable = greedy_action,
) -> tuple[dict, dict]:
    if seed + episodes - 1 > MAX_SEED:
        raise ValueError(f"evaluation seeds must stay in 0..{MAX_SEED}")

    successful_lengths = []
    extra_steps_on_success = []
    optimal_successes = 0
    optimal_steps_total = 0
    returns = []
    start_poses = set()
    stage_progress = []
    encode = observation_spec(episode.env_id).encode
    example = {}
    for index in range(episodes):
        episode.reset(seed + index)
        start = (*episode.position, int(episode.observation["direction"]))
        start_poses.add(start)
        progress = DoorKeyProgress(episode) if episode.env_id in DOORKEY_ENVIRONMENTS else None
        shortest_actions = shortest_path(episode)
        optimal_steps = len(shortest_actions)
        optimal_steps_total += optimal_steps
        actions = []
        while not episode.finished:
            action = action_fn(network, encode(episode))
            episode.step(action)
            if progress is not None:
                progress.observe(episode)
            if index == 0:
                actions.append(episode.last_action.name)

        returns.append(episode.total_reward)
        excess_steps = None
        if episode.success:
            successful_lengths.append(episode.steps)
            excess_steps = episode.steps - optimal_steps
            if excess_steps < 0:
                raise ValueError(f"seed {seed + index}: episode finished in fewer steps than the shortest-path reference")
            extra_steps_on_success.append(excess_steps)
            optimal_successes += int(excess_steps == 0)
        if progress is not None:
            stage_progress.append(progress)
        if index == 0:
            example = {
                "seed": seed, "start": start, "path": episode.path.copy(), "actions": actions,
                "steps": episode.steps, "return": episode.total_reward,
                "terminated": episode.terminated, "truncated": episode.truncated,
                "optimal_steps": optimal_steps, "optimal_actions": [action.name for action in shortest_actions],
                "excess_steps": excess_steps,
            }
            if progress is not None:
                example.update(key_position=progress.key_position, door_position=progress.door_position,
                               milestones=progress.milestones)

    metrics = {
        "episodes": episodes,
        "first_seed": seed,
        "last_seed": seed + episodes - 1,
        "distinct_start_poses": len(start_poses),
        "success_rate": len(successful_lengths) / episodes,
        "mean_return": sum(returns) / episodes,
        "mean_success_steps": (
            sum(successful_lengths) / len(successful_lengths) if successful_lengths else None
        ),
        "optimal_path_rate": optimal_successes / episodes,
        "mean_optimal_steps": optimal_steps_total / episodes,
        "mean_excess_steps": (
            sum(extra_steps_on_success) / len(extra_steps_on_success) if extra_steps_on_success else None
        ),
    }
    if stage_progress:
        metrics["distinct_start_states"] = len({progress.start_state for progress in stage_progress})
        metrics.update({
            f"{stage}_rate": sum(progress.milestones[stage] is not None for progress in stage_progress) / episodes
            for stage in STAGES
        })
    return metrics, example


def train(args: argparse.Namespace, device: torch.device) -> None:
    from utils.dqn_plot import save_learning_plot

    if args.eval_seed + args.eval_episodes - 1 > MAX_SEED:
        raise ValueError(f"evaluation seeds must stay in 0..{MAX_SEED}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    output = args.output or Path(defaults.OUTPUT_ROOT) / f"{args.env}-s{args.seed}-{stamp}"
    output.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(args.seed)
    exploration_rng, replay_rng, environment_rng = (
        np.random.default_rng(seed) for seed in np.random.SeedSequence(args.seed).spawn(3)
    )
    spec = observation_spec(args.env)
    agent = DQNAgent(
        hidden_size=args.hidden_size, learning_rate=args.learning_rate, gamma=args.gamma,
        device=device, rng=exploration_rng, observation_size=spec.size,
    )
    if args.replay == "per":
        replay = PrioritizedReplayBuffer(
            args.buffer_size, spec.size, replay_rng, alpha=args.per_alpha, epsilon=args.per_epsilon,
        )
    else:
        replay = ReplayBuffer(args.buffer_size, spec.size, replay_rng)
    algorithm = "MLP-PER-DQN" if args.replay == "per" else "MLP-DQN"
    training_rows = []
    evaluation_rows = []
    per_rows = []
    sampled_total = sampled_positive = 0
    uniform_expected = absolute_error_total = 0.0
    episode_losses = []
    updates = 0
    best_score = (-1.0, -1.0)
    best_result = {}
    best_example = {}
    print(f"{args.env} | {algorithm} | seed={args.seed} | device={device}", flush=True)

    with (
        closing(MiniGridEpisode(args.env, args.seed)) as training,
        closing(MiniGridEpisode(args.env, args.eval_seed)) as evaluation,
    ):
        features = spec.encode(training)
        for step in range(args.steps + 1):
            if step:
                epsilon = epsilon_at(step, args.warmup_steps, args.epsilon_decay_steps, args.epsilon_end)
                action = agent.act(features, epsilon)
                training.step(action)
                next_features = spec.encode(training)
                replay.add(features, action, training.reward, next_features, training.terminated)
                features = next_features

                if step >= args.warmup_steps and step % args.train_every == 0 and len(replay) >= args.batch_size:
                    if isinstance(replay, PrioritizedReplayBuffer):
                        beta = args.per_beta_start + (args.per_beta_end - args.per_beta_start) * step / args.steps
                        sample = replay.sample_prioritized(args.batch_size, beta)
                        loss, td_errors = agent.learn_prioritized(sample.batch, sample.weights)
                        replay.update_priorities(sample.indices, td_errors)
                        sampled_total += args.batch_size
                        sampled_positive += int(np.count_nonzero(sample.batch.rewards > 0.0))
                        uniform_expected += args.batch_size * replay.positive_count / len(replay)
                        absolute_error_total += float(np.abs(td_errors).sum())
                    else:
                        loss = agent.learn(replay.sample(args.batch_size))
                    episode_losses.append(loss)
                    updates += 1
                if step % args.target_every == 0:
                    agent.sync_target()

                if training.finished or step == args.steps:
                    training_rows.append({
                        "episode": len(training_rows) + 1,
                        "train_steps": step,
                        "seed": training.seed,
                        "steps": training.steps,
                        "return": training.total_reward,
                        "success": training.success,
                        "terminated": training.terminated,
                        "truncated": training.truncated,
                        "epsilon": epsilon,
                        "mean_loss": sum(episode_losses) / len(episode_losses) if episode_losses else None,
                    })
                    episode_losses.clear()
                    if step < args.steps:
                        training.reset(int(environment_rng.integers(0, MAX_SEED + 1, dtype=np.uint64)))
                        features = spec.encode(training)

            if step % args.eval_every == 0 or step == args.steps:
                if sampled_total:
                    per_rows.append({
                        "train_steps": step, "beta": beta, "sampled_transitions": sampled_total,
                        "positive_samples": sampled_positive, "uniform_expected_positive_samples": uniform_expected,
                        "positive_sample_rate": sampled_positive / sampled_total,
                        "uniform_expected_positive_rate": uniform_expected / sampled_total,
                        "mean_abs_td_error": absolute_error_total / sampled_total,
                    })
                    sampled_total = sampled_positive = 0
                    uniform_expected = absolute_error_total = 0.0
                metrics, example = evaluate_policy(evaluation, agent.online, args.eval_seed, args.eval_episodes)
                result = {"train_steps": step, **metrics}
                evaluation_rows.append(result)
                score = (metrics["success_rate"], metrics["mean_return"])
                if score > best_score:
                    best_score, best_result, best_example = score, result, example
                    save_checkpoint(output / "best.pt", agent.online, args.env, step)
                print(
                    f"step={step:6}  success={metrics['success_rate']:.1%}  "
                    f"return={metrics['mean_return']:.3f}  "
                    f"mean_success_steps={metrics['mean_success_steps']}",
                    flush=True,
                )

    save_checkpoint(output / "final.pt", agent.online, args.env, args.steps)
    write_csv(output / "training.csv", training_rows)
    write_csv(output / "evaluation.csv", evaluation_rows)
    if per_rows:
        write_csv(output / "per_diagnostics.csv", per_rows)
    excluded = {"command", "output"}
    if args.replay == "uniform":
        excluded.update(("replay", "per_alpha", "per_beta_start", "per_beta_end", "per_epsilon"))
    summary = {
        "environment": args.env,
        "encoding": spec.encoding,
        "versions": {package: version(package) for package in ("torch", "gymnasium", "minigrid", "numpy")},
        "config": {key: value for key, value in vars(args).items() if key not in excluded},
        "optimizer_updates": updates,
        "best_evaluation": best_result,
        "best_example": best_example,
        "final_evaluation": evaluation_rows[-1],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_learning_plot(output / "learning_curve.png", evaluation_rows, args.env, args.seed, algorithm=algorithm)
    print(f"Results: {output.resolve()}")


def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    model, environment, train_steps = load_checkpoint(args.checkpoint, device=device)
    with closing(MiniGridEpisode(environment, args.seed)) as episode:
        metrics, example = evaluate_policy(
            episode, model, args.seed, args.episodes or defaults.TEST_EPISODES[environment],
        )
    result = {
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
    parser = argparse.ArgumentParser(description="MLP-DQN for MiniGrid Empty and DoorKey.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train DQN and save evaluations and checkpoints.")
    training.add_argument("--env", choices=defaults.DQN_ENVIRONMENTS, default=defaults.DQN_ENVIRONMENTS[0])
    training.add_argument("--steps", type=positive_int, help="Training environment steps. Default depends on the map.")
    training.add_argument("--seed", type=seed_value, default=defaults.SEED)
    training.add_argument("--hidden-size", type=positive_int, default=defaults.HIDDEN_SIZE)
    training.add_argument("--learning-rate", type=float, default=defaults.LEARNING_RATE)
    training.add_argument("--gamma", type=float, help="Discount factor. Default depends on the map.")
    training.add_argument("--buffer-size", type=positive_int)
    training.add_argument("--batch-size", type=positive_int, default=defaults.BATCH_SIZE)
    training.add_argument("--warmup-steps", type=positive_int)
    training.add_argument("--train-every", type=positive_int, default=defaults.TRAIN_EVERY)
    training.add_argument("--target-every", type=positive_int, default=defaults.TARGET_EVERY)
    training.add_argument("--epsilon-end", type=float, default=defaults.EPSILON_END)
    training.add_argument("--epsilon-decay-steps", type=positive_int)
    training.add_argument("--replay", choices=("uniform", "per"), default="uniform", help="Replay sampling method.")
    training.add_argument("--per-alpha", type=float, default=defaults.PER_ALPHA)
    training.add_argument("--per-beta-start", type=float, default=defaults.PER_BETA_START)
    training.add_argument("--per-beta-end", type=float, default=defaults.PER_BETA_END)
    training.add_argument("--per-epsilon", type=float, default=defaults.PER_EPSILON)
    training.add_argument("--eval-every", type=positive_int)
    training.add_argument("--eval-episodes", type=positive_int, help="Defaults to the evaluation count for the map.")
    training.add_argument("--eval-seed", type=seed_value, default=defaults.EVAL_SEED)
    training.add_argument("--device", choices=("cpu", "cuda"), default=defaults.DEVICE)
    training.add_argument("--output", type=Path, help="New run directory under experiments/dqn by default.")

    evaluation = commands.add_parser("evaluate", help="Evaluate a saved checkpoint with a greedy policy.")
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
        if args.buffer_size < args.batch_size:
            training.error("buffer-size must be at least batch-size")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            training.error("learning-rate must be finite and positive")
        if not 0 <= args.gamma <= 1 or not 0 <= args.epsilon_end <= 1:
            training.error("gamma and epsilon-end must be in [0, 1]")
        if not 0 <= args.per_alpha <= 1 or not 0 <= args.per_beta_start <= args.per_beta_end <= 1:
            training.error("per-alpha and the ordered per-beta bounds must be in [0, 1]")
        if not math.isfinite(args.per_epsilon) or args.per_epsilon <= 0:
            training.error("per-epsilon must be finite and positive")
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
        parser.exit(2, f"DQN: {error}\n")


if __name__ == "__main__":
    main()
