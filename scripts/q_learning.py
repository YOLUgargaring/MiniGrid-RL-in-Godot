import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from agents.q_learning import DEFAULT_ALPHA, DEFAULT_GAMMA, QLearningAgent
from environments.minigrid_episode import MAX_SEED, MiniGridEpisode


EMPTY_ENV = "MiniGrid-Empty-5x5-v0"
DEFAULT_EVAL_SEED = 10000


def q_shape(episode: MiniGridEpisode) -> tuple[int, int, int, int]:
    env = episode.env
    world = env.unwrapped
    return world.width, world.height, int(env.observation_space["direction"].n), int(env.action_space.n)


def q_state(episode: MiniGridEpisode) -> tuple[int, int, int]:
    return (*episode.position, int(episode.observation["direction"]))


def load_q_agent(checkpoint: Path, episode: MiniGridEpisode) -> QLearningAgent:
    if episode.env_id != EMPTY_ENV:
        raise ValueError(f"Q-table is available only for {EMPTY_ENV}")
    agent = QLearningAgent(q_shape(episode), seed=episode.seed)
    with checkpoint.open("rb") as file:
        table = np.load(file, allow_pickle=False)
        if (not isinstance(table, np.ndarray) or table.shape != agent.q_table.shape
                or table.dtype.kind not in "fiu" or not np.isfinite(table).all()):
            raise ValueError(f"expected a finite numeric .npy table of shape {agent.q_table.shape}")
        agent.q_table[:] = table
    return agent


def run_episode(
    episode: MiniGridEpisode,
    agent: QLearningAgent,
    *,
    epsilon: float = 0.0,
    learn: bool = False,
    trace: list[dict] | None = None,
) -> dict:
    state = q_state(episode)
    while not episode.finished:
        action = agent.act(state, epsilon)
        episode.step(action)
        next_state = q_state(episode)
        if learn:
            agent.update(state, action, episode.reward, next_state, terminated=episode.terminated)
        if trace is not None:
            trace.append({
                "step": episode.steps,
                "action": action,
                "action_name": episode.last_action.name,
                "position": episode.position,
                "direction": next_state[-1],
                "reward": episode.reward,
            })
        state = next_state
    return {
        "steps": episode.steps,
        "return": episode.total_reward,
        "success": episode.success,
        "terminated": episode.terminated,
        "truncated": episode.truncated,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(args: argparse.Namespace) -> None:
    from utils.q_learning_plot import save_learning_plot

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    output = args.output or Path("experiments/q_learning") / f"empty5x5-s{args.seed}-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    decay = args.decay_episodes or max(1, int((args.episodes - 1) * 0.8))
    training_rows = []
    evaluation_rows = []
    trace = []
    train_steps = 0

    with (
        closing(MiniGridEpisode(EMPTY_ENV, args.seed)) as training,
        closing(MiniGridEpisode(EMPTY_ENV, args.eval_seed)) as evaluation,
    ):
        agent = QLearningAgent(q_shape(training), seed=args.seed, alpha=args.alpha, gamma=args.gamma)
        print(f"{EMPTY_ENV} | Q-table {agent.q_table.shape} | seed={args.seed}", flush=True)
        for episode_index in range(args.episodes + 1):
            if episode_index:
                training.reset(args.seed)
                remaining = max(0.0, 1.0 - (episode_index - 1) / decay)
                epsilon = args.epsilon_end + (1.0 - args.epsilon_end) * remaining
                result = run_episode(training, agent, epsilon=epsilon, learn=True)
                train_steps += result["steps"]
                training_rows.append({
                    "episode": episode_index, "train_steps": train_steps, "epsilon": epsilon, **result,
                })

            if episode_index % args.eval_every == 0 or episode_index == args.episodes:
                evaluation.reset(args.eval_seed)
                result = run_episode(
                    evaluation, agent, trace=trace if episode_index == args.episodes else None,
                )
                evaluation_rows.append({
                    "episode": episode_index, "train_steps": train_steps, "seed": args.eval_seed, **result,
                })
                print(
                    f"greedy after episode={episode_index:4}  steps={result['steps']:3}  "
                    f"return={result['return']:.3f}  success={result['success']}",
                    flush=True,
                )

        final = evaluation_rows[-1] | {"path": evaluation.path, "trace": trace}
        grid = evaluation.env.unwrapped.grid.encode()

    summary = {
        "environment": EMPTY_ENV,
        "versions": {name: version(name) for name in ("gymnasium", "minigrid", "numpy")},
        "config": {
            "seed": args.seed,
            "eval_seed": args.eval_seed,
            "episodes": args.episodes,
            "alpha": args.alpha,
            "gamma": args.gamma,
            "epsilon_start": 1.0,
            "epsilon_end": args.epsilon_end,
            "decay_episodes": decay,
            "eval_every": args.eval_every,
        },
        "training_steps": train_steps,
        "training_successes": sum(row["success"] for row in training_rows),
        "first_successful_evaluation": next((row["episode"] for row in evaluation_rows if row["success"]), None),
        "final_evaluation": final,
    }
    np.save(output / "q_table.npy", agent.q_table, allow_pickle=False)
    write_csv(output / "training.csv", training_rows)
    write_csv(output / "evaluation.csv", evaluation_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_learning_plot(output / "learning_curve.png", training_rows, evaluation_rows, grid, final, args.seed)
    print(f"Results: {output.resolve()}")


def evaluate(args: argparse.Namespace) -> None:
    with closing(MiniGridEpisode(EMPTY_ENV, args.seed)) as episode:
        agent = load_q_agent(args.checkpoint, episode)

        trace = []
        result = run_episode(episode, agent, trace=trace)
        for step in trace:
            print(
                f"  step={step['step']:3}  action={step['action_name']:7}  "
                f"pos={step['position']}  direction={step['direction']}  reward={step['reward']:.3f}"
            )
        path = " -> ".join(str(position) for position in episode.path)
        print(f"Path: {path}")
        print(
            f"seed={args.seed}  success={result['success']}  steps={result['steps']}  "
            f"return={result['return']:.3f}  terminated={result['terminated']}  truncated={result['truncated']}"
        )


def seed_value(text: str) -> int:
    seed = int(text)
    if not 0 <= seed <= MAX_SEED:
        raise argparse.ArgumentTypeError(f"seed must be in 0..{MAX_SEED}")
    return seed


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Tabular Q-learning for MiniGrid Empty-5x5.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train a new table and save metrics and a plot.")
    training.add_argument("--episodes", type=positive_int, default=500)
    training.add_argument("--seed", type=seed_value, default=42)
    training.add_argument("--eval-seed", type=seed_value, default=DEFAULT_EVAL_SEED)
    training.add_argument("--eval-every", type=positive_int, default=25)
    training.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    training.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    training.add_argument("--epsilon-end", type=float, default=0.05)
    training.add_argument("--decay-episodes", type=positive_int, help="Defaults to about 80%% of training.")
    training.add_argument("--output", type=Path, help="New run directory. Defaults to experiments/q_learning.")

    evaluation = commands.add_parser("evaluate", help="Run one greedy episode from a saved Q-table.")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--seed", type=seed_value, default=DEFAULT_EVAL_SEED)
    args = parser.parse_args()

    if args.command == "train" and (
        not 0 < args.alpha <= 1 or not 0 <= args.gamma <= 1 or not 0 <= args.epsilon_end <= 1
    ):
        training.error("alpha must be in (0, 1]; gamma and epsilon-end must be in [0, 1]")
    try:
        if args.command == "train":
            train(args)
        else:
            evaluate(args)
    except FileExistsError as error:
        parser.exit(2, f"Run output already exists. Use a new directory: {error.filename}\n")
    except (OSError, ValueError, EOFError) as error:
        parser.exit(2, f"Q-learning: {error}\n")


if __name__ == "__main__":
    main()
