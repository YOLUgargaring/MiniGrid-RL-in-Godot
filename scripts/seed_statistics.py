import argparse
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
from statistics import fmean, stdev

import torch

from agents import dqn, ppo
from configs import dqn as defaults, doorkey
from environments.learning_observation import observation_spec
from environments.minigrid_episode import MAX_SEED, MiniGridEpisode
from scripts.dqn import evaluate_policy
from scripts.q_learning import positive_int, seed_value, write_csv


METRICS = (
    "success_rate", "mean_return", "mean_success_steps", "optimal_path_rate", "mean_optimal_steps", "mean_excess_steps",
)
STAGE_METRICS = tuple(f"{stage}_rate" for stage in doorkey.STAGES)
PACKAGES = ("torch", "gymnasium", "minigrid", "numpy")


@dataclass(frozen=True)
class Run:
    path: Path
    algorithm: str
    environment: str
    encoding: str
    versions: dict
    config: dict


def read_run(path: Path) -> Run:
    summary = path / "summary.json"
    try:
        metadata = json.loads(summary.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{summary}: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError(f"{summary}: expected a training summary object")
    algorithm = metadata.get("algorithm", "dqn")
    if algorithm not in ("dqn", "ppo"):
        raise ValueError(f"{summary}: algorithm must be dqn or ppo")
    environment = metadata.get("environment")
    if environment not in defaults.DQN_ENVIRONMENTS:
        raise ValueError(f"{summary}: unsupported environment {environment!r}")
    encoding = observation_spec(environment).encoding
    if metadata.get("encoding") != encoding:
        raise ValueError(f"{summary}: expected observation encoding {encoding}")
    versions = metadata.get("versions")
    if not isinstance(versions, dict) or any(
        not isinstance(versions.get(package), str) or not versions[package].strip() for package in PACKAGES
    ):
        raise ValueError(f"{summary}: versions must name {', '.join(PACKAGES)}")
    config = metadata.get("config")
    if not isinstance(config, dict) or config.get("env", environment) != environment:
        raise ValueError(f"{summary}: config must match the declared environment")
    seed, steps, hidden_size = config.get("seed"), config.get("steps"), config.get("hidden_size")
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"{summary}: config.seed must be an integer in 0..{MAX_SEED}")
    if type(steps) is not int or steps < 1:
        raise ValueError(f"{summary}: config.steps must be a positive integer")
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError(f"{summary}: config.hidden_size must be a positive integer")
    return Run(path.resolve(), algorithm, environment, encoding, versions, config)


def comparable_runs(paths: list[Path]) -> list[Run]:
    if len(paths) < 2:
        raise ValueError("provide at least two runs with distinct training seeds")
    runs = [read_run(path) for path in paths]
    first = runs[0]
    seeds = {first.config["seed"]}
    missing = object()
    for run in runs[1:]:
        seed = run.config["seed"]
        if seed in seeds:
            raise ValueError(f"{run.path}: duplicate training seed {seed}")
        seeds.add(seed)
        for field in ("algorithm", "environment", "encoding", "versions"):
            if getattr(run, field) != getattr(first, field):
                raise ValueError(f"{run.path}: {field} differs from {first.path}")
        for name in sorted((first.config.keys() | run.config.keys()) - {"seed"}):
            if run.config.get(name, missing) != first.config.get(name, missing):
                raise ValueError(f"{run.path}: config.{name} differs from {first.path}")
    return runs


def evaluate_runs(runs: list[Run], seed: int, episodes: int, device: str) -> list[dict]:
    first = runs[0]
    agent = dqn if first.algorithm == "dqn" else ppo
    rows = []
    with closing(MiniGridEpisode(first.environment, seed)) as episode:
        for run in runs:
            checkpoint = run.path / "final.pt"
            model, _, train_steps = agent.load_checkpoint(checkpoint, device=device, expected_env=run.environment)
            if train_steps != run.config["steps"]:
                raise ValueError(f"{checkpoint}: expected {run.config['steps']} training steps, found {train_steps}")
            if model.hidden_size != run.config["hidden_size"]:
                raise ValueError(f"{checkpoint}: expected hidden size {run.config['hidden_size']}, found {model.hidden_size}")
            metrics, _ = evaluate_policy(episode, model, seed, episodes, action_fn=agent.greedy_action)
            rows.append({
                "training_seed": run.config["seed"], "run_path": str(run.path), "train_steps": train_steps, **metrics,
            })
    return rows


def summarize_runs(run: Run, rows: list[dict], device: str) -> dict:
    fields = METRICS
    evaluation_fields = ("episodes", "first_seed", "last_seed", "distinct_start_poses")
    if run.environment in doorkey.ENVIRONMENTS:
        fields += STAGE_METRICS
        evaluation_fields += ("distinct_start_states",)

    metrics = {}
    for field in fields:
        values = [row[field] for row in rows if row[field] is not None]
        metrics[field] = {
            "count": len(values),
            "mean": fmean(values) if values else None,
            "sample_std": stdev(values) if len(values) > 1 else None,
            "min": min(values, default=None),
            "max": max(values, default=None),
        }
    evaluation = {field: rows[0][field] for field in evaluation_fields}
    periodic_first, periodic_count = run.config.get("eval_seed"), run.config.get("eval_episodes")
    overlap = None
    if type(periodic_first) is int and type(periodic_count) is int and periodic_count > 0:
        first_shared = max(evaluation["first_seed"], periodic_first)
        last_shared = min(evaluation["last_seed"], periodic_first + periodic_count - 1)
        overlap = max(0, last_shared - first_shared + 1)
    evaluation.update(
        device=device, versions={name: version(name) for name in PACKAGES}, periodic_eval_seed_overlap=overlap,
    )
    return {
        "algorithm": run.algorithm,
        "environment": run.environment,
        "encoding": run.encoding,
        "versions": run.versions,
        "config": {key: value for key, value in run.config.items() if key != "seed"},
        "train_steps": run.config["steps"],
        "training_seeds": [row["training_seed"] for row in rows],
        "evaluation": evaluation,
        "metrics": metrics,
    }


def save_results(output: Path, rows: list[dict], summary: dict) -> None:
    report = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    csv_path, summary_path = output / "runs.csv", output / "summary.json"
    with ExitStack() as rollback:
        rollback.callback(output.rmdir)
        rollback.callback(csv_path.unlink, missing_ok=True)
        write_csv(csv_path, rows)
        with summary_path.open("x", encoding="utf-8") as file:
            rollback.callback(summary_path.unlink)
            file.write(report)
        rollback.pop_all()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate comparable DQN or PPO checkpoints across training seeds.")
    parser.add_argument("--runs", required=True, nargs="+", type=Path, metavar="RUN",
                        help="At least two run directories with summary.json and final.pt.")
    parser.add_argument("--episodes", type=positive_int,
                        help="Number of episodes per run. Defaults to the environment's test count.")
    parser.add_argument("--eval-seed", type=seed_value, default=defaults.TEST_SEED,
                        help="First seed in the shared evaluation window.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, metavar="NEW_DIR",
                        help="New directory. Defaults to a timestamp under experiments/comparisons.")
    args = parser.parse_args(argv)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    output = args.output or Path("experiments/comparisons") / f"seed-statistics-{stamp}"
    try:
        if output.exists():
            raise ValueError(f"output already exists: {output}")
        runs = comparable_runs(args.runs)
        episodes = args.episodes or defaults.TEST_EPISODES[runs[0].environment]
        if args.eval_seed + episodes - 1 > MAX_SEED:
            raise ValueError(f"evaluation seeds must stay in 0..{MAX_SEED}")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
        torch.set_num_threads(defaults.CPU_THREADS)
        rows = evaluate_runs(runs, args.eval_seed, episodes, args.device)
        save_results(output, rows, summarize_runs(runs[0], rows, args.device))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved seed statistics to {output.resolve()}")


if __name__ == "__main__":
    main()
