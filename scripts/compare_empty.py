import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path

from configs.dqn import EMPTY_ENVIRONMENTS


INTEGER_FIELDS = ("train_steps", "episodes", "first_seed", "last_seed", "distinct_start_poses")
RATE_FIELDS = ("success_rate", "mean_return")
EVALUATION_FIELDS = ("episodes", "first_seed", "last_seed")


@dataclass
class Run:
    path: Path
    metadata: dict
    points: list[dict]


def read_points(
    path: Path, config: dict, integer_fields: tuple[str, ...] = INTEGER_FIELDS,
    rate_fields: tuple[str, ...] = RATE_FIELDS,
) -> list[dict]:
    episodes = config["eval_episodes"]
    first_seed = config["eval_seed"]
    window = (episodes, first_seed, first_seed + episodes - 1)
    required_fields = {*integer_fields, *rate_fields, "mean_success_steps"}
    points = []
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file)
        if not required_fields.issubset(rows.fieldnames or ()):
            raise ValueError("evaluation.csv is missing required columns")
        for line, row in enumerate(rows, start=2):
            try:
                point = {field: int(row[field]) for field in integer_fields}
                point.update({field: float(row[field]) for field in rate_fields})
                length = row["mean_success_steps"]
                point["mean_success_steps"] = float(length) if length != "" else None
            except (TypeError, ValueError) as error:
                raise ValueError(f"evaluation.csv:{line}: expected numeric evaluation data") from error
            if tuple(point[field] for field in EVALUATION_FIELDS) != window:
                raise ValueError(f"evaluation.csv:{line}: evaluation seeds or episode count disagree with summary.json")
            if not 1 <= point["distinct_start_poses"] <= episodes:
                raise ValueError(f"evaluation.csv:{line}: invalid distinct_start_poses")
            if any(not 0 <= point[field] <= 1 for field in rate_fields):
                raise ValueError(f"evaluation.csv:{line}: rates and mean raw return must be in [0, 1]")
            mean_steps = point["mean_success_steps"]
            if point["success_rate"] == 0:
                if mean_steps is not None:
                    raise ValueError(f"evaluation.csv:{line}: mean_success_steps must be blank with zero successes")
            elif mean_steps is None or not isfinite(mean_steps) or mean_steps < 1:
                raise ValueError(f"evaluation.csv:{line}: invalid mean_success_steps for successful episodes")
            points.append(point)

    steps = [point["train_steps"] for point in points]
    if not steps or steps[0] != 0 or steps[-1] != config["steps"]:
        raise ValueError("checkpoint grid must include step 0 and the configured final training step")
    if any(left >= right for left, right in zip(steps, steps[1:])):
        raise ValueError("checkpoint grid must be strictly increasing")
    return points


def read_run(
    path: Path, algorithm: str, *, environments: tuple[str, ...] = EMPTY_ENVIRONMENTS,
    extra_integers: tuple[str, ...] = (), extra_rates: tuple[str, ...] = (),
) -> Run:
    try:
        metadata = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("algorithm", "dqn") != algorithm:
            raise ValueError(f"expected a {algorithm.upper()} summary.json")
        if metadata["environment"] not in environments:
            raise ValueError(f"expected one of these environments: {', '.join(environments)}")
        if not isinstance(metadata["encoding"], str) or not metadata["encoding"].strip():
            raise ValueError("summary.json must name the observation encoding")
        for package in ("gymnasium", "minigrid", "numpy", "torch"):
            version = metadata["versions"][package]
            if not isinstance(version, str) or not version.strip():
                raise ValueError(f"summary.json must include the {package} version")

        config = metadata["config"]
        for name, minimum in (("steps", 1), ("seed", 0), ("eval_seed", 0), ("eval_episodes", 1), ("eval_every", 1)):
            if type(config[name]) is not int or config[name] < minimum:
                raise ValueError(f"config.{name} must be an integer >= {minimum}")
        points = read_points(path / "evaluation.csv", config, INTEGER_FIELDS + extra_integers, RATE_FIELDS + extra_rates)
        return Run(path.resolve(), metadata, points)
    except (OSError, TypeError, KeyError, ValueError, csv.Error) as error:
        raise ValueError(f"{path}: {error}") from error


def summarize_pair(dqn: Run, ppo: Run) -> dict:
    dqn_meta, ppo_meta = dqn.metadata, ppo.metadata
    dqn_steps = [point["train_steps"] for point in dqn.points]
    ppo_steps = [point["train_steps"] for point in ppo.points]
    dqn_window = {field: dqn.points[0][field] for field in EVALUATION_FIELDS}
    ppo_window = {field: ppo.points[0][field] for field in EVALUATION_FIELDS}
    for name, left, right in (
        ("environment", dqn_meta["environment"], ppo_meta["environment"]),
        ("observation encoding", dqn_meta["encoding"], ppo_meta["encoding"]),
        ("Gymnasium version", dqn_meta["versions"]["gymnasium"], ppo_meta["versions"]["gymnasium"]),
        ("MiniGrid version", dqn_meta["versions"]["minigrid"], ppo_meta["versions"]["minigrid"]),
        ("NumPy version", dqn_meta["versions"]["numpy"], ppo_meta["versions"]["numpy"]),
        ("evaluation seeds or episode count", dqn_window, ppo_window),
        ("environment-step budget", dqn_meta["config"]["steps"], ppo_meta["config"]["steps"]),
        ("checkpoint grid", dqn_steps, ppo_steps),
        ("evaluation start-pose counts", [point["distinct_start_poses"] for point in dqn.points],
         [point["distinct_start_poses"] for point in ppo.points]),
    ):
        if left != right:
            raise ValueError(f"{name} differs for {dqn.path} and {ppo.path}: {left!r} vs {right!r}")

    summary = {
        "environment": dqn_meta["environment"],
        "encoding": dqn_meta["encoding"],
        "evaluation": dqn_window,
        "train_steps": dqn_steps[-1],
        "checkpoints": dqn_steps,
    }
    for algorithm, run in (("dqn", dqn), ("ppo", ppo)):
        summary[algorithm] = {
            "run_path": str(run.path),
            "versions": run.metadata["versions"],
            "config": run.metadata["config"],
            "final_evaluation": run.points[-1],
            "first_full_success_train_steps": next(
                (point["train_steps"] for point in run.points if point["success_rate"] == 1.0), None,
            ),
        }
    return summary


def save_comparison_plot(path: Path, pairs: list[tuple[Run, Run]]) -> None:
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    figure = Figure(figsize=(5.6 * len(pairs), 6.0), facecolor="#f6f8fb", layout="constrained")
    axes = figure.subplots(2, len(pairs), sharex=True, sharey="row", squeeze=False)
    figure.suptitle("MiniGrid Empty", x=0.02, ha="left", fontsize=17)
    figure.supxlabel("Training environment steps")
    styles = (
        dict(label="DQN", color="#174a85", marker="o", markerfacecolor="none",
             linewidth=3.1, markersize=8.5, markeredgewidth=1.7),
        dict(label="PPO", color="#b1541a", marker="^", linestyle=(0, (4, 3)),
             linewidth=2.0, markersize=5.4),
    )
    fields = (("mean_return", "Mean raw return"), ("success_rate", "Success rate"))
    for column, (dqn, ppo) in enumerate(pairs):
        top, bottom = axes[:, column]
        environment = dqn.metadata["environment"].removeprefix("MiniGrid-").removesuffix("-v0")
        episodes = dqn.points[0]["episodes"]
        unit = "episode" if episodes == 1 else "episodes"
        top.set_title(f"{environment}\n{episodes} evaluation {unit} per checkpoint", fontsize=11)
        bottom.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        bottom.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        for axis, (field, label) in zip((top, bottom), fields):
            axis.set_facecolor("#ffffff")
            axis.set_ylim(-0.05, 1.055)
            axis.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#dbe4eb")
            axis.set_axisbelow(True)
            if column == 0:
                axis.set_ylabel(label)
            for run, style in zip((dqn, ppo), styles):
                axis.plot([point["train_steps"] for point in run.points],
                          [point[field] for point in run.points], **style)
    figure.legend(handles=axes[0, 0].get_lines(), loc="outside upper right", ncols=2, frameon=False)
    figure.savefig(path, dpi=140)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare measured DQN and PPO evaluations on MiniGrid Empty.")
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True,
                        metavar=("DQN_RUN", "PPO_RUN"), help="One matched pair per environment. Repeat for both maps.")
    parser.add_argument("--output", type=Path, help="New directory. Defaults to a timestamp under experiments/comparisons.")
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    output = args.output or Path("experiments/comparisons") / stamp
    try:
        pairs = [(read_run(dqn, "dqn"), read_run(ppo, "ppo")) for dqn, ppo in args.pair]
        summaries = [summarize_pair(dqn, ppo) for dqn, ppo in pairs]
        if len({summary["environment"] for summary in summaries}) != len(summaries):
            raise ValueError("provide at most one run pair per environment")
        report = json.dumps({"pairs": summaries}, indent=2, allow_nan=False) + "\n"
        output.mkdir(parents=True, exist_ok=False)
        save_comparison_plot(output / "comparison.png", pairs)
        (output / "summary.json").write_text(report, encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
