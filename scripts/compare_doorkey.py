import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from configs.doorkey import ENVIRONMENTS, STAGES
from scripts.compare_empty import Run, read_run, summarize_pair


STAGE_FIELDS = tuple(f"{stage}_rate" for stage in STAGES)


def read_doorkey_run(path: Path, algorithm: str, *, extra_rates: tuple[str, ...] = ()) -> Run:
    run = read_run(path, algorithm, environments=ENVIRONMENTS,
                   extra_integers=("distinct_start_states",), extra_rates=STAGE_FIELDS + extra_rates)
    coverage = run.points[0]["distinct_start_states"]
    for point in run.points:
        if point["distinct_start_states"] != coverage or not point["distinct_start_poses"] <= coverage <= point["episodes"]:
            raise ValueError(f"{path}: inconsistent evaluation start-state coverage")
        milestones = [point[field] for field in (*STAGE_FIELDS, "success_rate")]
        if any(earlier < later for earlier, later in zip(milestones, milestones[1:])):
            raise ValueError(f"{path}: stage rates must decrease in task order at step {point['train_steps']}")
    return run


def summarize_doorkey(dqn: Run, ppo: Run) -> dict:
    summary = summarize_pair(dqn, ppo)
    coverage = dqn.points[0]["distinct_start_states"]
    if ppo.points[0]["distinct_start_states"] != coverage:
        raise ValueError("evaluation start-state coverage differs between DQN and PPO")
    summary["evaluation"]["distinct_start_states"] = coverage
    for algorithm, run in (("dqn", dqn), ("ppo", ppo)):
        summary[algorithm]["first_full_stage_train_steps"] = {
            stage: next((point["train_steps"] for point in run.points if point[f"{stage}_rate"] == 1.0), None)
            for stage in STAGES
        }
    return summary


def save_doorkey_plot(path: Path, dqn: Run, ppo: Run) -> None:
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

    figure = Figure(figsize=(12.5, 6.8), facecolor="#f6f8fb", layout="constrained")
    axes = figure.subplots(2, 3, sharex=True)
    count = dqn.points[0]["episodes"]
    environment = dqn.metadata["environment"].removeprefix("MiniGrid-").removesuffix("-v0")
    figure.suptitle(f"{environment}  |  {count} evaluation episodes per checkpoint", fontsize=15, x=0.02, ha="left")
    figure.supxlabel("Training environment steps")
    styles = (
        dict(label="DQN", color="#174a85", marker="o", markerfacecolor="none", linewidth=2.5, markersize=6),
        dict(label="PPO", color="#b1541a", marker="^", linestyle="--", linewidth=1.8, markersize=4),
    )
    fields = (
        ("pickup_rate", "Pick up the key"), ("door_open_rate", "Open the door"),
        ("door_cross_rate", "Cross to the other room"), ("success_rate", "Reach the goal"),
        ("mean_return", "Mean raw return"), ("mean_success_steps", "Mean steps on success"),
    )
    for axis, (field, label) in zip(axes.flat, fields):
        axis.set_title(label, loc="left", fontsize=11)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dbe4eb")
        axis.set_axisbelow(True)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if field.endswith("_rate") or field == "mean_return":
            axis.set_ylim(-0.05, 1.05)
            axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        if field.endswith("_rate"):
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        for run, style in zip((dqn, ppo), styles):
            axis.plot([point["train_steps"] for point in run.points], [point[field] for point in run.points], **style)
        if field == "mean_success_steps":
            axis.set_ylim(bottom=0)
    figure.legend(handles=axes[0, 0].get_lines(), loc="outside upper right", ncols=2, frameon=False)
    figure.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare multi-stage DQN and PPO runs on the same DoorKey map.")
    parser.add_argument("--dqn", type=Path, required=True, help="Directory containing the DQN evaluations.")
    parser.add_argument("--ppo", type=Path, required=True, help="Directory containing the PPO evaluations.")
    parser.add_argument("--output", type=Path, help="New directory for the comparison plot and summary.")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    try:
        dqn = read_doorkey_run(args.dqn, "dqn")
        ppo = read_doorkey_run(args.ppo, "ppo")
        report = json.dumps(summarize_doorkey(dqn, ppo), indent=2, allow_nan=False) + "\n"
        environment = dqn.metadata["environment"].removeprefix("MiniGrid-").removesuffix("-v0").lower()
        output = args.output or Path("experiments/comparisons") / f"{environment}-{stamp}"
        output.mkdir(parents=True, exist_ok=False)
        save_doorkey_plot(output / "comparison.png", dqn, ppo)
        (output / "summary.json").write_text(report, encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
