from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


def save_learning_plot(path: Path, evaluations: list[dict], environment: str, seed: int, *, algorithm: str = "MLP-DQN") -> None:
    has_stages = "pickup_rate" in evaluations[0]
    figure = Figure(figsize=(9.3, 7.5 if has_stages else 5.6), facecolor="#f6f8fb", layout="constrained")
    axes = figure.subplots(3 if has_stages else 2, 1, sharex=True)
    scores, success = axes[:2]
    figure.suptitle(f"{algorithm}  |  {environment.removeprefix('MiniGrid-').removesuffix('-v0')}  |  seed {seed}", fontsize=15)
    steps = [point["train_steps"] for point in evaluations]

    for axis in axes:
        axis.set_facecolor("#ffffff")
        axis.set_ylim(-0.04, 1.055)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dbe4eb")
        axis.set_axisbelow(True)

    scores.plot(steps, [point["mean_return"] for point in evaluations], color="#167a78", marker="o", linewidth=2)
    scores.set_ylabel("Mean episode return")
    success.plot(steps, [point["success_rate"] for point in evaluations], label="Reach the goal",
                 color="#a05217", marker="o", markerfacecolor="none", linewidth=2.5)
    if "optimal_path_rate" in evaluations[0]:
        success.plot(steps, [point["optimal_path_rate"] for point in evaluations], label="Shortest path",
                     color="#254a8a", marker="^", markersize=4, linestyle="--", linewidth=1.7)
        success.legend(loc="lower right")
    success.set_ylabel("Evaluation rate")
    success.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    if has_stages:
        stages = axes[2]
        for field, label, color, marker, style in (
            ("pickup_rate", "Pick up the key", "#165f63", "o", "-"),
            ("door_open_rate", "Open the door", "#77552a", "s", "--"),
            ("door_cross_rate", "Cross the door", "#55488f", "^", ":"),
        ):
            stages.plot(steps, [point[field] for point in evaluations], label=label, color=color,
                        marker=marker, markerfacecolor="none", markersize=5, linestyle=style, linewidth=1.7)
        stages.legend(loc="lower right")
        stages.set_ylabel("Phase completion rate")
        stages.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[-1].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[-1].set_xlabel("Training environment steps")
    figure.savefig(path, dpi=140)
