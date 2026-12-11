from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter


def save_ppo_diagnostics(path: Path, updates: list[dict], environment: str, seed: int) -> None:
    figure = Figure(figsize=(10.4, 6.1), facecolor="#f6f8fb", layout="constrained")
    axes = figure.subplots(2, 2, sharex=True)
    short_environment = environment.removeprefix("MiniGrid-").removesuffix("-v0")
    figure.suptitle(f"PPO diagnostics  |  {short_environment}  |  seed {seed}", fontsize=15)
    figure.supxlabel("Training environment steps", fontsize=11)
    steps = [row["train_steps"] for row in updates]

    for axis, (field, title, color) in zip(axes.flat, (
        ("entropy", "Entropy", "#167a78"),
        ("approx_kl", "Approx KL", "#71469b"),
        ("clip_fraction", "Clip fraction", "#a05217"),
        ("explained_variance", "Explained variance", "#2b628e"),
    )):
        values = np.ma.masked_invalid(np.asarray([row[field] for row in updates], dtype=float))
        axis.set_title(title)
        axis.set_facecolor("#ffffff")
        axis.plot(steps, values, color=color, marker=".", markersize=4, linewidth=1.4)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dbe4eb")
        axis.set_axisbelow(True)
        if values.count() == 0:
            axis.set_yticks([])
            axis.text(0.5, 0.5, "No defined values", transform=axis.transAxes, ha="center", va="center")
        elif field == "explained_variance":
            axis.axhline(0, color="#8596a4", linestyle="--", linewidth=0.8, zorder=1)
            if values.min() < -2:
                axis.set_yscale("symlog", linthresh=1)
                axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
                axis.set_ylabel("Log scale outside ±1")

    axes[0, 0].set_ylabel("nats")
    axes[0, 0].ticklabel_format(axis="y", useOffset=False)
    axes[0, 1].set_ylabel("nats")
    for axis in (axes[0, 1], axes[1, 0]):
        axis.set_ylim(bottom=0)
        axis.spines["bottom"].set_position(("outward", 3))
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[1, 1].xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=1))
    axes[1, 1].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    figure.savefig(path, dpi=140)
