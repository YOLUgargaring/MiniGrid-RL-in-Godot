from pathlib import Path

from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from minigrid.core.constants import OBJECT_TO_IDX
import numpy as np


WINDOW = 25
TRAIN_COLOR = "#157a79"
EVAL_COLOR = "#ab510b"


def rolling_mean(values: list[float]) -> np.ndarray:
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - WINDOW)
    total = np.concatenate(([0.0], np.cumsum(values)))
    return (total[end] - total[start]) / (end - start)


def save_learning_plot(
    path: Path, training: list[dict], evaluation: list[dict], grid: np.ndarray, final: dict, seed: int
) -> None:
    figure = Figure(figsize=(10.8, 5.5), facecolor="#f6f8fb", layout="constrained")
    layout = figure.add_gridspec(2, 2, width_ratios=(1.7, 1))
    returns = figure.add_subplot(layout[0, 0])
    steps = figure.add_subplot(layout[1, 0], sharex=returns)
    board = figure.add_subplot(layout[:, 1])
    figure.suptitle(f"Q-learning  |  MiniGrid Empty 5×5  |  seed {seed}", x=0.04, ha="left", fontsize=16)

    for axis, key, label in ((returns, "return", "Episode return"), (steps, "steps", "Actions per episode")):
        axis.set_facecolor("#ffffff")
        axis.plot(
            [row["episode"] for row in training], rolling_mean([row[key] for row in training]),
            color=TRAIN_COLOR, linewidth=2, label=f"Training · {WINDOW}-episode mean",
        )
        axis.plot(
            [row["episode"] for row in evaluation], [row[key] for row in evaluation],
            color=EVAL_COLOR, marker="o", markersize=3.5, linewidth=1.2, label="Greedy evaluation",
        )
        axis.set_ylabel(label)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dbe4eb", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    returns.set_ylim(-0.045, 1.05)
    returns.tick_params(labelbottom=False)
    returns.legend(loc="lower right", frameon=False, fontsize=9)
    steps.set_xlabel("Training episode")

    objects = grid[:, :, 0]
    walls = objects == OBJECT_TO_IDX["wall"]
    board.imshow(walls.T, cmap=ListedColormap(["#edf2f7", "#32475b"]), vmin=0, vmax=1)
    x, y = zip(*final["path"])
    board.plot(x, y, "-o", color=TRAIN_COLOR, linewidth=3, markersize=5)
    goal_x, goal_y = np.argwhere(objects == OBJECT_TO_IDX["goal"])[0]
    board.scatter(x[0], y[0], s=120, color="#f6f8fb", edgecolors=TRAIN_COLOR, linewidths=2, zorder=3)
    board.text(x[0], y[0], "S", ha="center", va="center", color=TRAIN_COLOR, weight="bold", zorder=4)
    board.scatter(goal_x, goal_y, s=120, marker="D", color="#9bd999", edgecolors="#275d3d", zorder=3)
    board.text(goal_x, goal_y, "G", ha="center", va="center", color="#204b35", weight="bold", zorder=4)
    width, height = walls.shape
    board.set_xticks(range(width))
    board.set_yticks(range(height))
    board.set_xticks(np.arange(-0.5, width, 1), minor=True)
    board.set_yticks(np.arange(-0.5, height, 1), minor=True)
    board.grid(which="minor", color="#a9b9c6", linewidth=0.6)
    board.tick_params(which="both", length=0)
    board.set(xlabel="x", ylabel="y")
    outcome = "Goal reached" if final["success"] else "Goal not reached"
    board.set_title(f"Final greedy route\n{outcome} · {final['steps']} actions", fontsize=12, loc="left")
    figure.savefig(path, dpi=150)
