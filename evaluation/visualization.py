"""Plots of the accuracy under attack."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot_acc_vs_eps(
    curves: dict[str, dict[float, float]],
    title: str,
    save_path: Path,
    styles: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Draw the accuracy at each epsilon, one line per entry of `curves`.

    `styles` holds the matplotlib settings of a line under the same name as its curve.
    """
    styles = styles or {}
    figure, axes = plt.subplots(layout="constrained")
    for name, accuracies in curves.items():
        epsilons = sorted(accuracies)
        axes.plot(
            [eps * 255 for eps in epsilons],
            [accuracies[eps] for eps in epsilons],
            marker="o",
            label=name,
            **styles.get(name, {}),
        )
    axes.set_xticks(sorted({round(eps * 255, 2) for curve in curves.values() for eps in curve}))
    axes.xaxis.set_major_formatter("{x:g}")
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes.set_xlabel("epsilon (in units of 1/255)")
    axes.set_ylabel("test accuracy")
    axes.set_title(title)
    axes.grid(alpha=0.3)
    axes.legend()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=200)
    plt.close(figure)
