"""Plots of the accuracy under attack."""

from pathlib import Path

import matplotlib.pyplot as plt


def plot_acc_vs_eps(curves: dict[str, dict[float, float]], title: str, save_path: Path) -> None:
    """Draw one line per entry of `curves`, which holds the accuracy at each epsilon by name."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    for name, accuracies in curves.items():
        epsilons = sorted(accuracies)
        plt.plot(epsilons, [accuracies[eps] for eps in epsilons], marker="o", label=name)
    plt.xlabel("epsilon")
    plt.ylabel("accuracy")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
