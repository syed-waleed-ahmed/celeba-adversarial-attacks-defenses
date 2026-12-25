from __future__ import annotations
from pathlib import Path
from typing import Dict
import matplotlib.pyplot as plt

def plot_acc_vs_eps(curves: Dict[str, Dict[float, float]], title: str, save_path: str) -> None:
    """
    curves: {"baseline_fgsm": {eps:acc, ...}, "defended_fgsm": {...}}
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    for name, data in curves.items():
        xs = sorted(data.keys())
        ys = [data[x] for x in xs]
        plt.plot(xs, ys, marker="o", label=name)
    plt.xlabel("epsilon")
    plt.ylabel("accuracy")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()