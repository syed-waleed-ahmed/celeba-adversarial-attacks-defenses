"""The JSON files in results/metrics/."""

import json
from pathlib import Path
from typing import Any


def save_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def load_metrics(path: Path) -> dict[str, Any]:
    """Read a metrics file. JSON knows only text as keys, so the epsilons become numbers again."""
    metrics = json.loads(path.read_text(encoding="utf-8"))
    for method in ("fgsm", "pgd"):
        metrics[method] = {float(eps): acc for eps, acc in metrics[method].items()}
    return metrics
