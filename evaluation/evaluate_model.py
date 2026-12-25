from __future__ import annotations

import json
from pathlib import Path

import torch

from attacks.attack import attack_batch
from config import AttackConfig, AttackMethod
from models.model_utils import get_device


@torch.no_grad()
def eval_clean(model: torch.nn.Module, loader) -> float:
    device = get_device()
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def eval_under_attack(
    model: torch.nn.Module, loader, method: AttackMethod, cfg: AttackConfig
) -> dict[float, float]:
    """Return the accuracy at each epsilon of `cfg.eps_list` under the attack `method`."""
    device = get_device()
    model.eval()
    results: dict[float, float] = {}

    for eps in cfg.eps_list:
        correct, total = 0, 0

        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_adv = attack_batch(model, x, y, method, eps, cfg)

            with torch.no_grad():
                logits = model(x_adv)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.numel()

        results[eps] = correct / max(total, 1)
        print(f"[Eval {method}] eps={eps:.6f} acc={results[eps]:.4f}")

    return results


def save_metrics_json(path: str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
