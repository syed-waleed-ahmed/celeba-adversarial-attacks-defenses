"""Accuracy of a model on clean images and under attack."""

from functools import partial
from typing import Any

import torch
from torch.utils.data import DataLoader

from attacks.attack import BatchAttack, attack_batch
from config import AttackConfig, AttackMethod


def evaluate_accuracy(
    model: torch.nn.Module, loader: DataLoader, attack: BatchAttack | None = None
) -> float:
    """Return the share of the images that the model classifies correctly, after the attack."""
    device = next(model.parameters()).device
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if attack is not None:
            x = attack(model, x, y)
        with torch.no_grad():
            predictions = model(x).argmax(dim=1)
        correct += (predictions == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def eval_under_attack(
    model: torch.nn.Module, loader: DataLoader, method: AttackMethod, cfg: AttackConfig
) -> dict[float, float]:
    """Return the accuracy at each epsilon of `cfg.eps_list` under the attack `method`."""
    accuracies = {}
    for eps in cfg.eps_list:
        attack = partial(attack_batch, method=method, eps_pixel=eps, cfg=cfg)
        accuracies[eps] = evaluate_accuracy(model, loader, attack)
        print(f"[Eval {method}] eps={eps:.6f} acc={accuracies[eps]:.4f}")
    return accuracies


def evaluate_robustness(
    model: torch.nn.Module, loader: DataLoader, cfg: AttackConfig
) -> dict[str, Any]:
    """Measure what a metrics file holds: the clean accuracy and that under both attacks."""
    return {
        "clean_test_acc": evaluate_accuracy(model, loader),
        "fgsm": eval_under_attack(model, loader, "fgsm", cfg),
        "pgd": eval_under_attack(model, loader, "pgd", cfg),
        "eps_list": cfg.eps_list,
    }
