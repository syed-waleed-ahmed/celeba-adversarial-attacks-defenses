"""Runs the attack that the settings name."""

from collections.abc import Callable

import torch

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from config import AttackConfig, AttackMethod

BatchAttack = Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]
"""Takes a model, normalized images and their labels, and returns the attacked images."""


def attack_batch(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
    y: torch.Tensor,
    method: AttackMethod,
    eps_pixel: float,
    cfg: AttackConfig,
) -> torch.Tensor:
    """Return the images after the attack `method`, each within `eps_pixel` of the original."""
    if method == "fgsm":
        return fgsm_attack(model, x_norm, y, eps_pixel)
    if method == "pgd":
        return pgd_attack(model, x_norm, y, eps_pixel, cfg.pgd_alpha, cfg.pgd_steps)
    raise ValueError(f"Unknown attack '{method}', expected 'fgsm' or 'pgd'")
