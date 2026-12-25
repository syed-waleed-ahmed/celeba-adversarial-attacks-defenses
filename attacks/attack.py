"""Runs the attack that the settings name."""

import torch

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from config import AttackConfig, AttackMethod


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
