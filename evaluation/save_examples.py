"""Saves attacked images next to the original ones."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from attacks.attack import attack_batch
from config import AttackConfig, AttackMethod
from data.normalization import denormalize

IMAGES_PER_GRID = 16
IMAGES_PER_ROW = 4


def save_adversarial_examples(
    model: torch.nn.Module,
    loader: DataLoader,
    out_dir: Path,
    method: AttackMethod,
    eps_pixel: float,
    cfg: AttackConfig,
) -> None:
    """Attack the first batch of `loader` and save grids of its first images.

    The files are named after the epsilon:
    - `clean_eps*.png`: the original images
    - `{method}_eps*.png`: the attacked images
    - `delta_{method}_raw_eps*.png`: the absolute difference, which looks almost black
    - `delta_{method}_scaled_eps*.png`: the same, scaled so that the largest difference in the
      batch is white
    """
    device = next(model.parameters()).device
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)
    x_adv = attack_batch(model, x, y, method, eps_pixel, cfg)

    clean = denormalize(x).clamp(0.0, 1.0)
    attacked = denormalize(x_adv).clamp(0.0, 1.0)
    delta = (attacked - clean).abs()
    grids = {
        "clean": clean,
        method: attacked,
        f"delta_{method}_raw": delta,
        f"delta_{method}_scaled": delta / delta.max().clamp(min=1e-8),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, images in grids.items():
        save_image(
            images[:IMAGES_PER_GRID],
            out_dir / f"{name}_eps{eps_pixel:.6f}.png",
            nrow=IMAGES_PER_ROW,
        )
