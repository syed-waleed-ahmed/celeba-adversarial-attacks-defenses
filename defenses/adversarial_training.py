"""Adversarial training: the model learns from batches that are attacked in part."""

from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from attacks.attack import attack_batch
from config import AttackConfig, DefenseConfig, TrainConfig
from training.training_loop import train


def attack_part_of_batch(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
    y: torch.Tensor,
    defense_cfg: DefenseConfig,
    attack_cfg: AttackConfig,
) -> torch.Tensor:
    """Attack a random part of the images; the share `defense_cfg.clean_share` stays clean."""
    x_adv = attack_batch(model, x_norm, y, defense_cfg.method, defense_cfg.eps, attack_cfg)
    n_clean = round(len(x_norm) * defense_cfg.clean_share)
    attacked = torch.randperm(len(x_norm), device=x_norm.device)[n_clean:]
    mixed = x_norm.clone()
    mixed[attacked] = x_adv[attacked]
    return mixed


def train_adversarial(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_cfg: TrainConfig,
    defense_cfg: DefenseConfig,
    attack_cfg: AttackConfig,
    save_path: Path,
) -> None:
    """Train the model like the baseline, but attack a part of every batch first."""
    train(
        model,
        train_loader,
        val_loader,
        train_cfg,
        save_path,
        name=f"Defense-{defense_cfg.method.upper()}",
        attack=partial(attack_part_of_batch, defense_cfg=defense_cfg, attack_cfg=attack_cfg),
        checkpoint_extra={"adv_method": defense_cfg.method, "train_eps_pixel": defense_cfg.eps},
    )
