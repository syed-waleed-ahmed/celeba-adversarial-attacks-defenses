from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from attacks.attack import attack_batch
from config import AttackConfig, AttackMethod
from evaluation.evaluate_model import evaluate_accuracy
from models.model_utils import get_device, save_checkpoint


def train_adversarial(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    epochs: int,
    lr: float,
    weight_decay: float,
    amp: bool,
    save_path: Path,
    method: AttackMethod,
    eps_pixel: float,
    attack_cfg: AttackConfig,
    mix_clean: float = 0.5,
) -> None:
    """
    Train on batches of which a random part is attacked first.
    mix_clean is the part that stays clean, 0.5 for half of each batch.
    """
    device = get_device()
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = GradScaler("cuda", enabled=(amp and device.type == "cuda"))

    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            x_adv = attack_batch(model, x, y, method, eps_pixel, attack_cfg)

            # The attack puts the model in evaluation mode.
            model.train()

            n_clean = round(len(x) * mix_clean)
            attacked = torch.randperm(len(x), device=device)[n_clean:]
            x_mix = x.clone()
            x_mix[attacked] = x_adv[attacked]

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=(amp and device.type == "cuda")):
                logits = model(x_mix)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        val_acc = evaluate_accuracy(model, val_loader)
        avg_loss = running_loss / max(len(train_loader), 1)
        print(
            f"[Defense-{method.upper()}] Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                save_path,
                model,
                optimizer,
                epoch,
                best_val_acc,
                extra={"adv_method": method, "train_eps_pixel": eps_pixel},
            )

    print(f"[Defense-{method.upper()}] Best val acc: {best_val_acc:.4f}")
    print(f"[Defense-{method.upper()}] Saved: {save_path}")
