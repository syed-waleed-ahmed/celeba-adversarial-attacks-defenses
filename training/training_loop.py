"""The training loop of the baseline and of the defended model."""

from pathlib import Path
from typing import Any

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from attacks.attack import BatchAttack
from config import TrainConfig
from evaluation.evaluate_model import evaluate_accuracy
from models.model_utils import save_checkpoint


def train(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    save_path: Path,
    name: str,
    attack: BatchAttack | None = None,
    checkpoint_extra: dict[str, Any] | None = None,
) -> None:
    """Train the model and save the epoch with the best accuracy on the validation split.

    `attack` changes each batch before the model learns from it. The validation images stay
    clean. `name` marks the lines that are printed.
    """
    device = next(model.parameters()).device
    use_amp = cfg.amp and device.type == "cuda"
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = GradScaler("cuda", enabled=use_amp)
    best_val_acc = -1.0

    for epoch in range(1, cfg.epochs + 1):
        running_loss = 0.0
        correct, total = 0, 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if attack is not None:
                x = attack(model, x, y)

            model.train()  # an attack leaves the model in evaluation mode
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.numel()

        train_acc = correct / max(total, 1)
        val_acc = evaluate_accuracy(model, val_loader)
        avg_loss = running_loss / max(len(train_loader), 1)
        print(
            f"[{name}] Epoch {epoch}/{cfg.epochs} | loss={avg_loss:.4f}"
            f" | train_acc={train_acc:.4f} | val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(save_path, model, optimizer, epoch, best_val_acc, checkpoint_extra)

    print(f"[{name}] Best val acc: {best_val_acc:.4f}")
    print(f"[{name}] Saved: {save_path}")
