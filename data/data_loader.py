from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CelebA

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class CelebAConfig:
    root: str = "data/celeba"
    attribute: str = "Smiling"
    image_size: int = 128
    batch_size: int = 64
    num_workers: int = 4


def build_transforms(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # [0,1]
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class CelebAAttributeDataset(Dataset):
    """Map CelebA attr {-1,+1} to label {0,1} for a single chosen attribute."""

    def __init__(self, base: CelebA, attr_idx: int):
        self.base = base
        self.attr_idx = attr_idx

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, attrs = self.base[idx]  # attrs shape [40]
        y = int(attrs[self.attr_idx].item())
        y = 1 if y == 1 else 0
        return x, torch.tensor(y, dtype=torch.long)


def make_loaders(cfg: CelebAConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    tfm = build_transforms(cfg.image_size)

    train_base = CelebA(
        root=cfg.root, split="train", target_type="attr", transform=tfm, download=True
    )
    val_base = CelebA(
        root=cfg.root, split="valid", target_type="attr", transform=tfm, download=False
    )
    test_base = CelebA(
        root=cfg.root, split="test", target_type="attr", transform=tfm, download=False
    )

    attr_names = train_base.attr_names
    if cfg.attribute not in attr_names:
        raise ValueError(f"Attribute '{cfg.attribute}' not found. Available: {attr_names}")

    attr_idx = attr_names.index(cfg.attribute)

    train_ds = CelebAAttributeDataset(train_base, attr_idx)
    val_ds = CelebAAttributeDataset(val_base, attr_idx)
    test_ds = CelebAAttributeDataset(test_base, attr_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
