"""CelebA as batches of normalized images with one attribute as the label."""

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CelebA

from config import DataConfig
from data.normalization import IMAGENET_MEAN, IMAGENET_STD


class AttributeDataset(Dataset):
    """CelebA with a single one of its 40 attributes as the label: 1 if present, 0 if not."""

    def __init__(self, base: CelebA, attribute: str):
        if attribute not in base.attr_names:
            raise ValueError(f"Attribute '{attribute}' not found. Available: {base.attr_names}")
        self.base = base
        self.attribute_index = base.attr_names.index(attribute)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, attributes = self.base[index]
        return image, attributes[self.attribute_index]


def make_loaders(cfg: DataConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return the loaders of the training, validation and test split.

    CelebA is downloaded first if it is not in `cfg.root`.
    """
    transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    def make_loader(split: str) -> DataLoader:
        base = CelebA(cfg.root, split=split, target_type="attr", transform=transform, download=True)
        return DataLoader(
            AttributeDataset(base, cfg.attribute),
            batch_size=cfg.batch_size,
            shuffle=split == "train",
            num_workers=cfg.num_workers,
            pin_memory=True,
        )

    return make_loader("train"), make_loader("valid"), make_loader("test")
