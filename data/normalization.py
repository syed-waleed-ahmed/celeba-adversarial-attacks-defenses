"""The ImageNet normalization that the pretrained ResNet-18 expects."""

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def channel_stats(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean and standard deviation per channel, shaped to fit a batch of images."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return mean, std


def denormalize(x_norm: torch.Tensor) -> torch.Tensor:
    """Turn normalized images back into pixels on the [0, 1] scale."""
    mean, std = channel_stats(x_norm.device)
    return x_norm * std + mean
