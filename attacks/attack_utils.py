"""Pixel-space limits for attacks that work on normalized images."""

import torch

from data.normalization import channel_stats


def clamp_normalized(x_norm: torch.Tensor) -> torch.Tensor:
    """Clamp normalized images so that their pixels stay in [0, 1]."""
    mean, std = channel_stats(x_norm.device)
    return torch.clamp(x_norm, min=(0.0 - mean) / std, max=(1.0 - mean) / std)


def eps_pixel_to_norm(eps_pixel: float, device: torch.device) -> torch.Tensor:
    """Convert an epsilon in pixel space to one epsilon per channel in normalized space."""
    _, std = channel_stats(device)
    return torch.tensor(eps_pixel, device=device) / std
