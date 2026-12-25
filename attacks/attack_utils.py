"""What the attacks share: the input gradient, and pixel-space limits in normalized space."""

import torch
import torch.nn.functional as F

from data.normalization import channel_stats


def input_gradient(model: torch.nn.Module, x_norm: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return the gradient of the loss with respect to the images, not to the model's weights."""
    with torch.enable_grad():
        x_norm = x_norm.detach().requires_grad_(True)
        loss = F.cross_entropy(model(x_norm), y)
    (gradient,) = torch.autograd.grad(loss, x_norm)
    return gradient


def clamp_normalized(x_norm: torch.Tensor) -> torch.Tensor:
    """Clamp normalized images so that their pixels stay in [0, 1]."""
    mean, std = channel_stats(x_norm.device)
    return torch.clamp(x_norm, min=(0.0 - mean) / std, max=(1.0 - mean) / std)


def eps_pixel_to_norm(eps_pixel: float, device: torch.device) -> torch.Tensor:
    """Convert an epsilon in pixel space to one epsilon per channel in normalized space."""
    _, std = channel_stats(device)
    return torch.tensor(eps_pixel, device=device) / std
