"""The Fast Gradient Sign Method (Goodfellow et al., 2015)."""

import torch

from attacks.attack_utils import clamp_normalized, eps_pixel_to_norm, input_gradient


def fgsm_attack(
    model: torch.nn.Module, x_norm: torch.Tensor, y: torch.Tensor, eps_pixel: float
) -> torch.Tensor:
    """Change every pixel by `eps_pixel` in the direction that raises the loss.

    The images are normalized, while `eps_pixel` is on the [0, 1] scale of pixels, such as
    8/255. The attack leaves the model in evaluation mode.
    """
    if eps_pixel <= 0:
        return x_norm

    model.eval()
    eps_norm = eps_pixel_to_norm(eps_pixel, x_norm.device)
    return clamp_normalized(x_norm + eps_norm * input_gradient(model, x_norm, y).sign())
