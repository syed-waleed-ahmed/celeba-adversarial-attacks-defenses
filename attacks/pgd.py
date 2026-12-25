"""Projected Gradient Descent within an L-infinity ball (Madry et al., 2018)."""

import torch

from attacks.attack_utils import clamp_normalized, eps_pixel_to_norm, input_gradient


def pgd_attack(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
    y: torch.Tensor,
    eps_pixel: float,
    alpha_pixel: float,
    steps: int,
) -> torch.Tensor:
    """Take `steps` steps of size `alpha_pixel` that raise the loss, from a random start.

    After each step the images are brought back to within `eps_pixel` of the original ones.
    The images are normalized, while `eps_pixel` and `alpha_pixel` are on the [0, 1] scale of
    pixels, such as 8/255. The attack leaves the model in evaluation mode.
    """
    if eps_pixel <= 0 or steps <= 0:
        return x_norm

    model.eval()
    eps_norm = eps_pixel_to_norm(eps_pixel, x_norm.device)
    alpha_norm = eps_pixel_to_norm(alpha_pixel, x_norm.device)

    x_adv = clamp_normalized(x_norm + (2 * torch.rand_like(x_norm) - 1) * eps_norm)
    for _ in range(steps):
        x_adv = x_adv + alpha_norm * input_gradient(model, x_adv, y).sign()
        x_adv = clamp_normalized(torch.clamp(x_adv, x_norm - eps_norm, x_norm + eps_norm))
    return x_adv
