"""What the tests share. They need neither CelebA nor pretrained weights nor a GPU."""

import pytest
import torch

from data.normalization import channel_stats
from models.resnet_classifier import ResNetAttributeClassifier


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(scope="session")
def model():
    torch.manual_seed(0)
    return ResNetAttributeClassifier(pretrained=False).eval()


@pytest.fixture(scope="session")
def batch():
    """Four random images, normalized, and their labels."""
    generator = torch.Generator().manual_seed(0)
    pixels = torch.rand(4, 3, 64, 64, generator=generator)
    mean, std = channel_stats(pixels.device)
    return (pixels - mean) / std, torch.tensor([0, 1, 1, 0])
