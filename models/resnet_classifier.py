"""The classifier that the experiments train and attack."""

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNetAttributeClassifier(nn.Module):
    """A ResNet-18 with two outputs: attribute absent (0) and attribute present (1)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
