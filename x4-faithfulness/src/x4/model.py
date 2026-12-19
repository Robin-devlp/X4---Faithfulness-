"""Pneumonia classifiers.

Every model takes RAW grayscale images (B, 1, 128, 128) in [0, 1] and returns ONE pneumonia logit (B, 1).
Normalisation happens inside the module, so explanation baselines and "removed" pixels are defined in
raw pixel space: a black baseline really is an all-zero image.
"""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# PneumoniaMNIST train-set statistics (128 px), used by the small CNN.
XRAY_MEAN, XRAY_STD = 0.572, 0.176


class ResNet18Pneumonia(nn.Module):
    """ImageNet-pretrained ResNet18, grey -> 3 channels, ImageNet normalisation inside."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.expand(-1, 3, -1, -1)
        return self.backbone((x - self.mean) / self.std)


class SmallCNN(nn.Module):
    """Four conv blocks trained from scratch (a few minutes on CPU)."""

    def __init__(self):
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))
        self.register_buffer("mean", torch.tensor(XRAY_MEAN))
        self.register_buffer("std", torch.tensor(XRAY_STD))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features((x - self.mean) / self.std))


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "resnet18":
        return ResNet18Pneumonia(pretrained=pretrained)
    if arch == "small_cnn":
        return SmallCNN()
    raise ValueError(f"unknown arch: {arch}")


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, batch_size: int = 128) -> torch.Tensor:
    """Pneumonia probabilities, shape (N,)."""
    model.eval()
    out = [torch.sigmoid(model(x[i : i + batch_size])).squeeze(1) for i in range(0, len(x), batch_size)]
    return torch.cat(out)
