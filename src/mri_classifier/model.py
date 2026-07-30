"""Model factory for MRI image classification."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def create_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create EfficientNet-B0 and replace its ImageNet classification head."""
    if num_classes < 2:
        raise ValueError("At least two classes are required for classification.")
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze feature extractor while keeping the classifier trainable."""
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
