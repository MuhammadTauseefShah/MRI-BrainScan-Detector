"""Checkpoint-backed prediction and Grad-CAM explainability utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

from .data import eval_transform
from .model import create_model


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]


class MRIPredictor:
    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        if checkpoint.get("architecture") != "efficientnet_b0":
            raise ValueError("Only efficientnet_b0 checkpoints are supported.")
        self.classes = checkpoint["classes"]
        self.image_size = checkpoint["image_size"]
        self.model = create_model(len(self.classes), pretrained=False).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.transform = eval_transform(self.image_size)

    def tensor_from_image(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Prediction:
        probabilities = torch.softmax(self.model(self.tensor_from_image(image)), dim=1)[0].cpu().numpy()
        index = int(probabilities.argmax())
        return Prediction(
            label=self.classes[index],
            confidence=float(probabilities[index]),
            probabilities={name: float(score) for name, score in zip(self.classes, probabilities)},
        )

    def gradcam(self, image: Image.Image, class_index: int | None = None) -> np.ndarray:
        """Return a normalized heatmap from the final convolutional feature map."""
        activations = gradients = None

        def save_gradient(gradient):
            nonlocal gradients
            gradients = gradient

        def forward_hook(_, __, output):
            nonlocal activations
            activations = output
            output.register_hook(save_gradient)

        forward = self.model.features.register_forward_hook(forward_hook)
        try:
            batch = self.tensor_from_image(image)
            logits = self.model(batch)
            target = int(logits.argmax(dim=1).item()) if class_index is None else class_index
            self.model.zero_grad(set_to_none=True)
            logits[0, target].backward()
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            heatmap = functional.relu((weights * activations).sum(dim=1))[0]
            heatmap = functional.interpolate(heatmap[None, None], size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
            heatmap = heatmap.detach().cpu().numpy()
            return (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        finally:
            forward.remove()
