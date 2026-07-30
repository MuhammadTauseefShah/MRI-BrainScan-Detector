"""Configuration and reproducibility helpers."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str = "data/processed"
    artifact_dir: str = "artifacts"
    architecture: str = "efficientnet_b0"
    image_size: int = 224
    batch_size: int = 24
    epochs: int = 12
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42
    pretrained: bool = True
    freeze_backbone_epochs: int = 2

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(**json.load(handle))

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def seed_everything(seed: int) -> None:
    """Make CPU and CUDA training runs as reproducible as practical."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
