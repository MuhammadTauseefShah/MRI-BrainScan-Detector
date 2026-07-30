"""Download and convert the public demo MRI checkpoint for this application."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from urllib.request import urlopen

import torch

from mri_classifier.model import create_model

SOURCE_COMMIT = "4398e85a9c138e2a15b91f6bf970bd719af3dcf6"
SOURCE_URL = (
    "https://raw.githubusercontent.com/uditmahato/brain_tumor_detection/"
    f"{SOURCE_COMMIT}/best_model.pth"
)
CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("artifacts/checkpoints/best_model.pt"))
    parser.add_argument("--force", action="store_true", help="Replace an existing checkpoint.")
    args = parser.parse_args()
    if args.destination.exists() and not args.force:
        raise FileExistsError(f"Checkpoint already exists: {args.destination}. Use --force to replace it.")

    with urlopen(SOURCE_URL, timeout=60) as response:
        source_state = torch.load(io.BytesIO(response.read()), map_location="cpu", weights_only=True)
    converted_state = {key.removeprefix("base_model."): value for key, value in source_state.items()}
    model = create_model(num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(converted_state, strict=True)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": CLASSES,
            "image_size": 224,
            "architecture": "efficientnet_b0",
            "checkpoint_source": "https://github.com/uditmahato/brain_tumor_detection",
            "source_commit": SOURCE_COMMIT,
            "intended_use": "Educational portfolio demonstration only; not for clinical use.",
        },
        args.destination,
    )
    print(f"Saved converted demo checkpoint to {args.destination}")


if __name__ == "__main__":
    main()
