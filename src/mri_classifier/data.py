"""Dataset loading and preprocessing shared by training and inference."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_SPLITS = ("train", "val", "test")


def train_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_datasets(data_dir: str | Path, image_size: int):
    """Load processed ImageFolder splits, ensuring labels match exactly."""
    root = Path(data_dir)
    missing = [split for split in VALID_SPLITS if not (root / split).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed split(s): {', '.join(missing)}. "
            "Run `python -m mri_classifier.prepare_data` first."
        )
    train_set = datasets.ImageFolder(root / "train", transform=train_transform(image_size))
    val_set = datasets.ImageFolder(root / "val", transform=eval_transform(image_size))
    test_set = datasets.ImageFolder(root / "test", transform=eval_transform(image_size))
    if not train_set.classes:
        raise ValueError("Training folder has no class directories with images.")
    if train_set.classes != val_set.classes or train_set.classes != test_set.classes:
        raise ValueError("Class folders must be identical in train, val, and test splits.")
    return train_set, val_set, test_set


def make_loaders(train_set, val_set, test_set, batch_size: int, num_workers: int):
    options = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": True}
    return (
        DataLoader(train_set, shuffle=True, **options),
        DataLoader(val_set, shuffle=False, **options),
        DataLoader(test_set, shuffle=False, **options),
    )
