"""Train an EfficientNet MRI classifier and save the best validation checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm.auto import tqdm

from .config import TrainConfig, seed_everything
from .data import load_datasets, make_loaders
from .model import create_model, set_backbone_trainable


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    correct = total = 0
    total_loss = 0.0
    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return {"loss": total_loss / total, "accuracy": correct / total}


def class_weights(targets: list[int], num_classes: int, device):
    counts = torch.bincount(torch.tensor(targets), minlength=num_classes).float()
    return (counts.sum() / (num_classes * counts)).to(device)


def plot_history(history: list[dict], destination: Path) -> None:
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.json")
    args = parser.parse_args()
    config = TrainConfig.from_json(args.config)
    if config.architecture != "efficientnet_b0":
        raise ValueError("This project currently supports architecture='efficientnet_b0' only.")
    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifact_dir = Path(config.artifact_dir)
    checkpoint_dir = artifact_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.save(artifact_dir / "run_config.json")

    train_set, val_set, test_set = load_datasets(config.data_dir, config.image_size)
    train_loader, val_loader, _ = make_loaders(
        train_set, val_set, test_set, config.batch_size, config.num_workers
    )
    model = create_model(len(train_set.classes), config.pretrained).to(device)
    if config.freeze_backbone_epochs:
        set_backbone_trainable(model, False)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_set.targets, len(train_set.classes), device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)

    best_accuracy = -1.0
    history = []
    print(f"Training on {device} with classes: {train_set.classes}")
    for epoch in range(1, config.epochs + 1):
        if epoch == config.freeze_backbone_epochs + 1:
            set_backbone_trainable(model, True)
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_metrics["accuracy"])
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(f"Epoch {epoch:02d}/{config.epochs} | train acc {train_metrics['accuracy']:.3f} | val acc {val_metrics['accuracy']:.3f}")
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": train_set.classes,
                    "image_size": config.image_size,
                    "architecture": config.architecture,
                    "best_val_accuracy": best_accuracy,
                },
                checkpoint_dir / "best_model.pt",
            )
    (artifact_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history, artifact_dir / "training_history.png")
    print(f"Saved best model (validation accuracy: {best_accuracy:.3f}) to {checkpoint_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
