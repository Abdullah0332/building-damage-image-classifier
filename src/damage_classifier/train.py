"""Fine-tune a pretrained backbone. Requires torch and torchvision."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import TrainConfig, load_config
from .data import class_names, read_manifest, rows_for_split
from .metrics import accuracy, confusion_matrix, macro_f1
from .model import build_model, pick_device, save_checkpoint
from .torch_data import ManifestDataset, build_transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, list[int], list[int]]:
    """Train for one pass if an optimizer is given, else evaluate; return (mean loss, true, predicted)."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).tolist())

    return total_loss / len(y_true), y_true, y_pred


def train(config: TrainConfig) -> list[dict]:
    """Keep the checkpoint with the best validation macro F1 as best.pt and return the epoch history."""
    set_seed(config.seed)
    device = pick_device()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")

    rows = read_manifest(config.manifest)
    names = class_names(rows)
    train_set = ManifestDataset(
        rows_for_split(rows, "train"), config.data_root, names, build_transforms(config.image_size, train=True)
    )
    val_set = ManifestDataset(
        rows_for_split(rows, "val"), config.data_root, names, build_transforms(config.image_size, train=False)
    )
    if len(train_set) == 0 or len(val_set) == 0:
        raise ValueError("The manifest needs rows in both the train and val splits")

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.seed),
    )
    val_loader = DataLoader(val_set, batch_size=config.batch_size, num_workers=config.num_workers)

    model = build_model(config.arch, len(names), config.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    print(f"Device: {device}. Train: {len(train_set)} images, val: {len(val_set)} images.")
    history: list[dict] = []
    best_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        train_loss, train_true, train_pred = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_true, val_pred = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        val_matrix = confusion_matrix(val_true, val_pred, len(names))
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": accuracy(confusion_matrix(train_true, train_pred, len(names))),
            "val_loss": val_loss,
            "val_accuracy": accuracy(val_matrix),
            "val_macro_f1": macro_f1(val_matrix),
        }
        history.append(record)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(
            f"epoch {epoch}/{config.epochs}  train_loss {train_loss:.4f}  "
            f"val_loss {val_loss:.4f}  val_acc {record['val_accuracy']:.4f}  "
            f"val_macro_f1 {record['val_macro_f1']:.4f}"
        )

        if record["val_macro_f1"] > best_f1:
            best_f1 = record["val_macro_f1"]
            epochs_without_improvement = 0
            save_checkpoint(output_dir / "best.pt", model, config.arch, names, config.image_size)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(f"No improvement for {config.patience} epochs, stopping early.")
                break

    print(f"Best val macro F1: {best_f1:.4f}. Checkpoint: {output_dir / 'best.pt'}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained image classifier.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
