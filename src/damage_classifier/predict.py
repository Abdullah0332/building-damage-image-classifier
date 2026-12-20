"""Run a trained checkpoint over one split and write the predictions CSV. Requires torch."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import ManifestRow, read_manifest, rows_for_split
from .model import load_checkpoint, pick_device
from .predictions import Prediction, write_predictions
from .torch_data import ManifestDataset, build_transforms


@torch.no_grad()
def predict(
    checkpoint: Path,
    rows: list[ManifestRow],
    data_root: Path,
    batch_size: int = 64,
    num_workers: int = 2,
) -> list[Prediction]:
    device = pick_device()
    model, names, image_size = load_checkpoint(checkpoint, device)
    dataset = ManifestDataset(rows, data_root, names, build_transforms(image_size, train=False))
    # shuffle is off, so batch order matches the order of `rows`.
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

    confidences: list[float] = []
    predicted: list[int] = []
    for images, _ in loader:
        probabilities = torch.softmax(model(images.to(device)), dim=1)
        confidence, label = probabilities.max(dim=1)
        confidences.extend(confidence.tolist())
        predicted.extend(label.tolist())

    return [
        Prediction(row.path, row.label, names[label], confidence)
        for row, label, confidence in zip(rows, predicted, confidences)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write predictions for one split of the manifest.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/test"))
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--out", type=Path, help="default: predictions_<split>.csv next to the checkpoint")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    rows = rows_for_split(read_manifest(args.manifest), args.split)
    if not rows:
        raise SystemExit(f"No rows in split {args.split!r} of {args.manifest}")
    predictions = predict(args.checkpoint, rows, args.data_root, args.batch_size, args.num_workers)

    out_path = args.out or args.checkpoint.parent / f"predictions_{args.split}.csv"
    write_predictions(predictions, out_path)
    correct = sum(p.is_correct for p in predictions)
    print(f"Accuracy on {args.split}: {correct}/{len(predictions)} = {correct / len(predictions):.4f}")
    print(f"Predictions written to {out_path}")


if __name__ == "__main__":
    main()
