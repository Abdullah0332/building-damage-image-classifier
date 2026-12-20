"""Read and write the predictions CSV shared by the baseline and the PyTorch model."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

PREDICTION_FIELDS = ("path", "true_label", "pred_label", "confidence")


@dataclass(frozen=True)
class Prediction:
    path: str
    true_label: str
    pred_label: str
    confidence: float  # probability the model gave to pred_label

    @property
    def is_correct(self) -> bool:
        return self.true_label == self.pred_label


def write_predictions(predictions: list[Prediction], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_FIELDS)
        for p in predictions:
            writer.writerow((p.path, p.true_label, p.pred_label, f"{p.confidence:.6f}"))


def read_predictions(path: Path) -> list[Prediction]:
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != PREDICTION_FIELDS:
            raise ValueError(f"{path} must have the columns {', '.join(PREDICTION_FIELDS)}")
        return [
            Prediction(r["path"], r["true_label"], r["pred_label"], float(r["confidence"]))
            for r in reader
        ]
