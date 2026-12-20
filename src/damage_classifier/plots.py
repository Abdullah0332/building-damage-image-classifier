"""Figures for the evaluation report: confusion matrix and failure gallery."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from .predictions import Prediction  # noqa: E402


def plot_confusion_matrix(matrix: np.ndarray, names: list[str], out_path: Path, title: str) -> None:
    """Heatmap coloured by row share, with the raw count written in each cell."""
    matrix = np.asarray(matrix)
    row_totals = matrix.sum(axis=1, keepdims=True)
    shares = np.divide(matrix, row_totals, out=np.zeros(matrix.shape), where=row_totals > 0)

    size = max(4.0, 1.4 * len(names) + 1.5)
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, fraction=0.046, label="Share of true class")

    ticks = range(len(names))
    ax.set_xticks(ticks, labels=names)
    ax.set_yticks(ticks, labels=names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in ticks:
        for j in ticks:
            colour = "white" if shares[i, j] > 0.5 else "black"
            ax.text(j, i, f"{matrix[i, j]}\n{shares[i, j]:.1%}", ha="center", va="center", color=colour)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def select_failures(predictions: list[Prediction], limit: int) -> list[Prediction]:
    """The most confident wrong predictions first."""
    wrong = [p for p in predictions if not p.is_correct]
    wrong.sort(key=lambda p: (-p.confidence, p.path))
    return wrong[:limit]


def plot_failure_gallery(
    failures: list[Prediction], data_root: Path, out_path: Path, columns: int = 4
) -> None:
    """Grid of misclassified images, each titled with true label, prediction and confidence."""
    if not failures:
        raise ValueError("No failures to plot")

    rows = math.ceil(len(failures) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    for ax, failure in zip(axes.flat, failures):
        with Image.open(Path(data_root) / failure.path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(
            f"true: {failure.true_label}\npred: {failure.pred_label} ({failure.confidence:.2f})",
            fontsize=9,
        )

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
