"""Classification metrics in plain NumPy."""

from __future__ import annotations

import math

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    """Count matrix where entry [i, j] is "true class i, predicted class j"."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def per_class_metrics(matrix: np.ndarray) -> list[dict[str, float]]:
    """Precision, recall, F1 and support per class; a zero denominator gives 0.0."""
    results = []
    for i in range(matrix.shape[0]):
        true_positive = int(matrix[i, i])
        predicted = int(matrix[:, i].sum())
        actual = int(matrix[i, :].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        denominator = precision + recall
        f1 = 2 * precision * recall / denominator if denominator else 0.0
        results.append({"precision": precision, "recall": recall, "f1": f1, "support": actual})
    return results


def accuracy(matrix: np.ndarray) -> float:
    total = int(matrix.sum())
    return float(np.trace(matrix)) / total if total else 0.0


def macro_f1(matrix: np.ndarray) -> float:
    return float(np.mean([m["f1"] for m in per_class_metrics(matrix)]))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% for the default z)."""
    # Chosen over the normal approximation, which misbehaves near 0 and 1.
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def summarize(y_true, y_pred, names: list[str]) -> dict:
    """All metrics for one set of predictions, as a JSON-serialisable dict."""
    matrix = confusion_matrix(y_true, y_pred, len(names))
    low, high = wilson_interval(int(np.trace(matrix)), int(matrix.sum()))
    return {
        "n_samples": int(matrix.sum()),
        "accuracy": accuracy(matrix),
        "accuracy_ci95": [low, high],
        "macro_f1": macro_f1(matrix),
        "per_class": dict(zip(names, per_class_metrics(matrix))),
        "class_names": names,
        "confusion_matrix": matrix.tolist(),
    }
