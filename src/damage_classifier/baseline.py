"""Non-neural baseline: eight hand-written image statistics and logistic regression."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ManifestRow, class_names, read_manifest, rows_for_split
from .predictions import Prediction, write_predictions

FEATURE_NAMES = (
    "mean",
    "std",
    "p01",
    "p05",
    "dark_fraction",
    "gradient_mean",
    "gradient_p95",
    "gradient_max",
)
FEATURE_IMAGE_SIZE = 64


def extract_features(image: Image.Image) -> np.ndarray:
    """Brightness and edge statistics of a downscaled greyscale copy."""
    grey = image.convert("L").resize((FEATURE_IMAGE_SIZE, FEATURE_IMAGE_SIZE), Image.BILINEAR)
    pixels = np.asarray(grey, dtype=np.float32) / 255.0

    mean, std = pixels.mean(), pixels.std()
    grad_rows, grad_cols = np.gradient(pixels)
    gradient = np.hypot(grad_rows, grad_cols)

    return np.array(
        [
            mean,
            std,
            np.percentile(pixels, 1),
            np.percentile(pixels, 5),
            (pixels < mean - 2 * std).mean(),
            gradient.mean(),
            np.percentile(gradient, 95),
            gradient.max(),
        ],
        dtype=np.float32,
    )


def feature_matrix(rows: list[ManifestRow], data_root: Path) -> np.ndarray:
    features = []
    for row in rows:
        with Image.open(Path(data_root) / row.path) as image:
            features.append(extract_features(image))
    return np.stack(features)


def run_baseline(
    rows: list[ManifestRow], data_root: Path, eval_split: str = "test"
) -> list[Prediction]:
    """Fit on the train split and return predictions for eval_split."""
    names = class_names(rows)
    index = {name: i for i, name in enumerate(names)}
    train_rows = rows_for_split(rows, "train")
    eval_rows = rows_for_split(rows, eval_split)
    if not train_rows or not eval_rows:
        raise ValueError(f"The manifest needs rows in both 'train' and '{eval_split}'")

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(feature_matrix(train_rows, data_root), [index[r.label] for r in train_rows])

    probabilities = model.predict_proba(feature_matrix(eval_rows, data_root))
    # predict_proba columns follow model.classes_, which skips a class missing from train.
    predicted = model.classes_[probabilities.argmax(axis=1)]
    return [
        Prediction(row.path, row.label, names[int(label)], float(probs.max()))
        for row, label, probs in zip(eval_rows, predicted, probabilities)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the logistic regression baseline.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/test"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--split", default="test", choices=("val", "test"))
    args = parser.parse_args()

    predictions = run_baseline(read_manifest(args.manifest), args.data_root, args.split)
    out_path = args.out_dir / f"predictions_{args.split}.csv"
    write_predictions(predictions, out_path)

    correct = sum(p.is_correct for p in predictions)
    print(f"Baseline accuracy on {args.split}: {correct}/{len(predictions)} = {correct / len(predictions):.4f}")
    print(f"Predictions written to {out_path}")


if __name__ == "__main__":
    main()
