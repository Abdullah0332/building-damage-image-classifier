"""Turn a predictions CSV into metrics.json, a confusion matrix and a failure gallery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import summarize
from .plots import plot_confusion_matrix, plot_failure_gallery, select_failures
from .predictions import Prediction, read_predictions


def build_report(
    predictions: list[Prediction],
    data_root: Path,
    out_dir: Path,
    title: str,
    gallery_size: int = 12,
) -> dict:
    """Write the report files to out_dir and return the metrics dict."""
    if not predictions:
        raise ValueError("The predictions file is empty")

    names = sorted({p.true_label for p in predictions} | {p.pred_label for p in predictions})
    index = {name: i for i, name in enumerate(names)}
    summary = summarize(
        [index[p.true_label] for p in predictions],
        [index[p.pred_label] for p in predictions],
        names,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_confusion_matrix(
        np.array(summary["confusion_matrix"]), names, out_dir / "confusion_matrix.png", title
    )

    failures = select_failures(predictions, gallery_size)
    if failures:
        plot_failure_gallery(failures, data_root, out_dir / "failures.png")
    return summary


def format_summary(summary: dict) -> str:
    low, high = summary["accuracy_ci95"]
    lines = [
        f"samples:  {summary['n_samples']}",
        f"accuracy: {summary['accuracy']:.4f} (95% CI {low:.4f} to {high:.4f})",
        f"macro F1: {summary['macro_f1']:.4f}",
    ]
    for name, m in summary["per_class"].items():
        lines.append(
            f"  {name}: precision {m['precision']:.4f}, recall {m['recall']:.4f}, "
            f"F1 {m['f1']:.4f}, support {m['support']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an evaluation report from predictions.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/test"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--title", default="Confusion matrix (test split)")
    parser.add_argument("--gallery-size", type=int, default=12)
    args = parser.parse_args()

    summary = build_report(
        read_predictions(args.predictions),
        args.data_root,
        args.out_dir,
        args.title,
        args.gallery_size,
    )
    print(format_summary(summary))
    print(f"Report written to {args.out_dir}")


if __name__ == "__main__":
    main()
