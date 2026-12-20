import json

import pytest

from damage_classifier.plots import select_failures
from damage_classifier.predictions import Prediction, read_predictions, write_predictions
from damage_classifier.report import build_report, format_summary


def make_predictions():
    return [
        Prediction("Negative/000.png", "Negative", "Negative", 0.99),
        Prediction("Negative/001.png", "Negative", "Positive", 0.60),
        Prediction("Positive/000.png", "Positive", "Positive", 0.95),
        Prediction("Positive/001.png", "Positive", "Negative", 0.90),
    ]


def test_predictions_round_trip(tmp_path):
    path = tmp_path / "out" / "predictions.csv"
    write_predictions(make_predictions(), path)

    assert read_predictions(path) == make_predictions()


def test_read_predictions_rejects_wrong_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("path,label\na.png,x\n")
    with pytest.raises(ValueError, match="columns"):
        read_predictions(path)


def test_failures_are_ordered_by_confidence():
    failures = select_failures(make_predictions(), limit=5)

    assert [f.path for f in failures] == ["Positive/001.png", "Negative/001.png"]
    assert len(select_failures(make_predictions(), limit=1)) == 1


def test_report_writes_metrics_and_both_figures(image_root, tmp_path):
    out_dir = tmp_path / "report"

    summary = build_report(make_predictions(), image_root, out_dir, title="test")

    assert json.loads((out_dir / "metrics.json").read_text()) == summary
    assert summary["accuracy"] == 0.5
    assert summary["confusion_matrix"] == [[1, 1], [1, 1]]
    for name in ("confusion_matrix.png", "failures.png"):
        assert (out_dir / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "accuracy: 0.5000" in format_summary(summary)


def test_report_skips_gallery_when_nothing_is_wrong(image_root, tmp_path):
    correct_only = [p for p in make_predictions() if p.is_correct]

    summary = build_report(correct_only, image_root, tmp_path, title="test")

    assert summary["accuracy"] == 1.0
    assert not (tmp_path / "failures.png").exists()


def test_report_rejects_empty_predictions(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        build_report([], tmp_path, tmp_path, title="test")
