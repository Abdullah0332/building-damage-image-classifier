import numpy as np
import pytest
from PIL import Image

from damage_classifier.baseline import FEATURE_NAMES, extract_features, run_baseline
from damage_classifier.data import ManifestRow, read_manifest, rows_for_split


def test_features_have_one_finite_value_per_name():
    flat = Image.new("RGB", (100, 80), (128, 128, 128))

    features = extract_features(flat)

    assert features.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(features).all()
    by_name = dict(zip(FEATURE_NAMES, features))
    assert by_name["mean"] == pytest.approx(128 / 255, abs=1e-3)
    assert by_name["std"] == 0 and by_name["gradient_max"] == 0


def test_dark_line_raises_edge_and_dark_tail_features():
    pixels = np.full((64, 64, 3), 180, dtype=np.uint8)
    plain = dict(zip(FEATURE_NAMES, extract_features(Image.fromarray(pixels))))
    pixels[30:33, :] = 30
    cracked = dict(zip(FEATURE_NAMES, extract_features(Image.fromarray(pixels))))

    assert cracked["gradient_max"] > plain["gradient_max"]
    assert cracked["dark_fraction"] > plain["dark_fraction"]
    assert cracked["p01"] < plain["p01"]


def test_baseline_separates_the_synthetic_classes(image_root, manifest_path):
    # The synthetic classes are trivially separable: this checks plumbing, not model quality.
    rows = read_manifest(manifest_path)

    predictions = run_baseline(rows, image_root, eval_split="test")

    assert [p.path for p in predictions] == [r.path for r in rows_for_split(rows, "test")]
    assert all(p.is_correct for p in predictions)
    assert all(0.5 <= p.confidence <= 1.0 for p in predictions)


def test_baseline_needs_train_and_eval_rows(image_root):
    only_train = [ManifestRow("Negative/000.png", "Negative", "train")]
    with pytest.raises(ValueError, match="needs rows"):
        run_baseline(only_train, image_root)
