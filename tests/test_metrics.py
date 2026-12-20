import numpy as np
import pytest
from sklearn import metrics as sk

from damage_classifier.metrics import (
    accuracy,
    confusion_matrix,
    macro_f1,
    per_class_metrics,
    summarize,
    wilson_interval,
)


def test_confusion_matrix_rows_are_true_labels():
    matrix = confusion_matrix([0, 0, 0, 1, 1], [0, 0, 1, 1, 0], n_classes=2)

    assert matrix.tolist() == [[2, 1], [1, 1]]


def test_confusion_matrix_rejects_length_mismatch():
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0], n_classes=2)


def test_hand_computed_binary_case():
    matrix = np.array([[8, 2], [1, 9]])

    negative, positive = per_class_metrics(matrix)

    assert positive["precision"] == pytest.approx(9 / 11)
    assert positive["recall"] == pytest.approx(9 / 10)
    assert positive["support"] == 10
    assert negative["precision"] == pytest.approx(8 / 9)
    assert accuracy(matrix) == pytest.approx(17 / 20)


def test_never_predicted_class_scores_zero_instead_of_dividing_by_zero():
    matrix = confusion_matrix([0, 0, 1], [0, 0, 0], n_classes=2)

    assert per_class_metrics(matrix)[1] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert accuracy(np.zeros((2, 2), dtype=int)) == 0.0


def test_matches_scikit_learn_on_random_three_class_labels():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 3, 500)
    y_pred = np.where(rng.random(500) < 0.7, y_true, rng.integers(0, 3, 500))

    matrix = confusion_matrix(y_true, y_pred, 3)

    assert np.array_equal(matrix, sk.confusion_matrix(y_true, y_pred))
    assert accuracy(matrix) == pytest.approx(sk.accuracy_score(y_true, y_pred))
    assert macro_f1(matrix) == pytest.approx(sk.f1_score(y_true, y_pred, average="macro"))
    precision, recall, _, _ = sk.precision_recall_fscore_support(y_true, y_pred, average=None)
    ours = per_class_metrics(matrix)
    assert [m["precision"] for m in ours] == pytest.approx(precision)
    assert [m["recall"] for m in ours] == pytest.approx(recall)


def test_wilson_interval():
    low, high = wilson_interval(50, 100)
    assert (low, high) == pytest.approx((0.4038, 0.5962), abs=1e-4)

    low, high = wilson_interval(100, 100)
    assert high == pytest.approx(1.0) and high <= 1.0  # stays inside [0, 1] at the boundary
    assert 0.96 < low < 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_summarize_is_json_serialisable_and_consistent():
    import json

    summary = summarize([0, 0, 1, 1], [0, 1, 1, 1], ["Negative", "Positive"])

    json.dumps(summary)
    assert summary["n_samples"] == 4
    assert summary["accuracy"] == 0.75
    assert summary["confusion_matrix"] == [[1, 1], [0, 2]]
    assert summary["per_class"]["Positive"]["recall"] == 1.0
    assert summary["accuracy_ci95"][0] < 0.75 < summary["accuracy_ci95"][1]
