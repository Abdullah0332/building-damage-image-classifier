"""Smoke tests for the PyTorch code path, skipped unless torch and torchvision are installed."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from damage_classifier.config import TrainConfig  # noqa: E402
from damage_classifier.data import read_manifest, rows_for_split  # noqa: E402
from damage_classifier.model import build_model  # noqa: E402
from damage_classifier.predict import predict  # noqa: E402
from damage_classifier.torch_data import ManifestDataset, build_transforms  # noqa: E402
from damage_classifier.train import train  # noqa: E402


@pytest.mark.parametrize("arch", ["resnet18", "mobilenet_v3_small"])
def test_model_head_has_one_output_per_class(arch):
    model = build_model(arch, num_classes=3, pretrained=False).eval()

    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 64, 64))

    assert logits.shape == (2, 3)


@pytest.mark.parametrize("train_mode", [True, False])
def test_dataset_returns_normalised_tensor_and_label_index(image_root, manifest_path, train_mode):
    rows = read_manifest(manifest_path)
    dataset = ManifestDataset(rows, image_root, ["Negative", "Positive"], build_transforms(48, train_mode))

    tensor, label = dataset[len(dataset) - 1]

    assert tensor.shape == (3, 48, 48)
    assert tensor.dtype == torch.float32
    assert label == 1  # rows are sorted by path, so the last one is Positive


def test_one_epoch_then_predict(image_root, manifest_path, tmp_path):
    config = TrainConfig(
        data_root=str(image_root),
        manifest=str(manifest_path),
        output_dir=str(tmp_path / "run"),
        arch="mobilenet_v3_small",
        pretrained=False,
        image_size=64,
        batch_size=8,
        epochs=1,
        num_workers=0,
    )

    history = train(config)

    assert len(history) == 1
    assert json.loads((tmp_path / "run" / "history.json").read_text()) == history
    test_rows = rows_for_split(read_manifest(manifest_path), "test")
    predictions = predict(tmp_path / "run" / "best.pt", test_rows, image_root, num_workers=0)
    assert [p.path for p in predictions] == [r.path for r in test_rows]
    assert all(0.0 <= p.confidence <= 1.0 for p in predictions)
