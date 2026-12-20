"""Shared fixtures. All images used by the tests are synthetic and generated here."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from damage_classifier.data import scan_image_folder, stratified_split, write_manifest

CLASS_NAMES = ("Negative", "Positive")


def synthetic_surface(rng: np.random.Generator, cracked: bool, size: int = 64) -> Image.Image:
    """A noisy grey square, with a dark diagonal line if cracked. Not a real photo."""
    pixels = rng.normal(170, 8, (size, size))
    if cracked:
        offset = int(rng.integers(-size // 4, size // 4))
        for i in range(size):
            j = i + offset
            if 0 <= j < size - 1:
                pixels[i, j : j + 2] = 40
    grey = np.clip(pixels, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([grey] * 3, axis=-1))


@pytest.fixture
def image_root(tmp_path):
    """Folder with 20 synthetic images per class, in the layout scan_image_folder expects."""
    rng = np.random.default_rng(0)
    root = tmp_path / "images"
    for name in CLASS_NAMES:
        (root / name).mkdir(parents=True)
        for i in range(20):
            synthetic_surface(rng, cracked=name == "Positive").save(root / name / f"{i:03d}.png")
    return root


@pytest.fixture
def manifest_path(image_root, tmp_path):
    rows = stratified_split(scan_image_folder(image_root), val_fraction=0.2, test_fraction=0.2, seed=1)
    path = tmp_path / "manifest.csv"
    write_manifest(rows, path)
    return path
