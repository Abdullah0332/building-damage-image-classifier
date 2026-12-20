"""Training configuration, loaded from a YAML file and validated."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

SUPPORTED_ARCHS = ("resnet18", "mobilenet_v3_small")


@dataclass(frozen=True)
class TrainConfig:
    data_root: str = "data/raw/test"
    manifest: str = "data/manifest.csv"
    output_dir: str = "runs/resnet18"
    arch: str = "resnet18"
    pretrained: bool = True
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 2
    num_workers: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        if self.arch not in SUPPORTED_ARCHS:
            raise ValueError(f"arch must be one of {SUPPORTED_ARCHS}, got {self.arch!r}")
        for name in ("image_size", "batch_size", "epochs", "patience"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0 or self.num_workers < 0:
            raise ValueError("weight_decay and num_workers must not be negative")


def _coerce(name: str, value, target_type: type):
    # PyYAML reads "3e-4" as a string, and bool("false") is True, so neither is trusted as-is.
    if target_type is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true or false, got {value!r}")
        return value
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a {target_type.__name__}, got {value!r}")
    try:
        return target_type(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a {target_type.__name__}, got {value!r}") from error


def load_config(path: Path) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")

    defaults = TrainConfig()
    known = {f.name: type(getattr(defaults, f.name)) for f in fields(TrainConfig)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")

    return TrainConfig(**{name: _coerce(name, value, known[name]) for name, value in raw.items()})
