"""Index a folder with one sub-folder per class, split it, and store the split as a CSV manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = ("path", "label", "split")


@dataclass(frozen=True)
class ManifestRow:
    path: str  # relative to the data root, POSIX separators
    label: str
    split: str


def scan_image_folder(root: Path) -> list[tuple[str, str]]:
    """Return sorted (relative_path, label) pairs for every image under root."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    samples = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for image in sorted(class_dir.iterdir()):
            if image.suffix.lower() in IMAGE_SUFFIXES and not image.name.startswith("."):
                samples.append((image.relative_to(root).as_posix(), class_dir.name))

    if not samples:
        raise ValueError(f"No images found in class sub-folders of {root}")
    return samples


def drop_duplicate_files(
    root: Path, samples: list[tuple[str, str]]
) -> tuple[list[tuple[str, str]], int]:
    """Keep the first path of each byte-identical file and return (kept, number dropped)."""
    # A copy left in could land in both train and test and leak into the test score.
    first_seen: dict[str, tuple[str, str]] = {}
    kept = []
    for path, label in sorted(samples):
        digest = hashlib.sha256((Path(root) / path).read_bytes()).hexdigest()
        if digest not in first_seen:
            first_seen[digest] = (path, label)
            kept.append((path, label))
        elif first_seen[digest][1] != label:
            raise ValueError(
                f"Identical files with different labels: {first_seen[digest][0]} and {path}"
            )
    return kept, len(samples) - len(kept)


def stratified_split(
    samples: list[tuple[str, str]],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> list[ManifestRow]:
    """Shuffle each class separately and cut it into train/val/test."""
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be >= 0 and sum to less than 1")

    by_label: dict[str, list[str]] = defaultdict(list)
    for path, label in samples:
        by_label[label].append(path)

    rng = random.Random(seed)
    rows = []
    for label in sorted(by_label):
        paths = sorted(by_label[label])
        rng.shuffle(paths)
        n_val = round(len(paths) * val_fraction)
        n_test = round(len(paths) * test_fraction)
        for i, path in enumerate(paths):
            if i < n_test:
                split = "test"
            elif i < n_test + n_val:
                split = "val"
            else:
                split = "train"
            rows.append(ManifestRow(path, label, split))
    return sorted(rows, key=lambda r: r.path)


def write_manifest(rows: list[ManifestRow], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_FIELDS)
        writer.writerows((r.path, r.label, r.split) for r in rows)


def read_manifest(path: Path) -> list[ManifestRow]:
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError(f"{path} must have the columns {', '.join(MANIFEST_FIELDS)}")
        rows = [ManifestRow(r["path"], r["label"], r["split"]) for r in reader]
    unknown = {r.split for r in rows} - set(SPLITS)
    if unknown:
        raise ValueError(f"Unknown split names in {path}: {sorted(unknown)}")
    return rows


def class_names(rows: list[ManifestRow]) -> list[str]:
    """Sorted class names. The position in this list is the integer label."""
    return sorted({r.label for r in rows})


def rows_for_split(rows: list[ManifestRow], split: str) -> list[ManifestRow]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return [r for r in rows if r.split == split]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a train/val/test manifest CSV.")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/test"))
    parser.add_argument("--out", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="do not drop byte-identical files before splitting",
    )
    args = parser.parse_args()

    samples = scan_image_folder(args.data_root)
    if not args.keep_duplicates:
        samples, dropped = drop_duplicate_files(args.data_root, samples)
        print(f"Dropped {dropped} byte-identical duplicate files, {len(samples)} left")
    rows = stratified_split(samples, args.val_fraction, args.test_fraction, args.seed)
    write_manifest(rows, args.out)

    counts = Counter((r.split, r.label) for r in rows)
    print(f"Wrote {len(rows)} rows to {args.out}")
    for split in SPLITS:
        per_class = ", ".join(f"{name}={counts[(split, name)]}" for name in class_names(rows))
        print(f"  {split}: {per_class}")


if __name__ == "__main__":
    main()
