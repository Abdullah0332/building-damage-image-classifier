"""Download the concrete crack image archive and unpack it into data/raw/."""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "mohammadnajeeb/concrete_crack_images"
COMMIT = "897883867b6cb1059b7a4b44fe2689e6a7944386"
BASE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{COMMIT}/data"

# Only the "test" hash was checked against a downloaded file; the others are as the Hugging Face API lists them.
ARCHIVES = {
    "test": {
        "bytes": 49_064_368,
        "sha256": "3a6bd334b7b1c7bc1d067a8ddff8b807f4f03c798ba70f009cb5c90466509e4d",
    },
    "validation": {
        "bytes": 49_121_094,
        "sha256": "c6471f0341ad169c37f52058405661ac06f495438744c67be208fc110cd218c6",
    },
    "train": {
        "bytes": 146_713_981,
        "sha256": "bd45fa9f665cad9e67cf88e29a1000a9bc04fb00243a736d6ca4631819898287",
    },
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def extract_images(archive: Path, out_dir: Path) -> int:
    """Extract image files only, refusing any entry that would leave out_dir."""
    out_root = out_dir.resolve()
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = Path(info.filename)
            if info.is_dir() or name.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if name.name.startswith("."):  # macOS resource forks such as ._0001.jpg
                continue
            target = (out_root / name).resolve()
            if not target.is_relative_to(out_root):
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", choices=sorted(ARCHIVES), default="test")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    spec = ARCHIVES[args.archive]
    args.out.mkdir(parents=True, exist_ok=True)
    zip_path = args.out / f"{args.archive}.zip"

    if not zip_path.exists():
        url = f"{BASE_URL}/{args.archive}.zip"
        print(f"Downloading {url} ({spec['bytes'] / 1e6:.0f} MB)")
        download(url, zip_path)

    size = zip_path.stat().st_size
    if size != spec["bytes"]:
        print(f"Size mismatch: expected {spec['bytes']} bytes, got {size}", file=sys.stderr)
        return 1
    if spec["sha256"] and sha256_of(zip_path) != spec["sha256"]:
        print("SHA-256 mismatch, refusing to extract", file=sys.stderr)
        return 1

    count = extract_images(zip_path, args.out)
    print(f"Extracted {count} images to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
