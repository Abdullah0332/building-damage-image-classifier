"""Tests for the archive extraction in scripts/download_data.py. No network access."""

import importlib.util
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "download_data.py"
spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


def test_extract_keeps_images_only(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("test/Positive/001.jpg", b"jpeg bytes")
        zf.writestr("test/Positive/._001.jpg", b"resource fork")
        zf.writestr("test/readme.txt", b"text")
    out_dir = tmp_path / "out"

    count = download_data.extract_images(archive, out_dir)

    assert count == 1
    assert [p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()] == [
        "test/Positive/001.jpg"
    ]


def test_extract_refuses_paths_outside_the_target(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escaped.jpg", b"x")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises(ValueError, match="Unsafe path"):
        download_data.extract_images(archive, out_dir)
    assert not (tmp_path / "escaped.jpg").exists()


def test_sha256_of_known_content(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")

    assert download_data.sha256_of(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
