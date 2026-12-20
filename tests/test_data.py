from collections import Counter

import pytest

from damage_classifier.data import (
    ManifestRow,
    class_names,
    drop_duplicate_files,
    read_manifest,
    rows_for_split,
    scan_image_folder,
    stratified_split,
    write_manifest,
)


def test_scan_finds_images_and_ignores_other_files(image_root):
    (image_root / "Positive" / "notes.txt").write_text("not an image")
    (image_root / "Positive" / "._000.png").write_bytes(b"resource fork")
    (image_root / "stray.png").write_bytes(b"not inside a class folder")

    samples = scan_image_folder(image_root)

    assert len(samples) == 40
    assert Counter(label for _, label in samples) == {"Negative": 20, "Positive": 20}
    assert samples[0] == ("Negative/000.png", "Negative")


def test_scan_rejects_missing_and_empty_folders(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_image_folder(tmp_path / "missing")
    (tmp_path / "empty" / "Positive").mkdir(parents=True)
    with pytest.raises(ValueError, match="No images"):
        scan_image_folder(tmp_path / "empty")


def test_split_is_stratified_and_covers_every_sample_once(image_root):
    samples = scan_image_folder(image_root)
    rows = stratified_split(samples, val_fraction=0.2, test_fraction=0.2, seed=7)

    assert sorted(r.path for r in rows) == sorted(path for path, _ in samples)
    counts = Counter((r.split, r.label) for r in rows)
    for label in ("Negative", "Positive"):
        assert counts[("train", label)] == 12
        assert counts[("val", label)] == 4
        assert counts[("test", label)] == 4


def test_split_depends_only_on_seed_not_on_input_order(image_root):
    samples = scan_image_folder(image_root)

    assert stratified_split(samples, seed=3) == stratified_split(samples[::-1], seed=3)
    assert stratified_split(samples, seed=3) != stratified_split(samples, seed=4)


@pytest.mark.parametrize("val, test", [(-0.1, 0.2), (0.5, 0.5), (0.2, 0.9)])
def test_split_rejects_bad_fractions(val, test):
    with pytest.raises(ValueError):
        stratified_split([("a.png", "x")], val_fraction=val, test_fraction=test)


def test_manifest_round_trip(tmp_path):
    rows = [
        ManifestRow("Negative/a.png", "Negative", "train"),
        ManifestRow("Positive/b.png", "Positive", "val"),
        ManifestRow("Positive/c.png", "Positive", "test"),
    ]
    path = tmp_path / "nested" / "manifest.csv"
    write_manifest(rows, path)

    loaded = read_manifest(path)

    assert loaded == rows
    assert class_names(loaded) == ["Negative", "Positive"]
    assert rows_for_split(loaded, "val") == [rows[1]]
    with pytest.raises(ValueError):
        rows_for_split(loaded, "holdout")


def test_read_manifest_rejects_wrong_columns_and_splits(tmp_path):
    wrong_columns = tmp_path / "columns.csv"
    wrong_columns.write_text("file,class\na.png,x\n")
    with pytest.raises(ValueError, match="columns"):
        read_manifest(wrong_columns)

    wrong_split = tmp_path / "split.csv"
    wrong_split.write_text("path,label,split\na.png,x,holdout\n")
    with pytest.raises(ValueError, match="Unknown split"):
        read_manifest(wrong_split)


def test_duplicate_files_are_dropped_and_first_path_is_kept(image_root):
    original = image_root / "Negative" / "003.png"
    (image_root / "Negative" / "zzz_copy.png").write_bytes(original.read_bytes())
    samples = scan_image_folder(image_root)

    kept, dropped = drop_duplicate_files(image_root, samples)

    assert dropped == 1
    assert len(kept) == 40
    assert ("Negative/003.png", "Negative") in kept
    assert ("Negative/zzz_copy.png", "Negative") not in kept


def test_duplicate_files_with_different_labels_are_an_error(image_root):
    original = image_root / "Negative" / "003.png"
    (image_root / "Positive" / "zzz_copy.png").write_bytes(original.read_bytes())

    with pytest.raises(ValueError, match="different labels"):
        drop_duplicate_files(image_root, scan_image_folder(image_root))
