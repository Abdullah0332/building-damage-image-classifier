# building-damage-image-classifier

Classifies photos of concrete surfaces as cracked or not cracked. Two models share one evaluation pipeline: a logistic regression baseline on eight hand-written image statistics, and a fine-tuning script for a pretrained ResNet18 or MobileNetV3-Small in PyTorch.

Visual inspection of concrete is slow, and a classifier that flags cracked patches is a common first step towards automating it. The baseline shows how far simple features get before any GPU time is spent. On this dataset they get to 99.0% (details under [Results](#results)), which changes what the fine-tuned model has to prove.

Status: the data pipeline, the baseline and the evaluation report have been run on real images and their results are below. The PyTorch training code is written but has not been executed yet. See [Not run yet](#not-run-yet).

## How it works

```text
scripts/download_data.py      data/raw/test/{Negative,Positive}/*.jpg
            |
            v
damage_classifier.data        data/manifest.csv  (path, label, split)
            |
     +------+----------------------+
     |                             |
     v                             v
damage_classifier.baseline    damage_classifier.train  ->  runs/<arch>/best.pt
(scikit-learn, no PyTorch)    damage_classifier.predict    (PyTorch)
     |                             |
     +------+----------------------+
            v
   predictions_<split>.csv  (path, true_label, pred_label, confidence)
            |
            v
damage_classifier.report      metrics.json, confusion_matrix.png, failures.png
```

The manifest fixes the train/val/test assignment of every image. Byte-identical duplicate files are dropped first, so one image cannot sit in two splits. The split is then stratified per class and depends only on the file list and a seed, so the baseline and the network are trained and scored on exactly the same images.

Both models write the same predictions CSV. The report step reads only that file, so it runs without PyTorch and does not care which model produced the predictions.

| Module | Needs PyTorch | Purpose |
| --- | --- | --- |
| `data.py` | no | scan class folders, drop exact duplicate files, stratified split, manifest CSV |
| `baseline.py` | no | brightness and gradient statistics on a 64x64 greyscale copy, then logistic regression |
| `metrics.py` | no | confusion matrix, precision, recall, F1, Wilson interval for accuracy |
| `plots.py`, `report.py` | no | confusion matrix figure, failure gallery, `metrics.json` |
| `config.py` | no | YAML training config with validation |
| `torch_data.py` | yes | `Dataset` over the manifest, augmentation |
| `model.py` | yes | backbone with a new linear head, checkpoint save and load |
| `train.py` | yes | training loop, early stopping on validation macro F1 |
| `predict.py` | yes | checkpoint to predictions CSV |

Training, as written in `train.py`: all layers are trained with AdamW, the learning rate follows a cosine schedule, and the checkpoint with the best validation macro F1 is kept. Augmentation is a random crop that keeps at least 70% of the image, horizontal and vertical flips (a crack has no "up"), and brightness and contrast jitter. The test split is only read by `predict.py`.

The failure gallery shows the wrong predictions with the highest confidence first. A confident mistake is usually a questionable label or something the model has learned wrongly, so it is more useful to look at than a near 50/50 one.

### Data

`scripts/download_data.py` fetches `data/test.zip` (49 MB, 8,000 JPEGs, 4,000 per class, 227x227 pixels) from the Hugging Face dataset [mohammadnajeeb/concrete_crack_images](https://huggingface.co/datasets/mohammadnajeeb/concrete_crack_images), pinned to commit `8978838` and checked against a SHA-256 hash. The dataset card gives the licence as CC BY 4.0 and nothing else.

The folder names, image size and file naming match "Concrete Crack Images for Classification" by Çağlar Fırat Özgenel (Mendeley Data, DOI [10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2), also CC BY 4.0), so this is probably a re-upload of a part of it. The files have not been compared against the original.

Only the upstream "test" archive is used, to keep the download small. This project ignores the upstream split names and makes its own 70/15/15 split.

The archive contains 71 files that are byte-for-byte copies of another file in it (68 groups, 61 of them in the Negative class). `damage_classifier.data` keeps one file of each group, which leaves 7,929 images. With the copies left in, 16 test images had an identical twin in the train split. Only exact copies are detected. Re-encoded copies or overlapping crops would not be found.

The images in `reports/` come from this dataset. No API keys or accounts are needed anywhere in this project.

## How to run

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # no PyTorch

python scripts/download_data.py          # 49 MB into data/raw/
python -m damage_classifier.data         # writes data/manifest.csv

python -m damage_classifier.baseline     # writes runs/baseline/predictions_test.csv
python -m damage_classifier.report \
    --predictions runs/baseline/predictions_test.csv \
    --out-dir reports/baseline \
    --title "Logistic regression baseline (test split)"
```

Fine-tuning needs PyTorch and torchvision, a much larger install (from a few hundred MB to several GB, depending on platform):

```bash
pip install -r requirements-train.txt

python -m damage_classifier.train --config configs/resnet18.yaml
python -m damage_classifier.predict --checkpoint runs/resnet18/best.pt --split test
python -m damage_classifier.report \
    --predictions runs/resnet18/predictions_test.csv \
    --out-dir reports/resnet18 \
    --title "ResNet18 (test split)"
```

`configs/mobilenet_v3_small.yaml` does the same for the smaller backbone. Every command has `--help`; for `train` and `predict` that needs PyTorch installed.

## Tests

```bash
pytest -ra
```

Result on macOS with Python 3.13 and without PyTorch: 42 passed, 1 skipped. The skipped item is `tests/test_torch_smoke.py`, which skips itself when PyTorch is not installed.

The tests use small synthetic images generated in `tests/conftest.py` (grey noise, with a dark line for the "cracked" class). They check the plumbing: duplicate removal, splitting, CSV formats, metric formulas against scikit-learn, config validation, report files, and that the download script refuses archive entries that point outside the target folder. They say nothing about accuracy on real photos.

`.github/workflows/tests.yml` runs the same command on Python 3.10 and 3.13.

## Results

Everything in this section comes from the commands under [How to run](#how-to-run), run on the real images with the default seed (42). The numbers are in `reports/baseline/metrics.json`.

Split written by `python -m damage_classifier.data`:

| Split | Negative | Positive |
| --- | --- | --- |
| train | 2,756 | 2,795 |
| val | 590 | 599 |
| test | 590 | 599 |

The classes are no longer exactly balanced because most of the dropped duplicates were Negative.

Logistic regression baseline on the test split (`python -m damage_classifier.baseline`, then the `report` command above; feature extraction, fit and prediction took about 4 seconds on a laptop CPU):

| Metric | Value |
| --- | --- |
| Accuracy | 0.9899 (1,177 of 1,189), 95% Wilson interval 0.9824 to 0.9942 |
| Macro F1 | 0.9899 |
| Negative | precision 0.9865, recall 0.9932 (4 of 590 wrong) |
| Positive | precision 0.9933, recall 0.9866 (8 of 599 wrong) |

![Confusion matrix of the baseline](reports/baseline/confusion_matrix.png)

All twelve test errors, most confident first:

![Misclassified test images of the baseline](reports/baseline/failures.png)

Eight of the twelve are cracks the baseline missed. In the gallery, most of them are thin cracks, or cracks on mottled or rough surfaces where the surface itself already has dark patches. The most confident mistake (shown as 1.00) is a hairline crack on a mottled surface. The four false alarms are a surface with dark pits, a patch with a red painted band along one edge, a dark surface with a stain, and a dark surface with a lighter flaked area. That fits features that only measure how dark and how sharp-edged an image is, with no notion of shape.

Before the duplicates were removed, the same pipeline scored 1,192 of 1,200 (0.9933) on its test split. That split is a different sample of images, so the two numbers cannot be compared directly; the earlier one is mentioned only because it was the first result this project produced.

The baseline does not use the validation split, because it has no hyperparameters that were tuned.

There are no results for ResNet18 or MobileNetV3-Small yet.

## Not run yet

- Fine-tuning (`train.py`), prediction from a checkpoint (`predict.py`) and the modules they import (`model.py`, `torch_data.py`). PyTorch was not installed in the environment where this was built, so this code has never been executed. It needs `pip install -r requirements-train.txt` and a one-time download of the ImageNet weights (about 45 MB for ResNet18). A few epochs on 5,551 images should be feasible on a laptop CPU or Apple Silicon and quick on a GPU, but this has not been timed.
- `tests/test_torch_smoke.py`. It trains MobileNetV3-Small for one epoch on synthetic images with random weights and runs prediction. It is the first thing to run after installing PyTorch, and it may fail on details that could not be checked without it.
- The GitHub Actions workflow. It has not run, because the repository has not been pushed.
- `scripts/download_data.py --archive train` and `--archive validation` (147 MB and 49 MB). Their sizes and SHA-256 hashes come from the Hugging Face API for the pinned commit. The archives themselves were never downloaded, so the check has not been exercised on them.

## Limitations

- The dataset is easy. Eight scalar features reach 99.0%, so the test split leaves a network twelve errors to improve on, and the 95% interval of the baseline is about 1.2 percentage points wide. A fine-tuned CNN that scores 99.8% here would not be shown to be better in any way that matters.
- If the images are from Özgenel's dataset, they are patches cut from 458 larger photos, according to that dataset's description. A random split then puts patches of the same photo, and possibly of the same crack, in both train and test. The file names do not say which photo a patch came from, so a split by photo was not possible. Removing exact duplicates does not fix this. Reported accuracy is likely higher than it would be on a new building.
- One site, one camera, one material. Nothing here says how either model behaves on brick, asphalt, plaster, painted walls, shadows, joints or stains.
- Two classes only. "Cracked" covers hairline and wide cracks alike, and there is no localisation or severity estimate. The code handles more than two classes, but that path is only tested on metric functions.
- The labels are taken as given. Nothing was checked or relabelled.
- Training is seeded, but PyTorch results can still differ between devices and library versions.

## Next steps

1. Install PyTorch, run the smoke test, fix whatever it finds.
2. Train ResNet18 and MobileNetV3-Small, add their reports next to the baseline, and compare the three failure galleries.
3. Test on a harder set. SDNET2018 has bridge decks, walls and pavements with thinner cracks and more clutter, and should separate the baseline from the network. Scoring a model trained here on those images without retraining would measure how well it transfers.
4. Get a dataset with photo-level identifiers and split by photo.
5. Add Grad-CAM overlays to the failure gallery to see what the network looks at.

## Licence

Code: MIT, see [LICENSE](LICENSE). Dataset and the example images in `reports/`: CC BY 4.0, credited to the sources named under [Data](#data).
