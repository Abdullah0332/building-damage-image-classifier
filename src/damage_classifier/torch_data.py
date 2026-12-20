"""PyTorch dataset and image transforms. Requires torch and torchvision."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .data import ManifestRow

# The pretrained backbones expect inputs normalised with the ImageNet statistics.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    """Augmentation for training, a plain resize for evaluation."""
    normalise = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return transforms.Compose([transforms.Resize((image_size, image_size)), *normalise])
    # A crack has no "up", so both flips keep the label; the 0.7 crop floor keeps border cracks in frame.
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            *normalise,
        ]
    )


class ManifestDataset(Dataset):
    """Images listed in the manifest, returned as (tensor, integer label)."""

    def __init__(
        self,
        rows: list[ManifestRow],
        data_root: Path,
        class_names: list[str],
        transform: transforms.Compose,
    ) -> None:
        self.rows = rows
        self.data_root = Path(data_root)
        self.class_to_index = {name: i for i, name in enumerate(class_names)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.data_root / row.path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.class_to_index[row.label]
