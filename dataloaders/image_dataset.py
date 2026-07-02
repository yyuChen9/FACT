from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_split_file(split_dir, split):
    path = Path(split_dir) / f"{split}.list"
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    samples = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not samples:
        raise ValueError(f"Split file is empty: {path}")
    return samples


class SingleImageDataset(Dataset):
    """Dataset for image/{id}.png and label/{id}.npz layouts."""

    def __init__(self, split_dir, data_dir, split="train", repeat=None,
                 transform=None, label_keys=("array",)):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.sample_list = read_split_file(split_dir, split)
        self.repeat = len(self.sample_list) if repeat is None else repeat
        self.label_keys = label_keys

    def set_repeat(self, length):
        self.repeat = length

    def __len__(self):
        return self.repeat

    def _load_label(self, path):
        if not path.is_file():
            raise FileNotFoundError(f"Label file not found: {path}")
        with np.load(path) as data:
            for key in self.label_keys:
                if key in data:
                    return data[key]
        raise KeyError(f"None of {self.label_keys} found in label file: {path}")

    def __getitem__(self, index):
        name = self.sample_list[index % len(self.sample_list)]
        image_path = self.data_dir / "image" / f"{name}.png"
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        label_path = self.data_dir / "label" / f"{name}.npz"
        label = torch.as_tensor(self._load_label(label_path), dtype=torch.float32)
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": label, "name": name}
