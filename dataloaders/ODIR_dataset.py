from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .image_dataset import read_split_file


class ODIRDataset(Dataset):
    def __init__(self, split_dir, data_dir, split="train", repeat=None,
                 transform=None):
        self.data_dir = Path(data_dir)
        self.image_dir = self._resolve_subdirectory("images", "image")
        self.label_dir = self._resolve_subdirectory("labels", "label")
        self.transform = transform
        self.sample_list = read_split_file(split_dir, split)
        self.repeat = len(self.sample_list) if repeat is None else repeat

    def _resolve_subdirectory(self, preferred, legacy):
        for name in (preferred, legacy):
            path = self.data_dir / name
            if path.is_dir():
                return path
        raise FileNotFoundError(
            f"Expected '{preferred}/' or '{legacy}/' under {self.data_dir}"
        )

    def set_repeat(self, length):
        self.repeat = length

    def __len__(self):
        return self.repeat

    def __getitem__(self, index):
        name = self.sample_list[index % len(self.sample_list)]
        left_path = self.image_dir / f"{name}_left.jpg"
        right_path = self.image_dir / f"{name}_right.jpg"
        label_path = self.label_dir / f"{name}.npz"

        with Image.open(left_path) as image:
            left_image = image.convert("RGB")
        with Image.open(right_path) as image:
            right_image = image.convert("RGB")
        with np.load(label_path) as data:
            label = torch.as_tensor(data["array"], dtype=torch.float32)

        if self.transform is not None:
            left_image = self.transform(left_image)
            right_image = self.transform(right_image)
        return {
            "image": (left_image, right_image),
            "label": label,
            "name": name,
        }
