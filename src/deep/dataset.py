from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class DeconvolutionDataset(Dataset):
    """Paired degraded/sharp astronomical image dataset."""

    def __init__(self, data_dir="data/processed", split="train"):
        self.data_dir = Path(data_dir)
        self.split = split

        self.degraded_dir = self.data_dir / split / "degraded"
        self.sharp_dir = self.data_dir / split / "sharp"

        if not self.degraded_dir.exists():
            raise FileNotFoundError(
                f"Missing degraded-image directory: {self.degraded_dir}"
            )

        if not self.sharp_dir.exists():
            raise FileNotFoundError(
                f"Missing sharp-image directory: {self.sharp_dir}"
            )

        self.files = sorted(
            path.name
            for path in self.degraded_dir.glob("*.png")
            if (self.sharp_dir / path.name).exists()
        )

        if not self.files:
            raise RuntimeError(
                f"No matching degraded/sharp image pairs found for split '{split}'"
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        filename = self.files[index]

        degraded_path = self.degraded_dir / filename
        sharp_path = self.sharp_dir / filename

        degraded = self._load_image(degraded_path)
        sharp = self._load_image(sharp_path)

        return degraded, sharp

    @staticmethod
    def _load_image(path):
        image = Image.open(path).convert("RGB")
        array = np.asarray(image, dtype=np.float32).copy() / 255.0

        # Convert from height x width x channels
        # to channels x height x width for PyTorch.
        tensor = torch.from_numpy(array).permute(2, 0, 1)

        return tensor