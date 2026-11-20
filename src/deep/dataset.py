"""PyTorch dataset of (degraded, sharp) pairs. OWNER: Zermatox

    ds = PairedDataset("train", augment=True)
    degraded, sharp = ds[0]        # two float32 tensors, shape (3, 128, 128), values in [0, 1]

Combines Zermatox's loader (file pairing and checks) with the flip/rotation augmentation
Seth wrote in train.py, so there is one dataset class for train.py and predict.py.
`DeconvolutionDataset` is kept as an alias of the original name.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.common.io import DATA_DIR


class PairedDataset(Dataset):
    """Paired degraded/sharp astronomical image dataset.

    split:   "train" / "val" / "test" / ...
    augment: random horizontal/vertical flips and 90-degree rotations, applied identically
             to both images. Use ONLY for train. Galaxies have no preferred orientation.
    limit:   use only the first `limit` images (training-set-size ablation).
    """

    def __init__(self, split: str = "train", data_dir: Path | str = DATA_DIR, augment: bool = False,
                 limit: int | None = None, seed: int = 559) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.augment = augment
        self.rng = random.Random(seed)

        self.degraded_dir = self.data_dir / split / "degraded"
        self.sharp_dir = self.data_dir / split / "sharp"
        for folder in (self.degraded_dir, self.sharp_dir):
            if not folder.exists():
                raise FileNotFoundError(f"Missing image directory: {folder}")

        self.files = sorted(
            path.name for path in self.degraded_dir.glob("*.png") if (self.sharp_dir / path.name).exists()
        )
        if limit is not None:
            self.files = self.files[:limit]
        if not self.files:
            raise RuntimeError(f"No matching degraded/sharp image pairs found for split '{split}'")

        # The dataset is small, so load everything once instead of re-reading files every epoch.
        self.pairs = [(self._load_image(self.degraded_dir / f), self._load_image(self.sharp_dir / f))
                      for f in self.files]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        degraded, sharp = self.pairs[index]
        if self.augment:
            if self.rng.random() < 0.5:  # horizontal flip
                degraded, sharp = torch.flip(degraded, dims=[2]), torch.flip(sharp, dims=[2])
            if self.rng.random() < 0.5:  # vertical flip
                degraded, sharp = torch.flip(degraded, dims=[1]), torch.flip(sharp, dims=[1])
            rotations = self.rng.randint(0, 3) if degraded.shape[1] == degraded.shape[2] else self.rng.choice([0, 2])
            if rotations:
                degraded = torch.rot90(degraded, rotations, dims=[1, 2])
                sharp = torch.rot90(sharp, rotations, dims=[1, 2])
        return degraded.contiguous(), sharp.contiguous()

    @staticmethod
    def _load_image(path: Path) -> torch.Tensor:
        array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32).copy() / 255.0
        # height x width x channels -> channels x height x width for PyTorch
        return torch.from_numpy(array).permute(2, 0, 1)


DeconvolutionDataset = PairedDataset  # original name from Zermatox's branch
