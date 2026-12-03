"""PyTorch dataset of degraded/sharp image pairs."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.common.io import DATA_DIR


class PairedDataset(Dataset):
    def __init__(
        self,
        split: str,
        data_dir: Path = DATA_DIR,
        augment: bool = False,
        limit: int | None = None,
        seed: int = 559,
    ) -> None:
        self.split = split
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.seed = seed
        # One generator for the whole dataset: each epoch draws new flips/rotations,
        # and the sequence is still reproducible from the seed.
        self.rng = random.Random(seed)

        self.degraded_dir = self.data_dir / split / "degraded"
        self.sharp_dir = self.data_dir / split / "sharp"

        if not self.degraded_dir.exists():
            raise FileNotFoundError(self.degraded_dir)

        if not self.sharp_dir.exists():
            raise FileNotFoundError(self.sharp_dir)

        files = sorted(path.name for path in self.degraded_dir.glob("*.png"))

        self.files = [
            name for name in files
            if (self.sharp_dir / name).exists()
        ]

        if limit is not None:
            rng = random.Random(seed)
            rng.shuffle(self.files)
            self.files = self.files[:limit]

        if not self.files:
            raise RuntimeError(f"No paired images found for split: {split}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        filename = self.files[index]

        degraded = self._load_image(self.degraded_dir / filename)
        sharp = self._load_image(self.sharp_dir / filename)

        if self.augment:
            rng = self.rng

            if rng.random() < 0.5:
                degraded = torch.flip(degraded, dims=[2])
                sharp = torch.flip(sharp, dims=[2])

            if rng.random() < 0.5:
                degraded = torch.flip(degraded, dims=[1])
                sharp = torch.flip(sharp, dims=[1])

            rotations = rng.randrange(4)
            degraded = torch.rot90(degraded, rotations, dims=[1, 2])
            sharp = torch.rot90(sharp, rotations, dims=[1, 2])

        return degraded, sharp

    @staticmethod
    def _load_image(path: Path) -> torch.Tensor:
        image = Image.open(path).convert("RGB")
        array = np.asarray(image, dtype=np.float32).copy() / 255.0

        tensor = torch.from_numpy(array)
        tensor = tensor.permute(2, 0, 1).contiguous()

        return tensor