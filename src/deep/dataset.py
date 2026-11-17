"""PyTorch dataset of (degraded, sharp) pairs. OWNER: Zermatox

    ds = PairedDataset("train", augment=True)
    degraded, sharp = ds[0]        # two float32 tensors, shape (3, 128, 128), values in [0, 1]

Done when: tests/test_deep.py::test_dataset_shapes passes.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.common.io import DATA_DIR


class PairedDataset(Dataset):
    def __init__(self, split: str, data_dir: Path = DATA_DIR, augment: bool = False,
                 limit: int | None = None, seed: int = 559) -> None:
        """
        split:   "train" / "val" / "test" / ...
        augment: random horizontal/vertical flips and 90-degree rotations, applied
                 identically to the degraded and sharp image. Use ONLY for train.
                 Galaxies have no preferred orientation, so these are free extra data.
        limit:   use only the first `limit` training images (training-set-size ablation:
                 100 / 500 / 1400). Pick them with `seed` so every run uses the same subset.

        TODO (Zermatox):
          - list files with src.common.io.split_entries(split, data_dir); apply `limit`
          - preload all images with src.common.io.load_image (the dataset is small)
          - __getitem__: to tensor (H,W,C -> C,H,W); if augment, torch.flip / torch.rot90 on both
        """
        raise NotImplementedError("PairedDataset: Zermatox")

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError
