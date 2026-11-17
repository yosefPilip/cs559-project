"""Shared file I/O: the data/results contract every script follows.

Data (made by src/data/prepare_data.py, gitignored):
    data/processed/manifest.json
    data/processed/<split>/{sharp,degraded}/NNNNN.png
Results (made by each method):
    results/<method>/<split>/NNNNN.png     same filenames as the data

Every image in memory is a float32 H x W x 3 array with values in [0, 1].
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


def load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_image(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8)).save(path)


def load_manifest(data_dir: Path = DATA_DIR) -> dict:
    path = Path(data_dir) / "manifest.json"
    if not path.exists():
        raise SystemExit(f"No manifest at {path}. Unzip the shared data or run src/data/prepare_data.py first.")
    return json.loads(path.read_text())


def split_entries(split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    """Manifest entries for one split: {"file", "source", "psf_type", "psf_sigma", ...}."""
    manifest = load_manifest(data_dir)
    if split not in manifest["splits"]:
        raise SystemExit(f"Split {split!r} not in manifest. Available: {sorted(manifest['splits'])}")
    entries = manifest["splits"][split]
    if entries and "psf_sigma" not in entries[0]:
        raise SystemExit(
            "manifest.json has no PSF parameters (old data version). Run:\n"
            f"    python -m src.data.backfill_manifest --data-dir {data_dir}"
        )
    return entries


def iter_split(split: str, data_dir: Path = DATA_DIR) -> Iterator[tuple[dict, np.ndarray, np.ndarray]]:
    """Yield (manifest entry, degraded image, sharp image) for every image in a split."""
    data_dir = Path(data_dir)
    for entry in split_entries(split, data_dir):
        degraded = load_image(data_dir / split / "degraded" / entry["file"])
        sharp = load_image(data_dir / split / "sharp" / entry["file"])
        yield entry, degraded, sharp


def result_path(method: str, split: str, file: str, results_dir: Path = RESULTS_DIR) -> Path:
    return Path(results_dir) / method / split / file
