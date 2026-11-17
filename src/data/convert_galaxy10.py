"""Convert selected images from Galaxy10_DECals.h5 into PNG files.

Install h5py if needed, then run for a small first sample:
python -m src.data.convert_galaxy10 --h5 Galaxy10_DECals.h5 --output-dir data/raw --count 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=559)
    args = parser.parse_args()

    try:
        import h5py
    except ImportError as error:
        raise SystemExit("Install h5py first: pip install h5py") from error

    with h5py.File(args.h5, "r") as file:
        total = len(file["images"])
        count = min(args.count, total)
        rng = np.random.default_rng(args.seed)
        indices = np.sort(rng.choice(total, size=count, replace=False))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for output_index, source_index in enumerate(indices):
            image = np.asarray(file["images"][source_index])
            Image.fromarray(image.astype(np.uint8), mode="RGB").save(
                args.output_dir / f"galaxy10_{output_index:05d}.png"
            )
    print(f"Converted {count} images to {args.output_dir}")


if __name__ == "__main__":
    main()
