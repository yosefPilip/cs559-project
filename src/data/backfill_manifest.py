"""Add the missing per-image PSF/noise parameters to an existing manifest.json.

The first version of prepare_data.py (the shared cs559-processed-100.zip) did not record
which blur sigma each image got. Because the pipeline is seeded, we can replay the exact
same random draws on the saved sharp images and recover every parameter. Each replayed
degraded image is checked byte-for-byte against the saved one, so a wrong result is
impossible to miss.

    python -m src.data.backfill_manifest --data-dir data/processed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.prepare_data import degrade, read_image

SPLIT_ORDER = ["train", "val", "test"]  # same order prepare_data.py generated them in


def backfill(data_dir: Path) -> dict:
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rng = np.random.default_rng(manifest["seed"])
    mismatched = []
    for split in SPLIT_ORDER:
        for entry in manifest["splits"].get(split, []):
            sharp = read_image(data_dir / split / "sharp" / entry["file"])
            degraded, params = degrade(sharp, rng)
            saved = np.asarray(read_image(data_dir / split / "degraded" / entry["file"]))
            replayed = (np.clip(degraded, 0, 1) * 255).astype(np.uint8)
            if not np.array_equal(replayed, (saved * 255).round().astype(np.uint8)):
                mismatched.append(f"{split}/{entry['file']}")
            entry.update(params)
    if mismatched:
        raise SystemExit(
            f"Replay did not reproduce {len(mismatched)} degraded images (first: {mismatched[0]}). "
            "The data was made with different settings; ask Zermatox to regenerate instead."
        )
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    manifest = backfill(args.data_dir)
    counts = {split: len(items) for split, items in manifest["splits"].items()}
    print(f"Verified and backfilled PSF parameters for {counts} in {args.data_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
