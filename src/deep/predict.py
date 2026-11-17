"""Run a trained U-Net on a split and save outputs to results/<name>/<split>/. OWNER: Zermatox

    python -m src.deep.predict --checkpoint checkpoints/unet_base.pt --split test --name unet
    python -m src.eval.evaluate --method unet --split test

Done when: running it on any checkpoint fills results/<name>/<split>/ with one PNG per
image, using the same filenames as data/processed/<split>/degraded/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common.io import DATA_DIR, RESULTS_DIR


def main() -> None:
    p = argparse.ArgumentParser(description="Save U-Net outputs for a split.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--name", help="results folder name (default: the checkpoint's run name)")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args()
    # TODO (Zermatox):
    #   model, ckpt = src.deep.checkpoint.load_checkpoint(args.checkpoint)
    #   for entry, degraded, _ in src.common.io.iter_split(args.split, args.data_dir):
    #       with torch.no_grad(): out = model(tensor of degraded with a batch dim)
    #       save_image(out as H x W x 3 numpy, result_path(name, args.split, entry["file"], args.results_dir))
    raise NotImplementedError("predict.py: Zermatox")


if __name__ == "__main__":
    main()
