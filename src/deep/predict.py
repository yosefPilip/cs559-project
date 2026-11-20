"""Run a trained U-Net on a split and save outputs to results/<name>/<split>/.

    python -m src.deep.predict --checkpoint checkpoints/unet_base.pt --split test --name unet
    python -m src.eval.evaluate --method unet --split test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.common.io import DATA_DIR, RESULTS_DIR, iter_split, result_path, save_image
from src.deep.checkpoint import load_checkpoint


@torch.no_grad()
def predict(checkpoint: Path, split: str, name: str | None, data_dir: Path = DATA_DIR,
            results_dir: Path = RESULTS_DIR, device: str = "cpu") -> str:
    model, ckpt = load_checkpoint(checkpoint, device)
    name = name or ckpt["run_name"]
    count = 0
    for entry, degraded, _ in iter_split(split, data_dir):
        x = torch.from_numpy(degraded).permute(2, 0, 1).unsqueeze(0).to(device)  # H,W,C -> 1,C,H,W
        out = model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        save_image(out, result_path(name, split, entry["file"], results_dir))
        count += 1
    print(f"Saved {count} images to {Path(results_dir) / name / split} "
          f"(checkpoint epoch {ckpt['epoch']}, val loss {ckpt['val_loss']:.5f})")
    return name


def main() -> None:
    p = argparse.ArgumentParser(description="Save U-Net outputs for a split.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--name", help="results folder name (default: the checkpoint's run name)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args()
    predict(args.checkpoint, args.split, args.name, args.data_dir, args.results_dir, args.device)


if __name__ == "__main__":
    main()
