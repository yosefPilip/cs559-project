"""Run a trained U-Net on a data split and save reconstructed images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.common.io import DATA_DIR, RESULTS_DIR
from src.deep.checkpoint import load_checkpoint


def image_to_tensor(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32).copy() / 255.0

    tensor = torch.from_numpy(array)
    return tensor.permute(2, 0, 1).contiguous()


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)

    if tensor.ndim == 4:
        tensor = tensor[0]

    array = tensor.permute(1, 2, 0).numpy()
    array = (array * 255.0 + 0.5).astype(np.uint8)

    return Image.fromarray(array, mode="RGB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Save U-Net outputs for a data split."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--name", default=None)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, checkpoint = load_checkpoint(
        args.checkpoint,
        device=device,
    )
    model.to(device)
    model.eval()

    run_name = args.name or checkpoint.get(
        "run_name",
        args.checkpoint.stem,
    )

    input_dir = args.data_dir / args.split / "degraded"
    output_dir = args.results_dir / run_name / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(input_dir.glob("*.png"))

    if not image_paths:
        raise RuntimeError(f"No PNG images found in {input_dir}")

    with torch.no_grad():
        for image_path in image_paths:
            image = image_to_tensor(image_path)
            image = image.unsqueeze(0).to(device)

            prediction = model(image)
            output_path = output_dir / image_path.name

            tensor_to_image(prediction).save(output_path)

            print(f"Saved {output_path}")


if __name__ == "__main__":
    main()