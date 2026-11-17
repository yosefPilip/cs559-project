"""Create paired sharp/degraded astronomy image patches.

This is intentionally a small, dependency-light first version for the CS559
project. It accepts ordinary image files so teammates can use it immediately.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def make_demo_images(folder: Path, count: int, size: int, seed: int) -> None:
    """Make clearly labeled synthetic star-field smoke-test images.

    These are only for testing the pipeline. They are not the project dataset.
    """
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size]
    for index in range(count):
        image = np.zeros((size, size, 3), dtype=np.float32)
        # Low background glow.
        image += rng.uniform(0.01, 0.04, size=(1, 1, 3))
        for _ in range(18):
            cx, cy = rng.uniform(0, size, 2)
            sigma = rng.uniform(0.7, 3.0)
            brightness = rng.uniform(0.3, 1.0)
            star = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
            color = rng.uniform(0.75, 1.0, size=3)
            image += star[..., None] * brightness * color
        # Add one extended, galaxy-like elliptical source.
        cx, cy = rng.uniform(size * 0.3, size * 0.7, 2)
        angle = rng.uniform(0, np.pi)
        xr = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
        yr = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
        galaxy = np.exp(-(xr**2 / 2_000 + yr**2 / 250))
        image += galaxy[..., None] * rng.uniform(0.2, 0.7, size=3)
        image = np.clip(image / max(image.max(), 1e-6), 0, 1)
        Image.fromarray((image * 255).astype(np.uint8)).save(folder / f"demo_{index:04d}.png")


def read_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.float32) / 255.0


def center_crop(image: np.ndarray, patch_size: int) -> np.ndarray:
    height, width = image.shape[:2]
    if height < patch_size or width < patch_size:
        scale = max(patch_size / height, patch_size / width)
        resized = Image.fromarray((image * 255).astype(np.uint8)).resize(
            (round(width * scale), round(height * scale)), Image.Resampling.BICUBIC
        )
        image = np.asarray(resized, dtype=np.float32) / 255.0
        height, width = image.shape[:2]
    top = (height - patch_size) // 2
    left = (width - patch_size) // 2
    return image[top : top + patch_size, left : left + patch_size]


BLUR_SIGMAS = [0.8, 1.2, 1.8]  # Gaussian PSF sigma in pixels, one picked per image
EXPOSURE = 80.0               # Poisson scale: higher = less shot noise
READ_NOISE = 0.015            # std of additive Gaussian noise


def degrade(image: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Blur + noise one image. Returns (degraded image, parameters used).

    The parameters go into manifest.json so the classical methods know the true PSF.
    Do not change the order of the rng calls: regenerating with the same seed must give
    byte-identical images to the data everyone already has.
    """
    sigma = float(rng.choice(BLUR_SIGMAS))
    blurred = gaussian_filter(image, sigma=(sigma, sigma, 0))
    # Poisson noise models photon-counting noise after a simple exposure scale.
    noisy = rng.poisson(np.clip(blurred, 0, 1) * EXPOSURE) / EXPOSURE
    noisy += rng.normal(0, READ_NOISE, size=noisy.shape)
    params = {
        "psf_type": "gaussian",
        "psf_sigma": sigma,
        "exposure": EXPOSURE,
        "read_noise": READ_NOISE,
    }
    return np.clip(noisy, 0, 1).astype(np.float32), params


def save_image(array: np.ndarray, path: Path) -> None:
    Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8)).save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=559)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        demo_dir = args.output_dir.parent / "raw_demo"
        make_demo_images(demo_dir, args.max_images, max(args.patch_size, 256), args.seed)
        input_dir = demo_dir
    else:
        input_dir = args.input_dir

    paths = sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise SystemExit(f"No supported images found in {input_dir}. Add images or use --demo.")
    paths = paths[: args.max_images]

    rng = np.random.default_rng(args.seed)
    shuffled = list(paths)
    random.Random(args.seed).shuffle(shuffled)
    n = len(shuffled)
    train_end = max(1, round(n * 0.70))
    val_end = min(n - 1, train_end + max(1, round(n * 0.15)))
    split_paths = {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }

    manifest = {
        "seed": args.seed,
        "patch_size": args.patch_size,
        "degradation": (
            f"Gaussian blur sigma in {set(BLUR_SIGMAS)} + Poisson noise (exposure {EXPOSURE}) "
            f"+ Gaussian noise std {READ_NOISE}"
        ),
        "splits": {},
    }
    for split, split_items in split_paths.items():
        sharp_dir = args.output_dir / split / "sharp"
        degraded_dir = args.output_dir / split / "degraded"
        sharp_dir.mkdir(parents=True, exist_ok=True)
        degraded_dir.mkdir(parents=True, exist_ok=True)
        manifest["splits"][split] = []
        for index, path in enumerate(split_items):
            sharp = center_crop(read_image(path), args.patch_size)
            degraded, params = degrade(sharp, rng)
            name = f"{index:05d}.png"
            save_image(sharp, sharp_dir / name)
            save_image(degraded, degraded_dir / name)
            manifest["splits"][split].append({"source": path.as_posix(), "file": name, **params})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {sum(len(v) for v in split_paths.values())} paired examples to {args.output_dir}")
    print("Split sizes:", {key: len(value) for key, value in split_paths.items()})


if __name__ == "__main__":
    main()
