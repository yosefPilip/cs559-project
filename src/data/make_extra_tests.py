from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.psf import apply_psf, make_psf


def load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_image(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def degrade(
    sharp: np.ndarray,
    rng: np.random.Generator,
    psf_type: str,
    sigma: float,
    exposure: float,
    read_noise: float,
    beta: float = 2.5,
) -> np.ndarray:
    psf = make_psf(psf_type, sigma=sigma, beta=beta)
    blurred = apply_psf(sharp, psf)
    noisy = rng.poisson(np.clip(blurred, 0, 1) * exposure) / exposure
    noisy += rng.normal(0, read_noise, size=noisy.shape)
    return np.clip(noisy, 0, 1).astype(np.float32)


def make_split(
    output_dir: Path,
    split_name: str,
    sharp_entries: list[dict],
    configs: list[dict],
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    entries = []

    for level, config in enumerate(configs):
        for index, source_entry in enumerate(sharp_entries):
            filename = f"level{level}_{index:05d}.png"
            sharp_path = output_dir / "test" / "sharp" / source_entry["file"]

            sharp = load_image(sharp_path)
            degraded = degrade(
                sharp,
                rng,
                psf_type=config["psf_type"],
                sigma=config["sigma"],
                exposure=config["exposure"],
                read_noise=config["read_noise"],
                beta=config.get("beta", 2.5),
            )

            save_image(
                sharp,
                output_dir / split_name / "sharp" / filename,
            )
            save_image(
                degraded,
                output_dir / split_name / "degraded" / filename,
            )

            entries.append(
                {
                    "source": source_entry.get("source", ""),
                    "file": filename,
                    "level": config["name"],
                    "psf_type": config["psf_type"],
                    "psf_sigma": config["sigma"],
                    "exposure": config["exposure"],
                    "read_noise": config["read_noise"],
                    "beta": config.get("beta", 2.5),
                }
            )

    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=559)
    args = parser.parse_args()

    manifest_path = args.data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    test_entries = manifest["splits"]["test"]

    test_levels = [
        {
            "name": "strong",
            "psf_type": "gaussian",
            "sigma": 2.4,
            "exposure": 40.0,
            "read_noise": 0.03,
        },
        {
            "name": "severe",
            "psf_type": "gaussian",
            "sigma": 3.0,
            "exposure": 25.0,
            "read_noise": 0.05,
        },
    ]

    test_ood = [
        {
            "name": "moffat",
            "psf_type": "moffat",
            "sigma": 1.8,
            "exposure": 40.0,
            "read_noise": 0.03,
            "beta": 2.5,
        }
    ]

    manifest["splits"]["test_levels"] = make_split(
        args.data_dir,
        "test_levels",
        test_entries,
        test_levels,
        args.seed + 1,
    )

    manifest["splits"]["test_ood"] = make_split(
        args.data_dir,
        "test_ood",
        test_entries,
        test_ood,
        args.seed + 2,
    )

    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("Created test_levels:", len(manifest["splits"]["test_levels"]))
    print("Created test_ood:", len(manifest["splits"]["test_ood"]))


if __name__ == "__main__":
    main()