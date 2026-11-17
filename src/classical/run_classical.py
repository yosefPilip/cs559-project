"""Run a classical method on a whole split and save the outputs to results/<name>/<split>/.

    python -m src.classical.run_classical --method wiener --k 0.01      --split val
    python -m src.classical.run_classical --method rl     --iterations 30 --split test
    # RQ3, wrong PSF: deconvolve with a sigma 50% too large
    python -m src.classical.run_classical --method wiener --k 0.01 --psf-scale 1.5 --split test

Each image is deconvolved with its own true PSF, read from manifest.json. That is the
classical methods' best case: the U-Net never gets the PSF.
Then score it:  python -m src.eval.evaluate --method <printed name> --split <split>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.classical.richardson_lucy import richardson_lucy
from src.classical.wiener import wiener_deconvolve
from src.common.io import DATA_DIR, RESULTS_DIR, iter_split, result_path, save_image
from src.data.psf import make_psf


def run(method: str, split: str, k: float, iterations: int, psf_scale: float, name: str | None,
        data_dir: Path = DATA_DIR, results_dir: Path = RESULTS_DIR) -> str:
    if name is None:
        name = method if method == "wiener" else "rl"
        if psf_scale != 1.0:
            name += f"_psfx{psf_scale:g}"
    count = 0
    for entry, degraded, _sharp in iter_split(split, data_dir):
        psf = make_psf(entry["psf_type"], entry["psf_sigma"] * psf_scale)
        if method == "wiener":
            restored = wiener_deconvolve(degraded, psf, k)
        else:
            restored = richardson_lucy(degraded, psf, iterations)
        save_image(restored, result_path(name, split, entry["file"], results_dir))
        count += 1
    print(f"Saved {count} images to {Path(results_dir) / name / split}")
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wiener or Richardson-Lucy on a split.")
    parser.add_argument("--method", choices=["wiener", "rl"], required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--k", type=float, default=0.01, help="Wiener noise constant")
    parser.add_argument("--iterations", type=int, default=30, help="Richardson-Lucy iterations")
    parser.add_argument("--psf-scale", type=float, default=1.0, help="multiply the true sigma (PSF-mismatch test)")
    parser.add_argument("--name", help="output folder name under results/ (default: method name)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    run(args.method, args.split, args.k, args.iterations, args.psf_scale, args.name, args.data_dir, args.results_dir)


if __name__ == "__main__":
    main()
