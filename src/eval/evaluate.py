"""Score any method's outputs against the sharp targets.

    python -m src.eval.evaluate --method identity --split test     # the "do nothing" floor
    python -m src.eval.evaluate --method wiener   --split test     # reads results/wiener/test/*.png

Writes one CSV per (method, split) to results/metrics/<method>__<split>.csv (one row per
image), then rebuilds results/metrics_summary.csv from all of them. Separate files per
method mean two people never edit the same CSV, so there are no merge conflicts.

`identity` is built in: it scores the degraded input itself, the floor every method must beat.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.common.io import DATA_DIR, RESULTS_DIR, iter_split, load_image, result_path
from src.eval.metrics import psnr, ssim

SUMMARY_FIELDS = ["method", "split", "n", "psnr_mean", "psnr_std", "ssim_mean", "ssim_std"]


def evaluate(method: str, split: str, data_dir: Path = DATA_DIR, results_dir: Path = RESULTS_DIR) -> list[dict]:
    rows, missing = [], []
    for entry, degraded, sharp in iter_split(split, data_dir):
        if method == "identity":
            pred = degraded
        else:
            path = result_path(method, split, entry["file"], results_dir)
            if not path.exists():
                missing.append(path)
                continue
            pred = load_image(path)
        rows.append({
            "file": entry["file"],
            "psf_type": entry["psf_type"],
            "psf_sigma": entry["psf_sigma"],
            "psnr": round(psnr(pred, sharp), 4),
            "ssim": round(ssim(pred, sharp), 4),
        })
    if missing:
        raise SystemExit(f"{len(missing)} outputs missing for {method}/{split}, e.g. {missing[0]}")
    out = Path(results_dir) / "metrics" / f"{method}__{split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(results_dir: Path = RESULTS_DIR) -> list[dict]:
    """Rebuild results/metrics_summary.csv (mean and std per method and split)."""
    summary = []
    for path in sorted((Path(results_dir) / "metrics").glob("*__*.csv")):
        method, split = path.stem.split("__", 1)
        with path.open() as f:
            rows = list(csv.DictReader(f))
        p = np.array([float(r["psnr"]) for r in rows])
        s = np.array([float(r["ssim"]) for r in rows])
        summary.append({
            "method": method, "split": split, "n": len(rows),
            "psnr_mean": round(p.mean(), 3), "psnr_std": round(p.std(), 3),
            "ssim_mean": round(s.mean(), 4), "ssim_std": round(s.std(), 4),
        })
    with (Path(results_dir) / "metrics_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a method's outputs with PSNR and SSIM.")
    parser.add_argument("--method", required=True, help="folder name under results/, or 'identity'")
    parser.add_argument("--split", default="val", help="train / val / test / test_levels / test_ood")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    rows = evaluate(args.method, args.split, args.data_dir, args.results_dir)
    p = np.array([r["psnr"] for r in rows])
    s = np.array([r["ssim"] for r in rows])
    print(f"{args.method} on {args.split} ({len(rows)} images): "
          f"PSNR {p.mean():.2f} ± {p.std():.2f} dB, SSIM {s.mean():.4f} ± {s.std():.4f}")
    summarize(args.results_dir)


if __name__ == "__main__":
    main()
