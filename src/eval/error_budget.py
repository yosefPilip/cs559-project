"""Split each degradation level's error into a blur part and a noise part,
and list every method's PSNR at that level next to it.

For every image we know the sharp target x, the PSF h, and the degraded y. Then
    blur-only  = PSNR(x, h*x)     what the input would score if all noise were removed
    noise-only = PSNR(h*x, y)     how much the added noise alone costs
    input      = PSNR(x, y)       the identity baseline (both together)
Whichever of the first two is lower is the bigger source of error.

Method columns (<method>_psnr) are read from results/metrics/<method>__<split>.csv, so run
src.eval.evaluate first. Methods without a CSV are skipped. Rerun after adding a method.

Usage:  python -m src.eval.error_budget [--splits ...] [--methods wiener rl unet]
Writes: results/sweeps/error_budget.csv
"""
import argparse
import csv
from collections import defaultdict

import numpy as np

from src.common.io import DATA_DIR, RESULTS_DIR, iter_split
from src.data.psf import apply_psf, make_psf
from src.eval.metrics import psnr


def _method_means(method, split, results_dir):
    """Mean PSNR per (psf_type, psf_sigma) for one method on one split, or None."""
    path = results_dir / "metrics" / f"{method}__{split}.csv"
    if not path.exists():
        return None
    groups = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            groups[(r["psf_type"], float(r["psf_sigma"]))].append(float(r["psnr"]))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def error_budget(splits, methods, data_dir=DATA_DIR, results_dir=RESULTS_DIR):
    groups = defaultdict(list)
    for split in splits:
        for entry, degraded, sharp in iter_split(split, data_dir):
            blurred = apply_psf(sharp, make_psf(entry["psf_type"], entry["psf_sigma"]))
            key = (split, entry["psf_type"], float(entry["psf_sigma"]))
            groups[key].append((psnr(sharp, blurred), psnr(blurred, degraded), psnr(sharp, degraded)))

    rows, columns = [], ["split", "psf_type", "psf_sigma", "n",
                         "blur_only_psnr", "noise_only_psnr", "input_psnr"]
    for (split, psf_type, sigma), vals in sorted(groups.items()):
        blur, noise, both = (float(v) for v in np.mean(vals, axis=0))
        row = {"split": split, "psf_type": psf_type, "psf_sigma": sigma, "n": len(vals),
               "blur_only_psnr": round(blur, 2), "noise_only_psnr": round(noise, 2),
               "input_psnr": round(both, 2)}
        for method in methods:
            means = _method_means(method, split, results_dir)
            if means is not None and (psf_type, sigma) in means:
                col = f"{method}_psnr"
                row[col] = round(means[(psf_type, sigma)], 2)
                if col not in columns:
                    columns.append(col)
        rows.append(row)

    out = results_dir / "sweeps" / "error_budget.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(",".join(columns))
    for r in rows:
        print(",".join(str(r.get(c, "")) for c in columns))
    print(f"Saved {out}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["test", "test_levels", "test_ood"])
    parser.add_argument("--methods", nargs="+", default=["wiener", "rl", "unet"])
    args = parser.parse_args()
    error_budget(args.splits, args.methods)
