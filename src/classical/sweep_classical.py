"""Hyperparameter sweeps for the classical methods, on the VALIDATION split only. OWNER: Yosef

    python -m src.classical.sweep_classical wiener-k        -> results/sweeps/wiener_k.csv       (k, psnr, ssim)
    python -m src.classical.sweep_classical rl-iterations   -> results/sweeps/rl_iterations.csv  (iteration, psnr, ssim)
    python -m src.classical.sweep_classical psf-mismatch    -> results/sweeps/psf_mismatch.csv   (psf_scale, method, psnr, ssim)

Plot:  python -m src.eval.make_figures sweep --csv results/sweeps/wiener_k.csv --x k --logx

The best K / iteration count is printed. Use it for ONE run on test with run_classical.py.
Never tune on test: if we pick settings by looking at test scores, the test score
stops being an honest estimate.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.classical.richardson_lucy import richardson_lucy
from src.classical.wiener import wiener_deconvolve
from src.common.io import DATA_DIR, RESULTS_DIR, iter_split
from src.data.psf import make_psf
from src.eval.metrics import psnr, ssim


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def sweep_wiener_k(images: list, ks: np.ndarray) -> list[dict]:
    rows = []
    for k in ks:
        scores = [(psnr(r, s), ssim(r, s)) for e, d, s in images
                  for r in [wiener_deconvolve(d, make_psf(e["psf_type"], e["psf_sigma"]), k)]]
        p, q = np.mean(scores, axis=0)
        rows.append({"k": float(k), "psnr": round(p, 4), "ssim": round(q, 4)})
        print(f"  K={k:.0e}  PSNR {p:.2f}  SSIM {q:.4f}")
    return rows


def sweep_rl_iterations(images: list, max_iter: int) -> list[dict]:
    psnrs = np.zeros((len(images), max_iter))
    ssims = np.zeros((len(images), max_iter))
    for n, (e, d, s) in enumerate(images):
        def record(i, est, n=n, s=s):
            psnrs[n, i - 1] = psnr(est, s)
            ssims[n, i - 1] = ssim(est, s)
        richardson_lucy(d, make_psf(e["psf_type"], e["psf_sigma"]), max_iter, callback=record)
    return [{"iteration": i + 1, "psnr": round(psnrs[:, i].mean(), 4), "ssim": round(ssims[:, i].mean(), 4)}
            for i in range(max_iter)]


def sweep_psf_mismatch(images: list, k: float, iterations: int, scales: list[float]) -> list[dict]:
    rows = []
    for scale in scales:
        for method in ("wiener", "rl"):
            scores = []
            for e, d, s in images:
                psf = make_psf(e["psf_type"], e["psf_sigma"] * scale)
                r = wiener_deconvolve(d, psf, k) if method == "wiener" else richardson_lucy(d, psf, iterations)
                scores.append((psnr(r, s), ssim(r, s)))
            p, q = np.mean(scores, axis=0)
            rows.append({"psf_scale": scale, "method": method, "psnr": round(p, 4), "ssim": round(q, 4)})
            print(f"  sigma x{scale}  {method:6s}  PSNR {p:.2f}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Classical hyperparameter sweeps on the validation split.")
    parser.add_argument("sweep", choices=["wiener-k", "rl-iterations", "psf-mismatch"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--k", type=float, default=None, help="Wiener K for psf-mismatch (default: best from wiener_k.csv)")
    parser.add_argument("--iterations", type=int, default=None, help="RL iterations for psf-mismatch (default: best from rl_iterations.csv)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    images = list(iter_split(args.split, args.data_dir))
    out_dir = Path(args.results_dir) / "sweeps"
    print(f"{args.sweep} on {args.split} ({len(images)} images)")

    if args.sweep == "wiener-k":
        rows = sweep_wiener_k(images, np.logspace(-4, 0, 13))
        write_csv(rows, out_dir / "wiener_k.csv")
        best = max(rows, key=lambda r: r["psnr"])
        print(f"Best K = {best['k']:.1e} (PSNR {best['psnr']:.2f})")
    elif args.sweep == "rl-iterations":
        rows = sweep_rl_iterations(images, args.max_iter)
        write_csv(rows, out_dir / "rl_iterations.csv")
        best = max(rows, key=lambda r: r["psnr"])
        print(f"Best iterations = {best['iteration']} (PSNR {best['psnr']:.2f}); "
              f"after {args.max_iter}: PSNR {rows[-1]['psnr']:.2f}")
    else:
        k = args.k or max(_read(out_dir / "wiener_k.csv"), key=lambda r: float(r["psnr"]))["k"]
        it = args.iterations or max(_read(out_dir / "rl_iterations.csv"), key=lambda r: float(r["psnr"]))["iteration"]
        rows = sweep_psf_mismatch(images, float(k), int(it), [0.5, 0.8, 1.0, 1.2, 1.5])
        write_csv(rows, out_dir / "psf_mismatch.csv")


def _read(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found: run the wiener-k and rl-iterations sweeps first, or pass --k/--iterations.")
    with path.open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    main()
