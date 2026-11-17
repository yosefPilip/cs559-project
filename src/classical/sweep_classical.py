"""Hyperparameter sweeps for the classical methods, on the VALIDATION split only. OWNER: Yosef

Produces the "performance vs. hyperparameter" results the guide asks for:

    python -m src.classical.sweep_classical wiener-k        -> results/sweeps/wiener_k.csv       (k, psnr, ssim)
    python -m src.classical.sweep_classical rl-iterations   -> results/sweeps/rl_iterations.csv  (iteration, psnr, ssim)
    python -m src.classical.sweep_classical psf-mismatch    -> results/sweeps/psf_mismatch.csv   (psf_scale, method, psnr, ssim)

Plot any of them with:
    python -m src.eval.make_figures sweep --csv results/sweeps/wiener_k.csv --x k --logx

Pick the best k / iteration count from these CSVs, then run run_classical.py ONCE on test.
Never tune on test.

TODO (Yosef):
  wiener-k:      for k in np.logspace(-4, 0, 13): mean PSNR/SSIM over val (iter_split("val")).
  rl-iterations: one RL run per image up to 100 iterations; use the callback to record PSNR
                 and SSIM at each iteration; average over images per iteration.
  psf-mismatch:  for psf_scale in [0.5, 0.8, 1.0, 1.2, 1.5]: both methods at their best setting.
  Write each result with csv.DictWriter to results/sweeps/<name>.csv.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("sweep_classical: Yosef")


if __name__ == "__main__":
    main()
