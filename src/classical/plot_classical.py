"""One 3-panel figure summarising the classical hyperparameter sweeps (validation set).

Usage:  python -m src.classical.plot_classical
Reads:  results/sweeps/{wiener_k,rl_iterations,psf_mismatch}.csv
Writes: results/figures/classical_sweeps.png
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.io import RESULTS_DIR


def _read(name):
    with open(RESULTS_DIR / "sweeps" / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def main():
    wk, rl, mm = _read("wiener_k"), _read("rl_iterations"), _read("psf_mismatch")
    identity = None
    summary = RESULTS_DIR / "metrics_summary.csv"
    if summary.exists():
        with open(summary) as f:
            for r in csv.DictReader(f):
                if r["method"] == "identity" and r["split"] == "val":
                    identity = float(r["psnr_mean"])

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))

    ax = axes[0]
    ax.semilogx([float(r["k"]) for r in wk], [float(r["psnr"]) for r in wk], "o-", color="C0")
    ax.set(xlabel="Wiener $K$", ylabel="val PSNR (dB)", title="(a) Wiener regularisation")

    ax = axes[1]
    ax.plot([int(r["iteration"]) for r in rl], [float(r["psnr"]) for r in rl], "-", color="C1")
    ax.set(xlabel="RL iterations $T$", title="(b) Richardson-Lucy iterations")

    ax = axes[2]
    for method, color, label in [("wiener", "C0", "Wiener"), ("rl", "C1", "RL")]:
        pts = [(float(r["psf_scale"]), float(r["psnr"])) for r in mm if r["method"] == method]
        ax.plot(*zip(*pts), "o-", color=color, label=label)
    ax.axvline(1.0, color="gray", lw=0.8, ls=":")
    ax.set(xlabel="assumed PSF width / true width", title="(c) PSF mismatch")
    ax.legend(fontsize=8)

    for ax in axes:
        if identity is not None:
            ax.axhline(identity, color="gray", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
    if identity is not None:
        axes[0].text(1.5e-4, identity + 0.3, "no restoration", fontsize=7, color="gray")

    fig.tight_layout()
    out = RESULTS_DIR / "figures" / "classical_sweeps.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
