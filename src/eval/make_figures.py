"""Build report figures and tables from saved results (never from live models).

    python -m src.eval.make_figures table                         # markdown results table
    python -m src.eval.make_figures grid  --split test            # input | methods... | sharp
    python -m src.eval.make_figures loss  --log results/logs/unet_base.csv
    python -m src.eval.make_figures sweep --csv results/sweeps/wiener_k.csv --x k --logx

Everything is saved to results/figures/. File formats this script expects:
    results/metrics_summary.csv      written by src/eval/evaluate.py
    results/logs/<run>.csv           columns: epoch, train_loss, val_loss   (deep training)
    results/sweeps/<name>.csv        columns: <param>, psnr, ssim           (any sweep)

TODO (Zermatox): `failures` gallery (worst-N images per method by PSNR, from
results/metrics/<method>__<split>.csv) and per-blur-level curves for test_levels.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.io import DATA_DIR, RESULTS_DIR, load_image, result_path, split_entries  # noqa: E402
from src.eval.metrics import psnr  # noqa: E402

FIG_DIR = RESULTS_DIR / "figures"


def read_csv(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def table(results_dir: Path = RESULTS_DIR) -> str:
    rows = read_csv(results_dir / "metrics_summary.csv")
    lines = ["| Method | Split | N | PSNR (dB) | SSIM |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['split']} | {r['n']} | {float(r['psnr_mean']):.2f} ± {float(r['psnr_std']):.2f} "
                     f"| {float(r['ssim_mean']):.3f} ± {float(r['ssim_std']):.3f} |")
    return "\n".join(lines)


def available_methods(split: str, results_dir: Path) -> list[str]:
    skip = {"figures", "metrics", "logs", "sweeps"}
    if not Path(results_dir).is_dir():
        return []
    return sorted(p.name for p in Path(results_dir).iterdir()
                  if p.is_dir() and p.name not in skip and (p / split).is_dir())


def grid(split: str, methods: list[str] | None, n: int, data_dir: Path, results_dir: Path, out: Path) -> Path:
    methods = methods or available_methods(split, results_dir)
    entries = split_entries(split, data_dir)[:n]
    cols = ["degraded", *methods, "sharp"]
    fig, axes = plt.subplots(len(entries), len(cols), figsize=(2.2 * len(cols), 2.2 * len(entries)), squeeze=False)
    for i, entry in enumerate(entries):
        sharp = load_image(Path(data_dir) / split / "sharp" / entry["file"])
        for j, col in enumerate(cols):
            if col == "sharp":
                img, label = sharp, "sharp (target)"
            elif col == "degraded":
                img = load_image(Path(data_dir) / split / "degraded" / entry["file"])
                label = f"input  {psnr(img, sharp):.1f} dB"
            else:
                img = load_image(result_path(col, split, entry["file"], results_dir))
                label = f"{col}  {psnr(img, sharp):.1f} dB"
            ax = axes[i, j]
            ax.imshow(np.clip(img, 0, 1))
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(label, fontsize=8)
        axes[i, 0].set_ylabel(f"{entry['file']}\nσ={entry['psf_sigma']}", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def loss_curves(log: Path, out: Path) -> Path:
    rows = read_csv(log)
    epochs = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(epochs, [float(r["train_loss"]) for r in rows], label="train")
    ax.plot(epochs, [float(r["val_loss"]) for r in rows], label="validation")
    ax.set_xlabel("epoch"), ax.set_ylabel("loss"), ax.set_title(Path(log).stem), ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def sweep(csv_path: Path, x: str, logx: bool, out: Path) -> Path:
    rows = read_csv(csv_path)
    xs = [float(r[x]) for r in rows]
    fig, ax1 = plt.subplots(figsize=(5, 3.5))
    ax1.plot(xs, [float(r["psnr"]) for r in rows], "o-", color="tab:blue")
    ax1.set_xlabel(x), ax1.set_ylabel("PSNR (dB)", color="tab:blue")
    if logx:
        ax1.set_xscale("log")
    if "ssim" in rows[0]:
        ax2 = ax1.twinx()
        ax2.plot(xs, [float(r["ssim"]) for r in rows], "s--", color="tab:orange")
        ax2.set_ylabel("SSIM", color="tab:orange")
    ax1.set_title(Path(csv_path).stem)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Make report figures from saved results.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("table")
    g = sub.add_parser("grid")
    g.add_argument("--split", default="test")
    g.add_argument("--methods", nargs="*", help="default: every results/<method>/<split> folder")
    g.add_argument("-n", type=int, default=4, help="number of example images (rows)")
    l = sub.add_parser("loss")
    l.add_argument("--log", type=Path, required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--csv", type=Path, required=True)
    s.add_argument("--x", required=True, help="column to put on the x axis")
    s.add_argument("--logx", action="store_true")
    for p in (g, l, s, sub.choices["table"]):
        p.add_argument("--data-dir", type=Path, default=DATA_DIR)
        p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    fig_dir = Path(args.results_dir) / "figures"
    if args.cmd == "table":
        print(table(args.results_dir))
        return
    if args.cmd == "grid":
        out = grid(args.split, args.methods, args.n, args.data_dir, args.results_dir, fig_dir / f"grid_{args.split}.png")
    elif args.cmd == "loss":
        out = loss_curves(args.log, fig_dir / f"loss_{args.log.stem}.png")
    else:
        out = sweep(args.csv, args.x, args.logx, fig_dir / f"sweep_{args.csv.stem}.png")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
