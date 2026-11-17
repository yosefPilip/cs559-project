"""Train the U-Net. OWNER: Seth

    python -m src.deep.train --run-name unet_base --epochs 100
    # ablations (each is one flag away from the base run):
    python -m src.deep.train --run-name abl_no_skip     --no-skip
    python -m src.deep.train --run-name abl_no_residual --no-residual
    python -m src.deep.train --run-name abl_l2          --loss l2
    python -m src.deep.train --run-name abl_no_aug      --no-augment
    python -m src.deep.train --run-name abl_n100        --train-limit 100
    # sensitivity
    python -m src.deep.train --run-name lr_3e-4 --lr 3e-4
    python -m src.deep.train --run-name width_16 --width 16

Outputs (this is the contract, other scripts read these):
    checkpoints/<run-name>.pt         best-on-validation weights, via src.deep.checkpoint.save_checkpoint
    results/logs/<run-name>.csv       one row per epoch: epoch, train_loss, val_loss, val_psnr
Then:
    python -m src.deep.predict --checkpoint checkpoints/unet_base.pt --split test --name unet
    python -m src.eval.make_figures loss --log results/logs/unet_base.csv

Defaults: Adam lr 1e-3 with cosine decay, batch 16, L1 loss, flips/rot90 augmentation.
No GPU? Colab (free T4) works: clone the repo, upload the data zip, run the same command.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common.io import DATA_DIR


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the restoration U-Net.")
    p.add_argument("--run-name", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--width", type=int, default=32, help="UNet base_width")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--no-skip", action="store_true", help="ablation: remove skip connections")
    p.add_argument("--no-residual", action="store_true", help="ablation: predict the image directly")
    p.add_argument("--loss", choices=["l1", "l2"], default="l1")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--train-limit", type=int, default=None, help="use only N training images")
    p.add_argument("--seed", type=int, default=559)
    p.add_argument("--device", default="cuda_if_available")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # TODO (Seth):
    #  1. torch.manual_seed(args.seed); pick device.
    #  2. train = PairedDataset("train", args.data_dir, augment=not args.no_augment, limit=args.train_limit)
    #     val   = PairedDataset("val", args.data_dir); wrap both in DataLoaders.
    #     (Until Zermatox's PairedDataset lands, a 10-line temporary Dataset over
    #      src.common.io.iter_split is fine.)
    #  3. model_kwargs = dict(base_width=args.width, depth=args.depth,
    #                         skip_connections=not args.no_skip, residual=not args.no_residual)
    #     model = UNet(**model_kwargs); Adam + CosineAnnealingLR; L1Loss or MSELoss.
    #  4. Each epoch: train loss (mean over batches), val loss + val PSNR (src.eval.metrics.psnr);
    #     append the row to results/logs/<run-name>.csv right away (so a crash keeps the curve).
    #  5. If val loss improved: save_checkpoint(model, model_kwargs, args.run_name, epoch, val_loss).
    raise NotImplementedError("train.py: Seth")


if __name__ == "__main__":
    main()
