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
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from src.common.io import DATA_DIR, iter_split
from src.deep.unet import UNet
from src.deep.checkpoint import save_checkpoint
from src.eval.metrics import psnr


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


class PairedDataset(Dataset):
    """Dataset containing corresponding degraded and sharp images."""

    def __init__(
        self,
        split: str,
        data_dir: Path,
        augment: bool = False,
        limit: int | None = None,
    ):
        self.samples = list(iter_split(split, data_dir))
        self.augment = augment

        if limit is not None:
            self.samples = self.samples[:limit]

        if not self.samples:
            raise RuntimeError(f"No images found in split: {split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        _, degraded, sharp = self.samples[index]

        # Convert HWC NumPy images into CHW PyTorch tensors.
        degraded = torch.from_numpy(
            np.ascontiguousarray(degraded.transpose(2, 0, 1))
        )
        sharp = torch.from_numpy(
            np.ascontiguousarray(sharp.transpose(2, 0, 1))
        )

        if self.augment:
            # Horizontal flip.
            if random.random() < 0.5:
                degraded = torch.flip(degraded, dims=[2])
                sharp = torch.flip(sharp, dims=[2])

            # Vertical flip.
            if random.random() < 0.5:
                degraded = torch.flip(degraded, dims=[1])
                sharp = torch.flip(sharp, dims=[1])

            # Random 90-degree rotations.
            # Restrict rectangular images to 0 or 180 degrees so that
            # their dimensions remain consistent within a batch.
            if degraded.shape[1] == degraded.shape[2]:
                rotations = random.randint(0, 3)
            else:
                rotations = random.choice([0, 2])

            if rotations:
                degraded = torch.rot90(
                    degraded, rotations, dims=[1, 2]
                )
                sharp = torch.rot90(
                    sharp, rotations, dims=[1, 2]
                )

        return degraded.contiguous(), sharp.contiguous()


def get_device(device_arg: str) -> torch.device:
    """Select the requested computation device."""
    if device_arg == "cuda_if_available":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(device_arg)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return device


def train_epoch(model, loader, optimizer, criterion, device):
    """Run one training epoch and return the mean batch loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for degraded, sharp in loader:
        degraded = degraded.to(device)
        sharp = sharp.to(device)

        optimizer.zero_grad()

        prediction = model(degraded)
        loss = criterion(prediction, sharp)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Calculate validation loss and mean image PSNR."""
    model.eval()

    total_loss = 0.0
    num_batches = 0
    psnr_values = []

    for degraded, sharp in loader:
        degraded = degraded.to(device)
        sharp = sharp.to(device)

        prediction = model(degraded)
        loss = criterion(prediction, sharp)

        total_loss += loss.item()
        num_batches += 1

        # PSNR expects HWC NumPy images rather than BCHW tensors.
        for i in range(prediction.shape[0]):
            pred_image = (
                prediction[i]
                .cpu()
                .permute(1, 2, 0)
                .numpy()
            )
            target_image = (
                sharp[i]
                .cpu()
                .permute(1, 2, 0)
                .numpy()
            )

            psnr_values.append(psnr(pred_image, target_image))

    val_loss = total_loss / num_batches
    val_psnr = float(np.mean(psnr_values))

    return val_loss, val_psnr
    

def main() -> None:
    args = parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if args.train_limit is not None and args.train_limit < 1:
        raise ValueError("--train-limit must be at least 1.")

    # 1. Reproducibility and device selection.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = get_device(args.device)
    print(f"Using device: {device}")

    # 2. Datasets and DataLoaders.
    train_dataset = PairedDataset(
        "train",
        args.data_dir,
        augment=not args.no_augment,
        limit=args.train_limit,
    )

    val_dataset = PairedDataset(
        "val",
        args.data_dir,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")

    # 3. Model, optimizer, scheduler, and loss.
    model_kwargs = dict(
        base_width=args.width,
        depth=args.depth,
        skip_connections=not args.no_skip,
        residual=not args.no_residual,
    )

    model = UNet(**model_kwargs).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    criterion = nn.L1Loss() if args.loss == "l1" else nn.MSELoss()

    # 4. Prepare CSV logging.
    log_dir = Path("results/logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / f"{args.run_name}.csv"

    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_psnr",
    ]

    best_val_loss = float("inf")

    with log_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        csv_file.flush()

        # 5. Training loop.
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
            )

            val_loss, val_psnr = validate(
                model,
                val_loader,
                criterion,
                device,
            )

            # Append and flush immediately so completed epochs survive
            # an interrupted training run.
            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_psnr": val_psnr,
            })
            csv_file.flush()

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Val PSNR: {val_psnr:.3f} dB"
            )

            # Save the model whenever validation loss improves.
            if val_loss < best_val_loss:
                best_val_loss = val_loss

                checkpoint_path = save_checkpoint(
                    model,
                    model_kwargs,
                    args.run_name,
                    epoch,
                    val_loss,
                )

                print(f"  Saved checkpoint: {checkpoint_path}")

            scheduler.step()

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()