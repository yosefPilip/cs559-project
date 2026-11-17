"""Checkpoint format shared by train.py (Seth) and predict.py (Zermatox).

A checkpoint is a dict saved with torch.save:
    {"model_state": model.state_dict(), "model_kwargs": {...UNet(**kwargs) args...},
     "run_name": str, "epoch": int, "val_loss": float}
Because the constructor arguments travel with the weights, predict.py can rebuild any
ablation variant (no skips, other width, ...) without knowing how it was trained.
"""

from __future__ import annotations

from pathlib import Path

import torch

CHECKPOINT_DIR = Path("checkpoints")  # gitignored


def save_checkpoint(model: torch.nn.Module, model_kwargs: dict, run_name: str, epoch: int, val_loss: float,
                    path: Path | None = None) -> Path:
    path = Path(path or CHECKPOINT_DIR / f"{run_name}.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "model_kwargs": model_kwargs,
                "run_name": run_name, "epoch": epoch, "val_loss": val_loss}, path)
    return path


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    from src.deep.unet import UNet

    ckpt = torch.load(path, map_location=device)
    model = UNet(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
