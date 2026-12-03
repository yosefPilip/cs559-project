"""Done-when tests for the deep-learning pieces (UNet: Seth, PairedDataset: Zermatox)."""

from __future__ import annotations

import itertools

import pytest

torch = pytest.importorskip("torch")

from src.deep.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from src.deep.dataset import PairedDataset  # noqa: E402
from src.deep.unet import UNet  # noqa: E402
from tests.conftest import call_or_skip  # noqa: E402


@pytest.mark.parametrize("skip,residual", list(itertools.product([True, False], repeat=2)))
def test_unet_output_shape(skip, residual):
    model = call_or_skip(UNet, base_width=8, depth=3, skip_connections=skip, residual=residual)
    x = torch.rand(2, 3, 64, 64)
    assert model(x).shape == x.shape


def test_checkpoint_round_trip(tmp_path):
    kwargs = dict(base_width=8, depth=3, skip_connections=False, residual=True)
    model = call_or_skip(UNet, **kwargs)
    path = save_checkpoint(model, kwargs, "test_run", epoch=1, val_loss=0.1, path=tmp_path / "c.pt")
    loaded, ckpt = load_checkpoint(path)
    x = torch.rand(1, 3, 64, 64)
    model.eval()
    assert torch.allclose(model(x), loaded(x))
    assert ckpt["model_kwargs"] == kwargs


def test_dataset_shapes(demo_data):
    ds = call_or_skip(PairedDataset, "train", demo_data, augment=True)
    degraded, sharp = ds[0]
    assert degraded.shape == sharp.shape == (3, 64, 64)
    assert degraded.dtype == torch.float32
    assert 0 <= float(degraded.min()) and float(degraded.max()) <= 1
    limited = PairedDataset("train", demo_data, limit=3)
    assert len(limited) == 3
