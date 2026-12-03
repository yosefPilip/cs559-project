"""Tests for the shared pipeline: PSFs, data generation, metrics, evaluation, figures."""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.ndimage import gaussian_filter

from src.common.io import iter_split, load_manifest
from src.data.backfill_manifest import backfill
from src.data.prepare_data import BLUR_SIGMAS
from src.data.psf import apply_psf, gaussian_psf, make_psf, moffat_psf
from src.eval.evaluate import evaluate, summarize
from src.eval.make_figures import grid, table
from src.eval.metrics import psnr, ssim
from tests.conftest import make_demo_data


def test_gaussian_psf_matches_pipeline_blur():
    rng = np.random.default_rng(0)
    image = rng.random((40, 40, 3))
    for sigma in BLUR_SIGMAS:
        expected = gaussian_filter(image, sigma=(sigma, sigma, 0))
        np.testing.assert_allclose(apply_psf(image, gaussian_psf(sigma)), expected, atol=1e-10)


def test_psfs_are_normalized_and_centered():
    for psf in (gaussian_psf(1.2), moffat_psf(1.2), make_psf("moffat", 2.0, beta=3.0)):
        assert math.isclose(psf.sum(), 1.0, rel_tol=1e-9)
        assert psf.shape[0] % 2 == 1 and psf.shape[0] == psf.shape[1]
        center = psf.shape[0] // 2
        assert psf[center, center] == psf.max()


def test_metrics_perfect_and_worse():
    rng = np.random.default_rng(0)
    target = rng.random((32, 32, 3)).astype(np.float32)
    noisy = np.clip(target + rng.normal(0, 0.1, target.shape), 0, 1).astype(np.float32)
    assert psnr(target, target) == float("inf")
    assert math.isclose(ssim(target, target), 1.0)
    assert 10 < psnr(noisy, target) < 30
    assert ssim(noisy, target) < 1.0


def test_manifest_records_true_psf(demo_data):
    manifest = load_manifest(demo_data)
    assert set(manifest["splits"]) == {"train", "val", "test"}
    for entries in manifest["splits"].values():
        for entry in entries:
            assert entry["psf_type"] == "gaussian"
            assert entry["psf_sigma"] in BLUR_SIGMAS


def test_backfill_recovers_psf_for_old_data(tmp_path, demo_data):
    data = make_demo_data(tmp_path / "processed")
    path = data / "manifest.json"
    original = json.loads(path.read_text())
    stripped = json.loads(path.read_text())
    for entries in stripped["splits"].values():
        for entry in entries:
            for key in ("psf_type", "psf_sigma", "exposure", "read_noise"):
                del entry[key]
    path.write_text(json.dumps(stripped))
    assert backfill(data)["splits"] == original["splits"]


def test_evaluate_identity_and_figures(tmp_path, demo_data):
    rows = evaluate("identity", "test", demo_data, tmp_path)
    assert len(rows) == len(list(iter_split("test", demo_data)))
    assert all(math.isfinite(r["psnr"]) and 0 < r["ssim"] <= 1 for r in rows)
    summary = summarize(tmp_path)
    assert summary[0]["method"] == "identity"
    assert "identity" in table(tmp_path)
    assert grid("test", None, 2, demo_data, tmp_path, tmp_path / "grid.png").exists()
