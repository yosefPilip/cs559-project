"""Done-when tests for the classical methods (Yosef). Skipped until implemented."""

from __future__ import annotations

import numpy as np

from src.classical.richardson_lucy import richardson_lucy
from src.classical.run_classical import run
from src.classical.wiener import wiener_deconvolve
from src.data.psf import apply_psf, gaussian_psf
from src.eval.evaluate import evaluate
from src.eval.metrics import psnr
from tests.conftest import call_or_skip


def blurred_pair(demo_data=None, sigma=1.8, noise=0.002, size=64):
    """A small star field (sharp point sources on a dark sky), blurred with a known PSF
    plus light noise. Blur clearly hurts it, so a working deconvolution clearly helps."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:size, 0:size]
    sharp = np.full((size, size, 3), 0.02)
    for _ in range(12):
        cy, cx = rng.uniform(8, size - 8, 2)
        star = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 0.6**2))
        sharp += star[..., None] * rng.uniform(0.4, 0.9) * rng.uniform(0.8, 1.0, 3)
    sharp = np.clip(sharp, 0, 1)
    psf = gaussian_psf(sigma)
    blurred = np.clip(apply_psf(sharp, psf) + rng.normal(0, noise, sharp.shape), 0, 1)
    return sharp, blurred, psf


def test_wiener_improves_psnr(demo_data):
    sharp, blurred, psf = blurred_pair(demo_data)
    restored = call_or_skip(wiener_deconvolve, blurred, psf, 1e-3)
    assert restored.shape == sharp.shape
    assert 0 <= restored.min() and restored.max() <= 1
    assert psnr(restored, sharp) > psnr(blurred, sharp) + 1.0


def test_richardson_lucy_improves_psnr(demo_data):
    sharp, blurred, psf = blurred_pair(demo_data)
    seen = []
    restored = call_or_skip(richardson_lucy, blurred, psf, 20, callback=lambda i, est: seen.append(i))
    assert restored.shape == sharp.shape
    assert len(seen) == 20
    assert psnr(restored, sharp) > psnr(blurred, sharp) + 1.0


def test_run_classical_end_to_end(tmp_path, demo_data):
    name = call_or_skip(run, "wiener", "test", 0.01, 30, 1.0, None, demo_data, tmp_path)
    rows = evaluate(name, "test", demo_data, tmp_path)
    assert rows
