"""Point spread functions (PSFs): the blur kernels shared by the whole project.

The data pipeline blurs with these kernels and the classical methods deconvolve with
them, so both sides use exactly the same blur. Every PSF is a 2D float64 array that
sums to 1 and has odd side length with the peak in the center.

    from src.data.psf import make_psf, apply_psf
    psf = make_psf("gaussian", sigma=1.2)
    blurred = apply_psf(image, psf)          # image: H x W x 3 float in [0, 1]
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))  # ~2.3548


def gaussian_psf(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Gaussian PSF identical to the kernel used by scipy.ndimage.gaussian_filter.

    gaussian_filter(image, sigma=(s, s, 0)) == apply_psf(image, gaussian_psf(s)).
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = int(truncate * float(sigma) + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    return np.outer(g, g)


def moffat_psf(sigma: float, beta: float = 2.5, radius: int | None = None) -> np.ndarray:
    """Moffat PSF with the same FWHM as a Gaussian of the given sigma.

    Real telescope PSFs have heavier wings than a Gaussian; Moffat is the standard model.
    We only use it for the out-of-distribution test set, never for training.
    """
    if sigma <= 0 or beta <= 1:
        raise ValueError("need sigma > 0 and beta > 1")
    fwhm = FWHM_PER_SIGMA * sigma
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    if radius is None:
        radius = int(np.ceil(3.0 * fwhm))
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float64)
    kernel = (1.0 + (x**2 + y**2) / alpha**2) ** (-beta)
    return kernel / kernel.sum()


def make_psf(kind: str, sigma: float, beta: float = 2.5) -> np.ndarray:
    """Build a PSF by name. `kind` is "gaussian" or "moffat" (as stored in manifest.json)."""
    if kind == "gaussian":
        return gaussian_psf(sigma)
    if kind == "moffat":
        return moffat_psf(sigma, beta=beta)
    raise ValueError(f"unknown PSF kind: {kind!r}")


def apply_psf(image: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Blur an H x W (gray) or H x W x C image with a 2D PSF, channel by channel.

    Uses reflective borders, the same as the data pipeline.
    """
    if image.ndim == 2:
        return convolve(image, psf, mode="reflect")
    return np.stack([convolve(image[..., c], psf, mode="reflect") for c in range(image.shape[2])], axis=-1)
