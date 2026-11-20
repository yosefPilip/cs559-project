"""Wiener deconvolution. OWNER: Yosef

The idea in three steps:

1. Blurring is a convolution: observed = sharp * psf + noise. In the Fourier domain
   (the image described as a sum of waves of different frequencies) convolution becomes
   plain multiplication:  Y = H . X + N
   H tells us how much the blur weakens each frequency. Blur kills fine detail, so H is
   close to 1 for coarse waves and close to 0 for fine ones.

2. Naive fix: divide by H to get X = Y / H. Where H is near 0 we divide the noise by a tiny
   number, and the noise explodes. That is why plain inverse filtering fails.

3. Wiener fix: add a constant K to the denominator:

       X_hat = conj(H) / (|H|^2 + K) . Y

   Where |H| is large (the blur kept that frequency), K barely matters, so we undo the
   blur. Where |H| is tiny (the blur destroyed it), K dominates, so we leave that
   frequency alone instead of amplifying noise.
   K is the noise-to-signal ratio: small K = sharper but noisier, large K = smoother but
   blurrier. That trade-off is exactly what the K sweep measures.

The FFT treats the image as if it wraps around (left edge touching right edge), which
causes ringing at the borders. We mirror-pad the image first and crop afterwards.
"""

from __future__ import annotations

import numpy as np


def psf_to_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Fourier transform of the PSF at the image size, with the PSF centered at pixel (0, 0).

    (Called the optical transfer function, OTF: H in the formula above.)
    """
    padded = np.zeros(shape)
    padded[: psf.shape[0], : psf.shape[1]] = psf
    # Move the PSF's center to (0, 0); otherwise the output comes out shifted.
    padded = np.roll(padded, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), axis=(0, 1))
    return np.fft.fft2(padded)


def wiener_deconvolve(image: np.ndarray, psf: np.ndarray, k: float) -> np.ndarray:
    """Deconvolve an H x W x 3 image in [0, 1] with a known 2D PSF. Returns H x W x 3 in [0, 1]."""
    pad = psf.shape[0]  # mirror-pad by one PSF width to hide the wrap-around edges
    padded = np.pad(image.astype(np.float64), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    H = psf_to_otf(psf, padded.shape[:2])
    wiener_filter = np.conj(H) / (np.abs(H) ** 2 + k)
    Y = np.fft.fft2(padded, axes=(0, 1))
    restored = np.real(np.fft.ifft2(wiener_filter[..., None] * Y, axes=(0, 1)))
    return np.clip(restored[pad:-pad, pad:-pad], 0, 1)
