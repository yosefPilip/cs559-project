"""Wiener deconvolution. OWNER: Yosef

Idea: blurring is multiplication by H in the Fourier domain, so dividing by H undoes it.
Dividing by tiny |H| values blows up noise, so Wiener adds a constant K:

    X_hat = conj(H) / (|H|^2 + K) * Y

Small K = sharper but noisier; large K = smoother but blurrier. K is the hyperparameter
we sweep (PSNR vs. K on the val split).

Done when: tests/test_classical.py::test_wiener_improves_psnr passes.
"""

from __future__ import annotations

import numpy as np


def wiener_deconvolve(image: np.ndarray, psf: np.ndarray, k: float) -> np.ndarray:
    """Deconvolve an H x W x 3 image in [0, 1] with a known 2D PSF.

    Returns an H x W x 3 float array clipped to [0, 1].

    TODO (Yosef):
      1. Pad/center the PSF to the image size and np.fft.ifftshift it so its peak is at
         [0, 0]; take H = np.fft.fft2(psf_padded).
      2. For each channel: Y = fft2(channel); X = conj(H) / (|H|^2 + k) * Y; ifft2, real part.
      3. Optional: reflect-pad the image first and crop after, to reduce edge ringing.
      4. Sanity check against skimage.restoration.wiener on one image.
    """
    raise NotImplementedError("wiener_deconvolve: Yosef")
