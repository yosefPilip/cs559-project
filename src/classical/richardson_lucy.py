"""Richardson-Lucy deconvolution. OWNER: Yosef

Idea: start from a guess (the blurry image) and repeatedly correct it:

    estimate <- estimate * conv( observed / conv(estimate, psf), psf_flipped )

Early iterations sharpen; too many iterations start sharpening the noise. Iteration count
is the hyperparameter: PSNR vs. iteration is our classical "convergence curve".

Done when: tests/test_classical.py::test_richardson_lucy_improves_psnr passes.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def richardson_lucy(
    image: np.ndarray,
    psf: np.ndarray,
    iterations: int,
    eps: float = 1e-7,
    callback: Callable[[int, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Deconvolve an H x W x 3 image in [0, 1] with a known 2D PSF.

    `callback(i, estimate)` is called after every iteration. The sweep uses it to record
    PSNR at every iteration in a single run instead of rerunning for each count.
    Returns an H x W x 3 float array clipped to [0, 1].

    TODO (Yosef):
      1. estimate = image.copy() (or a flat 0.5 image); psf_flip = psf[::-1, ::-1].
      2. Loop: blurred = apply_psf(estimate, psf)  (from src.data.psf)
               ratio = image / (blurred + eps)
               estimate = estimate * apply_psf(ratio, psf_flip)
      3. Sanity check against skimage.restoration.richardson_lucy on one channel.
    """
    raise NotImplementedError("richardson_lucy: Yosef")
