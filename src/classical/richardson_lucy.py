"""Richardson-Lucy deconvolution. OWNER: Yosef

The idea: guess, check, correct, repeat.

1. Start with a guess of the sharp image (the blurry image itself).
2. Blur the guess with the known PSF. If the guess were right, this would match what the
   telescope saw.
3. Compare: ratio = observed / blurred_guess. Where ratio > 1 the guess is too dim there;
   where ratio < 1 it's too bright.
4. Spread that correction back through the (flipped) PSF and multiply the guess by it.
5. Repeat.

Why astronomers like it: it comes from the statistics of photon counting (Poisson noise,
the main noise in our data). It never produces negative brightness, and it keeps the
total amount of light the same.

The catch: every round sharpens a bit more, and after enough rounds it starts
"sharpening" the noise into fake speckles. So PSNR first rises, then falls. The number of
rounds is the hyperparameter, and the curve of PSNR per round is our classical
convergence curve.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.signal import fftconvolve


def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve every channel of an H x W x C image with a 2D kernel (FFT-based, fast)."""
    return fftconvolve(image, kernel[..., None], mode="same", axes=(0, 1))


def richardson_lucy(
    image: np.ndarray,
    psf: np.ndarray,
    iterations: int,
    eps: float = 1e-7,
    callback: Callable[[int, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Deconvolve an H x W x 3 image in [0, 1] with a known 2D PSF. Returns H x W x 3 in [0, 1].

    `callback(i, estimate)` runs after every iteration (i = 1, 2, ...), so the sweep can
    record PSNR at each iteration in a single run.
    """
    pad = psf.shape[0]  # mirror-pad so the image borders don't act like dark edges
    observed = np.pad(np.clip(image.astype(np.float64), 0, None), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    psf_flipped = psf[::-1, ::-1]
    estimate = observed.copy()
    for i in range(1, iterations + 1):
        blurred_guess = _convolve(estimate, psf)
        ratio = observed / (blurred_guess + eps)
        estimate = estimate * _convolve(ratio, psf_flipped)
        if callback is not None:
            callback(i, np.clip(estimate[pad:-pad, pad:-pad], 0, 1))
    return np.clip(estimate[pad:-pad, pad:-pad], 0, 1)
