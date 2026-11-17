"""Image quality metrics. Every number in the report comes from these two functions.

Both take float images in [0, 1], shape H x W x 3. Higher is better for both.
    PSNR (dB): pixel-level closeness to the sharp target.
    SSIM (0-1): structural similarity (Wang et al. 2004), closer to how people judge images.
"""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(target, np.clip(pred, 0, 1), data_range=1.0))


def ssim(pred: np.ndarray, target: np.ndarray) -> float:
    return float(structural_similarity(target, np.clip(pred, 0, 1), data_range=1.0, channel_axis=-1))
