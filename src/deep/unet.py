"""Small U-Net for image restoration. OWNER: Seth

Input: degraded image batch (B, 3, H, W) in [0, 1]. Output: restored batch, same shape.
H and W are divisible by 2**depth (128 works for depth <= 7).

Architecture (default depth=4, base_width=32 -> ~2M params):
    encoder: depth levels of [conv3x3-BN-ReLU] x2, channels base_width * 2**level, then 2x2 max-pool
    bottleneck: [conv3x3-BN-ReLU] x2
    decoder: 2x2 transposed conv up, concat the matching encoder features (skip connection),
             [conv3x3-BN-ReLU] x2
    head: 1x1 conv -> 3 channels
    residual=True:  output = input + head(...)   (network predicts only the correction)
    residual=False: output = head(...)

The constructor flags exist for the ablation table. Keep the argument names exactly as
they are, because train.py, predict.py and the saved checkpoints all use them.

Done when: tests/test_deep.py passes (output shape matches input for every flag combination).
"""

from __future__ import annotations

import torch
from torch import nn


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, base_width: int = 32, depth: int = 4,
                 skip_connections: bool = True, residual: bool = True) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_width = base_width
        self.depth = depth
        self.skip_connections = skip_connections
        self.residual = residual
        # TODO (Seth): build encoder blocks, pools, bottleneck, up-convs, decoder blocks, 1x1 head.
        #   Without skip connections the decoder blocks get fewer input channels (no concat).
        raise NotImplementedError("UNet: Seth")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO (Seth): encoder (keep features for skips) -> bottleneck -> decoder -> head;
        #   add x back at the end if self.residual.
        raise NotImplementedError("UNet.forward: Seth")
