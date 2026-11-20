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

class ConvBlock(nn.Module):
    """
    Two consecutive 3x3 Convolutions with Batch Norm and ReLU activation.
    Takes in a tensor with in_channels and returns with out_channels and the same image dimension.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        # Create the sequence of convolutions, batch norm, ReLU run twice
        self.block = nn.Sequential(
            # First convolution which changes the channel size
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            # Second convolution which further processes the input
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Process the tensor through the sequence block and return the output tensor
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, base_width: int = 32, depth: int = 4,
                 skip_connections: bool = True, residual: bool = True) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_width = base_width
        self.depth = depth
        self.skip_connections = skip_connections
        self.residual = residual

        # Encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        # Initilize the tracker for channel depth
        current_channels = in_channels

        # Add the ConvBlock and pooling for each encoder layer
        for level in range(depth):
            # Double the channel depth for each level down the U-Net
            out_channels = base_width * (2 ** level)

            # Setup the ConvBlock for this level
            self.encoders.append(
                ConvBlock(current_channels, out_channels)
            )

            # Max pooling to reduce dimensions by half
            self.pools.append(
                nn.MaxPool2d(kernel_size=2, stride=2)
            )

            # Save the current number of channels
            current_channels = out_channels

        # Bottleneck
        bottleneck_channels = base_width * (2 ** depth)

        # Setup the ConvBlock for the bottleneck layer
        self.bottleneck = ConvBlock(
            current_channels,
            bottleneck_channels
        )

        # Decoder
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        # Save the current number of channels
        current_channels = bottleneck_channels

        # Add the Transposed Convolution and ConvBlock for each decoder level
        for level in reversed(range(depth)):
            # Double the channel depth for each level down the U-Net
            out_channels = base_width * (2 ** level)

            # Double the spatial resolution and reduce channels
            self.upconvs.append(
                nn.ConvTranspose2d(
                    current_channels,
                    out_channels,
                    kernel_size=2,
                    stride=2
                )
            )

            # Account for concatenated encoder features
            decoder_in_channels = out_channels

            # If skip connections are used input channels will be doubled
            if skip_connections:
                decoder_in_channels += out_channels

            # Setup the ConvBlock for this level
            self.decoders.append(
                ConvBlock(decoder_in_channels, out_channels)
            )

            # Save the current number of channels
            current_channels = out_channels

        # Final 1x1 convolution
        self.head = nn.Conv2d(
            base_width,
            in_channels,
            kernel_size=1
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_features = []
        current = x

        # Encoder
        # Run through each encoder level passing the input tensor
        for encoder, pool in zip(self.encoders, self.pools):

            # Run encoding for this layer
            current = encoder(current)

            # Save encoded values for skip connection if used
            if self.skip_connections:
                skip_features.append(current)

            # Run pooling for this layer
            current = pool(current)

        # Bottleneck
        # Run tensor through the bottleneck
        current = self.bottleneck(current)

        # Decoder
        # Run through each decoder level passing the tensor through
        for i, (upconv, decoder) in enumerate(
            zip(self.upconvs, self.decoders)
        ):

            # Run the upconvolution on the tensor
            current = upconv(current)

            # Concatenate the skip features if enabled
            if self.skip_connections:
                # Retrieve corresponding encoder features
                skip = skip_features[-(i + 1)]

                # Concatenate along channel dimension
                current = torch.cat(
                    [current, skip],
                    dim=1
                )

            # Run the decoder for this layer
            current = decoder(current)

        # Output
        # 1x1 conv to reduce channels back to the input channels
        output = self.head(current)

        # Residual connection
        if self.residual:
            output = x + output

        return output

