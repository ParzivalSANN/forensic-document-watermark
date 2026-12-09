"""Watermark decoder architecture predicting 96 spatial-grid message logits from 256x256 document tiles."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNReLU, ResidualBlock
from .encoder import _grid_shape


class DocumentWatermarkDecoder(nn.Module):
    """Strided CNN + matched 8x12 weight-shared spatial readout predicting 96 bit logits."""

    def __init__(self, message_bits: int = 96, base_channels: int = 24) -> None:
        super().__init__()
        self.message_bits = message_bits
        self.grid_h, self.grid_w = _grid_shape(message_bits)

        self.features = nn.Sequential(
            ConvBNReLU(3, base_channels, 3, stride=2),   # 128x128
            ConvBNReLU(base_channels, 32, 3, stride=2),  # 64x64
            ResidualBlock(32),
            ConvBNReLU(32, 48, 3, stride=2),             # 32x32
            ResidualBlock(48),
            ConvBNReLU(48, 64, 3, stride=2),             # 16x16
            ResidualBlock(64),
            ConvBNReLU(64, 96, 3, stride=1),             # 16x16
            ResidualBlock(96),
        )
        self.readout = nn.Sequential(
            ResidualBlock(96),
            ConvBNReLU(96, 48, 3, stride=1, padding=1),
            nn.Conv2d(48, 1, kernel_size=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Predict raw logits [B, 96] from image [B, 3, H, W] in [0, 1]."""
        feat = self.features(image)
        grid_feat = F.interpolate(
            feat,
            size=(self.grid_h, self.grid_w),
            mode="bilinear",
            align_corners=False,
        )
        logits_map = self.readout(grid_feat)
        return logits_map.flatten(1)
