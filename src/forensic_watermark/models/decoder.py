"""Watermark decoder architecture predicting 96 message logits from 256x256 document tiles."""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import ConvBNReLU, ResidualBlock


class DocumentWatermarkDecoder(nn.Module):
    """5-stage strided CNN + dual global pooling decoder outputting 96 logits."""

    def __init__(self, message_bits: int = 96, base_channels: int = 24) -> None:
        super().__init__()
        self.message_bits = message_bits
        c1 = base_channels
        c2 = 32
        c3 = 48
        c4 = 64
        c5 = 96
        c6 = 128

        self.features = nn.Sequential(
            ConvBNReLU(3, c1, 3, stride=1),
            ConvBNReLU(c1, c2, 3, stride=2),   # 128x128
            ResidualBlock(c2),
            ConvBNReLU(c2, c3, 3, stride=2),   # 64x64
            ResidualBlock(c3),
            ConvBNReLU(c3, c4, 3, stride=2),   # 32x32
            ResidualBlock(c4),
            ConvBNReLU(c4, c5, 3, stride=2),   # 16x16
            ResidualBlock(c5),
            ConvBNReLU(c5, c6, 3, stride=2),   # 8x8
            ResidualBlock(c6),
        )
        self.spatial_reduce = ConvBNReLU(c6, 48, 1, stride=1, padding=0)
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(48 * 16 + c6, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(256, message_bits),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Predict raw logits [B, 96] from image [B, 3, H, W] in [0, 1]."""
        feat = self.features(image)
        sp_v = self.spatial_pool(self.spatial_reduce(feat)).flatten(1)
        avg_v = self.avg_pool(feat).flatten(1)
        return self.classifier(torch.cat([sp_v, avg_v], dim=1))
