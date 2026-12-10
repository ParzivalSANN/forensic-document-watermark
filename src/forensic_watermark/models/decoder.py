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


class SRMResidualStem(nn.Module):
    """Fixed canonical 5x5 SRM high-pass filters concatenated with RGB to isolate faint watermark residuals."""

    def __init__(self) -> None:
        super().__init__()
        k1 = torch.zeros((5, 5), dtype=torch.float32)
        k1[2, 1:4] = torch.tensor([1.0, -2.0, 1.0], dtype=torch.float32)

        k2 = torch.zeros((5, 5), dtype=torch.float32)
        k2[1:4, 1:4] = torch.tensor(
            [[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]], dtype=torch.float32
        ) / 4.0

        k3 = torch.tensor(
            [
                [-1.0, 2.0, -2.0, 2.0, -1.0],
                [2.0, -6.0, 8.0, -6.0, 2.0],
                [-2.0, 8.0, -12.0, 8.0, -2.0],
                [2.0, -6.0, 8.0, -6.0, 2.0],
                [-1.0, 2.0, -2.0, 2.0, -1.0],
            ],
            dtype=torch.float32,
        ) / 12.0

        kernels = torch.stack([k1, k2, k3], dim=0).unsqueeze(1)  # [3, 1, 5, 5]
        self.register_buffer("kernels", kernels)
        self.register_buffer("luma_w", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        gray = (image * self.luma_w).sum(dim=1, keepdim=True)
        res = torch.clamp(F.conv2d(gray, self.kernels, padding=2), -1.0, 1.0)
        return torch.cat([image, res], dim=1)


class DocumentWatermarkDecoderV2(nn.Module):
    """SRM-filtered SE-ResNet decoder with matched 8x12 spatial grid readout."""

    def __init__(self, message_bits: int = 96, base_channels: int = 32) -> None:
        super().__init__()
        self.message_bits = message_bits
        self.grid_h, self.grid_w = _grid_shape(message_bits)
        self.srm_stem = SRMResidualStem()

        c1 = base_channels
        c2 = max(48, base_channels + 16)
        c3 = max(64, base_channels * 2)
        c4 = max(96, base_channels * 3)
        self.features = nn.Sequential(
            ConvBNReLU(6, c1, 3, stride=2),              # 128x128
            ResidualBlock(c1, use_se=True),
            ConvBNReLU(c1, c2, 3, stride=2),             # 64x64
            ResidualBlock(c2, use_se=True),
            ConvBNReLU(c2, c3, 3, stride=2),             # 32x32
            ResidualBlock(c3, use_se=True),
            ConvBNReLU(c3, c4, 3, stride=2),             # 16x16
            ResidualBlock(c4, use_se=True),
            ResidualBlock(c4, use_se=True),
        )
        self.readout = nn.Sequential(
            ResidualBlock(c4, use_se=True),
            ConvBNReLU(c4, 48, 3, stride=1, padding=1),
            nn.Conv2d(48, 1, kernel_size=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.srm_stem(image)
        feat = self.features(x)
        grid_feat = F.interpolate(
            feat,
            size=(self.grid_h, self.grid_w),
            mode="bilinear",
            align_corners=False,
        )
        return self.readout(grid_feat).flatten(1)
