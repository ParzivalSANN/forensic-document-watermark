"""Watermark encoder architectures: primary DocumentWatermarkEncoder and Plan-B UNetWatermarkEncoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNReLU, ResidualBlock


class DocumentWatermarkEncoder(nn.Module):
    """Lightweight multi-scale residual encoder tuned for document images and fast CPU ONNX inference."""

    def __init__(
        self,
        message_bits: int = 96,
        base_channels: int = 24,
        hidden_channels: int = 48,
        max_strength: float = 0.08,
    ) -> None:
        super().__init__()
        self.message_bits = message_bits
        self.max_strength = max_strength

        # Message projection: [B, 96] -> [B, 16, 8, 8]
        self.msg_fc = nn.Sequential(
            nn.Linear(message_bits, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 16 * 8 * 8),
            nn.ReLU(inplace=True),
        )
        self.msg_fine = nn.Conv2d(16, 8, kernel_size=3, padding=1)

        # Downsampling stem: 256 -> 128 -> 64
        self.stem = ConvBNReLU(3, base_channels, 3, stride=1)
        self.down1 = ConvBNReLU(base_channels, 32, 3, stride=2)
        self.down2 = ConvBNReLU(32, hidden_channels, 3, stride=2)

        # Bottleneck fusion at 64x64
        self.fuse = ConvBNReLU(hidden_channels + 16, hidden_channels, 3, stride=1)
        self.res_blocks = nn.Sequential(
            ResidualBlock(hidden_channels),
            ResidualBlock(hidden_channels),
            ResidualBlock(hidden_channels),
        )

        # Upsampling decoder with skip connections: 64 -> 128 -> 256
        self.up1 = ConvBNReLU(hidden_channels + 32, 32, 3, stride=1)
        self.up2 = ConvBNReLU(32 + base_channels + 8, base_channels, 3, stride=1)

        self.head = nn.Sequential(
            ConvBNReLU(base_channels, base_channels, 3, stride=1),
            nn.Conv2d(base_channels, 3, kernel_size=3, padding=1),
        )

    def forward(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """Embed 96-bit message into image [B, 3, H, W] in [0, 1]."""
        h, w = image.shape[-2], image.shape[-1]
        msg_spatial_8 = self.msg_fc(message).view(-1, 16, 8, 8)
        msg_64 = F.interpolate(msg_spatial_8, size=(h // 4, w // 4), mode="bilinear", align_corners=False)
        msg_256 = F.interpolate(self.msg_fine(msg_spatial_8), size=(h, w), mode="bilinear", align_corners=False)

        f0 = self.stem(image)
        f1 = self.down1(f0)
        f2 = self.down2(f1)

        x = self.fuse(torch.cat([f2, msg_64], dim=1))
        x = self.res_blocks(x)

        x = F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(torch.cat([x, f1], dim=1))

        x = F.interpolate(x, size=f0.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up2(torch.cat([x, f0, msg_256], dim=1))

        delta = self.max_strength * torch.tanh(self.head(x))
        return torch.clamp(image + delta, 0.0, 1.0)


class UNetWatermarkEncoder(nn.Module):
    """Plan-B StegaStamp-style 4-level U-Net encoder with spatial message tiling."""

    def __init__(
        self,
        message_bits: int = 96,
        base_channels: int = 24,
        max_strength: float = 0.08,
    ) -> None:
        super().__init__()
        self.message_bits = message_bits
        self.max_strength = max_strength

        self.msg_fc = nn.Sequential(
            nn.Linear(message_bits, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3 * 32 * 32),
            nn.ReLU(inplace=True),
        )

        c1, c2, c3, c4, c5 = base_channels, base_channels * 2, base_channels * 3, base_channels * 4, base_channels * 4
        self.enc1 = nn.Sequential(ConvBNReLU(6, c1), ConvBNReLU(c1, c1))
        self.enc2 = nn.Sequential(ConvBNReLU(c1, c2, stride=2), ConvBNReLU(c2, c2))
        self.enc3 = nn.Sequential(ConvBNReLU(c2, c3, stride=2), ConvBNReLU(c3, c3))
        self.enc4 = nn.Sequential(ConvBNReLU(c3, c4, stride=2), ConvBNReLU(c4, c4))
        self.bottleneck = nn.Sequential(ConvBNReLU(c4, c5, stride=2), ResidualBlock(c5))

        self.dec4 = ConvBNReLU(c5 + c4, c4)
        self.dec3 = ConvBNReLU(c4 + c3, c3)
        self.dec2 = ConvBNReLU(c3 + c2, c2)
        self.dec1 = ConvBNReLU(c2 + c1, c1)
        self.out_conv = nn.Conv2d(c1, 3, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        h, w = image.shape[-2], image.shape[-1]
        msg_32 = self.msg_fc(message).view(-1, 3, 32, 32)
        msg_full = F.interpolate(msg_32, size=(h, w), mode="bilinear", align_corners=False)

        e1 = self.enc1(torch.cat([image, msg_full], dim=1))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)

        d4 = self.dec4(torch.cat([F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        delta = self.max_strength * torch.tanh(self.out_conv(d1))
        return torch.clamp(image + delta, 0.0, 1.0)
