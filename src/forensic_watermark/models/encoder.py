"""Watermark encoder architectures: primary spatial-grid DocumentWatermarkEncoder and Plan-B UNetWatermarkEncoder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNReLU, ResidualBlock


def _grid_shape(message_bits: int) -> tuple[int, int]:
    """Return (grid_h, grid_w) factor pair with grid_h * grid_w == message_bits."""
    if message_bits == 96:
        return (8, 12)
    h = math.isqrt(message_bits)
    while h > 1 and (message_bits % h) != 0:
        h -= 1
    return (h, message_bits // h)


class DocumentWatermarkEncoder(nn.Module):
    """Weight-shared 8x12 spatial-grid residual encoder tuned for fast convergence and fast CPU ONNX inference."""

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
        self.grid_h, self.grid_w = _grid_shape(message_bits)

        # Shared spatial pattern synthesizer on the [B, 1, grid_h, grid_w] message grid
        self.msg_conv = nn.Sequential(
            ConvBNReLU(1, 16, kernel_size=3, stride=1, padding=1),
            ConvBNReLU(16, 16, kernel_size=3, stride=1, padding=1),
        )

        # Fast CPU-friendly encoder backbone: 256 -> 128 -> 64
        self.stem = ConvBNReLU(3, base_channels, 3, stride=2)
        self.down1 = ConvBNReLU(base_channels, hidden_channels, 3, stride=2)

        # Bottleneck fusion at 64x64
        self.fuse = ConvBNReLU(hidden_channels + 16, hidden_channels, 3, stride=1)
        self.res_blocks = nn.Sequential(
            ResidualBlock(hidden_channels),
            ResidualBlock(hidden_channels),
            ResidualBlock(hidden_channels),
        )

        # Upsampling decoder at 128x128 with skip connections + spatial message residual
        self.up1 = ConvBNReLU(hidden_channels + base_channels + 16, base_channels, 3, stride=1)
        self.up_res = ResidualBlock(base_channels)
        self.head = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """Embed message_bits into image [B, 3, H, W] in [0, 1] via weight-shared 2D spatial grid."""
        h, w = image.shape[-2], image.shape[-1]
        m_signed = (message * 2.0 - 1.0).view(-1, 1, self.grid_h, self.grid_w)
        msg_feat = self.msg_conv(m_signed)
        msg_64 = F.interpolate(msg_feat, size=(h // 4, w // 4), mode="bilinear", align_corners=False)
        msg_128 = F.interpolate(msg_feat, size=(h // 2, w // 2), mode="bilinear", align_corners=False)

        f1 = self.stem(image)     # [B, C1, H/2, W/2]
        f2 = self.down1(f1)       # [B, C2, H/4, W/4]

        x = self.fuse(torch.cat([f2, msg_64], dim=1))
        x = self.res_blocks(x)

        x = F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(torch.cat([x, f1, msg_128], dim=1))
        x = self.up_res(x)

        delta_half = self.head(x)
        delta_full = F.interpolate(delta_half, size=(h, w), mode="bilinear", align_corners=False)
        delta = self.max_strength * torch.tanh(delta_full)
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


class DocumentWatermarkEncoderV2(nn.Module):
    """Next-gen SE-attention 8x12 spatial-grid encoder with full-resolution residual fusion."""

    def __init__(
        self,
        message_bits: int = 96,
        base_channels: int = 32,
        hidden_channels: int = 64,
        max_strength: float = 0.04,
    ) -> None:
        super().__init__()
        self.message_bits = message_bits
        self.max_strength = max_strength
        self.grid_h, self.grid_w = _grid_shape(message_bits)

        self.msg_conv = nn.Sequential(
            ConvBNReLU(1, 24, kernel_size=3, stride=1, padding=1),
            ResidualBlock(24, use_se=True),
        )

        # Full-res -> 128 -> 64 backbone
        self.stem0 = ConvBNReLU(3, base_channels, 3, stride=1)
        self.down1 = ConvBNReLU(base_channels, base_channels, 3, stride=2)
        self.down2 = ConvBNReLU(base_channels, hidden_channels, 3, stride=2)

        self.fuse = ConvBNReLU(hidden_channels + 24, hidden_channels, 3, stride=1)
        self.res_blocks = nn.Sequential(
            ResidualBlock(hidden_channels, use_se=True),
            ResidualBlock(hidden_channels, use_se=True),
            ResidualBlock(hidden_channels, use_se=True),
            ResidualBlock(hidden_channels, use_se=True),
        )

        self.up1 = ConvBNReLU(hidden_channels + base_channels + 24, base_channels, 3, stride=1)
        self.up1_res = ResidualBlock(base_channels, use_se=True)
        self.up0 = ConvBNReLU(base_channels + base_channels + 24, base_channels, 3, stride=1)
        self.up0_res = ResidualBlock(base_channels, use_se=True)
        self.head = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        h, w = image.shape[-2], image.shape[-1]
        m_signed = (message * 2.0 - 1.0).view(-1, 1, self.grid_h, self.grid_w)
        msg_feat = self.msg_conv(m_signed)
        msg_64 = F.interpolate(msg_feat, size=(h // 4, w // 4), mode="bilinear", align_corners=False)
        msg_128 = F.interpolate(msg_feat, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
        msg_256 = F.interpolate(msg_feat, size=(h, w), mode="bilinear", align_corners=False)

        f0 = self.stem0(image)
        f1 = self.down1(f0)
        f2 = self.down2(f1)

        x = self.fuse(torch.cat([f2, msg_64], dim=1))
        x = self.res_blocks(x)

        x = F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1_res(self.up1(torch.cat([x, f1, msg_128], dim=1)))

        x = F.interpolate(x, size=f0.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up0_res(self.up0(torch.cat([x, f0, msg_256], dim=1)))

        delta = self.max_strength * torch.tanh(self.head(x))
        return torch.clamp(image + delta, 0.0, 1.0)
