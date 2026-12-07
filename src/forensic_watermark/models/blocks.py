"""Reusable CNN building blocks and Sobel/Gaussian edge-activity extractor."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    """Standard 2D convolution + BatchNorm2d + SiLU/ReLU block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResidualBlock(nn.Module):
    """Residual block with optional Squeeze-and-Excitation."""

    def __init__(self, channels: int, use_se: bool = True) -> None:
        super().__init__()
        self.conv1 = ConvBNReLU(channels, channels, 3, stride=1, padding=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.se = SEBlock(channels) if use_se else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        out = self.se(out)
        return self.act(x + out)


class EdgeActivityExtractor(nn.Module):
    """Fixed Sobel + Gaussian edge activity map E in [0, 1] for document text edges."""

    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32)
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

        # 5x5 Gaussian smoothing kernel (sigma=1.2)
        coords = torch.arange(-2, 3, dtype=torch.float32)
        g1 = torch.exp(-(coords ** 2) / (2.0 * 1.2 ** 2))
        g2 = torch.outer(g1, g1)
        g2 = g2 / g2.sum()
        self.register_buffer("gauss", g2.view(1, 1, 5, 5))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return edge activity map [B, 1, H, W] in [0, 1]."""
        gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        gx = F.conv2d(gray, self.sobel_x.to(dtype=gray.dtype), padding=1)
        gy = F.conv2d(gray, self.sobel_y.to(dtype=gray.dtype), padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        smooth = F.conv2d(mag, self.gauss.to(dtype=gray.dtype), padding=2)
        # Scale and clamp smoothly into [0, 1]
        return torch.clamp(smooth * 1.5, 0.0, 1.0)
