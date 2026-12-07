"""HiDDeN (Zhu et al., ECCV 2018) baseline architecture adapted to 256x256 / 96-bit."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..blocks import ConvBNReLU


class HiDDeNEncoder(nn.Module):
    """Standard HiDDeN-style flat ConvBNReLU encoder with spatially replicated message."""

    def __init__(self, message_bits: int = 96, hidden_channels: int = 64, max_strength: float = 0.08) -> None:
        super().__init__()
        self.max_strength = max_strength
        self.prep = nn.Sequential(
            ConvBNReLU(3, hidden_channels, 3),
            ConvBNReLU(hidden_channels, hidden_channels, 3),
            ConvBNReLU(hidden_channels, hidden_channels, 3),
            ConvBNReLU(hidden_channels, hidden_channels, 3),
        )
        self.after_concat = nn.Sequential(
            ConvBNReLU(hidden_channels + 3 + message_bits, hidden_channels, 3),
            nn.Conv2d(hidden_channels, 3, kernel_size=1),
        )

    def forward(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        h, w = image.shape[-2], image.shape[-1]
        feat = self.prep(image)
        msg_map = message.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
        delta = self.max_strength * torch.tanh(self.after_concat(torch.cat([feat, image, msg_map], dim=1)))
        return torch.clamp(image + delta, 0.0, 1.0)


class HiDDeNDecoder(nn.Module):
    """Standard HiDDeN-style ConvBNReLU + GlobalAvgPool decoder."""

    def __init__(self, message_bits: int = 96, hidden_channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBNReLU(3, hidden_channels, 3, stride=2),
            ConvBNReLU(hidden_channels, hidden_channels, 3, stride=2),
            ConvBNReLU(hidden_channels, hidden_channels, 3, stride=2),
            ConvBNReLU(hidden_channels, hidden_channels, 3, stride=2),
            ConvBNReLU(hidden_channels, hidden_channels, 3, stride=1),
            ConvBNReLU(hidden_channels, message_bits, 3, stride=1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(message_bits, message_bits)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feat = self.net(image).flatten(1)
        return self.fc(feat)


class HiDDeNWatermarkNet(nn.Module):
    """End-to-end HiDDeN baseline wrapper."""

    def __init__(self, message_bits: int = 96, hidden_channels: int = 64, max_strength: float = 0.08) -> None:
        super().__init__()
        self.encoder = HiDDeNEncoder(message_bits, hidden_channels, max_strength)
        self.decoder = HiDDeNDecoder(message_bits, hidden_channels)
