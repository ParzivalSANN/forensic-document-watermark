"""SRM-aware PatchGAN steganalysis discriminator for imperceptible document watermarking."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SRMHighPassFilter(nn.Module):
    """Fixed 3-kernel Spatial Rich Model (SRM) high-pass residual extractor applied depthwise to RGB."""

    def __init__(self) -> None:
        super().__init__()
        # 1st-order edge, 2nd-order Laplacian-like, and 3rd-order steganalysis residual kernels (5x5)
        k1 = torch.zeros((5, 5), dtype=torch.float32)
        k1[2, 1:4] = torch.tensor([1.0, -2.0, 1.0])

        k2 = torch.zeros((5, 5), dtype=torch.float32)
        k2[1:4, 1:4] = torch.tensor(
            [
                [-1.0, 2.0, -1.0],
                [2.0, -4.0, 2.0],
                [-1.0, 2.0, -1.0],
            ]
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

        # Stack 3 kernels for each of the 3 RGB channels -> 9 depthwise filters ([9, 1, 5, 5])
        base = torch.stack([k1, k2, k3], dim=0)     # [3, 5, 5]
        weight = base.repeat(3, 1, 1).unsqueeze(1)  # [9, 1, 5, 5]
        self.register_buffer("weight", weight)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return 9-channel clamped SRM high-pass residual maps."""
        x = image.float()
        # Group-3 conv: each RGB channel is convolved with the 3 SRM kernels
        res = F.conv2d(x, self.weight.to(device=x.device), padding=2, groups=3)
        return torch.clamp(res, -1.0, 1.0).to(image.dtype)


class PatchGANDiscriminator(nn.Module):
    """Spectral-normalized 4-stage PatchGAN discriminator with optional SRM residual input."""

    def __init__(self, use_srm: bool = True, base_channels: int = 32) -> None:
        super().__init__()
        self.use_srm = use_srm
        self.srm = SRMHighPassFilter() if use_srm else None
        in_ch = 12 if use_srm else 3

        def _block(c_in: int, c_out: int, stride: int = 2, norm: bool = True) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.utils.spectral_norm(nn.Conv2d(c_in, c_out, kernel_size=4, stride=stride, padding=1))
            ]
            if norm:
                layers.append(nn.InstanceNorm2d(c_out, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.net = nn.Sequential(
            _block(in_ch, base_channels, stride=2, norm=False),          # 128x128
            _block(base_channels, base_channels * 2, stride=2),          # 64x64
            _block(base_channels * 2, base_channels * 4, stride=2),      # 32x32
            _block(base_channels * 4, base_channels * 4, stride=1),      # 31x31
            nn.utils.spectral_norm(nn.Conv2d(base_channels * 4, 1, kernel_size=4, stride=1, padding=1)),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Predict patch authenticity logits [B, 1, H', W'] (real > 0, fake < 0)."""
        if self.use_srm and self.srm is not None:
            feat = torch.cat([image, self.srm(image)], dim=1)
        else:
            feat = image
        return self.net(feat)
