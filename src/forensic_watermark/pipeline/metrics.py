"""Image quality (PSNR, SSIM) and watermark bit accuracy metrics."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _to_float_tensor(img: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(img, torch.Tensor):
        t = img.detach().float()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return t
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim == 3:
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    elif arr.ndim == 4:
        t = torch.from_numpy(arr).permute(0, 3, 1, 2)
    else:
        raise ValueError(f"Unsupported image shape: {arr.shape}")
    return t


def compute_psnr(img1: np.ndarray | torch.Tensor, img2: np.ndarray | torch.Tensor) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) assuming [0, 1] or uint8 [0, 255] inputs."""
    t1 = _to_float_tensor(img1)
    t2 = _to_float_tensor(img2)
    mse = float(F.mse_loss(t1, t2).item())
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    win_2d = torch.outer(g, g)
    return win_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def compute_ssim(img1: np.ndarray | torch.Tensor, img2: np.ndarray | torch.Tensor) -> float:
    """Compute standard 11x11 Gaussian-window SSIM over [0, 1] images."""
    t1 = _to_float_tensor(img1)
    t2 = _to_float_tensor(img2)
    c = t1.shape[1]
    win = _gaussian_window(11, 1.5, c).to(device=t1.device, dtype=t1.dtype)
    pad = 5

    mu1 = F.conv2d(t1, win, padding=pad, groups=c)
    mu2 = F.conv2d(t2, win, padding=pad, groups=c)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(t1 * t1, win, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(t2 * t2, win, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(t1 * t2, win, padding=pad, groups=c) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / torch.clamp(den, min=1e-12)
    return float(ssim_map.mean().item())


def compute_bit_accuracy(logits: np.ndarray | torch.Tensor, targets: np.ndarray | torch.Tensor) -> float:
    """Compute bit accuracy from raw logits (>0 => 1) and binary {0, 1} targets."""
    if isinstance(logits, torch.Tensor):
        pred = (logits.detach() > 0.0).float()
        tgt = targets.detach().float()
        return float((pred == tgt).float().mean().item())
    pred_np = (np.asarray(logits) > 0.0).astype(np.uint8)
    tgt_np = np.asarray(targets, dtype=np.uint8)
    return float((pred_np == tgt_np).mean())
