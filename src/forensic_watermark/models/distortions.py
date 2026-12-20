"""Differentiable screen-camera channel distortion layer (perspective, blur, color, noise, DiffJPEG, moire)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_LUMA_Q = [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
]

_CHROMA_Q = [
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
]


def _make_dct_matrix(n: int = 8) -> torch.Tensor:
    mat = torch.zeros(n, n, dtype=torch.float32)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return mat


class DiffJPEG(nn.Module):
    """Differentiable JPEG compression simulator using 8x8 DCT + straight-through rounding."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("dct_mat", _make_dct_matrix(8))
        self.register_buffer("luma_q", torch.tensor(_LUMA_Q, dtype=torch.float32))
        self.register_buffer("chroma_q", torch.tensor(_CHROMA_Q, dtype=torch.float32))

        rgb_to_ycbcr = torch.tensor(
            [
                [0.299, 0.587, 0.114],
                [-0.168736, -0.331264, 0.5],
                [0.5, -0.418688, -0.081312],
            ],
            dtype=torch.float32,
        )
        ycbcr_to_rgb = torch.tensor(
            [
                [1.0, 0.0, 1.402],
                [1.0, -0.344136, -0.714136],
                [1.0, 1.772, 0.0],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("rgb_to_ycbcr", rgb_to_ycbcr)
        self.register_buffer("ycbcr_to_rgb", ycbcr_to_rgb)

    @staticmethod
    def _quality_factor(quality: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(quality, 1.0, 100.0)
        return torch.where(q < 50.0, 5000.0 / q, 200.0 - 2.0 * q)

    def forward(self, x: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
        """Compress x [B, 3, H, W] in [0, 1] with per-sample quality [B]."""
        orig_dtype = x.dtype
        x = x.float()
        b, c, h, w = x.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        hp, wp = x.shape[-2:]

        # [0, 1] -> [0, 255] -> YCbCr shifted by -128
        img_255 = x * 255.0
        ycbcr = torch.einsum("ij,bjhw->bihw", self.rgb_to_ycbcr, img_255)
        offset = torch.tensor([0.0, 128.0, 128.0], device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        ycbcr = ycbcr + offset - 128.0

        # Reshape into 8x8 blocks: [B, 3, nh, nw, 8, 8]
        nh, nw = hp // 8, wp // 8
        blocks = ycbcr.view(b, 3, nh, 8, nw, 8).permute(0, 1, 2, 4, 3, 5).contiguous()

        # 2D DCT: D @ block @ D^T
        d = self.dct_mat
        dct_coeff = torch.matmul(torch.matmul(d, blocks), d.t())

        # Per-sample quantization tables [B, 3, 1, 1, 8, 8]
        scale = self._quality_factor(quality.float()).view(b, 1, 1, 1, 1, 1)
        q_y = torch.clamp(torch.floor((self.luma_q.view(1, 1, 1, 1, 8, 8) * scale + 50.0) / 100.0), min=1.0)
        q_c = torch.clamp(torch.floor((self.chroma_q.view(1, 1, 1, 1, 8, 8) * scale + 50.0) / 100.0), min=1.0)
        q_table = torch.cat([q_y, q_c, q_c], dim=1)

        quantized = dct_coeff / q_table
        # Straight-through rounding estimator
        quantized_ste = quantized + (torch.round(quantized) - quantized).detach()
        dequantized = quantized_ste * q_table

        # 2D IDCT: D^T @ coeff @ D
        rec_blocks = torch.matmul(torch.matmul(d.t(), dequantized), d)
        rec = rec_blocks.permute(0, 1, 2, 4, 3, 5).contiguous().view(b, 3, hp, wp)
        rec = rec + 128.0 - offset

        rgb = torch.einsum("ij,bjhw->bihw", self.ycbcr_to_rgb, rec) / 255.0
        rgb = rgb[:, :, :h, :w]
        return torch.clamp(rgb, 0.0, 1.0).to(orig_dtype)


class ScreenCameraDistortionLayer(nn.Module):
    """Differentiable screen-camera physical channel simulation with curriculum intensity."""

    def __init__(
        self,
        enable_perspective: bool = True,
        enable_blur: bool = True,
        enable_color: bool = True,
        enable_noise: bool = True,
        enable_jpeg: bool = True,
        enable_moire: bool = True,
        simple_moire: bool = False,
        perspective_max_jitter: float = 0.08,
        blur_max_sigma: float = 1.4,
        jpeg_min_quality: int = 50,
        jpeg_max_quality: int = 95,
        noise_max_std: float = 0.035,
        moire_max_amp: float = 0.06,
        enable_annotation: bool = True,
        annotation_prob: float = 0.45,
        enable_resample: bool = True,
        resample_min_scale: float = 0.65,
        enable_glare: bool = True,
        glare_prob: float = 0.45,
        enable_chroma_subsample: bool = False,
        chroma_moire_max_amp: float = 0.08,
    ) -> None:
        super().__init__()
        self.enable_perspective = enable_perspective
        self.enable_blur = enable_blur
        self.enable_color = enable_color
        self.enable_noise = enable_noise
        self.enable_jpeg = enable_jpeg
        self.enable_moire = enable_moire
        self.simple_moire = simple_moire
        self.enable_annotation = enable_annotation
        self.annotation_prob = annotation_prob
        self.enable_resample = enable_resample
        self.resample_min_scale = resample_min_scale
        self.enable_glare = enable_glare
        self.glare_prob = glare_prob
        self.enable_chroma_subsample = enable_chroma_subsample
        self.chroma_moire_max_amp = chroma_moire_max_amp

        self.perspective_max_jitter = perspective_max_jitter
        self.blur_max_sigma = blur_max_sigma
        self.jpeg_min_quality = jpeg_min_quality
        self.jpeg_max_quality = jpeg_max_quality
        self.noise_max_std = noise_max_std
        self.moire_max_amp = moire_max_amp

        self.intensity: float = 1.0
        self.diff_jpeg = DiffJPEG()

    def set_intensity(self, intensity: float) -> None:
        self.intensity = float(max(0.0, min(1.0, intensity)))

    def _apply_perspective(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        if scale <= 1e-4:
            return x
        orig_dtype = x.dtype
        xf = x.float()
        b, _, h, w = xf.shape
        device = xf.device

        dst = torch.tensor(
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            device=device,
            dtype=torch.float32,
        ).unsqueeze(0).expand(b, 4, 2)

        jitter = self.perspective_max_jitter * scale
        src = dst + (torch.rand(b, 4, 2, device=device, dtype=torch.float32) * 2.0 - 1.0) * jitter

        # Solve A * h = b for homography dst -> src
        A = torch.zeros(b, 8, 8, device=device, dtype=torch.float32)
        rhs = torch.zeros(b, 8, 1, device=device, dtype=torch.float32)
        for i in range(4):
            xi = dst[:, i, 0]
            yi = dst[:, i, 1]
            ui = src[:, i, 0]
            vi = src[:, i, 1]
            r0 = 2 * i
            r1 = 2 * i + 1
            A[:, r0, 0] = xi
            A[:, r0, 1] = yi
            A[:, r0, 2] = 1.0
            A[:, r0, 6] = -ui * xi
            A[:, r0, 7] = -ui * yi
            rhs[:, r0, 0] = ui

            A[:, r1, 3] = xi
            A[:, r1, 4] = yi
            A[:, r1, 5] = 1.0
            A[:, r1, 6] = -vi * xi
            A[:, r1, 7] = -vi * yi
            rhs[:, r1, 0] = vi

        h_vec = torch.linalg.solve(A, rhs).squeeze(-1)  # [B, 8]
        ones = torch.ones(b, 1, device=device, dtype=torch.float32)
        H = torch.cat([h_vec, ones], dim=1).view(b, 3, 3)

        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid_hom = torch.stack([gx, gy, torch.ones_like(gx)], dim=-1).view(1, h * w, 3).expand(b, -1, -1)
        warped = torch.bmm(grid_hom, H.transpose(1, 2))
        denom = torch.clamp(warped[..., 2:3], min=1e-4)
        grid = (warped[..., :2] / denom).view(b, h, w, 2)

        out = F.grid_sample(xf, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out.to(orig_dtype)

    def _apply_blur(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        if scale <= 1e-4:
            return x
        orig_dtype = x.dtype
        xf = x.float()
        b, c, h, w = xf.shape
        device = xf.device

        coords = torch.arange(-2, 3, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")

        # Per-sample Gaussian or directional motion blur
        sigmas = (0.2 + torch.rand(b, device=device) * max(0.05, self.blur_max_sigma * scale)).view(b, 1, 1)
        angles = torch.rand(b, device=device) * math.pi
        is_motion = (torch.rand(b, device=device) < 0.35).view(b, 1, 1)

        gauss_k = torch.exp(-(gx.unsqueeze(0) ** 2 + gy.unsqueeze(0) ** 2) / (2.0 * sigmas ** 2))
        gauss_k = gauss_k / gauss_k.sum(dim=(1, 2), keepdim=True)

        # Directional motion kernel via rotated coordinate distance
        ca = torch.cos(angles).view(b, 1, 1)
        sa = torch.sin(angles).view(b, 1, 1)
        u = gx.unsqueeze(0) * ca + gy.unsqueeze(0) * sa
        v = -gx.unsqueeze(0) * sa + gy.unsqueeze(0) * ca
        motion_k = torch.exp(-(v ** 2) / 0.35 - (u ** 2) / (2.0 * (sigmas + 0.5) ** 2))
        motion_k = motion_k / motion_k.sum(dim=(1, 2), keepdim=True)

        kernels = torch.where(is_motion, motion_k, gauss_k)  # [B, 5, 5]
        # Apply per-sample grouped conv2d across B*C
        kernels_rep = kernels.unsqueeze(1).expand(b, c, 5, 5).reshape(b * c, 1, 5, 5)
        xf_grouped = xf.reshape(1, b * c, h, w)
        blurred = F.conv2d(xf_grouped, kernels_rep, padding=2, groups=b * c)
        return blurred.view(b, c, h, w).to(orig_dtype)

    def _apply_color_illumination(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        if scale <= 1e-4:
            return x
        orig_dtype = x.dtype
        xf = x.float()
        b, _, h, w = xf.shape
        device = xf.device

        # Contrast & brightness
        contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.18 * scale)
        brightness = (torch.rand(b, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.10 * scale)
        xf = (xf - 0.5) * contrast + 0.5 + brightness

        # Slight RGB white-balance shift + Night Light / True Tone warm-cool temperature tint
        rgb_gain = 1.0 + (torch.rand(b, 3, 1, 1, device=device) * 2.0 - 1.0) * (0.06 * scale)
        temp_shift = (torch.rand(b, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.10 * scale)
        temp_vec = torch.cat([1.0 + temp_shift, torch.ones_like(temp_shift), 1.0 - temp_shift], dim=1)
        xf = xf * rgb_gain * temp_vec

        # Gamma correction (clamp base >= 1e-4 for stable gradients)
        gamma = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.18 * scale)
        xf = torch.clamp(xf, min=1e-4, max=1.0).pow(gamma)

        # Smooth 2D uneven screen illumination / vignetting
        ys = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
        xs = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
        gx = (torch.rand(b, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.08 * scale)
        gy = (torch.rand(b, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.08 * scale)
        vig = (torch.rand(b, 1, 1, 1, device=device)) * (0.10 * scale)
        illum = 1.0 + gx * xs + gy * ys - vig * (xs * xs + ys * ys)
        return torch.clamp(xf * illum, 0.0, 1.0).to(orig_dtype)

    def _apply_noise(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        if scale <= 1e-4:
            return x
        std = torch.rand(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype) * (self.noise_max_std * scale)
        noise = torch.randn_like(x) * std
        return torch.clamp(x + noise, 0.0, 1.0)

    def _apply_moire(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        if scale <= 1e-4:
            return x
        orig_dtype = x.dtype
        xf = x.float()
        b, _, h, w = xf.shape
        device = xf.device

        ys = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, h, 1)
        xs = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, w)

        freq1 = (18.0 + torch.rand(b, 1, 1, 1, device=device) * 34.0) * 2.0 * math.pi
        theta1 = torch.rand(b, 1, 1, 1, device=device) * math.pi
        phase1 = torch.rand(b, 1, 1, 1, device=device) * 2.0 * math.pi
        amp = (0.35 + 0.65 * torch.rand(b, 1, 1, 1, device=device)) * (self.moire_max_amp * scale)

        proj1 = xs * torch.cos(theta1) + ys * torch.sin(theta1)

        if self.simple_moire:
            wave = torch.sin(freq1 * proj1 + phase1).expand(b, 3, h, w)
        else:
            # Slight curvature + dual interference + RGB subpixel phase shift
            warp = 0.015 * torch.sin(2.0 * math.pi * (xs + ys))
            freq2 = (22.0 + torch.rand(b, 1, 1, 1, device=device) * 30.0) * 2.0 * math.pi
            theta2 = theta1 + (0.25 + torch.rand(b, 1, 1, 1, device=device) * 1.1)
            proj2 = xs * torch.cos(theta2) + ys * torch.sin(theta2)
            rgb_shift = torch.tensor([0.0, 0.7, 1.4], device=device).view(1, 3, 1, 1)
            w1 = torch.sin(freq1 * (proj1 + warp) + phase1 + rgb_shift)
            w2 = torch.sin(freq2 * proj2 + phase1 * 0.5 - rgb_shift * 0.6)
            wave = 0.6 * w1 + 0.4 * w2

        return torch.clamp(xf + amp * wave, 0.0, 1.0).to(orig_dtype)

    def _apply_post_watermark_annotations(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        """Overlay differentiable handwriting strokes, highlighter strips, and small redaction boxes."""
        if scale <= 1e-4 or self.annotation_prob <= 0.0:
            return x
        orig_dtype = x.dtype
        xf = x.float()
        b, _, h, w = xf.shape
        device = xf.device

        ys = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, h, 1)
        xs = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, w)

        # Sample per-item gate so unannotated tiles remain untouched
        active = (torch.rand(b, 1, 1, 1, device=device) < (self.annotation_prob * min(1.0, scale + 0.25))).float()

        # 1. Pen-stroke handwriting / answer scribble band (blue/red/dark ink)
        y_center = 0.15 + 0.7 * torch.rand(b, 1, 1, 1, device=device)
        slope = (torch.rand(b, 1, 1, 1, device=device) * 2.0 - 1.0) * 0.25
        freq = 16.0 + torch.rand(b, 1, 1, 1, device=device) * 24.0
        stroke_curve = y_center + slope * (xs - 0.5) + 0.045 * torch.sin(freq * xs)
        stroke_mask = torch.exp(-((ys - stroke_curve) ** 2) / (2.0 * (0.008 ** 2)))
        x_span = ((xs > 0.12) & (xs < 0.88)).float()
        pen_alpha = 0.85 * stroke_mask * x_span
        pen_palette = torch.tensor(
            [[0.10, 0.25, 0.72], [0.75, 0.12, 0.16], [0.12, 0.14, 0.18]],
            device=device,
            dtype=torch.float32,
        )
        pen_idx = torch.randint(0, 3, (b,), device=device)
        pen_color = pen_palette[pen_idx].view(b, 3, 1, 1)

        # 2. Translucent yellow/cyan highlighter strip
        hl_y0 = 0.15 + 0.6 * torch.rand(b, 1, 1, 1, device=device)
        hl_h = 0.06 + 0.05 * torch.rand(b, 1, 1, 1, device=device)
        hl_x0 = 0.08 + 0.25 * torch.rand(b, 1, 1, 1, device=device)
        hl_w = 0.35 + 0.30 * torch.rand(b, 1, 1, 1, device=device)
        hl_mask = (
            (ys >= hl_y0) & (ys <= hl_y0 + hl_h) & (xs >= hl_x0) & (xs <= hl_x0 + hl_w)
        ).float()
        hl_alpha = (0.24 + 0.12 * torch.rand(b, 1, 1, 1, device=device)) * hl_mask * (
            torch.rand(b, 1, 1, 1, device=device) < 0.65
        ).float()
        hl_color = torch.tensor([0.98, 0.94, 0.22], device=device).view(1, 3, 1, 1)

        # 3. Small dark blackout/redaction patch (<= ~10% of tile area)
        rd_y0 = 0.15 + 0.6 * torch.rand(b, 1, 1, 1, device=device)
        rd_x0 = 0.15 + 0.55 * torch.rand(b, 1, 1, 1, device=device)
        rd_mask = (
            (ys >= rd_y0) & (ys <= rd_y0 + 0.14) & (xs >= rd_x0) & (xs <= rd_x0 + 0.24)
        ).float()
        rd_alpha = 0.92 * rd_mask * (torch.rand(b, 1, 1, 1, device=device) < 0.40).float()
        rd_color = torch.tensor([0.08, 0.09, 0.11], device=device).view(1, 3, 1, 1)

        out = xf * (1.0 - active * hl_alpha) + hl_color * (active * hl_alpha)
        out = out * (1.0 - active * pen_alpha) + pen_color * (active * pen_alpha)
        out = out * (1.0 - active * rd_alpha) + rd_color * (active * rd_alpha)
        return torch.clamp(out, 0.0, 1.0).to(orig_dtype)

    def _apply_glare_and_shadow(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        """Simulate monitor specular lamp reflection (glare hotspot) and ambient shadow falloff."""
        if scale <= 1e-4 or self.glare_prob <= 0.0:
            return x
        orig_dtype = x.dtype
        xf = x.float()
        b, _, h, w = xf.shape
        device = xf.device

        active = (torch.rand(b, 1, 1, 1, device=device) < (self.glare_prob * scale)).float()
        ys = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, h, 1)
        xs = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, w)

        cx = torch.rand(b, 1, 1, 1, device=device)
        cy = torch.rand(b, 1, 1, 1, device=device)
        sigma = 0.14 + 0.16 * torch.rand(b, 1, 1, 1, device=device)
        dist_sq = (xs - cx) ** 2 + (ys - cy) ** 2
        blob = torch.exp(-dist_sq / (2.0 * sigma ** 2))

        is_glare = (torch.rand(b, 1, 1, 1, device=device) < 0.7).float()
        glare_amp = (0.18 + 0.28 * torch.rand(b, 1, 1, 1, device=device)) * scale
        shadow_amp = (0.12 + 0.18 * torch.rand(b, 1, 1, 1, device=device)) * scale

        out = xf + active * is_glare * glare_amp * blob - active * (1.0 - is_glare) * shadow_amp * blob
        return torch.clamp(out, 0.0, 1.0).to(orig_dtype)

    def _apply_resampling(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        """Simulate messaging-app (WhatsApp/Telegram) downscale->upscale resolution loss."""
        if scale <= 1e-4:
            return x
        orig_dtype = x.dtype
        xf = x.float()
        _, _, h, w = xf.shape
        min_s = max(0.35, min(1.0, 1.0 - (1.0 - self.resample_min_scale) * scale))
        factor = float(min_s + torch.rand((), device=xf.device).item() * (1.0 - min_s))
        if factor >= 0.995:
            return x
        dh = max(32, int(round(h * factor)))
        dw = max(32, int(round(w * factor)))
        down = F.interpolate(xf, size=(dh, dw), mode="bilinear", align_corners=False)
        up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
        return torch.clamp(up, 0.0, 1.0).to(orig_dtype)

    def _apply_chroma_channel_attack(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        """Simulate 4:2:0 chroma subsampling + low-frequency LCD rainbow chroma moire + desaturation.

        Forces the encoder to embed watermark energy into luminance (Y) rather than relying purely
        on fragile RGB chroma differences destroyed by real phone cameras and LCD subpixel moire.
        """
        if scale <= 1e-4:
            return x
        orig_dtype = x.dtype
        xf = x.float()
        b, _, h, w = xf.shape
        device = xf.device

        r, g, bl = xf[:, 0:1], xf[:, 1:2], xf[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * bl
        cb = -0.168736 * r - 0.331264 * g + 0.5 * bl
        cr = 0.5 * r - 0.418688 * g - 0.081312 * bl

        # 4:2:0 (or 4:1:1 under high scale) chroma subsampling
        sub = 4 if (scale > 0.65 and torch.rand(()).item() < 0.45) else 2
        ch_h, ch_w = max(8, h // sub), max(8, w // sub)
        cb = F.interpolate(F.interpolate(cb, size=(ch_h, ch_w), mode="bilinear", align_corners=False), size=(h, w), mode="bilinear", align_corners=False)
        cr = F.interpolate(F.interpolate(cr, size=(ch_h, ch_w), mode="bilinear", align_corners=False), size=(h, w), mode="bilinear", align_corners=False)

        # Low-frequency diagonal LCD rainbow moire bands (2..8 cycles/tile) in chroma channels
        ys = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, h, 1)
        xs = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, w)
        freq = (2.0 + torch.rand(b, 1, 1, 1, device=device) * 6.0) * 2.0 * math.pi
        theta = torch.rand(b, 1, 1, 1, device=device) * math.pi
        phase = torch.rand(b, 1, 1, 1, device=device) * 2.0 * math.pi
        proj = xs * torch.cos(theta) + ys * torch.sin(theta)
        c_amp = (0.35 + 0.65 * torch.rand(b, 1, 1, 1, device=device)) * (self.chroma_moire_max_amp * scale)
        cb = cb + c_amp * torch.sin(freq * proj + phase)
        cr = cr + c_amp * torch.cos(freq * proj + phase + 0.9)

        # Random chroma attenuation (down to 0.25x) so luma must carry the watermark
        sat = 1.0 - torch.rand(b, 1, 1, 1, device=device) * (0.75 * scale)
        cb = cb * sat
        cr = cr * sat

        r_out = y + 1.402 * cr
        g_out = y - 0.344136 * cb - 0.714136 * cr
        b_out = y + 1.772 * cb
        return torch.clamp(torch.cat([r_out, g_out, b_out], dim=1), 0.0, 1.0).to(orig_dtype)

    def forward(self, x: torch.Tensor, intensity: float | None = None) -> torch.Tensor:
        scale = self.intensity if intensity is None else float(max(0.0, min(1.0, intensity)))
        if scale <= 0.0:
            return x

        num_enabled = sum(
            [
                self.enable_annotation,
                self.enable_perspective,
                self.enable_moire,
                self.enable_glare,
                self.enable_color,
                self.enable_blur,
                self.enable_noise,
                self.enable_resample,
                self.enable_jpeg,
            ]
        )
        stochastic = self.training and num_enabled >= 4

        out = x
        if self.enable_annotation:
            out = self._apply_post_watermark_annotations(out, scale)
        if self.enable_perspective and (not stochastic or torch.rand(()).item() < 0.65):
            out = self._apply_perspective(out, scale)
        if self.enable_moire and (not stochastic or torch.rand(()).item() < 0.65):
            out = self._apply_moire(out, scale)
        if self.enable_chroma_subsample and (not stochastic or torch.rand(()).item() < 0.75):
            out = self._apply_chroma_channel_attack(out, scale)
        if self.enable_glare:
            out = self._apply_glare_and_shadow(out, scale)
        if self.enable_color:
            out = self._apply_color_illumination(out, scale)
        if self.enable_blur and (not stochastic or torch.rand(()).item() < 0.75):
            out = self._apply_blur(out, scale)
        if self.enable_noise:
            out = self._apply_noise(out, scale)
        if self.enable_resample and (not stochastic or torch.rand(()).item() < 0.60):
            out = self._apply_resampling(out, scale)
        if self.enable_jpeg and (not stochastic or torch.rand(()).item() < 0.80):
            b = out.shape[0]
            q_low = max(float(self.jpeg_min_quality), float(self.jpeg_max_quality) - (self.jpeg_max_quality - self.jpeg_min_quality) * scale)
            qualities = q_low + torch.rand(b, device=out.device, dtype=torch.float32) * (float(self.jpeg_max_quality) - q_low)
            out = self.diff_jpeg(out, qualities)
        return out
