"""Adaptive multi-pass forensic scanner and capture quality diagnostics for poor screen photos."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Callable

import cv2
import numpy as np

from .tiling import ForensicDecodeResult, decode_tiled_page


@dataclass
class CaptureQualityReport:
    sharpness_score: float
    glare_ratio: float
    dark_shadow_ratio: float
    color_cast_delta: float
    overall_scan_grade: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_capture_quality(rectified_rgb: np.ndarray) -> CaptureQualityReport:
    """Measure focus sharpness, specular glare, shadow crush, and color-temperature cast."""
    gray = cv2.cvtColor(rectified_rgb, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    # Clipped highlight pixels (monitor glare / reflection)
    glare_ratio = float(np.mean(np.min(rectified_rgb, axis=2) >= 252))
    # Crushed dark shadow pixels
    dark_ratio = float(np.mean(gray <= 35))

    # 90th-percentile RGB channel spread captures Night Light / True Tone / ambient tint
    p90 = np.percentile(rectified_rgb, 90, axis=(0, 1))
    color_cast_delta = float(np.max(p90) - np.min(p90))

    warnings: list[str] = []
    if sharpness < 35.0:
        warnings.append("Düşük netlik / odak bulanıklığı tespit edildi")
    if glare_ratio > 0.08:
        warnings.append("Ekranda yüksek ışık parlaması (glare) tespit edildi")
    if dark_ratio > 0.25:
        warnings.append("Belge genelinde koyu gölge veya düşük pozlama mevcut")
    if color_cast_delta > 18.0:
        warnings.append("Belirgin renk sıcaklığı kayması (Gece Işığı / True Tone) tespit edildi")

    if sharpness < 25.0:
        grade = "POOR_BLURRY"
    elif glare_ratio > 0.15 or dark_ratio > 0.35:
        grade = "POOR_GLARE_OR_DARK"
    elif warnings:
        grade = "FAIR"
    else:
        grade = "GOOD"

    return CaptureQualityReport(
        sharpness_score=round(sharpness, 2),
        glare_ratio=round(glare_ratio, 4),
        dark_shadow_ratio=round(dark_ratio, 4),
        color_cast_delta=round(color_cast_delta, 2),
        overall_scan_grade=grade,
        warnings=warnings,
    )


def normalize_paper_white_balance(rgb: np.ndarray, target_white: float = 246.0) -> np.ndarray:
    """Rescale R, G, B channels from the 90th-percentile paper estimate to neutral off-white."""
    arr = rgb.astype(np.float32)
    p90 = np.maximum(np.percentile(arr, 90, axis=(0, 1)), 20.0)
    gains = target_white / p90
    balanced = arr * gains.reshape(1, 1, 3)
    return np.clip(np.round(balanced), 0, 255).astype(np.uint8)


def normalize_illumination(rgb: np.ndarray, target_white: float = 246.0) -> np.ndarray:
    """Flatten uneven monitor lighting, vignetting, and shadows using local background estimation."""
    arr = rgb.astype(np.float32)
    bg = cv2.GaussianBlur(arr, (101, 101), 0)
    flat = (arr / np.maximum(bg, 25.0)) * target_white
    return np.clip(np.round(flat), 0, 255).astype(np.uint8)


def apply_unsharp_deblur(rgb: np.ndarray, amount: float = 0.75) -> np.ndarray:
    """Mild unsharp masking to accentuate defocused mid-frequency watermark patterns."""
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.2)
    sharp = cv2.addWeighted(rgb, 1.0 + amount, blurred, -amount, 0.0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def apply_clahe_luma(rgb: np.ndarray) -> np.ndarray:
    """Apply gentle LAB L-channel CLAHE for dim or low-contrast screen photos."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)


def shift_image(rgb: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate image by (dx, dy) pixels with border replication to compensate corner jitter."""
    h, w = rgb.shape[:2]
    mat = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    return cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def adaptive_deep_scan(
    rectified_rgb: np.ndarray,
    block_decoder_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 256,
    enable_phase_search: bool = True,
    enable_deep_scan: bool = True,
) -> tuple[ForensicDecodeResult, str, CaptureQualityReport]:
    """Run primary decode; if CRC fails and deep scan is enabled, try ordered restoration passes."""
    t_start = time.perf_counter()
    quality = assess_capture_quality(rectified_rgb)

    pass0 = decode_tiled_page(
        rectified_rgb=rectified_rgb,
        block_decoder_fn=block_decoder_fn,
        tile_size=tile_size,
        enable_phase_search=enable_phase_search,
        occlusion_aware=True,
    )
    if pass0.crc_valid or not enable_deep_scan:
        return pass0, "primary_raw", quality

    wb = normalize_paper_white_balance(rectified_rgb)
    illum = normalize_illumination(rectified_rgb)
    candidates: list[tuple[str, np.ndarray]] = [
        ("paper_white_balance", wb),
        ("illumination_normalized", illum),
        ("unsharp_deblur", apply_unsharp_deblur(wb)),
        ("clahe_contrast", apply_clahe_luma(rectified_rgb)),
        ("rotated_180", cv2.rotate(rectified_rgb, cv2.ROTATE_180)),
        ("rotated_180_normalized", cv2.rotate(illum, cv2.ROTATE_180)),
    ]
    for dx, dy in [(-8, 0), (8, 0), (0, -8), (0, 8), (-16, -16), (16, 16)]:
        candidates.append((f"micro_shift_({dx},{dy})", shift_image(rectified_rgb, dx, dy)))

    for pass_name, img_cand in candidates:
        cand_res = decode_tiled_page(
            rectified_rgb=img_cand,
            block_decoder_fn=block_decoder_fn,
            tile_size=tile_size,
            enable_phase_search=enable_phase_search,
            occlusion_aware=True,
        )
        if cand_res.crc_valid and cand_res.session_id is not None:
            cand_res.elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return cand_res, pass_name, quality

    pass0.elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return pass0, "all_passes_exhausted", quality
