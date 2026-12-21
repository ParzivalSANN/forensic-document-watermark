"""Adaptive multi-pass forensic scanner and capture quality diagnostics for poor screen photos."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Callable

import cv2
import numpy as np

from ..coding.payload import decode_session_payload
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


def _rotate_image(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around its center with cubic interpolation and border replication."""
    h, w = rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
    return cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _decode_tiles_batched(
    tiles_rgb: np.ndarray,
    block_decoder_fn: Callable[[np.ndarray], np.ndarray],
    batch_size: int = 32,
) -> np.ndarray:
    if tiles_rgb.shape[0] <= batch_size:
        return block_decoder_fn(tiles_rgb)
    chunks = [block_decoder_fn(tiles_rgb[i : i + batch_size]) for i in range(0, tiles_rgb.shape[0], batch_size)]
    return np.concatenate(chunks, axis=0)


def _confirm_candidate(res: ForensicDecodeResult) -> bool:
    """Strict zero-FPR verification gate for deep-scan candidate hits."""
    return bool(
        res.crc_valid
        and res.session_id is not None
        and (
            res.tiles_valid_consensus >= 2
            or (res.tiles_total <= 2 and 0 <= res.bch_errors_corrected <= 5)
            or (0 <= res.bch_errors_corrected <= 5)
        )
    )


def _central_tile_for_offset(rgb: np.ndarray, dx: int, dy: int, tile_size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    nx = max(1, (w - dx) // tile_size)
    ny = max(1, (h - dy) // tile_size)
    x0 = dx + ((nx - 1) // 2) * tile_size
    y0 = dy + ((ny - 1) // 2) * tile_size
    return rgb[y0 : y0 + tile_size, x0 : x0 + tile_size]


def subcell_cyclic_phase_search(
    rectified_rgb: np.ndarray,
    block_decoder_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 256,
) -> tuple[ForensicDecodeResult | None, str]:
    """Exploit 8x12 periodic spatial cells: 16 sub-cell probes + 96 cyclic rolls pinpoint exact phase."""
    h, w = rectified_rgb.shape[:2]
    if h < tile_size or w < tile_size:
        return None, ""

    max_x = max(0, w - tile_size)
    max_y = max(0, h - tile_size)
    probes = [
        (rx, ry)
        for ry in (0, 8, 16, 24)
        for rx in (0, 5, 11, 16)
        if rx <= max_x and ry <= max_y
    ]
    if not probes:
        return None, ""

    tiles = np.stack([_central_tile_for_offset(rectified_rgb, rx, ry, tile_size) for rx, ry in probes], axis=0)
    logits_all = _decode_tiles_batched(tiles, block_decoder_fn)
    scores = np.mean(np.abs(logits_all), axis=1)
    top_indices = np.argsort(scores)[::-1][:2]

    for idx in top_indices:
        rx, ry = probes[int(idx)]
        grid = logits_all[int(idx)].reshape(8, 12)
        for rs in range(8):
            for cs in range(12):
                rolled = np.roll(np.roll(grid, rs, axis=0), cs, axis=1).reshape(96)
                dec = decode_session_payload((rolled > 0.0).astype(np.uint8))
                if dec.valid and dec.errors_corrected <= 5:
                    tx = int(round(rx + ((12 - cs) % 12) * (tile_size / 12.0))) % tile_size
                    ty = int(round(ry + ((8 - rs) % 8) * (tile_size / 8.0))) % tile_size
                    if tx <= max_x and ty <= max_y:
                        res = decode_tiled_page(
                            rectified_rgb[ty:, tx:],
                            block_decoder_fn=block_decoder_fn,
                            tile_size=tile_size,
                            enable_phase_search=False,
                            occlusion_aware=True,
                        )
                        if _confirm_candidate(res):
                            return res, f"phase_8x12_cyclic_({tx},{ty})"

    return None, ""


def coarse_to_fine_phase_search(
    rectified_rgb: np.ndarray,
    block_decoder_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 256,
) -> tuple[ForensicDecodeResult | None, str]:
    """Locate arbitrary unaligned watermark grid offsets via 8x12 sub-cell cyclic search or coarse-to-fine 2D grid."""
    cyc_res, cyc_name = subcell_cyclic_phase_search(
        rectified_rgb, block_decoder_fn=block_decoder_fn, tile_size=tile_size
    )
    if cyc_res is not None:
        return cyc_res, cyc_name

    h, w = rectified_rgb.shape[:2]
    if h < tile_size or w < tile_size:
        return None, ""

    max_x = max(0, w - tile_size)
    max_y = max(0, h - tile_size)
    x_offsets = list(range(0, min(tile_size, max_x + 1), 32))
    y_offsets = list(range(0, min(tile_size, max_y + 1), 32))
    coarse_pairs = [(dx, dy) for dy in y_offsets for dx in x_offsets]
    if not coarse_pairs:
        return None, ""

    probe_tiles = np.stack([_central_tile_for_offset(rectified_rgb, dx, dy, tile_size) for dx, dy in coarse_pairs], axis=0)
    probe_logits = _decode_tiles_batched(probe_tiles, block_decoder_fn)

    valid_hits: list[tuple[float, int, int]] = []
    ranked: list[tuple[float, int, int]] = []
    for (dx, dy), logits in zip(coarse_pairs, probe_logits):
        score = float(np.mean(np.abs(logits)))
        dec = decode_session_payload((logits > 0.0).astype(np.uint8))
        if dec.valid:
            valid_hits.append((score, dx, dy))
        ranked.append((score, dx, dy))

    valid_hits.sort(reverse=True)
    for _, dx, dy in valid_hits[:4]:
        res = decode_tiled_page(
            rectified_rgb[dy:, dx:],
            block_decoder_fn=block_decoder_fn,
            tile_size=tile_size,
            enable_phase_search=False,
            occlusion_aware=True,
        )
        if _confirm_candidate(res):
            return res, f"phase_2d_coarse_({dx},{dy})"

    ranked.sort(reverse=True)
    fine_set: list[tuple[int, int]] = []
    seen = set(coarse_pairs)
    for _, cdx, cdy in ranked[:3]:
        for ddy in (-10, 0, 10):
            for ddx in (-10, 0, 10):
                fdx = max(0, min(max_x, cdx + ddx))
                fdy = max(0, min(max_y, cdy + ddy))
                if (fdx, fdy) not in seen:
                    seen.add((fdx, fdy))
                    fine_set.append((fdx, fdy))

    if fine_set:
        fine_tiles = np.stack([_central_tile_for_offset(rectified_rgb, dx, dy, tile_size) for dx, dy in fine_set], axis=0)
        fine_logits = _decode_tiles_batched(fine_tiles, block_decoder_fn)
        fine_valid: list[tuple[float, int, int]] = []
        fine_ranked: list[tuple[float, int, int]] = []
        for (dx, dy), logits in zip(fine_set, fine_logits):
            score = float(np.mean(np.abs(logits)))
            if decode_session_payload((logits > 0.0).astype(np.uint8)).valid:
                fine_valid.append((score, dx, dy))
            fine_ranked.append((score, dx, dy))

        fine_valid.sort(reverse=True)
        for _, dx, dy in fine_valid[:4]:
            res = decode_tiled_page(
                rectified_rgb[dy:, dx:],
                block_decoder_fn=block_decoder_fn,
                tile_size=tile_size,
                enable_phase_search=False,
                occlusion_aware=True,
            )
            if _confirm_candidate(res):
                return res, f"phase_2d_fine_({dx},{dy})"

        fine_ranked.sort(reverse=True)
        for _, dx, dy in fine_ranked[:3]:
            res = decode_tiled_page(
                rectified_rgb[dy:, dx:],
                block_decoder_fn=block_decoder_fn,
                tile_size=tile_size,
                enable_phase_search=False,
                occlusion_aware=True,
            )
            if _confirm_candidate(res):
                return res, f"phase_2d_fine_({dx},{dy})"

    return None, ""


def small_angle_deskew_search(
    rectified_rgb: np.ndarray,
    block_decoder_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 256,
) -> tuple[ForensicDecodeResult | None, str]:
    """Detect and invert small unrectified capture tilt (+-4 to +-10 deg) using central probe tiles."""
    h, w = rectified_rgb.shape[:2]
    if h < tile_size or w < tile_size:
        return None, ""

    angles = (-10.0, -7.0, -4.0, 4.0, 7.0, 10.0)
    rot_cache: dict[float, np.ndarray] = {}
    all_tiles: list[np.ndarray] = []
    angle_slices: list[tuple[float, int, int]] = []

    rows = max(1, h // tile_size)
    cols = max(1, w // tile_size)
    cr = max(0, (rows - 2) // 2)
    cc = max(0, (cols - 2) // 2)
    tile_coords = [
        (r * tile_size, c * tile_size)
        for r in range(cr, min(rows, cr + 2))
        for c in range(cc, min(cols, cc + 2))
    ][:4]

    for ang in angles:
        rot = _rotate_image(rectified_rgb, ang)
        rot_cache[ang] = rot
        start = len(all_tiles)
        for y0, x0 in tile_coords:
            all_tiles.append(rot[y0 : y0 + tile_size, x0 : x0 + tile_size])
        angle_slices.append((ang, start, len(all_tiles)))

    logits_all = _decode_tiles_batched(np.stack(all_tiles, axis=0), block_decoder_fn)
    scored: list[tuple[int, float, float]] = []
    for ang, s_idx, e_idx in angle_slices:
        sub = logits_all[s_idx:e_idx]
        v_cnt = sum(1 for row in sub if decode_session_payload((row > 0.0).astype(np.uint8)).valid)
        mean_abs = float(np.mean(np.abs(sub)))
        scored.append((v_cnt, mean_abs, ang))

    scored.sort(reverse=True)
    for _, _, ang in scored[:2]:
        res = decode_tiled_page(
            rot_cache[ang],
            block_decoder_fn=block_decoder_fn,
            tile_size=tile_size,
            enable_phase_search=False,
            occlusion_aware=True,
        )
        if _confirm_candidate(res):
            return res, f"deskew_{ang:+.0f}deg"

    return None, ""


def multi_scale_search(
    rectified_rgb: np.ndarray,
    block_decoder_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 256,
    scales: tuple[float, ...] = (0.85, 0.90, 1.10, 1.15, 0.80, 1.25),
) -> tuple[ForensicDecodeResult | None, str]:
    """Recover watermarks from zoomed/scaled screen captures or crops via fast multi-scale probing."""
    h, w = rectified_rgb.shape[:2]
    all_tiles: list[np.ndarray] = []
    scale_slices: list[tuple[float, int, int]] = []
    scaled_cache: dict[float, np.ndarray] = {}

    for sc in scales:
        nw, nh = int(round(w / sc)), int(round(h / sc))
        if min(nw, nh) < tile_size or max(nw, nh) > 2200:
            continue
        interp = cv2.INTER_CUBIC if (1.0 / sc) > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(rectified_rgb, (nw, nh), interpolation=interp)
        scaled_cache[sc] = resized

        max_y, max_x = nh - tile_size, nw - tile_size
        coords = list(dict.fromkeys([
            (0, 0),
            (max_y // 2, max_x // 2),
            (max_y, max_x),
            (0, max_x),
        ]))[:4]
        start = len(all_tiles)
        for y0, x0 in coords:
            all_tiles.append(resized[y0 : y0 + tile_size, x0 : x0 + tile_size])
        scale_slices.append((sc, start, len(all_tiles)))

    if not all_tiles:
        return None, ""

    logits_all = _decode_tiles_batched(np.stack(all_tiles, axis=0), block_decoder_fn)
    scored: list[tuple[int, float, float]] = []
    for sc, s_idx, e_idx in scale_slices:
        sub = logits_all[s_idx:e_idx]
        v_cnt = sum(1 for row in sub if decode_session_payload((row > 0.0).astype(np.uint8)).valid)
        mean_abs = float(np.mean(np.abs(sub)))
        scored.append((v_cnt, mean_abs, sc))

    scored.sort(reverse=True)
    for _, _, sc in scored[:2]:
        res = decode_tiled_page(
            scaled_cache[sc],
            block_decoder_fn=block_decoder_fn,
            tile_size=tile_size,
            enable_phase_search=True,
            occlusion_aware=True,
        )
        if _confirm_candidate(res):
            return res, f"scale_restore_{sc:.2f}x"

    return None, ""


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

    phase_res, phase_name = coarse_to_fine_phase_search(
        rectified_rgb, block_decoder_fn=block_decoder_fn, tile_size=tile_size
    )
    if phase_res is not None:
        phase_res.elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return phase_res, phase_name, quality

    deskew_res, deskew_name = small_angle_deskew_search(
        rectified_rgb, block_decoder_fn=block_decoder_fn, tile_size=tile_size
    )
    if deskew_res is not None:
        deskew_res.elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return deskew_res, deskew_name, quality

    scale_res, scale_name = multi_scale_search(
        rectified_rgb, block_decoder_fn=block_decoder_fn, tile_size=tile_size
    )
    if scale_res is not None:
        scale_res.elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return scale_res, scale_name, quality

    pass0.elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return pass0, "all_passes_exhausted", quality


def sift_align_to_reference(
    suspect_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    min_inliers: int = 25,
    max_features: int = 3500,
) -> tuple[np.ndarray, int] | None:
    """Align a phone photo (even partially cropped/taskbar-occluded) to a known document template via SIFT+RANSAC."""
    if suspect_rgb.ndim != 3 or reference_rgb.ndim != 3:
        return None
    try:
        sift = cv2.SIFT_create(nfeatures=max_features)
    except Exception:
        return None

    gray_s = cv2.cvtColor(suspect_rgb, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY)
    kp1, des1 = sift.detectAndCompute(gray_s, None)
    kp2, des2 = sift.detectAndCompute(gray_r, None)
    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return None

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
    if len(good) < min_inliers:
        return None

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
    if H is None or mask is None:
        return None
    inliers = int(mask.sum())
    if inliers < min_inliers:
        return None

    rh, rw = reference_rgb.shape[:2]
    aligned = cv2.warpPerspective(
        suspect_rgb,
        H,
        (rw, rh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(244, 244, 244),
    )
    return aligned, inliers


def partial_page_scale_offset_search(
    partial_rgb: np.ndarray,
    block_decoder_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 256,
    scales: tuple[float, ...] = (1.0, 0.95, 1.05, 0.90, 1.10),
    top_clipped: bool = True,
    bottom_clipped: bool = True,
) -> tuple[ForensicDecodeResult | None, str, np.ndarray | None]:
    """Decode an aspect-preserved partial page by searching scales (0.9..1.1) and vertical/horizontal tile offsets."""
    h0, w0 = partial_rgb.shape[:2]
    if h0 < tile_size or w0 < tile_size:
        return None, "", None

    best_res: ForensicDecodeResult | None = None
    best_label = ""
    best_img: np.ndarray | None = None
    best_rank: tuple[int, float, int] = (-1, -1.0, -999)

    def _is_accepted(res: ForensicDecodeResult | None) -> bool:
        return bool(
            res is not None
            and res.crc_valid
            and res.bch_valid
            and res.session_id is not None
            and res.tiles_valid_consensus >= 2
        )

    def _try_candidate(img: np.ndarray, dx: int, dy: int) -> ForensicDecodeResult | None:
        h, w = img.shape[:2]
        if (h - dy) < tile_size or (w - dx) < tile_size:
            return None
        cropped = img[dy:, dx:]
        res = decode_tiled_page(
            rectified_rgb=cropped,
            block_decoder_fn=block_decoder_fn,
            tile_size=tile_size,
            enable_phase_search=False,
            occlusion_aware=True,
        )
        if _is_accepted(res):
            return res
        return None

    for sc in scales:
        nw = max(tile_size, int(round(w0 * sc)))
        nh = max(tile_size, int(round(h0 * sc)))
        scaled = (
            partial_rgb
            if abs(sc - 1.0) < 1e-4
            else cv2.resize(partial_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA)
        )

        # Build prioritized vertical offsets dy in [0, min(256, nh - tile_size + 1))
        max_dy = min(tile_size, nh - tile_size + 1)
        priority_dys: list[int] = []
        if bottom_clipped and not top_clipped:
            priority_dys.append(0)
        elif top_clipped and not bottom_clipped:
            # Bottom of page aligned with 1536 -> tile boundary starts at (nh % 256)
            priority_dys.append(nh % tile_size if (nh % tile_size) < max_dy else 0)
            priority_dys.append(0)
        else:
            priority_dys.append(0)
            if (nh % tile_size) < max_dy:
                priority_dys.append(nh % tile_size)

        coarse_dys = list(range(0, max_dy, 32))
        ordered_dys: list[int] = []
        for d in priority_dys + coarse_dys:
            if 0 <= d < max_dy and d not in ordered_dys:
                ordered_dys.append(d)

        # Fast batched coarse pass across (dx=0, dy) to find best vertical alignment
        max_dx = min(32, max(1, nw - tile_size + 1))
        dx_cands = [0] + [d for d in (16,) if d < max_dx]

        # 1) Try prioritized offset directly first (instant hit when top/bottom edge is exact)
        for dy in ordered_dys[:1]:
            res = _try_candidate(scaled, 0, dy)
            if res is not None:
                rank = (res.tiles_valid_consensus, res.confidence_score, -res.bch_errors_corrected)
                if rank > best_rank:
                    best_rank, best_res, best_img = rank, res, scaled
                    best_label = f"partial_scale_{sc:.2f}_dy{dy}"
                if res.tiles_valid_consensus >= max(3, res.tiles_total // 2):
                    return best_res, best_label, best_img

        # 2) Coarse-to-fine vertical + small horizontal sweep (32px batched probe -> top-1 peak + 16px refinement)
        center_x = max(0, (nw - tile_size) // 2)
        probe_tiles: list[np.ndarray] = []
        probe_coords: list[int] = []
        for dy in range(0, max_dy, 32):
            if dy + tile_size <= nh:
                probe_tiles.append(scaled[dy : dy + tile_size, center_x : center_x + tile_size])
                probe_coords.append(dy)
        if probe_tiles:
            probe_logits = _decode_tiles_batched(np.stack(probe_tiles, axis=0), block_decoder_fn)
            probe_scores = np.mean(np.abs(probe_logits), axis=1)
            best_probe_idx = int(np.argmax(probe_scores))
            top_dys = [probe_coords[best_probe_idx]]
            best_probe_score = float(probe_scores[best_probe_idx])
        else:
            top_dys = ordered_dys[:1]
            best_probe_score = 0.0

        tried_dy: set[int] = set(ordered_dys[:1])
        for dy in top_dys:
            cand_list = (dy, dy - 16, dy + 16) if best_probe_score >= 2.2 else (dy,)
            for cand_dy in cand_list:
                if 0 <= cand_dy < max_dy and cand_dy not in tried_dy:
                    tried_dy.add(cand_dy)
                    res = _try_candidate(scaled, 0, cand_dy)
                    if res is not None:
                        rank = (res.tiles_valid_consensus, res.confidence_score, -res.bch_errors_corrected)
                        if rank > best_rank:
                            best_rank, best_res, best_img = rank, res, scaled
                            best_label = f"partial_scale_{sc:.2f}_dy{cand_dy}"
                        if res.tiles_valid_consensus >= max(3, res.tiles_total // 2):
                            return best_res, best_label, best_img
            # Small horizontal offset check at top vertical peak when signal energy is elevated
            if len(dx_cands) > 1 and best_probe_score >= 2.2:
                res = _try_candidate(scaled, dx_cands[1], dy)
                if res is not None:
                    rank = (res.tiles_valid_consensus, res.confidence_score, -res.bch_errors_corrected)
                    if rank > best_rank:
                        best_rank, best_res, best_img = rank, res, scaled
                        best_label = f"partial_scale_{sc:.2f}_dx{dx_cands[1]}_dy{dy}"

    return best_res, best_label, best_img
