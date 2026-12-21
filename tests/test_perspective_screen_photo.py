"""Tests for moire-robust screen-photo document corner detection and decoder-as-referee candidate selection."""

from __future__ import annotations

import cv2
import numpy as np

from forensic_watermark.pipeline.perspective import (
    order_corners,
    suggest_document_corner_candidates,
    suggest_document_corners,
)


def _build_realistic_screen_photo(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic phone photo of a monitor showing a white document page with blinds, taskbar, moire & perspective."""
    rng = np.random.default_rng(seed)
    h, w = 1600, 1200
    # Dark room / desk background
    scene = np.full((h, w, 3), 26, dtype=np.uint8)

    # Bright horizontal window blinds stripes at top of frame (distractor)
    for y in range(20, 190, 28):
        scene[y : y + 14, 40 : w - 40] = 232

    # Monitor body (dark gray bezel + PDF viewer dark-gray chrome)
    scene[220:1360, 110:1090] = 56
    # Browser tab/toolbar bar (mid-gray)
    scene[235:305, 125:1075] = 88
    # Bright Windows taskbar strip at bottom of monitor (distractor)
    scene[1305:1355, 125:1075] = 218

    # White document page inside the monitor (aspect ~0.67: 560x840)
    page_w, page_h = 560, 840
    page = np.full((page_h, page_w, 3), 244, dtype=np.uint8)
    # Add dark text-like horizontal lines so interior resembles a real document
    for ly in range(70, page_h - 70, 34):
        line_len = int(rng.integers(int(page_w * 0.55), int(page_w * 0.86)))
        page[ly : ly + 5, 48 : 48 + line_len] = 42

    # Perspective-warp the page slightly onto the monitor canvas
    src_pts = np.array(
        [[0.0, 0.0], [page_w - 1.0, 0.0], [page_w - 1.0, page_h - 1.0], [0.0, page_h - 1.0]],
        dtype=np.float32,
    )
    true_corners = np.array(
        [[315.0, 345.0], [875.0, 362.0], [858.0, 1208.0], [298.0, 1192.0]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_pts, true_corners)
    warped_page = cv2.warpPerspective(page, M, (w, h))
    page_mask = cv2.warpPerspective(np.full((page_h, page_w), 255, dtype=np.uint8), M, (w, h))
    scene[page_mask > 128] = warped_page[page_mask > 128]

    # Overlay LCD RGB moire interference across the monitor area
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = 0.045 * xx + 0.038 * yy
    moire = np.stack(
        [
            14.0 * np.sin(proj),
            14.0 * np.sin(proj + 1.1),
            14.0 * np.sin(proj + 2.2),
        ],
        axis=-1,
    )
    mon_mask = np.zeros((h, w), dtype=bool)
    mon_mask[220:1360, 110:1090] = True
    scene_f = scene.astype(np.float32)
    scene_f[mon_mask] = np.clip(scene_f[mon_mask] + moire[mon_mask], 0.0, 255.0)
    return scene_f.astype(np.uint8), order_corners(true_corners)


def test_screen_photo_with_blinds_taskbar_and_moire_corner_accuracy() -> None:
    scene, true_corners = _build_realistic_screen_photo(seed=42)
    detected = order_corners(suggest_document_corners(scene))
    mean_err_px = float(np.mean(np.linalg.norm(detected - true_corners, axis=1)))
    assert mean_err_px < 15.0, f"Detected corners too far from true page: mean_err={mean_err_px:.2f}px, detected={detected.tolist()}"

    cands = suggest_document_corner_candidates(scene, max_candidates=4)
    assert 1 <= len(cands) <= 4
