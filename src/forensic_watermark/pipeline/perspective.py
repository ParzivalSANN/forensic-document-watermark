"""4-corner perspective rectification and automatic document quadrilateral suggestion."""

from __future__ import annotations

import cv2
import numpy as np


def order_corners(pts: list[list[float]] | np.ndarray) -> np.ndarray:
    """Deterministically order 4 (x, y) points as [top-left, top-right, bottom-right, bottom-left]."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = arr.sum(axis=1)
    diff = np.diff(arr, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = arr[np.argmin(s)]      # top-left: smallest x + y
    ordered[2] = arr[np.argmax(s)]      # bottom-right: largest x + y
    ordered[1] = arr[np.argmin(diff)]   # top-right: smallest y - x
    ordered[3] = arr[np.argmax(diff)]   # bottom-left: largest y - x
    return ordered


def rectify_document(
    image_rgb: np.ndarray,
    corners: list[list[float]] | np.ndarray,
    output_size: tuple[int, int] = (1024, 1536),
) -> np.ndarray:
    """Apply 4-corner perspective transform to canonical document dimensions (width, height)."""
    src = order_corners(corners)
    out_w, out_h = int(output_size[0]), int(output_size[1])
    dst = np.array(
        [
            [0.0, 0.0],
            [float(out_w - 1), 0.0],
            [float(out_w - 1), float(out_h - 1)],
            [0.0, float(out_h - 1)],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    rectified = cv2.warpPerspective(
        image_rgb,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rectified


def suggest_document_corners(image_rgb: np.ndarray) -> list[list[float]]:
    """Detect likely document quadrilateral corners, falling back to an 8%-inset rectangle."""
    h, w = image_rgb.shape[:2]
    fallback = [
        [round(w * 0.08, 1), round(h * 0.08, 1)],
        [round(w * 0.92, 1), round(h * 0.08, 1)],
        [round(w * 0.92, 1), round(h * 0.92, 1)],
        [round(w * 0.08, 1), round(h * 0.92, 1)],
    ]

    try:
        scale = min(1.0, 800.0 / max(h, w))
        small = cv2.resize(image_rgb, (int(w * scale), int(h * scale))) if scale < 1.0 else image_rgb
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

        min_area = 0.15 * small.shape[0] * small.shape[1]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                pts = approx.reshape(4, 2).astype(np.float32) / scale
                ordered = order_corners(pts)
                return [[round(float(x), 1), round(float(y), 1)] for x, y in ordered]
    except Exception:
        pass

    return fallback
