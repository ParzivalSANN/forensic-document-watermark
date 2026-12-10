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


def _quad_score(pts: np.ndarray, img_w: int, img_h: int, gray_small: np.ndarray | None = None, scale: float = 1.0) -> float:
    area = float(cv2.contourArea(pts.astype(np.float32)))
    frac = area / float(max(1, img_w * img_h))
    if not (0.15 <= frac <= 0.97):
        return -1.0
    if not cv2.isContourConvex(pts.astype(np.int32)):
        return -1.0
    ordered = order_corners(pts)
    w_top = float(np.linalg.norm(ordered[1] - ordered[0]))
    w_bot = float(np.linalg.norm(ordered[2] - ordered[3]))
    h_left = float(np.linalg.norm(ordered[3] - ordered[0]))
    h_right = float(np.linalg.norm(ordered[2] - ordered[1]))
    avg_w = max(1.0, 0.5 * (w_top + w_bot))
    avg_h = max(1.0, 0.5 * (h_left + h_right))
    aspect = avg_w / avg_h
    if not (0.35 <= aspect <= 2.50):
        return -1.0
    if gray_small is not None:
        mask = np.zeros(gray_small.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(ordered * scale).astype(np.int32), 255)
        inside = gray_small[mask == 255]
        outside = gray_small[mask == 0]
        if inside.size < 32 or outside.size < 32:
            return -1.0
        if abs(float(np.median(inside)) - float(np.median(outside))) < 25.0:
            return -1.0
    return frac


def _extract_quad_candidates(binary_mask: np.ndarray, scale: float) -> list[np.ndarray]:
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    quads: list[np.ndarray] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 0.12 * binary_mask.shape[0] * binary_mask.shape[1]:
            continue
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.035, 0.05):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                quads.append(approx.reshape(4, 2).astype(np.float32) / scale)
                break
        else:
            box = cv2.boxPoints(cv2.minAreaRect(hull))
            quads.append(box.astype(np.float32) / scale)
    return quads


def suggest_document_corners(image_rgb: np.ndarray) -> list[list[float]]:
    """Detect document corners when shot on a contrasting background; otherwise keep full frame."""
    h, w = image_rgb.shape[:2]
    full_frame = [
        [0.0, 0.0],
        [float(w - 1), 0.0],
        [float(w - 1), float(h - 1)],
        [0.0, float(h - 1)],
    ]

    try:
        scale = min(1.0, 800.0 / max(h, w))
        small = cv2.resize(image_rgb, (int(w * scale), int(h * scale))) if scale < 1.0 else image_rgb
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

        # If outer page border is already bright and uniform (scanned doc, screenshot, yellowed photo), keep full frame
        pad = min(16, max(4, min(gray.shape[:2]) // 20))
        border = np.concatenate([
            gray[:pad, :].ravel(),
            gray[-pad:, :].ravel(),
            gray[:, :pad].ravel(),
            gray[:, -pad:].ravel(),
        ])
        if float(np.median(border)) >= 175.0 and float(np.std(border)) < 38.0:
            return full_frame

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Pass 1: Morphological Canny edge map
        edges = cv2.Canny(blurred, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        # Pass 2: Bright-screen / white-paper Otsu mask (and inverted for dark-mode windows)
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_clean = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
        otsu_inv = cv2.bitwise_not(otsu_clean)

        candidates: list[np.ndarray] = []
        for mask in (closed, otsu_clean, otsu_inv):
            candidates.extend(_extract_quad_candidates(mask, scale))

        best_score = -1.0
        best_pts: np.ndarray | None = None
        for cand in candidates:
            sc = _quad_score(cand, w, h, gray_small=gray, scale=scale)
            if sc > best_score:
                best_score = sc
                best_pts = cand

        if best_pts is not None:
            ordered = order_corners(best_pts)
            ordered[:, 0] = np.clip(ordered[:, 0], 0.0, float(w - 1))
            ordered[:, 1] = np.clip(ordered[:, 1], 0.0, float(h - 1))
            return [[round(float(x), 1), round(float(y), 1)] for x, y in ordered]
    except Exception:
        pass

    return full_frame
