"""4-corner perspective rectification and moire-robust automatic document quadrilateral detection."""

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


def rectify_partial_document(
    image_rgb: np.ndarray,
    corners: list[list[float]] | np.ndarray,
    target_width: int = 1024,
    canonical_height: int = 1536,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Rectify a cropped/scrolled document quad preserving its true visible aspect ratio (width=1024, height<=1536)."""
    src = order_corners(corners)
    w_top = float(np.linalg.norm(src[1] - src[0]))
    h_left = float(np.linalg.norm(src[3] - src[0]))
    h_right = float(np.linalg.norm(src[2] - src[1]))
    h_vis = 0.5 * (h_left + h_right)
    ref_w = max(1.0, w_top)
    out_w = int(target_width)
    out_h = max(256, min(int(canonical_height), int(round(out_w * (h_vis / ref_w)))))
    rectified = rectify_document(image_rgb, src, output_size=(out_w, out_h))
    visible_fraction = min(1.0, float(out_h) / float(canonical_height))
    return rectified, {
        "out_w": out_w,
        "out_h": out_h,
        "w_top_px": round(w_top, 1),
        "h_vis_px": round(h_vis, 1),
        "visible_aspect": round(h_vis / ref_w, 3),
        "visible_fraction": round(visible_fraction, 3),
        "visible_area_pct": round(visible_fraction * 100.0, 1),
    }


def classify_horizontal_edges(
    image_rgb: np.ndarray,
    corners: list[list[float]] | np.ndarray,
) -> dict[str, bool | float]:
    """Determine whether the top/bottom edges border dark PDF background or browser toolbar / taskbar (clipped)."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    h, w = gray.shape[:2]
    ordered = order_corners(corners)
    centroid = ordered.mean(axis=0)
    ts = np.linspace(0.15, 0.85, 24, dtype=np.float32)

    edge_out_med: list[float] = []
    edge_out_std: list[float] = []
    edge_at_border: list[bool] = []
    margin = max(6.0, 0.015 * min(h, w))

    for i in range(4):
        p0 = ordered[i]
        p1 = ordered[(i + 1) % 4]
        edge = p1 - p0
        length = max(1.0, float(np.linalg.norm(edge)))
        n_vec = np.array([-edge[1], edge[0]], dtype=np.float32) / length
        mid = 0.5 * (p0 + p1)
        if float(np.dot(n_vec, mid - centroid)) < 0.0:
            n_vec = -n_vec
        at_border = bool(
            mid[0] <= margin or mid[0] >= (w - 1 - margin) or mid[1] <= margin or mid[1] >= (h - 1 - margin)
        )
        edge_at_border.append(at_border)
        pts = p0[None, :] + ts[:, None] * edge[None, :]
        vals: list[float] = []
        for d in (8.0, 16.0, 24.0):
            po = np.round(pts + d * n_vec[None, :]).astype(np.int32)
            valid = (po[:, 0] >= 0) & (po[:, 0] < w) & (po[:, 1] >= 0) & (po[:, 1] < h)
            if np.any(valid):
                vals.extend(gray[po[valid, 1], po[valid, 0]].astype(np.float32).tolist())
        if len(vals) >= 8:
            edge_out_med.append(float(np.median(vals)))
            edge_out_std.append(float(np.std(vals)))
        else:
            edge_out_med.append(0.0)
            edge_out_std.append(99.0)

    # Edges: 0=top, 1=right, 2=bottom, 3=left. Left/right typically sit on uniform dark PDF background.
    side_med = 0.5 * (edge_out_med[1] + edge_out_med[3])
    side_std = 0.5 * (edge_out_std[1] + edge_out_std[3])

    top_clipped = bool(
        edge_at_border[0]
        or edge_out_std[0] > max(20.0, side_std + 10.0)
        or abs(edge_out_med[0] - side_med) > 22.0
    )
    bottom_clipped = bool(
        edge_at_border[2]
        or edge_out_std[2] > max(20.0, side_std + 10.0)
        or abs(edge_out_med[2] - side_med) > 22.0
    )
    return {
        "top_clipped": top_clipped,
        "bottom_clipped": bottom_clipped,
        "top_out_med": round(edge_out_med[0], 1),
        "bottom_out_med": round(edge_out_med[2], 1),
        "side_out_med": round(side_med, 1),
    }


def _suppress_moire(gray_small: np.ndarray) -> np.ndarray:
    """Suppress LCD subpixel moire and fine text noise while preserving crisp page borders."""
    med = cv2.medianBlur(gray_small, 5)
    return cv2.bilateralFilter(med, d=7, sigmaColor=50, sigmaSpace=50)


def _corner_angles_deg(ordered: np.ndarray) -> list[float]:
    """Return the 4 interior angles in degrees for an ordered [TL, TR, BR, BL] quadrilateral."""
    angles: list[float] = []
    for i in range(4):
        p_prev = ordered[(i - 1) % 4]
        p_curr = ordered[i]
        p_next = ordered[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-4 or n2 < 1e-4:
            return [0.0, 0.0, 0.0, 0.0]
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos_a))))
    return angles


def _per_edge_contrast(
    ordered_small: np.ndarray,
    gray_small: np.ndarray,
) -> tuple[list[float], list[float], list[float]] | None:
    """Measure inside median, outside median, and inside-minus-outside contrast independently for all 4 edges.

    Rejects quads where even a single edge cuts across white paper (e.g. a text line or table border).
    """
    sh, sw = gray_small.shape[:2]
    centroid = ordered_small.mean(axis=0)
    in_meds: list[float] = []
    out_meds: list[float] = []
    contrasts: list[float] = []

    ts = np.linspace(0.12, 0.88, 24, dtype=np.float32)
    for i in range(4):
        p0 = ordered_small[i]
        p1 = ordered_small[(i + 1) % 4]
        edge = p1 - p0
        length = float(np.linalg.norm(edge))
        if length < 12.0:
            return None
        # Unit normal pointing outward from quad centroid
        n_vec = np.array([-edge[1], edge[0]], dtype=np.float32) / length
        mid = 0.5 * (p0 + p1)
        if float(np.dot(n_vec, mid - centroid)) < 0.0:
            n_vec = -n_vec

        pts = p0[None, :] + ts[:, None] * edge[None, :]
        in_vals: list[float] = []
        out_vals: list[float] = []
        for d in (3.0, 6.0):
            pi = np.round(pts - d * n_vec[None, :]).astype(np.int32)
            valid = (pi[:, 0] >= 0) & (pi[:, 0] < sw) & (pi[:, 1] >= 0) & (pi[:, 1] < sh)
            if np.any(valid):
                in_vals.extend(gray_small[pi[valid, 1], pi[valid, 0]].astype(np.float32).tolist())
        for d in (3.0, 6.0, 9.0):
            po = np.round(pts + d * n_vec[None, :]).astype(np.int32)
            valid = (po[:, 0] >= 0) & (po[:, 0] < sw) & (po[:, 1] >= 0) & (po[:, 1] < sh)
            if np.any(valid):
                out_vals.extend(gray_small[po[valid, 1], po[valid, 0]].astype(np.float32).tolist())

        if len(in_vals) < 8 or len(out_vals) < 8:
            return None
        im = float(np.median(in_vals))
        om = float(np.median(out_vals))
        in_meds.append(im)
        out_meds.append(om)
        contrasts.append(im - om)

    return in_meds, out_meds, contrasts


def _quad_score(
    pts: np.ndarray,
    img_w: int,
    img_h: int,
    gray_small: np.ndarray | None = None,
    scale: float = 1.0,
    relaxed: bool = False,
) -> float:
    """Score a candidate document quad using per-edge contrast, interior uniformity, aspect ratio, angles, and border penalty."""
    ordered = order_corners(pts)
    area = float(cv2.contourArea(ordered))
    frac = area / float(max(1, img_w * img_h))
    min_frac = 0.025 if not relaxed else 0.02
    if not (min_frac <= frac <= 0.96):
        return -1.0
    if not cv2.isContourConvex(np.round(ordered).astype(np.int32)):
        return -1.0

    # 1. Corner angles must be within 90° ± 25° (relaxed: 90° ± 35° for strong perspective tilt)
    ang_tol = 35.0 if relaxed else 25.0
    angles = _corner_angles_deg(ordered)
    if any(not (90.0 - ang_tol <= a <= 90.0 + ang_tol) for a in angles):
        return -1.0
    angle_dev = float(np.mean([abs(a - 90.0) for a in angles]))
    angle_score = max(0.0, 1.0 - angle_dev / ang_tol)

    # 2. Short/long aspect ratio: allow scrolled visible pages up to 1.0, gently reward 0.667 (2:3) / 0.707 (A4)
    w_top = float(np.linalg.norm(ordered[1] - ordered[0]))
    w_bot = float(np.linalg.norm(ordered[2] - ordered[3]))
    h_left = float(np.linalg.norm(ordered[3] - ordered[0]))
    h_right = float(np.linalg.norm(ordered[2] - ordered[1]))
    avg_w = max(1.0, 0.5 * (w_top + w_bot))
    avg_h = max(1.0, 0.5 * (h_left + h_right))
    short_long = min(avg_w, avg_h) / max(avg_w, avg_h)
    lo_asp = 0.44 if relaxed else 0.48
    if not (lo_asp <= short_long <= 1.00):
        return -1.0
    dist_aspect = min(abs(short_long - 0.667), abs(short_long - 0.707))
    aspect_score = max(0.0, 1.0 - dist_aspect / 0.35)

    # 3. Border-touching penalty (discourages quads glued to monitor/photo frame edges)
    margin_x = max(2.0, 0.015 * img_w)
    margin_y = max(2.0, 0.015 * img_h)
    touches = 0
    for x, y in ordered:
        if x <= margin_x or x >= (img_w - 1 - margin_x) or y <= margin_y or y >= (img_h - 1 - margin_y):
            touches += 1
    border_penalty = 0.22 * (touches / 4.0)

    # 4. Weak area weight
    area_score = float(np.clip(frac / 0.55, 0.0, 1.0))

    if gray_small is None:
        return max(0.0, 0.45 * aspect_score + 0.35 * angle_score + 0.20 * area_score - border_penalty)

    sh, sw = gray_small.shape[:2]
    poly_s = np.round(ordered * scale).astype(np.int32)
    mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly_s, 255)

    # Interior uniformity (erode away border band to inspect paper interior)
    short_px = max(6, int(round(min(avg_w, avg_h) * scale)))
    erode_k = max(3, min(15, (short_px // 12) | 1))
    k_in = cv2.getStructuringElement(cv2.MORPH_RECT, (erode_k, erode_k))
    inner_mask = cv2.erode(mask, k_in)
    interior_vals = gray_small[inner_mask == 255] if int(np.count_nonzero(inner_mask)) >= 32 else gray_small[mask == 255]
    if interior_vals.size < 32:
        return -1.0

    med_in = float(np.median(interior_vals))
    if med_in < 115.0:
        return -1.0
    bright_score = float(np.clip((med_in - 125.0) / 115.0, 0.0, 1.0))

    # Measure interior uniformity via IQR/std (robust to dark text lines on white paper)
    q75, q25 = np.percentile(interior_vals, [75, 25])
    iqr_in = float(q75 - q25)
    std_in = float(np.std(interior_vals))
    uniform_score = float(np.clip(1.0 - (0.5 * std_in + 0.5 * iqr_in) / 80.0, 0.0, 1.0))

    # 5. Per-edge contrast: EVERY edge must separate bright page interior from darker outside background
    edge_stats = _per_edge_contrast(ordered * scale, gray_small)
    if edge_stats is None:
        return -1.0
    _, out_meds, edge_contrasts = edge_stats
    min_edge_c = float(min(edge_contrasts))
    mean_edge_c = float(np.mean(edge_contrasts))
    max_out_med = float(max(out_meds))

    min_c_thr = 12.0 if relaxed else 22.0
    max_out_thr = 185.0 if relaxed else 172.0
    dark_pdf_edges = sum(1 for c, om in zip(edge_contrasts, out_meds) if c >= 30.0 and om <= 145.0)
    if dark_pdf_edges < 2 or min_edge_c < min_c_thr or max_out_med > max_out_thr:
        return -1.0

    contrast_score = float(np.clip((0.60 * min_edge_c + 0.40 * mean_edge_c) / 100.0, 0.0, 1.0))

    score = (
        0.34 * contrast_score
        + 0.22 * (0.55 * bright_score + 0.45 * uniform_score)
        + 0.16 * angle_score
        + 0.14 * aspect_score
        + 0.14 * area_score
        - border_penalty
    )
    return float(score)


def _extract_quad_candidates(
    binary_mask: np.ndarray,
    scale: float,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    min_area_frac: float = 0.06,
) -> list[np.ndarray]:
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    mask_area = float(max(1, binary_mask.shape[0] * binary_mask.shape[1]))
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    ox, oy = offset_xy
    quads: list[np.ndarray] = []
    for cnt in contours:
        c_area = float(cv2.contourArea(cnt))
        if c_area < min_area_frac * mask_area or c_area > 0.97 * mask_area:
            continue
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        found_poly = False
        for eps in (0.015, 0.025, 0.04, 0.06):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                pts = approx.reshape(4, 2).astype(np.float32)
                pts[:, 0] = (pts[:, 0] + ox) / scale
                pts[:, 1] = (pts[:, 1] + oy) / scale
                quads.append(pts)
                found_poly = True
                break
        if not found_poly:
            box = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
            box[:, 0] = (box[:, 0] + ox) / scale
            box[:, 1] = (box[:, 1] + oy) / scale
            quads.append(box)
    return quads


def _generate_page_candidates_in_roi(
    smooth_roi: np.ndarray,
    scale: float,
    offset_xy: tuple[float, float] = (0.0, 0.0),
) -> list[np.ndarray]:
    """Generate quad candidates from Canny, Otsu, adaptiveThreshold, and bright-paper masks."""
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    masks: list[np.ndarray] = []

    # 1. Canny edge map (moire-suppressed)
    edges = cv2.Canny(smooth_roi, 35, 110)
    masks.append(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k5))

    # 2. Otsu + morphological opening (plus stronger opening to break thin taskbar/toolbar bridges)
    _, otsu = cv2.threshold(smooth_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k5))
    masks.append(cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k7))

    # 3. Adaptive threshold (handles uneven illumination, window blinds, and bright taskbar)
    blk = max(15, min(51, (min(smooth_roi.shape[:2]) // 6) | 1))
    adap1 = cv2.adaptiveThreshold(
        smooth_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, -4
    )
    masks.append(cv2.morphologyEx(adap1, cv2.MORPH_OPEN, k3))
    masks.append(cv2.morphologyEx(adap1, cv2.MORPH_OPEN, k5))

    # 4. High-luminance paper threshold (isolates white page inside dark/gray viewer UI)
    p65 = float(np.percentile(smooth_roi, 65))
    for thr in (max(145.0, p65), max(170.0, p65 + 15.0)):
        _, hi = cv2.threshold(smooth_roi, thr, 255, cv2.THRESH_BINARY)
        masks.append(cv2.morphologyEx(hi, cv2.MORPH_OPEN, k5))

    cands: list[np.ndarray] = []
    for m in masks:
        cands.extend(_extract_quad_candidates(m, scale=scale, offset_xy=offset_xy, min_area_frac=0.025))
    return cands


def _find_monitor_rois(smooth_gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Stage 1 of two-stage search: locate monitor/laptop screen ROIs (down to ~10% of frame, even tilted)."""
    sh, sw = smooth_gray.shape[:2]
    total_area = float(max(1, sh * sw))
    rois: list[tuple[int, int, int, int]] = []
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    # 1. Dark laptop/monitor bezel contours (and bright inner screen regions via RETR_CCOMP)
    _, otsu_dark = cv2.threshold(smooth_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    p45 = float(np.percentile(smooth_gray, 45))
    _, low_dark = cv2.threshold(smooth_gray, min(115.0, max(55.0, p45)), 255, cv2.THRESH_BINARY_INV)
    edges = cv2.Canny(smooth_gray, 30, 100)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k7)

    for mask in (
        cv2.morphologyEx(otsu_dark, cv2.MORPH_CLOSE, k7),
        cv2.morphologyEx(low_dark, cv2.MORPH_CLOSE, k5),
        closed_edges,
    ):
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:6]:
            area = float(cv2.contourArea(cnt))
            if not (0.08 * total_area <= area <= 0.94 * total_area):
                continue
            x, y, rw, rh = cv2.boundingRect(cnt)
            if rw >= int(0.20 * sw) and rh >= int(0.18 * sh):
                rois.append((x, y, x + rw, y + rh))

    # 2. Bright screen/page cluster surrounded by darker laptop bezel (works when screen is ~10-25% of frame)
    _, hi_mask = cv2.threshold(smooth_gray, max(135.0, float(np.percentile(smooth_gray, 72))), 255, cv2.THRESH_BINARY)
    hi_clean = cv2.morphologyEx(hi_mask, cv2.MORPH_OPEN, k5)
    cnts_hi, _ = cv2.findContours(hi_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(cnts_hi, key=cv2.contourArea, reverse=True)[:5]:
        area = float(cv2.contourArea(cnt))
        if not (0.04 * total_area <= area <= 0.70 * total_area):
            continue
        x, y, rw, rh = cv2.boundingRect(cnt)
        # Expand slightly to include surrounding bezel context for clean edge contrast
        pad_x = max(8, int(0.18 * rw))
        pad_y = max(8, int(0.18 * rh))
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(sw, x + rw + pad_x), min(sh, y + rh + pad_y)
        if (x1 - x0) >= 48 and (y1 - y0) >= 48:
            rois.append((x0, y0, x1, y1))

    # 3. Central trim ROI (strips top window blinds / bottom desk)
    tx0, tx1 = int(0.06 * sw), int(0.94 * sw)
    ty0, ty1 = int(0.08 * sh), int(0.92 * sh)
    if (tx1 - tx0) >= 64 and (ty1 - ty0) >= 64:
        rois.append((tx0, ty0, tx1, ty1))

    # Deduplicate similar ROIs
    unique: list[tuple[int, int, int, int]] = []
    for r in rois:
        if not any(
            abs(r[0] - u[0]) < 14 and abs(r[1] - u[1]) < 14 and abs(r[2] - u[2]) < 14 and abs(r[3] - u[3]) < 14
            for u in unique
        ):
            unique.append(r)
    return unique[:6]


def _dedup_ranked_quads(
    scored: list[tuple[float, np.ndarray]],
    img_w: int,
    img_h: int,
    max_candidates: int,
) -> list[list[list[float]]]:
    diag = float(np.hypot(img_w, img_h))
    min_dist = 0.025 * diag
    kept: list[np.ndarray] = []
    for _, quad in sorted(scored, key=lambda x: x[0], reverse=True):
        ordered = order_corners(quad)
        ordered[:, 0] = np.clip(ordered[:, 0], 0.0, float(img_w - 1))
        ordered[:, 1] = np.clip(ordered[:, 1], 0.0, float(img_h - 1))
        if any(float(np.mean(np.linalg.norm(ordered - prev, axis=1))) < min_dist for prev in kept):
            continue
        kept.append(ordered)
        if len(kept) >= max_candidates:
            break
    return [[[round(float(x), 1), round(float(y), 1)] for x, y in q] for q in kept]


def suggest_document_corner_candidates(
    image_rgb: np.ndarray,
    max_candidates: int = 4,
) -> list[list[list[float]]]:
    """Return top-K ranked document quadrilateral candidates (moire-robust, two-stage search)."""
    h, w = image_rgb.shape[:2]
    full_frame = [
        [0.0, 0.0],
        [float(w - 1), 0.0],
        [float(w - 1), float(h - 1)],
        [0.0, float(h - 1)],
    ]

    try:
        # 1/4 downscale for real high-res photos to suppress LCD moire; keep small synthetic scenes readable
        scale = 0.25 if max(h, w) >= 1000 else min(1.0, 500.0 / float(max(h, w)))
        sw = max(64, int(round(w * scale)))
        sh = max(64, int(round(h * scale)))
        small = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_rgb
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

        # If outer page border is already bright and uniform (scanned doc, screenshot, yellowed photo), keep full frame
        pad = min(16, max(4, min(sh, sw) // 20))
        border = np.concatenate([
            gray[:pad, :].ravel(),
            gray[-pad:, :].ravel(),
            gray[:, :pad].ravel(),
            gray[:, -pad:].ravel(),
        ])
        if float(np.median(border)) >= 175.0 and float(np.std(border)) < 38.0:
            return [full_frame]

        smooth = _suppress_moire(gray)

        # Stage 1 + 2: full-frame candidates + monitor/window ROI inner-page candidates
        raw_candidates: list[np.ndarray] = _generate_page_candidates_in_roi(smooth, scale=scale, offset_xy=(0.0, 0.0))
        for x0, y0, x1, y1 in _find_monitor_rois(smooth):
            roi = smooth[y0:y1, x0:x1]
            if roi.shape[0] >= 48 and roi.shape[1] >= 48:
                raw_candidates.extend(
                    _generate_page_candidates_in_roi(roi, scale=scale, offset_xy=(float(x0), float(y0)))
                )

        scored: list[tuple[float, np.ndarray]] = []
        for cand in raw_candidates:
            sc = _quad_score(cand, w, h, gray_small=smooth, scale=scale, relaxed=False)
            if sc > 0.0:
                scored.append((sc, cand))

        # Before falling back to full_frame, try relaxed perspective/angle tolerances for distant angled screens
        if not scored:
            for cand in raw_candidates:
                sc = _quad_score(cand, w, h, gray_small=smooth, scale=scale, relaxed=True)
                if sc > 0.0:
                    scored.append((sc, cand))

        ranked = _dedup_ranked_quads(scored, w, h, max_candidates=max_candidates)
        if ranked:
            return ranked
    except Exception:
        pass

    return [full_frame]


def suggest_document_corners(image_rgb: np.ndarray) -> list[list[float]]:
    """Detect top-scoring document corners when shot on a contrasting background; otherwise keep full frame."""
    return suggest_document_corner_candidates(image_rgb, max_candidates=1)[0]
