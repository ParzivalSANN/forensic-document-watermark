"""Forensic detection and classification of post-watermark document modifications (handwriting, highlighter, redactions)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class DetectedRegion:
    label: str
    bbox: list[int]  # [x, y, w, h]
    area_ratio: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModificationReport:
    document_condition: str
    annotation_area_ratio: float
    highlighter_area_ratio: float
    redaction_area_ratio: float
    occluded_tile_ratio: float
    regions: list[DetectedRegion] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_condition": self.document_condition,
            "annotation_area_ratio": self.annotation_area_ratio,
            "highlighter_area_ratio": self.highlighter_area_ratio,
            "redaction_area_ratio": self.redaction_area_ratio,
            "occluded_tile_ratio": self.occluded_tile_ratio,
            "regions": [r.to_dict() for r in self.regions],
            "counts": dict(self.counts),
        }


def _extract_masks(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute boolean uint8 masks (0/255) for colored ink, highlighter, and solid redaction."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    _, s, v = cv2.split(hsv)

    # 1. Highlighter bands: bright and moderately-to-highly saturated (yellow/cyan/pink/green)
    hl_raw = ((s >= 55) & (v >= 175)).astype(np.uint8) * 255
    hl_mask = cv2.morphologyEx(hl_raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    hl_mask = cv2.morphologyEx(hl_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    # 2. Colored pen annotations / stamps (blue/red/green ballpoint ink, excluding highlighter)
    col_raw = ((s >= 85) & (v >= 45) & (v < 235) & (hl_mask == 0)).astype(np.uint8) * 255
    col_mask = cv2.dilate(col_raw, np.ones((3, 3), np.uint8), iterations=1)

    # 3. Solid dark redactions / blackout patches (5x5 opening erases normal 2-3px printed text)
    dark_raw = ((v <= 55) & (s <= 95)).astype(np.uint8) * 255
    rd_mask = cv2.morphologyEx(dark_raw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    rd_mask = cv2.morphologyEx(rd_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return col_mask, hl_mask, rd_mask


def compute_tile_occlusion_ratios(image_rgb: np.ndarray, tile_size: int = 256) -> np.ndarray:
    """Return per-tile fraction [0, 1] covered by annotations, highlighter, or blackout redaction."""
    col_mask, hl_mask, rd_mask = _extract_masks(image_rgb)
    combined = ((col_mask > 0) | (hl_mask > 0) | (rd_mask > 0)).astype(np.float32)

    h, w = combined.shape
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size
    if pad_h or pad_w:
        combined = np.pad(combined, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)

    hp, wp = combined.shape
    ratios = []
    for r in range(hp // tile_size):
        for c in range(wp // tile_size):
            tile = combined[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size]
            ratios.append(float(tile.mean()))
    return np.asarray(ratios, dtype=np.float32)


def compute_single_tile_occlusion(tile_rgb: np.ndarray) -> float:
    """Compute occlusion fraction [0, 1] for a single 256x256 tile."""
    col_mask, hl_mask, rd_mask = _extract_masks(tile_rgb)
    combined = (col_mask > 0) | (hl_mask > 0) | (rd_mask > 0)
    return float(np.mean(combined))


def detect_document_modifications(
    rectified_rgb: np.ndarray,
    tile_diagnostics: list[Any] | None = None,
    crc_valid: bool = False,
    recovered_session_id: int | None = None,
    tile_size: int = 256,
) -> ModificationReport:
    """Detect pen annotations, highlighter marks, solid redactions, and damaged watermark tiles."""
    h, w = rectified_rgb.shape[:2]
    total_area = float(max(1, h * w))
    col_mask, hl_mask, rd_mask = _extract_masks(rectified_rgb)

    regions: list[DetectedRegion] = []
    counts = {
        "colored_annotation": 0,
        "highlighter_mark": 0,
        "redaction_occlusion": 0,
        "watermark_damaged_tile": 0,
    }

    # 1. Highlighter bands
    contours_hl, _ = cv2.findContours(hl_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hl_area_sum = 0.0
    for cnt in contours_hl:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(cv2.contourArea(cnt))
        if area >= 450.0 and bw >= 30 and bh >= 10:
            hl_area_sum += area
            counts["highlighter_mark"] += 1
            regions.append(
                DetectedRegion(
                    label="highlighter_mark",
                    bbox=[int(x), int(y), int(bw), int(bh)],
                    area_ratio=round(area / total_area, 5),
                    confidence=0.92,
                )
            )

    # 2. Colored ink annotations (checkmarks, circled answers, handwriting)
    contours_col, _ = cv2.findContours(col_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    col_area_sum = 0.0
    for cnt in contours_col:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(cv2.contourArea(cnt))
        box_area = float(max(1, bw * bh))
        fill_ratio = area / box_area
        # Ignore thin printed top classification border box if present at y < 105
        if y < 105 and bw > 350 and fill_ratio < 0.15:
            continue
        if area >= 90.0 and (bw >= 12 or bh >= 12):
            col_area_sum += area
            counts["colored_annotation"] += 1
            regions.append(
                DetectedRegion(
                    label="colored_annotation",
                    bbox=[int(x), int(y), int(bw), int(bh)],
                    area_ratio=round(area / total_area, 5),
                    confidence=round(min(0.96, 0.72 + min(0.24, area / 4000.0)), 3),
                )
            )

    # 3. Solid dark redactions / censoring rectangles
    contours_rd, _ = cv2.findContours(rd_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rd_area_sum = 0.0
    for cnt in contours_rd:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(cv2.contourArea(cnt))
        fill_ratio = area / float(max(1, bw * bh))
        if area >= 900.0 and bw >= 24 and bh >= 18 and fill_ratio >= 0.65:
            rd_area_sum += area
            counts["redaction_occlusion"] += 1
            regions.append(
                DetectedRegion(
                    label="redaction_occlusion",
                    bbox=[int(x), int(y), int(bw), int(bh)],
                    area_ratio=round(area / total_area, 5),
                    confidence=round(min(0.99, 0.80 + 0.19 * fill_ratio), 3),
                )
            )

    # 4. Watermark-damaged primary tiles (from BCH/CRC tile diagnostics)
    if tile_diagnostics:
        for t in tile_diagnostics:
            off = getattr(t, "offset_label", None) if not isinstance(t, dict) else t.get("offset_label")
            if off != "(0,0)":
                continue
            valid = getattr(t, "valid", False) if not isinstance(t, dict) else bool(t.get("valid", False))
            sid = getattr(t, "session_id", None) if not isinstance(t, dict) else t.get("session_id")
            tx = getattr(t, "x", 0) if not isinstance(t, dict) else int(t.get("x", 0))
            ty = getattr(t, "y", 0) if not isinstance(t, dict) else int(t.get("y", 0))
            if not valid or (recovered_session_id is not None and sid != recovered_session_id):
                counts["watermark_damaged_tile"] += 1
                regions.append(
                    DetectedRegion(
                        label="watermark_damaged_tile",
                        bbox=[int(tx), int(ty), int(tile_size), int(tile_size)],
                        area_ratio=round((tile_size * tile_size) / total_area, 5),
                        confidence=0.85,
                    )
                )

    tile_ratios = compute_tile_occlusion_ratios(rectified_rgb, tile_size=tile_size)
    occluded_tile_ratio = float(np.mean(tile_ratios >= 0.05)) if tile_ratios.size else 0.0

    ann_ratio = round(col_area_sum / total_area, 5)
    hl_ratio = round(hl_area_sum / total_area, 5)
    rd_ratio = round(rd_area_sum / total_area, 5)

    has_redaction = counts["redaction_occlusion"] > 0
    has_annotation = (counts["colored_annotation"] + counts["highlighter_mark"]) > 0

    if crc_valid:
        if has_redaction:
            condition = "PARTIALLY_REDACTED_VERIFIED"
        elif has_annotation:
            condition = "ANNOTATED_EXAM_VERIFIED"
        else:
            condition = "CLEAN_VERIFIED"
    else:
        if has_redaction or (ann_ratio + hl_ratio + rd_ratio) >= 0.03:
            condition = "TAMPERED_OR_HEAVILY_OCCLUDED"
        else:
            condition = "UNWATERMARKED_CLEAN"

    # Keep top 40 regions by area to avoid oversized payloads
    regions.sort(key=lambda r: r.area_ratio, reverse=True)
    return ModificationReport(
        document_condition=condition,
        annotation_area_ratio=ann_ratio,
        highlighter_area_ratio=hl_ratio,
        redaction_area_ratio=rd_ratio,
        occluded_tile_ratio=round(occluded_tile_ratio, 4),
        regions=regions[:40],
        counts=counts,
    )


def apply_exam_annotations(
    page_rgb: np.ndarray,
    seed: int = 0,
    include_redaction: bool = True,
) -> np.ndarray:
    """Simulate realistic post-watermark exam handwriting, checkmarks, highlighter, and optional redaction."""
    rng = random.Random(seed)
    base = Image.fromarray(page_rgb).convert("RGBA")
    w, h = base.size

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1. Translucent yellow highlighter strip over a mid-page paragraph line
    hl_y = rng.randint(int(h * 0.28), int(h * 0.55))
    hl_x0 = rng.randint(80, 180)
    hl_x1 = min(w - 80, hl_x0 + rng.randint(360, 560))
    draw.rectangle([hl_x0, hl_y, hl_x1, hl_y + 30], fill=(250, 235, 35, 92))

    # 2. Blue ballpoint checkmarks, circled selection, and cursive-style wavy notes
    blue_ink = (22, 68, 196, 225)
    red_ink = (196, 30, 42, 225)

    # Checkmark + circled answer
    cx = rng.randint(int(w * 0.15), int(w * 0.45))
    cy = rng.randint(int(h * 0.32), int(h * 0.65))
    draw.ellipse([cx - 28, cy - 22, cx + 38, cy + 26], outline=blue_ink, width=4)
    draw.line([(cx + 60, cy + 2), (cx + 76, cy + 18), (cx + 106, cy - 16)], fill=red_ink, width=5)

    # Wavy handwritten annotation line in margin/answer space
    hw_y = rng.randint(int(h * 0.58), int(h * 0.78))
    hw_pts = []
    for dx in range(0, 260, 10):
        px = 120 + dx + rng.randint(-2, 2)
        py = hw_y + int(10 * np.sin(dx * 0.14)) + rng.randint(-3, 3)
        hw_pts.append((px, py))
    draw.line(hw_pts, fill=blue_ink, width=4)

    # Red grading score circle ("85/100" style mark without font dependency)
    gx, gy = w - 190, 220
    draw.ellipse([gx - 42, gy - 32, gx + 42, gy + 32], outline=red_ink, width=4)
    draw.line([(gx - 22, gy + 10), (gx + 22, gy - 14)], fill=red_ink, width=4)

    # 3. Optional dark blackout redaction rectangle (~4% of page area)
    if include_redaction:
        rx0 = rng.randint(int(w * 0.45), int(w * 0.65))
        ry0 = rng.randint(int(h * 0.60), int(h * 0.78))
        draw.rectangle([rx0, ry0, rx0 + 210, ry0 + 95], fill=(18, 20, 24, 245))

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(composited, dtype=np.uint8)
