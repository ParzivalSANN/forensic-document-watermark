"""Integration tests for synthetic docs, DWT-DCT tiling, 50% crop recovery, perspective, and device splits."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from forensic_watermark.data.real_captures import RealCaptureRecord, validate_device_splits
from forensic_watermark.data.synthetic_docs import SyntheticDocumentGenerator
from forensic_watermark.pipeline import (
    DWTDCTEngine,
    decode_tiled_page,
    embed_tiled_page,
    rectify_document,
    suggest_document_corners,
)


def test_tiled_embed_decode_and_50pct_crop_recovery() -> None:
    gen = SyntheticDocumentGenerator()
    page = np.asarray(gen.generate_page(seed=17), dtype=np.uint8)
    engine = DWTDCTEngine(strength=18.0)
    sid = 424242

    wm_page, metrics = embed_tiled_page(page, sid, engine.encode_tiles)
    assert metrics["psnr_db"] >= 35.0
    assert metrics["ssim"] >= 0.96

    # Full page decode
    full_res = decode_tiled_page(wm_page, engine.decode_tiles, enable_phase_search=False)
    assert full_res.crc_valid is True
    assert full_res.session_id == sid
    assert full_res.tiles_valid_consensus >= 10
    assert full_res.confidence_score >= 85.0

    # 50% crop with half-stride (128, 128) shift -> phase search must recover exact session_id
    h, w = wm_page.shape[:2]
    cropped = wm_page[128 : 128 + int(h * 0.72), 128 : 128 + int(w * 0.72)]
    no_phase_res = decode_tiled_page(cropped, engine.decode_tiles, enable_phase_search=False)
    assert no_phase_res.crc_valid is False
    crop_res = decode_tiled_page(cropped, engine.decode_tiles, enable_phase_search=True)
    assert crop_res.crc_valid is True
    assert crop_res.session_id == sid


def test_perspective_warp_and_4_corner_rectification_roundtrip() -> None:
    gen = SyntheticDocumentGenerator()
    page = np.asarray(gen.generate_page(seed=29), dtype=np.uint8)
    engine = DWTDCTEngine(strength=22.0)
    sid = 777111
    wm_page, _ = embed_tiled_page(page, sid, engine.encode_tiles)

    # Simulate tilted camera frame around the document
    h, w = wm_page.shape[:2]
    src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst_pts = np.array([[90, 70], [w - 110, 120], [w - 60, h - 80], [50, h - 110]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    camera_photo = cv2.warpPerspective(wm_page, M, (w, h), borderValue=(30, 35, 40))

    suggested = suggest_document_corners(camera_photo)
    assert len(suggested) == 4

    rectified = rectify_document(camera_photo, dst_pts.tolist(), output_size=(w, h))
    res = decode_tiled_page(rectified, engine.decode_tiles, enable_phase_search=True)
    assert res.crc_valid is True
    assert res.session_id == sid


def test_validate_device_splits_rejects_overlap() -> None:
    records = [
        RealCaptureRecord("a.jpg", 1, "phone_1", "scr_1", 40, 10, "none", "train"),
        RealCaptureRecord("b.jpg", 2, "phone_1", "scr_1", 50, 20, "whatsapp", "test"),
    ]
    with pytest.raises(ValueError, match="Device leakage"):
        validate_device_splits(records)
