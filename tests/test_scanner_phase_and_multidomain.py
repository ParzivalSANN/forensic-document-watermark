"""Tests for coarse-to-fine 2D phase search, small-angle deskew, multi-domain themes, and OOD meta-calibration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from forensic_watermark.data.synthetic_docs import _SPLIT_POOLS, SyntheticDocBlockDataset, SyntheticDocumentGenerator
from forensic_watermark.forensics.meta_classifier import find_optimal_f1_threshold
from forensic_watermark.pipeline.onnx_runtime import DWTDCTEngine, ONNXWatermarkEngine
from forensic_watermark.pipeline.scanner import adaptive_deep_scan
from forensic_watermark.pipeline.tiling import embed_tiled_page


def _get_test_engine():
    enc = Path("models/onnx/encoder.onnx")
    dec = Path("models/onnx/decoder.onnx")
    if enc.is_file() and dec.is_file():
        return ONNXWatermarkEngine(enc, dec), True
    return DWTDCTEngine(), False


def test_adaptive_deep_scan_recovers_non128_crop_and_unrectified_tilt() -> None:
    engine, has_onnx = _get_test_engine()
    gen = SyntheticDocumentGenerator()
    page = np.asarray(gen.generate_page(seed=611, split="test"), dtype=np.uint8)
    sid = 77123
    wm_page, _ = embed_tiled_page(page, sid, engine.encode_tiles)
    h, w = wm_page.shape[:2]

    # Arbitrary non-128 aligned 50% crop (37, 73 for ONNX; 32, 64 for DWT-DCT fallback)
    ox, oy = (37, 73) if has_onnx else (32, 64)
    ch, cw = int(h * np.sqrt(0.5)), int(w * np.sqrt(0.5))
    cropped = wm_page[oy : oy + ch, ox : ox + cw]
    res_crop, pass_crop, _ = adaptive_deep_scan(
        cropped, engine.decode_tiles, enable_phase_search=True, enable_deep_scan=True
    )
    assert res_crop.crc_valid and res_crop.session_id == sid
    assert pass_crop.startswith(("phase_2d_", "phase_8x12_"))

    # Unrectified tilt (+9 deg for ONNX, +7 deg for DWT-DCT fallback)
    tilt_deg = 9.0 if has_onnx else 7.0
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), tilt_deg, 1.0)
    tilted = cv2.warpAffine(wm_page, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    res_rot, pass_rot, _ = adaptive_deep_scan(
        tilted, engine.decode_tiles, enable_phase_search=True, enable_deep_scan=True
    )
    assert res_rot.crc_valid and res_rot.session_id == sid
    assert pass_rot.startswith(("deskew_", "phase_2d_", "micro_shift_"))


def test_adaptive_deep_scan_zero_false_positives_on_clean_unwatermarked() -> None:
    engine, _ = _get_test_engine()
    gen = SyntheticDocumentGenerator()
    for s in (701, 702):
        clean_page = np.asarray(gen.generate_page(seed=s, split="test"), dtype=np.uint8)
        res, pass_name, _ = adaptive_deep_scan(
            clean_page, engine.decode_tiles, enable_phase_search=True, enable_deep_scan=True
        )
        assert not res.crc_valid
        assert res.session_id is None
        assert pass_name == "all_passes_exhausted"


def test_multidomain_themes_and_threshold_calibrator() -> None:
    gen = SyntheticDocumentGenerator()
    pure_w = np.asarray(gen.generate_page(seed=10, split="train", theme="pure_white"), dtype=np.uint8)
    dark_m = np.asarray(gen.generate_page(seed=10, split="train", theme="dark_mode"), dtype=np.uint8)
    aged_t = np.asarray(gen.generate_page(seed=10, split="train", theme="aged_textured"), dtype=np.uint8)

    assert pure_w.mean() >= 240.0
    assert dark_m.mean() <= 60.0
    assert aged_t[..., 0].mean() > aged_t[..., 2].mean()

    # Disjointness invariant remains intact
    for key in _SPLIT_POOLS["train"]:
        assert set(_SPLIT_POOLS["train"][key]).isdisjoint(set(_SPLIT_POOLS["test"][key]))

    ds = SyntheticDocBlockDataset(split="train", on_the_fly=True, length=16, seed=99, multi_domain=True)
    x, msg, _ = ds[0]
    assert x.shape == (3, 256, 256)
    assert msg.shape == (96,)

    # Threshold calibrator handles shifted score distributions cleanly
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.08, 0.12, 0.15, 0.25, 0.30, 0.35, 0.40])
    th = find_optimal_f1_threshold(y, p)
    assert 0.15 < th <= 0.25
