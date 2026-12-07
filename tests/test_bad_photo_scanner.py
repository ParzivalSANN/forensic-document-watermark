"""Tests for bad-photo distortions (resampling, glare) and adaptive multi-pass forensic scanning."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from forensic_watermark.data.synthetic_docs import SyntheticDocumentGenerator
from forensic_watermark.models.distortions import ScreenCameraDistortionLayer
from forensic_watermark.pipeline import (
    DWTDCTEngine,
    adaptive_deep_scan,
    assess_capture_quality,
    embed_tiled_page,
    shift_image,
)
from forensic_watermark.server.app import create_app


@pytest.mark.parametrize("flag", ["enable_resample", "enable_glare"])
def test_bad_capture_distortions_preserve_finite_gradients(flag: str) -> None:
    kwargs = {
        "enable_perspective": False,
        "enable_blur": False,
        "enable_color": False,
        "enable_noise": False,
        "enable_jpeg": False,
        "enable_moire": False,
        "enable_annotation": False,
        "enable_resample": False,
        "enable_glare": False,
        "glare_prob": 1.0,
    }
    kwargs[flag] = True
    layer = ScreenCameraDistortionLayer(**kwargs)

    x = torch.rand(2, 3, 256, 256, requires_grad=True)
    out = layer(x, intensity=1.0)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0
    out.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_capture_quality_assessment_detects_blur_and_color_cast() -> None:
    gen = SyntheticDocumentGenerator()
    clean = np.asarray(gen.generate_page(seed=101), dtype=np.uint8)
    q_clean = assess_capture_quality(clean)
    assert q_clean.overall_scan_grade == "GOOD"
    assert q_clean.color_cast_delta < 10.0

    # Blurry + heavy Night Light yellow tint
    blurry = cv2.GaussianBlur(clean, (19, 19), 5.0).astype(np.float32)
    blurry[..., 0] *= 1.0
    blurry[..., 1] *= 0.88
    blurry[..., 2] *= 0.62
    warm_blur = np.clip(blurry, 0, 255).astype(np.uint8)
    q_bad = assess_capture_quality(warm_blur)
    assert q_bad.overall_scan_grade != "GOOD"
    assert q_bad.color_cast_delta > 18.0
    assert len(q_bad.warnings) >= 1


def test_adaptive_deep_scan_recovers_rotated_shifted_and_bad_lighting() -> None:
    gen = SyntheticDocumentGenerator()
    page = np.asarray(gen.generate_page(seed=303), dtype=np.uint8)
    engine = DWTDCTEngine(strength=20.0)
    sid = 884422
    wm_page, _ = embed_tiled_page(page, sid, engine.encode_tiles)

    # 1. Upside-down 180-degree rotated capture
    rotated_180 = cv2.rotate(wm_page, cv2.ROTATE_180)
    res_rot, pass_rot, _ = adaptive_deep_scan(rotated_180, engine.decode_tiles, enable_deep_scan=True)
    assert res_rot.crc_valid is True
    assert res_rot.session_id == sid
    assert "rotated_180" in pass_rot

    # 2. Imprecise 4-corner alignment (shifted by 8 px horizontally)
    shifted = shift_image(wm_page, dx=8, dy=0)
    res_shift, pass_shift, _ = adaptive_deep_scan(shifted, engine.decode_tiles, enable_deep_scan=True)
    assert res_shift.crc_valid is True
    assert res_shift.session_id == sid
    assert pass_shift != "all_passes_exhausted"

    # 3. Dim shadow gradient + strong warm Night-Light tint
    h, w = wm_page.shape[:2]
    ys = np.linspace(0.55, 1.0, h, dtype=np.float32).reshape(h, 1, 1)
    tinted = wm_page.astype(np.float32) * ys
    tinted[..., 0] *= 0.98
    tinted[..., 1] *= 0.85
    tinted[..., 2] *= 0.58
    bad_light = np.clip(tinted, 0, 255).astype(np.uint8)
    res_light, pass_light, _ = adaptive_deep_scan(bad_light, engine.decode_tiles, enable_deep_scan=True)
    assert res_light.crc_valid is True
    assert res_light.session_id == sid
    assert pass_light != "all_passes_exhausted"

    # 4. Unwatermarked clean & rotated photos must still yield zero false positives
    res_clean, pass_clean, _ = adaptive_deep_scan(page, engine.decode_tiles, enable_deep_scan=True)
    assert res_clean.crc_valid is False
    assert res_clean.verdict == "NO_WATERMARK_DETECTED"
    assert pass_clean == "all_passes_exhausted"


def test_server_forensic_returns_scan_pass_and_capture_quality(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "scan_test.db", onnx_dir=tmp_path / "no_onnx")
    client = TestClient(app)

    view_res = client.post(
        "/api/sessions/view",
        data={"user_id": "denetim@kurum.local", "document_id": "DOC-2026-SEC", "engine": "auto"},
    )
    assert view_res.status_code == 200
    sid = view_res.json()["session_id"]
    wm_bytes = base64.b64decode(view_res.json()["watermarked_image_b64"])

    # Rotate 180 degrees to force deep-scan fallback in server
    arr = cv2.imdecode(np.frombuffer(wm_bytes, np.uint8), cv2.IMREAD_COLOR)
    rot_arr = cv2.rotate(arr, cv2.ROTATE_180)
    ok, enc_buf = cv2.imencode(".png", rot_arr)
    assert ok

    analyze_res = client.post(
        "/api/analyze/forensic",
        data={"analyst_id": "uzman", "enable_deep_scan": "true"},
        files={"file": ("upside_down.png", enc_buf.tobytes(), "image/png")},
    )
    assert analyze_res.status_code == 200
    adata = analyze_res.json()
    assert adata["custody"]["recovered_session_id"] == sid
    assert adata["custody"]["crc_valid"] is True
    assert "rotated_180" in adata["scan_pass_used"]
    assert "overall_scan_grade" in adata["capture_quality"]
