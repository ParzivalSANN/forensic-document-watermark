"""Tests for post-watermark exam annotations, occlusion detection, and API simulation."""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import torch

from forensic_watermark.data.synthetic_docs import SyntheticDocumentGenerator
from forensic_watermark.forensics import (
    apply_exam_annotations,
    detect_document_modifications,
)
from forensic_watermark.models.distortions import ScreenCameraDistortionLayer
from forensic_watermark.pipeline import DWTDCTEngine, decode_tiled_page, embed_tiled_page
from forensic_watermark.server.app import create_app


def test_differentiable_annotation_layer_preserves_gradients() -> None:
    layer = ScreenCameraDistortionLayer(
        enable_perspective=False,
        enable_blur=False,
        enable_color=False,
        enable_noise=False,
        enable_jpeg=False,
        enable_moire=False,
        enable_annotation=True,
        annotation_prob=1.0,
    )
    x = torch.rand(2, 3, 256, 256, requires_grad=True)
    out = layer(x, intensity=1.0)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0
    out.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_exam_paper_annotation_resilience_and_region_detection() -> None:
    gen = SyntheticDocumentGenerator()
    clean_exam = np.asarray(gen.generate_page(seed=505), dtype=np.uint8)
    engine = DWTDCTEngine(strength=18.0)
    sid = 3652026

    # Clean document must have zero false redactions/highlighters
    clean_mod = detect_document_modifications(clean_exam, crc_valid=False)
    assert clean_mod.document_condition == "UNWATERMARKED_CLEAN"
    assert clean_mod.counts["highlighter_mark"] == 0
    assert clean_mod.counts["redaction_occlusion"] == 0

    # Embed watermark -> simulate exam handwriting, highlighter & redaction box
    wm_exam, _ = embed_tiled_page(clean_exam, sid, engine.encode_tiles)
    annotated_exam = apply_exam_annotations(wm_exam, seed=77, include_redaction=True)

    res = decode_tiled_page(annotated_exam, engine.decode_tiles, occlusion_aware=True)
    assert res.crc_valid is True
    assert res.session_id == sid
    assert res.confidence_score >= 80.0

    mod = detect_document_modifications(
        annotated_exam,
        tile_diagnostics=res.tile_diagnostics,
        crc_valid=res.crc_valid,
        recovered_session_id=res.session_id,
    )
    assert mod.document_condition == "PARTIALLY_REDACTED_VERIFIED"
    assert mod.counts["colored_annotation"] >= 1
    assert mod.counts["highlighter_mark"] >= 1
    assert mod.counts["redaction_occlusion"] >= 1
    assert any(r.label == "redaction_occlusion" for r in mod.regions)


def test_server_exam_simulation_and_forensic_analysis_end_to_end(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "exam_test.db", onnx_dir=tmp_path / "no_onnx")
    client = TestClient(app)

    view_res = client.post(
        "/api/sessions/view",
        data={"user_id": "ogrenci.demo@uni.edu", "document_id": "DOC-2026-EXAM", "engine": "auto"},
    )
    assert view_res.status_code == 200
    sid = view_res.json()["session_id"]
    wm_bytes = base64.b64decode(view_res.json()["watermarked_image_b64"])

    sim_res = client.post(
        "/api/demo/simulate-exam-marks",
        data={"seed": "12", "include_redaction": "true"},
        files={"file": ("exam.png", wm_bytes, "image/png")},
    )
    assert sim_res.status_code == 200
    marked_bytes = base64.b64decode(sim_res.json()["annotated_image_b64"])

    analyze_res = client.post(
        "/api/analyze/forensic",
        data={"analyst_id": "sinav.komisyonu", "engine": "auto", "enable_phase_search": "true"},
        files={"file": ("exam_marked.png", marked_bytes, "image/png")},
    )
    assert analyze_res.status_code == 200
    adata = analyze_res.json()
    assert adata["custody"]["recovered_session_id"] == sid
    assert adata["custody"]["crc_valid"] is True
    assert adata["modification_report"]["document_condition"] == "PARTIALLY_REDACTED_VERIFIED"
    assert len(adata["modification_report"]["regions"]) >= 3
