"""Tests for doc_residual_v2 architecture, multi_scale_search, and multi-page PDF Exam/Corporate export."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pypdfium2 as pdfium
import torch

from forensic_watermark.config import load_config
from forensic_watermark.models.watermark_net import build_watermark_system
from forensic_watermark.pipeline.onnx_runtime import ONNXWatermarkEngine, export_to_onnx
from forensic_watermark.pipeline.scanner import adaptive_deep_scan, multi_scale_search
from forensic_watermark.pipeline.tiling import embed_tiled_page
from forensic_watermark.server.app import create_app


def test_doc_residual_v2_forward_backward_and_onnx_export(tmp_path: Path):
    cfg = load_config("configs/v2_hardened.yaml")
    sys = build_watermark_system(cfg)
    img = torch.rand(2, 3, 256, 256, dtype=torch.float32)
    msg = torch.randint(0, 2, (2, 96), dtype=torch.float32)

    wm, _, logits = sys(img, msg, distortion_intensity=0.5, apply_distortion=True)
    assert wm.shape == (2, 3, 256, 256)
    assert logits.shape == (2, 96)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, msg)
    loss.backward()
    grads = [p.grad for p in sys.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)

    ckpt_path = tmp_path / "v2_smoke.pt"
    torch.save(
        {"model": sys.state_dict(), "config": {"arch": cfg.arch, "tile_size": cfg.tile_size, "message_bits": cfg.message_bits, "model": {"max_strength": cfg.model.max_strength, "base_channels": cfg.model.base_channels, "hidden_channels": cfg.model.hidden_channels}}},
        ckpt_path,
    )
    export_to_onnx(ckpt_path, tmp_path / "onnx_v2", benchmark_tiles=4)
    assert (tmp_path / "onnx_v2" / "encoder.onnx").is_file()
    assert (tmp_path / "onnx_v2" / "decoder.onnx").is_file()


def test_multi_scale_search_recovers_zoomed_capture_and_zero_fpr():
    onnx_enc = Path("models/onnx/encoder.onnx")
    onnx_dec = Path("models/onnx/decoder.onnx")
    if not onnx_enc.is_file() or not onnx_dec.is_file():
        return
    engine = ONNXWatermarkEngine(onnx_enc, onnx_dec)
    rng = np.random.default_rng(123)
    page = np.full((1536, 1024, 3), 244, dtype=np.uint8)
    page[180:400, 120:900] = rng.integers(15, 70, size=(220, 780, 3), dtype=np.uint8)

    sid = 777111
    wm, _ = embed_tiled_page(page, sid, engine.encode_tiles)
    scaled_85 = cv2.resize(wm, (int(1024 * 0.85), int(1536 * 0.85)), interpolation=cv2.INTER_AREA)

    res, name = multi_scale_search(scaled_85, engine.decode_tiles)
    assert res is not None
    assert res.crc_valid is True
    assert res.session_id == sid
    assert name.startswith("scale_restore_")

    # Clean unwatermarked scaled page must produce zero false positives
    clean_scaled = cv2.resize(page, (int(1024 * 0.85), int(1536 * 0.85)), interpolation=cv2.INTER_AREA)
    neg_res, _ = multi_scale_search(clean_scaled, engine.decode_tiles)
    assert neg_res is None


def test_multipage_pdf_exam_and_corporate_roundtrip(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_mp.db")
    client = TestClient(app)

    # Create a real 3-page PDF in memory with distinct text/blocks on page 1, 2, 3
    pils = []
    for pno in range(3):
        arr = np.full((1536, 1024, 3), 244, dtype=np.uint8)
        arr[200 + pno * 120 : 320 + pno * 120, 140:880] = 30 + pno * 20
        pils.append(Image.fromarray(arr))
    pdf_buf = io.BytesIO()
    pils[0].save(pdf_buf, format="PDF", resolution=150.0, save_all=True, append_images=pils[1:])
    pdf_bytes = pdf_buf.getvalue()

    # 1) Exam module with 3-page PDF -> download ZIP -> extract student PDF -> verify 3 pages -> decode Page 2
    ex = client.post(
        "/api/exams/create-batch",
        files={"file": ("three_page_exam.pdf", pdf_bytes, "application/pdf")},
        data={
            "exam_title": "Çok Sayfalı Final",
            "course_code": "BLM405",
            "students_json": json.dumps([
                {"student_no": "2026101", "student_name": "Deniz Yurt", "exam_room": "B1", "booklet_group": "A"}
            ]),
            "engine": "auto",
        },
    )
    assert ex.status_code == 200
    rec = ex.json()["records"][0]
    assert rec["page_count"] == 3

    out_pdf = tmp_path / "distributions" / rec["batch_id"] / rec["output_filename"]
    doc = pdfium.PdfDocument(str(out_pdf))
    assert len(doc) == 3

    page2_img = doc[1].render(scale=2.0).to_pil().convert("RGB").resize((1024, 1536), Image.Resampling.BICUBIC)
    p2_buf = io.BytesIO()
    page2_img.save(p2_buf, format="PNG")
    an = client.post(
        "/api/analyze/forensic",
        files={"file": ("leaked_page2.png", p2_buf.getvalue(), "image/png")},
        data={"analyst_id": "dekan", "engine": "auto", "enable_phase_search": "true", "enable_deep_scan": "true"},
    )
    assert an.status_code == 200
    assert an.json()["decode_result"]["crc_valid"] is True
    assert an.json()["decode_result"]["session_id"] == rec["session_id"]
    assert an.json()["attribution"]["exam_record"]["student_no"] == "2026101"

    # 2) Corporate PC module with 3-page PDF -> download PDF -> decode Page 3
    cp = client.post(
        "/api/corporate/distribute",
        files={"file": ("three_page_doc.pdf", pdf_bytes, "application/pdf")},
        data={
            "document_title": "Çok Sayfalı İhale Dosyası",
            "classification": "ÇOK GİZLİ",
            "recipients_json": json.dumps([
                {"employee_name": "Burak Kaya", "employee_email": "burak@kurum.local", "department": "ArGe", "pc_hostname": "ARGE-PC-09", "pc_ip": "10.10.5.9"}
            ]),
            "engine": "auto",
        },
    )
    assert cp.status_code == 200
    crec = cp.json()["records"][0]
    dl = client.get(f"/api/corporate/download/{crec['download_token']}?fmt=pdf")
    assert dl.status_code == 200
    cdoc = pdfium.PdfDocument(dl.content)
    assert len(cdoc) == 3

    page3_img = cdoc[2].render(scale=2.0).to_pil().convert("RGB").resize((1024, 1536), Image.Resampling.BICUBIC)
    p3_buf = io.BytesIO()
    page3_img.save(p3_buf, format="PNG")
    an3 = client.post(
        "/api/analyze/forensic",
        files={"file": ("leaked_page3.png", p3_buf.getvalue(), "image/png")},
        data={"analyst_id": "soc", "engine": "auto", "enable_phase_search": "true", "enable_deep_scan": "true"},
    )
    assert an3.status_code == 200
    assert an3.json()["decode_result"]["crc_valid"] is True
    assert an3.json()["attribution"]["corporate_record"]["pc_hostname"] == "ARGE-PC-09"
