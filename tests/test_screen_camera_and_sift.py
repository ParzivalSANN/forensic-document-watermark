"""Tests for screen_camera_hardened config (chroma moire + 4:2:0 subsampling), multi_domain ablation, and SIFT fallback."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from forensic_watermark.config import apply_ablation_preset, load_config
from forensic_watermark.models.watermark_net import build_watermark_system
from forensic_watermark.pipeline.scanner import sift_align_to_reference
from forensic_watermark.server.app import create_app


def test_screen_camera_hardened_config_and_chroma_attack_gradients():
    cfg = load_config("configs/screen_camera_hardened.yaml")
    assert cfg.distortions.enable_chroma_subsample is True
    assert cfg.distortions.chroma_moire_max_amp > 0.0

    sys_model = build_watermark_system(cfg)
    img = torch.rand(2, 3, 256, 256, dtype=torch.float32)
    msg = torch.randint(0, 2, (2, 96), dtype=torch.float32)

    wm, dist, logits = sys_model(img, msg, distortion_intensity=1.0, apply_distortion=True)
    assert wm.shape == (2, 3, 256, 256)
    assert dist.shape == (2, 3, 256, 256)
    assert logits.shape == (2, 96)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, msg)
    loss.backward()
    grads = [p.grad for p in sys_model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_multi_domain_ablation_preset_loads():
    cfg = load_config("configs/default.yaml")
    cfg.data.multi_domain = False
    apply_ablation_preset(cfg, "multi_domain")
    assert cfg.data.multi_domain is True


def test_sift_fallback_recovers_taskbar_occluded_and_tilted_photo(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_sift.db")
    client = TestClient(app)

    recipients = [
        {
            "employee_name": "Ahmet Yılmaz",
            "employee_email": "ahmet@kurum.local",
            "department": "Finans",
            "pc_hostname": "FIN-PC-014",
            "pc_ip": "10.10.2.14",
        }
    ]
    res = client.post(
        "/api/corporate/distribute",
        data={
            "document_title": "SIFT Test Belgesi",
            "classification": "GİZLİ",
            "document_id": "DOC-2026-IR",
            "recipients_json": json.dumps(recipients),
            "engine": "auto",
        },
    )
    assert res.status_code == 200
    rec = res.json()["records"][0]
    dl = client.get(f"/api/corporate/download/{rec['download_token']}?fmt=png")
    assert dl.status_code == 200
    wm_rgb = np.asarray(Image.open(io.BytesIO(dl.content)).convert("RGB"), dtype=np.uint8)

    # Simulate real phone photo: slight perspective tilt + bottom 12% cut off by Windows taskbar + dark bezel
    h, w = wm_rgb.shape[:2]
    cropped = wm_rgb[: int(h * 0.88), :]
    ch, cw = cropped.shape[:2]
    canvas = np.full((ch + 320, cw + 360, 3), 24, dtype=np.uint8)
    src_pts = np.float32([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]])
    dst_pts = np.float32([[190, 140], [190 + cw - 30, 155], [190 + cw - 55, 140 + ch - 10], [175, 140 + ch - 20]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(cropped, M, (canvas.shape[1], canvas.shape[0]), borderValue=(24, 24, 24))

    # Direct unit test of sift_align_to_reference
    sift_res = sift_align_to_reference(warped, wm_rgb, min_inliers=25)
    assert sift_res is not None
    aligned, inliers = sift_res
    assert inliers >= 25
    assert aligned.shape == wm_rgb.shape

    # End-to-end API test without passing manual corners -> SIFT fallback recovers Ahmet Yılmaz
    buf = io.BytesIO()
    Image.fromarray(warped).save(buf, format="JPEG", quality=85)
    an = client.post(
        "/api/analyze/forensic",
        files={"file": ("taskbar_cut_phone.jpg", buf.getvalue(), "image/jpeg")},
        data={"analyst_id": "soc", "engine": "auto", "enable_phase_search": "true", "enable_deep_scan": "true"},
    )
    assert an.status_code == 200
    an_data = an.json()
    assert an_data["decode_result"]["crc_valid"] is True
    assert an_data["decode_result"]["session_id"] == rec["session_id"]
    assert an_data["attribution"]["corporate_record"]["pc_hostname"] == "FIN-PC-014"
