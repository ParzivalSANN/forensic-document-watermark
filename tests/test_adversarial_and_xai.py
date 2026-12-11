"""Unit and FastAPI integration tests for adversarial attacks, XAI, ENFSI LR, H3 capture, and UI assets."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from forensic_watermark.forensics.adversarial import (
    bilateral_denoise,
    collusion_2user_average,
    extract_srm_steganalysis_features,
    mcnemar_test,
    median_denoise_3x3,
    median_denoise_5x5,
    nlm_denoise,
    otsu_binarization,
    print_scan_simulation,
    wilcoxon_signed_rank_test,
)
from forensic_watermark.forensics.explainability import (
    assess_collusion_anomaly,
    compute_enfsi_likelihood_ratio,
    render_amplified_residual_map,
    render_tile_confidence_heatmap,
)
from forensic_watermark.pipeline.perspective import suggest_document_corners
from forensic_watermark.server.app import create_app


def _sample_page_bytes() -> bytes:
    rng = np.random.default_rng(7)
    arr = np.full((1536, 1024, 3), 245, dtype=np.uint8)
    arr[200:320, 120:880] = rng.integers(10, 60, size=(120, 760, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_adversarial_transforms_and_srm_features():
    img = np.full((256, 256, 3), 240, dtype=np.uint8)
    img[32:96, 32:220] = 25
    img_b = np.full((256, 256, 3), 235, dtype=np.uint8)

    for out in [
        bilateral_denoise(img),
        median_denoise_3x3(img),
        median_denoise_5x5(img),
        nlm_denoise(img),
        otsu_binarization(img),
        print_scan_simulation(img, seed=11),
        collusion_2user_average(img, img_b),
    ]:
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    feats = extract_srm_steganalysis_features(np.stack([img, img_b], axis=0))
    assert feats.shape == (2, 24)
    assert np.all(np.isfinite(feats))


def test_statistical_significance_helpers():
    a_ok = [True] * 28 + [False] * 4
    b_ok = [True] * 4 + [False] * 28
    mc = mcnemar_test(a_ok, b_ok)
    assert mc["n_paired"] == 32
    assert mc["significant_001"] is True

    wx = wilcoxon_signed_rank_test([0.95 + 0.001 * i for i in range(12)], [0.55 + 0.002 * i for i in range(12)])
    assert wx["n_paired"] == 12
    assert wx["significant_005"] is True
    assert wx["mean_diff"] > 0.3


def test_enfsi_lr_collusion_heatmaps_and_corners():
    lr_strong = compute_enfsi_likelihood_ratio(
        crc_valid=True,
        theoretical_pfa=1e-9,
        tiles_valid_consensus=18,
        tiles_total=24,
        bch_errors_corrected=1,
    )
    assert lr_strong["log10_lr"] > 8.0
    assert lr_strong["verbal_scale"] == "EXTREMELY_STRONG_SUPPORT"

    lr_none = compute_enfsi_likelihood_ratio(
        crc_valid=False,
        theoretical_pfa=1e-9,
        tiles_valid_consensus=0,
        tiles_total=24,
        bch_errors_corrected=-1,
    )
    assert lr_none["log10_lr"] == 0.0

    diags = [
        {"offset_label": "(0,0)", "x": 0, "y": 0, "valid": True, "bch_ok": True, "session_id": 111, "errors_corrected": 0, "mean_confidence": 4.2},
        {"offset_label": "(0,0)", "x": 256, "y": 0, "valid": True, "bch_ok": True, "session_id": 222, "errors_corrected": 1, "mean_confidence": 3.8},
    ]
    col = assess_collusion_anomaly(diags, crc_valid=True)
    assert col["status"] == "MULTI_SESSION_CONFLICT"

    base = np.full((512, 512, 3), 230, dtype=np.uint8)
    wm = np.clip(base.astype(np.int16) - 4, 0, 255).astype(np.uint8)
    res_map = render_amplified_residual_map(base, wm, gain=20.0)
    heat = render_tile_confidence_heatmap(wm, diags, recovered_session_id=111)
    assert res_map.shape == base.shape
    assert heat.shape == base.shape

    # Synthetic white card on dark background should yield 4 distinct ordered corners
    scene = np.full((600, 800, 3), 25, dtype=np.uint8)
    scene[80:520, 140:660] = 240
    corners = suggest_document_corners(scene)
    assert len(corners) == 4
    assert corners[0][0] < corners[1][0] and corners[0][1] < corners[3][1]


def test_server_adversarial_h3_and_academic_routes(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_forensics.db")
    app.state.service.h3_dir = tmp_path / "h3_captures"
    app.state.service.h3_dir.mkdir(parents=True, exist_ok=True)
    client = TestClient(app)

    # Static UI & assets
    for path in ["/", "/styles.css", "/app.js", "/api/health", "/api/academic/summary", "/api/h3/manifest"]:
        r = client.get(path)
        assert r.status_code == 200, f"{path} returned {r.status_code}"
        if path == "/":
            assert "\u2014" not in r.text, "UI HTML must not contain em-dash characters"
        if path == "/api/academic/summary":
            assert "real_external_funsd" in r.json()

    # Create session -> check residual_heatmap_b64 + XAI + ENFSI LR
    res_view = client.post(
        "/api/sessions/view",
        data={"user_id": "tester@kurum.local", "document_id": "DOC-2026-FIN", "engine": "dwt_dct"},
    )
    assert res_view.status_code == 200
    view_data = res_view.json()
    assert view_data["residual_heatmap_b64"]
    wm_bytes = base64.b64decode(view_data["watermarked_image_b64"])

    # Simulate attack endpoint
    res_atk = client.post(
        "/api/demo/simulate-attack",
        files={"file": ("wm.png", wm_bytes, "image/png")},
        data={"attack_type": "bilateral_denoise", "engine": "dwt_dct", "seed": "42"},
    )
    assert res_atk.status_code == 200
    assert res_atk.json()["attack_type"] == "bilateral_denoise"

    # Full forensic analysis returns enfsi_lr, collusion_anomaly, tile_heatmap_b64
    res_an = client.post(
        "/api/analyze/forensic",
        files={"file": ("wm.png", wm_bytes, "image/png")},
        data={"analyst_id": "uzman", "engine": "dwt_dct", "enable_phase_search": "false", "enable_deep_scan": "false"},
    )
    assert res_an.status_code == 200
    an_data = res_an.json()
    assert "enfsi_lr" in an_data and "log10_lr" in an_data["enfsi_lr"]
    assert "collusion_anomaly" in an_data
    assert an_data["tile_heatmap_b64"]

    # H3 save capture into isolated tmp_path (disjoint devices check)
    sample_png = _sample_page_bytes()
    r1 = client.post(
        "/api/h3/save-capture",
        files={"file": ("cam1.png", sample_png, "image/png")},
        data={"session_id": "500111", "device_id": "phone_A", "split": "train"},
    )
    assert r1.status_code == 200
    assert r1.json()["device_disjoint_ok"] is True
    assert r1.json()["total_captures"] == 1

    r2 = client.post(
        "/api/h3/save-capture",
        files={"file": ("cam2.png", sample_png, "image/png")},
        data={"session_id": "500112", "device_id": "phone_A", "split": "test"},
    )
    assert r2.status_code == 200
    assert r2.json()["device_disjoint_ok"] is False
    assert r2.json()["leakage_warning"] is not None


def test_server_end_to_end_bad_photo_180_and_partial_crop_with_detect_corners(tmp_path: Path):
    """Regression test: suggest_document_corners + full-frame partial crop must recover exact session ID."""
    import json

    app = create_app(db_path=tmp_path / "test_reg.db")
    app.state.service.h3_dir = tmp_path / "h3_captures"
    client = TestClient(app)

    res_view = client.post(
        "/api/sessions/view",
        data={"user_id": "regression@kurum.local", "document_id": "DOC-2026-FIN", "engine": "auto"},
    )
    assert res_view.status_code == 200
    v = res_view.json()
    sid = v["session_id"]
    wm_bytes = base64.b64decode(v["watermarked_image_b64"])

    for atk_name in ("bad_photo_180", "crop_50pct_arbitrary"):
        atk = client.post(
            "/api/demo/simulate-attack",
            files={"file": ("wm.png", wm_bytes, "image/png")},
            data={"attack_type": atk_name, "engine": "auto", "seed": "42"},
        )
        assert atk.status_code == 200
        atk_bytes = base64.b64decode(atk.json()["attacked_image_b64"])

        dc = client.post("/api/analyze/detect-corners", files={"file": ("atk.png", atk_bytes, "image/png")})
        assert dc.status_code == 200
        corners = dc.json()["corners"]

        an = client.post(
            "/api/analyze/forensic",
            files={"file": ("atk.png", atk_bytes, "image/png")},
            data={
                "analyst_id": "uzman",
                "engine": "auto",
                "corners_json": json.dumps(corners),
                "enable_phase_search": "true",
                "enable_deep_scan": "true",
            },
        )
        assert an.status_code == 200
        dec = an.json()["decode_result"]
        assert dec["crc_valid"] is True, f"{atk_name} failed crc_valid: {dec['verdict']}"
        assert dec["session_id"] == sid
        assert dec["verdict"] in {
            "HIGH_CONFIDENCE_MATCH",
            "MODERATE_CONFIDENCE_MATCH",
            "DEFINITE_MATCH",
            "PROBABLE_MATCH",
        }
