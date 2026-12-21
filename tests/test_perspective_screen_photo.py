"""Tests for moire-robust screen-photo document corner detection and decoder-as-referee candidate selection."""

from __future__ import annotations

import cv2
import numpy as np

from forensic_watermark.pipeline.perspective import (
    order_corners,
    suggest_document_corner_candidates,
    suggest_document_corners,
)


def _build_realistic_screen_photo(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic phone photo of a monitor showing a white document page with blinds, taskbar, moire & perspective."""
    rng = np.random.default_rng(seed)
    h, w = 1600, 1200
    # Dark room / desk background
    scene = np.full((h, w, 3), 26, dtype=np.uint8)

    # Bright horizontal window blinds stripes at top of frame (distractor)
    for y in range(20, 190, 28):
        scene[y : y + 14, 40 : w - 40] = 232

    # Monitor body (dark gray bezel + PDF viewer dark-gray chrome)
    scene[220:1360, 110:1090] = 56
    # Browser tab/toolbar bar (mid-gray)
    scene[235:305, 125:1075] = 88
    # Bright Windows taskbar strip at bottom of monitor (distractor)
    scene[1305:1355, 125:1075] = 218

    # White document page inside the monitor (aspect ~0.67: 560x840)
    page_w, page_h = 560, 840
    page = np.full((page_h, page_w, 3), 244, dtype=np.uint8)
    # Add dark text-like horizontal lines so interior resembles a real document
    for ly in range(70, page_h - 70, 34):
        line_len = int(rng.integers(int(page_w * 0.55), int(page_w * 0.86)))
        page[ly : ly + 5, 48 : 48 + line_len] = 42

    # Perspective-warp the page slightly onto the monitor canvas
    src_pts = np.array(
        [[0.0, 0.0], [page_w - 1.0, 0.0], [page_w - 1.0, page_h - 1.0], [0.0, page_h - 1.0]],
        dtype=np.float32,
    )
    true_corners = np.array(
        [[315.0, 345.0], [875.0, 362.0], [858.0, 1208.0], [298.0, 1192.0]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_pts, true_corners)
    warped_page = cv2.warpPerspective(page, M, (w, h))
    page_mask = cv2.warpPerspective(np.full((page_h, page_w), 255, dtype=np.uint8), M, (w, h))
    scene[page_mask > 128] = warped_page[page_mask > 128]

    # Overlay LCD RGB moire interference across the monitor area
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = 0.045 * xx + 0.038 * yy
    moire = np.stack(
        [
            14.0 * np.sin(proj),
            14.0 * np.sin(proj + 1.1),
            14.0 * np.sin(proj + 2.2),
        ],
        axis=-1,
    )
    mon_mask = np.zeros((h, w), dtype=bool)
    mon_mask[220:1360, 110:1090] = True
    scene_f = scene.astype(np.float32)
    scene_f[mon_mask] = np.clip(scene_f[mon_mask] + moire[mon_mask], 0.0, 255.0)
    return scene_f.astype(np.uint8), order_corners(true_corners)


def test_screen_photo_with_blinds_taskbar_and_moire_corner_accuracy() -> None:
    scene, true_corners = _build_realistic_screen_photo(seed=42)
    detected = order_corners(suggest_document_corners(scene))
    mean_err_px = float(np.mean(np.linalg.norm(detected - true_corners, axis=1)))
    assert mean_err_px < 15.0, f"Detected corners too far from true page: mean_err={mean_err_px:.2f}px, detected={detected.tolist()}"

    cands = suggest_document_corner_candidates(scene, max_candidates=4)
    assert 1 <= len(cands) <= 4


def test_distant_angled_laptop_screen_small_page_does_not_fallback_to_full_frame() -> None:
    """Distant/angled laptop photo where screen is ~24% and white page is ~14% of frame with blinds & desk."""
    rng = np.random.default_rng(77)
    h, w = 1600, 1200
    # Wood desk / room background
    scene = np.full((h, w, 3), 68, dtype=np.uint8)
    # Bright window blinds stripes across top third
    for y in range(10, 380, 30):
        scene[y : y + 16, 20 : w - 20] = 236
    # Bright laptop keyboard/palmrest deck below screen
    scene[1120:1420, 190:1060] = 148

    # Angled dark laptop lid/bezel (~26% of frame)
    bezel_pts = np.array([[260, 420], [970, 470], [935, 1115], [225, 1085]], dtype=np.int32)
    cv2.fillConvexPoly(scene, bezel_pts, (28, 30, 34))

    # Inner dark-gray PDF viewer screen inside bezel (~20% of frame)
    screen_pts = np.array([[295, 455], [935, 498], [905, 1082], [262, 1054]], dtype=np.int32)
    cv2.fillConvexPoly(scene, screen_pts, (62, 65, 72))

    # White document page inside the angled laptop screen (~13% of total frame, ~380x550 px)
    page_w, page_h = 380, 560
    page = np.full((page_h, page_w, 3), 244, dtype=np.uint8)
    for ly in range(48, page_h - 48, 26):
        ln = int(rng.integers(int(page_w * 0.50), int(page_w * 0.85)))
        page[ly : ly + 4, 34 : 34 + ln] = 44

    src_pts = np.array(
        [[0.0, 0.0], [page_w - 1.0, 0.0], [page_w - 1.0, page_h - 1.0], [0.0, page_h - 1.0]],
        dtype=np.float32,
    )
    true_corners = np.array(
        [[420.0, 488.0], [798.0, 512.0], [776.0, 1054.0], [398.0, 1032.0]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_pts, true_corners)
    warped = cv2.warpPerspective(page, M, (w, h))
    pmask = cv2.warpPerspective(np.full((page_h, page_w), 255, dtype=np.uint8), M, (w, h))
    scene[pmask > 128] = warped[pmask > 128]

    detected = order_corners(suggest_document_corners(scene))
    full_frame = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    assert float(np.mean(np.linalg.norm(detected - full_frame, axis=1))) > 80.0, "Fell back to full_frame!"
    mean_err = float(np.mean(np.linalg.norm(detected - order_corners(true_corners), axis=1)))
    assert mean_err < 15.0, f"Distant angled laptop page corner error too high: {mean_err:.2f}px, detected={detected.tolist()}"


def test_capture_quality_gate_warns_small_and_cropped_and_never_unwatermarked_clean(tmp_path) -> None:
    import io
    import json
    from fastapi.testclient import TestClient
    from PIL import Image
    from forensic_watermark.server.app import create_app

    app = create_app(db_path=tmp_path / "test_qgate.db")
    client = TestClient(app)

    def _to_png(arr: np.ndarray) -> bytes:
        b = io.BytesIO()
        Image.fromarray(arr).save(b, format="PNG")
        return b.getvalue()

    # 1) Small page (~340 px wide) -> small-page warning + OKUNAMADI_YETERSIZ_KALITE
    small_page = np.full((510, 340, 3), 244, dtype=np.uint8)
    small_page[80:400, 40:300] = 40
    r1 = client.post(
        "/api/analyze/forensic",
        files={"file": ("small.png", _to_png(small_page), "image/png")},
        data={"analyst_id": "test", "engine": "auto", "enable_deep_scan": "false"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert any("çok küçük" in msg for msg in d1["capture_warnings"])
    assert d1["modification_report"]["document_condition"] == "OKUNAMADI_YETERSIZ_KALITE"
    assert d1["modification_report"]["document_condition"] != "UNWATERMARKED_CLEAN"

    # 2) Cropped/scrolled page (aspect ~1.1 instead of 1.5) -> cropped warning + OKUNAMADI_YETERSIZ_KALITE
    cropped_page = np.full((1120, 1024, 3), 244, dtype=np.uint8)
    cropped_page[120:980, 100:900] = 45
    r2 = client.post(
        "/api/analyze/forensic",
        files={"file": ("cropped.png", _to_png(cropped_page), "image/png")},
        data={"analyst_id": "test", "engine": "auto", "enable_deep_scan": "false"},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert any("kırpık görünüyor" in msg for msg in d2["capture_warnings"])
    assert d2["modification_report"]["document_condition"] == "OKUNAMADI_YETERSIZ_KALITE"

    # 3) Good-quality full-size unwatermarked page -> no quality warnings, IMZA_BULUNAMADI (never UNWATERMARKED_CLEAN)
    clean_full = np.full((1536, 1024, 3), 245, dtype=np.uint8)
    for y in range(180, 1300, 45):
        clean_full[y : y + 6, 120:880] = 35
    r3 = client.post(
        "/api/analyze/forensic",
        files={"file": ("clean_full.png", _to_png(clean_full), "image/png")},
        data={"analyst_id": "test", "engine": "auto", "enable_deep_scan": "false"},
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["capture_warnings"] == []
    assert d3["modification_report"]["document_condition"] == "IMZA_BULUNAMADI"
    assert d3["decode_result"]["document_condition"] == "IMZA_BULUNAMADI"

    # Verify HTML & JSON custody reports never contain UNWATERMARKED_CLEAN
    for resp_data in (d1, d2, d3):
        cid = resp_data["custody"]["case_id"]
        assert resp_data["decode_result"]["document_condition"] == resp_data["modification_report"]["document_condition"]
        assert resp_data["custody"]["analysis_params"]["document_condition"] == resp_data["modification_report"]["document_condition"]
        r_html = client.get(f"/api/custody/{cid}/report")
        assert r_html.status_code == 200
        assert "UNWATERMARKED_CLEAN" not in r_html.text
        r_json = client.get(f"/api/custody/{cid}/report?format=json")
        assert r_json.status_code == 200
        assert "UNWATERMARKED_CLEAN" not in r_json.text


def test_real_phone_screen_photos_corner_regression() -> None:
    """Regression test on actual phone-captured laptop screen photos (25 px max per-corner tolerance)."""
    from pathlib import Path
    from PIL import Image

    fixtures_dir = Path("tests/fixtures/real_screen_photos")
    cases = [
        (
            "WhatsApp Image 2026-12-21 at 10.36.03 (1).jpeg",
            [[678.0, 462.0], [1378.0, 450.0], [1338.0, 1235.0], [652.0, 1125.0]],
        ),
        (
            "WhatsApp Image 2026-12-21 at 10.36.03.jpeg",
            [[540.0, 958.0], [993.0, 968.0], [1015.0, 1445.0], [553.0, 1520.0]],
        ),
    ]
    for fname, expected in cases:
        p = fixtures_dir / fname
        assert p.is_file(), f"Missing real photo fixture: {p}"
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        detected = order_corners(suggest_document_corners(rgb))
        gt = order_corners(expected)
        per_corner_err = np.linalg.norm(detected - gt, axis=1)
        assert float(per_corner_err.max()) <= 25.0, (
            f"{fname}: max per-corner error {per_corner_err.max():.1f}px > 25px "
            f"(per-corner={np.round(per_corner_err, 1).tolist()}, detected={np.round(detected, 1).tolist()})"
        )


def _embed_cropped_page_in_monitor_jpeg60(
    wm_page: np.ndarray,
    crop_mode: str,
) -> bytes:
    """Crop top 35% (scrolled PDF) or bottom 40% (taskbar), place on monitor with perspective, moire & JPEG Q60."""
    import io
    from PIL import Image

    ph, pw = wm_page.shape[:2]
    if crop_mode == "top_35pct":
        cropped = wm_page[int(round(ph * 0.35)) :, :]
    elif crop_mode == "bottom_40pct":
        cropped = wm_page[: int(round(ph * 0.60)), :]
    else:
        raise ValueError(crop_mode)

    ch, cw = cropped.shape[:2]
    # Scale visible page to ~760px wide on a 1600x1400 monitor photo
    vis_w = 760
    vis_h = int(round(vis_w * (ch / float(cw))))
    canvas_h, canvas_w = max(1300, vis_h + 440), 1500
    scene = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)
    # Dark-gray PDF viewer monitor background
    scene[120 : canvas_h - 100, 140 : canvas_w - 140] = 56
    # Browser toolbar at top & dark taskbar at bottom
    scene[130:185, 150 : canvas_w - 150] = 82
    scene[canvas_h - 150 : canvas_h - 105, 150 : canvas_w - 150] = 34

    x0 = (canvas_w - vis_w) // 2
    y0 = 195 if crop_mode == "top_35pct" else 220
    src_pts = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32)
    dst_pts = np.array(
        [
            [float(x0), float(y0)],
            [float(x0 + vis_w), float(y0 + 14)],
            [float(x0 + vis_w - 16), float(y0 + vis_h + 10)],
            [float(x0 - 12), float(y0 + vis_h - 4)],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(cropped, M, (canvas_w, canvas_h), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.full((ch, cw), 255, dtype=np.uint8), M, (canvas_w, canvas_h))
    scene[mask > 128] = warped[mask > 128]

    # Subtle LCD moire interference across monitor area
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    proj = 0.05 * xx + 0.04 * yy
    moire = np.stack([5.0 * np.sin(proj), 5.0 * np.sin(proj + 1.0), 5.0 * np.sin(proj + 2.0)], axis=-1)
    scene_f = np.clip(scene.astype(np.float32) + moire, 0.0, 255.0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(scene_f).save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def test_scrolled_pdf_top_35pct_and_taskbar_bottom_40pct_screen_photos_recover_session(tmp_path) -> None:
    """Partial pages (top 35% scrolled PDF and bottom 40% taskbar) on monitor + moire + JPEG Q60 recover session without manual corners."""
    import base64
    import io
    from fastapi.testclient import TestClient
    from PIL import Image
    from forensic_watermark.server.app import create_app

    app = create_app(db_path=tmp_path / "test_partial_screen.db")
    client = TestClient(app)

    view = client.post(
        "/api/sessions/view",
        data={"user_id": "berkay@kurum.local", "document_id": "DOC-2026-FIN", "engine": "auto"},
    )
    assert view.status_code == 200
    vdata = view.json()
    expected_sid = int(vdata["session_id"])
    wm_page = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(vdata["watermarked_image_b64"]))).convert("RGB"),
        dtype=np.uint8,
    )

    for crop_mode in ("top_35pct", "bottom_40pct"):
        jpeg_bytes = _embed_cropped_page_in_monitor_jpeg60(wm_page, crop_mode=crop_mode)
        an = client.post(
            "/api/analyze/forensic",
            files={"file": (f"{crop_mode}.jpg", jpeg_bytes, "image/jpeg")},
            data={"analyst_id": "soc", "engine": "auto", "enable_phase_search": "true", "enable_deep_scan": "true"},
        )
        assert an.status_code == 200, f"{crop_mode} returned {an.status_code}"
        adata = an.json()
        assert adata["decode_result"]["crc_valid"] is True, f"{crop_mode} failed CRC: {adata['scan_pass_used']}"
        assert adata["decode_result"]["session_id"] == expected_sid, f"{crop_mode} session mismatch"
        assert adata["partial_page_info"] is not None
        assert adata["partial_page_info"]["is_partial_page"] is True
        assert "Kısmi sayfa: görünen alan" in adata["partial_page_info"]["summary_tr"]
