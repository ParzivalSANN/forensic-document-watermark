"""End-to-end FastAPI tests: viewing sessions, SHA-256 evidence integrity, forensic decode, and custody."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from forensic_watermark.server.app import create_app


def test_end_to_end_session_analyze_and_custody(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "test_forensic.db", onnx_dir=tmp_path / "empty_onnx")
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["active_auto_engine"] == "dwt_dct"

    docs = client.get("/api/demo-documents")
    assert docs.status_code == 200
    assert len(docs.json()["documents"]) >= 1

    # 1. Create watermarked viewing session
    view_res = client.post(
        "/api/sessions/view",
        data={"user_id": "berkay.asikoglu@kurum.local", "document_id": "DOC-2026-FIN", "engine": "auto"},
    )
    assert view_res.status_code == 200
    view_data = view_res.json()
    sid = view_data["session_id"]
    wm_bytes = base64.b64decode(view_data["watermarked_image_b64"])
    expected_sha256 = hashlib.sha256(wm_bytes).hexdigest()

    # 2. Detect corners
    corners_res = client.post(
        "/api/analyze/detect-corners",
        files={"file": ("suspect.png", wm_bytes, "image/png")},
    )
    assert corners_res.status_code == 200
    assert len(corners_res.json()["corners"]) == 4

    # 3. Forensic analysis with explicit full-frame corners
    full_corners = [[0, 0], [1023, 0], [1023, 1535], [0, 1535]]
    analyze_res = client.post(
        "/api/analyze/forensic",
        data={
            "analyst_id": "adli.uzman",
            "corners_json": json.dumps(full_corners),
            "engine": "auto",
            "enable_phase_search": "true",
        },
        files={"file": ("suspect.png", wm_bytes, "image/png")},
    )
    assert analyze_res.status_code == 200
    adata = analyze_res.json()
    custody = adata["custody"]
    assert custody["evidence_sha256"] == expected_sha256
    assert custody["recovered_session_id"] == sid
    assert custody["crc_valid"] is True
    assert custody["verdict"] == "HIGH_CONFIDENCE_MATCH"
    assert adata["matched_access_log"]["user_id"] == "berkay.asikoglu@kurum.local"

    # 4. Verify custody & logs & HTML report endpoints
    logs_res = client.get("/api/logs")
    assert logs_res.status_code == 200
    assert len(logs_res.json()["logs"]) == 1

    cust_res = client.get("/api/custody")
    assert cust_res.status_code == 200
    assert len(cust_res.json()["records"]) == 1

    report_res = client.get(f"/api/custody/{custody['case_id']}/report?format=html")
    assert report_res.status_code == 200
    assert expected_sha256 in report_res.text
