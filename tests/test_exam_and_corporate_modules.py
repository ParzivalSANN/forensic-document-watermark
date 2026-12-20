"""Integration tests for Exam Distribution Module and Corporate PC Tracking Module."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient

from forensic_watermark.server.app import create_app


def test_exam_batch_zip_and_leak_student_attribution(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_exam.db")
    client = TestClient(app)

    students = [
        {"student_no": "220104011", "student_name": "Zeynep Kaya", "exam_room": "Amfi B2", "booklet_group": "A"},
        {"student_no": "220104024", "student_name": "Emre Demir", "exam_room": "Amfi B2", "booklet_group": "B"},
        {"student_no": "220104037", "student_name": "Elif Arslan", "exam_room": "Salon C1", "booklet_group": "A"},
    ]
    res = client.post(
        "/api/exams/create-batch",
        data={
            "exam_title": "Adli Bilişim Final",
            "course_code": "BLM402",
            "students_json": json.dumps(students),
            "engine": "auto",
            "include_visible_student_banner": "false",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["student_count"] == 3
    target = payload["records"][1]  # Emre Demir

    # Verify ZIP archive contains 3 student PDFs + 1 merged class PDF + mapping CSV
    z_res = client.get(payload["zip_download_url"])
    assert z_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(z_res.content), "r") as zf:
        names = zf.namelist()
        assert "ogrenci_eslestirme.csv" in names
        assert "tum_sinif_yazdirilabilir.pdf" in names
        assert sum(1 for n in names if n.endswith(".pdf")) == 4

    # Verify merged print-ready class PDF endpoint
    mpdf_res = client.get(payload["merged_pdf_url"])
    assert mpdf_res.status_code == 200
    assert mpdf_res.headers["content-type"].startswith("application/pdf")

    # Verify printable Salon Yoklama Tutanağı endpoint
    att_res = client.get(payload["attendance_sheet_url"])
    assert att_res.status_code == 200
    assert "Emre Demir" in att_res.text
    assert "220104024" in att_res.text
    assert "Salon Yoklama" in att_res.text

    # Fetch stored student copy, simulate exam pen marks/redaction, and attribute leak back to student
    copy_res = client.get(f"/api/distributions/copy/{target['session_id']}")
    assert copy_res.status_code == 200
    png_bytes = base64.b64decode(copy_res.json()["image_b64"])

    atk = client.post(
        "/api/demo/simulate-attack",
        files={"file": ("exam.png", png_bytes, "image/png")},
        data={"attack_type": "exam_marks", "engine": "auto", "seed": "42"},
    )
    assert atk.status_code == 200
    leaked_bytes = base64.b64decode(atk.json()["attacked_image_b64"])

    an = client.post(
        "/api/analyze/forensic",
        files={"file": ("leaked_exam.png", leaked_bytes, "image/png")},
        data={"analyst_id": "dekanlik", "engine": "auto", "enable_phase_search": "true", "enable_deep_scan": "true"},
    )
    assert an.status_code == 200
    an_data = an.json()
    assert an_data["decode_result"]["crc_valid"] is True
    assert an_data["decode_result"]["session_id"] == target["session_id"]
    assert an_data["attribution"]["type"] == "EXAM"
    assert an_data["attribution"]["exam_record"]["student_no"] == "220104024"
    assert an_data["attribution"]["exam_record"]["student_name"] == "Emre Demir"

    # Custody HTML report contains student identity
    rep = client.get(f"/api/custody/{an_data['custody']['case_id']}/report")
    assert rep.status_code == 200
    assert "Emre Demir" in rep.text
    assert "220104024" in rep.text

    # Exam audit export (CSV + HTML) cross-references matched custody case_id
    case_id = an_data["custody"]["case_id"]
    csv_aud = client.get("/api/exams/audit-export?format=csv")
    assert csv_aud.status_code == 200
    assert "220104024" in csv_aud.text
    assert case_id in csv_aud.text

    html_aud = client.get("/api/exams/audit-export?format=html")
    assert html_aud.status_code == 200
    assert "Emre Demir" in html_aud.text
    assert case_id in html_aud.text


def test_corporate_pc_distribution_download_tracking_and_leak_attribution(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_corp.db")
    client = TestClient(app)

    recipients = [
        {"employee_name": "Ahmet Yılmaz", "employee_email": "ahmet@kurum.local", "department": "Finans", "pc_hostname": "FIN-PC-014", "pc_ip": "10.10.2.14"},
        {"employee_name": "Merve Çelik", "employee_email": "merve@kurum.local", "department": "Hukuk", "pc_hostname": "HUKUK-NB-007", "pc_ip": "10.10.4.7"},
    ]
    res = client.post(
        "/api/corporate/distribute",
        data={
            "document_title": "Gizli İhale Stratejisi",
            "classification": "ÇOK GİZLİ",
            "document_id": "DOC-2026-FIN",
            "recipients_json": json.dumps(recipients),
            "engine": "auto",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["recipient_count"] == 2
    target = payload["records"][0]  # FIN-PC-014

    # Simulate employee downloading copy via tracked token
    dl_png = client.get(f"/api/corporate/download/{target['download_token']}?fmt=png")
    assert dl_png.status_code == 200
    assert dl_png.headers["content-type"].startswith("image/png")

    dl_pdf = client.get(f"/api/corporate/download/{target['download_token']}?fmt=pdf")
    assert dl_pdf.status_code == 200
    assert dl_pdf.headers["content-type"].startswith("application/pdf")

    # Verify download count incremented to 2 and status == DOWNLOADED
    list_res = client.get("/api/corporate/distributions")
    assert list_res.status_code == 200
    row = next(r for r in list_res.json()["records"] if r["session_id"] == target["session_id"])
    assert row["status"] == "DOWNLOADED"
    assert row["download_count"] == 2

    # Leak via WhatsApp compression and attribute back to FIN-PC-014
    atk = client.post(
        "/api/demo/simulate-attack",
        files={"file": ("pc_copy.png", dl_png.content, "image/png")},
        data={"attack_type": "whatsapp_compress", "engine": "auto", "seed": "42"},
    )
    assert atk.status_code == 200
    leaked_bytes = base64.b64decode(atk.json()["attacked_image_b64"])

    an = client.post(
        "/api/analyze/forensic",
        files={"file": ("whatsapp_leak.png", leaked_bytes, "image/png")},
        data={"analyst_id": "soc", "engine": "auto", "enable_phase_search": "true", "enable_deep_scan": "true"},
    )
    assert an.status_code == 200
    an_data = an.json()
    assert an_data["decode_result"]["crc_valid"] is True
    assert an_data["decode_result"]["session_id"] == target["session_id"]
    assert an_data["attribution"]["type"] == "CORPORATE"
    assert an_data["attribution"]["corporate_record"]["pc_hostname"] == "FIN-PC-014"
    assert an_data["attribution"]["corporate_record"]["department"] == "Finans"
    assert an_data["attribution"]["corporate_record"]["download_count"] == 2

    rep = client.get(f"/api/custody/{an_data['custody']['case_id']}/report")
    assert rep.status_code == 200
    assert "FIN-PC-014" in rep.text
