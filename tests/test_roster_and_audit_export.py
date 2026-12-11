"""Tests for CSV/XLSX roster parsing and Corporate PC CSV/HTML audit exports."""

from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import openpyxl

from forensic_watermark.server.app import create_app


def _make_xlsx_bytes(rows: list[list[str]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def test_exam_and_corporate_csv_xlsx_roster_parsing(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_roster.db")
    client = TestClient(app)

    # Templates return 200 CSV
    for path in ["/api/exams/template-csv", "/api/corporate/template-csv"]:
        r = client.get(path)
        assert r.status_code == 200
        assert "text/csv" in r.headers["content-type"]

    # Semicolon Turkish CSV for exams
    exam_csv = "Öğrenci No;Ad Soyad;Salon;Kitapçık\n220199001;Ayşe Yıldız;Amfi A1;B\n220199002;Mert Öz;Salon D3;A\n"
    r1 = client.post(
        "/api/exams/parse-roster",
        files={"file": ("sinif.csv", exam_csv.encode("utf-8"), "text/csv")},
    )
    assert r1.status_code == 200
    assert r1.json()["count"] == 2
    assert r1.json()["students"][0]["student_name"] == "Ayşe Yıldız"
    assert r1.json()["students"][0]["booklet_group"] == "B"

    # Excel XLSX for exams
    xlsx_exam = _make_xlsx_bytes([
        ["student_no", "student_name", "exam_room", "booklet_group"],
        ["220199010", "Selin Demir", "Salon B4", "C"],
    ])
    r2 = client.post(
        "/api/exams/parse-roster",
        files={"file": ("sinif.xlsx", xlsx_exam, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert r2.status_code == 200
    assert r2.json()["count"] == 1
    assert r2.json()["students"][0]["student_no"] == "220199010"

    # Corporate CSV + XLSX
    corp_xlsx = _make_xlsx_bytes([
        ["Ad Soyad", "E-Posta", "Departman", "Bilgisayar Adı", "IP Adresi"],
        ["Ali Kaya", "ali@kurum.local", "Hukuk", "HUKUK-PC-05", "10.10.4.5"],
        ["Ece Güneş", "ece@kurum.local", "Finans", "FIN-PC-12", "10.10.2.12"],
    ])
    r3 = client.post(
        "/api/corporate/parse-roster",
        files={"file": ("personel.xlsx", corp_xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert r3.status_code == 200
    assert r3.json()["count"] == 2
    assert r3.json()["recipients"][0]["pc_hostname"] == "HUKUK-PC-05"
    assert r3.json()["recipients"][1]["department"] == "Finans"


def test_corporate_audit_export_csv_and_html_with_leak_match(tmp_path: Path):
    app = create_app(db_path=tmp_path / "test_audit.db")
    client = TestClient(app)

    recipients = [
        {"employee_name": "Kaan Ak", "employee_email": "kaan@kurum.local", "department": "ARGE", "pc_hostname": "ARGE-WS-01", "pc_ip": "10.20.1.10"}
    ]
    dist = client.post(
        "/api/corporate/distribute",
        data={"document_title": "Patent Dosyası", "classification": "ÇOK GİZLİ", "recipients_json": json.dumps(recipients), "engine": "auto"},
    ).json()
    rec = dist["records"][0]

    dl = client.get(f"/api/corporate/download/{rec['download_token']}?fmt=png")
    assert dl.status_code == 200

    # Leak via forensic endpoint -> creates matched custody record
    an = client.post(
        "/api/analyze/forensic",
        files={"file": ("leak.png", dl.content, "image/png")},
        data={"analyst_id": "denetci", "engine": "auto"},
    )
    assert an.status_code == 200
    case_id = an.json()["custody"]["case_id"]

    # Export CSV audit -> verify matched_custody_cases contains case_id
    csv_res = client.get("/api/corporate/audit-export?format=csv")
    assert csv_res.status_code == 200
    assert "ARGE-WS-01" in csv_res.text
    assert case_id in csv_res.text

    # Export HTML executive report
    html_res = client.get("/api/corporate/audit-export?format=html")
    assert html_res.status_code == 200
    assert "ARGE-WS-01" in html_res.text
    assert case_id in html_res.text
