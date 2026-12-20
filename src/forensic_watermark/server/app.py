"""FastAPI application exposing document viewing, 4-corner forensic analysis, and custody logs."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .service import DEMO_DOCUMENTS, ForensicWatermarkService


def create_app(
    db_path: str | Path = "data/forensic_watermark.db",
    onnx_dir: str | Path = "models/onnx",
) -> FastAPI:
    app = FastAPI(
        title="Adli Belge Filigranlama ve Sızıntı Kaynağı Tespiti",
        version="0.1.0",
    )
    service = ForensicWatermarkService(db_path=db_path, onnx_dir=onnx_dir)
    app.state.service = service

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return service.health_info()

    @app.get("/api/demo-documents")
    def demo_documents() -> dict[str, Any]:
        return {"documents": DEMO_DOCUMENTS}

    @app.post("/api/sessions/view")
    async def create_view_session(
        user_id: str = Form("demo.kullanici"),
        document_id: str | None = Form(None),
        engine: str = Form("auto"),
        file: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        try:
            file_bytes = await file.read() if file is not None else None
            filename = file.filename if file is not None else None
            return service.create_view_session(
                user_id=user_id,
                document_id=document_id,
                engine_name=engine,
                file_bytes=file_bytes,
                filename=filename,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Session creation error: {exc}") from exc

    @app.post("/api/analyze/detect-corners")
    async def detect_corners(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        return service.detect_corners(raw)

    @app.post("/api/analyze/forensic")
    async def analyze_forensic(
        file: UploadFile = File(...),
        analyst_id: str = Form("adli.uzman"),
        corners_json: str | None = Form(None),
        engine: str = Form("auto"),
        enable_phase_search: bool = Form(True),
        enable_deep_scan: bool = Form(True),
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty evidence file uploaded")
        corners = None
        if corners_json and corners_json.strip():
            try:
                parsed = json.loads(corners_json)
                if not (isinstance(parsed, list) and len(parsed) == 4):
                    raise ValueError("corners_json must contain 4 [x, y] points")
                corners = [[float(p[0]), float(p[1])] for p in parsed]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid corners_json: {exc}") from exc
        try:
            return service.analyze_suspect_photo(
                image_bytes=raw,
                filename=file.filename or "evidence.png",
                analyst_id=analyst_id,
                corners=corners,
                engine_name=engine,
                enable_phase_search=enable_phase_search,
                enable_deep_scan=enable_deep_scan,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/logs")
    def list_logs(limit: int = 100) -> dict[str, Any]:
        return {"logs": service.db.list_access_logs(limit=limit)}

    @app.get("/api/custody")
    def list_custody(limit: int = 100) -> dict[str, Any]:
        return {"records": service.db.list_custody_records(limit=limit)}

    @app.get("/api/custody/{case_id}/report")
    def custody_report(case_id: str, format: str = "html"):
        rec = service.db.get_custody_record(case_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
        if format.lower() == "json":
            return JSONResponse(rec)

        matched = rec.get("matched_log_snapshot") or {}
        ap = rec.get("analysis_params") or {}
        doc_cond = ap.get("document_condition", "—")
        scan_pass = ap.get("scan_pass_used", "—")
        cap_grade = ap.get("capture_quality_grade", "—")
        enfsi_log10 = ap.get("enfsi_log10_lr", "—")
        enfsi_scale = ap.get("enfsi_verbal_scale", "—")
        collusion_st = ap.get("collusion_status", "NONE")
        attr = matched.get("attribution") or {}
        attr_rows = ""
        if attr.get("type") == "EXAM" and attr.get("exam_record"):
            er = attr["exam_record"]
            attr_rows = (
                f"<tr><th>Sınav / Ders</th><td>{html.escape(str(er['exam_title']))} ({html.escape(str(er['course_code']))})</td></tr>"
                f"<tr><th>Öğrenci No &amp; Ad Soyad</th><td><strong>{html.escape(str(er['student_no']))} — {html.escape(str(er['student_name']))}</strong></td></tr>"
                f"<tr><th>Sınav Salonu / Kitapçık</th><td>{html.escape(str(er['exam_room']))} / Grup {html.escape(str(er['booklet_group']))}</td></tr>"
            )
        elif attr.get("type") == "CORPORATE" and attr.get("corporate_record"):
            cr = attr["corporate_record"]
            attr_rows = (
                f"<tr><th>Kurumsal Personel</th><td><strong>{html.escape(str(cr['employee_name']))}</strong> ({html.escape(str(cr['employee_email']))}) · {html.escape(str(cr['department']))}</td></tr>"
                f"<tr><th>Hedef Bilgisayar (PC) &amp; IP</th><td><code>{html.escape(str(cr['pc_hostname']))}</code> ({html.escape(str(cr['pc_ip']))})</td></tr>"
                f"<tr><th>İndirme Durumu</th><td>{html.escape(str(cr['status']))} ({cr['download_count']} kez · Son: {html.escape(str(cr.get('last_downloaded_utc') or '—'))})</td></tr>"
            )
        html_body = f"""<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <title>Adli Analiz Raporu — {html.escape(rec['case_id'])}</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 32px; color: #0f172a; line-height: 1.5; }}
    h1 {{ font-size: 20px; border-bottom: 2px solid #0f172a; padding-bottom: 8px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
    th, td {{ text-align: left; padding: 8px 10px; border: 1px solid #cbd5e1; font-size: 13px; }}
    th {{ background: #f1f5f9; width: 260px; }}
    code {{ font-family: Consolas, monospace; font-size: 12px; }}
    .notice {{ background: #f8fafc; border-left: 4px solid #1b4d7a; padding: 12px; font-size: 12px; margin-top: 20px; }}
  </style>
</head>
<body>
  <h1>Adli Filigran Analiz ve Delil Zinciri Raporu</h1>
  <table>
    <tr><th>Vaka Kimliği (Case ID)</th><td>{html.escape(rec['case_id'])}</td></tr>
    <tr><th>Analiz Tarihi (UTC)</th><td>{html.escape(rec['analyzed_at_utc'])}</td></tr>
    <tr><th>Adli Analist</th><td>{html.escape(rec['analyst_id'])}</td></tr>
    <tr><th>Delil Dosyası</th><td>{html.escape(rec['evidence_filename'])} ({rec['evidence_size_bytes']} bayt)</td></tr>
    <tr><th>Delil SHA-256 Özeti</th><td><code>{html.escape(rec['evidence_sha256'])}</code></td></tr>
    <tr><th>Karar (Verdict)</th><td><strong>{html.escape(rec['verdict'])}</strong></td></tr>
    <tr><th>ENFSI Olabilirlik Oranı (LR)</th><td><strong>log10(LR) = {html.escape(str(enfsi_log10))}</strong> | {html.escape(str(enfsi_scale))}</td></tr>
    <tr><th>İşbirliği / Anomali Tespiti</th><td>{html.escape(str(collusion_st))}</td></tr>
    <tr><th>Belge Müdahale Sınıfı</th><td>{html.escape(str(doc_cond))}</td></tr>
    <tr><th>Tarama Geçişi / Çekim Kalitesi</th><td>{html.escape(str(scan_pass))} | {html.escape(str(cap_grade))}</td></tr>
    <tr><th>Kurtarılan Oturum Kimliği</th><td>{rec['recovered_session_id']}</td></tr>
    <tr><th>CRC-16 / BCH Durumu</th><td>CRC Geçerli: {rec['crc_valid']} | BCH Düzeltilen Bit: {rec['bch_errors_corrected']}</td></tr>
    <tr><th>Döşeme Uzlaşısı</th><td>{rec['tiles_valid_consensus']} / {rec['tiles_total']} blok</td></tr>
    <tr><th>Adli Güven Skoru</th><td>{rec['confidence_score']} / 100</td></tr>
    <tr><th>Teorik Yanlış Pozitif Olasılığı</th><td>{rec['theoretical_pfa']:.3e}</td></tr>
    <tr><th>İşlem Süresi</th><td>{rec['processing_time_ms']} ms</td></tr>
    <tr><th>Eşleşen Erişim Günlüğü</th><td>Kullanıcı: {html.escape(str(matched.get('user_id', '—')))} | Belge: {html.escape(str(matched.get('document_title', '—')))} | Zaman: {html.escape(str(matched.get('created_at_utc', '—')))}</td></tr>
    {attr_rows}
  </table>
  <div class="notice">
    <strong>Hukuki ve Teknik Not:</strong> Sistem çıktısı tek başına delil değil, delil zinciri kaydı ve ENFSI olasılıksal destek ölçeği ile sunulan bir soruşturma ipucudur. Oturum günlükleri KVKK kapsamında yalnızca yetkili erişim ve tanımlı saklama süresiyle tutulur.
  </div>
</body>
</html>"""
        return HTMLResponse(content=html_body)

    @app.post("/api/capture-helper/page")
    def capture_helper(
        document_id: str | None = Form(None),
        session_id: int | None = Form(None),
        engine: str = Form("auto"),
    ) -> dict[str, Any]:
        try:
            return service.generate_capture_helper_page(
                document_id=document_id,
                session_id=session_id,
                engine_name=engine,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/demo/simulate-exam-marks")
    async def simulate_exam_marks(
        file: UploadFile = File(...),
        seed: int = Form(42),
        include_redaction: bool = Form(True),
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty image uploaded")
        return service.simulate_exam_marks_on_image(
            image_bytes=raw,
            seed=seed,
            include_redaction=include_redaction,
        )

    @app.post("/api/demo/simulate-attack")
    async def simulate_attack(
        file: UploadFile = File(...),
        attack_type: str = Form("exam_marks"),
        engine: str = Form("auto"),
        seed: int = Form(42),
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty image uploaded")
        try:
            return service.simulate_attack_on_image(
                image_bytes=raw,
                attack_type=attack_type,
                engine_name=engine,
                seed=seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/h3/save-capture")
    async def save_h3_capture(
        file: UploadFile = File(...),
        session_id: int = Form(...),
        device_id: str = Form("phone_A"),
        screen_id: str = Form("screen_1"),
        distance_cm: float = Form(50.0),
        angle_deg: float = Form(15.0),
        messaging_app: str = Form("none"),
        split: str = Form("train"),
        corners_json: str = Form(""),
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty photo uploaded")
        return service.save_h3_capture(
            image_bytes=raw,
            filename=file.filename or "capture.jpg",
            session_id=session_id,
            device_id=device_id,
            screen_id=screen_id,
            distance_cm=distance_cm,
            angle_deg=angle_deg,
            messaging_app=messaging_app,
            split=split,
            corners_json=corners_json,
        )

    @app.get("/api/h3/manifest")
    def get_h3_manifest() -> dict[str, Any]:
        return service.get_h3_manifest_summary()

    @app.get("/api/academic/summary")
    def get_academic_summary() -> dict[str, Any]:
        sources = {
            "eval_trained": Path("runs/eval_trained/evaluation_results.json"),
            "stress_suite": Path("runs/academic_report/stress_suite_results.json"),
            "meta_verifier": Path("runs/academic_onnx/meta_benchmark_results.json"),
            "leakage_ood_audit": Path("runs/leakage_ood_audit/audit_results.json"),
            "adversarial_suite": Path("runs/adversarial_eval/adversarial_results.json"),
            "real_external_funsd": Path("runs/real_external_benchmark/funsd_benchmark_results.json"),
        }
        payload: dict[str, Any] = {}
        for key, path in sources.items():
            if path.is_file():
                try:
                    payload[key] = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    payload[key] = None
            else:
                payload[key] = None
        return payload

    @app.post("/api/exams/create-batch")
    async def create_exam_batch(
        exam_title: str = Form(...),
        course_code: str = Form("BLM304"),
        students_json: str = Form(...),
        engine: str = Form("auto"),
        include_visible_student_banner: bool = Form(False),
        file: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        try:
            students = json.loads(students_json)
            if not isinstance(students, list) or not students:
                raise ValueError("students_json en az 1 öğrenci içermelidir.")
            file_bytes = await file.read() if file is not None else None
            filename = file.filename if file is not None else None
            return service.create_exam_batch(
                exam_title=exam_title,
                course_code=course_code,
                students=students,
                engine_name=engine,
                file_bytes=file_bytes,
                filename=filename,
                include_visible_student_banner=include_visible_student_banner,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/exams/distributions")
    def list_exam_distributions(limit: int = 200, batch_id: str | None = None) -> dict[str, Any]:
        return {"records": service.db.list_exam_distributions(limit=limit, batch_id=batch_id)}

    @app.get("/api/exams/batches/{batch_id}/zip")
    def download_exam_batch_zip(batch_id: str):
        p = service.get_exam_zip_path(batch_id)
        if p is None:
            raise HTTPException(status_code=404, detail=f"Exam batch {batch_id} not found")
        return FileResponse(path=str(p), media_type="application/zip", filename=f"{Path(batch_id).name}.zip")

    @app.get("/api/exams/batches/{batch_id}/merged-pdf")
    def download_exam_merged_pdf(batch_id: str):
        p = service.get_exam_merged_pdf_path(batch_id)
        if p is None:
            raise HTTPException(status_code=404, detail=f"Merged PDF for exam batch {batch_id} not found")
        return FileResponse(
            path=str(p),
            media_type="application/pdf",
            filename=f"{Path(batch_id).name}_tum_sinif.pdf",
        )

    @app.get("/api/exams/batches/{batch_id}/attendance-sheet")
    def download_exam_attendance_sheet(batch_id: str):
        res = service.export_exam_attendance_sheet(batch_id)
        if res is None:
            raise HTTPException(status_code=404, detail=f"Attendance sheet for exam batch {batch_id} not found")
        content, media, fname = res
        return Response(
            content=content,
            media_type=media,
            headers={"Content-Disposition": f'inline; filename="{fname}"'},
        )

    @app.get("/api/exams/audit-export")
    def exam_audit_export(format: str = "csv"):
        content, media, fname = service.export_exam_audit(fmt=format)
        disp = "inline" if format.lower() == "html" else "attachment"
        return Response(
            content=content,
            media_type=media,
            headers={"Content-Disposition": f'{disp}; filename="{fname}"'},
        )

    @app.get("/api/distributions/copy/{session_id}")
    def get_distribution_copy(session_id: int) -> dict[str, Any]:
        data = service.get_distribution_copy_b64(session_id)
        if data is None:
            raise HTTPException(status_code=404, detail=f"Copy for session {session_id} not found")
        return data

    @app.post("/api/corporate/distribute")
    async def distribute_corporate(
        document_title: str = Form(...),
        classification: str = Form("GİZLİ — HİZMETE ÖZEL"),
        document_id: str | None = Form(None),
        recipients_json: str = Form(...),
        engine: str = Form("auto"),
        file: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        try:
            recipients = json.loads(recipients_json)
            if not isinstance(recipients, list) or not recipients:
                raise ValueError("recipients_json en az 1 personel/PC içermelidir.")
            file_bytes = await file.read() if file is not None else None
            filename = file.filename if file is not None else None
            return service.create_corporate_distribution(
                document_title=document_title,
                classification=classification,
                recipients=recipients,
                engine_name=engine,
                document_id=document_id,
                file_bytes=file_bytes,
                filename=filename,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/corporate/distributions")
    def list_corporate_distributions(limit: int = 200) -> dict[str, Any]:
        return {"records": service.db.list_corporate_distributions(limit=limit)}

    @app.get("/api/corporate/download/{token}")
    def download_corporate_copy(token: str, request: Request, fmt: str = "pdf"):
        client_ip = request.client.host if request.client else "127.0.0.1"
        ua = request.headers.get("user-agent", "")
        res = service.download_corporate_copy(token=token, fmt=fmt, client_ip=client_ip, user_agent=ua)
        if res is None:
            raise HTTPException(status_code=404, detail="Distribution token not found")
        raw, media, dl_name = res
        return Response(
            content=raw,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
        )

    @app.get("/api/exams/template-csv")
    def exam_roster_template():
        csv_body = (
            "student_no,student_name,exam_room,booklet_group\n"
            "220104011,Zeynep Kaya,Amfi B2,A\n"
            "220104024,Emre Demir,Amfi B2,B\n"
            "220104037,Elif Arslan,Salon C1,A\n"
            "220104052,Kerem Şahin,Salon C1,B\n"
        )
        return Response(
            content=b"\xef\xbb\xbf" + csv_body.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="ogrenci_listesi_sablon.csv"'},
        )

    @app.post("/api/exams/parse-roster")
    async def parse_exam_roster(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Boş liste dosyası.")
        try:
            students = service.parse_student_roster_file(raw, file.filename or "roster.csv")
            return {"count": len(students), "students": students}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/corporate/template-csv")
    def corporate_roster_template():
        csv_body = (
            "employee_name,employee_email,department,pc_hostname,pc_ip\n"
            "Ahmet Yılmaz,ahmet.yilmaz@kurum.local,Finans,FIN-PC-014,10.10.2.14\n"
            "Merve Çelik,merve.celik@kurum.local,Hukuk,HUKUK-NB-007,10.10.4.7\n"
            "Caner Aydın,caner.aydin@kurum.local,Bilgi İşlem,BT-WS-022,10.10.1.22\n"
            "Selin Aksoy,selin.aksoy@kurum.local,Yönetim,YNT-MAC-003,10.10.9.3\n"
        )
        return Response(
            content=b"\xef\xbb\xbf" + csv_body.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="kurumsal_pc_sablon.csv"'},
        )

    @app.post("/api/corporate/parse-roster")
    async def parse_corporate_roster(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Boş liste dosyası.")
        try:
            recipients = service.parse_corporate_roster_file(raw, file.filename or "pc_roster.csv")
            return {"count": len(recipients), "recipients": recipients}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/corporate/audit-export")
    def corporate_audit_export(format: str = "csv"):
        raw, media, fname = service.export_corporate_audit(fmt=format)
        if format.lower() == "html":
            return HTMLResponse(content=raw.decode("utf-8"))
        return Response(
            content=raw,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    static_dir = Path(__file__).parent / "static"
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

    return app


app = create_app()
