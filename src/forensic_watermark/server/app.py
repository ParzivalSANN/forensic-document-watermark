"""FastAPI application exposing document viewing, 4-corner forensic analysis, and custody logs."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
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

    static_dir = Path(__file__).parent / "static"
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

    return app


app = create_app()
