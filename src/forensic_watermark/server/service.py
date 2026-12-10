"""Core business logic for document viewing, watermarking, perspective analysis, and chain of custody."""

from __future__ import annotations

import base64
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..data.real_captures import load_real_capture_manifest, validate_device_splits
from ..data.synthetic_docs import SyntheticDocumentGenerator
from ..forensics.adversarial import (
    bilateral_denoise,
    collusion_2user_average,
    print_scan_simulation,
)
from ..forensics.explainability import (
    assess_collusion_anomaly,
    compute_enfsi_likelihood_ratio,
    render_amplified_residual_map,
    render_tile_confidence_heatmap,
)
from ..forensics.occlusion_detector import apply_exam_annotations, detect_document_modifications
from ..pipeline.onnx_runtime import DWTDCTEngine, ONNXWatermarkEngine
from ..pipeline.perspective import order_corners, rectify_document, suggest_document_corners
from ..pipeline.scanner import adaptive_deep_scan
from ..pipeline.tiling import embed_tiled_page
from .database import ForensicDatabase

DEMO_DOCUMENTS = [
    {
        "document_id": "DOC-2026-FIN",
        "title": "2026 Q4 Bütçe Revizyonu ve Tedarik Sözleşmesi",
        "classification": "GİZLİ — HİZMETE ÖZEL",
        "institution": "KUZEY FİNANSAL DENETİM KURULU",
        "seed": 101,
    },
    {
        "document_id": "DOC-2026-SEC",
        "title": "Ağ Segmentasyonu ve Sıfır Güven Mimari Geçiş Planı",
        "classification": "KURUM İÇİ — DAĞITIM YASAKTIR",
        "institution": "MERKEZ AR-GE VE SİBER GÜVENLİK DİREKTÖRLÜĞÜ",
        "seed": 202,
    },
    {
        "document_id": "DOC-2026-DLP",
        "title": "Kurumsal Veri Sızıntısı Önleme (DLP) Denetim Raporu",
        "classification": "GİZLİ — HİZMETE ÖZEL",
        "institution": "ANADOLU SAVUNMA TEKNOLOJİLERİ A.Ş.",
        "seed": 303,
    },
    {
        "document_id": "DOC-2026-IR",
        "title": "Olay Müdahale ve Adli Delil Muhafaza Prosedürü",
        "classification": "CONFIDENTIAL — INTERNAL ONLY",
        "institution": "ORION ENTERPRISE SECURITY LABS",
        "seed": 404,
    },
    {
        "document_id": "DOC-2026-EXAM",
        "title": "YZM365 Adli Bilişim Final Sınav Kağıdı — Kurmaca",
        "classification": "SINAV EVRAKI — GİZLİ",
        "institution": "SAMSUN ÜNİVERSİTESİ YAZILIM MÜHENDİSLİĞİ",
        "seed": 505,
    },
]


def _rgb_to_png_base64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_uploaded_image_bytes(raw_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


class ForensicWatermarkService:
    """Orchestrates document rendering, watermarking, forensic decoding, and custody persistence."""

    def __init__(
        self,
        db_path: str | Path = "data/forensic_watermark.db",
        onnx_dir: str | Path = "models/onnx",
        h3_dir: str | Path | None = None,
    ) -> None:
        self.db = ForensicDatabase(db_path=db_path)
        self.onnx_dir = Path(onnx_dir)
        self.h3_dir = Path(h3_dir) if h3_dir is not None else (Path(db_path).parent / "h3_captures")
        self.doc_gen = SyntheticDocumentGenerator()
        self.dwt_engine = DWTDCTEngine()
        self._onnx_engine: ONNXWatermarkEngine | None = None

    def _get_onnx_engine(self) -> ONNXWatermarkEngine | None:
        enc = self.onnx_dir / "encoder.onnx"
        dec = self.onnx_dir / "decoder.onnx"
        if enc.is_file() and dec.is_file():
            if self._onnx_engine is None:
                self._onnx_engine = ONNXWatermarkEngine(enc, dec)
            return self._onnx_engine
        return None

    def resolve_engine(self, requested: str = "auto"):
        req = (requested or "auto").lower()
        onnx_eng = self._get_onnx_engine()
        if req == "onnx":
            if onnx_eng is None:
                raise FileNotFoundError(
                    f"ONNX weights not found in '{self.onnx_dir}'. Train & export ONNX first, or use 'auto'/'dwt_dct'."
                )
            return onnx_eng
        if req == "dwt_dct":
            return self.dwt_engine
        return onnx_eng if onnx_eng is not None else self.dwt_engine

    def health_info(self) -> dict[str, Any]:
        onnx_available = self._get_onnx_engine() is not None
        return {
            "status": "ok",
            "active_auto_engine": "onnx" if onnx_available else "dwt_dct",
            "onnx_available": onnx_available,
            "dwt_dct_available": True,
        }

    def render_document_page(
        self,
        document_id: str | None = None,
        file_bytes: bytes | None = None,
        filename: str | None = None,
    ) -> tuple[np.ndarray, str, str]:
        """Render either a built-in fictional demo doc or an uploaded PNG/JPG/TXT/PDF to an off-white RGB page."""
        if file_bytes:
            fname = (filename or "uploaded_doc").lower()
            if fname.endswith(".pdf"):
                import pypdfium2 as pdfium

                pdf = pdfium.PdfDocument(file_bytes)
                page = pdf[0]
                pil_img = page.render(scale=2.0).to_pil().convert("RGB")
                pil_img = pil_img.resize((1024, 1536), Image.Resampling.BICUBIC)
                # Gently pull pure 255 white down to off-white 246 to preserve watermark headroom
                arr = np.clip(np.asarray(pil_img, dtype=np.uint8), 0, 246)
                return arr, f"UPL-{uuid.uuid4().hex[:6].upper()}", filename or "Yüklenen PDF Belgesi"
            if fname.endswith(".txt"):
                text = file_bytes.decode("utf-8", errors="replace")
                paragraphs = [p.strip() for p in text.splitlines() if p.strip()][:6]
                pil_img = self.doc_gen.generate_page(
                    seed=777,
                    title=filename or "Yüklenen Metin Belgesi",
                    classification="GİZLİ — ÖZEL YÜKLEME",
                    body_paragraphs=paragraphs or ["Boş belge içeriği."],
                )
                return np.asarray(pil_img, dtype=np.uint8), f"UPL-{uuid.uuid4().hex[:6].upper()}", filename or "Metin Belgesi"

            # Image upload (PNG/JPG)
            pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            pil_img = pil_img.resize((1024, 1536), Image.Resampling.BICUBIC)
            arr = np.clip(np.asarray(pil_img, dtype=np.uint8), 0, 248)
            return arr, f"UPL-{uuid.uuid4().hex[:6].upper()}", filename or "Yüklenen Belge Görüntüsü"

        doc = next((d for d in DEMO_DOCUMENTS if d["document_id"] == document_id), DEMO_DOCUMENTS[0])
        pil_img = self.doc_gen.generate_page(
            seed=int(doc["seed"]),
            title=doc["title"],
            classification=doc["classification"],
            institution=doc["institution"],
            doc_code=doc["document_id"],
        )
        return np.asarray(pil_img, dtype=np.uint8), doc["document_id"], doc["title"]

    def create_view_session(
        self,
        user_id: str,
        document_id: str | None = None,
        engine_name: str = "auto",
        file_bytes: bytes | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        engine = self.resolve_engine(engine_name)
        page_rgb, resolved_doc_id, doc_title = self.render_document_page(
            document_id=document_id,
            file_bytes=file_bytes,
            filename=filename,
        )
        session_id = self.db.allocate_unique_session_id()
        wm_page, embed_metrics = embed_tiled_page(
            page_rgb=page_rgb,
            session_id=session_id,
            block_encoder_fn=engine.encode_tiles,
        )
        log_record = self.db.insert_access_log(
            session_id=session_id,
            user_id=user_id or "demo.kullanici",
            document_id=resolved_doc_id,
            document_title=doc_title,
            page_count=1,
            engine_used=engine.name,
        )
        return {
            "session_id": session_id,
            "engine_used": engine.name,
            "document_id": resolved_doc_id,
            "document_title": doc_title,
            "embed_metrics": embed_metrics,
            "access_log": log_record,
            "watermarked_image_b64": _rgb_to_png_base64(wm_page),
            "residual_heatmap_b64": _rgb_to_png_base64(render_amplified_residual_map(page_rgb, wm_page, gain=20.0)),
            "width": int(wm_page.shape[1]),
            "height": int(wm_page.shape[0]),
        }

    def detect_corners(self, image_bytes: bytes) -> dict[str, Any]:
        rgb = _decode_uploaded_image_bytes(image_bytes)
        corners = suggest_document_corners(rgb)
        return {
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "corners": corners,
        }

    def analyze_suspect_photo(
        self,
        image_bytes: bytes,
        filename: str,
        analyst_id: str = "adli.uzman",
        corners: list[list[float]] | None = None,
        engine_name: str = "auto",
        enable_phase_search: bool = True,
        enable_deep_scan: bool = True,
    ) -> dict[str, Any]:
        # Compute raw-byte SHA-256 BEFORE any decoding or transformation
        evidence_sha256 = hashlib.sha256(image_bytes).hexdigest()
        rgb = _decode_uploaded_image_bytes(image_bytes)
        h, w = rgb.shape[:2]

        if corners is None:
            corners = [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]]

        ordered = order_corners(corners)
        full_ref = np.array(
            [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
            dtype=np.float32,
        )
        is_full_frame = bool(np.max(np.abs(ordered - full_ref)) <= 3.5)
        is_partial_crop = is_full_frame and (256 <= w <= 1024) and (256 <= h <= 1536) and (w < 980 or h < 1480)

        engine = self.resolve_engine(engine_name)
        if is_partial_crop:
            rectified = rgb
            decode_res, scan_pass_used, capture_quality = adaptive_deep_scan(
                rectified_rgb=rectified,
                block_decoder_fn=engine.decode_tiles,
                enable_phase_search=enable_phase_search,
                enable_deep_scan=enable_deep_scan,
            )
            if decode_res.verdict == "NO_WATERMARK_DETECTED":
                alt_rect = rectify_document(rgb, corners, output_size=(1024, 1536))
                alt_dec, alt_pass, alt_qual = adaptive_deep_scan(
                    rectified_rgb=alt_rect,
                    block_decoder_fn=engine.decode_tiles,
                    enable_phase_search=enable_phase_search,
                    enable_deep_scan=enable_deep_scan,
                )
                if alt_dec.verdict != "NO_WATERMARK_DETECTED":
                    rectified, decode_res, scan_pass_used, capture_quality = alt_rect, alt_dec, alt_pass, alt_qual
        else:
            rectified = rectify_document(rgb, corners, output_size=(1024, 1536))
            decode_res, scan_pass_used, capture_quality = adaptive_deep_scan(
                rectified_rgb=rectified,
                block_decoder_fn=engine.decode_tiles,
                enable_phase_search=enable_phase_search,
                enable_deep_scan=enable_deep_scan,
            )
            if (
                decode_res.verdict == "NO_WATERMARK_DETECTED"
                and is_full_frame
                and (256 <= min(h, w))
                and (max(h, w) <= 1600)
                and (h, w) != (1536, 1024)
            ):
                alt_dec, alt_pass, alt_qual = adaptive_deep_scan(
                    rectified_rgb=rgb,
                    block_decoder_fn=engine.decode_tiles,
                    enable_phase_search=enable_phase_search,
                    enable_deep_scan=enable_deep_scan,
                )
                if alt_dec.verdict != "NO_WATERMARK_DETECTED":
                    rectified, decode_res, scan_pass_used, capture_quality = rgb, alt_dec, f"{alt_pass}+native", alt_qual
        mod_report = detect_document_modifications(
            rectified_rgb=rectified,
            tile_diagnostics=decode_res.tile_diagnostics,
            crc_valid=decode_res.crc_valid,
            recovered_session_id=decode_res.session_id,
        )
        enfsi_lr = compute_enfsi_likelihood_ratio(
            crc_valid=decode_res.crc_valid,
            theoretical_pfa=decode_res.theoretical_pfa,
            tiles_valid_consensus=decode_res.tiles_valid_consensus,
            tiles_total=decode_res.tiles_total,
            bch_errors_corrected=decode_res.bch_errors_corrected,
        )
        collusion_anomaly = assess_collusion_anomaly(
            tile_diagnostics=decode_res.tile_diagnostics,
            crc_valid=decode_res.crc_valid,
        )
        tile_heatmap_rgb = render_tile_confidence_heatmap(
            rectified_rgb=rectified,
            tile_diagnostics=decode_res.tile_diagnostics,
            recovered_session_id=decode_res.session_id,
        )

        matched_log = (
            self.db.get_access_log(decode_res.session_id)
            if (decode_res.crc_valid and decode_res.session_id is not None)
            else None
        )

        case_id = f"CASE-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
        analyzed_at = datetime.now(timezone.utc).isoformat()
        analysis_params = {
            "engine_used": engine.name,
            "rectified_size": [1024, 1536],
            "tile_size": 256,
            "enable_phase_search": bool(enable_phase_search),
            "enable_deep_scan": bool(enable_deep_scan),
            "scan_pass_used": scan_pass_used,
            "capture_quality_grade": capture_quality.overall_scan_grade,
            "document_condition": mod_report.document_condition,
            "modification_counts": mod_report.counts,
            "enfsi_log10_lr": enfsi_lr["log10_lr"],
            "enfsi_verbal_scale": enfsi_lr["verbal_scale_tr"],
            "collusion_status": collusion_anomaly["status"],
        }

        custody_record = {
            "case_id": case_id,
            "evidence_filename": filename,
            "evidence_sha256": evidence_sha256,
            "evidence_size_bytes": len(image_bytes),
            "analyst_id": analyst_id or "adli.uzman",
            "analyzed_at_utc": analyzed_at,
            "corners": corners,
            "analysis_params": analysis_params,
            "recovered_session_id": decode_res.session_id,
            "crc_valid": decode_res.crc_valid,
            "bch_errors_corrected": decode_res.bch_errors_corrected,
            "tiles_total": decode_res.tiles_total,
            "tiles_valid_consensus": decode_res.tiles_valid_consensus,
            "confidence_score": decode_res.confidence_score,
            "theoretical_pfa": decode_res.theoretical_pfa,
            "verdict": decode_res.verdict,
            "matched_log_snapshot": matched_log,
            "processing_time_ms": decode_res.elapsed_ms,
        }
        self.db.insert_custody_record(custody_record)

        return {
            "custody": custody_record,
            "decode_result": decode_res.to_dict(),
            "scan_pass_used": scan_pass_used,
            "capture_quality": capture_quality.to_dict(),
            "modification_report": mod_report.to_dict(),
            "enfsi_lr": enfsi_lr,
            "collusion_anomaly": collusion_anomaly,
            "matched_access_log": matched_log,
            "rectified_image_b64": _rgb_to_png_base64(rectified),
            "tile_heatmap_b64": _rgb_to_png_base64(tile_heatmap_rgb),
            "legal_notice": (
                "Sistem çıktısı tek başına kesin delil değil, delil zinciri kaydı ve nicel güven skoru "
                "ile sunulan bir adli soruşturma ipucudur. Oturum günlükleri KVKK kapsamında saklanır."
            ),
        }

    def simulate_exam_marks_on_image(
        self,
        image_bytes: bytes,
        seed: int = 42,
        include_redaction: bool = True,
    ) -> dict[str, Any]:
        """Overlay realistic handwriting/pen marks, highlighter, and optional redaction onto a page."""
        rgb = _decode_uploaded_image_bytes(image_bytes)
        marked = apply_exam_annotations(rgb, seed=seed, include_redaction=include_redaction)
        return {
            "width": int(marked.shape[1]),
            "height": int(marked.shape[0]),
            "include_redaction": bool(include_redaction),
            "annotated_image_b64": _rgb_to_png_base64(marked),
        }

    def generate_capture_helper_page(
        self,
        document_id: str | None = None,
        session_id: int | None = None,
        engine_name: str = "auto",
    ) -> dict[str, Any]:
        """Generate a watermarked page with subtle outer corner calibration markers for H3 phone capture."""
        engine = self.resolve_engine(engine_name)
        page_rgb, resolved_doc_id, doc_title = self.render_document_page(document_id=document_id)
        sid = session_id if session_id is not None else self.db.allocate_unique_session_id()
        wm_page, metrics = embed_tiled_page(page_rgb, sid, engine.encode_tiles)

        # Draw subtle corner L-fiducials at 12px inset to aid 4-corner ground-truth annotation
        pil = Image.fromarray(wm_page)
        draw = ImageDraw.Draw(pil)
        w, h = pil.size
        c = (40, 90, 160)
        m = 10
        arm = 24
        for (x, y, dx, dy) in [(m, m, 1, 1), (w - m, m, -1, 1), (w - m, h - m, -1, -1), (m, h - m, 1, -1)]:
            draw.line([(x, y), (x + dx * arm, y)], fill=c, width=3)
            draw.line([(x, y), (x, y + dy * arm)], fill=c, width=3)

        out_arr = np.asarray(pil, dtype=np.uint8)
        return {
            "session_id": int(sid),
            "document_id": resolved_doc_id,
            "document_title": doc_title,
            "engine_used": engine.name,
            "embed_metrics": metrics,
            "image_b64": _rgb_to_png_base64(out_arr),
            "manifest_template_row": f"captures/photo_{sid}.jpg,{sid},phone_A,screen_1,50,15,none,train,\"\"",
        }

    def simulate_attack_on_image(
        self,
        image_bytes: bytes,
        attack_type: str = "exam_marks",
        engine_name: str = "auto",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Apply realistic/adversarial distortions to a watermarked page for interactive testing."""
        rgb = _decode_uploaded_image_bytes(image_bytes)
        h, w = rgb.shape[:2]
        atk = (attack_type or "exam_marks").lower()

        if atk == "exam_marks":
            out = apply_exam_annotations(rgb, seed=seed, include_redaction=True)
        elif atk == "bad_photo_180":
            rot = cv2.rotate(rgb, cv2.ROTATE_180).astype(np.float32)
            rot[..., 0] *= 1.03
            rot[..., 1] *= 0.94
            rot[..., 2] *= 0.78
            blurred = cv2.GaussianBlur(np.clip(np.round(rot), 0, 255).astype(np.uint8), (3, 3), 0.7)
            buf = io.BytesIO()
            Image.fromarray(blurred).save(buf, format="JPEG", quality=65)
            buf.seek(0)
            out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
        elif atk == "whatsapp_compress":
            sm = cv2.resize(rgb, (int(w * 0.70), int(h * 0.70)), interpolation=cv2.INTER_AREA)
            up = cv2.resize(sm, (w, h), interpolation=cv2.INTER_CUBIC)
            buf = io.BytesIO()
            Image.fromarray(up).save(buf, format="JPEG", quality=60)
            buf.seek(0)
            out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
        elif atk == "crop_50pct_arbitrary":
            ch, cw = max(256, int(h * np.sqrt(0.5))), max(256, int(w * np.sqrt(0.5)))
            ox = 37 if w >= cw + 37 else 0
            oy = 73 if h >= ch + 73 else 0
            out = rgb[oy : oy + ch, ox : ox + cw]
        elif atk == "tilt_7deg":
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 7.0, 1.0)
            out = cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        elif atk == "bilateral_denoise":
            out = bilateral_denoise(rgb)
        elif atk == "print_scan":
            out = print_scan_simulation(rgb, seed=seed)
        elif atk == "collusion_2user":
            engine = self.resolve_engine(engine_name)
            wm_b, _ = embed_tiled_page(rgb, 999888, engine.encode_tiles)
            out = collusion_2user_average(rgb, wm_b)
        else:
            raise ValueError(f"Unsupported attack_type '{attack_type}'")

        return {
            "attack_type": atk,
            "width": int(out.shape[1]),
            "height": int(out.shape[0]),
            "attacked_image_b64": _rgb_to_png_base64(out),
        }

    def save_h3_capture(
        self,
        image_bytes: bytes,
        filename: str,
        session_id: int,
        device_id: str,
        screen_id: str = "screen_1",
        distance_cm: float = 50.0,
        angle_deg: float = 15.0,
        messaging_app: str = "none",
        split: str = "train",
        corners_json: str = "",
    ) -> dict[str, Any]:
        """Persist a real phone capture image and append a validated row to data/h3_captures/manifest.csv."""
        img_dir = self.h3_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.h3_dir / "manifest.csv"

        ext = Path(filename or "capture.jpg").suffix.lower() or ".jpg"
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            ext = ".jpg"
        safe_dev = "".join(c for c in (device_id or "phone_A") if c.isalnum() or c in ("_", "-")) or "phone_A"
        out_name = f"{safe_dev}_sid{int(session_id)}_{uuid.uuid4().hex[:6]}{ext}"
        out_path = img_dir / out_name
        out_path.write_bytes(image_bytes)

        fields = ["image_path", "session_id", "device_id", "screen_id", "distance_cm", "angle_deg", "messaging_app", "split", "corners_json"]
        write_hdr = not manifest_path.is_file()
        row = {
            "image_path": f"images/{out_name}",
            "session_id": int(session_id),
            "device_id": safe_dev,
            "screen_id": screen_id.strip() or "screen_1",
            "distance_cm": float(distance_cm),
            "angle_deg": float(angle_deg),
            "messaging_app": messaging_app.strip() or "none",
            "split": split.strip().lower() if split.strip().lower() in {"train", "test"} else "train",
            "corners_json": corners_json.strip(),
        }
        with open(manifest_path, "a" if not write_hdr else "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if write_hdr:
                writer.writeheader()
            writer.writerow(row)

        summary = self.get_h3_manifest_summary()
        summary["saved_row"] = row
        return summary

    def get_h3_manifest_summary(self) -> dict[str, Any]:
        """Return live H3 capture dataset counts, device breakdown, and leakage status."""
        manifest_path = self.h3_dir / "manifest.csv"
        if not manifest_path.is_file():
            return {
                "manifest_path": str(manifest_path),
                "total_captures": 0,
                "target_captures": 300,
                "train_count": 0,
                "test_count": 0,
                "train_devices": [],
                "test_devices": [],
                "device_disjoint_ok": True,
                "leakage_warning": None,
                "recent_rows": [],
            }

        records = load_real_capture_manifest(manifest_path)
        train_devs = sorted({r.device_id for r in records if r.split == "train"})
        test_devs = sorted({r.device_id for r in records if r.split == "test"})
        leak_msg = None
        disjoint_ok = True
        try:
            validate_device_splits(records)
        except ValueError as exc:
            disjoint_ok = False
            leak_msg = str(exc)

        recent = [
            {
                "image_path": r.image_path.name,
                "session_id": r.session_id,
                "device_id": r.device_id,
                "screen_id": r.screen_id,
                "distance_cm": r.distance_cm,
                "angle_deg": r.angle_deg,
                "messaging_app": r.messaging_app,
                "split": r.split,
            }
            for r in records[-10:][::-1]
        ]
        return {
            "manifest_path": str(manifest_path),
            "total_captures": len(records),
            "target_captures": 300,
            "train_count": sum(1 for r in records if r.split == "train"),
            "test_count": sum(1 for r in records if r.split == "test"),
            "train_devices": train_devs,
            "test_devices": test_devs,
            "device_disjoint_ok": disjoint_ok,
            "leakage_warning": leak_msg,
            "recent_rows": recent,
        }
