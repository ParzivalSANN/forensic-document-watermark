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
import zipfile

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
from ..pipeline.perspective import (
    classify_horizontal_edges,
    order_corners,
    rectify_document,
    rectify_partial_document,
    suggest_document_corner_candidates,
    suggest_document_corners,
)
from ..pipeline.scanner import (
    adaptive_deep_scan,
    assess_capture_quality,
    partial_page_scale_offset_search,
    sift_align_to_reference,
)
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
        distributions_dir: str | Path | None = None,
    ) -> None:
        self.db = ForensicDatabase(db_path=db_path)
        self.onnx_dir = Path(onnx_dir)
        self.h3_dir = Path(h3_dir) if h3_dir is not None else (Path(db_path).parent / "h3_captures")
        self.distributions_dir = (
            Path(distributions_dir)
            if distributions_dir is not None
            else (Path(db_path).parent / "distributions")
        )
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

    def _collect_sift_reference_templates(self, max_templates: int = 6) -> list[tuple[str, np.ndarray]]:
        """Collect unique stored distribution page-1 templates (deduplicated per batch/distribution) for SIFT fallback."""
        templates: list[tuple[str, np.ndarray]] = []
        seen_groups: set[str] = set()
        for rec in self.db.list_corporate_distributions(limit=40):
            gid = rec["distribution_id"]
            if gid in seen_groups:
                continue
            p = self.distributions_dir / gid / f"copy_{int(rec['session_id'])}.png"
            if p.is_file():
                seen_groups.add(gid)
                templates.append((gid, np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)))
                if len(templates) >= max_templates:
                    return templates
        for rec in self.db.list_exam_distributions(limit=40):
            gid = rec["batch_id"]
            if gid in seen_groups:
                continue
            p = self.distributions_dir / gid / f"copy_{int(rec['session_id'])}.png"
            if p.is_file():
                seen_groups.add(gid)
                templates.append((gid, np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)))
                if len(templates) >= max_templates:
                    return templates
        return templates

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

    def render_document_pages(
        self,
        document_id: str | None = None,
        file_bytes: bytes | None = None,
        filename: str | None = None,
        max_pages: int = 10,
    ) -> tuple[list[np.ndarray], str, str]:
        """Render all pages (up to max_pages for PDFs, 1 page for images/text/demos) as off-white RGB arrays."""
        if file_bytes and (filename or "").lower().endswith(".pdf"):
            import pypdfium2 as pdfium

            pdf = pdfium.PdfDocument(file_bytes)
            pages: list[np.ndarray] = []
            for p_idx in range(min(len(pdf), max_pages)):
                pil_img = pdf[p_idx].render(scale=2.0).to_pil().convert("RGB")
                pil_img = pil_img.resize((1024, 1536), Image.Resampling.BICUBIC)
                pages.append(np.clip(np.asarray(pil_img, dtype=np.uint8), 0, 246))
            return pages, f"UPL-{uuid.uuid4().hex[:6].upper()}", filename or "Yüklenen PDF Belgesi"

        single, doc_id, title = self.render_document_page(
            document_id=document_id, file_bytes=file_bytes, filename=filename
        )
        return [single], doc_id, title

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

        corners_were_supplied = corners is not None
        candidate_quads: list[list[list[float]]] = []
        if corners is None:
            candidate_quads = suggest_document_corner_candidates(rgb, max_candidates=4)
            corners = candidate_quads[0]

        ordered = order_corners(corners)
        full_ref = np.array(
            [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
            dtype=np.float32,
        )
        is_full_frame = bool(np.max(np.abs(ordered - full_ref)) <= 3.5)
        is_partial_crop = is_full_frame and (256 <= w <= 1024) and (256 <= h <= 1536) and (w < 980 or h < 1480)

        engine = self.resolve_engine(engine_name)
        referee_hit = False
        partial_page_meta: dict[str, Any] | None = None

        def _quad_aspect(quad: list[list[float]]) -> float:
            oq = order_corners(quad)
            wt = max(1.0, float(np.linalg.norm(oq[1] - oq[0])))
            hv = 0.5 * (float(np.linalg.norm(oq[3] - oq[0])) + float(np.linalg.norm(oq[2] - oq[1])))
            return hv / wt

        if not corners_were_supplied and len(candidate_quads) > 1 and not is_partial_crop:
            # Decoder-as-referee: fast decode (deep scan off) across top 3-4 candidate quads
            for cand_idx, cand_quad in enumerate(candidate_quads[:4]):
                cand_asp = _quad_aspect(cand_quad)
                if 0.45 <= cand_asp < 1.32:
                    cand_rect, pmeta = rectify_partial_document(rgb, cand_quad, target_width=1024)
                else:
                    cand_rect, pmeta = rectify_document(rgb, cand_quad, output_size=(1024, 1536)), None
                cand_dec, cand_pass, cand_qual = adaptive_deep_scan(
                    rectified_rgb=cand_rect,
                    block_decoder_fn=engine.decode_tiles,
                    enable_phase_search=False,
                    enable_deep_scan=False,
                )
                if cand_dec.crc_valid and cand_dec.session_id is not None:
                    corners = cand_quad
                    rectified = cand_rect
                    decode_res = cand_dec
                    scan_pass_used = f"quad_referee_#{cand_idx + 1}+{cand_pass}"
                    capture_quality = cand_qual
                    partial_page_meta = pmeta
                    referee_hit = True
                    break

        top_aspect = _quad_aspect(corners)
        is_cropped_quad = (not is_full_frame) and (0.45 <= top_aspect < 1.32)

        if referee_hit:
            pass
        elif is_cropped_quad:
            # Aspect-preserving partial-page rectification (width=1024, height=1024*aspect) + scale/offset search
            rectified, partial_page_meta = rectify_partial_document(rgb, corners, target_width=1024)
            edge_cls = classify_horizontal_edges(rgb, corners)
            partial_page_meta.update(edge_cls)
            capture_quality = assess_capture_quality(rectified)

            p_res, p_pass, p_img = partial_page_scale_offset_search(
                partial_rgb=rectified,
                block_decoder_fn=engine.decode_tiles,
                scales=(1.0, 0.95, 1.05, 0.90, 1.10),
                top_clipped=bool(edge_cls["top_clipped"]),
                bottom_clipped=bool(edge_cls["bottom_clipped"]),
            )
            if p_res is not None:
                decode_res = p_res
                scan_pass_used = p_pass
                if p_img is not None:
                    rectified = p_img
            else:
                decode_res, scan_pass_used, capture_quality = adaptive_deep_scan(
                    rectified_rgb=rectified,
                    block_decoder_fn=engine.decode_tiles,
                    enable_phase_search=enable_phase_search,
                    enable_deep_scan=enable_deep_scan,
                )
        elif is_partial_crop:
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

        # SIFT template-assisted alignment fallback (handles taskbar-occluded / partially cropped phone photos)
        if decode_res.verdict == "NO_WATERMARK_DETECTED" and enable_deep_scan:
            for tmpl_id, ref_rgb in self._collect_sift_reference_templates(max_templates=6):
                sift_out = sift_align_to_reference(rgb, ref_rgb, min_inliers=25)
                if sift_out is None:
                    continue
                sift_aligned, inliers = sift_out
                s_dec, s_pass, s_qual = adaptive_deep_scan(
                    rectified_rgb=sift_aligned,
                    block_decoder_fn=engine.decode_tiles,
                    enable_phase_search=False,
                    enable_deep_scan=False,
                )
                if s_dec.crc_valid and s_dec.session_id is not None:
                    rectified, decode_res, scan_pass_used, capture_quality = (
                        sift_aligned,
                        s_dec,
                        f"sift_aligned({tmpl_id},inliers={inliers})+{s_pass}",
                        s_qual,
                    )
                    break
        mod_report = detect_document_modifications(
            rectified_rgb=rectified,
            tile_diagnostics=decode_res.tile_diagnostics,
            crc_valid=decode_res.crc_valid,
            recovered_session_id=decode_res.session_id,
        )
        # Capture-quality gate: measure actual page pixel width & aspect ratio in the source photo
        final_ordered = order_corners(corners)
        page_w_px = 0.5 * (
            float(np.linalg.norm(final_ordered[1] - final_ordered[0]))
            + float(np.linalg.norm(final_ordered[2] - final_ordered[3]))
        )
        page_h_px = 0.5 * (
            float(np.linalg.norm(final_ordered[3] - final_ordered[0]))
            + float(np.linalg.norm(final_ordered[2] - final_ordered[1]))
        )
        page_aspect = page_h_px / max(1.0, page_w_px)

        capture_warnings: list[str] = []
        if page_w_px < 500.0:
            capture_warnings.append(
                f"Sayfa fotoğrafta çok küçük (~{int(round(page_w_px))} px). Yaklaşıp tekrar çekin."
            )
        if page_h_px >= page_w_px * 0.75 and (page_aspect < 1.28 or page_aspect > 1.75):
            capture_warnings.append(
                "Sayfa kırpık görünüyor (kaydırılmış PDF veya görev çubuğu). Sayfanın tamamını gösterip tekrar çekin."
            )

        cq_dict = capture_quality.to_dict()
        cq_dict["page_width_px"] = round(page_w_px, 1)
        cq_dict["page_height_px"] = round(page_h_px, 1)
        cq_dict["page_aspect_ratio"] = round(page_aspect, 3)
        cq_dict["capture_warnings"] = capture_warnings

        mod_dict = mod_report.to_dict()
        if not decode_res.crc_valid:
            if capture_warnings or capture_quality.overall_scan_grade == "LOW":
                mod_dict["document_condition"] = "OKUNAMADI_YETERSIZ_KALITE"
            elif mod_dict.get("document_condition") == "UNWATERMARKED_CLEAN":
                mod_dict["document_condition"] = "IMZA_BULUNAMADI"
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
        attribution = (
            self.db.get_enriched_attribution(decode_res.session_id)
            if (decode_res.crc_valid and decode_res.session_id is not None)
            else None
        )
        snapshot = {**matched_log, "attribution": attribution} if matched_log is not None else None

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
            "document_condition": mod_dict["document_condition"],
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
            "matched_log_snapshot": snapshot,
            "processing_time_ms": decode_res.elapsed_ms,
        }
        self.db.insert_custody_record(custody_record)

        decode_dict = decode_res.to_dict()
        decode_dict["document_condition"] = mod_dict["document_condition"]

        partial_page_info: dict[str, Any] | None = None
        if partial_page_meta is not None:
            vis_pct = int(round(float(partial_page_meta.get("visible_area_pct", 100.0))))
            partial_page_info = {
                "is_partial_page": True,
                "visible_area_pct": vis_pct,
                "rectified_width": int(partial_page_meta.get("out_w", rectified.shape[1])),
                "rectified_height": int(partial_page_meta.get("out_h", rectified.shape[0])),
                "top_clipped": bool(partial_page_meta.get("top_clipped", False)),
                "bottom_clipped": bool(partial_page_meta.get("bottom_clipped", False)),
                "tiles_valid": int(decode_res.tiles_valid_consensus),
                "tiles_total": int(decode_res.tiles_total),
                "summary_tr": (
                    f"Kısmi sayfa: görünen alan ~%{vis_pct}, "
                    f"okunan blok {decode_res.tiles_valid_consensus}/{decode_res.tiles_total}"
                ),
            }

        return {
            "custody": custody_record,
            "decode_result": decode_dict,
            "scan_pass_used": scan_pass_used,
            "capture_quality": cq_dict,
            "capture_warnings": capture_warnings,
            "partial_page_info": partial_page_info,
            "modification_report": mod_dict,
            "enfsi_lr": enfsi_lr,
            "collusion_anomaly": collusion_anomaly,
            "matched_access_log": matched_log,
            "attribution": attribution,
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

    def _render_builtin_exam_page(self, exam_title: str, course_code: str, booklet_group: str = "A") -> np.ndarray:
        """Render a realistic 1024x1536 university exam paper when no custom file is uploaded."""
        paragraphs = [
            f"Ders Kodu: {course_code} | Kitapçık Grubu: {booklet_group} | Süre: 75 Dakika",
            "Yönerge: Bu sınav kitapçığı kişiye özel görünmez dijital filigran ile mühürlenmiştir. Cevaplarınızı ilgili boşluklara yazınız; sayfaların fotoğrafını çekmek ve paylaşmak yasaktır.",
            "Soru 1 (25 Puan): Bir kurumsal belgede delil bütünlüğü (SHA-256) neden görsel çözme işleminden önce ham baytlar üzerinden alınmalıdır? Delil zinciri (Chain of Custody) açısından açıklayınız.",
            "Soru 2 (25 Puan): BCH(96,40, t=9) hata düzeltme kodu ile CRC-16 doğrulamasının aynı anda kullanılmasının sahte pozitif olasılığı (PFA) üzerindeki etkisini yorumlayınız.",
            "Soru 3 (25 Puan): Bir belge %50 oranında hizasız kırpılıp WhatsApp üzerinden yeniden sıkıştırıldığında, tam sayfa bazlı yerine 256x256 bloklama yaklaşımı neden kritik avantaj sağlar?",
            "Soru 4 (25 Puan): ENFSI Olabilirlik Oranı (log10 LR) adli bilişim raporlarında karar vericiye hangi bilgiyi sunar? İki kullanıcılı birleştirme (collusion) saldırısına karşı dikkat edilecek hususları yazınız.",
        ]
        pil_img = self.doc_gen.generate_page(
            seed=777,
            title=exam_title,
            classification=f"SINAV EVRAKI — KİTAPÇIK {booklet_group}",
            institution="ADLİ BİLİŞİM VE SİBER GÜVENLİK LABORATUVARI",
            doc_code=course_code,
            body_paragraphs=paragraphs,
        )
        return np.asarray(pil_img, dtype=np.uint8)

    @staticmethod
    def _stamp_student_banner(rgb: np.ndarray, student_no: str, student_name: str, exam_room: str, booklet_group: str) -> np.ndarray:
        pil = Image.fromarray(rgb.copy())
        draw = ImageDraw.Draw(pil)
        draw.rectangle([(48, 22), (976, 48)], fill=(238, 242, 247), outline=(180, 195, 215), width=1)
        banner = f"Ogrenci No: {student_no}  |  Ad Soyad: {student_name}  |  Salon: {exam_room}  |  Grup: {booklet_group}"
        draw.text((62, 28), banner, fill=(30, 41, 59))
        return np.asarray(pil, dtype=np.uint8)

    @staticmethod
    def _embed_and_save_multipage(
        pages_rgb: list[np.ndarray],
        session_id: int,
        block_encoder_fn,
        png_path: Path,
        pdf_path: Path,
        collect_pils: list[Image.Image] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Embed the same session_id onto every page and save Page-1 PNG + full multi-page PDF."""
        wm_pils: list[Image.Image] = []
        first_wm: np.ndarray | None = None
        first_metrics: dict[str, Any] = {}
        for idx, page in enumerate(pages_rgb):
            wm, m = embed_tiled_page(page_rgb=page, session_id=session_id, block_encoder_fn=block_encoder_fn)
            wm_pils.append(Image.fromarray(wm))
            if idx == 0:
                first_wm = wm
                first_metrics = m
        wm_pils[0].save(png_path, format="PNG")
        if len(wm_pils) == 1:
            wm_pils[0].save(pdf_path, format="PDF", resolution=150.0)
        else:
            wm_pils[0].save(
                pdf_path,
                format="PDF",
                resolution=150.0,
                save_all=True,
                append_images=wm_pils[1:],
            )
        if collect_pils is not None:
            collect_pils.extend(wm_pils)
        assert first_wm is not None
        return first_wm, first_metrics

    def create_exam_batch(
        self,
        exam_title: str,
        course_code: str,
        students: list[dict[str, str]],
        engine_name: str = "auto",
        file_bytes: bytes | None = None,
        filename: str | None = None,
        include_visible_student_banner: bool = False,
    ) -> dict[str, Any]:
        """Generate per-student invisibly watermarked exam copies (multi-page PDF + PNG) and bundle into ZIP."""
        if not students:
            raise ValueError("En az 1 öğrenci gereklidir.")

        engine = self.resolve_engine(engine_name)
        if file_bytes:
            base_pages, _, _ = self.render_document_pages(document_id=None, file_bytes=file_bytes, filename=filename)
        else:
            base_pages = [self._render_builtin_exam_page(exam_title=exam_title, course_code=course_code)]

        batch_id = f"EXAM-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        batch_dir = self.distributions_dir / batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)
        now_utc = datetime.now(timezone.utc).isoformat()

        created_records: list[dict[str, Any]] = []
        sample_preview_b64 = ""
        csv_rows = ["session_id,student_no,student_name,exam_room,booklet_group,page_count,pdf_filename"]
        merged_pil_pages: list[Image.Image] = []

        for idx, st in enumerate(students):
            s_no = str(st.get("student_no", f"OGR-{idx + 1:03d}")).strip() or f"OGR-{idx + 1:03d}"
            s_name = str(st.get("student_name", f"Öğrenci {idx + 1}")).strip() or f"Öğrenci {idx + 1}"
            s_room = str(st.get("exam_room", "Salon A1")).strip() or "Salon A1"
            s_grp = str(st.get("booklet_group", "A")).strip() or "A"

            student_pages = [
                (self._stamp_student_banner(pg, s_no, s_name, s_room, s_grp) if include_visible_student_banner else pg)
                for pg in base_pages
            ]
            session_id = self.db.allocate_unique_session_id()
            safe_no = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s_no)
            pdf_name = f"{safe_no}_{session_id}.pdf"
            png_name = f"copy_{session_id}.png"

            wm_first, emb_metrics = self._embed_and_save_multipage(
                pages_rgb=student_pages,
                session_id=session_id,
                block_encoder_fn=engine.encode_tiles,
                png_path=batch_dir / png_name,
                pdf_path=batch_dir / pdf_name,
                collect_pils=merged_pil_pages,
            )

            self.db.insert_access_log(
                session_id=session_id,
                user_id=f"{s_name} ({s_no})",
                document_id=course_code,
                document_title=exam_title,
                page_count=len(student_pages),
                engine_used=engine.name,
            )
            rec = {
                "session_id": session_id,
                "batch_id": batch_id,
                "exam_title": exam_title,
                "course_code": course_code,
                "student_no": s_no,
                "student_name": s_name,
                "exam_room": s_room,
                "booklet_group": s_grp,
                "output_filename": pdf_name,
                "page_count": len(student_pages),
                "created_at_utc": now_utc,
                "psnr_db": emb_metrics["psnr_db"],
            }
            self.db.insert_exam_distribution(rec)
            created_records.append(rec)
            csv_rows.append(f"{session_id},{s_no},{s_name},{s_room},{s_grp},{len(student_pages)},{pdf_name}")
            if not sample_preview_b64:
                sample_preview_b64 = _rgb_to_png_base64(wm_first)

        # Save print-ready merged class PDF (all students back-to-back)
        merged_pdf_path = batch_dir / "tum_sinif_yazdirilabilir.pdf"
        if merged_pil_pages:
            merged_pil_pages[0].save(
                str(merged_pdf_path),
                format="PDF",
                resolution=150.0,
                save_all=True,
                append_images=merged_pil_pages[1:],
            )

        (batch_dir / "ogrenci_eslestirme.csv").write_text("\n".join(csv_rows), encoding="utf-8")
        zip_path = self.distributions_dir / f"{batch_id}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(batch_dir.iterdir()):
                if item.suffix.lower() in {".pdf", ".csv"}:
                    zf.write(item, arcname=item.name)

        return {
            "batch_id": batch_id,
            "exam_title": exam_title,
            "course_code": course_code,
            "engine_used": engine.name,
            "student_count": len(created_records),
            "zip_download_url": f"/api/exams/batches/{batch_id}/zip",
            "merged_pdf_url": f"/api/exams/batches/{batch_id}/merged-pdf",
            "attendance_sheet_url": f"/api/exams/batches/{batch_id}/attendance-sheet",
            "records": created_records,
            "sample_preview_b64": sample_preview_b64,
        }

    def get_exam_zip_path(self, batch_id: str) -> Path | None:
        safe_id = Path(batch_id).name
        p = self.distributions_dir / f"{safe_id}.zip"
        return p if p.is_file() else None

    def get_exam_merged_pdf_path(self, batch_id: str) -> Path | None:
        safe_id = Path(batch_id).name
        p = self.distributions_dir / safe_id / "tum_sinif_yazdirilabilir.pdf"
        return p if p.is_file() else None

    def export_exam_attendance_sheet(self, batch_id: str) -> tuple[bytes, str, str] | None:
        """Render a printable Turkish Salon Yoklama ve Kitapçık Teslim Tutanağı (HTML)."""
        import html as _html

        records = self.db.list_exam_distributions(limit=2000, batch_id=batch_id)
        if not records:
            return None
        ordered = sorted(records, key=lambda r: (r["exam_room"], r["student_no"]))
        title = ordered[0]["exam_title"]
        course = ordered[0]["course_code"]
        rows_html = []
        for idx, r in enumerate(ordered, start=1):
            rows_html.append(
                f"<tr>"
                f"<td style='text-align:center'>{idx}</td>"
                f"<td><code>{_html.escape(r['student_no'])}</code></td>"
                f"<td><strong>{_html.escape(r['student_name'])}</strong></td>"
                f"<td>{_html.escape(r['exam_room'])}</td>"
                f"<td style='text-align:center'><strong>{_html.escape(r['booklet_group'])}</strong></td>"
                f"<td><code>#{int(r['session_id'])}</code></td>"
                f"<td style='width:120px'></td>"
                f"</tr>"
            )
        html_doc = f"""<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <title>Salon Yoklama ve Kitapçık Teslim Tutanağı — {_html.escape(batch_id)}</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 28px; color: #0f172a; }}
    .hdr {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #991b1b; padding-bottom: 8px; margin-bottom: 14px; }}
    h1 {{ font-size: 18px; margin: 0; }}
    .meta {{ font-size: 12.5px; color: #334155; margin: 4px 0 0; }}
    .print-btn {{ padding: 6px 14px; background: #991b1b; color: #fff; border: none; border-radius: 5px; cursor: pointer; font-weight: 600; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ border: 1px solid #94a3b8; padding: 7px 9px; text-align: left; }}
    th {{ background: #f1f5f9; color: #0f172a; }}
    .sign-box {{ margin-top: 26px; display: flex; justify-content: space-between; font-size: 12.5px; }}
    @media print {{ .print-btn {{ display: none; }} body {{ margin: 12mm; }} }}
  </style>
</head>
<body>
  <div class="hdr">
    <div>
      <h1>Salon Yoklama ve Kitapçık Teslim Tutanağı</h1>
      <p class="meta"><strong>Ders:</strong> {_html.escape(course)} — {_html.escape(title)} &nbsp;|&nbsp; <strong>Paket:</strong> <code>{_html.escape(batch_id)}</code> &nbsp;|&nbsp; <strong>Öğrenci:</strong> {len(ordered)}</p>
    </div>
    <button class="print-btn" onclick="window.print()">Yazdır / PDF Kaydet</button>
  </div>
  <table>
    <thead>
      <tr>
        <th style="width:42px;text-align:center">Sıra</th>
        <th>Öğrenci No</th>
        <th>Ad Soyad</th>
        <th>Salon</th>
        <th style="text-align:center">Kitapçık</th>
        <th>Görünmez Takip ID</th>
        <th>Öğrenci İmzası</th>
      </tr>
    </thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  <div class="sign-box">
    <div>Gözetmen Adı Soyadı / İmza: __________________________</div>
    <div>Tarih / Saat: ____ / ____ / 2026 &nbsp; ____:____</div>
  </div>
</body>
</html>"""
        return html_doc.encode("utf-8"), "text/html; charset=utf-8", f"yoklama_{Path(batch_id).name}.html"

    def export_exam_audit(self, fmt: str = "csv") -> tuple[bytes, str, str]:
        """Export exam distribution & cross-referenced forensic leak audit report (CSV or HTML)."""
        import html as _html

        records = self.db.list_exam_distributions(limit=2000)
        custody = self.db.list_custody_records(limit=2000)
        case_by_sid: dict[int, list[dict[str, Any]]] = {}
        for c in custody:
            sid = c.get("recovered_session_id")
            if sid is not None and c.get("crc_valid"):
                case_by_sid.setdefault(int(sid), []).append(c)

        if fmt.lower() == "html":
            total_students = len(records)
            total_batches = len({r["batch_id"] for r in records})
            leaked_students = sum(1 for r in records if int(r["session_id"]) in case_by_sid)

            rows_html = []
            for r in records:
                sid = int(r["session_id"])
                matched_cases = case_by_sid.get(sid, [])
                leak_html = (
                    f'<strong style="color:#b91c1c;">SIZINTI TESPİT EDİLDİ ({_html.escape(matched_cases[0]["case_id"])})</strong>'
                    if matched_cases
                    else '<span style="color:#0f766e;">Temiz / Sızıntı Kaydı Yok</span>'
                )
                rows_html.append(
                    f"<tr>"
                    f"<td><code>{_html.escape(r['student_no'])}</code><br><strong>{_html.escape(r['student_name'])}</strong></td>"
                    f"<td>{_html.escape(r['course_code'])}<br><small>{_html.escape(r['exam_title'])}</small></td>"
                    f"<td>{_html.escape(r['exam_room'])} / Grup <strong>{_html.escape(r['booklet_group'])}</strong></td>"
                    f"<td><code>{_html.escape(r['batch_id'])}</code></td>"
                    f"<td><code>#{sid}</code></td>"
                    f"<td>{leak_html}</td>"
                    f"</tr>"
                )
            html_doc = f"""<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <title>Dekanlık Sınav Dağıtım ve Adli Sızıntı Denetim Raporu</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 32px; color: #0f172a; }}
    h1 {{ font-size: 20px; border-bottom: 2px solid #991b1b; padding-bottom: 8px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0 22px; }}
    .kpi {{ border: 1px solid #cbd5e1; background: #f8fafc; padding: 10px 14px; border-radius: 6px; }}
    .kpi small {{ color: #64748b; display: block; }}
    .kpi strong {{ font-size: 20px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #991b1b; color: #fff; }}
  </style>
</head>
<body>
  <h1>Dekanlık Sınav Dağıtım ve Adli Sızıntı Denetim Raporu</h1>
  <p>Oluşturulma (UTC): <code>{datetime.now(timezone.utc).isoformat()}</code></p>
  <div class="kpis">
    <div class="kpi"><small>Toplam Öğrenci Kitapçığı</small><strong>{total_students}</strong></div>
    <div class="kpi"><small>Toplam Sınav Paketi</small><strong>{total_batches}</strong></div>
    <div class="kpi"><small>Adli Sızıntı Eşleşmesi</small><strong style="color:#b91c1c;">{leaked_students}</strong></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Öğrenci</th>
        <th>Ders / Sınav</th>
        <th>Salon &amp; Kitapçık</th>
        <th>Paket ID</th>
        <th>Takip ID</th>
        <th>Adli Sızıntı Durumu</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html) if rows_html else '<tr><td colspan="6">Henüz sınav dağıtım kaydı yok.</td></tr>'}
    </tbody>
  </table>
</body>
</html>"""
            return html_doc.encode("utf-8"), "text/html; charset=utf-8", "sinav_sizinti_denetim_raporu.html"

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "batch_id", "session_id", "course_code", "exam_title",
            "student_no", "student_name", "exam_room", "booklet_group",
            "created_at_utc", "matched_custody_cases",
        ])
        for r in records:
            sid = int(r["session_id"])
            matched = ";".join(c["case_id"] for c in case_by_sid.get(sid, []))
            writer.writerow([
                r["batch_id"], sid, r["course_code"], r["exam_title"],
                r["student_no"], r["student_name"], r["exam_room"], r["booklet_group"],
                r.get("created_at_utc") or "", matched,
            ])
        bom_bytes = b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8")
        return bom_bytes, "text/csv; charset=utf-8", "sinav_sizinti_denetim_raporu.csv"

    def get_distribution_copy_b64(self, session_id: int) -> dict[str, Any] | None:
        """Locate the stored watermarked PNG copy for an exam or corporate session_id."""
        exam_rec = self.db.get_exam_distribution(session_id)
        if exam_rec is not None:
            p = self.distributions_dir / exam_rec["batch_id"] / f"copy_{int(session_id)}.png"
            if p.is_file():
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                return {"session_id": int(session_id), "type": "EXAM", "image_b64": b64}

        corp_rec = self.db.get_corporate_distribution(session_id)
        if corp_rec is not None:
            p = self.distributions_dir / corp_rec["distribution_id"] / f"copy_{int(session_id)}.png"
            if p.is_file():
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                return {"session_id": int(session_id), "type": "CORPORATE", "image_b64": b64}

        return None

    def create_corporate_distribution(
        self,
        document_title: str,
        classification: str,
        recipients: list[dict[str, str]],
        engine_name: str = "auto",
        document_id: str | None = None,
        file_bytes: bytes | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Distribute per-PC/employee watermarked document copies with trackable download tokens."""
        if not recipients:
            raise ValueError("En az 1 personel / bilgisayar gereklidir.")

        engine = self.resolve_engine(engine_name)
        pages_rgb, resolved_doc_id, resolved_title = self.render_document_pages(
            document_id=document_id,
            file_bytes=file_bytes,
            filename=filename,
        )
        final_title = document_title.strip() or resolved_title

        dist_id = f"CORP-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        dist_dir = self.distributions_dir / dist_id
        dist_dir.mkdir(parents=True, exist_ok=True)
        now_utc = datetime.now(timezone.utc).isoformat()

        created_records: list[dict[str, Any]] = []
        for idx, rc in enumerate(recipients):
            emp_name = str(rc.get("employee_name", f"Personel {idx + 1}")).strip() or f"Personel {idx + 1}"
            emp_email = str(rc.get("employee_email", f"user{idx + 1}@kurum.local")).strip()
            dept = str(rc.get("department", "Genel")).strip()
            pc_host = str(rc.get("pc_hostname", f"PC-{idx + 1:03d}")).strip()
            pc_ip = str(rc.get("pc_ip", f"10.10.1.{20 + idx}")).strip()

            session_id = self.db.allocate_unique_session_id()
            token = uuid.uuid4().hex[:16]
            _, emb_metrics = self._embed_and_save_multipage(
                pages_rgb=pages_rgb,
                session_id=session_id,
                block_encoder_fn=engine.encode_tiles,
                png_path=dist_dir / f"copy_{session_id}.png",
                pdf_path=dist_dir / f"copy_{session_id}.pdf",
            )

            self.db.insert_access_log(
                session_id=session_id,
                user_id=f"{emp_email} [{pc_host}]",
                document_id=resolved_doc_id,
                document_title=final_title,
                page_count=len(pages_rgb),
                engine_used=engine.name,
            )
            rec = {
                "session_id": session_id,
                "distribution_id": dist_id,
                "download_token": token,
                "document_id": resolved_doc_id,
                "document_title": final_title,
                "employee_name": emp_name,
                "employee_email": emp_email,
                "department": dept,
                "pc_hostname": pc_host,
                "pc_ip": pc_ip,
                "classification": classification.strip() or "GİZLİ",
                "status": "PENDING",
                "download_count": 0,
                "last_downloaded_utc": None,
                "last_client_ip": None,
                "last_user_agent": None,
                "created_at_utc": now_utc,
                "psnr_db": emb_metrics["psnr_db"],
            }
            self.db.insert_corporate_distribution(rec)
            created_records.append(rec)

        return {
            "distribution_id": dist_id,
            "document_title": final_title,
            "classification": classification,
            "engine_used": engine.name,
            "recipient_count": len(created_records),
            "records": created_records,
        }

    def download_corporate_copy(
        self,
        token: str,
        fmt: str = "pdf",
        client_ip: str = "127.0.0.1",
        user_agent: str = "",
    ) -> tuple[bytes, str, str] | None:
        rec = self.db.get_corporate_by_token(token)
        if rec is None:
            return None
        updated = self.db.record_corporate_download(token=token, client_ip=client_ip, user_agent=user_agent)
        info = updated or rec
        ext = "png" if fmt.lower() == "png" else "pdf"
        file_path = self.distributions_dir / info["distribution_id"] / f"copy_{int(info['session_id'])}.{ext}"
        if not file_path.is_file():
            return None
        media = "image/png" if ext == "png" else "application/pdf"
        safe_pc = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in info["pc_hostname"])
        dl_name = f"{safe_pc}_{info['session_id']}.{ext}"
        return file_path.read_bytes(), media, dl_name

    @staticmethod
    def _normalize_header(col: str) -> str:
        tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
        cleaned = str(col or "").translate(tr_map).lower().strip()
        return "".join(ch if ch.isalnum() else "_" for ch in cleaned).strip("_")

    @classmethod
    def _read_tabular_rows(cls, file_bytes: bytes, filename: str) -> list[dict[str, str]]:
        """Parse UTF-8/CP1254 CSV (comma or semicolon) or .xlsx sheets into normalized dict rows."""
        fname = (filename or "").lower()
        raw_rows: list[list[str]] = []

        if fname.endswith(".xlsx") or fname.endswith(".xlsm"):
            import openpyxl

            wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
            try:
                ws = wb.active
                for row in ws.iter_rows(values_only=True):
                    vals = ["" if v is None else str(v).strip() for v in row]
                    if any(vals):
                        raw_rows.append(vals)
            finally:
                wb.close()
        else:
            text = None
            for enc in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
                try:
                    text = file_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            if text is None:
                raise ValueError("CSV dosya kodlaması okunamadı.")
            first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
            delim = ";" if first_line.count(";") > first_line.count(",") else ","
            reader = csv.reader(io.StringIO(text), delimiter=delim)
            for row in reader:
                vals = [str(v).strip() for v in row]
                if any(vals):
                    raw_rows.append(vals)

        if len(raw_rows) < 2:
            raise ValueError("Liste dosyasında başlık ve en az 1 veri satırı bulunmalıdır.")

        headers = [cls._normalize_header(h) for h in raw_rows[0]]
        parsed: list[dict[str, str]] = []
        for vals in raw_rows[1:]:
            row_dict = {headers[i]: (vals[i] if i < len(vals) else "") for i in range(len(headers)) if headers[i]}
            if any(row_dict.values()):
                parsed.append(row_dict)
        return parsed

    @classmethod
    def parse_student_roster_file(cls, file_bytes: bytes, filename: str) -> list[dict[str, str]]:
        """Map uploaded CSV/XLSX student list into normalized exam student dicts."""
        rows = cls._read_tabular_rows(file_bytes, filename)
        out: list[dict[str, str]] = []
        for idx, r in enumerate(rows):
            s_no = (
                r.get("student_no")
                or r.get("ogrenci_no")
                or r.get("no")
                or r.get("numara")
                or f"OGR-{idx + 1:03d}"
            )
            s_name = (
                r.get("student_name")
                or r.get("ad_soyad")
                or r.get("ad")
                or r.get("isim")
                or r.get("name")
                or ""
            )
            s_room = r.get("exam_room") or r.get("salon") or r.get("sinif") or r.get("room") or "Salon A1"
            s_grp = r.get("booklet_group") or r.get("grup") or r.get("kitapcik") or r.get("group") or "A"
            if s_no or s_name:
                out.append(
                    {
                        "student_no": s_no.strip(),
                        "student_name": (s_name or f"Öğrenci {idx + 1}").strip(),
                        "exam_room": s_room.strip(),
                        "booklet_group": s_grp.strip()[:4] or "A",
                    }
                )
        if not out:
            raise ValueError("Geçerli öğrenci satırı bulunamadı.")
        return out

    @classmethod
    def parse_corporate_roster_file(cls, file_bytes: bytes, filename: str) -> list[dict[str, str]]:
        """Map uploaded CSV/XLSX employee/PC roster into normalized corporate recipient dicts."""
        rows = cls._read_tabular_rows(file_bytes, filename)
        out: list[dict[str, str]] = []
        for idx, r in enumerate(rows):
            name = (
                r.get("employee_name")
                or r.get("ad_soyad")
                or r.get("personel")
                or r.get("kullanici")
                or r.get("name")
                or ""
            )
            email = r.get("employee_email") or r.get("eposta") or r.get("e_posta") or r.get("email") or f"personel{idx + 1}@kurum.local"
            dept = r.get("department") or r.get("departman") or r.get("birim") or "Genel"
            pc = r.get("pc_hostname") or r.get("pc") or r.get("bilgisayar") or r.get("bilgisayar_adi") or r.get("hostname") or f"PC-{idx + 1:03d}"
            ip = r.get("pc_ip") or r.get("ip") or r.get("ip_adresi") or f"10.10.1.{20 + idx}"
            if name or pc:
                out.append(
                    {
                        "employee_name": (name or f"Personel {idx + 1}").strip(),
                        "employee_email": email.strip(),
                        "department": dept.strip(),
                        "pc_hostname": pc.strip(),
                        "pc_ip": ip.strip(),
                    }
                )
        if not out:
            raise ValueError("Geçerli personel / PC satırı bulunamadı.")
        return out

    def export_corporate_audit(self, fmt: str = "csv") -> tuple[bytes, str, str]:
        """Export complete corporate PC distribution & cross-referenced forensic leak audit (CSV or HTML)."""
        import html as _html

        records = self.db.list_corporate_distributions(limit=1000)
        custody = self.db.list_custody_records(limit=1000)
        case_by_sid: dict[int, list[dict[str, Any]]] = {}
        for c in custody:
            sid = c.get("recovered_session_id")
            if sid is not None and c.get("crc_valid"):
                case_by_sid.setdefault(int(sid), []).append(c)

        if fmt.lower() == "html":
            total_pcs = len(records)
            downloaded = sum(1 for r in records if r["status"] == "DOWNLOADED")
            pending = total_pcs - downloaded
            leaked_pcs = sum(1 for r in records if int(r["session_id"]) in case_by_sid)

            rows_html = []
            for r in records:
                sid = int(r["session_id"])
                matched_cases = case_by_sid.get(sid, [])
                leak_html = (
                    f'<strong style="color:#b91c1c;">TESPİT EDİLDİ ({_html.escape(matched_cases[0]["case_id"])})</strong>'
                    if matched_cases
                    else '<span style="color:#0f766e;">Temiz / Sızıntı Kaydı Yok</span>'
                )
                rows_html.append(
                    f"<tr>"
                    f"<td>{_html.escape(r['employee_name'])}<br><small>{_html.escape(r['employee_email'])}</small></td>"
                    f"<td>{_html.escape(r['department'])}</td>"
                    f"<td><code>{_html.escape(r['pc_hostname'])}</code> ({_html.escape(r['pc_ip'])})</td>"
                    f"<td>{_html.escape(r['document_title'])}</td>"
                    f"<td>{_html.escape(r['status'])} ({r['download_count']}×)</td>"
                    f"<td><code>{sid}</code></td>"
                    f"<td>{leak_html}</td>"
                    f"</tr>"
                )
            html_doc = f"""<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <title>Kurumsal Belge &amp; PC Dağıtım Denetim Raporu</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 32px; color: #0f172a; }}
    h1 {{ font-size: 20px; border-bottom: 2px solid #1b4d7a; padding-bottom: 8px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0 22px; }}
    .kpi {{ border: 1px solid #cbd5e1; background: #f8fafc; padding: 10px 14px; border-radius: 6px; }}
    .kpi small {{ color: #64748b; display: block; }}
    .kpi strong {{ font-size: 20px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #1b4d7a; color: #fff; }}
  </style>
</head>
<body>
  <h1>Kurumsal Belge Dağıtım ve PC İzleme Denetim Raporu</h1>
  <p>Oluşturulma (UTC): <code>{datetime.now(timezone.utc).isoformat()}</code></p>
  <div class="kpis">
    <div class="kpi"><small>Toplam Hedef PC</small><strong>{total_pcs}</strong></div>
    <div class="kpi"><small>İndiren PC</small><strong>{downloaded}</strong></div>
    <div class="kpi"><small>Bekleyen PC</small><strong>{pending}</strong></div>
    <div class="kpi"><small>Adli Sızıntı Eşleşmesi</small><strong style="color:#b91c1c;">{leaked_pcs}</strong></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Personel</th>
        <th>Departman</th>
        <th>Bilgisayar (PC) &amp; IP</th>
        <th>Belge</th>
        <th>İndirme Durumu</th>
        <th>Takip ID</th>
        <th>Adli Sızıntı Durumu</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html) if rows_html else '<tr><td colspan="7">Henüz dağıtım kaydı yok.</td></tr>'}
    </tbody>
  </table>
</body>
</html>"""
            return html_doc.encode("utf-8"), "text/html; charset=utf-8", "kurumsal_pc_denetim_raporu.html"

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "distribution_id", "session_id", "employee_name", "employee_email",
            "department", "pc_hostname", "pc_ip", "document_title", "classification",
            "status", "download_count", "last_downloaded_utc", "last_client_ip", "matched_custody_cases",
        ])
        for r in records:
            sid = int(r["session_id"])
            matched = ";".join(c["case_id"] for c in case_by_sid.get(sid, []))
            writer.writerow([
                r["distribution_id"], sid, r["employee_name"], r["employee_email"],
                r["department"], r["pc_hostname"], r["pc_ip"], r["document_title"], r["classification"],
                r["status"], r["download_count"], r.get("last_downloaded_utc") or "",
                r.get("last_client_ip") or "", matched,
            ])
        bom_bytes = b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8")
        return bom_bytes, "text/csv; charset=utf-8", "kurumsal_pc_denetim_raporu.csv"
