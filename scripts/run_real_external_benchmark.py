"""Zero-shot external real-document benchmark on FUNSD (50 scanned noisy forms) + real multi-page PDF export test."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pypdfium2 as pdfium
import requests

from forensic_watermark.coding.payload import encode_session_payload
from forensic_watermark.forensics.occlusion_detector import apply_exam_annotations
from forensic_watermark.pipeline.onnx_runtime import ONNXWatermarkEngine
from forensic_watermark.pipeline.scanner import adaptive_deep_scan
from forensic_watermark.pipeline.tiling import embed_tiled_page
from forensic_watermark.server.service import ForensicWatermarkService


def _ensure_funsd(root: Path) -> list[Path]:
    imgs_dir = root / "dataset" / "testing_data" / "images"
    if not imgs_dir.is_dir() or len(list(imgs_dir.glob("*.png"))) < 45:
        root.mkdir(parents=True, exist_ok=True)
        zip_path = root / "dataset.zip"
        if not zip_path.is_file() or zip_path.stat().st_size < 10_000_000:
            print("Downloading official FUNSD dataset (~16.8 MB)...", flush=True)
            with requests.get("https://guillaumejaume.github.io/FUNSD/dataset.zip", stream=True, timeout=(15, 30)) as resp:
                resp.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=131072):
                        if chunk:
                            f.write(chunk)
            print(f"Downloaded FUNSD zip: {zip_path.stat().st_size} bytes", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(root)
    return sorted(imgs_dir.glob("*.png"))


def _raw_bit_acc(rgb: np.ndarray, sid: int, engine: ONNXWatermarkEngine) -> float:
    bits96 = encode_session_payload(sid)
    h, w = rgb.shape[:2]
    rows, cols = max(1, h // 256), max(1, w // 256)
    tiles = np.stack(
        [rgb[r * 256 : (r + 1) * 256, c * 256 : (c + 1) * 256] for r in range(rows) for c in range(cols)],
        axis=0,
    )
    logits = engine.decode_tiles(tiles)
    preds = (logits > 0.0).astype(np.uint8)
    return float(np.mean(preds == bits96.reshape(1, 96)))


def run_benchmark(output_dir: Path, num_pages: int = 50) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = ONNXWatermarkEngine("models/onnx/encoder.onnx", "models/onnx/decoder.onnx")
    paths = _ensure_funsd(Path("data/external_funsd"))[:num_pages]
    print(f"Loaded {len(paths)} real FUNSD scanned forms.")

    conditions = [
        "clean",
        "pdf_roundtrip",
        "whatsapp_compress",
        "zoomed_85pct",
        "exam_marks",
        "crop_50pct_arbitrary",
    ]
    stats = {c: {"ok": 0, "total": 0, "bit_accs": []} for c in conditions}
    psnrs: list[float] = []
    fpr_hits = 0

    for idx, p in enumerate(paths):
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        std = cv2.resize(img, (1024, 1536), interpolation=cv2.INTER_AREA)
        std = np.clip(std, 0, 246)
        sid = 880000 + idx

        # 1) Unwatermarked empirical FPR under full adaptive_deep_scan
        neg_res, _, _ = adaptive_deep_scan(std, engine.decode_tiles, enable_phase_search=True, enable_deep_scan=True)
        if neg_res.crc_valid or neg_res.verdict != "NO_WATERMARK_DETECTED":
            fpr_hits += 1

        # 2) Embed watermark once
        wm, emb_m = embed_tiled_page(std, sid, engine.encode_tiles)
        psnrs.append(float(emb_m["psnr_db"]))

        # Condition variants
        variants: dict[str, np.ndarray] = {"clean": wm}

        # PDF export + pypdfium2 150 DPI re-render
        pdf_buf = io.BytesIO()
        Image.fromarray(wm).save(pdf_buf, format="PDF", resolution=150.0)
        pdf_doc = pdfium.PdfDocument(pdf_buf.getvalue())
        ren = pdf_doc[0].render(scale=2.0).to_pil().convert("RGB").resize((1024, 1536), Image.Resampling.BICUBIC)
        variants["pdf_roundtrip"] = np.asarray(ren, dtype=np.uint8)

        # WhatsApp compress (0.70x -> resize back + JPEG Q60)
        sm = cv2.resize(wm, (int(1024 * 0.7), int(1536 * 0.7)), interpolation=cv2.INTER_AREA)
        up = cv2.resize(sm, (1024, 1536), interpolation=cv2.INTER_CUBIC)
        jb = io.BytesIO()
        Image.fromarray(up).save(jb, format="JPEG", quality=60)
        jb.seek(0)
        variants["whatsapp_compress"] = np.asarray(Image.open(jb).convert("RGB"), dtype=np.uint8)

        # Scaled zoomed capture (0.85x) -> rescued via multi_scale_search
        variants["zoomed_85pct"] = cv2.resize(wm, (int(1024 * 0.85), int(1536 * 0.85)), interpolation=cv2.INTER_AREA)

        # Exam marks + redaction
        variants["exam_marks"] = apply_exam_annotations(wm, seed=500 + idx, include_redaction=True)

        # Arbitrary non-grid-aligned 50% crop
        ch, cw = int(1536 * np.sqrt(0.5)), int(1024 * np.sqrt(0.5))
        variants["crop_50pct_arbitrary"] = wm[73 : 73 + ch, 37 : 37 + cw]

        for cond, v_img in variants.items():
            res, pass_used, _ = adaptive_deep_scan(
                v_img, engine.decode_tiles, enable_phase_search=True, enable_deep_scan=True
            )
            recovered = bool(res.crc_valid and res.session_id == sid)
            stats[cond]["ok"] += int(recovered)
            stats[cond]["total"] += 1
            if v_img.shape[:2] == (1536, 1024):
                stats[cond]["bit_accs"].append(_raw_bit_acc(v_img, sid, engine))

        if (idx + 1) % 5 == 0:
            print(f"  Processed {idx + 1}/{len(paths)} FUNSD forms (FPR so far: {fpr_hits})...", flush=True)

    # Multi-page PDF end-to-end verification using real Proposal PDF (5 pages) via Service
    multipage_info: dict = {}
    proposal_pdf = Path("Proje_Oneri_Formu_Adli_Bilisim-v3.pdf")
    if proposal_pdf.is_file():
        tmp_db = output_dir / "tmp_multipage.db"
        if tmp_db.exists():
            tmp_db.unlink()
        svc = ForensicWatermarkService(db_path=tmp_db, distributions_dir=output_dir / "tmp_dist")
        batch = svc.create_exam_batch(
            exam_title="Gerçek Çok Sayfalı PDF Testi",
            course_code="BLM402",
            students=[{"student_no": "2026999", "student_name": "Test Öğrenci", "exam_room": "A1", "booklet_group": "A"}],
            engine_name="onnx",
            file_bytes=proposal_pdf.read_bytes(),
            filename=proposal_pdf.name,
        )
        rec = batch["records"][0]
        pdf_out_path = output_dir / "tmp_dist" / batch["batch_id"] / rec["output_filename"]
        doc_out = pdfium.PdfDocument(str(pdf_out_path))
        page2_pil = doc_out[1].render(scale=2.0).to_pil().convert("RGB").resize((1024, 1536), Image.Resampling.BICUBIC)
        buf2 = io.BytesIO()
        page2_pil.save(buf2, format="PNG")
        an2 = svc.analyze_suspect_photo(buf2.getvalue(), filename="page2.png", engine_name="onnx")
        multipage_info = {
            "source_pdf": proposal_pdf.name,
            "exported_pdf_pages": len(doc_out),
            "page2_verdict": an2["decode_result"]["verdict"],
            "page2_crc_valid": an2["decode_result"]["crc_valid"],
            "page2_student_recovered": (an2.get("attribution") or {}).get("exam_record", {}).get("student_no"),
        }

    summary = {
        "dataset": "FUNSD testing_data/images (zero-shot real scanned noisy forms)",
        "pages_evaluated": len(paths),
        "mean_embed_psnr_db": round(float(np.mean(psnrs)), 3),
        "unwatermarked_fullpage_deepscan_fpr": f"{fpr_hits}/{len(paths)}",
        "empirical_fpr": round(fpr_hits / max(1, len(paths)), 4),
        "conditions": {
            c: {
                "recovery_count": f"{s['ok']}/{s['total']}",
                "recovery_rate": round(s["ok"] / max(1, s["total"]), 4),
                "mean_raw_bit_acc": round(float(np.mean(s["bit_accs"])), 4) if s["bit_accs"] else None,
            }
            for c, s in stats.items()
        },
        "real_multipage_pdf_roundtrip": multipage_info,
    }
    (output_dir / "funsd_benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot summary chart
    labels = list(summary["conditions"].keys())
    rates = [summary["conditions"][c]["recovery_rate"] * 100.0 for c in labels]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    colors = ["#0f766e" if r >= 90 else ("#d97706" if r >= 70 else "#dc2626") for r in rates]
    bars = ax.barh(labels[::-1], rates[::-1], color=colors[::-1])
    ax.set_xlim(0, 108)
    ax.set_xlabel("Tam Oturum Kurtarma Oranı (%)")
    ax.set_title(f"FUNSD Gerçek Taranmış Belgeler Zero-Shot Performansı (n={len(paths)}, FPR={fpr_hits}/{len(paths)})")
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, rates[::-1]):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "funsd_real_benchmark.png", dpi=150)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="runs/real_external_benchmark")
    parser.add_argument("--num-pages", type=int, default=50)
    args = parser.parse_args()
    out = run_benchmark(Path(args.output_dir), num_pages=args.num_pages)
    print(json.dumps(out, indent=2))
