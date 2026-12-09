"""12-attack forensic stress suite & publication-ready report/chart generator."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forensic_watermark.data.synthetic_docs import SyntheticDocumentGenerator
from forensic_watermark.forensics.occlusion_detector import apply_exam_annotations
from forensic_watermark.pipeline.metrics import compute_psnr, compute_ssim
from forensic_watermark.pipeline.onnx_runtime import DWTDCTEngine, ONNXWatermarkEngine
from forensic_watermark.pipeline.perspective import rectify_document
from forensic_watermark.pipeline.scanner import adaptive_deep_scan
from forensic_watermark.pipeline.tiling import decode_tiled_page, embed_tiled_page

ATTACK_ORDER = [
    "clean",
    "jpeg_q90",
    "jpeg_q70",
    "jpeg_q50",
    "gaussian_blur",
    "night_light_tint",
    "whatsapp_resample",
    "monitor_glare_shadow",
    "perspective_4corner_rectify",
    "crop_50pct_phase_search",
    "exam_annotations_redaction",
    "bad_photo_180_deep_scan",
]


def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def _apply_attack(wm_page: np.ndarray, attack: str, seed: int) -> np.ndarray:
    h, w = wm_page.shape[:2]
    if attack == "clean":
        return wm_page
    if attack == "jpeg_q90":
        return _jpeg_roundtrip(wm_page, 90)
    if attack == "jpeg_q70":
        return _jpeg_roundtrip(wm_page, 70)
    if attack == "jpeg_q50":
        return _jpeg_roundtrip(wm_page, 50)
    if attack == "gaussian_blur":
        return cv2.GaussianBlur(wm_page, (5, 5), 1.0)
    if attack == "night_light_tint":
        arr = wm_page.astype(np.float32)
        arr[..., 0] *= 1.04
        arr[..., 1] *= 0.92
        arr[..., 2] *= 0.76
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if attack == "whatsapp_resample":
        small = cv2.resize(wm_page, (int(w * 0.75), int(h * 0.75)), interpolation=cv2.INTER_AREA)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        return _jpeg_roundtrip(up, 75)
    if attack == "monitor_glare_shadow":
        arr = wm_page.astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gx, gy = w * 0.35, h * 0.28
        glare = np.exp(-(((xx - gx) ** 2) / (2 * (w * 0.14) ** 2) + ((yy - gy) ** 2) / (2 * (h * 0.12) ** 2)))
        shadow = 0.78 + 0.22 * (1.0 - (0.6 * xx / w + 0.4 * yy / h))
        arr = arr * shadow[..., None] + 55.0 * glare[..., None]
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if attack == "perspective_4corner_rectify":
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = np.array([[55, 42], [w - 38, 70], [w - 64, h - 32], [42, h - 60]], dtype=np.float32)
        mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(wm_page, mat, (w, h), borderValue=(220, 220, 220))
        return rectify_document(warped, dst.tolist(), output_size=(w, h))
    if attack == "crop_50pct_phase_search":
        ch = int(h * np.sqrt(0.5))
        cw = int(w * np.sqrt(0.5))
        oy = 128 if (h - ch) >= 128 else 0
        ox = 128 if (w - cw) >= 128 else 0
        return wm_page[oy : oy + ch, ox : ox + cw]
    if attack == "exam_annotations_redaction":
        return apply_exam_annotations(wm_page, seed=seed + 17, include_redaction=True)
    if attack == "bad_photo_180_deep_scan":
        rot = cv2.rotate(wm_page, cv2.ROTATE_180).astype(np.float32)
        rot[..., 0] *= 1.03
        rot[..., 1] *= 0.94
        rot[..., 2] *= 0.78
        tinted = np.clip(np.round(rot), 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(tinted, (3, 3), 0.7)
        return _jpeg_roundtrip(blurred, 65)
    raise ValueError(f"Unknown attack: {attack}")


def _bootstrap_ci(values: list[float], n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size < 2:
        val = float(arr.mean()) if arr.size else 0.0
        return val, val
    rng = np.random.default_rng(seed)
    boots = [float(arr[rng.integers(0, arr.size, size=arr.size)].mean()) for _ in range(n_boot)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _evaluate_engine_stress(
    engine: Any,
    pages: list[np.ndarray],
    sids: list[int],
    seed_base: int = 9000,
) -> dict[str, Any]:
    # Warmup single tile
    _ = engine.encode_tiles(pages[0][:256, :256][None], np.zeros(96, dtype=np.uint8))
    _ = engine.decode_tiles(pages[0][:256, :256][None])

    wm_pages: list[np.ndarray] = []
    enc_times: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []
    for idx, (page, sid) in enumerate(zip(pages, sids)):
        t0 = time.perf_counter()
        wm, _ = embed_tiled_page(page, sid, engine.encode_tiles)
        enc_times.append((time.perf_counter() - t0) * 1000.0)
        wm_pages.append(wm)
        psnrs.append(compute_psnr(page, wm))
        ssims.append(compute_ssim(page, wm))

    per_attack: dict[str, Any] = {}
    all_flags: list[float] = []
    for attack in ATTACK_ORDER:
        rec_count = 0
        valid_tiles_list: list[int] = []
        bch_err_list: list[int] = []
        dec_ms_list: list[float] = []
        for idx, (wm_page, sid) in enumerate(zip(wm_pages, sids)):
            attacked = _apply_attack(wm_page, attack, seed=seed_base + idx)
            t0 = time.perf_counter()
            if attack == "bad_photo_180_deep_scan":
                res, _, _ = adaptive_deep_scan(
                    attacked,
                    engine.decode_tiles,
                    enable_phase_search=True,
                    enable_deep_scan=True,
                )
            else:
                res = decode_tiled_page(
                    attacked,
                    engine.decode_tiles,
                    enable_phase_search=True,
                    occlusion_aware=True,
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok = bool(res.crc_valid and res.session_id == sid)
            rec_count += int(ok)
            all_flags.append(1.0 if ok else 0.0)
            valid_tiles_list.append(int(res.tiles_valid_consensus))
            bch_err_list.append(int(res.bch_errors_corrected))
            dec_ms_list.append(dt_ms)

        per_attack[attack] = {
            "recovery_rate": round(rec_count / max(1, len(pages)), 4),
            "recovered_pages": rec_count,
            "total_pages": len(pages),
            "mean_valid_tiles": round(float(np.mean(valid_tiles_list)), 2),
            "mean_bch_errors": round(float(np.mean(bch_err_list)), 2),
            "mean_decode_ms": round(float(np.mean(dec_ms_list)), 2),
        }

    rates = [per_attack[a]["recovery_rate"] for a in ATTACK_ORDER]
    ci_low, ci_high = _bootstrap_ci(all_flags)
    return {
        "engine": engine.name,
        "pages_per_attack": len(pages),
        "full_page_encode_ms": round(float(np.mean(enc_times)), 2),
        "full_page_psnr_db": round(float(np.mean(psnrs)), 3),
        "full_page_ssim": round(float(np.mean(ssims)), 5),
        "avg_recovery_rate": round(float(np.mean(rates)), 4),
        "min_recovery_rate": round(float(np.min(rates)), 4),
        "max_recovery_rate": round(float(np.max(rates)), 4),
        "ci95_low": round(ci_low, 4),
        "ci95_high": round(ci_high, 4),
        "attacks": per_attack,
    }


def _plot_stress_comparison(stress_res: dict[str, Any], out_png: Path) -> None:
    engines = list(stress_res.keys())
    x = np.arange(len(ATTACK_ORDER))
    w = 0.36
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    colors = {"onnx": "#1f77b4", "dwt_dct": "#ff7f0e"}
    labels_map = {"onnx": "Neural ONNX (doc_residual 8x12)", "dwt_dct": "Classical DWT-DCT Baseline"}

    for idx, eng_name in enumerate(engines):
        vals = [stress_res[eng_name]["attacks"][a]["recovery_rate"] * 100.0 for a in ATTACK_ORDER]
        offset = (idx - 0.5 * (len(engines) - 1)) * w
        bars = ax.bar(x + offset, vals, width=w, label=labels_map.get(eng_name, eng_name), color=colors.get(eng_name))
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax.axhline(85.0, linestyle="--", color="gray", linewidth=1, label="H2 Crop Target (85%)")
    ax.axhline(80.0, linestyle=":", color="crimson", linewidth=1, label="H3 Recovery Target (80%)")
    ax.set_xticks(x)
    ax.set_xticklabels(ATTACK_ORDER, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Full Session Recovery Rate (%)")
    ax.set_ylim(0, 113)
    ax.set_title("12-Channel Forensic Document Stress Benchmark: Neural ONNX vs. Classical DWT-DCT")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def _plot_training_curves(metrics_csv: Path, out_png: Path) -> dict[str, Any] | None:
    if not metrics_csv.is_file():
        return None
    with open(metrics_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    epochs = [int(r["epoch"]) + 1 for r in rows]
    train_acc = [float(r["train_bit_acc"]) * 100.0 for r in rows]
    val_acc = [float(r["val_bit_acc"]) * 100.0 for r in rows]
    val_word = [float(r["val_word_recovery"]) * 100.0 for r in rows]
    val_psnr = [float(r["val_psnr"]) for r in rows]
    val_ssim = [float(r["val_ssim"]) for r in rows]
    intensities = [float(r["intensity"]) for r in rows]

    full_epoch = next((e for e, i in zip(epochs, intensities) if i >= 0.999), None)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    ax0, ax1, ax2, ax3 = axes.ravel()

    ax0.plot(epochs, train_acc, label="Train Bit Acc (%)", linewidth=1.8)
    ax0.plot(epochs, val_acc, label="Val Bit Acc (%)", linewidth=2.0)
    ax0.axhline(95.0, linestyle="--", color="crimson", linewidth=1, label="H1 Target (95%)")
    if full_epoch:
        ax0.axvline(full_epoch, linestyle=":", color="gray", label=f"Full Intensity (Ep {full_epoch})")
    ax0.set_title("Bit Accuracy Across Curriculum")
    ax0.set_ylabel("Accuracy (%)")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8)

    ax1.plot(epochs, val_word, color="#2ca02c", linewidth=2.0, label="Val Full Word Recovery (%)")
    if full_epoch:
        ax1.axvline(full_epoch, linestyle=":", color="gray", label=f"Full Intensity (Ep {full_epoch})")
    ax1.set_title("Single-Tile BCH+CRC Full Session Recovery")
    ax1.set_ylabel("Recovery (%)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(epochs, val_psnr, color="#9467bd", linewidth=2.0, label="Val PSNR (dB)")
    ax2.axhline(38.0, linestyle="--", color="crimson", linewidth=1, label="H1 Target (38 dB)")
    ax2.set_title("Visual Invisibility — PSNR (dB)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("PSNR (dB)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    ax3.plot(epochs, val_ssim, color="#d62728", linewidth=2.0, label="Val SSIM")
    ax3.axhline(0.97, linestyle="--", color="crimson", linewidth=1, label="H1 Target (0.97)")
    ax3.set_title("Structural Similarity — SSIM")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("SSIM")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)

    plt.suptitle("Colab T4 40-Epoch Curriculum Training Curves (doc_residual 8x12)", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()

    full_rows = [r for r in rows if float(r["intensity"]) >= 0.999]
    peak = max(full_rows or rows, key=lambda r: float(r["val_bit_acc"]))
    last = rows[-1]
    return {
        "epochs_total": len(rows),
        "full_curriculum_epoch": full_epoch,
        "peak_epoch": int(peak["epoch"]) + 1,
        "peak_val_bit_acc": round(float(peak["val_bit_acc"]) * 100.0, 2),
        "peak_val_word_recovery": round(float(peak["val_word_recovery"]) * 100.0, 2),
        "peak_val_psnr": round(float(peak["val_psnr"]), 3),
        "peak_val_ssim": round(float(peak["val_ssim"]), 5),
        "final_epoch": int(last["epoch"]) + 1,
        "final_val_bit_acc": round(float(last["val_bit_acc"]) * 100.0, 2),
        "final_val_psnr": round(float(last["val_psnr"]), 3),
        "final_val_ssim": round(float(last["val_ssim"]), 5),
    }


def _write_academic_markdown(
    out_md: Path,
    train_stats: dict[str, Any] | None,
    stress_res: dict[str, Any],
    eval_json_path: Path,
    meta_json_path: Path,
) -> None:
    lines: list[str] = [
        "# YZM365 Adli Bilişim — Akademik Deney ve Değerlendirme Raporu",
        "",
        "## 1. Colab T4 GPU Eğitim Özeti (`doc_residual` 8×12 Uzamsal Izgara)",
        "",
    ]
    if train_stats:
        lines.extend([
            f"- Toplam Epoch: **{train_stats['epochs_total']}** (Tam bozulma müfredatı Epoch **{train_stats['full_curriculum_epoch']}** itibarıyla aktif)",
            f"- En İyi Doğrulama (Epoch **{train_stats['peak_epoch']}**, `intensity=1.0`): Bit Doğruluğu **%{train_stats['peak_val_bit_acc']:.2f}** (H1 ≥ %95), Tek Blok Kurtarma **%{train_stats['peak_val_word_recovery']:.2f}**, PSNR **{train_stats['peak_val_psnr']:.3f} dB** (H1 ≥ 38 dB), SSIM **{train_stats['peak_val_ssim']:.5f}** (H1 ≥ 0.97)",
            f"- Son Epoch ({train_stats['final_epoch']}): Bit Doğruluğu **%{train_stats['final_val_bit_acc']:.2f}**, PSNR **{train_stats['final_val_psnr']:.3f} dB**, SSIM **{train_stats['final_val_ssim']:.5f}**",
            "",
        ])

    onnx_s = stress_res.get("onnx", {})
    dwt_s = stress_res.get("dwt_dct", {})
    lines.extend([
        "## 2. 12 Kanallı Adli Saldırı Stres Testi (ONNX Sinir Ağı vs. Klasik DWT-DCT)",
        "",
        "| Metrik | Neural ONNX (`doc_residual`) | Klasik DWT-DCT |",
        "|---|---:|---:|",
        f"| Tam Sayfa Gömme Süresi (24 blok, CPU) | {onnx_s.get('full_page_encode_ms', '-')} ms | {dwt_s.get('full_page_encode_ms', '-')} ms |",
        f"| Tam Sayfa PSNR | {onnx_s.get('full_page_psnr_db', '-')} dB | {dwt_s.get('full_page_psnr_db', '-')} dB |",
        f"| Tam Sayfa SSIM | {onnx_s.get('full_page_ssim', '-')} | {dwt_s.get('full_page_ssim', '-')} |",
        f"| 12 Saldırı Ortalama Tam Kurtarma | %{onnx_s.get('avg_recovery_rate', 0)*100:.2f} | %{dwt_s.get('avg_recovery_rate', 0)*100:.2f} |",
        f"| %95 Bootstrap GA (Kurtarma) | [{onnx_s.get('ci95_low', 0)*100:.1f}%, {onnx_s.get('ci95_high', 0)*100:.1f}%] | [{dwt_s.get('ci95_low', 0)*100:.1f}%, {dwt_s.get('ci95_high', 0)*100:.1f}%] |",
        "",
        "| Saldırı / Kanal | ONNX Kurtarma | ONNX Geçerli Blok | ONNX Süre | DWT-DCT Kurtarma |",
        "|---|---:|---:|---:|---:|",
    ])
    for atk in ATTACK_ORDER:
        oa = onnx_s.get("attacks", {}).get(atk, {})
        da = dwt_s.get("attacks", {}).get(atk, {})
        lines.append(
            f"| `{atk}` | %{oa.get('recovery_rate', 0)*100:.1f} ({oa.get('recovered_pages', 0)}/{oa.get('total_pages', 0)}) | "
            f"{oa.get('mean_valid_tiles', 0):.1f} | {oa.get('mean_decode_ms', 0):.1f} ms | "
            f"%{da.get('recovery_rate', 0)*100:.1f} ({da.get('recovered_pages', 0)}/{da.get('total_pages', 0)}) |"
        )
    lines.append("")

    if eval_json_path.is_file():
        ev = json.loads(eval_json_path.read_text(encoding="utf-8"))
        lines.extend([
            "## 3. H1/H2 Tek-Blok Dayanıklılık Eğrisi ve 1.000 Temiz Görsel FPR Testi",
            "",
            "| Model | PSNR | SSIM | %50 Kırpma | 1.000 Görsel FPR | Int=0.25 Bit Acc | Int=0.50 Bit Acc | Int=1.00 Bit Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mname, info in ev.items():
            curve = {str(p["intensity"]): p["bit_accuracy"] * 100.0 for p in info.get("curve", [])}
            crop_r = info.get("crop_50pct", {}).get("recovery_rate", 0.0) * 100.0
            fpr_n = info.get("fpr_test", {}).get("false_positives", "-")
            lines.append(
                f"| `{mname}` | {info.get('psnr_db', '-')} dB | {info.get('ssim', '-')} | %{crop_r:.0f} | "
                f"{fpr_n} / 1000 | %{curve.get('0.25', 0):.2f} | %{curve.get('0.5', 0):.2f} | %{curve.get('1.0', 0):.2f} |"
            )
        lines.append("")

    if meta_json_path.is_file():
        meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
        lines.extend([
            f"## 4. 7 Modelli Adli Meta-Doğrulayıcı (Motor: `{meta.get('engine_used')}`, {meta.get('train_samples')} Eğitim / {meta.get('test_samples')} Test)",
            "",
            "| Model | Binary F1 | Slice F1 (Min / Avg / Max) | ROC-AUC | PR-AUC | %95 Bootstrap GA | 5-Sınıf Macro F1 |",
            "|---|---:|---|---:|---:|---|---:|",
        ])
        for mname, m in meta.get("models", {}).items():
            lines.append(
                f"| {mname} | {m['f1']:.4f} | {m['slice_f1_min']:.4f} / {m['slice_f1_avg']:.4f} / {m['slice_f1_max']:.4f} | "
                f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | [{m['ci95_low']:.4f}, {m['ci95_high']:.4f}] | {m['multiclass_f1_macro']:.4f} |"
            )
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 12-attack ONNX vs DWT-DCT stress suite and generate publication summary")
    parser.add_argument("--onnx-dir", type=str, default="models/onnx")
    parser.add_argument("--metrics-csv", type=str, default="checkpoints/colab_v1/metrics.csv")
    parser.add_argument("--eval-json", type=str, default="runs/eval_trained/evaluation_results.json")
    parser.add_argument("--meta-json", type=str, default="runs/academic_onnx/meta_benchmark_results.json")
    parser.add_argument("--output-dir", type=str, default="runs/academic_report")
    parser.add_argument("--num-pages", type=int, default=8)
    parser.add_argument("--seed", type=int, default=8800)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    onnx_dir = Path(args.onnx_dir)
    onnx_eng = ONNXWatermarkEngine(onnx_dir / "encoder.onnx", onnx_dir / "decoder.onnx")
    dwt_eng = DWTDCTEngine()

    gen = SyntheticDocumentGenerator()
    rng = np.random.default_rng(args.seed)
    pages = [np.asarray(gen.generate_page(seed=args.seed + i, split="test"), dtype=np.uint8) for i in range(args.num_pages)]
    sids = [int(rng.integers(1, (1 << 24) - 1)) for _ in range(args.num_pages)]

    stress_res = {
        "onnx": _evaluate_engine_stress(onnx_eng, pages, sids, seed_base=args.seed),
        "dwt_dct": _evaluate_engine_stress(dwt_eng, pages, sids, seed_base=args.seed),
    }

    with open(out_dir / "stress_suite_results.json", "w", encoding="utf-8") as f:
        json.dump(stress_res, f, indent=2)

    _plot_stress_comparison(stress_res, out_dir / "per_attack_stress_comparison.png")
    train_stats = _plot_training_curves(Path(args.metrics_csv), out_dir / "training_curves.png")
    _write_academic_markdown(
        out_dir / "academic_results_summary.md",
        train_stats=train_stats,
        stress_res=stress_res,
        eval_json_path=Path(args.eval_json),
        meta_json_path=Path(args.meta_json),
    )

    print(json.dumps(stress_res, indent=2))


if __name__ == "__main__":
    main()
