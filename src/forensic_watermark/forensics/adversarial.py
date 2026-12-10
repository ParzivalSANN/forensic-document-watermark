"""Active anti-forensic attack suite, SRM steganalysis resistance, statistical significance, and LaTeX tables."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pypdfium2 as pdfium
from scipy.stats import binomtest, chi2, kurtosis, skew, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..coding.payload import encode_session_payload
from ..data.synthetic_docs import SyntheticDocumentGenerator
from ..pipeline.tiling import decode_tiled_page, embed_tiled_page

ACTIVE_ATTACK_ORDER = [
    "bilateral_denoise",
    "median_denoise_3x3",
    "median_denoise_5x5",
    "nlm_denoise",
    "otsu_binarization",
    "print_scan_simulation",
    "collusion_2user_average",
]

# 3 canonical 5x5 SRM high-pass residual kernels matching SRMHighPassFilter
_SRM_K1 = np.zeros((5, 5), dtype=np.float32)
_SRM_K1[2, 1:4] = np.array([1.0, -2.0, 1.0], dtype=np.float32)

_SRM_K2 = np.zeros((5, 5), dtype=np.float32)
_SRM_K2[1:4, 1:4] = (
    np.array([[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]], dtype=np.float32) / 4.0
)

_SRM_K3 = (
    np.array(
        [
            [-1.0, 2.0, -2.0, 2.0, -1.0],
            [2.0, -6.0, 8.0, -6.0, 2.0],
            [-2.0, 8.0, -12.0, 8.0, -2.0],
            [2.0, -6.0, 8.0, -6.0, 2.0],
            [-1.0, 2.0, -2.0, 2.0, -1.0],
        ],
        dtype=np.float32,
    )
    / 12.0
)
_SRM_KERNELS = (_SRM_K1, _SRM_K2, _SRM_K3)


def bilateral_denoise(rgb: np.ndarray) -> np.ndarray:
    """Edge-preserving smoothing attack attempting to strip high-frequency watermark residuals."""
    return cv2.bilateralFilter(rgb, d=9, sigmaColor=55, sigmaSpace=55)


def median_denoise_3x3(rgb: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(rgb, 3)


def median_denoise_5x5(rgb: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(rgb, 5)


def nlm_denoise(rgb: np.ndarray) -> np.ndarray:
    """Non-Local Means denoising attack targeting spatial watermark textures."""
    return cv2.fastNlMeansDenoisingColored(rgb, None, 8, 8, 7, 21)


def otsu_binarization(rgb: np.ndarray) -> np.ndarray:
    """Aggressive grayscale Otsu 1-bit binarization (document scanner photocopy simulation)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)


def print_scan_simulation(rgb: np.ndarray, seed: int = 42) -> np.ndarray:
    """Simulate printer dot gain, paper grain, subtle tilt (1.2 deg), and scanner JPEG compression."""
    h, w = rgb.shape[:2]
    arr = np.clip(rgb.astype(np.float32) / 255.0, 1e-4, 1.0)
    arr = np.power(arr, 1.18) * 255.0
    blurred = cv2.GaussianBlur(arr.astype(np.uint8), (0, 0), sigmaX=0.8, sigmaY=0.8).astype(np.float32)
    grain = np.random.default_rng(seed).normal(0.0, 4.0, size=blurred.shape).astype(np.float32)
    grained = np.clip(np.round(blurred + grain), 0, 255).astype(np.uint8)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 1.2, 1.0)
    rotated = cv2.warpAffine(grained, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    buf = io.BytesIO()
    Image.fromarray(rotated).save(buf, format="JPEG", quality=60)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def collusion_2user_average(wm_a: np.ndarray, wm_b: np.ndarray) -> np.ndarray:
    """2-user averaging collusion attack: 0.5 * wm_A + 0.5 * wm_B."""
    mixed = 0.5 * wm_a.astype(np.float32) + 0.5 * wm_b.astype(np.float32)
    return np.clip(np.round(mixed), 0, 255).astype(np.uint8)


def extract_srm_steganalysis_features(tiles_rgb: np.ndarray) -> np.ndarray:
    """Extract 24 SRM high-pass residual statistics per RGB image/tile [N, 24]."""
    feats: list[list[float]] = []
    for tile in tiles_rgb:
        gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        row: list[float] = []
        for kern in _SRM_KERNELS:
            res = np.clip(cv2.filter2D(gray, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT), -1.0, 1.0)
            flat = res.ravel()
            abs_r = np.abs(flat)
            row.extend(
                [
                    float(np.mean(flat)),
                    float(np.std(flat)),
                    float(np.mean(abs_r)),
                    float(np.percentile(abs_r, 90)),
                    float(np.percentile(abs_r, 99)),
                    float(np.mean(flat * flat)),
                    float(skew(flat)) if float(np.std(flat)) > 1e-8 else 0.0,
                    float(kurtosis(flat)) if float(np.std(flat)) > 1e-8 else 0.0,
                ]
            )
        feats.append(row)
    return np.asarray(feats, dtype=np.float32)


def evaluate_steganalysis_resistance(
    engine: Any,
    num_train_pages: int = 10,
    num_test_pages: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Train independent SRM steganalysis detectors (disjoint pages) to measure undetectable payload stealth."""
    gen = SyntheticDocumentGenerator()
    rng = np.random.default_rng(seed)

    def _collect(split: str, count: int, seed_offset: int) -> tuple[np.ndarray, np.ndarray]:
        X_list, y_list = [], []
        for idx in range(count):
            page = np.asarray(gen.generate_page(seed=seed_offset + idx, split=split), dtype=np.uint8)
            sid = int(rng.integers(1, (1 << 24) - 1))
            wm, _ = embed_tiled_page(page, sid, engine.encode_tiles)
            clean_tiles = np.stack([page[r * 256 : (r + 1) * 256, c * 256 : (c + 1) * 256] for r in range(6) for c in range(4)], axis=0)
            wm_tiles = np.stack([wm[r * 256 : (r + 1) * 256, c * 256 : (c + 1) * 256] for r in range(6) for c in range(4)], axis=0)
            X_list.append(extract_srm_steganalysis_features(clean_tiles))
            y_list.extend([0] * len(clean_tiles))
            X_list.append(extract_srm_steganalysis_features(wm_tiles))
            y_list.extend([1] * len(wm_tiles))
        return np.vstack(X_list), np.asarray(y_list, dtype=np.int64)

    X_tr, y_tr = _collect("train", num_train_pages, seed * 101)
    X_te, y_te = _collect("test", num_test_pages, seed * 202 + 50000)

    detectors = {
        "SRM_RandomForest": RandomForestClassifier(n_estimators=150, random_state=seed),
        "SRM_LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "SRM_SVM_RBF": SVC(kernel="rbf", probability=True, random_state=seed),
    }
    res: dict[str, Any] = {}
    for name, clf in detectors.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        probs = pipe.predict_proba(X_te)[:, 1]
        res[name] = {
            "accuracy": round(float(accuracy_score(y_te, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
        }
    return {
        "engine": getattr(engine, "name", "unknown"),
        "train_tiles": int(len(X_tr)),
        "test_tiles": int(len(X_te)),
        "detectors": res,
    }


def mcnemar_test(correct_a: list[bool], correct_b: list[bool]) -> dict[str, Any]:
    """Paired McNemar significance test comparing binary page recovery outcomes."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum((~a) & b))
    n10 = int(np.sum(a & (~b)))
    disc = n01 + n10
    if disc == 0:
        p_val = 1.0
        method = "identical_outcomes"
    elif disc < 25:
        p_val = float(binomtest(min(n01, n10), disc, 0.5, alternative="two-sided").pvalue)
        method = "exact_binomial"
    else:
        stat = ((abs(n01 - n10) - 1.0) ** 2) / float(disc)
        p_val = float(chi2.sf(stat, df=1))
        method = "chi2_continuity_corrected"
    return {
        "n_paired": int(len(a)),
        "a_only_correct_n10": n10,
        "b_only_correct_n01": n01,
        "method": method,
        "p_value": p_val,
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.01),
    }


def wilcoxon_signed_rank_test(scores_a: list[float], scores_b: list[float]) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on continuous bit accuracies."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diffs = a - b
    if np.allclose(diffs, 0.0):
        return {"n_paired": int(len(a)), "statistic": 0.0, "mean_diff": 0.0, "p_value": 1.0, "significant_005": False}
    res = wilcoxon(a, b, zero_method="wilcox")
    return {
        "n_paired": int(len(a)),
        "statistic": round(float(res.statistic), 4),
        "mean_diff": round(float(np.mean(diffs)), 4),
        "p_value": float(res.pvalue),
        "significant_005": bool(res.pvalue < 0.05),
    }


def _page_tiles_bit_acc(attacked_rgb: np.ndarray, bits96: np.ndarray, engine: Any) -> float:
    h, w = attacked_rgb.shape[:2]
    rows, cols = max(1, h // 256), max(1, w // 256)
    tiles = np.stack([attacked_rgb[r * 256 : (r + 1) * 256, c * 256 : (c + 1) * 256] for r in range(rows) for c in range(cols)], axis=0)
    logits = engine.decode_tiles(tiles)
    preds = (logits > 0.0).astype(np.uint8)
    return float(np.mean(preds == bits96.reshape(1, -1)))


def run_adversarial_benchmark(
    onnx_engine: Any,
    dwt_engine: Any,
    output_dir: str | Path,
    pdf_path: str | Path = "Proje_Oneri_Formu_Adli_Bilisim-v3.pdf",
    num_synth_pages: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 7 active anti-forensic attacks, statistical tests, steganalysis, plots, and LaTeX tables."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pages: list[np.ndarray] = []
    p_file = Path(pdf_path)
    if p_file.is_file():
        pdf = pdfium.PdfDocument(str(p_file))
        for p in pdf:
            pil = p.render(scale=2.0).to_pil().convert("RGB").resize((1024, 1536), Image.Resampling.BICUBIC)
            pages.append(np.asarray(pil, dtype=np.uint8))

    gen = SyntheticDocumentGenerator()
    for i in range(num_synth_pages):
        pages.append(np.asarray(gen.generate_page(seed=9300 + i, split="test"), dtype=np.uint8))

    sids_a = [81001 + i for i in range(len(pages))]
    sids_b = [82001 + i for i in range(len(pages))]

    results_by_engine: dict[str, Any] = {}
    paired_flags: dict[str, list[bool]] = {"onnx": [], "dwt_dct": []}
    paired_bits: dict[str, list[float]] = {"onnx": [], "dwt_dct": []}

    attack_fns = {
        "bilateral_denoise": lambda im, s: bilateral_denoise(im),
        "median_denoise_3x3": lambda im, s: median_denoise_3x3(im),
        "median_denoise_5x5": lambda im, s: median_denoise_5x5(im),
        "nlm_denoise": lambda im, s: nlm_denoise(im),
        "otsu_binarization": lambda im, s: otsu_binarization(im),
        "print_scan_simulation": lambda im, s: print_scan_simulation(im, seed=s),
    }

    for eng_key, eng in [("onnx", onnx_engine), ("dwt_dct", dwt_engine)]:
        wm_a_list = [embed_tiled_page(p, s, eng.encode_tiles)[0] for p, s in zip(pages, sids_a)]
        wm_b_list = [embed_tiled_page(p, s, eng.encode_tiles)[0] for p, s in zip(pages, sids_b)]

        per_attack: dict[str, Any] = {}
        for atk_name, fn in attack_fns.items():
            recs: list[bool] = []
            bits: list[float] = []
            for idx, (wm, sid) in enumerate(zip(wm_a_list, sids_a)):
                attacked = fn(wm, seed + idx)
                b_acc = _page_tiles_bit_acc(attacked, encode_session_payload(sid), eng)
                res = decode_tiled_page(attacked, eng.decode_tiles, enable_phase_search=True, occlusion_aware=True)
                ok = bool(res.crc_valid and res.session_id == sid)
                recs.append(ok)
                bits.append(b_acc)
                paired_flags[eng_key].append(ok)
                paired_bits[eng_key].append(b_acc)
            per_attack[atk_name] = {
                "pages_tested": len(pages),
                "recovery_rate": round(float(np.mean(recs)), 4),
                "raw_bit_accuracy": round(float(np.mean(bits)), 4),
            }

        # 7. Collusion attack (2 users averaging their copies)
        col_either, col_fp_third, col_bits_a = 0, 0, []
        for wm_a, wm_b, sa, sb in zip(wm_a_list, wm_b_list, sids_a, sids_b):
            mixed = collusion_2user_average(wm_a, wm_b)
            col_bits_a.append(_page_tiles_bit_acc(mixed, encode_session_payload(sa), eng))
            res = decode_tiled_page(mixed, eng.decode_tiles, enable_phase_search=False)
            if res.crc_valid and res.session_id in (sa, sb):
                col_either += 1
            elif res.crc_valid and res.session_id not in (sa, sb):
                col_fp_third += 1
        per_attack["collusion_2user_average"] = {
            "pages_tested": len(pages),
            "either_colluder_recovered_rate": round(col_either / len(pages), 4),
            "third_party_false_implication": col_fp_third,
            "bit_acc_vs_user_a": round(float(np.mean(col_bits_a)), 4),
        }
        results_by_engine[eng_key] = per_attack

    significance = {
        "mcnemar_page_recovery_onnx_vs_dwt": mcnemar_test(paired_flags["onnx"], paired_flags["dwt_dct"]),
        "wilcoxon_bit_acc_onnx_vs_dwt": wilcoxon_signed_rank_test(paired_bits["onnx"], paired_bits["dwt_dct"]),
    }

    steganalysis = {
        "onnx": evaluate_steganalysis_resistance(onnx_engine, num_train_pages=8, num_test_pages=5, seed=seed),
        "dwt_dct": evaluate_steganalysis_resistance(dwt_engine, num_train_pages=8, num_test_pages=5, seed=seed),
    }

    summary = {
        "pages_per_attack": len(pages),
        "attacks_by_engine": results_by_engine,
        "statistical_significance": significance,
        "steganalysis_resistance": steganalysis,
    }
    with open(out_dir / "adversarial_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _plot_adversarial_comparison(results_by_engine, out_dir / "adversarial_threat_comparison.png")
    _write_latex_tables(summary, out_dir / "thesis_tables.tex")
    return summary


def _plot_adversarial_comparison(by_eng: dict[str, Any], out_png: Path) -> None:
    keys = [k for k in ACTIVE_ATTACK_ORDER if k != "collusion_2user_average"]
    x = np.arange(len(keys))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    on_vals = [by_eng["onnx"][k]["recovery_rate"] * 100.0 for k in keys]
    dw_vals = [by_eng["dwt_dct"][k]["recovery_rate"] * 100.0 for k in keys]
    b1 = ax.bar(x - w / 2, on_vals, width=w, label="Neural ONNX (doc_residual)", color="#1b4d7a")
    b2 = ax.bar(x + w / 2, dw_vals, width=w, label="Classical DWT-DCT", color="#b45309")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Full Session Recovery Rate (%)")
    ax.set_title("Active Anti-Forensic Attacks (10 Held-Out Pages: Real Proposal PDF + Synthetic Test)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def _write_latex_tables(adv_summary: dict[str, Any], out_tex: Path) -> None:
    lines = [
        "% Auto-generated LaTeX thesis tables for YZM365 / M.Sc. Forensic Watermarking",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Active Anti-Forensic Threat Evaluation (10 Held-Out Pages: 5 Proposal PDF + 5 Test Docs)}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Attack Channel & ONNX Bit Acc (\\%) & ONNX Recovery (\\%) & DWT-DCT Bit Acc (\\%) & DWT-DCT Recovery (\\%) \\\\",
        "\\hline",
    ]
    on_a = adv_summary["attacks_by_engine"]["onnx"]
    dw_a = adv_summary["attacks_by_engine"]["dwt_dct"]
    for k in ACTIVE_ATTACK_ORDER:
        if k == "collusion_2user_average":
            o_rec = on_a[k]["either_colluder_recovered_rate"] * 100.0
            d_rec = dw_a[k]["either_colluder_recovered_rate"] * 100.0
            o_bit = on_a[k]["bit_acc_vs_user_a"] * 100.0
            d_bit = dw_a[k]["bit_acc_vs_user_a"] * 100.0
        else:
            o_rec = on_a[k]["recovery_rate"] * 100.0
            d_rec = dw_a[k]["recovery_rate"] * 100.0
            o_bit = on_a[k]["raw_bit_accuracy"] * 100.0
            d_bit = dw_a[k]["raw_bit_accuracy"] * 100.0
        safe_k = k.replace("_", "\\_")
        lines.append(f"{safe_k} & {o_bit:.2f} & {o_rec:.1f} & {d_bit:.2f} & {d_rec:.1f} \\\\")

    sig = adv_summary["statistical_significance"]
    mc = sig["mcnemar_page_recovery_onnx_vs_dwt"]
    wx = sig["wilcoxon_bit_acc_onnx_vs_dwt"]
    lines.extend([
        "\\hline",
        f"\\multicolumn{{5}}{{l}}{{McNemar ($n={mc['n_paired']}$): $p={mc['p_value']:.3e}$; Wilcoxon bit acc: $p={wx['p_value']:.3e}$ (diff={wx['mean_diff']:+.4f})}} \\\\",
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    out_tex.write_text("\n".join(lines), encoding="utf-8")
