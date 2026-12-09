"""Stage-2 Forensic Meta-Verifier: 20-feature extractor & 7-model classical ML benchmark."""

from __future__ import annotations

import io
import json
from pathlib import Path
import pickle
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch

from ..coding.payload import decode_session_payload, get_bch
from ..data.synthetic_docs import SyntheticDocumentGenerator
from ..models.distortions import ScreenCameraDistortionLayer
from .occlusion_detector import _extract_masks, apply_exam_annotations

FEATURE_NAMES = [
    "logit_abs_mean",
    "logit_abs_std",
    "logit_abs_min",
    "logit_abs_max",
    "logit_abs_p10",
    "logit_abs_p90",
    "inter_tile_agree_mean",
    "inter_tile_agree_min",
    "inter_tile_cosine_mean",
    "inter_tile_cosine_std",
    "soft_abs_mean",
    "soft_abs_min",
    "soft_abs_std",
    "soft_bit_entropy",
    "bch_valid_ratio",
    "crc_valid_ratio",
    "syndrome_nonzero_ratio",
    "min_bch_errors_norm",
    "highfreq_energy_mean",
    "offwhite_std_mean",
    "annotation_area_ratio",
    "redaction_area_ratio",
    "occluded_tile_ratio",
]

CHANNEL_CLASSES = [
    "unwatermarked",
    "clean_screenshot",
    "screen_camera_distorted",
    "cropped_partial",
    "annotated_exam_or_redacted",
]


def _slice_tiles_rgb(image_rgb: np.ndarray, tile_size: int = 256) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size
    padded = (
        np.pad(image_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        if (pad_h or pad_w)
        else image_rgb
    )
    hp, wp = padded.shape[:2]
    tiles = [
        padded[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size]
        for r in range(hp // tile_size)
        for c in range(wp // tile_size)
    ]
    return np.stack(tiles, axis=0)


def extract_forensic_features(tiles_rgb: np.ndarray, tile_logits: np.ndarray) -> dict[str, float]:
    """Extract 23 interpretable forensic features from page tiles [N,H,W,3] and logits [N,96]."""
    logits = np.asarray(tile_logits, dtype=np.float32)
    if logits.ndim == 1:
        logits = logits[None, :]
    n_tiles = max(1, logits.shape[0])

    abs_l = np.abs(logits)
    hard_bits = (logits > 0.0).astype(np.float32)
    signed_bits = hard_bits * 2.0 - 1.0  # {-1, +1}

    # Inter-tile agreement & cosine similarity (watermarked pages exhibit coherent payload across tiles)
    if n_tiles > 1:
        agree_vals: list[float] = []
        cos_vals: list[float] = []
        norms = np.linalg.norm(logits, axis=1, keepdims=True) + 1e-8
        normed = logits / norms
        for i in range(n_tiles):
            for j in range(i + 1, n_tiles):
                agree_vals.append(float(np.mean(hard_bits[i] == hard_bits[j])))
                cos_vals.append(float(np.dot(normed[i], normed[j])))
        agree_mean = float(np.mean(agree_vals))
        agree_min = float(np.min(agree_vals))
        cos_mean = float(np.mean(cos_vals))
        cos_std = float(np.std(cos_vals))
    else:
        agree_mean = 1.0
        agree_min = 1.0
        cos_mean = 1.0
        cos_std = 0.0

    # Soft LLR consensus across tiles
    tile_weights = np.mean(abs_l, axis=1, keepdims=True) + 1e-4
    soft_vec = np.sum(logits * tile_weights, axis=0) / np.sum(tile_weights)
    soft_abs = np.abs(soft_vec)
    probs = 1.0 / (1.0 + np.exp(-np.clip(soft_vec, -15.0, 15.0)))
    probs_c = np.clip(probs, 1e-6, 1.0 - 1e-6)
    entropy = -np.mean(probs_c * np.log2(probs_c) + (1.0 - probs_c) * np.log2(1.0 - probs_c))

    # Algebraic BCH(96,40,t=9) and CRC-16 diagnostics
    bch = get_bch()
    bch_valid = 0
    crc_valid = 0
    syn_nonzero_total = 0.0
    min_bch_err = 10
    for row in logits:
        bits = (row > 0.0).astype(np.uint8)
        syndromes = bch._compute_syndromes(bits)
        syn_nonzero_total += sum(1 for s in syndromes if s != 0) / 18.0
        dec = decode_session_payload(bits)
        if dec.bch_ok:
            bch_valid += 1
            if dec.errors_corrected >= 0:
                min_bch_err = min(min_bch_err, dec.errors_corrected)
        if dec.valid:
            crc_valid += 1

    # Document spatial residual statistics (Laplacian high-freq energy + off-white std)
    tiles_f = np.asarray(tiles_rgb, dtype=np.float32) / 255.0
    gray = 0.299 * tiles_f[..., 0] + 0.587 * tiles_f[..., 1] + 0.114 * tiles_f[..., 2]
    lap = (
        gray[:, 1:-1, 1:-1] * -4.0
        + gray[:, :-2, 1:-1]
        + gray[:, 2:, 1:-1]
        + gray[:, 1:-1, :-2]
        + gray[:, 1:-1, 2:]
    )
    hf_energy = float(np.mean(np.abs(lap)))
    tile_std = float(np.mean(np.std(gray, axis=(1, 2))))

    # Post-watermark occlusion & annotation ratios across tiles
    ann_ratios: list[float] = []
    rd_ratios: list[float] = []
    occ_flags: list[float] = []
    for tile in np.asarray(tiles_rgb, dtype=np.uint8):
        col_m, hl_m, rd_m = _extract_masks(tile)
        ann_r = float(np.mean((col_m > 0) | (hl_m > 0)))
        rd_r = float(np.mean(rd_m > 0))
        ann_ratios.append(ann_r)
        rd_ratios.append(rd_r)
        occ_flags.append(1.0 if (ann_r + rd_r) >= 0.05 else 0.0)

    feats = {
        "logit_abs_mean": float(np.mean(abs_l)),
        "logit_abs_std": float(np.std(abs_l)),
        "logit_abs_min": float(np.min(abs_l)),
        "logit_abs_max": float(np.max(abs_l)),
        "logit_abs_p10": float(np.percentile(abs_l, 10)),
        "logit_abs_p90": float(np.percentile(abs_l, 90)),
        "inter_tile_agree_mean": agree_mean,
        "inter_tile_agree_min": agree_min,
        "inter_tile_cosine_mean": cos_mean,
        "inter_tile_cosine_std": cos_std,
        "soft_abs_mean": float(np.mean(soft_abs)),
        "soft_abs_min": float(np.min(soft_abs)),
        "soft_abs_std": float(np.std(soft_abs)),
        "soft_bit_entropy": float(entropy),
        "bch_valid_ratio": float(bch_valid / n_tiles),
        "crc_valid_ratio": float(crc_valid / n_tiles),
        "syndrome_nonzero_ratio": float(syn_nonzero_total / n_tiles),
        "min_bch_errors_norm": float(min_bch_err / 10.0),
        "highfreq_energy_mean": hf_energy,
        "offwhite_std_mean": tile_std,
        "annotation_area_ratio": float(np.mean(ann_ratios)) if ann_ratios else 0.0,
        "redaction_area_ratio": float(np.mean(rd_ratios)) if rd_ratios else 0.0,
        "occluded_tile_ratio": float(np.mean(occ_flags)) if occ_flags else 0.0,
    }
    return {k: float(np.nan_to_num(v, nan=0.0, posinf=1.0, neginf=0.0)) for k, v in feats.items()}


def _apply_cpu_distortion(
    page_rgb: np.ndarray,
    distortion: ScreenCameraDistortionLayer,
    intensity: float,
) -> np.ndarray:
    if intensity <= 0.0:
        return page_rgb
    t = torch.from_numpy(page_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        out = distortion(t, intensity=intensity).squeeze(0).permute(1, 2, 0).numpy()
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def _apply_hard_compressed(rgb: np.ndarray, seed: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (int(w * 0.68), int(h * 0.68)), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(up, (5, 5), 1.5).astype(np.float32)
    noise = np.random.default_rng(seed).normal(0.0, 8.0, size=blurred.shape).astype(np.float32)
    noisy = np.clip(np.round(blurred + noise), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noisy).save(buf, format="JPEG", quality=38)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def _apply_scenario_transform(
    base_rgb: np.ndarray,
    distortion: ScreenCameraDistortionLayer,
    inten: float,
    crop_mode: str,
    do_ann: bool,
    do_hard: bool,
    seed: int,
    include_redaction: bool,
) -> np.ndarray:
    sample = base_rgb
    if do_ann:
        sample = apply_exam_annotations(sample, seed=seed, include_redaction=include_redaction)
    if do_hard:
        sample = _apply_hard_compressed(sample, seed=seed + 53)
    sample = _apply_cpu_distortion(sample, distortion, inten)
    h, w = sample.shape[:2]
    if crop_mode == "aligned":
        sample = sample[128 : 128 + int(h * 0.72), 128 : 128 + int(w * 0.72)]
    elif crop_mode == "shifted":
        sample = sample[79 : 79 + int(h * 0.72), 43 : 43 + int(w * 0.72)]
    return sample


def find_optimal_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Choose the probability threshold in [0.02, 0.98] maximizing F1 on out-of-fold predictions."""
    y_bin = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float32)
    candidates = np.unique(np.concatenate([np.linspace(0.02, 0.98, 97), np.quantile(p, np.linspace(0.05, 0.95, 19))]))
    best_th = 0.5
    best_f1 = -1.0
    for th in candidates:
        f1 = float(f1_score(y_bin, (p >= th).astype(np.int64), zero_division=0))
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-9 and abs(float(th) - 0.5) < abs(best_th - 0.5)):
            best_f1 = f1
            best_th = float(th)
    return float(best_th)


def _generate_split_features(
    engine,
    split: str,
    num_pages: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    from ..pipeline.tiling import embed_tiled_page

    gen = SyntheticDocumentGenerator()
    distortion = ScreenCameraDistortionLayer(enable_perspective=False, enable_annotation=False)
    rng = np.random.default_rng(seed)

    rows: list[list[float]] = []
    y_bin: list[int] = []
    y_multi: list[int] = []
    slices: list[str] = []

    scenarios = [
        ("clean", 0.0, "none", False, False, 1),
        ("mild", 0.25, "none", False, False, 2),
        ("medium", 0.55, "none", False, False, 2),
        ("severe", 0.85, "none", False, False, 2),
        ("hard_compressed", 0.0, "none", False, True, 2),
        ("cropped", 0.20, "aligned", False, False, 3),
        ("shifted_crop", 0.25, "shifted", False, False, 3),
        ("annotated", 0.15, "none", True, False, 4),
    ]

    for p_idx in range(num_pages):
        page_seed = seed * 10007 + p_idx
        page_rgb = np.asarray(gen.generate_page(seed=page_seed, split=split), dtype=np.uint8)
        sid = int(rng.integers(1, (1 << 24) - 1))
        wm_page, _ = embed_tiled_page(page_rgb, sid, engine.encode_tiles)

        for label_bin, base_img, seed_off in [(1, wm_page, 17), (0, page_rgb, 31)]:
            for slice_name, inten, crop_mode, do_ann, do_hard, ch_cls in scenarios:
                sample = _apply_scenario_transform(
                    base_img,
                    distortion=distortion,
                    inten=inten,
                    crop_mode=crop_mode,
                    do_ann=do_ann,
                    do_hard=do_hard,
                    seed=page_seed + seed_off,
                    include_redaction=(p_idx % 2 == 0),
                )
                tiles = _slice_tiles_rgb(sample)
                logits = engine.decode_tiles(tiles)
                fdict = extract_forensic_features(tiles, logits)
                rows.append([fdict[k] for k in FEATURE_NAMES])
                y_bin.append(label_bin)
                y_multi.append(ch_cls if label_bin == 1 else 0)
                slices.append(slice_name)

    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(y_bin, dtype=np.int64),
        np.asarray(y_multi, dtype=np.int64),
        slices,
    )


def build_forensic_feature_dataset(
    engine,
    num_train_pages: int = 24,
    num_test_pages: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Build strictly page-and-content-disjoint train and test forensic feature matrices."""
    X_train, y_train_bin, y_train_multi, train_slices = _generate_split_features(
        engine, split="train", num_pages=num_train_pages, seed=seed
    )
    X_test, y_test_bin, y_test_multi, test_slices = _generate_split_features(
        engine, split="test", num_pages=num_test_pages, seed=seed + 50000
    )
    return {
        "feature_names": FEATURE_NAMES,
        "X_train": X_train,
        "y_train_bin": y_train_bin,
        "y_train_multi": y_train_multi,
        "train_slices": train_slices,
        "X_test": X_test,
        "y_test_bin": y_test_bin,
        "y_test_multi": y_test_multi,
        "test_slices": test_slices,
    }


def _make_models(seed: int = 42) -> dict[str, Any]:
    return {
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, random_state=seed),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=seed),
        "SVM_RBF": SVC(kernel="rbf", probability=True, random_state=seed),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed),
    }


def _bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n < 2:
        val = float(f1_score(y_true, y_pred, zero_division=0))
        return val, val
    scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(float(f1_score(yt, yp, zero_division=0)))
    if not scores:
        val = float(f1_score(y_true, y_pred, zero_division=0))
        return val, val
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def run_meta_classifier_benchmark(
    engine,
    output_dir: str | Path,
    num_train_pages: int = 24,
    num_test_pages: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate 7 classical ML forensic meta-verifiers with strict train/test separation."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = build_forensic_feature_dataset(
        engine, num_train_pages=num_train_pages, num_test_pages=num_test_pages, seed=seed
    )
    X_train, y_train = ds["X_train"], ds["y_train_bin"]
    X_test, y_test = ds["X_test"], ds["y_test_bin"]
    y_train_multi, y_test_multi = ds["y_train_multi"], ds["y_test_multi"]
    test_slices = np.asarray(ds["test_slices"])
    unique_slices = sorted(set(ds["test_slices"]))

    models = _make_models(seed=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    results: dict[str, Any] = {}
    cms: dict[str, np.ndarray] = {}
    best_name = ""
    best_score = -1.0
    best_pipe: Pipeline | None = None
    best_th = 0.5
    rf_importances: np.ndarray | None = None

    for name, clf in models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        oof_probs = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        opt_th = find_optimal_f1_threshold(y_train, oof_probs)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred_cal = (y_prob >= opt_th).astype(np.int64)

        slice_f1s: dict[str, float] = {}
        for sl in unique_slices:
            mask = test_slices == sl
            slice_f1s[sl] = round(float(f1_score(y_test[mask], y_pred[mask], zero_division=0)), 4)

        f1_vals = list(slice_f1s.values())
        ci_low, ci_high = _bootstrap_f1_ci(y_test, y_pred, n_bootstrap=500, seed=seed)

        # Multi-class leak-channel attribution fit
        multi_pipe = Pipeline([("scaler", StandardScaler()), ("clf", _make_models(seed=seed)[name])])
        multi_pipe.fit(X_train, y_train_multi)
        y_multi_pred = multi_pipe.predict(X_test)

        metrics = {
            "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_f1_std": round(float(np.std(cv_scores)), 4),
            "optimal_threshold": round(float(opt_th), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "calibrated_f1": round(float(f1_score(y_test, y_pred_cal, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "slice_f1": slice_f1s,
            "slice_f1_min": round(float(min(f1_vals)), 4),
            "slice_f1_avg": round(float(np.mean(f1_vals)), 4),
            "slice_f1_max": round(float(max(f1_vals)), 4),
            "ci95_low": round(ci_low, 4),
            "ci95_high": round(ci_high, 4),
            "multiclass_accuracy": round(float(accuracy_score(y_test_multi, y_multi_pred)), 4),
            "multiclass_f1_macro": round(float(f1_score(y_test_multi, y_multi_pred, average="macro", zero_division=0)), 4),
        }
        results[name] = metrics
        cms[name] = confusion_matrix(y_test, y_pred)

        if name == "RandomForest":
            rf_importances = pipe.named_steps["clf"].feature_importances_

        sel = (metrics["f1"], metrics["slice_f1_min"], metrics["roc_auc"])
        if best_pipe is None or sel > (results[best_name]["f1"], results[best_name]["slice_f1_min"], results[best_name]["roc_auc"]):
            best_name = name
            best_score = metrics["f1"]
            best_pipe = pipe
            best_th = opt_th

    # Save best model & full summary
    with open(out_dir / "best_meta_verifier.pkl", "wb") as f:
        pickle.dump(
            {
                "model_name": best_name,
                "pipeline": best_pipe,
                "optimal_threshold": float(best_th),
                "feature_names": FEATURE_NAMES,
            },
            f,
        )

    summary = {
        "engine_used": getattr(engine, "name", "unknown"),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "best_model": best_name,
        "best_f1": best_score,
        "models": results,
    }
    with open(out_dir / "meta_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot 1: Model comparison (F1 avg, F1 min, ROC-AUC)
    names = list(results.keys())
    x = np.arange(len(names))
    w = 0.25
    plt.figure(figsize=(10, 4.8))
    plt.bar(x - w, [results[n]["f1"] * 100 for n in names], width=w, label="Overall F1 (%)")
    plt.bar(x, [results[n]["slice_f1_min"] * 100 for n in names], width=w, label="Min Slice F1 (%)")
    plt.bar(x + w, [results[n]["roc_auc"] * 100 for n in names], width=w, label="ROC-AUC (%)")
    plt.xticks(x, names, rotation=20, ha="right")
    plt.ylabel("Score (%)")
    plt.ylim(0, 105)
    plt.title("Stage-2 Forensic Meta-Verifier Benchmark (7 Models)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "meta_model_comparison.png", dpi=150)
    plt.close()

    # Plot 2: Confusion matrices grid
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    axes_flat = axes.ravel()
    for idx, name in enumerate(names):
        ax = axes_flat[idx]
        cm = cms[name]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name}\nF1={results[name]['f1']:.3f}", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Clean", "WM"], fontsize=8)
        ax.set_yticklabels(["Clean", "WM"], fontsize=8)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=9)
    axes_flat[-1].axis("off")
    plt.suptitle("Binary Forensic Verification Confusion Matrices (Held-Out Test)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_dir / "meta_confusion_matrices.png", dpi=150)
    plt.close()

    # Plot 3: Random Forest feature importance
    if rf_importances is not None:
        order = np.argsort(rf_importances)[::-1][:12]
        plt.figure(figsize=(8.5, 4.5))
        plt.barh([FEATURE_NAMES[i] for i in order[::-1]], rf_importances[order[::-1]])
        plt.xlabel("Gini Feature Importance")
        plt.title("Top Forensic Meta-Features (Random Forest)")
        plt.tight_layout()
        plt.savefig(out_dir / "meta_feature_importance.png", dpi=150)
        plt.close()

    return summary
