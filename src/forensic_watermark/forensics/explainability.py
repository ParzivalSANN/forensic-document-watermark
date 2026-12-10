"""Forensic explainability (XAI): ENFSI Likelihood Ratio, collusion anomaly checks, and heatmaps."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def compute_enfsi_likelihood_ratio(
    crc_valid: bool,
    theoretical_pfa: float,
    tiles_valid_consensus: int,
    tiles_total: int,
    bch_errors_corrected: int,
) -> dict[str, Any]:
    """Compute ENFSI-aligned forensic Likelihood Ratio LR = P(E|H_p) / P(E|H_d) and verbal scale."""
    if not crc_valid or tiles_valid_consensus <= 0:
        return {
            "lr_scientific": "1.00e+00",
            "log10_lr": 0.0,
            "p_e_given_hp": 0.05,
            "p_e_given_hd": 0.05,
            "verbal_scale": "NO_SUPPORT_INCONCLUSIVE",
            "verbal_scale_tr": "Destek Bulunamadı / Sonuçsuz",
            "explanation_tr": "Geçerli BCH+CRC-16 uzlaşısı bulunamadığından kaynak eşleşmesi lehine veya aleyhine adli destek oluşmadı.",
        }

    # Conservative prosecution-hypothesis observation likelihood P(E|H_p)
    agree_ratio = min(1.0, max(0.0, tiles_valid_consensus / max(1, tiles_total)))
    err_penalty = max(0.0, min(1.0, bch_errors_corrected / 9.0))
    p_hp = max(0.50, min(0.99, 0.70 + 0.29 * agree_ratio - 0.12 * err_penalty))

    # Defense-hypothesis false-alarm floor bounded away from zero to remain well-defined
    p_hd = max(1e-300, float(theoretical_pfa))
    log10_lr = math.log10(p_hp) - math.log10(p_hd)
    lr_str = f"10^{log10_lr:.1f}" if log10_lr >= 12.0 else f"{(10.0 ** log10_lr):.2e}"

    if log10_lr >= 6.0:
        scale, scale_tr = "EXTREMELY_STRONG_SUPPORT", "Aşırı Güçlü Destek (LR >= 10^6)"
    elif log10_lr >= 4.0:
        scale, scale_tr = "VERY_STRONG_SUPPORT", "Çok Güçlü Destek (10^4–10^6)"
    elif log10_lr >= 3.0:
        scale, scale_tr = "STRONG_SUPPORT", "Güçlü Destek (10^3–10^4)"
    elif log10_lr >= 2.0:
        scale, scale_tr = "MODERATELY_STRONG_SUPPORT", "Orta-Üstü Güçlü Destek (10^2–10^3)"
    elif log10_lr >= 1.0:
        scale, scale_tr = "MODERATE_SUPPORT", "Orta Düzey Destek (10^1–10^2)"
    else:
        scale, scale_tr = "WEAK_SUPPORT", "Zayıf Destek (1–10)"

    return {
        "lr_scientific": lr_str,
        "log10_lr": round(float(log10_lr), 2),
        "p_e_given_hp": round(float(p_hp), 4),
        "p_e_given_hd": float(theoretical_pfa),
        "verbal_scale": scale,
        "verbal_scale_tr": scale_tr,
        "explanation_tr": (
            f"ENFSI ölçeğine göre elde edilen kanıt ({tiles_valid_consensus}/{max(1, tiles_total)} blok "
            f"uzlaşısı, {bch_errors_corrected} BCH düzeltme) aynı oturumdan kaynaklanma hipotezini "
            f"rastlantısal eşleşme hipotezine göre ~10^{log10_lr:.1f} kat desteklemektedir."
        ),
    }


def assess_collusion_anomaly(
    tile_diagnostics: list[Any],
    crc_valid: bool,
) -> dict[str, Any]:
    """Detect multi-session conflicts or uniform logit degradation indicative of 2-user collusion."""
    primary = [
        t for t in tile_diagnostics
        if (getattr(t, "offset_label", None) if not isinstance(t, dict) else t.get("offset_label")) == "(0,0)"
    ]
    pool = primary or tile_diagnostics
    if not pool:
        return {
            "status": "NONE",
            "distinct_valid_sessions": [],
            "mean_tile_confidence": 0.0,
            "note_tr": "Blok tanılaması mevcut değil.",
        }

    sids: list[int] = []
    confs: list[float] = []
    bch_ok_cnt = 0
    for t in pool:
        valid = bool(getattr(t, "valid", False) if not isinstance(t, dict) else t.get("valid", False))
        bch_ok = bool(getattr(t, "bch_ok", False) if not isinstance(t, dict) else t.get("bch_ok", False))
        sid = getattr(t, "session_id", None) if not isinstance(t, dict) else t.get("session_id")
        mc = float(getattr(t, "mean_confidence", 0.0) if not isinstance(t, dict) else t.get("mean_confidence", 0.0))
        confs.append(mc)
        if bch_ok:
            bch_ok_cnt += 1
        if valid and sid is not None:
            sids.append(int(sid))

    distinct = sorted(set(sids))
    mean_conf = float(np.mean(confs)) if confs else 0.0

    if len(distinct) >= 2:
        return {
            "status": "MULTI_SESSION_CONFLICT",
            "distinct_valid_sessions": distinct,
            "mean_tile_confidence": round(mean_conf, 3),
            "note_tr": (
                f"Farklı bloklarda birden fazla geçerli oturum kimliği ({distinct}) saptandı; "
                "iki kullanıcılı işbirliği (collusion) veya sayfa birleştirme şüphesi."
            ),
        }

    # Heuristic warning if raw logit strength is above clean noise (~2.8+) yet ECC consensus failed
    if not crc_valid and mean_conf >= 2.8 and bch_ok_cnt == 0:
        return {
            "status": "POSSIBLE_COLLUSION_OR_HEAVY_TAMPER",
            "distinct_valid_sessions": distinct,
            "mean_tile_confidence": round(mean_conf, 3),
            "note_tr": (
                "Ortalama sinyal enerjisi temiz kağıt eşiğinin üzerinde olmasına rağmen tüm bloklarda "
                "ECC bozulmuş; işbirliği (averaging collusion) veya agresif filtreleme şüphesi."
            ),
        }

    return {
        "status": "NONE",
        "distinct_valid_sessions": distinct,
        "mean_tile_confidence": round(mean_conf, 3),
        "note_tr": "Çoklu oturum çakışması veya işbirliği anomalisi gözlenmedi.",
    }


def render_tile_confidence_heatmap(
    rectified_rgb: np.ndarray,
    tile_diagnostics: list[Any],
    recovered_session_id: int | None,
    tile_size: int = 256,
) -> np.ndarray:
    """Render an RGB translucent tile-by-tile BCH error & logit confidence forensic heatmap."""
    canvas = rectified_rgb.astype(np.float32).copy()
    h, w = canvas.shape[:2]

    primary = [
        t for t in tile_diagnostics
        if (getattr(t, "offset_label", None) if not isinstance(t, dict) else t.get("offset_label")) == "(0,0)"
    ]
    for t in (primary or tile_diagnostics):
        x = int(getattr(t, "x", 0) if not isinstance(t, dict) else t.get("x", 0))
        y = int(getattr(t, "y", 0) if not isinstance(t, dict) else t.get("y", 0))
        valid = bool(getattr(t, "valid", False) if not isinstance(t, dict) else t.get("valid", False))
        sid = getattr(t, "session_id", None) if not isinstance(t, dict) else t.get("session_id")
        errs = int(getattr(t, "errors_corrected", -1) if not isinstance(t, dict) else t.get("errors_corrected", -1))
        conf = float(getattr(t, "mean_confidence", 0.0) if not isinstance(t, dict) else t.get("mean_confidence", 0.0))

        x1 = min(w, x + tile_size)
        y1 = min(h, y + tile_size)
        if x1 <= x or y1 <= y:
            continue

        matched = valid and (recovered_session_id is not None and sid == recovered_session_id)
        if matched and errs == 0:
            tint = np.array([22.0, 163.0, 74.0], dtype=np.float32)    # deep green
            alpha = 0.24
        elif matched and errs <= 4:
            tint = np.array([13.0, 148.0, 136.0], dtype=np.float32)   # teal
            alpha = 0.26
        elif matched:
            tint = np.array([217.0, 119.0, 6.0], dtype=np.float32)    # amber (high BCH correction)
            alpha = 0.28
        else:
            tint = np.array([220.0, 38.0, 38.0], dtype=np.float32)    # crimson (unmatched/damaged)
            alpha = 0.22

        roi = canvas[y:y1, x:x1]
        canvas[y:y1, x:x1] = roi * (1.0 - alpha) + tint * alpha

    out = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
    for t in (primary or tile_diagnostics):
        x = int(getattr(t, "x", 0) if not isinstance(t, dict) else t.get("x", 0))
        y = int(getattr(t, "y", 0) if not isinstance(t, dict) else t.get("y", 0))
        valid = bool(getattr(t, "valid", False) if not isinstance(t, dict) else t.get("valid", False))
        sid = getattr(t, "session_id", None) if not isinstance(t, dict) else t.get("session_id")
        errs = int(getattr(t, "errors_corrected", -1) if not isinstance(t, dict) else t.get("errors_corrected", -1))
        conf = float(getattr(t, "mean_confidence", 0.0) if not isinstance(t, dict) else t.get("mean_confidence", 0.0))

        x1 = min(w - 1, x + tile_size - 1)
        y1 = min(h - 1, y + tile_size - 1)
        if x1 <= x or y1 <= y:
            continue
        matched = valid and (recovered_session_id is not None and sid == recovered_session_id)
        border = (22, 163, 74) if matched else (185, 28, 28)
        cv2.rectangle(out, (x, y), (x1, y1), border, 2)
        tag = f"E{errs} | {conf:.1f}" if matched else f"FAIL | {conf:.1f}"
        cv2.putText(out, tag, (x + 10, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 23, 42), 2, cv2.LINE_AA)
    return out


def render_amplified_residual_map(
    original_rgb: np.ndarray,
    watermarked_rgb: np.ndarray,
    gain: float = 20.0,
) -> np.ndarray:
    """Render a x20 amplified forensic delta visualization showing spatial/edge-adaptive embedding."""
    diff = np.abs(watermarked_rgb.astype(np.float32) - original_rgb.astype(np.float32))
    mag = np.mean(diff, axis=2) * float(gain)
    norm_u8 = np.clip(np.round(mag), 0, 255).astype(np.uint8)
    # Apply perceptually uniform viridis/ocean colormap in BGR then convert to RGB
    bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_OCEAN)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
