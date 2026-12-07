"""Page-level 256x256 tiling, BCH+CRC consensus voting, phase search, and forensic confidence scoring."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
import time
from typing import Callable

import numpy as np

from ..coding.payload import compute_false_alarm_probability, decode_session_payload, encode_session_payload
from ..forensics.occlusion_detector import compute_single_tile_occlusion
from .metrics import compute_psnr, compute_ssim


@dataclass
class TileDiagnostic:
    row: int
    col: int
    x: int
    y: int
    offset_label: str
    bch_ok: bool
    crc_ok: bool
    valid: bool
    session_id: int | None
    errors_corrected: int
    mean_confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ForensicDecodeResult:
    verdict: str
    session_id: int | None
    crc_valid: bool
    bch_valid: bool
    bch_errors_corrected: int
    confidence_score: float
    theoretical_pfa: float
    crc16_theoretical_pfa: float
    tiles_total: int
    tiles_valid: int
    tiles_valid_consensus: int
    soft_vote_used: bool
    elapsed_ms: float
    tile_diagnostics: list[TileDiagnostic]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tile_diagnostics"] = [t.to_dict() for t in self.tile_diagnostics]
        return d


def embed_tiled_page(
    page_rgb: np.ndarray,
    session_id: int,
    block_encoder_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    tile_size: int = 256,
    pad_value: int = 246,
) -> tuple[np.ndarray, dict[str, float]]:
    """Embed a 96-bit BCH+CRC session payload into every 256x256 tile of a document page."""
    t0 = time.perf_counter()
    h, w = page_rgb.shape[:2]
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size
    if pad_h or pad_w:
        padded = np.pad(
            page_rgb,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="constant",
            constant_values=pad_value,
        )
    else:
        padded = page_rgb.copy()

    hp, wp = padded.shape[:2]
    rows = hp // tile_size
    cols = wp // tile_size

    tiles: list[np.ndarray] = []
    for r in range(rows):
        for c in range(cols):
            y0, x0 = r * tile_size, c * tile_size
            tiles.append(padded[y0 : y0 + tile_size, x0 : x0 + tile_size])
    tiles_arr = np.stack(tiles, axis=0)

    codeword = encode_session_payload(session_id)
    wm_tiles = block_encoder_fn(tiles_arr, codeword)

    out_padded = np.empty_like(padded)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            y0, x0 = r * tile_size, c * tile_size
            out_padded[y0 : y0 + tile_size, x0 : x0 + tile_size] = wm_tiles[idx]
            idx += 1

    wm_page = out_padded[:h, :w].copy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    psnr = compute_psnr(page_rgb, wm_page)
    ssim = compute_ssim(page_rgb, wm_page)
    return wm_page, {
        "session_id": int(session_id),
        "tiles_count": int(rows * cols),
        "psnr_db": round(psnr, 3),
        "ssim": round(ssim, 5),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def decode_tiled_page(
    rectified_rgb: np.ndarray,
    block_decoder_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 256,
    enable_phase_search: bool = False,
    occlusion_aware: bool = True,
) -> ForensicDecodeResult:
    """Decode tiled watermark with per-tile BCH+CRC, majority consensus, and soft-LLR voting."""
    t0 = time.perf_counter()
    h, w = rectified_rgb.shape[:2]
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size
    if pad_h or pad_w:
        padded = np.pad(rectified_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    else:
        padded = rectified_rgb

    hp, wp = padded.shape[:2]
    offsets = [(0, 0)]
    if enable_phase_search:
        half = tile_size // 2
        if hp >= tile_size + half:
            offsets.append((half, 0))
        if wp >= tile_size + half:
            offsets.append((0, half))
        if hp >= tile_size + half and wp >= tile_size + half:
            offsets.append((half, half))

    tiles: list[np.ndarray] = []
    meta: list[tuple[int, int, int, int, str]] = []
    for oy, ox in offsets:
        label = f"({ox},{oy})"
        rows = (hp - oy) // tile_size
        cols = (wp - ox) // tile_size
        for r in range(rows):
            for c in range(cols):
                y0 = oy + r * tile_size
                x0 = ox + c * tile_size
                tiles.append(padded[y0 : y0 + tile_size, x0 : x0 + tile_size])
                meta.append((r, c, x0, y0, label))

    if not tiles:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ForensicDecodeResult(
            verdict="NO_WATERMARK_DETECTED",
            session_id=None,
            crc_valid=False,
            bch_valid=False,
            bch_errors_corrected=-1,
            confidence_score=0.0,
            theoretical_pfa=1.0,
            crc16_theoretical_pfa=2.0 ** (-16),
            tiles_total=0,
            tiles_valid=0,
            tiles_valid_consensus=0,
            soft_vote_used=False,
            elapsed_ms=round(elapsed_ms, 2),
            tile_diagnostics=[],
        )

    tiles_arr = np.stack(tiles, axis=0)
    logits_all = block_decoder_fn(tiles_arr)  # [N, 96]

    diagnostics: list[TileDiagnostic] = []
    valid_ids: list[int] = []
    valid_errors: dict[int, list[int]] = {}
    soft_weights = np.zeros(len(tiles), dtype=np.float32)

    for i, ((r, c, x0, y0, label), tile_logits) in enumerate(zip(meta, logits_all)):
        hard_bits = (tile_logits > 0.0).astype(np.uint8)
        res = decode_session_payload(hard_bits)
        mean_conf = float(np.mean(np.abs(tile_logits)))
        tex_weight = 1.0 + min(2.0, float(tiles_arr[i].std()) / 35.0)
        occ_factor = 1.0
        if occlusion_aware:
            occ_ratio = compute_single_tile_occlusion(tiles_arr[i])
            occ_factor = max(0.05, 1.0 - 2.5 * occ_ratio)
        soft_weights[i] = max(1e-3, mean_conf) * tex_weight * occ_factor

        diagnostics.append(
            TileDiagnostic(
                row=r,
                col=c,
                x=x0,
                y=y0,
                offset_label=label,
                bch_ok=res.bch_ok,
                crc_ok=res.crc_ok,
                valid=res.valid,
                session_id=res.session_id,
                errors_corrected=res.errors_corrected,
                mean_confidence=round(mean_conf, 4),
            )
        )
        if res.valid and res.session_id is not None:
            valid_ids.append(res.session_id)
            valid_errors.setdefault(res.session_id, []).append(res.errors_corrected)

    # Primary grid count for fair reporting
    primary_diags = [d for d in diagnostics if d.offset_label == "(0,0)"]
    tiles_total = len(primary_diags) if primary_diags else len(diagnostics)

    # Soft LLR weighted sum across primary grid (or all tiles if phase search needed)
    primary_indices = [i for i, d in enumerate(diagnostics) if d.offset_label == "(0,0)"]
    use_indices = primary_indices if primary_indices else list(range(len(diagnostics)))
    weighted_logits = np.sum(logits_all[use_indices] * soft_weights[use_indices, None], axis=0)
    soft_bits = (weighted_logits > 0.0).astype(np.uint8)
    soft_res = decode_session_payload(soft_bits)

    consensus_id: int | None = None
    agreeing_tiles = 0
    bch_errors = -1
    crc_valid = False
    bch_valid = False
    soft_vote_used = False

    if valid_ids:
        counts = Counter(valid_ids)
        consensus_id, agreeing_tiles = counts.most_common(1)[0]
        # Count agreeing tiles on primary grid first if present, else total
        primary_agree = sum(1 for d in primary_diags if d.valid and d.session_id == consensus_id)
        agreeing_report = primary_agree if primary_agree > 0 else agreeing_tiles
        bch_errors = int(min(valid_errors[consensus_id]))
        crc_valid = True
        bch_valid = True
        # Also check if soft vote agrees
        if soft_res.valid and soft_res.session_id == consensus_id:
            bch_errors = min(bch_errors, soft_res.errors_corrected)
    elif soft_res.valid and soft_res.session_id is not None:
        consensus_id = soft_res.session_id
        agreeing_report = 0
        bch_errors = soft_res.errors_corrected
        crc_valid = True
        bch_valid = True
        soft_vote_used = True
    else:
        agreeing_report = 0

    pfa_info = compute_false_alarm_probability(
        num_tiles=max(1, tiles_total),
        agreeing_tiles=agreeing_report,
        bch_errors=bch_errors,
        soft_crc_ok=soft_vote_used,
    )

    if not crc_valid or consensus_id is None:
        confidence_score = 0.0
        verdict = "NO_WATERMARK_DETECTED"
    else:
        agree_ratio = agreeing_report / max(1, tiles_total)
        err_factor = max(0.25, 1.0 - (max(0, bch_errors) / 12.0))
        if agreeing_report >= 2:
            confidence_score = min(99.9, 65.0 + 30.0 * agree_ratio + 5.0 * err_factor)
            verdict = "HIGH_CONFIDENCE_MATCH"
        elif agreeing_report == 1:
            confidence_score = min(84.0, 52.0 + 25.0 * err_factor)
            verdict = "MODERATE_CONFIDENCE_MATCH"
        else:
            # Soft LLR vote succeeded where individual tiles failed
            confidence_score = min(78.0, 48.0 + 25.0 * err_factor)
            verdict = "MODERATE_CONFIDENCE_MATCH"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ForensicDecodeResult(
        verdict=verdict,
        session_id=consensus_id,
        crc_valid=crc_valid,
        bch_valid=bch_valid,
        bch_errors_corrected=bch_errors,
        confidence_score=round(float(confidence_score), 2),
        theoretical_pfa=float(pfa_info["combined_consensus_pfa"]),
        crc16_theoretical_pfa=float(pfa_info["crc16_theoretical_pfa"]),
        tiles_total=tiles_total,
        tiles_valid=len(valid_ids),
        tiles_valid_consensus=agreeing_report,
        soft_vote_used=soft_vote_used,
        elapsed_ms=round(elapsed_ms, 2),
        tile_diagnostics=diagnostics,
    )
