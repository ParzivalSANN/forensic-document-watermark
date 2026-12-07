"""Unified 96-bit forensic payload codec (24-bit session + 16-bit CRC + BCH(96,40,t=9))."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .bch import BCH96_40
from .crc16 import append_crc16, verify_and_extract_crc16

_BCH_INSTANCE: BCH96_40 | None = None


def get_bch() -> BCH96_40:
    global _BCH_INSTANCE
    if _BCH_INSTANCE is None:
        _BCH_INSTANCE = BCH96_40()
    return _BCH_INSTANCE


@dataclass
class PayloadDecodeResult:
    valid: bool
    session_id: int | None
    bch_ok: bool
    crc_ok: bool
    errors_corrected: int


def encode_session_payload(session_id: int) -> np.ndarray:
    """Encode a 24-bit session_id into a 96-bit BCH+CRC codeword."""
    bits40 = append_crc16(session_id)
    return get_bch().encode(bits40)


def decode_session_payload(codeword_bits: np.ndarray) -> PayloadDecodeResult:
    """Decode a 96-bit hard-decision codeword and validate BCH + CRC-16."""
    bits = np.asarray(codeword_bits, dtype=np.uint8).ravel()
    if bits.size != 96:
        raise ValueError(f"Expected 96 bits, got {bits.size}")
    msg40, errors, bch_ok = get_bch().decode(bits)
    if not bch_ok or msg40 is None:
        return PayloadDecodeResult(
            valid=False,
            session_id=None,
            bch_ok=False,
            crc_ok=False,
            errors_corrected=-1,
        )
    session_id, crc_ok = verify_and_extract_crc16(msg40)
    return PayloadDecodeResult(
        valid=bool(bch_ok and crc_ok),
        session_id=session_id if crc_ok else None,
        bch_ok=True,
        crc_ok=crc_ok,
        errors_corrected=errors,
    )


def compute_false_alarm_probability(
    num_tiles: int,
    agreeing_tiles: int,
    bch_errors: int,
    soft_crc_ok: bool = False,
) -> dict[str, float]:
    """Compute conservative CRC-16 and combined BCH+CRC+consensus false-alarm bounds."""
    crc_single_pfa = 2.0 ** (-16)  # ~1.52588e-5

    # Under uniform random 96-bit input, probability a random word lies within Hamming radius <= t
    # of a valid BCH(96,40) codeword is sum_{i=0..9} C(96,i) / 2^56; shortened rejection lowers it further.
    bch_ball_size = sum(math.comb(96, i) for i in range(0, 10))
    bch_accept_prob = min(1.0, bch_ball_size / (2.0 ** 56))
    single_tile_joint_pfa = bch_accept_prob * crc_single_pfa

    if agreeing_tiles >= 2:
        # At least k agreeing tiles out of N matching the SAME random 24-bit session ID
        # P <= C(N, k) * single_tile_joint_pfa * (single_tile_joint_pfa * 2^-24)^(k-1)
        comb = math.comb(max(1, num_tiles), agreeing_tiles)
        same_id_follow = single_tile_joint_pfa * (2.0 ** (-24))
        combined_pfa = min(1.0, comb * single_tile_joint_pfa * (same_id_follow ** (agreeing_tiles - 1)))
    elif agreeing_tiles == 1:
        combined_pfa = min(1.0, max(1, num_tiles) * single_tile_joint_pfa)
    elif soft_crc_ok:
        combined_pfa = single_tile_joint_pfa
    else:
        combined_pfa = 1.0

    # Slight penalty factor if BCH had to correct close to t=9 errors in single-tile mode
    error_margin = max(0, 9 - max(0, bch_errors))
    return {
        "crc16_theoretical_pfa": crc_single_pfa,
        "single_tile_bch_crc_pfa": single_tile_joint_pfa,
        "combined_consensus_pfa": combined_pfa,
        "bch_error_margin": float(error_margin),
    }
