"""Unit tests for CRC-16, BCH(96, 40, t=9), and false-positive rejection."""

from __future__ import annotations

import numpy as np
import pytest

from forensic_watermark.coding import (
    BCH96_40,
    append_crc16,
    compute_false_alarm_probability,
    decode_session_payload,
    encode_session_payload,
    verify_and_extract_crc16,
)


def test_crc16_roundtrip_and_corruption() -> None:
    sid = 1234567
    bits40 = append_crc16(sid)
    assert bits40.shape == (40,)
    recovered, ok = verify_and_extract_crc16(bits40)
    assert ok is True
    assert recovered == sid

    # Flip one bit -> CRC must fail
    corrupted = bits40.copy()
    corrupted[17] ^= 1
    _, ok_bad = verify_and_extract_crc16(corrupted)
    assert ok_bad is False


def test_bch_corrects_up_to_9_random_errors() -> None:
    bch = BCH96_40()
    rng = np.random.default_rng(42)
    for num_err in range(0, 10):
        for _ in range(30):
            msg = rng.integers(0, 2, size=40, dtype=np.uint8)
            cw = bch.encode(msg)
            assert cw.shape == (96,)
            rx = cw.copy()
            if num_err > 0:
                err_idx = rng.choice(96, size=num_err, replace=False)
                rx[err_idx] ^= 1
            decoded, errs, ok = bch.decode(rx)
            assert ok is True, f"Failed to decode with {num_err} errors"
            assert errs == num_err
            assert decoded is not None
            assert np.array_equal(decoded, msg)


def test_payload_zero_false_positives_on_2000_random_vectors() -> None:
    rng = np.random.default_rng(2026)
    false_positives = 0
    for _ in range(2000):
        rand_bits = rng.integers(0, 2, size=96, dtype=np.uint8)
        res = decode_session_payload(rand_bits)
        if res.valid:
            false_positives += 1
    assert false_positives == 0


def test_encode_decode_session_payload_and_pfa() -> None:
    sid = 987654
    cw = encode_session_payload(sid)
    rng = np.random.default_rng(7)
    rx = cw.copy()
    rx[rng.choice(96, size=7, replace=False)] ^= 1

    res = decode_session_payload(rx)
    assert res.valid is True
    assert res.bch_ok is True
    assert res.crc_ok is True
    assert res.session_id == sid
    assert res.errors_corrected == 7

    pfa = compute_false_alarm_probability(num_tiles=24, agreeing_tiles=4, bch_errors=3)
    assert pfa["crc16_theoretical_pfa"] == pytest.approx(2.0 ** (-16))
    assert pfa["combined_consensus_pfa"] < 1e-12
