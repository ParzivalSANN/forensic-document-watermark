"""CRC-16-CCITT framing for 24-bit forensic session IDs."""

from __future__ import annotations

import numpy as np


def crc16_ccitt(data: bytes, poly: int = 0x1021, init: int = 0xFFFF) -> int:
    """Compute standard CRC-16-CCITT (poly=0x1021, init=0xFFFF) over bytes."""
    crc = init & 0xFFFF
    for byte in data:
        crc ^= (byte & 0xFF) << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ poly) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _int_to_bits_msb(value: int, width: int) -> np.ndarray:
    return np.array([(value >> (width - 1 - i)) & 1 for i in range(width)], dtype=np.uint8)


def _bits_to_int_msb(bits: np.ndarray) -> int:
    val = 0
    for b in bits:
        val = (val << 1) | (int(b) & 1)
    return val


def append_crc16(session_id: int) -> np.ndarray:
    """Pack a 24-bit session_id + 16-bit CRC-16-CCITT into a 40-bit uint8 array (MSB-first)."""
    if not (0 <= session_id < (1 << 24)):
        raise ValueError(f"session_id must be in [0, {(1 << 24) - 1}], got {session_id}")
    raw_bytes = int(session_id).to_bytes(3, byteorder="big")
    crc = crc16_ccitt(raw_bytes)
    sid_bits = _int_to_bits_msb(session_id, 24)
    crc_bits = _int_to_bits_msb(crc, 16)
    return np.concatenate([sid_bits, crc_bits]).astype(np.uint8)


def verify_and_extract_crc16(bits40: np.ndarray) -> tuple[int, bool]:
    """Verify CRC-16 on a 40-bit array and return (session_id, is_valid)."""
    arr = np.asarray(bits40, dtype=np.uint8).ravel()
    if arr.size != 40:
        raise ValueError(f"Expected 40 bits, got {arr.size}")
    session_id = _bits_to_int_msb(arr[:24])
    rx_crc = _bits_to_int_msb(arr[24:40])
    expected_crc = crc16_ccitt(session_id.to_bytes(3, byteorder="big"))
    return session_id, (rx_crc == expected_crc)
