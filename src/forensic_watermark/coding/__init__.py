"""Forensic payload coding: CRC-16, BCH(96, 40, t=9), and false-alarm statistics."""

from .bch import BCH96_40
from .crc16 import append_crc16, crc16_ccitt, verify_and_extract_crc16
from .payload import (
    PayloadDecodeResult,
    compute_false_alarm_probability,
    decode_session_payload,
    encode_session_payload,
)

__all__ = [
    "BCH96_40",
    "PayloadDecodeResult",
    "append_crc16",
    "compute_false_alarm_probability",
    "crc16_ccitt",
    "decode_session_payload",
    "encode_session_payload",
    "verify_and_extract_crc16",
]
