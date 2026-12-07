"""Baseline watermarking models for comparison (DWT-DCT and HiDDeN)."""

from .dwt_dct import DWTDCTWatermark
from .hidden import HiDDeNWatermarkNet

__all__ = ["DWTDCTWatermark", "HiDDeNWatermarkNet"]
