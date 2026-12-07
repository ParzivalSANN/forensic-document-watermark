"""Tiling, perspective rectification, forensic confidence scoring, metrics, and ONNX runtime."""

from .metrics import compute_bit_accuracy, compute_psnr, compute_ssim
from .onnx_runtime import DWTDCTEngine, ONNXWatermarkEngine, export_to_onnx
from .perspective import order_corners, rectify_document, suggest_document_corners
from .tiling import ForensicDecodeResult, TileDiagnostic, decode_tiled_page, embed_tiled_page

__all__ = [
    "DWTDCTEngine",
    "ForensicDecodeResult",
    "ONNXWatermarkEngine",
    "TileDiagnostic",
    "compute_bit_accuracy",
    "compute_psnr",
    "compute_ssim",
    "decode_tiled_page",
    "embed_tiled_page",
    "export_to_onnx",
    "order_corners",
    "rectify_document",
    "suggest_document_corners",
]
