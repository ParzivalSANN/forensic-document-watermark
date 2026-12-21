"""Tiling, perspective rectification, adaptive scanner, forensic confidence scoring, metrics, and ONNX runtime."""

from .metrics import compute_bit_accuracy, compute_psnr, compute_ssim
from .onnx_runtime import DWTDCTEngine, ONNXWatermarkEngine, export_to_onnx
from .perspective import (
    classify_horizontal_edges,
    order_corners,
    rectify_document,
    rectify_partial_document,
    suggest_document_corner_candidates,
    suggest_document_corners,
)
from .scanner import (
    CaptureQualityReport,
    adaptive_deep_scan,
    apply_clahe_luma,
    apply_unsharp_deblur,
    assess_capture_quality,
    normalize_illumination,
    normalize_paper_white_balance,
    shift_image,
)
from .tiling import ForensicDecodeResult, TileDiagnostic, decode_tiled_page, embed_tiled_page

__all__ = [
    "CaptureQualityReport",
    "DWTDCTEngine",
    "ForensicDecodeResult",
    "ONNXWatermarkEngine",
    "TileDiagnostic",
    "adaptive_deep_scan",
    "apply_clahe_luma",
    "apply_unsharp_deblur",
    "assess_capture_quality",
    "compute_bit_accuracy",
    "compute_psnr",
    "compute_ssim",
    "decode_tiled_page",
    "embed_tiled_page",
    "export_to_onnx",
    "normalize_illumination",
    "normalize_paper_white_balance",
    "order_corners",
    "rectify_document",
    "shift_image",
    "suggest_document_corners",
]
