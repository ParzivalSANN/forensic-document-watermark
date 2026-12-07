"""Synthetic and real screen-camera document dataset utilities."""

from .real_captures import RealCaptureRecord, RealCaptureTileDataset, load_real_capture_manifest, validate_device_splits
from .synthetic_docs import SyntheticDocBlockDataset, SyntheticDocumentGenerator

__all__ = [
    "RealCaptureRecord",
    "RealCaptureTileDataset",
    "SyntheticDocBlockDataset",
    "SyntheticDocumentGenerator",
    "load_real_capture_manifest",
    "validate_device_splits",
]
