"""Stage-2 classical ML forensic meta-verifier and post-watermark occlusion detector."""

from .meta_classifier import (
    CHANNEL_CLASSES,
    FEATURE_NAMES,
    build_forensic_feature_dataset,
    extract_forensic_features,
    run_meta_classifier_benchmark,
)
from .occlusion_detector import (
    DetectedRegion,
    ModificationReport,
    apply_exam_annotations,
    compute_single_tile_occlusion,
    compute_tile_occlusion_ratios,
    detect_document_modifications,
)

__all__ = [
    "CHANNEL_CLASSES",
    "DetectedRegion",
    "FEATURE_NAMES",
    "ModificationReport",
    "apply_exam_annotations",
    "build_forensic_feature_dataset",
    "compute_single_tile_occlusion",
    "compute_tile_occlusion_ratios",
    "detect_document_modifications",
    "extract_forensic_features",
    "run_meta_classifier_benchmark",
]
