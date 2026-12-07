"""CLI to run the academic 7-model Forensic Meta-Verifier & robustness evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forensic_watermark.forensics.meta_classifier import run_meta_classifier_benchmark
from forensic_watermark.pipeline.onnx_runtime import DWTDCTEngine, ONNXWatermarkEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7-model classical ML forensic meta-verifier benchmark")
    parser.add_argument("--onnx-dir", type=str, default="models/onnx")
    parser.add_argument("--output-dir", type=str, default="runs/academic_benchmark")
    parser.add_argument("--train-pages", type=int, default=24)
    parser.add_argument("--test-pages", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    onnx_path = Path(args.onnx_dir)
    enc = onnx_path / "encoder.onnx"
    dec = onnx_path / "decoder.onnx"
    if enc.is_file() and dec.is_file():
        engine = ONNXWatermarkEngine(enc, dec)
    else:
        engine = DWTDCTEngine()

    summary = run_meta_classifier_benchmark(
        engine=engine,
        output_dir=args.output_dir,
        num_train_pages=args.train_pages,
        num_test_pages=args.test_pages,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
