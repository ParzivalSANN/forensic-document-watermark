"""CLI to export a PyTorch checkpoint to ONNX and benchmark CPU inference latency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forensic_watermark.pipeline.onnx_runtime import export_to_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained PyTorch watermark checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="models/onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--benchmark-tiles", type=int, default=24)
    args = parser.parse_args()

    report = export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        opset=args.opset,
        benchmark_tiles=args.benchmark_tiles,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
