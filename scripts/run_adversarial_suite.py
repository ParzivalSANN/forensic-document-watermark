"""CLI to run active anti-forensic threat evaluation, SRM steganalysis, and LaTeX thesis tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forensic_watermark.forensics.adversarial import run_adversarial_benchmark
from forensic_watermark.pipeline.onnx_runtime import DWTDCTEngine, ONNXWatermarkEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run active anti-forensic adversarial & steganalysis suite")
    parser.add_argument("--onnx-dir", type=str, default="models/onnx")
    parser.add_argument("--output-dir", type=str, default="runs/adversarial_eval")
    parser.add_argument("--pdf-path", type=str, default="Proje_Oneri_Formu_Adli_Bilisim-v3.pdf")
    parser.add_argument("--num-synth-pages", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    onnx_path = Path(args.onnx_dir)
    enc = onnx_path / "encoder.onnx"
    dec = onnx_path / "decoder.onnx"
    if enc.is_file() and dec.is_file():
        onnx_eng = ONNXWatermarkEngine(enc, dec)
    else:
        raise FileNotFoundError(f"ONNX models not found in {onnx_path}")

    dwt_eng = DWTDCTEngine()
    summary = run_adversarial_benchmark(
        onnx_engine=onnx_eng,
        dwt_engine=dwt_eng,
        output_dir=args.output_dir,
        pdf_path=args.pdf_path,
        num_synth_pages=args.num_synth_pages,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
