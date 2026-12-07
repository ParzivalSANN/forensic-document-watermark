"""ONNX export, parity verification, CPU latency benchmarking, and inference engines."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ..config import ProjectConfig
from ..models.baselines.dwt_dct import DWTDCTWatermark
from ..models.watermark_net import build_watermark_system


def export_to_onnx(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    opset: int = 17,
    benchmark_tiles: int = 24,
) -> dict[str, Any]:
    """Export encoder and decoder from a PyTorch checkpoint to ONNX and verify CPU parity."""
    import onnxruntime as ort

    ckpt_path = Path(checkpoint_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config") or {}
    cfg = ProjectConfig(
        arch=cfg_dict.get("arch", "doc_residual"),
        tile_size=int(cfg_dict.get("tile_size", 256)),
        message_bits=int(cfg_dict.get("message_bits", 96)),
    )
    if "model" in cfg_dict:
        for k, v in cfg_dict["model"].items():
            if hasattr(cfg.model, k):
                setattr(cfg.model, k, v)

    system = build_watermark_system(cfg)
    system.load_state_dict(ckpt["model"], strict=True)
    system.eval()

    tile_size = cfg.tile_size
    msg_bits = cfg.message_bits
    dummy_img = torch.rand(2, 3, tile_size, tile_size, dtype=torch.float32)
    dummy_msg = torch.randint(0, 2, (2, msg_bits), dtype=torch.float32)

    enc_path = out_dir / "encoder.onnx"
    dec_path = out_dir / "decoder.onnx"

    torch.onnx.export(
        system.encoder,
        (dummy_img, dummy_msg),
        str(enc_path),
        input_names=["image", "message"],
        output_names=["watermarked"],
        dynamic_axes={
            "image": {0: "batch"},
            "message": {0: "batch"},
            "watermarked": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )

    torch.onnx.export(
        system.decoder,
        (dummy_img,),
        str(dec_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )

    # Parity check against PyTorch
    with torch.no_grad():
        pt_wm = system.encoder(dummy_img, dummy_msg).numpy()
        pt_logits = system.decoder(dummy_img).numpy()

    enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

    ort_wm = enc_sess.run(None, {"image": dummy_img.numpy(), "message": dummy_msg.numpy()})[0]
    ort_logits = dec_sess.run(None, {"image": dummy_img.numpy()})[0]

    enc_diff = float(np.max(np.abs(pt_wm - ort_wm)))
    dec_diff = float(np.max(np.abs(pt_logits - ort_logits)))

    # CPU latency benchmark on benchmark_tiles (e.g., 24 tiles = 1024x1536 page)
    bench_img = np.random.rand(benchmark_tiles, 3, tile_size, tile_size).astype(np.float32)
    bench_msg = np.random.randint(0, 2, (benchmark_tiles, msg_bits)).astype(np.float32)

    # Warmup
    enc_sess.run(None, {"image": bench_img[:1], "message": bench_msg[:1]})
    dec_sess.run(None, {"image": bench_img[:1]})

    t0 = time.perf_counter()
    enc_sess.run(None, {"image": bench_img, "message": bench_msg})
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dec_sess.run(None, {"image": bench_img})
    dec_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "encoder_onnx": str(enc_path),
        "decoder_onnx": str(dec_path),
        "encoder_max_abs_diff": enc_diff,
        "decoder_max_abs_diff": dec_diff,
        "benchmark_tiles": benchmark_tiles,
        "cpu_encode_ms": round(enc_ms, 2),
        "cpu_decode_ms": round(dec_ms, 2),
    }


class ONNXWatermarkEngine:
    """Fast CPU inference engine backed by ONNX Runtime."""

    name = "onnx"

    def __init__(self, encoder_path: str | Path, decoder_path: str | Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.enc_sess = ort.InferenceSession(str(encoder_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(decoder_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def encode_tiles(self, tiles_rgb: np.ndarray, bits96: np.ndarray) -> np.ndarray:
        """Encode [N, H, W, 3] uint8 tiles with 96-bit codeword."""
        n = tiles_rgb.shape[0]
        x = (tiles_rgb.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
        msg = np.broadcast_to(bits96.astype(np.float32).reshape(1, 96), (n, 96)).copy()
        out = self.enc_sess.run(None, {"image": x, "message": msg})[0]
        out_u8 = np.clip(np.round(out.transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8)
        return out_u8

    def decode_tiles(self, tiles_rgb: np.ndarray) -> np.ndarray:
        """Decode [N, H, W, 3] uint8 tiles to [N, 96] logits."""
        x = (tiles_rgb.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
        return self.dec_sess.run(None, {"image": x})[0].astype(np.float32)


class DWTDCTEngine:
    """Classical DWT-DCT inference engine implementing the same tile interface."""

    name = "dwt_dct"

    def __init__(self, tile_size: int = 256, message_bits: int = 96, strength: float = 16.0) -> None:
        self.model = DWTDCTWatermark(tile_size=tile_size, message_bits=message_bits, strength=strength)

    def encode_tiles(self, tiles_rgb: np.ndarray, bits96: np.ndarray) -> np.ndarray:
        return self.model.encode_batch(tiles_rgb, bits96)

    def decode_tiles(self, tiles_rgb: np.ndarray) -> np.ndarray:
        return self.model.decode_batch_logits(tiles_rgb)
