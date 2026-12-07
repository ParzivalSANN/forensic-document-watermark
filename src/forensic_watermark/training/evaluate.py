"""Evaluation harness: invisibility-robustness curves, 50% crop recovery, and 1000+ unwatermarked FPR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..coding.payload import decode_session_payload, encode_session_payload
from ..config import ProjectConfig, seed_everything
from ..data.synthetic_docs import SyntheticDocumentGenerator
from ..models.baselines.dwt_dct import DWTDCTWatermark
from ..models.distortions import ScreenCameraDistortionLayer
from ..models.watermark_net import build_watermark_system
from ..pipeline.metrics import compute_bit_accuracy, compute_psnr, compute_ssim
from ..pipeline.tiling import decode_tiled_page, embed_tiled_page


def evaluate_false_positive_rate(
    block_decoder_fn,
    num_images: int = 1000,
    tile_size: int = 256,
    seed: int = 1234,
) -> dict[str, float]:
    """Measure empirical false-positive rate on unwatermarked document blocks (H2 target: 0 / 1000+)."""
    gen = SyntheticDocumentGenerator()
    rng = random.Random(seed)
    blocks: list[np.ndarray] = []

    pages_needed = max(1, (num_images + 15) // 16)
    for p in range(pages_needed):
        page = gen.generate_page(seed=seed + p)
        extracted = gen.extract_blocks(page, tile_size=tile_size, max_blocks=16, rng=rng)
        for blk in extracted:
            if len(blocks) < num_images:
                blocks.append(np.asarray(blk, dtype=np.uint8))

    arr = np.stack(blocks, axis=0)
    logits = block_decoder_fn(arr)
    false_positives = 0
    for row in logits:
        res = decode_session_payload((row > 0.0).astype(np.uint8))
        if res.valid:
            false_positives += 1

    return {
        "clean_images_tested": int(len(blocks)),
        "false_positives": int(false_positives),
        "empirical_fpr": float(false_positives / max(1, len(blocks))),
        "theoretical_crc16_pfa": float(2.0 ** (-16)),
    }


def evaluate_crop_recovery(
    block_encoder_fn,
    block_decoder_fn,
    num_pages: int = 20,
    crop_fraction: float = 0.5,
    enable_phase_search: bool = True,
    seed: int = 999,
) -> dict[str, float]:
    """Measure full session recovery rate when 50% of the page is cropped away (H2 target >= 85%)."""
    gen = SyntheticDocumentGenerator()
    recovered = 0
    for i in range(num_pages):
        page_rgb = np.asarray(gen.generate_page(seed=seed + i), dtype=np.uint8)
        sid = 10000 + i * 73
        wm_page, _ = embed_tiled_page(page_rgb, sid, block_encoder_fn)

        h, w = wm_page.shape[:2]
        # Crop to ~50% area (with half-stride offset so phase search recovers grid alignment)
        ch = int(h * np.sqrt(crop_fraction))
        cw = int(w * np.sqrt(crop_fraction))
        oy = 128 if (h - ch) >= 128 else 0
        ox = 128 if (w - cw) >= 128 else 0
        cropped = wm_page[oy : oy + ch, ox : ox + cw]

        res = decode_tiled_page(cropped, block_decoder_fn, enable_phase_search=enable_phase_search)
        if res.crc_valid and res.session_id == sid:
            recovered += 1

    return {
        "pages_tested": num_pages,
        "crop_fraction": crop_fraction,
        "phase_search": enable_phase_search,
        "recovered_count": recovered,
        "recovery_rate": float(recovered / max(1, num_pages)),
    }


def evaluate_robustness_curve(
    checkpoint_path: str | Path | None,
    output_dir: str | Path,
    num_blocks: int = 64,
    fpr_images: int = 1000,
    device_str: str = "auto",
) -> dict:
    seed_everything(42)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if device_str == "auto" and torch.cuda.is_available() else (device_str if device_str != "auto" else "cpu"))

    gen = SyntheticDocumentGenerator()
    rng = random.Random(42)
    clean_blocks: list[np.ndarray] = []
    for p in range(max(1, (num_blocks + 7) // 8)):
        page = gen.generate_page(seed=5000 + p)
        for b in gen.extract_blocks(page, tile_size=256, max_blocks=8, rng=rng):
            if len(clean_blocks) < num_blocks:
                clean_blocks.append(np.asarray(b, dtype=np.uint8))
    clean_u8 = np.stack(clean_blocks, axis=0)
    clean_t = torch.from_numpy(clean_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)

    sids = [1000 + i for i in range(len(clean_blocks))]
    msgs_np = np.stack([encode_session_payload(s) for s in sids], axis=0)
    msgs_t = torch.from_numpy(msgs_np.astype(np.float32)).to(device)

    distortion = ScreenCameraDistortionLayer().to(device)
    intensities = [0.0, 0.25, 0.5, 0.75, 1.0]

    results: dict[str, dict] = {}

    # 1. Classical DWT-DCT baseline
    dwt = DWTDCTWatermark()
    dwt_wm_u8 = np.stack([dwt.encode_tile(clean_u8[i], msgs_np[i]) for i in range(len(clean_u8))], axis=0)
    dwt_wm_t = torch.from_numpy(dwt_wm_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
    dwt_curve = []
    for inten in intensities:
        with torch.no_grad():
            dist_t = distortion(dwt_wm_t, intensity=inten) if inten > 0 else dwt_wm_t
        dist_u8 = np.clip(np.round(dist_t.cpu().numpy().transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8)
        logits = dwt.decode_batch_logits(dist_u8)
        acc = compute_bit_accuracy(logits, msgs_np)
        dwt_curve.append({"intensity": inten, "bit_accuracy": round(acc, 4)})

    results["dwt_dct"] = {
        "psnr_db": round(compute_psnr(clean_u8, dwt_wm_u8), 3),
        "ssim": round(compute_ssim(clean_u8, dwt_wm_u8), 5),
        "curve": dwt_curve,
        "crop_50pct": evaluate_crop_recovery(dwt.encode_batch, dwt.decode_batch_logits, num_pages=10),
        "fpr_test": evaluate_false_positive_rate(dwt.decode_batch_logits, num_images=fpr_images),
    }

    # 2. Neural checkpoint if provided
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        cfg_dict = ckpt.get("config") or {}
        cfg = ProjectConfig(
            arch=cfg_dict.get("arch", "doc_residual"),
            tile_size=int(cfg_dict.get("tile_size", 256)),
            message_bits=int(cfg_dict.get("message_bits", 96)),
        )
        system = build_watermark_system(cfg).to(device)
        system.load_state_dict(ckpt["model"])
        system.eval()

        with torch.no_grad():
            wm_t = system.encoder(clean_t, msgs_t)
            nn_curve = []
            for inten in intensities:
                dist_t = system.distortion(wm_t, intensity=inten) if inten > 0 else wm_t
                logits = system.decoder(dist_t)
                acc = compute_bit_accuracy(logits, msgs_t)
                nn_curve.append({"intensity": inten, "bit_accuracy": round(acc, 4)})

        def _nn_enc(tiles_u8: np.ndarray, bits96: np.ndarray) -> np.ndarray:
            xt = torch.from_numpy(tiles_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
            mt = torch.from_numpy(bits96.astype(np.float32)).unsqueeze(0).expand(xt.shape[0], -1).to(device)
            with torch.no_grad():
                out = system.encoder(xt, mt).cpu().numpy().transpose(0, 2, 3, 1)
            return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)

        def _nn_dec(tiles_u8: np.ndarray) -> np.ndarray:
            xt = torch.from_numpy(tiles_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
            with torch.no_grad():
                return system.decoder(xt).cpu().numpy()

        results[cfg.arch] = {
            "psnr_db": round(compute_psnr(clean_t, wm_t), 3),
            "ssim": round(compute_ssim(clean_t, wm_t), 5),
            "curve": nn_curve,
            "crop_50pct": evaluate_crop_recovery(_nn_enc, _nn_dec, num_pages=10),
            "fpr_test": evaluate_false_positive_rate(_nn_dec, num_images=fpr_images),
        }

    # Plot invisibility-robustness curve
    plt.figure(figsize=(7, 4.5))
    for name, info in results.items():
        xs = [p["intensity"] for p in info["curve"]]
        ys = [p["bit_accuracy"] * 100.0 for p in info["curve"]]
        plt.plot(xs, ys, marker="o", linewidth=2, label=f"{name} (PSNR={info['psnr_db']:.1f} dB)")
    plt.axhline(95.0, linestyle="--", color="gray", linewidth=1, label="H1 Target (95%)")
    plt.xlabel("Screen-Camera Distortion Intensity")
    plt.ylabel("Bit Accuracy (%)")
    plt.title("Robustness vs. Distortion Intensity")
    plt.ylim(45, 102)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "invisibility_robustness.png", dpi=150)
    plt.close()

    with open(out_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate watermarking robustness, crop recovery, and FPR")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="runs/eval")
    parser.add_argument("--num-blocks", type=int, default=64)
    parser.add_argument("--fpr-images", type=int, default=1000)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    res = evaluate_robustness_curve(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        num_blocks=args.num_blocks,
        fpr_images=args.fpr_images,
        device_str=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
