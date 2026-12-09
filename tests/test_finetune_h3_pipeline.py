"""Tests for H3 decoder fine-tuning, full-page recovery, ONNX export, ablations consistency, and curriculum checkpointing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from forensic_watermark.coding.payload import encode_session_payload
from forensic_watermark.config import ProjectConfig, load_config
from forensic_watermark.data.real_captures import load_real_capture_manifest, validate_device_splits
from forensic_watermark.data.synthetic_docs import SyntheticDocumentGenerator
from forensic_watermark.models.watermark_net import build_watermark_system
from forensic_watermark.pipeline.onnx_runtime import ONNXWatermarkEngine
from forensic_watermark.pipeline.tiling import embed_tiled_page
from forensic_watermark.training.finetune import run_finetune
from forensic_watermark.training.train import run_training


def test_ablations_yaml_preserves_bg_mask_consistency() -> None:
    import yaml

    raw = yaml.safe_load(Path("configs/ablations.yaml").read_text(encoding="utf-8"))
    presets = raw["presets"]
    for name in ("full", "no_moire", "no_lpips", "no_ecc", "no_tiling", "with_gan_srm"):
        assert float(presets[name]["bg_mask"]) == pytest.approx(40.0), f"{name} bg_mask mismatch"
    for name in ("no_bg_mask", "hidden_baseline"):
        assert float(presets[name]["bg_mask"]) == pytest.approx(0.0), f"{name} bg_mask mismatch"


def test_train_saves_best_intensity_tier_key(tmp_path: Path) -> None:
    cfg = ProjectConfig()
    cfg.data.num_pages = 2
    cfg.data.blocks_per_page = 8
    cfg.training.epochs = 2
    cfg.training.batch_size = 4
    cfg.training.amp = False
    cfg.loss.use_perceptual = False
    out_dir = tmp_path / "train_smoke"

    run_training(cfg, output_dir=out_dir, on_the_fly=True, device_str="cpu", pretrained_vgg=False)
    best_ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    latest_ckpt = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert "best_intensity" in best_ckpt
    assert "best_intensity" in latest_ckpt
    assert float(latest_ckpt["best_intensity"]) >= 0.0


def test_finetune_preserves_max_strength_computes_page_recovery_and_exports_onnx(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.model.max_strength == pytest.approx(0.04)

    system = build_watermark_system(cfg).eval()
    ckpt_path = tmp_path / "base.pt"
    torch.save({"epoch": 0, "model": system.state_dict(), "config": cfg.to_dict()}, ckpt_path)

    def _pt_encode(tiles_u8: np.ndarray, bits96: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(tiles_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        mt = torch.from_numpy(bits96.astype(np.float32)).unsqueeze(0).expand(xt.shape[0], -1)
        with torch.no_grad():
            out = system.encoder(xt, mt).numpy().transpose(0, 2, 3, 1)
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)

    gen = SyntheticDocumentGenerator()
    cap_dir = tmp_path / "captures"
    cap_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, (device_id, split, sid) in enumerate([("phone_A", "train", 11111), ("phone_B", "test", 22222)]):
        page = np.asarray(gen.generate_page(seed=300 + idx, split="test"), dtype=np.uint8)
        wm_page, _ = embed_tiled_page(page, sid, _pt_encode)
        img_file = cap_dir / f"cap_{idx}.png"
        Image.fromarray(wm_page).save(img_file)
        rows.append(
            {
                "image_path": f"captures/{img_file.name}",
                "session_id": sid,
                "device_id": device_id,
                "screen_id": "screen_1",
                "distance_cm": 45,
                "angle_deg": 10,
                "messaging_app": "none",
                "split": split,
                "corners_json": "",
            }
        )

    manifest_path = tmp_path / "manifest.csv"
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    out_dir = tmp_path / "h3_out"
    onnx_dir = out_dir / "onnx"
    summary = run_finetune(
        checkpoint_path=ckpt_path,
        manifest_csv=manifest_path,
        output_dir=out_dir,
        epochs=1,
        batch_size=8,
        lr=1e-4,
        device_str="cpu",
        export_onnx_dir=onnx_dir,
    )

    assert summary["config"]["model"]["max_strength"] == pytest.approx(0.04)
    assert summary["finetune_test_pages_total"] == 1
    assert 0.0 <= summary["finetune_test_page_recovery"] <= 1.0
    assert (onnx_dir / "encoder.onnx").is_file()
    assert (onnx_dir / "decoder.onnx").is_file()

    # ONNX roundtrip succeeds with exported fine-tuned weights
    eng = ONNXWatermarkEngine(onnx_dir / "encoder.onnx", onnx_dir / "decoder.onnx")
    dummy_tiles = np.full((2, 256, 256, 3), 246, dtype=np.uint8)
    logits = eng.decode_tiles(eng.encode_tiles(dummy_tiles, encode_session_payload(22222)))
    assert logits.shape == (2, 96)

    json_summary = json.loads((out_dir / "finetune_summary.json").read_text(encoding="utf-8"))
    assert json_summary["test_pages_total"] == 1
    assert json_summary["onnx_export"] is not None

    # Device overlap check raises cleanly
    records = load_real_capture_manifest(manifest_path)
    records[1].device_id = "phone_A"
    with pytest.raises(ValueError, match="Device leakage"):
        validate_device_splits(records)
