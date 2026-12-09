"""Decoder fine-tuning on real screen-camera captures with strict device-disjoint splits (H3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..coding.payload import decode_session_payload
from ..config import config_from_dict, seed_everything
from ..data.real_captures import (
    RealCaptureTileDataset,
    load_real_capture_manifest,
    load_rectified_capture_rgb,
    validate_device_splits,
)
from ..models.watermark_net import build_watermark_system
from ..pipeline.metrics import compute_bit_accuracy
from ..pipeline.onnx_runtime import export_to_onnx
from ..pipeline.tiling import decode_tiled_page


def run_finetune(
    checkpoint_path: str | Path,
    manifest_csv: str | Path,
    output_dir: str | Path,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    device_str: str = "auto",
    export_onnx_dir: str | Path | None = None,
) -> dict:
    seed_everything(42)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if device_str == "auto" and torch.cuda.is_available() else (device_str if device_str != "auto" else "cpu"))

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = config_from_dict(ckpt.get("config") or {})
    system = build_watermark_system(cfg).to(device)
    system.load_state_dict(ckpt["model"])

    # Freeze encoder; fine-tune decoder only on real camera captures
    for p in system.encoder.parameters():
        p.requires_grad = False

    records = load_real_capture_manifest(manifest_csv)
    validate_device_splits(records)

    train_ds = RealCaptureTileDataset(records, split="train", tile_size=cfg.tile_size)
    test_ds = RealCaptureTileDataset(records, split="test", tile_size=cfg.tile_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(system.decoder.parameters(), lr=lr, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        system.decoder.train()
        losses = []
        for imgs, msgs, _ in train_loader:
            imgs, msgs = imgs.to(device), msgs.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = system.decoder(imgs)
            loss = bce(logits, msgs)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        print(f"[Finetune Epoch {epoch + 1}/{epochs}] loss={np.mean(losses):.4f}")

    # Evaluate tile-level and full-page recovery on held-out device(s)
    system.decoder.eval()
    accs = []
    word_ok = 0
    word_total = 0
    with torch.no_grad():
        for imgs, msgs, sids in test_loader:
            imgs, msgs = imgs.to(device), msgs.to(device)
            logits = system.decoder(imgs)
            accs.append(compute_bit_accuracy(logits, msgs))
            preds = (logits.cpu().numpy() > 0.0).astype(np.uint8)
            for row_bits, sid in zip(preds, sids):
                word_total += 1
                dec = decode_session_payload(row_bits)
                if dec.valid and dec.session_id == int(sid):
                    word_ok += 1

    def _decode_tiles(tiles_u8: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, tiles_u8.shape[0], 32):
                xt = torch.from_numpy(tiles_u8[i : i + 32].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
                outs.append(system.decoder(xt).cpu().numpy())
        return np.concatenate(outs, axis=0)

    test_records = [r for r in records if r.split == "test"]
    pages_recovered = 0
    for rec in test_records:
        rect_rgb = load_rectified_capture_rgb(rec.image_path, corners=rec.corners)
        page_res = decode_tiled_page(
            rect_rgb,
            _decode_tiles,
            tile_size=cfg.tile_size,
            enable_phase_search=True,
            occlusion_aware=True,
        )
        if page_res.crc_valid and page_res.session_id == rec.session_id:
            pages_recovered += 1
    page_recovery_rate = float(pages_recovered / max(1, len(test_records)))

    save_payload = {
        "epoch": epochs,
        "model": system.state_dict(),
        "config": cfg.to_dict(),
        "finetune_test_bit_acc": float(np.mean(accs)) if accs else 0.0,
        "finetune_test_word_recovery": float(word_ok / max(1, word_total)),
        "finetune_test_page_recovery": page_recovery_rate,
        "finetune_test_pages_recovered": int(pages_recovered),
        "finetune_test_pages_total": int(len(test_records)),
    }
    ckpt_out = out_dir / "finetuned.pt"
    torch.save(save_payload, ckpt_out)

    onnx_export_info = None
    if export_onnx_dir is not None:
        onnx_export_info = export_to_onnx(ckpt_out, export_onnx_dir)
        save_payload["onnx_export"] = onnx_export_info

    with open(out_dir / "finetune_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_bit_accuracy": save_payload["finetune_test_bit_acc"],
                "test_word_recovery": save_payload["finetune_test_word_recovery"],
                "test_tiles": word_total,
                "test_page_recovery": page_recovery_rate,
                "test_pages_recovered": int(pages_recovered),
                "test_pages_total": int(len(test_records)),
                "onnx_export": onnx_export_info,
            },
            f,
            indent=2,
        )
    return save_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune watermark decoder on real screen-camera captures")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="runs/finetune")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--export-onnx-dir", type=str, default=None)
    args = parser.parse_args()

    run_finetune(
        checkpoint_path=args.checkpoint,
        manifest_csv=args.manifest,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
        export_onnx_dir=args.export_onnx_dir,
    )


if __name__ == "__main__":
    main()
