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
from ..config import ProjectConfig, seed_everything
from ..data.real_captures import (
    RealCaptureTileDataset,
    load_real_capture_manifest,
    validate_device_splits,
)
from ..models.watermark_net import build_watermark_system
from ..pipeline.metrics import compute_bit_accuracy


def run_finetune(
    checkpoint_path: str | Path,
    manifest_csv: str | Path,
    output_dir: str | Path,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    device_str: str = "auto",
) -> dict:
    seed_everything(42)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if device_str == "auto" and torch.cuda.is_available() else (device_str if device_str != "auto" else "cpu"))

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config") or {}
    cfg = ProjectConfig(
        arch=cfg_dict.get("arch", "doc_residual"),
        tile_size=int(cfg_dict.get("tile_size", 256)),
        message_bits=int(cfg_dict.get("message_bits", 96)),
    )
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

    # Evaluate on held-out device(s)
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

    save_payload = {
        "epoch": epochs,
        "model": system.state_dict(),
        "config": cfg.to_dict(),
        "finetune_test_bit_acc": float(np.mean(accs)) if accs else 0.0,
        "finetune_test_word_recovery": float(word_ok / max(1, word_total)),
    }
    torch.save(save_payload, out_dir / "finetuned.pt")
    with open(out_dir / "finetune_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_bit_accuracy": save_payload["finetune_test_bit_acc"],
                "test_word_recovery": save_payload["finetune_test_word_recovery"],
                "test_tiles": word_total,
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
    args = parser.parse_args()

    run_finetune(
        checkpoint_path=args.checkpoint,
        manifest_csv=args.manifest,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
