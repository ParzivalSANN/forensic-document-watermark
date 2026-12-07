"""Main PyTorch training loop with progressive distortion curriculum, AMP, and checkpoint resume."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..coding.payload import decode_session_payload
from ..config import ProjectConfig, apply_ablation_preset, load_config, seed_everything
from ..data.synthetic_docs import SyntheticDocBlockDataset
from ..models.losses import WatermarkLoss
from ..models.watermark_net import build_watermark_system
from ..pipeline.metrics import compute_bit_accuracy, compute_psnr, compute_ssim


def compute_curriculum_intensity(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    if epoch < warmup_epochs:
        return 0.1
    if ramp_epochs <= 0:
        return 1.0
    progress = (epoch - warmup_epochs + 1) / float(ramp_epochs)
    return float(min(1.0, max(0.1, 0.1 + 0.9 * progress)))


def _evaluate_val(
    system: torch.nn.Module,
    criterion: WatermarkLoss,
    loader: DataLoader,
    device: torch.device,
    intensity: float,
    use_ecc: bool,
) -> dict[str, float]:
    system.eval()
    losses: list[float] = []
    bit_accs: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []
    word_ok = 0
    word_total = 0

    with torch.no_grad():
        for images, msgs, sids in loader:
            images = images.to(device)
            msgs = msgs.to(device)
            wm, _, logits = system(images, msgs, distortion_intensity=intensity, apply_distortion=True)
            loss, _ = criterion(logits, msgs, wm, images)
            losses.append(float(loss.item()))
            bit_accs.append(compute_bit_accuracy(logits, msgs))
            psnrs.append(compute_psnr(images, wm))
            ssims.append(compute_ssim(images, wm))

            preds = (logits.cpu().numpy() > 0.0).astype(np.uint8)
            for row_bits, sid in zip(preds, sids):
                word_total += 1
                if use_ecc:
                    dec = decode_session_payload(row_bits)
                    if dec.valid and dec.session_id == int(sid):
                        word_ok += 1
                else:
                    # Without ECC, exact 96-bit match required
                    if np.array_equal(row_bits, msgs[word_total % len(msgs)].cpu().numpy().astype(np.uint8)):
                        word_ok += 1

    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_bit_acc": float(np.mean(bit_accs)) if bit_accs else 0.0,
        "val_word_recovery": float(word_ok / max(1, word_total)),
        "val_psnr": float(np.mean(psnrs)) if psnrs else 0.0,
        "val_ssim": float(np.mean(ssims)) if ssims else 0.0,
    }


def run_training(
    cfg: ProjectConfig,
    output_dir: str | Path,
    data_dir: str | Path | None = None,
    on_the_fly: bool = True,
    resume_path: str | Path | None = None,
    device_str: str = "auto",
    pretrained_vgg: bool = True,
) -> dict[str, Any]:
    seed_everything(cfg.seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    use_amp = bool(cfg.training.amp and device.type == "cuda")

    if on_the_fly or data_dir is None:
        n_train = max(8, int(cfg.data.num_pages * cfg.data.blocks_per_page * cfg.data.train_split))
        n_val = max(4, int(cfg.data.num_pages * cfg.data.blocks_per_page * cfg.data.val_split))
        train_ds = SyntheticDocBlockDataset(
            split="train",
            on_the_fly=True,
            length=n_train,
            tile_size=cfg.tile_size,
            off_white_min=cfg.data.off_white_min,
            off_white_max=cfg.data.off_white_max,
            seed=cfg.seed,
            use_ecc=cfg.use_ecc,
        )
        val_ds = SyntheticDocBlockDataset(
            split="val",
            on_the_fly=True,
            length=n_val,
            tile_size=cfg.tile_size,
            off_white_min=cfg.data.off_white_min,
            off_white_max=cfg.data.off_white_max,
            seed=cfg.seed,
            use_ecc=cfg.use_ecc,
        )
    else:
        train_ds = SyntheticDocBlockDataset(root_dir=data_dir, split="train", tile_size=cfg.tile_size, seed=cfg.seed, use_ecc=cfg.use_ecc)
        val_ds = SyntheticDocBlockDataset(root_dir=data_dir, split="val", tile_size=cfg.tile_size, seed=cfg.seed, use_ecc=cfg.use_ecc)

    num_workers = cfg.training.num_workers if (not on_the_fly and device.type == "cuda") else 0
    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True, num_workers=num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)

    system = build_watermark_system(cfg).to(device)
    criterion = WatermarkLoss(
        bce_weight=cfg.loss.bce,
        mse_weight=cfg.loss.mse,
        perceptual_weight=cfg.loss.perceptual,
        bg_mask_weight=cfg.loss.bg_mask,
        w_bg=cfg.loss.w_bg,
        w_edge=cfg.loss.w_edge,
        use_perceptual=cfg.loss.use_perceptual,
        pretrained_vgg=pretrained_vgg,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(system.encoder.parameters()) + list(system.decoder.parameters()),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.training.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_score = -1.0
    history: list[dict[str, Any]] = []

    if resume_path is not None and Path(resume_path).is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        system.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))

    csv_path = out_dir / "metrics.csv"
    write_header = not csv_path.exists() or start_epoch == 0

    for epoch in range(start_epoch, cfg.training.epochs):
        t0 = time.perf_counter()
        intensity = compute_curriculum_intensity(
            epoch,
            cfg.training.curriculum_warmup_epochs,
            cfg.training.curriculum_ramp_epochs,
        )
        system.train()
        train_losses: list[float] = []
        train_accs: list[float] = []

        for images, msgs, _ in train_loader:
            images = images.to(device)
            msgs = msgs.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                wm, _, logits = system(images, msgs, distortion_intensity=intensity, apply_distortion=True)
                loss, _ = criterion(logits, msgs, wm, images)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(system.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(float(loss.detach().item()))
            train_accs.append(compute_bit_accuracy(logits, msgs))

        scheduler.step()
        val_metrics = _evaluate_val(system, criterion, val_loader, device, intensity, cfg.use_ecc)
        elapsed_s = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "intensity": round(intensity, 3),
            "train_loss": round(float(np.mean(train_losses)), 5),
            "train_bit_acc": round(float(np.mean(train_accs)), 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_bit_acc": round(val_metrics["val_bit_acc"], 5),
            "val_word_recovery": round(val_metrics["val_word_recovery"], 5),
            "val_psnr": round(val_metrics["val_psnr"], 3),
            "val_ssim": round(val_metrics["val_ssim"], 5),
            "elapsed_s": round(elapsed_s, 2),
        }
        history.append(row)

        with open(csv_path, "a" if not write_header else "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                write_header = False
            writer.writerow(row)

        # Selection score balances bit accuracy and visual invisibility
        score = val_metrics["val_bit_acc"] + 0.01 * min(45.0, val_metrics["val_psnr"])
        ckpt_payload = {
            "epoch": epoch,
            "model": system.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_score": max(best_score, score),
            "config": cfg.to_dict(),
            "metrics": row,
        }
        torch.save(ckpt_payload, out_dir / "latest.pt")
        if score >= best_score:
            best_score = score
            torch.save(ckpt_payload, out_dir / "best.pt")

        print(
            f"[Epoch {epoch + 1}/{cfg.training.epochs}] int={intensity:.2f} "
            f"train_acc={row['train_bit_acc']:.4f} val_acc={row['val_bit_acc']:.4f} "
            f"word_rec={row['val_word_recovery']:.4f} psnr={row['val_psnr']:.2f}dB "
            f"ssim={row['val_ssim']:.4f} ({elapsed_s:.1f}s)"
        )

    summary = {
        "device": str(device),
        "amp": use_amp,
        "epochs_completed": cfg.training.epochs,
        "best_score": best_score,
        "last_epoch": history[-1] if history else None,
        "history": history,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train forensic document watermarking system")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ablation", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument("--blocks-per-page", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--on-the-fly", action="store_true", default=False)
    parser.add_argument("--output-dir", type=str, default="runs/default")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--no-amp", action="store_true", default=False)
    parser.add_argument("--no-lpips", action="store_true", default=False)
    parser.add_argument("--no-pretrained-vgg", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.ablation:
        cfg = apply_ablation_preset(cfg, args.ablation)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.num_pages is not None:
        cfg.data.num_pages = args.num_pages
    if args.blocks_per_page is not None:
        cfg.data.blocks_per_page = args.blocks_per_page
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.amp:
        cfg.training.amp = True
    if args.no_amp:
        cfg.training.amp = False
    if args.no_lpips:
        cfg.loss.use_perceptual = False
    if args.seed is not None:
        cfg.seed = args.seed

    on_the_fly = args.on_the_fly or (args.data_dir is None)
    run_training(
        cfg=cfg,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        on_the_fly=on_the_fly,
        resume_path=args.resume,
        device_str=args.device,
        pretrained_vgg=not args.no_pretrained_vgg,
    )


if __name__ == "__main__":
    main()
