"""Gradient flow and forward-pass tests for all architectures and distortion sub-layers."""

from __future__ import annotations

import pytest
import torch

from forensic_watermark.config import ProjectConfig
from forensic_watermark.models import (
    DocumentWatermarkDecoder,
    DocumentWatermarkEncoder,
    ScreenCameraDistortionLayer,
    UNetWatermarkEncoder,
    WatermarkLoss,
    build_watermark_system,
)
from forensic_watermark.models.baselines import HiDDeNWatermarkNet


@pytest.mark.parametrize("arch", ["doc_residual", "unet", "hidden"])
def test_system_forward_and_gradients(arch: str) -> None:
    cfg = ProjectConfig(arch=arch)
    cfg.loss.use_perceptual = False
    system = build_watermark_system(cfg)
    criterion = WatermarkLoss(use_perceptual=False)

    img = torch.rand(2, 3, 256, 256)
    msg = torch.randint(0, 2, (2, 96)).float()

    wm, dist, logits = system(img, msg, distortion_intensity=0.8, apply_distortion=True)
    assert wm.shape == (2, 3, 256, 256)
    assert dist.shape == (2, 3, 256, 256)
    assert logits.shape == (2, 96)
    assert torch.isfinite(wm).all()
    assert torch.isfinite(dist).all()
    assert torch.isfinite(logits).all()

    loss, metrics = criterion(logits, msg, wm, img)
    assert torch.isfinite(loss)
    assert metrics["loss_total"] > 0.0
    loss.backward()

    enc_grads = [p.grad for p in system.encoder.parameters() if p.requires_grad]
    dec_grads = [p.grad for p in system.decoder.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in enc_grads)
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in dec_grads)


@pytest.mark.parametrize(
    "flag",
    [
        "enable_perspective",
        "enable_blur",
        "enable_color",
        "enable_noise",
        "enable_jpeg",
        "enable_moire",
    ],
)
def test_each_distortion_sublayer_preserves_finite_gradients(flag: str) -> None:
    kwargs = {
        "enable_perspective": False,
        "enable_blur": False,
        "enable_color": False,
        "enable_noise": False,
        "enable_jpeg": False,
        "enable_moire": False,
    }
    kwargs[flag] = True
    layer = ScreenCameraDistortionLayer(**kwargs)

    x = torch.rand(2, 3, 256, 256, requires_grad=True)
    out = layer(x, intensity=1.0)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0

    out.mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_encoder_decoder_individual_shapes() -> None:
    x = torch.rand(2, 3, 256, 256)
    m = torch.randint(0, 2, (2, 96)).float()

    enc = DocumentWatermarkEncoder()
    uenc = UNetWatermarkEncoder()
    dec = DocumentWatermarkDecoder()
    hidden = HiDDeNWatermarkNet()

    assert enc(x, m).shape == (2, 3, 256, 256)
    assert uenc(x, m).shape == (2, 3, 256, 256)
    assert dec(x).shape == (2, 96)
    assert hidden.decoder(hidden.encoder(x, m)).shape == (2, 96)
