"""Unified end-to-end WatermarkSystem and configuration factory."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ProjectConfig
from .baselines.hidden import HiDDeNDecoder, HiDDeNEncoder
from .decoder import DocumentWatermarkDecoder, DocumentWatermarkDecoderV2
from .distortions import ScreenCameraDistortionLayer
from .encoder import DocumentWatermarkEncoder, DocumentWatermarkEncoderV2, UNetWatermarkEncoder


class WatermarkSystem(nn.Module):
    """Combines Encoder, ScreenCameraDistortionLayer, and Decoder."""

    def __init__(
        self,
        encoder: nn.Module,
        distortion: ScreenCameraDistortionLayer,
        decoder: nn.Module,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.distortion = distortion
        self.decoder = decoder

    def forward(
        self,
        image: torch.Tensor,
        message: torch.Tensor,
        distortion_intensity: float | None = None,
        apply_distortion: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        watermarked = self.encoder(image, message)
        distorted = self.distortion(watermarked, intensity=distortion_intensity) if apply_distortion else watermarked
        logits = self.decoder(distorted)
        return watermarked, distorted, logits


def build_watermark_system(cfg: ProjectConfig) -> WatermarkSystem:
    """Instantiate WatermarkSystem from ProjectConfig (doc_residual, unet, or hidden)."""
    arch = cfg.arch.lower()
    if arch == "doc_residual":
        encoder: nn.Module = DocumentWatermarkEncoder(
            message_bits=cfg.message_bits,
            base_channels=cfg.model.base_channels,
            hidden_channels=cfg.model.hidden_channels,
            max_strength=cfg.model.max_strength,
        )
        decoder: nn.Module = DocumentWatermarkDecoder(
            message_bits=cfg.message_bits,
            base_channels=cfg.model.base_channels,
        )
    elif arch == "doc_residual_v2":
        encoder = DocumentWatermarkEncoderV2(
            message_bits=cfg.message_bits,
            base_channels=cfg.model.base_channels,
            hidden_channels=cfg.model.hidden_channels,
            max_strength=cfg.model.max_strength,
        )
        decoder = DocumentWatermarkDecoderV2(
            message_bits=cfg.message_bits,
            base_channels=cfg.model.base_channels,
        )
    elif arch == "unet":
        encoder = UNetWatermarkEncoder(
            message_bits=cfg.message_bits,
            base_channels=cfg.model.base_channels,
            max_strength=cfg.model.max_strength,
        )
        decoder = DocumentWatermarkDecoder(
            message_bits=cfg.message_bits,
            base_channels=cfg.model.base_channels,
        )
    elif arch == "hidden":
        encoder = HiDDeNEncoder(
            message_bits=cfg.message_bits,
            hidden_channels=cfg.model.hidden_channels,
            max_strength=cfg.model.max_strength,
        )
        decoder = HiDDeNDecoder(
            message_bits=cfg.message_bits,
            hidden_channels=cfg.model.hidden_channels,
        )
    else:
        raise ValueError(f"Unsupported architecture '{cfg.arch}'. Choose doc_residual, doc_residual_v2, unet, or hidden.")

    dcfg = cfg.distortions
    distortion = ScreenCameraDistortionLayer(
        enable_perspective=dcfg.enable_perspective,
        enable_blur=dcfg.enable_blur,
        enable_color=dcfg.enable_color,
        enable_noise=dcfg.enable_noise,
        enable_jpeg=dcfg.enable_jpeg,
        enable_moire=dcfg.enable_moire,
        simple_moire=dcfg.simple_moire,
        perspective_max_jitter=dcfg.perspective_max_jitter,
        blur_max_sigma=dcfg.blur_max_sigma,
        jpeg_min_quality=dcfg.jpeg_min_quality,
        jpeg_max_quality=dcfg.jpeg_max_quality,
        noise_max_std=dcfg.noise_max_std,
        moire_max_amp=dcfg.moire_max_amp,
        enable_annotation=dcfg.enable_annotation,
        annotation_prob=dcfg.annotation_prob,
        enable_resample=dcfg.enable_resample,
        resample_min_scale=dcfg.resample_min_scale,
        enable_glare=dcfg.enable_glare,
        glare_prob=dcfg.glare_prob,
        enable_chroma_subsample=dcfg.enable_chroma_subsample,
        chroma_moire_max_amp=dcfg.chroma_moire_max_amp,
    )
    return WatermarkSystem(encoder=encoder, distortion=distortion, decoder=decoder)
