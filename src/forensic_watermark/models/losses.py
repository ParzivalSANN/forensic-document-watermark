"""Perceptual (VGG16) and document background/text-edge masked watermark losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import EdgeActivityExtractor


class PerceptualLoss(nn.Module):
    """Multi-layer VGG16 feature perceptual loss (LPIPS-style) with safe offline fallback."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.enabled = True
        self.slices = nn.ModuleList()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        try:
            from torchvision.models import VGG16_Weights, vgg16

            weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
            vgg = vgg16(weights=weights).features
        except Exception:
            # Offline fallback when ImageNet weights aren't cached locally
            from torchvision.models import vgg16

            vgg = vgg16(weights=None).features

        for param in vgg.parameters():
            param.requires_grad = False

        # relu1_2 (:4), relu2_2 (4:9), relu3_3 (9:16)
        self.slices = nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16]])
        self.eval()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = (pred.float() - self.mean.to(pred.device)) / self.std.to(pred.device)
        y = (target.float() - self.mean.to(target.device)) / self.std.to(target.device)
        loss = torch.zeros((), device=pred.device, dtype=torch.float32)
        for s in self.slices:
            x = s(x)
            y = s(y)
            loss = loss + F.l1_loss(x, y)
        return loss / float(len(self.slices))


class WatermarkLoss(nn.Module):
    """Combined message BCE, image MSE, perceptual VGG, and off-white background mask loss."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        mse_weight: float = 1.5,
        perceptual_weight: float = 0.5,
        bg_mask_weight: float = 2.0,
        w_bg: float = 3.0,
        w_edge: float = 0.5,
        use_perceptual: bool = True,
        pretrained_vgg: bool = True,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.mse_weight = mse_weight
        self.perceptual_weight = perceptual_weight
        self.bg_mask_weight = bg_mask_weight
        self.w_bg = w_bg
        self.w_edge = w_edge
        self.use_perceptual = use_perceptual

        self.bce = nn.BCEWithLogitsLoss()
        self.edge_extractor = EdgeActivityExtractor()
        self.perceptual = PerceptualLoss(pretrained=pretrained_vgg) if use_perceptual else None

    def forward(
        self,
        logits: torch.Tensor,
        target_bits: torch.Tensor,
        watermarked_img: torch.Tensor,
        original_img: torch.Tensor,
        image_loss_scale: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        msg_loss = self.bce(logits.float(), target_bits.float())
        mse_loss = F.mse_loss(watermarked_img.float(), original_img.float())

        # Direct watermark energy away from flat off-white regions onto letter/table edges
        edge_map = self.edge_extractor(original_img.detach())
        spatial_weight = self.w_bg * (1.0 - edge_map) + self.w_edge * edge_map
        diff_sq = (watermarked_img.float() - original_img.float()) ** 2
        bg_mask_loss = (spatial_weight.float() * diff_sq).mean()

        if self.use_perceptual and self.perceptual is not None and self.perceptual_weight > 0:
            perc_loss = self.perceptual(watermarked_img, original_img)
        else:
            perc_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

        img_term = (
            self.mse_weight * mse_loss
            + self.bg_mask_weight * bg_mask_loss
            + self.perceptual_weight * perc_loss
        )
        total = self.bce_weight * msg_loss + float(image_loss_scale) * img_term
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_bce": float(msg_loss.detach().item()),
            "loss_mse": float(mse_loss.detach().item()),
            "loss_bg_mask": float(bg_mask_loss.detach().item()),
            "loss_perceptual": float(perc_loss.detach().item()),
        }
        return total, metrics
