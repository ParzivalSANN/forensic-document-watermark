"""Configuration management and deterministic seeding utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import random
from typing import Any

import numpy as np
import yaml


@dataclass
class DataConfig:
    off_white_min: int = 242
    off_white_max: int = 250
    num_pages: int = 10000
    blocks_per_page: int = 16
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    multi_domain: bool = True


@dataclass
class ModelConfig:
    max_strength: float = 0.08
    base_channels: int = 24
    hidden_channels: int = 48


@dataclass
class LossConfig:
    bce: float = 1.0
    mse: float = 1.5
    perceptual: float = 0.5
    bg_mask: float = 2.0
    w_bg: float = 3.0
    w_edge: float = 0.5
    use_perceptual: bool = True


@dataclass
class DistortionConfig:
    enable_perspective: bool = True
    enable_blur: bool = True
    enable_color: bool = True
    enable_noise: bool = True
    enable_jpeg: bool = True
    enable_moire: bool = True
    simple_moire: bool = False
    perspective_max_jitter: float = 0.08
    blur_max_sigma: float = 1.4
    jpeg_min_quality: int = 50
    jpeg_max_quality: int = 95
    noise_max_std: float = 0.035
    moire_max_amp: float = 0.06
    enable_annotation: bool = True
    annotation_prob: float = 0.45
    enable_resample: bool = True
    resample_min_scale: float = 0.65
    enable_glare: bool = True
    glare_prob: float = 0.45
    enable_chroma_subsample: bool = False
    chroma_moire_max_amp: float = 0.08


@dataclass
class GANConfig:
    use_gan: bool = False
    adv_weight: float = 0.005
    disc_lr: float = 2.0e-4
    gan_start_epoch: int = 3
    use_srm: bool = True


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 16
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-5
    amp: bool = True
    curriculum_warmup_epochs: int = 3
    curriculum_ramp_epochs: int = 15
    num_workers: int = 2


@dataclass
class ProjectConfig:
    seed: int = 42
    arch: str = "doc_residual"
    tile_size: int = 256
    message_bits: int = 96
    session_bits: int = 24
    crc_bits: int = 16
    bch_t: int = 9
    use_ecc: bool = True
    use_tiling: bool = True
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    distortions: DistortionConfig = field(default_factory=DistortionConfig)
    gan: GANConfig = field(default_factory=GANConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(dc_cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return dc_cls()
    valid_fields = {f.name for f in dc_cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return dc_cls(**filtered)


def config_from_dict(raw: dict[str, Any] | None) -> ProjectConfig:
    """Reconstruct a full ProjectConfig (including nested sections) from a dictionary."""
    raw = raw or {}
    return ProjectConfig(
        seed=int(raw.get("seed", 42)),
        arch=str(raw.get("arch", "doc_residual")),
        tile_size=int(raw.get("tile_size", 256)),
        message_bits=int(raw.get("message_bits", 96)),
        session_bits=int(raw.get("session_bits", 24)),
        crc_bits=int(raw.get("crc_bits", 16)),
        bch_t=int(raw.get("bch_t", 9)),
        use_ecc=bool(raw.get("use_ecc", True)),
        use_tiling=bool(raw.get("use_tiling", True)),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        loss=_merge_dataclass(LossConfig, raw.get("loss")),
        distortions=_merge_dataclass(DistortionConfig, raw.get("distortions")),
        gan=_merge_dataclass(GANConfig, raw.get("gan")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
    )


def load_config(path: str | Path) -> ProjectConfig:
    """Load a ProjectConfig from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return config_from_dict(raw)


def apply_ablation_preset(
    cfg: ProjectConfig,
    ablation_name: str,
    ablations_path: str | Path = "configs/ablations.yaml",
) -> ProjectConfig:
    """Apply a named ablation preset from configs/ablations.yaml onto cfg."""
    with open(ablations_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    presets = raw.get("presets", {})
    if ablation_name not in presets:
        raise KeyError(f"Unknown ablation preset '{ablation_name}'. Available: {list(presets)}")
    p = presets[ablation_name]
    if "arch" in p:
        cfg.arch = str(p["arch"])
    if "enable_moire" in p:
        cfg.distortions.enable_moire = bool(p["enable_moire"])
    if "use_perceptual" in p:
        cfg.loss.use_perceptual = bool(p["use_perceptual"])
    if "bg_mask" in p:
        cfg.loss.bg_mask = float(p["bg_mask"])
    if "use_ecc" in p:
        cfg.use_ecc = bool(p["use_ecc"])
    if "use_tiling" in p:
        cfg.use_tiling = bool(p["use_tiling"])
    if "use_gan" in p:
        cfg.gan.use_gan = bool(p["use_gan"])
    if "use_srm" in p:
        cfg.gan.use_srm = bool(p["use_srm"])
    if "multi_domain" in p:
        cfg.data.multi_domain = bool(p["multi_domain"])
    return cfg


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
