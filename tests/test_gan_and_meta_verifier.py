"""Tests for zero-leakage split pools, SRM-PatchGAN discriminator, and 7-model meta-verifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from forensic_watermark.config import ProjectConfig
from forensic_watermark.data.synthetic_docs import _SPLIT_POOLS, SyntheticDocumentGenerator
from forensic_watermark.forensics import (
    FEATURE_NAMES,
    extract_forensic_features,
    run_meta_classifier_benchmark,
)
from forensic_watermark.models import PatchGANDiscriminator, SRMHighPassFilter
from forensic_watermark.pipeline.onnx_runtime import DWTDCTEngine
from forensic_watermark.training.train import run_training


def test_disjoint_content_pools_have_zero_overlap() -> None:
    for key in ("institutions", "classifications", "topics", "paragraphs", "table_rows"):
        tr = set(_SPLIT_POOLS["train"][key])
        va = set(_SPLIT_POOLS["val"][key])
        te = set(_SPLIT_POOLS["test"][key])
        assert tr.isdisjoint(va), f"Overlap between train and val in {key}"
        assert tr.isdisjoint(te), f"Overlap between train and test in {key}"
        assert va.isdisjoint(te), f"Overlap between val and test in {key}"

    gen = SyntheticDocumentGenerator()
    p_tr = gen.generate_page(seed=1, split="train")
    p_te = gen.generate_page(seed=1, split="test")
    assert p_tr.size == (1024, 1536)
    assert p_te.size == (1024, 1536)


def test_srm_patchgan_forward_and_1epoch_gan_smoke(tmp_path: Path) -> None:
    srm = SRMHighPassFilter()
    disc = PatchGANDiscriminator(use_srm=True, base_channels=16)
    x = torch.rand(2, 3, 256, 256, requires_grad=True)

    res = srm(x)
    assert res.shape == (2, 9, 256, 256)
    out = disc(x)
    assert out.ndim == 4 and out.shape[0] == 2 and out.shape[1] == 1
    out.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    cfg = ProjectConfig()
    cfg.loss.use_perceptual = False
    cfg.gan.use_gan = True
    cfg.gan.use_srm = True
    cfg.gan.gan_start_epoch = 0
    cfg.training.epochs = 1
    cfg.training.batch_size = 4
    cfg.training.amp = False
    cfg.data.num_pages = 4
    cfg.data.blocks_per_page = 2

    summary = run_training(
        cfg=cfg,
        output_dir=tmp_path / "gan_smoke",
        on_the_fly=True,
        device_str="cpu",
        pretrained_vgg=False,
    )
    assert summary["epochs_completed"] == 1
    assert (tmp_path / "gan_smoke" / "latest.pt").is_file()


def test_forensic_meta_verifier_7_models_benchmark(tmp_path: Path) -> None:
    engine = DWTDCTEngine(strength=18.0)
    tiles = np.full((4, 256, 256, 3), 246, dtype=np.uint8)
    logits = np.random.default_rng(42).normal(size=(4, 96)).astype(np.float32)
    feats = extract_forensic_features(tiles, logits)
    assert len(feats) == len(FEATURE_NAMES) == 20
    assert all(np.isfinite(v) for v in feats.values())

    summary = run_meta_classifier_benchmark(
        engine=engine,
        output_dir=tmp_path / "meta_out",
        num_train_pages=4,
        num_test_pages=3,
        seed=42,
    )
    expected_models = {
        "KNN",
        "RandomForest",
        "ExtraTrees",
        "HistGradientBoosting",
        "SVM_RBF",
        "LogisticRegression",
        "MLP",
    }
    assert set(summary["models"].keys()) == expected_models
    for m in summary["models"].values():
        for k in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "f1_macro",
            "roc_auc",
            "pr_auc",
            "slice_f1_min",
            "slice_f1_avg",
            "slice_f1_max",
            "ci95_low",
            "ci95_high",
        ):
            assert k in m and np.isfinite(m[k])

    assert (tmp_path / "meta_out" / "meta_benchmark_results.json").is_file()
    assert (tmp_path / "meta_out" / "best_meta_verifier.pkl").is_file()
    assert (tmp_path / "meta_out" / "meta_model_comparison.png").is_file()
    assert (tmp_path / "meta_out" / "meta_confusion_matrices.png").is_file()
    assert (tmp_path / "meta_out" / "meta_feature_importance.png").is_file()
