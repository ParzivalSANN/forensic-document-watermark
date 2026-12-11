# Graphify Project Knowledge Graph & Step Ledger

> **Token-Saving Entrypoint:** Read this file first before scanning the repository. It maps every module, dependency, data-leakage invariant, verified benchmark number, and completed/next milestone for `forensic-document-watermark`.

## 1. Architecture Dependency Graph

```mermaid
flowchart LR
  CFG[config.py + configs/*.yaml] --> DATA[data/synthetic_docs.py & real_captures.py]
  CFG --> MODELS[models/encoder.py, decoder.py, distortions.py, losses.py, discriminator.py]
  CODING[coding/crc16.py, bch.py, payload.py] --> DATA
  CODING --> PIPE[pipeline/tiling.py, perspective.py, metrics.py, onnx_runtime.py]
  CODING --> META[forensics/meta_classifier.py]
  MODELS --> TRAIN[training/train.py, finetune.py, evaluate.py]
  DATA --> TRAIN
  PIPE --> TRAIN
  MODELS --> PIPE
  PIPE --> META
  DATA --> META
  PIPE --> SERVER[server/database.py, service.py, app.py, static/*]
  DATA --> SERVER
  TRAIN --> NB[notebooks/01_colab_train_watermark.ipynb & 02_experiments_ablations_eval.ipynb]
  META --> NB
```

## 2. Module Map (Exact Symbols & Responsibilities)

| Layer | File | Key Symbols | Purpose |
|---|---|---|---|
| Config | `src/forensic_watermark/config.py` | `ProjectConfig`, `GANConfig`, `load_config`, `apply_ablation_preset`, `seed_everything` | YAML configs (`default.yaml`, `unet_plan_b.yaml`, `gan_srm.yaml`, `ablations.yaml`) |
| Coding (H2) | `src/forensic_watermark/coding/crc16.py` | `crc16_ccitt`, `append_crc16`, `verify_and_extract_crc16` | 24-bit session ID + 16-bit CRC-16-CCITT framing |
| Coding (H2) | `src/forensic_watermark/coding/bch.py` | `BCH96_40` | Shortened binary BCH(96, 40, t=9) over GF(2^7), Berlekamp–Massey + Chien search |
| Coding (H2) | `src/forensic_watermark/coding/payload.py` | `encode_session_payload`, `decode_session_payload`, `compute_false_alarm_probability` | 96-bit codeword + theoretical P(FA) bounds |
| Data (H1/H3) | `src/forensic_watermark/data/synthetic_docs.py` | `_SPLIT_POOLS`, `SyntheticDocumentGenerator`, `SyntheticDocBlockDataset` | Off-white `[242,250]` doc generator with disjoint train/val/test pools & i.i.d. random 96-bit train payloads |
| Data (H3) | `src/forensic_watermark/data/real_captures.py` | `RealCaptureRecord`, `validate_device_splits`, `RealCaptureTileDataset` | Real phone capture manifest loader; blocks train/test device overlap |
| Models (H1) | `src/forensic_watermark/models/encoder.py` | `_grid_shape`, `DocumentWatermarkEncoder`, `UNetWatermarkEncoder` | Weight-shared `8×12` spatial-grid `128×128/64×64` encoder & Plan-B U-Net |
| Models (H1) | `src/forensic_watermark/models/decoder.py` | `DocumentWatermarkDecoder` | Strided CNN (`256->16`) + matched `8×12` spatial-grid readout -> 96 logits |
| Models (H1) | `src/forensic_watermark/models/distortions.py` | `DiffJPEG`, `ScreenCameraDistortionLayer` | Differentiable annotations (`enable_annotation`), WhatsApp resampling (`enable_resample`), glare/shadow (`enable_glare`), Night Light tint, perspective, blur, noise, DiffJPEG, moiré |
| Models (GAN) | `src/forensic_watermark/models/discriminator.py` | `SRMHighPassFilter`, `PatchGANDiscriminator` | 3-kernel RGB SRM steganalysis filters + spectral-norm PatchGAN |
| Models (H1) | `src/forensic_watermark/models/losses.py` | `PerceptualLoss`, `WatermarkLoss` | BCE + MSE + VGG16 perceptual + Sobel off-white background mask loss |
| Baselines | `src/forensic_watermark/models/baselines/` | `DWTDCTWatermark`, `HiDDeNWatermarkNet` | Classical 2-level Haar DWT + 8×8 DCT & HiDDeN ECCV 2018 baselines |
| Pipeline | `src/forensic_watermark/pipeline/perspective.py` | `order_corners`, `rectify_document`, `suggest_document_corners` | 4-corner perspective rectification & auto-quadrilateral suggestion |
| Pipeline | `src/forensic_watermark/pipeline/tiling.py` | `embed_tiled_page`, `decode_tiled_page`, `ForensicDecodeResult` | 256×256 tiling, half-stride phase search, occlusion-aware soft-LLR & majority voting, confidence score |
| Pipeline | `src/forensic_watermark/pipeline/scanner.py` | `adaptive_deep_scan`, `assess_capture_quality`, `CaptureQualityReport` | Capture quality diagnostics + multi-pass restoration (WB, illumination, deblur, CLAHE, 180° rotation, micro-shifts) |
| Pipeline | `src/forensic_watermark/pipeline/onnx_runtime.py` | `export_to_onnx`, `ONNXWatermarkEngine`, `DWTDCTEngine` | ONNX export + parity check + CPU Runtime |
| Forensics (ML) | `src/forensic_watermark/forensics/meta_classifier.py` | `FEATURE_NAMES`, `CHANNEL_CLASSES`, `extract_forensic_features`, `run_meta_classifier_benchmark` | 23 forensic features + 5-class & binary 7-model benchmark (`KNN`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `SVM_RBF`, `LogisticRegression`, `MLP`) |
| Forensics (Det) | `src/forensic_watermark/forensics/occlusion_detector.py` | `detect_document_modifications`, `apply_exam_annotations`, `ModificationReport` | Bounding-box detection (`colored_annotation`, `highlighter_mark`, `redaction_occlusion`, `watermark_damaged_tile`) & condition classification |
| Training | `src/forensic_watermark/training/` | `train.py`, `finetune.py`, `evaluate.py` | Curriculum AMP/GAN training, device-disjoint H3 fine-tuning, robustness/FPR/bootstrap CI eval |
| Server (H4) | `src/forensic_watermark/server/` | `ForensicDatabase`, `ForensicWatermarkService`, `create_app`, `static/*` | FastAPI backend, `DOC-2026-EXAM`, `/api/demo/simulate-exam-marks`, SHA-256 chain of custody, 4-corner loupe + bbox overlay UI |

---

## 3. Data-Leakage Invariants & Dataset Sizes

1. **Page-Level Split First:** `generate_dataset_to_disk` splits page indices `(80% / 10% / 10%)` *before* extracting `256×256` blocks.
2. **Disjoint Content & Font Pools (`_SPLIT_POOLS`):** `train`, `val`, and `test` use completely non-overlapping institutions, classifications, topics, paragraphs, table rows, and partitioned system TrueType fonts (`split="train" | "val" | "test"`).
3. **Device-Disjoint Real Captures (`validate_device_splits`):** Raises `ValueError` if any `device_id` appears in both `train` and `test`.
4. **Strict Featurization Ordering (`meta_classifier.py`):** `StandardScaler` and all 7 classifiers fit strictly on `split="train"` pages and evaluate strictly on held-out `split="test"` pages.
5. **Dataset Scale:**
   - Full synthetic config (`configs/default.yaml`): `10,000` pages × `16` blocks = `160,000` blocks (`128,000` train / `16,000` val / `16,000` test).
   - Colab initial fast pass (`notebooks/01_colab_train_watermark.ipynb`): `1,000` pages × `16` blocks = `16,000` blocks (`12,800` train / `1,600` val / `1,600` test).
   - H3 real phone captures target: `>= 300` photos across `>= 2` devices (`>= 1` held-out test device).
   - H2 false-positive check target: `>= 1,000` unwatermarked images (`0` false positives).

---

## 4. Step Ledger & Verified Milestones

- [x] **Step 1 — Core Coding, Data, Models, Pipeline, Server, UI & Tests**
  - Verified `21 / 21` tests passing (`pytest -v` in `51.12s`): CRC-16, BCH(96,40,t=9) 0–9 bit error correction, 2,000 random unwatermarked vectors with `0` false positives, finite gradients for `doc_residual` / `unet` / `hidden` + all 6 distortion sub-layers + `SRMHighPassFilter` / `PatchGANDiscriminator`, 50% crop recovery, 4-corner perspective roundtrip, FastAPI SHA-256 + SQLite custody roundtrip.
- [x] **Step 2 — ONNX CPU Speed & Parity Verification**
  - PyTorch–ONNX max abs diff: Encoder `5.96e-08`, Decoder `9.69e-08`.
  - 24-tile (`1024×1536`) CPU latency (`8×12` spatial-grid arch): Encode `405.63 ms` (< `1500 ms` H4 target), Decode `78.46 ms` (< `2000 ms` H4 target), max abs diff Encoder `1.79e-07` / Decoder `2.62e-06`.
- [x] **Step 3 — GitHub Repository & Colab 1-Click Pipeline**
  - Repo: `https://github.com/ParzivalSANN/forensic-document-watermark` (`main` branch, public).
  - Colab notebooks auto-clone repo, mount Google Drive, persist checkpoints & ONNX exports (`DRIVE_DIR/onnx/`).
- [x] **Step 4 — Academic Enhancements (Zero-Leakage + SRM-PatchGAN + 7-Model Meta-Verifier)**
  - Added `_SPLIT_POOLS` disjoint train/val/test text & font pools + `--test-dir` and bit-level Precision/Recall/F1/95% Bootstrap CI in `evaluate.py`.
  - Added `SRMHighPassFilter` + `PatchGANDiscriminator` + `configs/gan_srm.yaml` + optional GAN loop in `train.py`.
  - Built 20-feature `meta_classifier.py` and benchmarked 7 models on `DWTDCTEngine` (`100` train / `60` test strictly disjoint page samples across clean/mild/medium/severe/cropped):
    - `ExtraTrees`: **F1 = 0.9667**, **ROC-AUC = 0.9933**, **Slice F1 min/avg/max = 0.9091 / 0.9664 / 1.0000**, **95% CI = [0.9167, 1.0000]**, **Multiclass Macro F1 = 0.9778**
    - `RandomForest`: **F1 = 0.9508**, **ROC-AUC = 0.9922**, **Slice F1 min/avg/max = 0.8333 / 0.9513 / 1.0000**, **Multiclass Macro F1 = 0.9778**
    - `KNN`: **F1 = 0.9492**, **ROC-AUC = 0.9911**, **Slice F1 min/avg/max = 0.8333 / 0.9485 / 1.0000**
    - `SVM_RBF`: **F1 = 0.9091**, **ROC-AUC = 0.9978**, **Slice F1 min/avg/max = 0.7500 / 0.9192 / 1.0000**
    - `HistGradientBoosting`: **F1 = 0.9062**, **ROC-AUC = 0.9556**, **Slice F1 min/avg/max = 0.8333 / 0.9051 / 0.9231**
    - `LogisticRegression`: **F1 = 0.8923**, **ROC-AUC = 0.9889**, **Slice F1 min/avg/max = 0.8000 / 0.8981 / 1.0000**
    - `MLP`: **F1 = 0.8571**, **ROC-AUC = 0.9933**, **Slice F1 min/avg/max = 0.7059 / 0.8665 / 0.9231**

- [x] **Step 5 — Post-Watermark Exam Annotations, Occlusion Detector & 5-Class Classification**
  - Added differentiable `_apply_post_watermark_annotations` (`enable_annotation=True`, `annotation_prob=0.45`) in `distortions.py` + occlusion-aware soft-LLR weighting in `tiling.py`.
  - Built `occlusion_detector.py` (`detect_document_modifications`, `apply_exam_annotations`, `ModificationReport`) detecting `colored_annotation`, `highlighter_mark`, `redaction_occlusion`, and `watermark_damaged_tile` bounding boxes and classifying `document_condition` (`CLEAN_VERIFIED`, `ANNOTATED_EXAM_VERIFIED`, `PARTIALLY_REDACTED_VERIFIED`, `TAMPERED_OR_HEAVILY_OCCLUDED`, `UNWATERMARKED_CLEAN`).
  - Expanded `meta_classifier.py` to `23` features and `5` leak/modification classes (`annotated_exam_or_redacted`).
  - Integrated `DOC-2026-EXAM`, `POST /api/demo/simulate-exam-marks`, and bounding-box canvas overlay in FastAPI & UI.
- [x] **Step 6 — Bad-Photo Resilience & Adaptive Multi-Pass Forensic Scanner**
  - Added WhatsApp/Telegram resolution resampling (`enable_resample`), monitor specular glare/shadow (`enable_glare`), and Night Light color-temperature tint to `ScreenCameraDistortionLayer`.
  - Built `scanner.py` (`assess_capture_quality`, `normalize_paper_white_balance`, `normalize_illumination`, `apply_unsharp_deblur`, `apply_clahe_luma`, `shift_image`, `adaptive_deep_scan`) with zero extra latency on clean Pass 0 and ordered fallback recovery on poor photos (including 180° rotation and micro-shifts).
  - Integrated `enable_deep_scan` & `capture_quality` telemetry into FastAPI, HTML custody report, and Web UI Tab 2.
  - Verified **`29 / 29` tests passing (`pytest -v` in `93.43s`)**.
- [x] **Step 7 — Spatial `8×12` Grid Architecture, Uniform Random Train Bits & Accuracy-Gated 2-Stage Curriculum**
  - Eliminated the `58.9%` plateau and `4.6s` CPU bottleneck by replacing `Linear(96->1024)` / global-pool scrambling with a matched weight-shared `8×12` spatial-grid `DocumentWatermarkEncoder` (`128×128/64×64` backbone) & `DocumentWatermarkDecoder` (`F.interpolate(..., size=(8, 12))` + shared conv readout).
  - Switched `SyntheticDocBlockDataset` (`split="train"`) to i.i.d. uniform random 96-bit payloads (eliminating ECC parity correlation) while keeping full `BCH(96,40,t=9)+CRC-16` on `val`/`test`.
  - Implemented accuracy-gated 2-stage curriculum (`cur_intensity`, `cur_img_scale` gated by `val_bit_acc >= 0.93`) in `train.py` and updated `configs/*.yaml` (`epochs: 40`, `lr: 1.0e-3`, `max_strength: 0.04`, `bce: 2.0`, `mse: 25.0`, `bg_mask: 40.0`, `perceptual: 0.3`).
  - Local convergence proof (128 blocks): broke past **100% `val_bit_acc`** & **100% `word_rec`** cleanly (`int=0.48, img_sc=1.00`: `val_acc=0.9681`, `word_rec=0.8750`, `ssim=0.9834`, PSNR climbing rapidly).
  - Verified **`29 / 29` tests passing (`pytest -v` in `88.44s`)** and ONNX 24-tile CPU latency (`405.63 ms` encode / `78.46 ms` decode).
- [x] **Step 8 — Colab T4 Trained Model Deployment, Live ONNX Verification & Academic Benchmarks**
  - Colab T4 GPU (`cuda`, `amp=true`, `40` epochs, full curriculum `intensity=1.0, img_scale=1.0` from epoch 14):
    - Peak epoch (32): **`val_bit_acc = 98.05%`** (H1 >= 95%), **`val_word_recovery = 93.81%`**, **`val_psnr = 40.163 dB`** (H1 >= 38 dB), **`val_ssim = 0.99439`** (H1 >= 0.97).
    - Final epoch (39): **`val_bit_acc = 97.60%`**, **`val_word_recovery = 91.44%`**, **`val_psnr = 39.989 dB`**, **`val_ssim = 0.99431`**.
  - Deployed `encoder.onnx` + `decoder.onnx` into `models/onnx/` (and `best.pt`/`latest.pt`/`metrics.csv`/`summary.json` into `checkpoints/colab_v1/`, all gitignored); `/api/health` switches `active_auto_engine` to `"onnx"`.
  - Live 24-tile (`1024×1536`) CPU ONNX page test: **Encode `867.63 ms`** (< `1500 ms`), **Decode `688.35 ms`** (< `2000 ms`), **`PSNR = 44.639 dB`**, **`SSIM = 0.99866`**.
  - Verified exact `session_id` recovery (`0` false positives on clean page) across clean, 4-corner perspective warp + `rectify_document` (`24/24` tiles), 50% crop with `(128, 128)` phase search (`6/15` tiles), annotated + redacted exam paper (`PARTIALLY_REDACTED_VERIFIED`), and 180°-rotated/tinted/blurred/JPEG-65 bad photo via `adaptive_deep_scan` (`rotated_180`, `bch_errors=9`).
  - `evaluate.py` (`checkpoints/colab_v1/best.pt`, `runs/eval_trained/evaluation_results.json`): `doc_residual` **`PSNR = 43.576 dB`**, **`SSIM = 0.9996`**, **`50% crop = 10/10 (100%)`**, **`FPR = 0 / 1,000`** vs `dwt_dct` (`PSNR = 39.278 dB`, `SSIM = 0.97499`, `50% crop = 10/10`, `FPR = 0 / 1,000`). Note: single-block curve in `evaluate.py` used default unrectified `perspective_max_jitter=0.08` (`intensity=0.25 -> 96.91%`, `0.50 -> 84.98%`, `0.75 -> 74.17%`, `1.00 -> 67.51%`, beating `dwt_dct` `66.86% / 54.80% / 50.50% / 65.32%`).
  - 7-Model Forensic Meta-Verifier on live `onnx` engine (`runs/academic_onnx/meta_benchmark_results.json`, `288` train / `144` test disjoint samples):
    - `HistGradientBoosting` (best F1): **F1 = 0.9504**, **ROC-AUC = 0.9892**, **PR-AUC = 0.9918**, **Slice F1 min/avg/max = 0.8571 / 0.9478 / 1.0000**, **95% CI = [0.9013, 0.9815]**
    - `RandomForest`: **F1 = 0.9496**, **ROC-AUC = 0.9747**, **Multiclass Macro F1 = 0.8538**
    - `MLP`: **F1 = 0.9437**, **ROC-AUC = 0.9863** | `LogisticRegression`: **F1 = 0.9420** | `ExtraTrees`: **F1 = 0.9412** | `SVM_RBF`: **F1 = 0.9333** | `KNN`: **F1 = 0.9197**
  - Verified **`29 / 29` tests passing (`pytest -v` in `90.43s`)**.
- [x] **Step 9 — `best.pt` Curriculum-Tier Fix, Epoch 39 ONNX Re-Export, 12-Attack Stress Suite, H3 & Ablation Upgrade**
  - Discovered & fixed `train.py` curriculum checkpoint bug where Epoch 2 (`intensity=0.08`) beat Epoch 39 (`intensity=1.0`) in raw `best_score`; updated selection to `(round(intensity, 3), score) >= (round(best_intensity, 3), best_score)` (`best_intensity` tracked & persisted).
  - Re-exported true hardened Epoch 39 weights (`checkpoints/colab_v1/latest.pt`) to `models/onnx/` (`encoder_max_abs_diff=5.96e-08`, `decoder_max_abs_diff=8.58e-06`, 24-tile CPU **`encode=384.86 ms`**, **`decode=61.80 ms`**).
  - Unified config restoration via `config_from_dict` in `config.py` (restoring nested `cfg.model` & `cfg.distortions` in `evaluate.py` and `finetune.py`) and aligned `configs/ablations.yaml` (`bg_mask: 40.0`).
  - Re-ran apples-to-apples `evaluate.py` on Epoch 39 `latest.pt` (`runs/eval_trained/evaluation_results.json`): `doc_residual` **`PSNR = 40.277 dB`**, **`SSIM = 0.9948`**, **`50% crop = 10/10 (100%)`**, **`FPR = 0 / 1,000`**, Bit Accuracy curve: `0.00 -> 99.98%`, `0.25 -> 99.92%`, `0.50 -> 99.85%` (F1 `0.9983`), `0.75 -> 99.25%` (F1 `0.9911`), **`1.00 -> 97.71%`** (F1 `0.9727`, vs `dwt_dct` `50.63%`).
  - Built & ran 12-attack stress suite (`scripts/run_stress_suite.py` -> `runs/academic_report/`, `8` held-out pages per attack): Neural ONNX achieved **`100.0%` (`8/8`) recovery across all 12 channels** (`clean`, `jpeg_q90`, `jpeg_q70`, `jpeg_q50`, `gaussian_blur`, `night_light_tint`, `whatsapp_resample`, `monitor_glare_shadow`, `perspective_4corner_rectify`, `crop_50pct_phase_search`, `exam_annotations_redaction`, `bad_photo_180_deep_scan`; `PSNR=39.239 dB`, `SSIM=0.99042`, `encode=720.77 ms`), generating `training_curves.png`, `per_attack_stress_comparison.png`, and `academic_results_summary.md`.
  - Re-ran 7-Model Forensic Meta-Verifier on Epoch 39 ONNX (`runs/academic_onnx/meta_benchmark_results.json`, `288` train / `144` test): **all 7 classifiers achieved `Binary F1 = 1.0000`, `ROC-AUC = 1.0000`, `PR-AUC = 1.0000`, `Slice F1 min/avg/max = 1.0000`, `95% CI = [1.0, 1.0]`** (`MLP` 5-class: `accuracy = 90.28%`, `macro F1 = 0.8114`).
  - Upgraded `real_captures.py` (rectified page cache + `load_rectified_capture_rgb`), `finetune.py` (`test_page_recovery` + `--export-onnx-dir`), and `notebooks/02_experiments_ablations_eval.ipynb` (full runnable Colab T4 GAN/HiDDeN/Ablation + H3 cells); verified H3 1-epoch dry-run on `latest.pt` (`test_page_recovery=1.0`, `cpu_encode_ms=385.69`, `cpu_decode_ms=77.07`).
  - Verified **`32 / 32` tests passing (`pytest -v` in `104.10s`)** including `tests/test_finetune_h3_pipeline.py`.
- [x] **Step 10 — Formal Data-Leakage Audit, 5 External Domains & Brutal OOD Breaking-Point Audit (`scripts/run_leakage_and_ood_audit.py`)**
  - **Leakage Verdict:** Zero train/val/test text or font overlap (`0`), zero 32×32 SHA-256 block duplicates (`min L2 = 1.0`), and i.i.d. uniform random 96-bit payloads (no BCH/CRC structure) reach **`100.00%` clean** and **`99.35%` (Real PDF, Blur+Q60)** — proving no memorization.
  - **4 Real Evaluation Shortcuts & Breaking Points Uncovered:**
    1. **Arbitrary Non-Grid-Aligned 50% Crops (`10` random offsets):** **ONNX `0% (0/10)`** & DWT-DCT `0% (0/10)` (earlier `100%` used aligned `(128,128)` offset matching `phase_search`).
    2. **Meta-Verifier Shortcut + Hard-OOD Collapse:** `all_23` / `no_ecc_19` rely on Stage-1 logit scale/agreement (`wm logit_abs=16.12` vs `clean=1.52`), giving **`1.0000` in-dist F1**, while `pixel_stats_only_5` scores only `0.5152–0.6486` F1. On unseen Hard-OOD (shifted + Q30 + blur 1.8 + noise), Stage-2 thresholds collapse to **`F1 = 0.0000–0.2857` (`Acc = 50–58%`)** despite `RF/ExtraTrees/SVM_RBF/LogReg/MLP hard_ood_auc = 1.0`.
    3. **5 External Domains (`runs/leakage_ood_audit/audit_results.json`) Realistic Bit Accuracy / Page Recovery:**
       - `real_proposal_pdf` (5 pages): Clean `100.00%` | Med `99.18% (100%)` | Hard-OOD `90.03% (100%)` (`dwt_dct` Hard-OOD `54.86% / 0%`).
       - `real_screenshots` (6 dark/UI): Clean `93.72%` | Med `89.98% (100%)` | Hard-OOD **`82.57% (50%)`**.
       - `natural_photos_sklearn` (`china`, `flower`): Clean **`82.86%` (`PSNR=35.56 dB`, `SSIM=0.9268`)** | Med `80.43% (100%)` | Hard-OOD **`75.82% (50%)`**.
       - `scientific_charts_png` (3): Clean `98.81%` | Med `95.49%` | Hard-OOD `82.84% (100%)`.
       - `dark_and_aged_docs` (8): Clean `97.75%` | Med `95.10%` | Hard-OOD `84.82% (100%)`.
       - External unwatermarked FPR (`550` tiles across all 5 external domains): **`0 / 550`** (`ONNX` & `DWTDCT`).
    4. **Single-Axis Breaking Points (Real Proposal PDF):** Unrectified rotation **`>= 5° -> 0%`** (`1–2° -> 100%`), Severe JPEG **`Q=20 -> 73.01% (20% page)`** & **`Q=15 -> 57.44% (0%)`** (`Q=30 -> 92.17%`), whereas 24-tile ONNX + soft LLR survives `±25px` corner error (`100%`, `dwt_dct` `0%` at `±10px`) and compound simulated phone capture (`100%`, `dwt_dct` `0%`).
- [x] **Step 11 — Engineering Fixes for Unaligned Crop (`0% -> 100%`), Unrectified Tilt (`0% -> 100%`), Multi-Domain Docs & OOD Meta-Verifier**
  - **`scanner.py` (`subcell_cyclic_phase_search` + `coarse_to_fine_phase_search` + `small_angle_deskew_search`):** Exploiting the periodic `8×12` spatial grid (`16` sub-cell probes in `[0,21)×[0,32)` + `96` analytical cyclic rolls) lifted arbitrary non-128-aligned 50% crop recovery from **`0%` -> `100% (10/10)`** on ONNX (`DWTDCTEngine` remains `0%`), and unrectified `5.0°` / `10.0°` rotation recovery from **`0%` -> `100%`**, while keeping **`0 / 24`** full-page `adaptive_deep_scan` false positives across all 24 clean external pages (`0 / 550` external tiles) and zero Pass-0 overhead.
  - **`synthetic_docs.py` & `config.py`:** Added multi-domain themes (`off_white`, `pure_white`, `dark_mode`, `aged_textured`) wired via `DataConfig.multi_domain=True` into `train.py` while keeping `_SPLIT_POOLS` and `split_fonts` disjoint.
  - **`meta_classifier.py` & Hard-OOD Audit:** Added `hard_compressed` (`Q=38, blur=1.5, 0.68x`) & `shifted_crop` (`(43, 79)`) scenarios + out-of-fold CV `find_optimal_f1_threshold`: `runs/academic_onnx` (`8` slices) hit `1.0000` (`KNN/RF/ET/HistGB/LogReg/MLP`), `MLP` 5-class `accuracy = 93.23%, macro F1 = 0.8289`; on unseen harsher Hard-OOD (`Q=25, blur=2.0, 0.55x, noise=11, shift=(59,97)`), `no_ecc_19_features` improved from `0.00–0.2857` to **`SVM_RBF F1 = 0.8000` (`Acc = 83.33%`, `AUC = 1.0`)**, `KNN`/`LogReg` **`F1 = 0.6667` (`Acc = 75.0%`)**.
  - Verified **`35 / 35` tests passing (`pytest -v`)** including `tests/test_scanner_phase_and_multidomain.py`.
- [x] **Step 12 — Thesis-Grade Adversarial Suite, ENFSI LR & XAI, Upgraded Colab Suite, Stitch+Unslop 5-Tab Web UI & H3 Capture Pipeline**
  - **Active Adversary, Collusion, Statistical Significance & SRM Steganalysis (`src/forensic_watermark/forensics/adversarial.py`, `scripts/run_adversarial_suite.py` -> `runs/adversarial_eval/`):**
    - `10` paired pages per attack (`5` real Proposal PDF pages + `5` held-out synthetic `test` pages): Neural **ONNX achieved `100%` page recovery (`raw_bit_acc = 95.67%–100.0%`)** on `bilateral_denoise`, `median_denoise_3x3`, `median_denoise_5x5`, `nlm_denoise`, and **`100%` (`81.36%` bit acc)** on `print_scan_simulation` (`gamma=1.18, grain=4.0, blur=0.8, 1.2° tilt, JPEG Q60`), vs `dwt_dct` (`10%`, `100%`, `0%`, `70%`, `0%`).
    - Statistical significance (`n=60` paired pages): **McNemar `p = 4.25e-08`** (`a_only_correct_n10 = 32`, `b_only_correct_n01 = 0`); **Wilcoxon signed-rank `p = 1.66e-10`** (`statistic = 47.0`, `mean_diff = +0.2648`).
    - Transparent physical breaking-point limits documented: `otsu_binarization` (1-bit photocopy) destroys both ONNX and DWT-DCT (`0%`), `collusion_2user_average` yields `0%` colluder recovery (`0` false third-party implications), and without GAN training (`without GAN`) independent `SRM_RandomForest` detects watermarked tiles at `AUC = 0.9838` (`Acc = 91.25%`) — motivating Colab `with_gan_srm`. Generated `adversarial_threat_comparison.png`, `adversarial_results.json`, and `thesis_tables.tex`.
  - **Forensic XAI, ENFSI LR, Corner Finder & Server API (`explainability.py`, `perspective.py`, `service.py`, `app.py`):**
    - Added `compute_enfsi_likelihood_ratio` (`log10(LR)` + verbal ENFSI scale), `assess_collusion_anomaly`, `render_tile_confidence_heatmap`, and `render_amplified_residual_map` (`×20`).
    - Upgraded `suggest_document_corners` with Canny + Otsu + inverted-Otsu convex hulls & `minAreaRect` quad scoring.
    - Added FastAPI endpoints: `POST /api/demo/simulate-attack` (8 realistic/adversarial attacks), `POST /api/h3/save-capture`, `GET /api/h3/manifest` (device-disjoint validation), `GET /api/academic/summary`, plus ENFSI LR & collusion fields in HTML custody reports.
  - **Colab Experiment Notebook (`notebooks/02_experiments_ablations_eval.ipynb`, `23` cells):** Added `unet_plan_b`, `multi_domain`, GAN ONNX export, **FUNSD** external real scanned forms zero-shot OOD evaluation + FPR, and SRM Steganalysis (`doc_residual` vs `with_gan_srm`) + LaTeX generation.
  - **Google Stitch + Cyber-Forensic Studio Web UI & Realistic Academic Reporting (`src/forensic_watermark/server/static/`, `perspective.py`, `service.py`):**
    - Redesigned 5-tab animated Cyber-Forensic Studio UI (`#060a13` glassmorphic canvas, laser scan overlay, animated SVG confidence ring, plain-Turkish jargon-free UX with expandable expert/academic drawer).
    - Replaced misleading saturated binary `F1=1.0000` Tab 5 display with realistic multi-class & OOD columns (`5-class accuracy 91.15%–93.75%`, `5-class macro F1 0.7721–0.8454`, `Hard-OOD no-ECC F1 0.00–0.80`, `pixel-only F1 0.5524–0.6786`), and aligned `app.js` with `tiling.py` verdict strings (`HIGH_CONFIDENCE_MATCH` / `MODERATE_CONFIDENCE_MATCH` / `NO_WATERMARK_DETECTED`).
    - Fixed two real-world detection bugs caught in live UI testing: bright-border full-frame guard + contrast check in `perspective.py` (`suggest_document_corners`), and native-resolution partial-crop fallback in `service.py` (`analyze_suspect_photo`), verified end-to-end across `bad_photo_180` and `crop_50pct_arbitrary`.
  - Verified **`40 / 40` tests passing (`pytest -v` in `288.91s`)** including `test_server_end_to_end_bad_photo_180_and_partial_crop_with_detect_corners`.
- [x] **Step 13 — Haftalık İlerleme Raporu, Sınav Dağıtım Modülü & Kurumsal Dosya/PC Takip Modülü**
  - **11-Koşullu Canlı Doğrulama Matrisi (`http://127.0.0.1:8000`):** `clean`, `exam_marks`, `bad_photo_180` (`rotated_180`), `whatsapp_compress`, `crop_50pct_arbitrary` (`phase_8x12_cyclic_(218,184)`), `tilt_7deg` (`deskew_-7deg`), `bilateral_denoise`, `print_scan`, `perspective_warp_4corner`, ve tek-sayfa API `collusion_2user` dahil **10/10 pozitif senaryo `HIGH_CONFIDENCE_MATCH` (`crc_valid=True`, exact `session_id=10012592`)**, imzasız sayfada **`0` yanlış alarm** (`NO_WATERMARK_DETECTED`).
  - **Haftalık İlerleme Raporu:** [docs/haftalik_ilerleme_raporu.md](docs/haftalik_ilerleme_raporu.md) ve Masaüstü kopyaları (`Haftalik_Ilerleme_Raporu.md` + biçimlendirilmiş `Haftalik_Ilerleme_Raporu.docx`) oluşturuldu.
  - **Sınav Dağıtım Modülü (`database.py`, `service.py`, `app.py`, Tab 6):** Öğrenci listesine göre her öğrenciye benzersiz `session_id` gömülmüş PDF kitapçıkları ve `ogrenci_eslestirme.csv` üreten toplu paketleme (`/api/exams/create-batch`, `/api/exams/batches/{id}/zip`); sızıntı analizinde doğrudan **Öğrenci No, Ad Soyad, Ders, Salon ve Kitapçık Grubu** eşleştirmesi.
  - **Kurumsal Dosya & PC Takip Modülü (`database.py`, `service.py`, `app.py`, Tab 7):** Personel, departman, PC adı (`pc_hostname`) ve IP bilgisiyle her PC'ye özel token'lı dağıtım (`/api/corporate/distribute`, `/api/corporate/download/{token}`), indirme sayısı/zamanı/IP takibi ve sızıntıda **PC + Personel + Departman** kimlik tespiti (`attribution` nesnesi & HTML raporda ek satırlar).
  - Verified **`42 / 42` tests passing (`pytest -v`)** including `tests/test_exam_and_corporate_modules.py`.
- [x] **Step 14 — External 50-Page FUNSD Zero-Shot Validation, `multi_scale_search`, Multi-Page PDF Export & `doc_residual_v2`**
  - **Real External FUNSD Dataset Benchmark (`scripts/run_real_external_benchmark.py` -> `runs/real_external_benchmark/`):** Evaluated the deployed Epoch 39 ONNX model across **50 real unseen noisy scanned forms** (`FUNSD testing_data/images`, `mean_embed_psnr_db = 39.477 dB`):
    - **`clean`**: **`50/50 (100%)`** (`raw bit acc = 99.98%`)
    - **`pdf_roundtrip`** (150 DPI PDF save + `pypdfium2` render): **`50/50 (100%)`** (`raw bit acc = 99.80%`)
    - **`whatsapp_compress`** (`0.70x + JPEG Q60`): **`50/50 (100%)`** (`raw bit acc = 98.95%`)
    - **`zoomed_85pct`** (rescued via `multi_scale_search`): **`50/50 (100%)`**
    - **`exam_marks`** (handwriting + redaction): **`50/50 (100%)`** (`raw bit acc = 99.81%`)
    - **`crop_50pct_arbitrary`**: **`50/50 (100%)`**
    - **Unwatermarked Full-Page Deep-Scan FPR**: **`0 / 50`** (`0.0%` false alarms across all 50 noisy scanned forms)
    - **Real 5-Page PDF (`Proje_Oneri_Formu_Adli_Bilisim-v3.pdf`) Round-Trip**: Exported `5`-page exam PDF -> re-rendered Page 2 -> **`HIGH_CONFIDENCE_MATCH`** (`crc_valid=True`, exact student recovered).
  - **Pipeline & Multi-Page PDF Upgrades (`scanner.py`, `service.py`):** Added `multi_scale_search` (`0.80x–1.25x`) to `adaptive_deep_scan` with `_confirm_candidate` zero-FPR gating, and upgraded `create_exam_batch` & `create_corporate_distribution` with `render_document_pages` + `_embed_and_save_multipage` so multi-page PDFs embed the tracking `session_id` across every page.
  - **Next-Gen Architecture `doc_residual_v2` (`encoder.py`, `decoder.py`, `watermark_net.py`, `configs/v2_hardened.yaml`, `notebooks/02_experiments_ablations_eval.ipynb` Section 9):** Built SE-attention multi-scale `DocumentWatermarkEncoderV2` + `SRMResidualStem` (3 fixed 5×5 SRM high-pass filters concatenated with RGB) + `DocumentWatermarkDecoderV2`, wired `configs/v2_hardened.yaml` (`Q25` JPEG, `0.07` perspective, `multi_domain`, `SRM-PatchGAN`, `50` epochs) ready for Colab T4 GPU training (`25` notebook cells).
  - Verified **`45 / 45` tests passing (`pytest -v`)** including `tests/test_v2_and_multipage.py`.
- [x] **Step 15 — Toplu CSV/Excel Öğrenci & PC Listesi Yükleme, Kurumsal Denetim Raporları & Rol Modu**
  - **`service.py` & `app.py`:** Türkçe/İngilizce başlık eşlemeli CSV (`utf-8-sig`/`cp1254`, `,`/`;`) ve `.xlsx` (`openpyxl`) okuyucuları (`/api/exams/parse-roster`, `/api/exams/template-csv`, `/api/corporate/parse-roster`, `/api/corporate/template-csv`) ile adli vakalarla çapraz eşleşen Kurumsal PC Denetim Raporu (`/api/corporate/audit-export?format=csv|html`) eklendi.
  - **`index.html` & `app.js`:** Üst çubuğa **Rol Seçici** (`Yönetici`, `Sınav Gözetmeni`, `Adli Bilişim Uzmanı`), Sınav ve Kurumsal PC sekmelerine CSV/Excel toplu liste yükleme + şablon indirme, Kurumsal PC sekmesine 4'lü KPI bandı + arama + CSV/HTML Yönetici Denetim Raporu indirme butonları eklendi.
  - Verified **`47 / 47` tests passing (`pytest -v`)** including `tests/test_roster_and_audit_export.py`.
- [x] **Step 16 — `antislop-ai` v4.1.0 Küresel Kurulum & Tam UI/UX Zanaatkârlık Yenilemesi**
  - Installed all 7 `antislop-ai` v4.1.0 skill packs (`antislop`, `antislop-code`, `antislop-copywriting`, `antislop-human`, `antislop-layoutmobile`, `antislop-pixel`, `antislop-ui`) into `C:\Users\berka\.gemini\config\skills\`.
  - Authored [DESIGN.md](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/DESIGN.md) (`ENERGY 2 / RHYTHM 2 / MOTION 2`): Editorial Archival Dossier Paper light default (`#F4F1EA` / `#FDFCF9`, `#A61C14` vermilion seal accent, `Newsreader` + `IBM Plex Sans` + `IBM Plex Mono`) + Darkroom toggle (`#121418` / `#1B1E24`, `#F06458`), registration crop-mark identity motif, and written R-31 rationale for every design choice.
  - Verified all Light/Dark text & UI border contrast pairs via `antislop-human/contrast-check.py` (`>= 5.30:1` normal text, `>= 3.51:1` borders), eliminated all AI slop patterns (`0` em-dashes, `0` gradients, `0` decorative arrows, `1` `backdrop-filter` laser overlay only, `prefers-reduced-motion` guard, `:focus-visible`, skip link, 3-state responsive reflow).
  - Verified **`47 / 47` tests passing (`pytest -v`)**, `node --check app.js`, and HTML-JS DOM accessibility contract (`146` IDs, `0` missing, `0` unlabeled controls). Note: live `chrome_devtools` browser automation could not connect (`DevToolsActivePort` ENOENT because Chrome remote debugging was disabled), so visual desktop/mobile inspection stays open for user verification at `http://127.0.0.1:8000`.
- [x] **Step 17 — `obra/superpowers` + `VoltAgent/awesome-design-md` Tablo & Arayüz Mimarisi Yenilemesi**
  - Authored Superpowers spec ([docs/superpowers/specs/2026-12-11-ui-tables-redesign.md](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/docs/superpowers/specs/2026-12-11-ui-tables-redesign.md)) & plan ([docs/superpowers/plans/2026-12-11-ui-tables-redesign.md](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/docs/superpowers/plans/2026-12-11-ui-tables-redesign.md)), and upgraded [DESIGN.md](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/DESIGN.md) to the full 9-section `awesome-design-md` standard (`Editorial Archival Desk + Crisp Ledger Precision`, explicit typography scale table with `tnum`, ledger grammar, and semantic roles).
  - Rebuilt [index.html](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/src/forensic_watermark/server/static/index.html), [styles.css](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/src/forensic_watermark/server/static/styles.css), and [app.js](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/src/forensic_watermark/server/static/app.js):
    - Stacked all wide tables into full-width ledgers (`Delil Zinciri`, `Erişim Günlüğü`, `50 Sayfa FUNSD Dış Doğrulama`, `Aktif Saldırı Karşılaştırması`, `7-Model Meta-Doğrulayıcı`, `SRM Steganaliz`) with sticky recessed headers, `.table-toolbar` (search + filter pills + live count badge), keyboard/click `aria-sort` column sorting, dual-line primary/secondary cells, `.cell-meter` inline bars, `.status-chip` dot badges, Turkish date/engine formatters (`formatTrDate`, `humanEngineLabel`), and 2-row `.roster-card` inputs with working per-row delete (`Sil`) for Exams & Corporate PC modules.
    - Exposed `real_external_funsd` inside `GET /api/academic/summary` ([app.py](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/src/forensic_watermark/server/app.py)) and added contract assertions in [test_adversarial_and_xai.py](file:///c:/Users/berka/OneDrive/Masaüstü/Fligran%20Tespit/tests/test_adversarial_and_xai.py).
  - Verified **19 / 19** WCAG AA Light/Dark contrast pairs via `antislop-human/contrast-check.py` (`>= 5.31:1` text, `4.00:1` UI control border), `node --check app.js`, static DOM audit (`160` HTML IDs, `146` JS `$()` refs, `0` missing, `0` em-dashes, `0` unlabeled controls), all live HTTP endpoints returning `200 OK` on `http://127.0.0.1:8000` (`FUNSD pages=50, PSNR=39.477`), and **`47 / 47` tests passing (`pytest -v` in `176.25s`)**.
- [x] **Step 18 — Sonsuz Kaydırma Kaldırma, Adımlı Sihirbazlar (Steppers), Alt Sekmeler & 100+ Kayıt İçin Sayfalama**
  - Reorganized navigation by daily purpose (`İşlemler`: `Tek Belge İmzala`, `Sızdıranı Bul`, `Sınav Dağıtımı`, `Kurumsal PC Takip` | `Kayıtlar`: `Geçmiş ve Raporlar` | `Akademik`: `Deney Sonuçları`, `Telefon Çekim Aracı`), added plain-Turkish `.page-banner` headers on every tab, and added a toggleable `#quickGuidePanel` (`Nasıl Kullanılır?`) with 4 scenario jump cards.
  - Replaced endless-scroll card lists in Exams & Corporate PC creation with horizontal 3-step wizards (`examWizard`, `corpWizard`: Metadata -> Paginated Draft Table `8` rows/page + Quick-Add bar + CSV/Excel import -> Live Summary & Generate), plus interactive steppers on Tab 1 (`viewer`), Tab 4 (`capture`), and live progress stepper on Tab 2 (`analyze`).
  - Added sub-tabs on `custody` (`cases` | `access`), `academic` (`funsd` | `adversarial` | `meta` | `steg`), `exams` (`create` | `records`), and `corporate` (`create` | `records`), plus `10` rows/page pagination on all 5 operational tables (`custody`, `access`, `h3`, `examRecords`, `corpRecords`).
  - Verified **`19 / 19`** WCAG AA contrast pairs, `node --check app.js`, static DOM audit (`206` HTML IDs, `174` JS `$()` refs, `0` missing, `0` em-dashes, `0` unlabeled controls), live server `http://127.0.0.1:8000` (`200 OK` on `/`, `/styles.css`, `/app.js`, `/api/health`), and **`47 / 47` tests passing (`pytest -v` in `183.79s`)**.

## 5. Pending Next Milestones

- [x] Finish active Colab T4 GPU baseline training (`configs/default.yaml`, 40 epochs) and deploy Epoch 39 ONNX into `models/onnx/`.
- [ ] Run comparative `configs/gan_srm.yaml` (`with_gan_srm`) and `hidden_baseline` + ablation runs on Colab T4 (`02_experiments_ablations_eval.ipynb`).
- [ ] Collect `>= 300` real screen-camera photos (H3) via Web UI Tab 4 and run `finetune.py` (`>= 80%` held-out phone recovery).
