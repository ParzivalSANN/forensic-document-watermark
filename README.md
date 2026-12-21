# Ekran ve Kamera Kanalına Dayanıklı Belge Filigranlama ile Adli Sızıntı Kaynağı Tespiti

**YZM365 – Adli Bilişim** dersi proje önerisi (`Proje_Oneri_Formu_Adli_Bilisim-v3.pdf`) doğrultusunda geliştirilen, sunucu taraflı oturum filigranlama ve adli analiz prototipi.

## Mimari ve Bileşenler

- **Adli Kodlama (`src/forensic_watermark/coding/`)**:
  - `crc16.py`: 24-bit oturum kimliği + CRC-16-CCITT doğrulaması (teorik yanlış eşleşme sınırı $2^{-16} \approx 1.53 \times 10^{-5}$).
  - `bch.py`: $\text{GF}(2^7)$ ($P(x) = x^7 + x^3 + 1$) üzerinde kısaltılmış ikili **BCH(96, 40, t=9)** kodlayıcı ve Berlekamp–Massey + Chien arama çözücüsü.
  - `payload.py`: Birleşik 96-bit kod sözcüğü kodlama/çözme ve çoklu blok uzlaşılı yanlış pozitif olasılığı hesabı.
- **Veri Üretimi ve H3 Yakalama (`src/forensic_watermark/data/`)**:
  - `synthetic_docs.py`: Kırık beyaz kalibrasyonlu (`[242, 250]`) Türkçe/İngilizce kurmaca kurumsal belge üreteci, ayrı `train/val/test` metin/font havuzları (`_SPLIT_POOLS`) ve sayfa bazlı veri sızıntısız (%80/%10/%10) blok çıkarıcı.
  - `real_captures.py`: Gerçek ekran-kamera fotoğrafları için `manifest.csv` yükleyici ve cihaz bazlı ayrık (`validate_device_splits`) doğrulayıcı.
- **Derin Öğrenme Modelleri, SRM-PatchGAN ve Bozulma Katmanı (`src/forensic_watermark/models/`)**:
  - `encoder.py`: Birincil hafif çok-ölçekli artık kodlayıcı (`DocumentWatermarkEncoder`) ve Plan B StegaStamp-tarzı U-Net (`UNetWatermarkEncoder`).
  - `decoder.py`: Çift global havuzlamalı 5 aşamalı evrişimli çözücü (`DocumentWatermarkDecoder`).
  - `discriminator.py`: Steganaliz odaklı 3 çekirdekli `SRMHighPassFilter` ve spektral normalizasyonlu `PatchGANDiscriminator` (`configs/gan_srm.yaml`).
  - `distortions.py`: Türevlenebilir perspektif, bulanıklık, renk/aydınlatma, gürültü, DiffJPEG ve PIMoG esinli moiré katmanı.
  - `losses.py`: Mesaj çapraz entropisi + MSE + VGG16 algısal kayıp + harf kenarlarına enerji yönlendiren beyaz zemin maskesi kaybı.
  - `baselines/`: Klasik `DWTDCTWatermark` (2 seviyeli Haar DWT + 8×8 DCT) ve yeniden eğitilebilir `HiDDeNWatermarkNet`.
- **2. Aşama Adli Meta-Doğrulayıcı ve Sınav/Karalama Tespiti (`src/forensic_watermark/forensics/`)**:
  - `meta_classifier.py`: 23 adli öznitelik çıkarımı ve sızıntısız **7 modelli klasik ML kıyaslaması** (`KNN`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `SVM_RBF`, `LogisticRegression`, `MLP`) — dilim bazlı `F1 min/avg/max`, ROC-AUC, PR-AUC, %95 bootstrap güven aralığı ve 5 sınıflı sızıntı/müdahale kanalı sınıflandırması (`scripts/run_academic_benchmark.py`).
  - `occlusion_detector.py`: Filigran sonrası sınav kağıdı el yazısı/kalem işareti (`colored_annotation`), fosforlu çizim (`highlighter_mark`), siyah karalama/sansür (`redaction_occlusion`) ve hasarlı blok (`watermark_damaged_tile`) tespiti ile belge durum sınıflandırması.
- **Proje Bilgi Grafiği (`graphify-out/`)**:
  - `GRAPH_REPORT.md` & `graph.json`: Modül bağımlılık grafiği, veri sızıntısı değişmezleri, doğrulanmış metrikler ve adım günlüğü.
- **Döşeme, Perspektif Düzeltme ve ONNX (`src/forensic_watermark/pipeline/`)**:
  - `tiling.py`: Sayfa geneline 256×256 döşeme, kırpma dayanıklılığı için yarım-adım faz araması, blok oylaması, yumuşak LLR oylaması ve nicel adli güven skoru.
  - `onnx_runtime.py`: ONNX dışa aktarma, PyTorch eşitlik doğrulaması ve CPU çıkarım motoru.
- **FastAPI Sunucusu ve Web Arayüzü (`src/forensic_watermark/server/`)**:
  - SQLite erişim günlükleri (KVKK saklama süreli) ve ham bayt **SHA-256** özetli delil zinciri (`chain_of_custody`).
  - 4 köşe sürüklemeli (büyüteçli) perspektif düzeltme, blok uzlaşı haritası ve yazdırılabilir HTML/JSON adli rapor.

## Kurulum ve Test

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -v
```

## Sunucuyu Başlatma

```powershell
.\.venv\Scripts\python scripts/run_server.py --host 127.0.0.1 --port 8000
```

Tarayıcıda `http://127.0.0.1:8000` adresini açın. `models/onnx/` altında eğitilmiş `encoder.onnx` ve `decoder.onnx` bulunmadığında sistem otomatik olarak çalışan `dwt_dct` motoruyla uçtan uca hizmet verir; Colab T4 GPU'da eğitilen ağırlıklar `models/onnx/` içine yerleştirildiğinde otomatik olarak ONNX sinir ağı motoruna geçer.

## Google Colab T4 GPU Eğitimi

- Eğitim not defteri: `notebooks/01_colab_train_watermark.ipynb`
- Deney, ablasyon ve yanlış pozitif analizi: `notebooks/02_experiments_ablations_eval.ipynb`

## Doğrulanmış Yanlış Pozitif (FPR) Sonuçları (`partial_page_scale_offset_search` Açık)

Kısmi sayfa ölçek (`0.90–1.10`) ve ofset aramasında en az **2 bağımsız blok uzlaşısı + CRC-16 + BCH(96,40, t=9)** kabul kuralıyla ölçülen ampirik yanlış pozitif oranları (`scripts/eval_partial_fpr.py`, kaynak: `runs/partial_fpr_audit/partial_fpr_results.json`):

| Veri Kümesi (Kırpık `%55–72` Yükseklik + Kısmi Arama) | Görüntü | Toplam Ofset/Ölçek Çağrısı | Tekil Karo Çözümü | Yanlış Pozitif | Ampirik FPR |
|---|---:|---:|---:|---:|---:|
| Filigransız sentetik belgeler | 1.000 | 14.302 | 205.003 | **0** | **0.0000** |
| Filigransız gerçek taranmış FUNSD formları | 50 | 722 | 10.382 | **0** | **0.0000** |
| **Toplam** | **1.050** | **15.024** | **215.385** | **0** | **0.0000** |

*(Not: Filigransız gerçek ekran-kamera fotoğrafı henüz depoda bulunmadığından ayrı olarak doğrulanamadı.)*
