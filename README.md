# Ekran ve Kamera Kanalına Dayanıklı Belge Filigranlama ile Adli Sızıntı Kaynağı Tespiti

**YZM365 – Adli Bilişim** dersi proje önerisi (`Proje_Oneri_Formu_Adli_Bilisim-v3.pdf`) doğrultusunda geliştirilen, sunucu taraflı oturum filigranlama ve adli analiz prototipi.

## Mimari ve Bileşenler

- **Adli Kodlama (`src/forensic_watermark/coding/`)**:
  - `crc16.py`: 24-bit oturum kimliği + CRC-16-CCITT doğrulaması (teorik yanlış eşleşme sınırı $2^{-16} \approx 1.53 \times 10^{-5}$).
  - `bch.py`: $\text{GF}(2^7)$ ($P(x) = x^7 + x^3 + 1$) üzerinde kısaltılmış ikili **BCH(96, 40, t=9)** kodlayıcı ve Berlekamp–Massey + Chien arama çözücüsü.
  - `payload.py`: Birleşik 96-bit kod sözcüğü kodlama/çözme ve çoklu blok uzlaşılı yanlış pozitif olasılığı hesabı.
- **Veri Üretimi ve H3 Yakalama (`src/forensic_watermark/data/`)**:
  - `synthetic_docs.py`: Kırık beyaz kalibrasyonlu (`[242, 250]`) Türkçe/İngilizce kurmaca kurumsal belge üreteci ve sayfa bazlı veri sızıntısız (%80/%10/%10) blok çıkarıcı.
  - `real_captures.py`: Gerçek ekran-kamera fotoğrafları için `manifest.csv` yükleyici ve cihaz bazlı ayrık (`validate_device_splits`) doğrulayıcı.
- **Derin Öğrenme Modelleri ve Bozulma Katmanı (`src/forensic_watermark/models/`)**:
  - `encoder.py`: Birincil hafif çok-ölçekli artık kodlayıcı (`DocumentWatermarkEncoder`) ve Plan B StegaStamp-tarzı U-Net (`UNetWatermarkEncoder`).
  - `decoder.py`: Çift global havuzlamalı 5 aşamalı evrişimli çözücü (`DocumentWatermarkDecoder`).
  - `distortions.py`: Türevlenebilir perspektif, bulanıklık, renk/aydınlatma, gürültü, DiffJPEG ve PIMoG esinli moiré katmanı.
  - `losses.py`: Mesaj çapraz entropisi + MSE + VGG16 algısal kayıp + harf kenarlarına enerji yönlendiren beyaz zemin maskesi kaybı.
  - `baselines/`: Klasik `DWTDCTWatermark` (2 seviyeli Haar DWT + 8×8 DCT) ve yeniden eğitilebilir `HiDDeNWatermarkNet`.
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
