# Haftalık İlerleme Raporu — Kurumsal Belge Sızıntı Tespiti için Yapay Zeka Tabanlı Görünmez Filigranlama Sistemi

- **Dönem:** 07 – 10 Aralık 2026 (Proje Başlangıcı → Canlı Prototip & Akademik Denetim Sürümü `952b261`)
- **Depo:** `https://github.com/ParzivalSANN/forensic-document-watermark` (`main` dalı, `15` commit)
- **Çalışma Alanı:** `Fligran Tespit` (Adli Bilişim Projesi)

---

## 1. Yönetici Özeti

Bu hafta proje sıfırdan uçtan uca çalışan, veri sızıntısı denetiminden geçmiş, aktif saldırılara ve fiziksel ekran-kamera benzetimlerine dayanıklı **Adli Belge Filigranlama ve Sızıntı Kaynağı Tespit Sistemi** hâline getirildi:

1. **Çekirdek Kripto & Sinir Ağı Hattı Kuruldu ve Eğitildi:** 24-bit oturum kimliği + CRC-16 + BCH(96,40, t=9) yükünü `256×256` sayfa bloklarına gömen `doc_residual` modeli Colab T4 GPU üzerinde `40` epoch eğitildi; başlangıçtaki `%58.9` kapasite/öğrenme darboğazı `8×12` uzamsal ızgara mimarisi ve rastgele 96-bit eğitimle aşıldı (`Epoch 39` ONNX modeli yerel üretime alındı: `PSNR = 40.28 dB`, `SSIM = 0.9948`, `%97.71` bit doğruluğu vs. klasik DWT-DCT `%50.63`).
2. **Gerçek Dünya Kırpma, Dönme ve Karalama Dayanıklılığı Sağlandı:** Rastgele konumdan `%50` kırpma (`subcell_cyclic_phase_search` ile `%0 → %100`), `5°–10°` düzeltilmemiş kamera eğimi (`%0 → %100`), `180°` ters + sararmış kötü çekimler ve el yazısı + siyah sansür bandı içeren sınav kağıtları başarıyla kurtarıldı.
3. **Veri Sızıntısı, Dış Veri (OOD) ve Aktif Saldırgan Denetimleri Tamamlandı:** Eğitim/doğrulama/test havuzlarında `0` metin/font/blok çakışması doğrulandı; `550` temiz dış alan bloğunda ve `24` tam sayfa derin taramada **`0` yanlış pozitif** ölçüldü. Aktif saldırgan testlerinde (Bilateral, Median 3×3/5×5, NLM, Baskı-Tarama) DWT-DCT'ye karşı istatistiksel üstünlük kanıtlandı (**McNemar `p = 4.25e-08`**, **Wilcoxon `p = 1.66e-10`**).
4. **Sade Türkçe Web Arayüzü, ENFSI LR & XAI Raporlama Devreye Alındı:** HTML/JSON adli raporlara **ENFSI Olabilirlik Oranı (`log10(LR)`)**, çift-kişi işbirliği anomalisi ve blok güven ısı haritası eklendi. Son kullanıcı için jargon içermeyen, animasyonlu 5 sekmeli arayüz (`http://127.0.0.1:8000`) kuruldu ve canlı **11 koşullu doğrulama matrisi** başarıyla geçirildi.

---

## 2. Gün Gün Geliştirme Günlüğü (Git Geçmişine Dayalı)

| Tarih | Öne Çıkan Adımlar ve Commitler | Çözülen Sorun / Kazanım |
|---|---|---|
| **07 Ara 2026** | `b6d07a7`, `ab6cd3b`, `4f6b231`, `f1bd64c`, `34caefe`, `7c1ffc5` | Uçtan uca sistem iskeleti kuruldu: `BCH(96,40,t=9) + CRC-16` kodlayıcı, sıfır sızıntılı sentetik belge üretici (`_SPLIT_POOLS` + ayrık font havuzları), `SRM-PatchGAN` ayırt edici, 7-model klasik ML meta-doğrulayıcı kıyaslaması, sınav kağıdı el yazısı/sansür katmanı ve kötü fotoğraf tarayıcı (`adaptive_deep_scan`) eklendi. |
| **09 Ara 2026** | `48a0a86`, `b4d2ee6`, `4e77cca` | Eğitimdeki **`%58.9` bit doğruluğu platosu** tespit edilip çözüldü: kanal-yayılı başlık yerine **`8×12` uzamsal ızgara** kod çözücüsü, rastgele 96-bit eğitim yükü ve doğruluğa bağlı müfredat (curriculum) kapısı eklendi. Colab T4'te 40 epoch eğitim tamamlandı (`Epoch 32` zirve val bit doğruluğu `%98.05`, tam kod `%93.81`); ONNX modelleri (`384.86 ms` gömme, `61.80 ms` CPU çözümleme) dışa aktarıldı. |
| **10 Ara 2026** | `8a6057c`, `190307e`, `23cbb79`, `a43a8b4`, `b9aa81f`, `952b261` | • Curriculum `best.pt` seçme hatası düzeltildi; `12` kanallı stres testi **`%100` (`8/8`)** verdi.<br>• Resmi sızıntı ve 5 dış alan (Proposal PDF, ekran görüntüsü, doğal fotoğraf, grafik, yaşlandırılmış belge) OOD denetimi yapıldı.<br>• Hizasız `%50` kırpma (`%0 → %100`) ve `5°–10°` eğik çekim (`%0 → %100`) telafisi eklendi.<br>• Aktif saldırgan + SRM steganaliz + McNemar/Wilcoxon testleri + `thesis_tables.tex` üretildi.<br>• ENFSI LR + XAI ısı haritaları + `02_experiments_ablations_eval.ipynb` (FUNSD OOD dahil `23` hücre) güncellendi.<br>• Animasyonlu, sade Türkçe 5 sekmeli Web Arayüzü tasarlandı; tam sayfa ters fotoğraf ve kısmi kırpma köşe hataları düzeltilerek **`40/40 pytest`** geçirildi. |

---

## 3. Doğrulanmış Deneysel Bulgular ve Ölçümler

### 3.1. Temel Kalite, Hız ve Stres Testi (Epoch 39 `doc_residual` ONNX)

| Ölçüt | `doc_residual` (Önerilen Model) | `dwt_dct` (Klasik Taban) | Kaynak |
|---|---:|---:|---|
| Sayfa Gömme Görünmezliği (**PSNR**) | **40.277 dB** (Hedef ≥ 38) | — | `runs/eval_trained/evaluation_results.json` |
| Yapısal Benzerlik (**SSIM**) | **0.9948** (Hedef ≥ 0.97) | — | `runs/eval_trained/evaluation_results.json` |
| Maks. Bozulmada (`1.00`) Bit Doğruluğu | **%97.71** (`F1 = 0.9727`) | %50.63 | `runs/eval_trained/evaluation_results.json` |
| 12-Kanallı Stres Testi (8 sayfa/kanal) | **%100.0** (Ort. PSNR `39.24 dB`) | — | `runs/academic_report/` |
| CPU Gömme / Çözme Süresi (`24` blok) | **384.86 ms / 61.80 ms** | — | ONNX doğrulaması |
| Temiz Dış Blok / Tam Sayfa Yanlış Alarm | **0 / 550 blok · 0 / 24 sayfa** | `0 / 550 · 0 / 24` | `runs/leakage_ood_audit/audit_results.json` |

### 3.2. Aktif Saldırgan Tehdit Modeli ve İstatistiksel Anlamlılık (`10` sayfa / saldırı)

Kaynak: `runs/adversarial_eval/adversarial_results.json` (`5` gerçek Proposal PDF + `5` held-out sentetik `test` sayfası):

| Saldırı Türü | ONNX Kurtarma | ONNX Bit Doğ. | DWT-DCT Kurtarma | DWT-DCT Bit Doğ. |
|---|---:|---:|---:|---:|
| `bilateral_denoise` (Silme Filtresi) | **%100** | %100.00 | %10 | %57.63 |
| `median_denoise_3x3` | **%100** | %100.00 | %100 | %90.89 |
| `median_denoise_5x5` | **%100** | %100.00 | %0 | %57.42 |
| `nlm_denoise` | **%100** | %95.67 | %70 | %58.83 |
| `print_scan_simulation` (`1.2°` + gren + Q60) | **%100** | %81.36 | %0 | %51.22 |
| `otsu_binarization` (1-bit fotokopi — Sınır) | **%0** | %50.70 | %0 | %52.83 |
| `collusion_2user_average` (2 kullanıcı — Sınır) | **%0** (`0` yanlış suçlama) | %76.95 (A'ya göre) | %0 (`0` yanlış suçlama) | %75.39 |

- **Eşleştirilmiş McNemar Testi (`n = 60`):** `a_only = 32`, `b_only = 0`, **`p = 4.251e-08`** (`p < 0.001`).
- **Eşleştirilmiş Wilcoxon Testi (`n = 60`):** `mean_diff = +0.2648`, **`p = 1.660e-10`**.
- **Bağımsız SRM Steganaliz (`384` eğitim / `240` test bloğu, GAN olmadan):** ONNX `SRM_RandomForest Acc = %91.25 (AUC = 0.9838)`, `SRM_LogisticRegression AUC = 0.6768`, `SRM_SVM_RBF AUC = 0.3940`.

### 3.3. 7-Model Klasik ML Meta-Doğrulayıcı (Gerçekçi Çok-Sınıflı ve Hard-OOD Değerlendirmesi)

Not: İkili (*var/yok*) testte 1. aşama BCH+CRC sinyali temiz belgelerden keskin ayrıldığı için (`logit_abs_mean` `16.12` vs `1.52`) dağılım içi ikili F1 skorları `0.9948–1.0000` bandına doymaktadır. Modeller arasındaki gerçekçi ayrım 5-sınıflı müdahale sınıflandırmasında ve ECC özellikleri çıkarılmış görülmemiş Hard-OOD testinde ortaya çıkar:

| Model | 5-Sınıf Doğruluk | 5-Sınıf Macro F1 | Hard-OOD (ECC'siz) F1 | Sadece Piksel F1 |
|---|---:|---:|---:|---:|
| `KNN` | **%93.75** | **0.8454** | 0.6667 | 0.5524 |
| `MLP` | %93.23 | 0.8289 | 0.5000 | 0.6400 |
| `SVM_RBF` | %93.23 | 0.8222 | **0.8000** | 0.6557 |
| `ExtraTrees` | %92.71 | 0.8098 | 0.5000 | 0.6250 |
| `LogisticRegression` | %92.71 | 0.8036 | 0.6667 | 0.6481 |
| `HistGradientBoosting` | %91.67 | 0.7908 | 0.0000 | 0.6731 |
| `RandomForest` | %91.15 | 0.7721 | 0.5000 | **0.6786** |

### 3.4. Canlı Sistem 11-Koşullu Uçtan Uca Doğrulama Matrisi (`http://127.0.0.1:8000`)

Web arayüzü ve API üzerinden gerçek zamanlı yapılan son doğrulamada (`expected_sid = 10012592`, tüm birim testleri **`40 / 40 pytest`** geçmişken):

| # | Test Koşulu | Sonuç (`verdict`) | CRC Geçerli | Oturum Eşleşmesi | Okunan Blok | Güven | Süre |
|---|---|---|:---:|:---:|---:|---:|---:|
| 1 | `clean` (Temiz İmzalı) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 24/24 | %99.9 | 581.8 ms |
| 2 | `exam_marks` (Karalama + Sansür) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 24/24 | %99.9 | 794.1 ms |
| 3 | `bad_photo_180` (180° Ters + Sararma) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 24/24 | %99.9 | 4787.6 ms |
| 4 | `whatsapp_compress` (%70 + JPEG Q60) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 24/24 | %99.9 | 647.0 ms |
| 5 | `crop_50pct_arbitrary` (%50 Hizasız) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 6/8 | %92.5 | 4335.6 ms |
| 6 | `tilt_7deg` (7° Eğik Kamera) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 22/24 | %97.5 | 8923.3 ms |
| 7 | `bilateral_denoise` (Silme Filtresi) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 24/24 | %99.9 | 518.8 ms |
| 8 | `print_scan` (Baskı-Tarama) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 12/24 | %85.0 | 502.0 ms |
| 9 | `perspective_warp_4corner` (Masa Üstü 4-Köşe) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 24/24 | %99.9 | 477.1 ms |
| 10 | `collusion_2user` (Tek Sayfa API Sim.) | `HIGH_CONFIDENCE_MATCH` | Evet | Evet | 24/24 | %99.9 | 524.3 ms |
| 11 | `unwatermarked_clean_negative` (İmzasız) | `NO_WATERMARK_DETECTED` | Hayır | Hayır | 0/24 | %0.0 | 8693.7 ms |

---

## 4. Dürüstçe Tespit Edilen Sınırlar ve Açık Maddeler

1. **Otsu 1-Bit İkilileştirme (Siyah-Beyaz Fotokopi):** Sürekli tonlamalı gizli sinyal 1-bit siyah/beyaza düştüğünde her iki motor da kurtarma yapamıyor (`%0`).
2. **Gerçek 2-Kullanıcı Ortalama İşbirliği (`0.5·A + 0.5·B`):** Bağımsız iki imzalı kopyanın ortalamasında (`runs/adversarial_eval/`) her iki kopya birbirini bastırdığı için kurtarma oranı `%0` (ancak `0` üçüncü kişi yanlış suçlaması — yani masum kullanıcı suçlanmıyor).
3. **Steganaliz Gizliliği:** Mevcut ONNX modeli GAN olmadan eğitildiği için `SRM_RandomForest` tarafından ayırt edilebiliyor (`AUC = 0.9838`); Colab'da `with_gan_srm` çalıştırılarak düşüş miktarı ölçülecek.
4. **H3 Gerçek Ekran-Kamera Verisi:** Henüz 2 ayrı fiziksel telefonla (`>= 300` gerçek monitör fotoğrafı) ince ayar yapılmadı; altyapısı Web Arayüzü 4. Sekmede hazır.

---

## 5. Gelecek Adımlar — Yeni Modüller ve Akademik Tamamlama Planı

Çekirdek filigranlama ve sızıntı tespit motorunun **11/11 canlı koşulda ve 40/40 birim testinde** çalıştığı doğrulandıktan sonraki yol haritası:

1. **Sınav Dağıtım Modülü (Okul / Fakülte Kullanımı):**
   - Tek şablon sınav PDF/görselini ve öğrenci listesini (Öğrenci No, Ad-Soyad, Grup/Salon) alıp her öğrenciye özel benzersiz `session_id` gömen toplu paketleyici.
   - Çıktı: Öğrenci bazlı filigranlı PDF/PNG sınav kitapçıkları (`ZIP`) + öğrenci eşleştirme tablosu. Sınav sonrası sızdırılan veya üzerine çözüm karalanmış fotoğraf yüklendiğinde **"Hangi öğrencinin kağıdı?"** doğrudan ekrana gelecek.
2. **Kurumsal Belge Dağıtım & PC İzleme Modülü (Şirket / Kurum Kullanımı):**
   - Kurumdaki cihaz/personel envanteri (Personel Adı, Departman, Bilgisayar/PC Adı, Yerel IP / Cihaz Kimliği, İndirme/Görüntüleme Zamanı).
   - **"Bu gizli dosya hangi PC'lere gitmiş?"** haritası + güvenli indirme bağlantısı üretimi; her indirilen kopyaya o PC+kullanıcıya özgü görünmez filigran mühürlenmesi ve sızıntı tespitinde doğrudan PC + kullanıcı kimliğinin çıkarılması.
3. **Akademik Kapanış (H3 + Colab Ablasyonları):**
   - Web Arayüzü 4. Sekmeden 2 telefonla (`phone_A` / `phone_B`) gerçek çekim toplama ve `finetune.py` çalıştırma.
   - Colab T4'te `notebooks/02_experiments_ablations_eval.ipynb` defterindeki `with_gan_srm`, `hidden_baseline`, `no_moire`, `no_ecc`, `unet_plan_b` ve FUNSD hücrelerini koşturup tez tablolarını (`runs/adversarial_eval/thesis_tables.tex`) tamamlama.
