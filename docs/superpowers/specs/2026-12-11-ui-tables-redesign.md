# UI & Tables Redesign Spec: Adli Belge Filigran & Sızıntı İzleme Sistemi

**Tarih:** 2026-12-11
**Kapsam:** `DESIGN.md`, `src/forensic_watermark/server/static/index.html`, `styles.css`, `app.js`, `src/forensic_watermark/server/app.py` (1 satır FUNSD özeti), `tests/test_adversarial_and_xai.py`.

## Amaç ve Problem Tanımı

Mevcut arayüzde 7 sekme çalışıyor olsa da tablo ve kayıt girişi tarafında okunabilirlik sorunları bulunuyor:
1. **Sıkışık yan yana tablolar:** Sekme 3 (`Delil Zinciri` + `Erişim Günlüğü`) ve Sekme 5 (`Saldırı Tablosu` + `Meta-Doğrulayıcı` + `Steganaliz`) 2 sütun içine sıkıştırıldığı için satırlar kırılıyor ve tarama zorlaşıyor.
2. **Dar liste girişleri:** Sınav öğrenci listesi ve Kurumsal PC listesinde 4 input tek satıra sığdırıldığı için kutular daralıyor ve satır silme düğmesi eksik kalıyor.
3. **Ham geliştirici metinleri:** `onnx`, `2026-12-11T11:04:00Z` gibi ham değerler kullanıcı dostu Türkçe etiketlere dönüştürülmüyor; `50 Sayfa Gerçek FUNSD` dış doğrulama sonuçları Sekme 5'te yer almıyor.
4. **Filtreleme ve sıralama eksikliği:** Tablolarda durum/grup/motor filtre hapları, sütun sıralama (`aria-sort`), canlı satır sayacı ve belirgin sayısal çubuklar (`.cell-meter`) eksik.

## Değerlendirilen Yaklaşımlar ve Seçim

- **Seçenek A (Editorial Warm Studio):** Sıcak arşiv kağıdı + okunaklı serif başlıklar.
- **Seçenek B (Crisp Corporate SaaS / Stripe Ledger Precision):** Yüksek veri yoğunluğunda jilet gibi tablolar, durum noktaları, satır içi metrik çubukları, sıralanabilir başlıklar.
- **Seçenek C (Dark Console):** Yalnızca koyu teknik görünüm.
- **Seçilen Sentez:** **Editorial Archival Desk + Crisp Ledger Precision** (`Light #F5F2EB` arşiv kağıdı varsayılan + `Dark #111418` karanlık oda teması; `#FFFFFF` yüksek netlikli tablo/kart yüzeyleri).

## Kesin Kısıtlar (Global Constraints)

1. Mevcut tüm `id` ve API sözleşmeleri korunacak (hiçbir işlev bozulmayacak).
2. `antislop-ai` Sert Kapılar: Arayüz metinlerinde ve JS kullanıcı mesajlarında tek bir uzun tire (`—`) bulunmayacak; uydurma istatistik eklenmeyecek; çalışan her kontrol gerçek aksiyon üretecek.
3. WCAG 2.2 AA Kontrast: Normal metin `>= 4.5:1`, büyük metin ve kontrol kenarlıkları `>= 3.0:1` matematiksel olarak doğrulanacak.
4. Mobil uyumluluk (`<= 740px`, `740–1120px`, `> 1120px`), `44px` minimum dokunma hedefi, yatay taşma olmayacak.
5. Tüm tablo verileri gerçek backend uç noktalarından (`/api/custody`, `/api/logs`, `/api/academic/summary`, `/api/exams/distributions`, `/api/corporate/distributions`, `/api/h3/manifest`) gelecek.
