"""Synthetic confidential institutional document generator with off-white paper calibration."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import Dataset

from ..coding.payload import encode_session_payload

_FONT_CANDIDATES = [
    # Windows fonts (with Turkish glyph support)
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\verdana.ttf",
    # Linux fonts (Colab / Ubuntu)
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]

_SPLIT_POOLS: dict[str, dict[str, list]] = {
    "train": {
        "institutions": [
            "ANADOLU SAVUNMA TEKNOLOJİLERİ A.Ş.",
            "KUZEY FİNANSAL DENETİM KURULU",
            "MERKEZ AR-GE VE SİBER GÜVENLİK DİREKTÖRLÜĞÜ",
            "MARMARA ENERJİ YATIRIM HOLDİNG",
        ],
        "classifications": [
            "GİZLİ — HİZMETE ÖZEL",
            "KURUM İÇİ — DAĞITIM YASAKTIR",
            "CONFIDENTIAL — INTERNAL ONLY",
        ],
        "topics": [
            "2026 Q4 Bütçe Revizyonu ve Tedarik Sözleşmesi",
            "Ağ Segmentasyonu ve Sıfır Güven Mimari Geçiş Planı",
            "Yeni Nesil Sensör Kalibrasyon Parametreleri",
            "Kurumsal Veri Sızıntısı Önleme (DLP) Denetim Raporu",
        ],
        "paragraphs": [
            (
                "Bu doküman yalnızca yetkili proje personeli ve denetim birimi tarafından görüntülenmek üzere "
                "hazırlanmıştır. Belge içeriğinin ekran görüntüsü alınması, fiziksel olarak çoğaltılması veya "
                "üçüncü taraflarla paylaşılması kurum içi bilgi güvenliği politikası uyarınca yasaktır."
            ),
            (
                "Üçüncü çeyrek saha testlerinde elde edilen gecikme, doğruluk ve bant genişliği ölçümleri "
                "Ek-B tablosunda özetlenmiştir. Kritik altyapı düğümlerinde yedeklilik oranı %99,95 hedefine "
                "ulaşmış olup kimlik doğrulama geçitlerinde donanım tabanlı anahtar rotasyonu devreye alınmıştır."
            ),
            (
                "Risk değerlendirme komitesi, tedarikçi erişimlerinin oturum bazlı izlenmesini ve her belge "
                "görüntüleme işleminin zaman damgalı erişim günlüğüne kaydedilmesini zorunlu kılmıştır. "
                "Anormal erişim örüntüleri SIEM korelasyon motoruna anlık olarak iletilmektedir."
            ),
            (
                "All cryptographic key material and incident response playbooks referenced herein are subject "
                "to mandatory quarterly review. Access sessions are logged with unique session identifiers "
                "and strict retention controls in accordance with corporate governance standards."
            ),
        ],
        "table_rows": [
            ("MOD-101", "Çekirdek Ağ Geçidi", "142.500 TL", "Onaylandı"),
            ("MOD-204", "Adli Günlük Sunucusu", "89.200 TL", "İncelemede"),
            ("MOD-309", "Donanım Güvenlik Modülü", "215.000 TL", "Kritik"),
            ("MOD-412", "Uç Nokta İzleme Ajanı", "64.800 TL", "Aktif"),
        ],
    },
    "val": {
        "institutions": [
            "ORION ENTERPRISE SECURITY LABS",
            "DELTA KRİPTOGRAFİ VE SİSTEM MÜHENDİSLİĞİ",
            "EGE TELEKOMÜNİKASYON ALTYAPI A.Ş.",
        ],
        "classifications": [
            "TİCARİ SIR — YETKİSİZ PAYLAŞILAMAZ",
            "RESTRICTED — AUDIT DIVISION",
            "HİZMETE ÖZEL — DOĞRULAMA",
        ],
        "topics": [
            "Stratejik Ortaklık ve Lisans Değerleme Özeti",
            "Olay Müdahale ve Adli Delil Muhafaza Prosedürü",
            "Bulut Depolama Şifreleme ve Anahtar Dağıtım Protokolü",
        ],
        "paragraphs": [
            (
                "Denetim ekibi tarafından gerçekleştirilen sızma testleri neticesinde tespit edilen yapılandırma "
                "iyileştirmeleri öncelik sırasına göre planlanmıştır. Tüm kimlik doğrulama belirteçleri "
                "donanım güvenlik modülleri üzerinde imzalanarak saklanmaktadır."
            ),
            (
                "Yedekleme merkezleri arasındaki veri replikasyonu uçtan uca kimlik doğrulamalı tüneller üzerinden "
                "yürütülmekte olup olası bağlantı kesintilerine karşı otomatik devralma senaryoları test edilmiştir. "
                "Servis seviyesi hedefleri haftalık izleme panellerinden takip edilmektedir."
            ),
            (
                "Quarterly vulnerability remediation tracking requires cryptographic verification of every firmware "
                "artifact prior to staging deployment. Telemetry archives are retained under dual-custody "
                "governance policies across isolated verification clusters."
            ),
        ],
        "table_rows": [
            ("VAL-601", "Anahtar Yönetim Kümesi", "174.000 TL", "Doğrulandı"),
            ("VAL-615", "Sertifika Otoritesi", "98.600 TL", "Aktif"),
            ("VAL-629", "Yedek İletişim Hattı", "52.300 TL", "Planlandı"),
        ],
    },
    "test": {
        "institutions": [
            "KARADENİZ YAZILIM VE SAVUNMA ENSTİTÜSÜ",
            "AKDENİZ FİNANSAL TEKNOLOJİLER GRUBU",
            "ATLAS SİBER DAYANIKLILIK MERKEZİ",
        ],
        "classifications": [
            "ÇOK GİZLİ — SINIRLI DAĞITIM",
            "STRICTLY CONFIDENTIAL — NO COPY",
            "ÖZEL DENETİM KAYDI — SINIFLANDIRILMIŞ",
        ],
        "topics": [
            "Otonom Uçuş Kontrol Yazılımı Doğrulama Raporu",
            "Bankacılık Çekirdek Veri Tabanı Geçiş Planı",
            "Kuantum Sonrası Kriptografi Uyum Yol Haritası",
        ],
        "paragraphs": [
            (
                "Nihai kabul testlerinde ölçülen uçtan uca gecikme değerleri belirlenen tolerans eşiklerinin "
                "altında kalmıştır. Kurum içi belge dağıtım kanalları yalnızca yetkili terminallerden "
                "görüntüleme izni verecek şekilde sınırlandırılmıştır."
            ),
            (
                "Adli bilişim inceleme prosedürü gereğince şüpheli görsellerin ham bayt özetleri değiştirilmeden "
                "kayıt altına alınır ve perspektif düzeltme sonrası çoklu blok oylamasıyla oturum doğrulaması "
                "gerçekleştirilir. Yanlış suçlama olasılığı istatistiksel olarak sınırlandırılmıştır."
            ),
            (
                "Independent verification benchmarks confirm deterministic recovery across heterogeneous display "
                "panels and mobile optics. Chain-of-custody records bind cryptographic hashes with calibrated "
                "confidence indicators for investigative review."
            ),
        ],
        "table_rows": [
            ("TST-801", "Optik Doğrulama Modülü", "131.900 TL", "Testte"),
            ("TST-814", "Zaman Damgası Sunucusu", "76.400 TL", "Aktif"),
            ("TST-827", "Adli Arşiv Düğümü", "194.200 TL", "Onaylandı"),
        ],
    },
}

_INSTITUTIONS = [x for s in _SPLIT_POOLS.values() for x in s["institutions"]]
_CLASSIFICATIONS = [x for s in _SPLIT_POOLS.values() for x in s["classifications"]]
_TOPICS = [x for s in _SPLIT_POOLS.values() for x in s["topics"]]
_PARAGRAPHS = [x for s in _SPLIT_POOLS.values() for x in s["paragraphs"]]
_TABLE_ROWS = [x for s in _SPLIT_POOLS.values() for x in s["table_rows"]]


def discover_fonts() -> list[str]:
    """Return existing TrueType font paths on the current OS."""
    return [p for p in _FONT_CANDIDATES if Path(p).is_file()]


def _load_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


class SyntheticDocumentGenerator:
    """Generates realistic off-white institutional document pages and 256x256 blocks."""

    def __init__(self, off_white_min: int = 242, off_white_max: int = 250) -> None:
        self.off_white_min = off_white_min
        self.off_white_max = off_white_max
        self.fonts = discover_fonts()
        if len(self.fonts) >= 3:
            self.split_fonts = {
                "train": self.fonts[0::3],
                "val": self.fonts[1::3],
                "test": self.fonts[2::3],
                "all": self.fonts,
            }
        else:
            self.split_fonts = {"train": self.fonts, "val": self.fonts, "test": self.fonts, "all": self.fonts}

    def _wrap_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.ImageFont,
        max_width: int,
    ) -> list[str]:
        words = text.split()
        lines: list[str] = []
        current: list[str] = []
        for word in words:
            candidate = " ".join([*current, word])
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if (bbox[2] - bbox[0]) <= max_width or not current:
                current.append(word)
            else:
                lines.append(" ".join(current))
                current = [word]
        if current:
            lines.append(" ".join(current))
        return lines

    def generate_page(
        self,
        seed: int = 0,
        width: int = 1024,
        height: int = 1536,
        title: str | None = None,
        classification: str | None = None,
        institution: str | None = None,
        body_paragraphs: Sequence[str] | None = None,
        doc_code: str | None = None,
        split: str = "all",
        theme: str = "off_white",
    ) -> Image.Image:
        """Render a synthetic institutional document page in off_white, pure_white, dark_mode, or aged_textured."""
        rng = random.Random(seed)
        theme_key = (theme or "off_white").lower()
        if theme_key == "pure_white":
            bg_val = rng.randint(253, 255)
            bg_color = (bg_val, bg_val, bg_val)
            ink = (rng.randint(15, 32), rng.randint(18, 36), rng.randint(24, 42))
            muted = (90, 98, 112)
            accent = rng.choice([(165, 28, 36), (26, 68, 128), (30, 100, 72)])
            rule_color = (180, 186, 196)
            header_fill = (232, 236, 242)
            alt_row_fill = (bg_color[0] - 6, bg_color[1] - 6, bg_color[2] - 5)
        elif theme_key == "dark_mode":
            bg_val = rng.randint(22, 34)
            bg_color = (bg_val, bg_val + 2, bg_val + 6)
            ink = (rng.randint(215, 240), rng.randint(220, 244), rng.randint(228, 248))
            muted = (150, 162, 180)
            accent = rng.choice([(110, 180, 250), (120, 220, 175), (245, 130, 130)])
            rule_color = (70, 78, 92)
            header_fill = (44, 50, 62)
            alt_row_fill = (bg_val + 6, bg_val + 8, bg_val + 12)
        elif theme_key == "aged_textured":
            bg_color = (rng.randint(216, 234), rng.randint(202, 220), rng.randint(176, 196))
            ink = (rng.randint(24, 44), rng.randint(22, 40), rng.randint(18, 34))
            muted = (96, 88, 76)
            accent = rng.choice([(145, 38, 36), (38, 72, 118), (44, 96, 68)])
            rule_color = (165, 152, 132)
            header_fill = (205, 192, 168)
            alt_row_fill = (bg_color[0] - 8, bg_color[1] - 8, bg_color[2] - 8)
        else:
            bg_val = rng.randint(self.off_white_min, self.off_white_max)
            bg_color = (
                max(self.off_white_min, min(self.off_white_max, bg_val + rng.randint(-1, 1))),
                max(self.off_white_min, min(self.off_white_max, bg_val)),
                max(self.off_white_min, min(self.off_white_max, bg_val + rng.randint(-2, 1))),
            )
            ink = (rng.randint(15, 32), rng.randint(18, 36), rng.randint(24, 42))
            muted = (90, 98, 112)
            accent = rng.choice([(165, 28, 36), (26, 68, 128), (30, 100, 72)])
            rule_color = (180, 186, 196)
            header_fill = (228, 232, 238)
            alt_row_fill = (bg_color[0] - 5, bg_color[1] - 5, bg_color[2] - 4)

        img = Image.new("RGB", (width, height), bg_color)
        draw = ImageDraw.Draw(img)

        pool_key = split if split in _SPLIT_POOLS else "all"
        font_pool = self.split_fonts.get(pool_key, self.fonts)
        font_path = rng.choice(font_pool) if font_pool else None
        font_title = _load_font(font_path, 30)
        font_sub = _load_font(font_path, 22)
        font_body = _load_font(font_path, 20)
        font_small = _load_font(font_path, 16)

        # Use theme colors initialized above

        margin_x = rng.randint(64, 96)
        usable_w = width - 2 * margin_x
        y = 56

        if pool_key in _SPLIT_POOLS:
            pool = _SPLIT_POOLS[pool_key]
            cls_pool = pool["classifications"]
            inst_pool = pool["institutions"]
            topic_pool = pool["topics"]
            para_pool = pool["paragraphs"]
            row_pool = pool["table_rows"]
        else:
            cls_pool = _CLASSIFICATIONS
            inst_pool = _INSTITUTIONS
            topic_pool = _TOPICS
            para_pool = _PARAGRAPHS
            row_pool = _TABLE_ROWS

        cls_text = classification or rng.choice(cls_pool)
        inst_text = institution or rng.choice(inst_pool)
        topic_text = title or rng.choice(topic_pool)
        code_text = doc_code or f"DOC-{rng.randint(1000, 9999)}-TR"

        # Classification banner
        draw.rectangle([margin_x, y, width - margin_x, y + 36], outline=accent, width=2)
        draw.text((margin_x + 14, y + 7), cls_text, fill=accent, font=font_small)
        draw.text((width - margin_x - 165, y + 7), code_text, fill=muted, font=font_small)
        y += 58

        # Institution & Title
        draw.text((margin_x, y), inst_text, fill=muted, font=font_small)
        y += 28
        for line in self._wrap_text(draw, topic_text, font_title, usable_w):
            draw.text((margin_x, y), line, fill=ink, font=font_title)
            y += 38
        y += 6
        draw.line([margin_x, y, width - margin_x, y], fill=rule_color, width=2)
        y += 24

        # Metadata strip
        meta_line = (
            f"Tarih: {rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.2026   |   "
            f"Birim: Bilgi Güvenliği   |   Sürüm: v{rng.randint(1, 4)}.{rng.randint(0, 9)}"
        )
        draw.text((margin_x, y), meta_line, fill=muted, font=font_small)
        y += 38

        # Paragraphs & sections
        paras = list(body_paragraphs) if body_paragraphs else rng.sample(para_pool, k=len(para_pool))
        layout_style = rng.choice(["report", "memo", "table_heavy"])

        for idx, p_text in enumerate(paras):
            if y > height - 280:
                break
            if idx == 0 or layout_style != "memo":
                draw.text((margin_x, y), f"{idx + 1}. Bölüm — Teknik Değerlendirme", fill=ink, font=font_sub)
                y += 32
            for line in self._wrap_text(draw, p_text, font_body, usable_w):
                if y > height - 150:
                    break
                draw.text((margin_x, y), line, fill=ink, font=font_body)
                y += 29
            y += 18

            # Insert bullet list after first paragraph
            if idx == 0 and y < height - 420:
                bullets = [
                    "• Oturum kimliği her görüntüleme oturumunda sunucu tarafından benzersiz atanır.",
                    "• Sayfa bütünlüğü ve erişim günlükleri SHA-256 özetleri ile doğrulanır.",
                    "• Şüpheli ekran fotoğrafları 4-köşe perspektif düzeltmesiyle analiz edilir.",
                ]
                for b in bullets:
                    for bline in self._wrap_text(draw, b, font_body, usable_w - 24):
                        draw.text((margin_x + 18, y), bline, fill=ink, font=font_body)
                        y += 28
                y += 16

            # Insert structured table after second paragraph
            if idx == 1 and y < height - 340:
                col_w = [130, 320, 170, usable_w - 620]
                headers = ["Kod", "Bileşen / Kalem", "Tahmini Tutar", "Durum"]
                row_h = 34
                x_cur = margin_x
                draw.rectangle([margin_x, y, width - margin_x, y + row_h], fill=header_fill, outline=rule_color)
                for h_txt, cw in zip(headers, col_w):
                    draw.text((x_cur + 8, y + 7), h_txt, fill=ink, font=font_small)
                    x_cur += cw
                y += row_h
                rows = rng.sample(row_pool, k=min(4, len(row_pool)))
                for r_idx, row in enumerate(rows):
                    if y + row_h > height - 140:
                        break
                    fill_c = bg_color if r_idx % 2 == 0 else alt_row_fill
                    draw.rectangle([margin_x, y, width - margin_x, y + row_h], fill=fill_c, outline=rule_color)
                    x_cur = margin_x
                    for cell, cw in zip(row, col_w):
                        draw.text((x_cur + 8, y + 7), cell, fill=ink, font=font_small)
                        x_cur += cw
                    y += row_h
                y += 24

        # Footer & signature block
        footer_y = height - 96
        draw.line([margin_x, footer_y, width - margin_x, footer_y], fill=rule_color, width=1)
        draw.text(
            (margin_x, footer_y + 16),
            f"{cls_text} | Kurmaca Test Belgesi — Adli Filigran Prototipi",
            fill=muted,
            font=font_small,
        )
        draw.text((width - margin_x - 110, footer_y + 16), "Sayfa 1 / 1", fill=muted, font=font_small)
        if theme_key == "aged_textured":
            np_rng = np.random.default_rng(seed + 777)
            arr = np.asarray(img, dtype=np.float32) + np_rng.normal(0.0, 4.5, size=(height, width, 3)).astype(np.float32)
            return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))
        return img

    @staticmethod
    def sample_theme_for_seed(seed: int) -> str:
        """Deterministically sample a visual document theme (65% off_white, 15% pure_white, 10% dark_mode, 10% aged_textured)."""
        p = random.Random(seed ^ 0x5A17).random()
        if p < 0.65:
            return "off_white"
        if p < 0.80:
            return "pure_white"
        if p < 0.90:
            return "dark_mode"
        return "aged_textured"

    def extract_blocks(
        self,
        page_img: Image.Image,
        tile_size: int = 256,
        max_blocks: int = 16,
        rng: random.Random | None = None,
    ) -> list[Image.Image]:
        """Extract 256x256 blocks prioritizing text/edge diversity plus flat margin tiles."""
        if rng is None:
            rng = random.Random(0)
        w, h = page_img.size
        if w < tile_size or h < tile_size:
            resized = page_img.resize((max(w, tile_size), max(h, tile_size)), Image.Resampling.BICUBIC)
            return [resized.crop((0, 0, tile_size, tile_size))]

        arr = np.asarray(page_img, dtype=np.float32)
        candidates: list[tuple[float, int, int]] = []
        step = tile_size // 2
        for top in range(0, h - tile_size + 1, step):
            for left in range(0, w - tile_size + 1, step):
                patch = arr[top : top + tile_size, left : left + tile_size]
                # Measure text/ink density via local std and dark-pixel ratio
                std = float(patch.std())
                candidates.append((std, left, top))

        candidates.sort(key=lambda x: x[0], reverse=True)
        n_text = max(1, int(max_blocks * 0.8))
        n_flat = max(0, max_blocks - n_text)

        top_pool = candidates[: max(n_text * 2, len(candidates) // 2)]
        low_pool = candidates[max(1, len(candidates) // 2) :]

        chosen: list[tuple[float, int, int]] = []
        if top_pool:
            chosen.extend(rng.sample(top_pool, k=min(n_text, len(top_pool))))
        if n_flat > 0 and low_pool:
            chosen.extend(rng.sample(low_pool, k=min(n_flat, len(low_pool))))

        while len(chosen) < min(max_blocks, len(candidates)):
            c = rng.choice(candidates)
            if c not in chosen:
                chosen.append(c)

        return [page_img.crop((left, top, left + tile_size, top + tile_size)) for _, left, top in chosen[:max_blocks]]

    def generate_dataset_to_disk(
        self,
        output_dir: str | Path,
        num_pages: int = 100,
        blocks_per_page: int = 16,
        split: tuple[float, float, float] = (0.8, 0.1, 0.1),
        tile_size: int = 256,
        seed: int = 42,
        multi_domain: bool = False,
    ) -> dict[str, int]:
        """Generate synthetic pages, split at PAGE level, then save 256x256 blocks."""
        out = Path(output_dir)
        rng = random.Random(seed)
        page_indices = list(range(num_pages))
        rng.shuffle(page_indices)

        n_train = max(1, int(num_pages * split[0]))
        n_val = max(1, int(num_pages * split[1])) if num_pages >= 3 else 0
        split_map = {
            "train": page_indices[:n_train],
            "val": page_indices[n_train : n_train + n_val],
            "test": page_indices[n_train + n_val :],
        }
        if not split_map["test"] and num_pages >= 3:
            split_map["test"] = [split_map["val"].pop()]

        counts: dict[str, int] = {}
        for split_name, indices in split_map.items():
            split_dir = out / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            block_counter = 0
            for p_idx in indices:
                p_seed = seed * 10007 + p_idx
                theme = self.sample_theme_for_seed(p_seed) if (multi_domain and split_name == "train") else "off_white"
                page = self.generate_page(seed=p_seed, split=split_name, theme=theme)
                blocks = self.extract_blocks(
                    page,
                    tile_size=tile_size,
                    max_blocks=blocks_per_page,
                    rng=random.Random(seed * 31337 + p_idx),
                )
                for b_idx, blk in enumerate(blocks):
                    blk.save(split_dir / f"page_{p_idx:05d}_blk_{b_idx:02d}.png")
                    block_counter += 1
            counts[split_name] = block_counter

        meta = {
            "seed": seed,
            "num_pages": num_pages,
            "blocks_per_page": blocks_per_page,
            "tile_size": tile_size,
            "off_white_range": [self.off_white_min, self.off_white_max],
            "disjoint_content_pools": True,
            "split_block_counts": counts,
        }
        with open(out / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return counts


class SyntheticDocBlockDataset(Dataset):
    """PyTorch Dataset yielding (image_tensor [3,H,W], codeword_96 [96], session_id)."""

    def __init__(
        self,
        root_dir: str | Path | None = None,
        split: str = "train",
        on_the_fly: bool = False,
        length: int = 512,
        tile_size: int = 256,
        off_white_min: int = 242,
        off_white_max: int = 250,
        seed: int = 42,
        use_ecc: bool = True,
        multi_domain: bool = False,
    ) -> None:
        self.split = split
        self.on_the_fly = on_the_fly
        self.length = length
        self.tile_size = tile_size
        self.seed = seed
        self.use_ecc = use_ecc
        self.multi_domain = multi_domain
        self.generator = SyntheticDocumentGenerator(off_white_min=off_white_min, off_white_max=off_white_max)
        self.files: list[Path] = []

        if not on_the_fly:
            if root_dir is None:
                raise ValueError("root_dir must be provided when on_the_fly=False")
            split_dir = Path(root_dir) / split
            self.files = sorted(split_dir.glob("*.png"))
            if not self.files:
                raise FileNotFoundError(f"No PNG blocks found in {split_dir}")

    def __len__(self) -> int:
        return self.length if self.on_the_fly else len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        if self.on_the_fly:
            split_offset = {"train": 0, "val": 100_000, "test": 200_000}.get(self.split, 300_000)
            page_seed = self.seed + split_offset + (idx // 8)
            theme = (
                self.generator.sample_theme_for_seed(page_seed)
                if (self.multi_domain and self.split == "train")
                else "off_white"
            )
            page = self.generator.generate_page(seed=page_seed, split=self.split, theme=theme)
            blocks = self.generator.extract_blocks(
                page,
                tile_size=self.tile_size,
                max_blocks=8,
                rng=random.Random(page_seed * 97),
            )
            img = blocks[idx % len(blocks)]
        else:
            img = Image.open(self.files[idx]).convert("RGB")
            if img.size != (self.tile_size, self.tile_size):
                img = img.resize((self.tile_size, self.tile_size), Image.Resampling.BICUBIC)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        if self.split == "train":
            session_id = random.randint(1, (1 << 24) - 1)
            # Train on i.i.d. uniform random 96-bit vectors to prevent ECC parity correlation plateaus
            codeword = np.random.randint(0, 2, size=96, dtype=np.uint8)
        else:
            rng = random.Random(self.seed * 7919 + idx)
            session_id = rng.randint(1, (1 << 24) - 1)
            if self.use_ecc:
                codeword = encode_session_payload(session_id)
            else:
                rng_raw = np.random.default_rng(session_id)
                codeword = rng_raw.integers(0, 2, size=96, dtype=np.uint8)

        msg_tensor = torch.from_numpy(codeword.astype(np.float32))
        return img_tensor, msg_tensor, session_id
