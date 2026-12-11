# DESIGN.md: Belge Sızıntı Takip Sistemi

**Design Read:** Reading this as: Adli Belge Filigran & Sızıntı İzleme Çalışma Masası for kurum yöneticileri, sınav gözetmenleri ve adli bilişim uzmanları, in an Editorial Archival Desk + Crisp Ledger Precision style, dial `ENERGY 2 / RHYTHM 2 / MOTION 2`.

Dial: `ENERGY 2 / RHYTHM 2 / MOTION 2`

---

## 1. Visual Theme & Atmosphere

- **Archetype:** Physical archival forensic inspection desk paired with crisp financial-grade audit ledgers.
- **Atmosphere:** Calm, trustworthy, and non-theatrical. Warm archival paper prevents sterile flatness while elevated pure-white cards and ledger tables provide effortless scanning for both non-technical exam proctors and forensic examiners.
- **Identity Motif:**
  - Corner crop-registration hairline brackets (`┌ ┐ └ ┘`) framing every document stage (`.reg-frame`).
  - Solid vermilion stamp seal (`#A61C14`) reserved for primary forensic triggers, active navigation indicators, and seal badges.

---

## 2. Color Palette & Semantic Roles

All text and UI pairs are verified via `antislop-human/scripts/contrast-check.py` (`>= 4.5:1` text, `>= 3.0:1` UI borders/controls).

### Light Theme (Default: Archival Dossier Paper + Crisp Ledger)
| Token | Hex | Role | Contrast Reference |
|---|---|---|---|
| `--bg` | `#F5F2EB` | Main archival paper workspace canvas | Base canvas |
| `--surface` | `#FFFFFF` | Pure crisp card and table row surface | Card & table base |
| `--surface-subtle` | `#EDE8DC` | Recessed table head, toolbars, metric boxes | Secondary surface |
| `--surface-hover` | `#F7F4EC` | Subtle table row hover & interactive highlight | Row hover |
| `--border` | `#D8D1C3` | Subtle 1px hairline card and table gridlines | Structural hairline |
| `--border-control` | `#8E8677` | Interactive input, button, and active chip borders | `>= 3.4:1` boundary |
| `--text` | `#141923` | Primary ink (headings, names, values) | `>= 15.5:1` |
| `--text-secondary` | `#2C3442` | Secondary labels and table column headers | `>= 11.4:1` |
| `--text-muted` | `#4A5260` | Subtitles, hints, helper captions | `>= 7.1:1` |
| `--accent` | `#A61C14` | Primary Forensic Vermilion Seal CTA | `#FFF` text `7.51:1` |
| `--accent-hover` | `#85150F` | Primary CTA hover press state | Deep vermilion |
| `--accent-ink` | `#A61C14` | Active tabs, links, text highlights | `7.78:1` on `#FFF` |
| `--accent-soft` | `#FCECEB` | Active chip / selected scenario soft fill | Warm rose wash |
| `--ok` / `--ok-bg` | `#0D5E42` / `#E6F4EE` | Verified match, clean recovery, active meter | `>= 6.8:1` |
| `--warn` / `--warn-bg` | `#8F4A00` / `#FFF4E5` | Pending status, partial/annotated verification | `>= 6.1:1` |
| `--danger` / `--danger-bg` | `#991B1B` / `#FDECEC` | No watermark detected, tampering, destructive action | `>= 7.2:1` |

### Dark Theme (Darkroom Inspection Table)
| Token | Hex | Role |
|---|---|---|
| `--bg` | `#111418` | Darkroom ambient canvas |
| `--surface` | `#1A1E25` | Inspection card & table row surface |
| `--surface-subtle` | `#232833` | Recessed `thead`, toolbars, nested drawers |
| `--surface-hover` | `#262C38` | Table row hover fill |
| `--border` | `#2E3544` | Hairline divider & gridline |
| `--border-control` | `#6E7787` | Control & button boundary |
| `--text` | `#F2EFE9` | Warm off-white primary ink |
| `--text-secondary` | `#D7DCE5` | Secondary ink |
| `--text-muted` | `#A9B1BE` | Muted metadata & subtitles |
| `--accent` / `--accent-ink` | `#B8231B` / `#F06458` | CTA button fill / high-contrast darkroom ink |
| `--ok` / `--warn` / `--danger` | `#34D399` / `#FBBF24` / `#FB7185` | High-legibility darkroom status inks |

---

## 3. Typography Rules

- **Numeric Discipline:** Apply `font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;` across all KPI values, table numbers (`.num`), dates, and metric cells so columns align cleanly down to every digit.

| Role / Scale | Font Family | Size | Weight | Line Height | Letter Spacing | Usage Notes |
|---|---|---|---|---|---|---|
| **Brand Title (H1)** | `Newsreader` | `clamp(1.2rem, 1.8vw, 1.45rem)` | `700` | `1.2` | `-0.015em` | Header authority anchor |
| **Card & Ledger Heading (H2)** | `Newsreader` | `clamp(1.08rem, 1.3vw, 1.28rem)` | `700` | `1.25` | `-0.01em` | Section & table titles |
| **Verdict Headline (H3)** | `Newsreader` | `17px` | `700` | `1.25` | `-0.01em` | Match / mismatch verdicts |
| **KPI Hero Value** | `IBM Plex Sans` | `22px` | `700` | `1.15` | `-0.02em` | Short top-line metric + `tnum` |
| **Body & Controls** | `IBM Plex Sans` | `14px` (`13.5px` inputs) | `400 / 600` | `1.55` | `normal` | Native Turkish diacritics (`ğ, ş, ı, İ, ö, ü, ç`) |
| **Table Column Head (`th`)** | `IBM Plex Sans` | `12px` | `600` | `1.3` | `0.015em` | Calm readable labels, clickable sort indicator |
| **Primary Table Cell** | `IBM Plex Sans` | `13.5px` | `600` | `1.4` | `normal` | Person, attack scenario, or document name |
| **Secondary Table Cell** | `IBM Plex Sans` | `12px` | `400` | `1.4` | `normal` | Department, subtitle, metadata line |
| **Hashes & Identifiers** | `IBM Plex Mono` | `12px` | `400 / 600` | `1.4` | `normal` | Session `#ID`, IP, SHA-256, numerical columns |

---

## 4. Data Table & Ledger Grammar

1. **Full-Width Ledger Stacking:** Wide operational and academic tables (Custody History, Access Logs, 50-Page FUNSD Benchmark, Adversarial Comparison, 7-Model Meta-Verifier, Steganalysis) NEVER squeeze side-by-side into 50% columns. Each owns a full-width `.card` container stacked cleanly with `20px` vertical rhythm.
2. **Integrated Toolbar (`.table-toolbar`):** Lives inside the card directly above `.table-wrap`: search input on the left, single-click filter pills (`.filter-pills`) + live count badge (`.count-pill`) on the right.
3. **Sticky Recessed Header:** `thead th` sits on `--surface-subtle` with a `1px solid var(--border)` rule and `12px 14px` cell breathing room.
4. **Interactive Sorting:** Clickable `th.sortable` buttons expose `aria-sort="none|ascending|descending"` and directional visual arrows only inside active sort headers.
5. **Dual-Line Semantic Cells:** Pair `.cell-primary` (bold name or file) above `.cell-sub` (department, course room, timestamp) instead of splitting minor metadata into excessive narrow columns.
6. **Inline Data Meters (`.cell-meter`):** Quantitative percentages, F1 scores, and AUC metrics display a sleek horizontal progress bar (`4px` height) beside tabular numerals so visual comparison requires zero mental math.
7. **Status Chips with Leading Dot (`.status-chip`):** Compact tinted badges with a `6px` semantic dot differentiate states at a glance without noisy neon fills.
8. **Human-Readable Formatting:** Render ISO timestamps as clean Turkish timestamps (`11 Ara 2026, 14:15`) and engine keys as Turkish labels (`Yapay Zeka (ONNX)`, `Klasik (DWT-DCT)`).

---

## 5. Component Stylings

- **Ledger Cards (`.card`):** `1px solid var(--border)`, `10px` radius, `20px` padding, subtle border shadow only on primary decision cards (`.card-elevated`).
- **Page Banners & Quick Guide (`.page-banner`, `#quickGuidePanel`):** Every tab begins with a 1-line Turkish plain-language purpose banner, supported by a toggleable topbar `Nasıl Kullanılır?` quick-orientation drawer with 4 scenario jump cards.
- **Horizontal Steppers & Sub-Tabs (`.stepper`, `.subtabs`):** Multi-step workflows (`viewer`, `capture`, `exams`, `corporate`, live `analyze` flow) divide work into clear 3-step wizards (`Adım 1 -> Adım 2 -> Adım 3`) and switchable sub-tabs so pages stay focused with zero endless scrolling.
- **Paginated Draft & Operational Ledgers (`.quick-add-bar`, `.pagination-bar`):** Student (`examDraftStudents`) and PC (`corpDraftRecipients`) preparation lists scale cleanly to 100-1,000+ rows using CSV/Excel import + a 1-line Quick-Add bar + `8` rows/page paginated tables (`Sil` per row), and all operational tables paginate cleanly (`10` rows/page).
- **Buttons:** Rounded `6px` (`--radius-md`), minimum `40px` height (`44px` on mobile), crisp tactile hover (`1px` surface tint) and active press (`1px` Y-shift).
- **Collapsible Technical Drawers (`.tech-drawer`):** Isolate deep forensic fields (`log10(LR)`, `PFA`, BCH error counts, engine overrides) behind clear disclosure drawers so non-technical users see clean decisions first.

---

## 6. Layout & Spacing System

- Max workspace width: `1520px` centered with `24px` horizontal padding.
- Interactive studio grids (Tabs 1, 2, 4, 6, 7) pair a focused control rail (`420px–450px` left, `330px` + `410px` on 3-col analyzer) with an expansive document preview or wide tracking ledger (`minmax(0, 1fr)`).
- Analytics and History tabs (Tabs 3 and 5) lead with a 4-column KPI strip followed by stacked full-width ledger cards (`20px` gap).

---

## 7. Depth, Elevation & Borders

- Rely primarily on `1px` tonal borders and subtle surface contrast (`#FFFFFF` card over `#F5F2EB` paper) rather than heavy drop shadows.
- Glassmorphism is restricted exclusively to `#scanOverlay` while forensic decoding is actively executing.

---

## 8. Responsive Breakpoints

- **Desktop (`> 1120px`):** Full 2-col and 3-col studio layouts + 4-up KPI cards.
- **Tablet / Compact Laptop (`740px – 1120px`):** 2-column reflow for analyzer & 2-up KPI strip; roster grids remain crisp 2x2.
- **Mobile (`<= 740px`):** Single-column flow, `44px` minimum tap targets on all buttons, pills, tabs, and inputs; tables scroll cleanly inside bounded `.table-wrap` without overflowing `body`.

---

## 9. Do's, Don'ts & Written Reasons (`R-31`)

- **Do:** Keep every control connected to real endpoints/state; pair numerical KPIs with 1-line `.metric-sub` context; test every theme color pair mathematically.
- **Don't:** Never use em dashes (`—`), unverified mock metrics, decorative arrows (`→`), purple gradients, or narrow 4-column form rows.
- **Why this combination?** Archival paper + vermilion stamps ground the forensic legal domain (`Proje Önerisi` chain of custody), while Stripe-grade full-width ledgers make large student/PC rosters and 7-model thesis benchmarks genuinely effortless to inspect and compare.
