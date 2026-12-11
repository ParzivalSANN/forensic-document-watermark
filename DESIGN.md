# DESIGN.md — Belge Sızıntı Takip Sistemi

**Design Read:** Reading this as: Adli Belge Filigran & Sızıntı İzleme Çalışma Masası for kurum yöneticileri, sınav gözetmenleri ve adli bilişim uzmanları, in an Editorial Archival Forensic Desk style (Light archival dossier paper default with a Darkroom Inspection toggle), dial `ENERGY 2 / RHYTHM 2 / MOTION 2`.

Dial: `ENERGY 2 / RHYTHM 2 / MOTION 2`

## Brand Identity & Visual Motif

- **Archetype:** Physical archival forensic inspection desk & printmaker registration table.
- **Identity Motif:** Corner crop-registration marks (`┌ ┐ └ ┘` hairline framing brackets in 1px muted ink) around document canvases, paired with solid vermilion stamp seals for forensic actions and findings.

## Palette (`R-29` — 2 cores + 1 deliberate accent)

All foreground/background pairs were verified mathematically with `antislop-human/contrast-check.py` to meet WCAG 2.2 AA (`>= 4.5:1` text, `>= 3.0:1` UI borders):

### Light Theme (Default — Archival Dossier Paper)
- `--bg`: `#F4F1EA` (warm archival paper canvas)
- `--surface`: `#FDFCF9` (crisp dossier card surface)
- `--surface-subtle`: `#EAE4D7` (secondary recessed band / table head)
- `--text`: `#141923` (`15.60:1` on canvas, `17.16:1` on surface)
- `--text-muted`: `#4A5260` (`6.98:1` on canvas, `7.67:1` on surface)
- `--border`: `#8E8677` (`3.51:1` non-text boundary contrast) / hairline `#C9C1B2`
- `--accent`: `#A61C14` (Forensic Vermilion Seal — `7.32:1` link on surface, `#FFFFFF` CTA `7.51:1`)
- `--ok`: `#0D5E42` (`7.59:1` on surface, `6.87:1` on `#E6F4EE`)
- `--warn`: `#8F4A00` (`6.14:1` on `#FFF4E5`)
- `--danger`: `#991B1B` (`7.28:1` on `#FDECEC`)

### Dark Theme (Darkroom Inspection Table)
- `--bg`: `#121418`
- `--surface`: `#1B1E24`
- `--surface-subtle`: `#242933`
- `--text`: `#F2EFE9` (`16.07:1` on canvas, `14.55:1` on surface)
- `--text-muted`: `#A9B1BE` (`8.53:1` on canvas, `7.73:1` on surface)
- `--border`: `#6E7787` (`3.70:1` non-text contrast) / hairline `#3A4150`
- `--accent`: `#F06458` (text accent `5.30:1`) / `#B8231B` (filled CTA button `#FFFFFF` `6.37:1`)
- `--ok`: `#34D399` (`8.68:1`)
- `--warn`: `#FBBF24` (`10.00:1`)
- `--danger`: `#FB7185` (`6.20:1`)

## Typography (`R-06`)

- **Headings / Forensic Verdicts:** `Newsreader` (authoritative editorial serif referencing printed legal dossiers and exam booklets)
- **UI Body & Controls:** `IBM Plex Sans` (high legibility for Turkish diacritics `ğ, ş, ı, İ, ö, ü, ç`)
- **Tabular Evidence Identifiers:** `IBM Plex Mono` (`font-variant-numeric: tabular-nums`) used strictly for session IDs, SHA-256 hashes, IP addresses, and numeric tables.

## Decisions With Written Reasons (`R-31`)

- **Why this color?** Archival warm paper (`#F4F1EA`) paired with darkroom mode avoids generic AI dark-neon templates while matching physical paper documents; the single vermilion accent (`#A61C14`) echoes physical forensic ink stamps and directs focus strictly to primary CTAs and verdict seals.
- **Why this layout?** Asymmetric 2-column and 3-column studio workspaces prioritize the interactive document/canvas inspection surface over narrow forms, collapsing smoothly across desktop (`> 1080px`), tablet (`640–1080px`), and phone (`< 640px`).
- **Why this typography?** Pairing editorial serif (`Newsreader`) for verdicts with `IBM Plex Sans` and `IBM Plex Mono` (`tabular-nums`) separates human decisions from machine hashes without using display monospace clichés.
- **Why this spacing?** Tight `12–16px` control density inside panels paired with `24px` structural canvas margins prevents crammed cards while fitting full evidence canvases above the fold.
- **Why use cards?** Solid `1px` bordered paper cards distinguish document previews, interactive corner selection, and custody tables on the archival desk without diffuse drop shadows (`R-12`).
- **Why use icons / registration marks?** Navigation tabs use stroke icons sized to match text weight, and document stages carry corner crop-marks reflecting physical print & camera alignment rather than decorative blobs (`R-04`, `R-22`).
- **Why motion (`MOTION 2`)?** Laser sweep runs exclusively while decoding is active (`R-19`), paired with the animated confidence arc gauge upon verdict reveal, all gated behind `prefers-reduced-motion: no-preference`.
