# Changelog

All notable changes to **ScanSieve** are documented in this file.

## [0.1.1] - 2026-11-27

### Added
- **Output Folder Organization Modes:** Added `folder_organization` presets (`preserve`, `preserve_by_date`, `by_date`, and `custom`) to the Export Drawer, REST API (`ExportProfile`), and CLI (`--folder-mode`). **Preserve input folder structure** is now selected by default so nested film-roll subfolders mirror cleanly while capture dates remain embedded in EXIF and XMP metadata.
- **Responsive High-DPI / 4K UI Scaling:** Converted fixed pixel layout sizing in the web UI (`styles.css`) to viewport-bounded `rem` scaling (`13px` baseline at 1080p scaling smoothly up to 1440p, ultrawide, and 4K displays) and added proportional DPI scaling to canvas crop handles, overlays, and split-view dividers (`canvas.js`).

### Fixed
- **Border Crop Edge Defects:** Tightened outer strip border sampling in `geometry.py`, increased `DEFAULT_INSET_PCT` slightly (`0.0085` -> `0.013`), and added narrow (`1–3 px`) bright/dark scanner-lip bevel halo trimming immediately inside detected borders so thin edge slivers are cleanly removed while keeping dark-sky overcrop protection intact.
- **Export Scope Default & Atomic Master/Viewing Commits:**
  - The Export Drawer now defaults Export Scope to **Approved only** (`approved`) rather than auto-switching to `Current selection` when a card is highlighted, disables `Current selection (0)` when empty, and never persists transient `selection` scope into saved export defaults.
  - Export writes in `writer.py` now stage both the 16-bit TIFF archival master and sRGB viewing copy to temporary files before atomically replacing destinations together, preventing orphaned `.tif` files without matching `.jpg` viewing copies if an error occurs, and guarding JPEG APP1 metadata bounds.

## [0.1.0] - 2026-11-26

### Added
- Initial open-source (`AGPL-3.0-or-later`) release of ScanSieve.
- Read-only source catalog (`sqlite3` WAL) with SubIFD selection and root-IFD ICC/metadata inheritance for Nikon Coolscan `.NEF` and `.TIFF`, Epson flatbeds, VueScan, and SilverFast scans.
- True 16-bit (`uint16` / `float32`) geometry (auto border crop, deskew, multi-frame splitter) and WYSIWYG Before/After tonal & negative-inversion pipeline with LittleCMS2 ICC color management.
- Optional local Vision AI (`llama.cpp` + quantized `Qwen3-VL` / `Qwen2.5-VL`) for upright orientation and quartz date-stamp OCR with roll disambiguation.
- Parallel resumable export (`adobe_deflate`, `lzw`, `zstd`, `none` 16-bit TIFF masters + sRGB JPEG/AVIF/WebP viewing copies) and loopback-only Web Review UI.
