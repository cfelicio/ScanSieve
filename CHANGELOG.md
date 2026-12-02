# Changelog

All notable changes to **ScanSieve** are documented in this file.

## [0.1.2] - 2026-12-01

### Added
- **Remove Folder from Catalog:** Added `DELETE /api/roots/{id}` and a sidebar `×` button with confirmation dialog to remove a root folder from `catalog.db` and clean up its cached previews/thumbnails without modifying or deleting original scan files on disk.
- **Live Streaming Progress & ETA for Large Libraries:** Upgraded `scan_root`, `analyze_catalog_geometry`, and `execute_export_run` to stream worker completions via `as_completed`, persist each completed file incrementally to SQLite, and report live discovery counts, file throughput (`files/s`), ETA, and active filenames.
- **Module Entry Points:** Added `if __name__ == "__main__": main()` to `scansieve.cli` and a `scansieve.__main__` module so `python -m scansieve.cli` and `python -m scansieve` execute cleanly.

### Fixed
- **Loopback CSRF & API Boundary Hardening:** Enforced loopback+port `Origin`, `Sec-Fetch-Site` (`same-origin`/`none`), and `Content-Type: application/json` (`415`) checks on state-changing `/api/*` endpoints; closed HTTP/1.1 connections on `413` / malformed `Content-Length`; mapped JSON field `TypeError`s to HTTP `400`; and guarded thumbnail invalidation with a per-frame lock and generation counter to prevent stale cache writes.
- **Server Shutdown Deadlock & Batch Job Reliability:** Fixed a lock-inversion deadlock in `BackgroundJobRunner.shutdown()` during active VLM analysis; ensured worker crashes, `OSError` discovery failures, 100%-failed batches, and failing export retries mark both `jobs` and `export_runs` as `failed` with surfaced error details; and fixed `init_schema()` SQLite handle cleanup, `busy_timeout`, and transactional `jobs_v2` migration.
- **Incremental Geometry Preserves Manual Virtual Frames:** Added an explicit `geometry_analyzed_at` column (with automatic backfill migration for existing catalogs) so incremental `analyze-geometry` runs never overwrite manual crop edits or delete manually added virtual frames.
- **Local AI Runtime & Quartz Date OCR:** Preserved validated intra-archive shared-library symlinks during Linux/macOS `.tar.gz` runtime extraction (rejecting traversal targets); tracked in-flight VLM requests so the idle watchdog never kills `llama-server` mid-inference (+ `atexit.unregister` cleanup); normalized 0-100 percentage VLM confidence values (e.g., `100` -> `1.0`) across orientation-grid, frame, and corner-date responses; validated external AI URLs strictly to `http://`/`https://` with bounded 4 MiB response reads and masked `external_api_key` status output; and fixed `MM == DD` false ambiguity, 3-digit OCR year expansion, manual date preservation, and `roll_propagated` source tagging.
- **Export Pipeline & ExifTool:** Excluded offline roots from export with upfront errors / skipped-offline warnings and aligned root-level `folder` filtering; switched ExifTool invocation to a temporary UTF-8 `-@` argfile with `-charset filename=utf8` and `--` for Windows Unicode path safety; sanitized Windows reserved device names (`CON`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`); caught template `AttributeError`s; added commit-time `_2`/`_3` collision avoidance when `overwrite=False`; and sped up export preview and per-directory collision checks on NAS shares.
- **Web Review UI Races, Responsive Layout & Modals:** Added monotonic request sequence guards and flushed target-capturing recipe saves to eliminate cross-frame edit loss/overwrites during rapid Inspector navigation; fixed `.topbar` and `.crop-toolbar` wrapping/clipping/occlusion at `1280x800`, `1440x900`, and `1920x1080`; tracked modal stacking so `Escape` closes only the topmost dialog while suppressing background shortcuts; and fixed `openAt()` parent-directory walk-up in the folder browser.
- **Distribution & Launchers:** Replaced the `LICENSE` stub with the full verbatim GNU AGPL-3.0 text, set the executable bit (`100755`) on `run.sh`, and made `run.sh` / `run.bat` switch to `SCRIPT_DIR` before launch.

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
