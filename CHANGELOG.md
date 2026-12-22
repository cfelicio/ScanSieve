# Changelog

All notable changes to **ScanSieve** are documented in this file.

## [Unreleased]

### Added
- **Optimistic Frame Revisions & Memory-Bounded Parallelism:** Added monotonic `frames.revision` to `SCHEMA_SQL` so background geometry, VLM, and roll-date jobs reject stale writes over concurrent manual edits or virtual frames (`AUD-024`); added RAM-budgeted worker caps (`SCANSIEVE_MEMORY_BUDGET_MB`) and bounded `FIRST_COMPLETED` submission windows across scan, geometry, and export pools (`AUD-025`).
- **CLI & CI Guardrails:** Added `--dated-template` / `--undated-template` CLI flags and documented `non_rejected` scope on `scansieve export`; added `constraints.txt`, Ubuntu CI `pip-audit`, CI `node --check`, optional `.[ui]` Playwright smoke suite (`tests/test_ui_playwright.py`), Ruff formatting gate (`ruff format --check src tests`), and curated Ruff rules (`B`, `UP`, `PERF`) (`AUD-029`, `AUD-030`, `AUD-034`, `AUD-045`).

### Changed
- **Dead-Code, Legacy-Migration & Helper Cleanup:** Removed obsolete pre-v0.2.0 inline schema migrations (`vlm_analyzed_at`, `geometry_analyzed_at`, `jobs_v2`), unused `SCHEMA_VERSION`, `VALID_DATE_FORMATS`, `detect_recommended_backend()`, `create_export_run_record()`, private export write wrappers, unused `export/__init__.py` re-exports, dead `PUT` / `static/` / `mode_map` branches, `MASTER_BUILD_PLAN.md`, and redundant `.gitkeep` files (`AUD-032`, `AUD-033`). Shared `format_duration_short()` across runners and promoted `resize_max_edge`, `to_float32_rgb`, and `from_float32_rgb` as public imaging helpers (`AUD-031`).
- **Dependency Constraints:** Refreshed tested patch constraints for `tifffile` (`2026.12.12`), `typer` (`0.29.5`), and `ruff` (`0.17.8`) in `constraints.txt` (`AUD-034`).
- **Formatting Baseline:** Applied mechanical AST-verified `ruff format` baseline across `src/` and `tests/` (`AUD-029`).

### Fixed
- **Export Atomicity, Reserved Names & Metadata Security:** Rolled back newly published (or restored replaced) masters when viewing-copy publish fails; serialized `overwrite=False` reservation across workers with PID/UUID temp paths (`AUD-026`); sanitized ExifTool argfile values and XML 1.0 control chars (`AUD-027`); skipped TIFF ExifIFD rewrite when `exiftool` runs and switched pure-Python ExifIFD append to in-place tail-append (`AUD-028`); closed `CON .txt` / `nul .tif` reserved-name bypass, case-folded collision planning, validated preset+custom template conflicts, and added partial-date + Unicode UTF-16 `UserComment` parity in EXIF fallbacks (`AUD-043`).
- **AI Credential Isolation, Runtime & Supervisor Hardening:** Prevented external API key leakage across `endpoint_url` overrides, HTTP redirects (`https→http` / cross-origin / unsafe schemes), and error bodies (`AUD-035`); resolved reverse-ordered chained `.tar.gz` SONAME symlinks, added zip-symlink/byte-cap/collision guards, failed fast on HTTP 4xx, validated `Content-Range` on `206`, cleaned failed archive temps, preserved safe mode on corrupt AI settings, removed SQLite write from `get_runtime_status()`, and tightened Vulkan/explicit-backend probes (`AUD-041`); made `LlamaServerManager` signal-safe via `weakref`, fixed startup-stop/watchdog/`is_running`/log-handle races, respected explicit backend overrides, and added process-group termination (`AUD-042`); derived download `User-Agent` from `scansieve.__version__` (`AUD-033`).
- **Cache Freshness, HTTP/REST & Job Lifecycle:** Keyed disk thumbnails on `frame_{id}_r{rev}.jpg`, isolated thumbnail locks per `thumbs_dir`, invalidated after re-ingest/VLM, and added `st_size` + single-flight lock + targeted eviction to `ProxyMemoryCache` (`AUD-037`); rejected `Transfer-Encoding` (`501`), enforced strict `Content-Length`/exact-read/socket timeout/CSP/`X-Frame-Options: DENY`, hardened REST type/range/path-confinement checks (`workers <= 32`, `isfinite`, strict booleans/lists, `cx+cw <= 1.0`, `exact_folder` counts), and tightened `fs.py` validation (`AUD-038`); returned `409 Conflict` for active non-VLM `cancel_job()`, checked shutdown before DB insertion, preserved partial failure counts, and guarded duplicate export retries (`AUD-036`).
- **Web UI Shortcuts, Modal Stack, Async Races & Overflow:** Gated Inspector `a`/`x`/`r`/`l`/`c` shortcuts on `!ctrlKey && !metaKey && !altKey`, skipped buttons/links for `Enter`/`Space`, stopped `#fbNewFolderInput` `Escape` propagation, fixed backdrop/wizard modal stack cleanup and `window` `blur`, separated `_compareAfterAbort`/`_afterAbort`, added recipe save sequence guards/target-ID checks/error toasts/`selectedIds` pruning (`AUD-039`); fixed Export Drawer `.ai-form-grid` `#selExportCompression` overflow, scrollable `.modal-card`, `.batch-bar` centering, `touch-action: none`, deskew `±15°` and crop-min `0.02` parity, ghost button styling, search placeholder, and canvas pointer guards (`AUD-040`).
- **Imaging, Loader, Config, CLI & Date Edge Cases:** Explicitly rejected unsupported float/signed/CMYK/2-channel TIFFs instead of silent truncation, handled bilevel `bool` and big-endian `>u2`, treated `ResolutionUnit=1` as `None`, fixed cycle/root-IFD/planar heuristics, fixed `Callable` annotations and `<4px` forced split, logged `ImageCms` fallback warnings, eliminated `f32→u16→f32` preview round-trip, and fixed VLM 2D grayscale / sRGB-preview ICC / positive-slide recipe prep (`AUD-044`); added `SCANSIEVE_DATA_DIR` `.strip()`/`.expanduser()`, `runtime_tmp_dir` creation, clean CLI error exits/warnings, `'98 14 07` `YY_DD_MM` parsing, 2-digit year expansion, `URLError` non-retry, post-roll recount, and 5 MiB `ai_analysis.log` rotation (`AUD-045`).

## [0.2.0] - 2026-12-08

### Added
- **Cancel VLM Analysis:** Added `POST /api/jobs/{id}/cancel`, cooperative `cancel_event` support in `analyze_catalog_vlm()` (stopping managed `llama-server` immediately to free VRAM while preserving already-analyzed frames and roll disambiguation), and **Cancel** buttons in the top progress banner, sidebar job bar, and **Settings -> AI Runtime** modal.

### Fixed
- **Stale In-Progress Jobs Across App Restarts:** Added `CatalogRepository.reconcile_interrupted_jobs()` on server startup so closing and reopening ScanSieve while a VLM or background job was running automatically marks orphaned `queued`/`running` jobs as `cancelled` (`Interrupted by application restart`) and clears stuck progress indicators.

## [0.1.3] - 2026-12-02

### Added
- **Configurable Quartz Date Format Setting:** Added a `Quartz Date Format` selector (`auto`, `YY_MM_DD`, `MM_DD_YY`, `DD_MM_YY`) to `AiRuntimeSettings`, `POST /api/ai/settings`, and the **Settings -> AI Runtime** modal so users can hint expected date order to the VLM and resolve matching stamps directly.
- **Cross-Page Inspector Navigation:** Navigating past the first or last frame of a page in the Inspector (arrow keys, Previous/Next buttons, or Approve & Advance) now seamlessly loads the adjacent catalog page and displays a global frame counter (e.g., `101 / 4683`).
- **Ambiguous Skew Review Flagging:** Conflicting border tilt signals and noticeable single-edge tilts (`>= 1.2°`) now flag `needs_review` (`ambiguous_skew`) instead of silently twisting straight scans.
- **Web UI Favicon:** Added an inline 35mm film-frame SVG favicon to the browser tab.

### Fixed
- **Border-Only Deskew & Residual Edge-Sliver Trimming:** Tightened `_estimate_edge_line_deskew_deg()` to scan only narrow bands around detected outer border edges, respect `0.0°` straight borders over angled interior scene lines (such as fences or walls), cap edge-line fallback tilt at `2.5°`, trim narrow residual bright paper/scanner-lip slivers inside rough crops, and handle high-contrast non-dark flatbed borders (`>= 0.15` luminance) cleanly without breaking dark-sky protection.
- **VLM Orientation Verification & Schema Resilience:** Enabled Stage 2 2x2 side-by-side upright verification on all non-blank frames to catch single-image upright-prior hallucinations; tuned Pass 1 vs. Grid disagreement handling so high-confidence (`>= 0.90`) 2x2 corrections apply cleanly while lower-confidence disagreements or `"unclear"` verdicts flag `low_rotation_confidence`; and added conservative defaults on VLM Pydantic response models so omitted fields no longer raise validation errors.
- **Space-Padded Quartz Date Stamp OCR:** Updated Pass 1 and Corner Zoom prompts to recognize space-padded single-digit 1990s/2000s quartz stamps (e.g., `'01  7  8` -> `2001-07-08`) instead of misreading them as times or 2-part numbers.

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
