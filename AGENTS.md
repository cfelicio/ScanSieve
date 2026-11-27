# ScanSieve — Master Architecture & Engineering Invariants

### Project Mission
**ScanSieve** is a cross-platform (Windows, macOS, Linux), fully open-source (`AGPL-3.0-or-later`), local-first archival processor for digitized film scans (Nikon Coolscan `.NEF`, Epson flatbed `.TIFF`, VueScan/SilverFast TIFFs). It automates border cropping, multi-frame flatbed splitting, upright rotation, quartz date-stamp OCR, optional 16-bit tonal/inversion adjustments with live before/after visual review, and non-destructive parallel export of 16-bit archival masters and viewing copies.

### Core Technical Stack
* **Language & Packaging:** Python 3.13+ (3.14 preferred, GIL-enabled for universal binary wheel compatibility), packaged with `setuptools` (`pyproject.toml`, `src/scansieve` layout) in a local `.venv` (`python -m venv .venv && python -m pip install -e ".[test]"`).
* **16-Bit Imaging & Color:** `tifffile`, `imagecodecs`, `numpy`, `opencv-python-headless`, `Pillow` (built with LittleCMS2 / `ImageCms`).
* **Backend & State:** Python standard-library HTTP server (`http.server.ThreadingHTTPServer` bound to loopback `127.0.0.1` with Host-header validation, mirroring ShotSieve), standard-library `sqlite3` (WAL mode), `pydantic`.
* **Frontend:** Vanilla HTML5, CSS3, and ES Modules + HTML5 Canvas (zero Node.js/npm build chain).
* **Local AI Runtime (Coupled, On-Demand):** Managed `llama.cpp` (`llama-server`) prebuilt binary + quantized open-weight Vision-Language Model (GGUF + `mmproj`) downloaded on demand into `data/runtime/`. Supports CUDA, Vulkan, Metal, and CPU fallback without shipping PyTorch. Also supports `--no-ai` mode and pointing to an existing OpenAI-compatible vision endpoint.
* **Metadata:** Auto-detected `exiftool` subprocess when available, with a clean pure-Python TIFF/EXIF tag fallback.

### Non-Negotiable Engineering Invariants
1. **Strict Read-Only Source Policy:** Never modify, rename, move, or delete original scan files. If a configured source root is unmounted/offline during a rescan, mark its records as `offline`—never purge user edits or frame metadata.
2. **True 16-Bit Math End-to-End:** Never truncate full-resolution images to `uint8` during cropping, deskewing, rotation, negative inversion, or tonal adjustment. All pixel math operates on normalized `float32` (`[0.0, 1.0]`) derived from `uint16` (or `uint8` if source is 8-bit) and writes back to `uint16` on 16-bit export.
3. **SubIFD Selection & Root-IFD Metadata Inheritance (Nikon Scan `.NEF` Rule):**
   * Nikon Scan `.NEF` files store a small 8-bit `REDUCEDIMAGE` thumbnail on `TiffPage 0` and the full-resolution 16-bit RGB master inside a `SubIFD` (e.g., `TiffPage (0, 0)`), while `InterColorProfile` (Tag `34675`, e.g., `Nikon Adobe RGB 4.0.0.3000`), `Make`, `Model`, `Software`, `DateTime`, and resolution tags reside on `TiffPage 0`.
   * The agnostic loader MUST enumerate all pages and SubIFDs, select the plane with the largest pixel area (`width * height`), and inherit root-IFD ICC profile and scanner tags onto that plane whenever the selected plane lacks them.
   * Normalize quirky scanner timestamp formats (e.g., Nikon Scan's dot-delimited `2015.08.05 19.40.44` → standard ISO/EXIF).
4. **ICC Color Management:**
   * All browser previews and VLM input images MUST be color-converted from the source's embedded ICC profile (if present) to sRGB via `Pillow.ImageCms` before 8-bit JPEG encoding so colors match accurately.
   * 16-bit archival TIFF exports MUST preserve the original embedded ICC profile byte-for-byte.
   * 8-bit sRGB viewing copies (JPEG/AVIF) MUST convert to sRGB via `ImageCms` and embed an sRGB ICC profile.
5. **Single Shared Render Function (WYSIWYG Before/After):** The web UI's before/after preview endpoint and the 16-bit archival exporter MUST invoke the exact same pure-function `apply_recipe(img_float32, recipe)` pipeline so visual adjustments in the UI accurately reflect the exported master.
6. **`1:N` Virtual Frame Data Model:** One `source_files` record maps to `N >= 1` `frames` records. Single-frame Coolscan/Epson scans produce 1 frame; multi-frame flatbed strips produce N independent virtual frames, each with its own normalized crop rectangle (`[0.0, 1.0]`), deskew angle, orientation (`0/90/180/270`), tonal recipe, date metadata, and approval status.
7. **Loopback Security & Portability:** Bind web server exclusively to `127.0.0.1` with Host-header validation (`localhost`, `127.0.0.1`, `[::1]`). Store all mutable state inside a single portable `data/` directory (`data/catalog.db`, `data/previews/`, `data/runtime/`, `data/logs/`).
8. **High-Core Hardware Scaling Without Thrashing:** Use `ProcessPoolExecutor` for CPU-bound ingestion and 16-bit export with configurable worker limits (default: `min(os.cpu_count() or 4, 16)` to maximize multi-core CPUs while keeping disk I/O balanced). Memory-map uncompressed TIFFs where supported by `tifffile`.

### Target Repository Layout
```text
scansieve/
├── AGENTS.md
├── MASTER_BUILD_PLAN.md
├── README.md
├── LICENSE
├── THIRD_PARTY_LICENSES.md
├── pyproject.toml
├── run.bat
├── run.sh
├── docs/
│   └── api.md
├── src/
│   └── scansieve/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── db/
│       │   ├── schema.py
│       │   └── repository.py
│       ├── imaging/
│       │   ├── loader.py          # Agnostic 16-bit NEF/TIFF + SubIFD + ICC loader
│       │   ├── color.py           # LittleCMS2 ICC conversion + sRGB transforms
│       │   ├── geometry.py        # Single-frame border crop, deskew, multi-frame splitter
│       │   ├── detect.py          # B&W vs color, uninverted negative detection
│       │   └── pipeline.py        # Shared float32 tonal/inversion/geometry engine
│       ├── ai/
│       │   ├── manifest.py        # Pinned llama-server & VLM GGUF release definitions
│       │   ├── runtime.py         # Downloader, SHA256 verifier, llama-server supervisor
│       │   └── analyzer.py        # Structured VLM orientation + quartz date OCR + roll disambiguation
│       ├── export/
│       │   ├── writer.py          # 16-bit TIFF (ZSTD/Deflate) + sRGB JPEG/AVIF writer
│       │   ├── metadata.py        # ExifTool + pure-Python EXIF/TIFF provenance writer
│       │   └── runner.py          # Parallel resumable export runner
│       └── web/
│           ├── app.py             # Stdlib ThreadingHTTPServer loopback server + Host validation
│           ├── routes/
│           └── static/            # Vanilla HTML/CSS/JS review UI
└── tests/
    ├── fixtures/                  # Synthetic SubIFD NEF-like TIFFs & multi-frame strips
    └── ...
```

### Core SQLite Schema (Reference)
* **`roots`**: `id`, `path` (unique), `label`, `is_online`, `created_at`, `last_scanned_at`
* **`source_files`**: `id`, `root_id`, `rel_path`, `abs_path_norm`, `file_size`, `mtime_ns`, `sha256_head`, `status` (`active|offline|error`), `width`, `height`, `bit_depth`, `channels`, `has_ir_channel`, `icc_name`, `icc_bytes`, `scanner_make`, `scanner_model`, `scanner_software`, `scan_datetime`, `dpi_x`, `dpi_y`, `is_multiframe`, `preview_rel_path`, `error_message`
* **`frames`**: `id`, `source_file_id`, `frame_index`, `crop_x`, `crop_y`, `crop_w`, `crop_h` (all normalized `0.0–1.0`), `deskew_deg`, `crop_confidence`, `rotation_deg` (`0|90|180|270`), `rotation_confidence`, `is_bw`, `is_uninverted_neg`, `recipe_json` (tonal & inversion parameters), `date_raw_text`, `date_iso`, `date_source` (`vlm|roll_propagated|manual|none`), `date_ambiguous`, `date_confidence`, `needs_review`, `review_reasons_json`, `status` (`pending|approved|rejected`), `vlm_notes`, `updated_at`
* **`jobs`**: `id`, `job_type` (`scan|analyze_geometry|analyze_vlm|export`), `status`, `total_items`, `completed_items`, `failed_items`, `message`, `started_at`, `finished_at`
* **`export_runs`** & **`export_items`**: Tracks every export destination, profile snapshot, per-frame output paths, status (`queued|done|failed`), error string, and retry count.
* **`settings`**: Key-value JSON store for export templates, worker counts, AI runtime config, and default tonal recipes.

### Verification Commands (Repo Root)
Run from the local `.venv` (`python -m venv .venv && .venv\Scripts\python.exe -m pip install -e ".[test]"`):
* Tests: `.venv\Scripts\python.exe -m pytest -q`
* Lint: `.venv\Scripts\python.exe -m ruff check src tests`
