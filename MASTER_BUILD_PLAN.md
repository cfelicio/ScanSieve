# ScanSieve — Master Architecture & Phased Build Plan

> **How to use this document**
> 1. Project display name is `ScanSieve`; the Python package (`src/scansieve`) and CLI command (`scansieve`) follow lowercase Python packaging conventions.
> 2. **Section 1 (Master Architecture & Engineering Invariants)** is mirrored in `AGENTS.md` at the root of the repository so your coding agent enforces it across every session.
> 3. Run **Phase 1 through Phase 5** sequentially—one phase per agent session/branch.
> 4. Do **not** start the next phase until the current phase passes every item in its **Acceptance Gate** against both synthetic tests and real Nikon Coolscan `.NEF` + Epson `.TIFF` files.

---

## Section 1: Master Architecture & Engineering Invariants (`AGENTS.md`)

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
8. **High-Core Hardware Scaling Without Thrashing:** Use `ProcessPoolExecutor` for CPU-bound ingestion and 16-bit export with configurable worker limits (default: `min(os.cpu_count() or 4, 16)` to maximize multi-core CPUs like 24-core EPYC systems while keeping disk I/O balanced). Memory-map uncompressed TIFFs where supported by `tifffile`.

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

---

## Section 2: Phase 1 Prompt — Scaffold, 16-Bit Agnostic Loader, ICC & SQLite Catalog

Copy and paste the prompt below into your coding agent to execute Phase 1:

```text
Read AGENTS.md carefully and follow every engineering invariant strictly. We are implementing Phase 1 of ScanSieve: project scaffold, format-agnostic 16-bit NEF/TIFF ingestion with SubIFD + ICC inheritance, color-managed preview generation, and the SQLite 1:N catalog.

### Deliverables for Phase 1
1. **Project Setup (`pyproject.toml` with `setuptools` + `.venv`, Python 3.13+ / 3.14):**
   - Configure `src/scansieve` package layout with entry point `scansieve = "scansieve.cli:main"` (already scaffolded; add core runtime dependencies and verify editable install into `.venv`).
   - Core dependencies: `tifffile`, `imagecodecs`, `numpy`, `opencv-python-headless`, `pillow`, `pydantic`, `typer` (HTTP server uses Python stdlib `http.server`—no FastAPI/uvicorn).
   - Optional `[test]` / `[lint]` dependencies: `pytest`, `ruff`.

2. **Format-Agnostic 16-Bit Loader (`src/scansieve/imaging/loader.py`):**
   - Support `.nef`, `.tif`, `.tiff` (case-insensitive) through a unified `tifffile` reader.
   - Enumerate all root pages AND nested `SubIFDs` (handling Nikon Scan `.NEF` where Page 0 is an 8-bit `REDUCEDIMAGE` thumbnail and the 16-bit full-resolution master is in a SubIFD, as well as Epson V600 `.TIFF` where Page 0 is the full-res master).
   - Select the page/series with the largest pixel area (`width * height`). Detect `SamplesPerPixel` and record `has_ir_channel = (channels == 4)` (or separate IR page if present), while slicing RGB cleanly for standard display/processing.
   - Inherit metadata from Page 0 whenever the full-res SubIFD omits it: `InterColorProfile` (Tag 34675 raw bytes + parsed profile description), `Make`, `Model`, `Software`, `DateTime` (normalize dot-separated formats like `2015.08.05 19.40.44` to ISO-8601), `XResolution`, `YResolution`, `ResolutionUnit`.
   - Never silently downcast full-resolution pixel arrays to `uint8`. Expose both `inspect_file(path) -> ImageMeta` (header-only fast inspection) and `load_full_image(path) -> tuple[np.ndarray, ImageMeta]`.

3. **ICC Color Management & Preview Generator (`src/scansieve/imaging/color.py`):**
   - Implement `to_srgb_uint8(arr, icc_bytes) -> PIL.Image` using `Pillow.ImageCms` (LittleCMS2): convert 16-bit or 8-bit RGB from embedded ICC profile (e.g., Nikon Adobe RGB) to standard sRGB cleanly; if no ICC profile is present, assume sRGB.
   - Generate two cached preview assets per source file under `data/previews/`:
     - Full-source sRGB JPEG preview (max long edge 1600 px, quality 88) for UI & VLM use.
     - Lightweight 16-bit working proxy (max long edge 1200 px, saved as lossless compressed 16-bit PNG or `.npz`/TIFF in `data/previews/proxy/`) so Phase 3 live before/after tonal previews run interactively in milliseconds without re-reading 140 MiB originals.

4. **SQLite 1:N Catalog & Repository (`src/scansieve/db/`):**
   - Implement WAL-mode SQLite schema from `AGENTS.md` (`roots`, `source_files`, `frames`, `jobs`, `export_runs`, `export_items`, `settings`).
   - Non-destructive scanner (`scan_root`): walks a root folder, computes fast identity (`file_size`, `mtime_ns`, `sha256_head` of first 64 KiB), skips unchanged files, creates 1 default full-frame record (`crop = 0,0,1,1`) in `frames` for newly discovered files, and marks missing files as `offline` ONLY if the root directory itself is mounted/accessible (if root is unmounted, mark root `is_online = 0` and touch no files).
   - Parallelize ingestion with `ProcessPoolExecutor` (configurable `--workers`, default `min(os.cpu_count(), 16)`).

5. **CLI Commands (`src/scansieve/cli.py`):**
   - `scansieve inspect <file>`: prints structured report of selected SubIFD/Page, dimensions, bit depth, channels, IR detection, embedded ICC name, scanner Make/Model/Software, normalized scan timestamp, and load time in ms.
   - `scansieve scan <folder> [--workers N]`: ingests folder into `data/catalog.db` and generates color-managed previews.
   - `scansieve status`: prints summary counts of roots, source files, frames, and any errors.

6. **Tests (`tests/`):**
   - Write pytest tests generating synthetic TIFF files on the fly:
     (a) A Nikon-style SubIFD TIFF (8-bit thumbnail + Adobe RGB ICC + scanner tags on Page 0; 16-bit full-res RGB in SubIFD) verifying largest-plane selection, uint16 preservation, and root-IFD ICC/tag inheritance.
     (b) A standard single-page Epson-style 16-bit TIFF.
     (c) A 4-channel RGBI 16-bit TIFF verifying `has_ir_channel=True`.
     (d) Unmounted-root safety test confirming catalog rows are preserved when a root disappears.

### Phase 1 Acceptance Gate
- `pytest` and `ruff check` pass 100%.
- Running `scansieve inspect` on a real Nikon Coolscan `.NEF` and a real Epson V600 `.TIFF` reports full 16-bit dimensions, correct ICC profile name (`Nikon Adobe RGB 4.0.0.3000` on the NEF), and accurate scanner metadata.
- Running `scansieve scan` on a 10-file mixed sample folder populates `data/catalog.db`, generates visually color-accurate sRGB previews (no washed-out Adobe RGB color shift), and skips unchanged files on a second run.
```

---

## Section 3: Phase 2 Prompt — Deterministic Geometry, Multi-Frame Splitter & 16-Bit Tone Engine

Copy and paste the prompt below once Phase 1 passes its Acceptance Gate:

```text
Read AGENTS.md and review the Phase 1 codebase. We are implementing Phase 2: deterministic single-frame border cropping & deskew, multi-frame flatbed strip splitting (1 file -> N virtual frames), smart image-state detection (B&W + uninverted negatives), and the shared float32 16-bit tonal/inversion rendering engine.

### Deliverables for Phase 2
1. **Single-Frame Border Crop & Deskew (`src/scansieve/imaging/geometry.py`):**
   - Detect dark film rebates, white scanner borders, and scanner holder edges using row/column luminance and gradient projection profiles on a downscaled working copy, returning normalized bounds `(crop_x, crop_y, crop_w, crop_h)` in `[0.0, 1.0]`, fine `deskew_deg` (clamped to ±5° unless explicitly overridden), and `crop_confidence` (`0.0–1.0`).
   - Apply a configurable safety inset (default `1.2%` per detected border edge) so tiny black/white slivers do not survive.
   - **Dark-Frame Protection:** Guard against over-cropping night shots or low-key photos. If a proposed crop removes more than 18% of width or height on a single-frame scan, clamp/fallback to conservative bounds and set `crop_confidence < 0.6` + append `"low_crop_confidence"` to `review_reasons_json` and `needs_review = 1`.

2. **Multi-Frame Flatbed Strip Splitter (`src/scansieve/imaging/geometry.py`):**
   - Implement `detect_multiframe_layout(img, meta)`: detects whether a scan contains multiple discrete film frames separated by dark/uniform film-holder gutters (e.g., Epson V600 35mm strip of 2–6 frames or 120 strip of 2–4 frames).
   - Use aspect-ratio + connected-component / valley-projection heuristics so single-frame Coolscan 35mm scans (roughly 3:2 or 2:3 with a single continuous image area) are NEVER falsely split.
   - When `N >= 2` valid frames are detected (or when forced via `--force-split`), set `source_files.is_multiframe = 1` and create `N` ordered `frames` rows (`frame_index = 0..N-1`, ordered left-to-right, top-to-bottom), each with its own normalized crop box, deskew angle, and confidence score.

3. **Smart Image-State Detection (`src/scansieve/imaging/detect.py`):**
   - Operate ONLY inside the detected inner frame crop (excluding borders!).
   - **B&W / Silver Detection (`is_bw`):** Convert inner crop to CIELAB and inspect chroma (`sqrt(a*^2 + b*^2)`) 95th percentile and median; classify monochrome/sepia-neutral silver scans accurately so auto-WB never introduces color casts.
   - **Stray Uninverted Negative Detection (`is_uninverted_neg`):** Detect orange-mask color negative characteristics (strong R > G > B base dominance in highlights/border margins combined with inverted luminance profile) OR uninverted B&W negative hints. Flag detected uninverted frames with `"uninverted_negative"` in `review_reasons_json` and initialize their default recipe with `invert_negative = True`.

4. **Shared 16-Bit / Float32 Adjustment & Inversion Pipeline (`src/scansieve/imaging/pipeline.py`):**
   - Define a typed `FrameRecipe` Pydantic model serialized to `frames.recipe_json`:
     - `invert_negative: bool = False`
     - `auto_levels: bool = True`
     - `clip_low_pct: float = 0.1` (0.0–2.0%)
     - `clip_high_pct: float = 0.1` (0.0–2.0%)
     - `auto_wb: bool = False`
     - `wb_strength: float = 0.5` (0.0–1.0; ignored when `is_bw=True`)
     - `exposure_ev: float = 0.0` (-3.0 to +3.0)
     - `contrast: float = 0.0` (-1.0 to +1.0)
     - `warmth: float = 0.0` (-1.0 to +1.0)
     - `tint: float = 0.0` (-1.0 to +1.0)
     - `saturation: float = 0.0` (-1.0 to +1.0; forced neutral when `is_bw=True`)
   - Implement `render_frame(img_rgb, frame_geom, recipe, is_bw=False) -> np.ndarray`:
     - Works identically on `uint16` full-resolution masters AND 16-bit working proxies by converting to `float32` `[0.0, 1.0]`.
     - Strict order of operations:
       1. Crop to normalized `(crop_x, crop_y, crop_w, crop_h)` + fine deskew rotation (bicubic/Lanczos, border-safe) + lossless 90° step rotation (`np.rot90`).
       2. If `invert_negative`: linear-space per-channel film-base (`Dmin`) normalization using robust high-percentile border/highlight sampling + density inversion + gamma curve.
       3. If `auto_levels`: compute robust percentile black/white stretch (per-channel when `auto_wb` is enabled and not B&W, blended by `wb_strength`; luminance-linked across RGB when `auto_wb` is off or `is_bw=True` to preserve film color character).
       4. Apply manual `exposure_ev`, S-curve `contrast`, `warmth`/`tint` channel gains, and Lab/HSV `saturation`.
       5. Clamp `[0.0, 1.0]` and return original dtype (`uint16` or `float32`).
   - Also expose `compute_before_after(proxy_u16, frame_geom, recipe, icc_bytes, is_bw)` returning two sRGB JPEG buffers:
     - `before`: cropped/rotated/deskewed ONLY (raw scan pixels, ICC-converted to sRGB).
     - `after`: cropped/rotated/deskewed + full `recipe` applied, ICC-converted to sRGB.

5. **CLI & Tests:**
   - Add `scansieve analyze-geometry [--workers N] [--recompute]` to run geometry + state detection across all cataloged files in parallel.
   - Add `scansieve test-render <frame_id> --out-dir <dir>` to dump side-by-side `before.jpg` and `after.jpg` for rapid visual validation.
   - Add pytest unit tests for: single-frame border crop, dark night-shot over-crop protection, synthetic 4-frame flatbed strip splitting, B&W detection, synthetic orange-mask negative detection, and mathematical parity between `uint16` full-res render and proxy render.

### Phase 2 Acceptance Gate
- `pytest` and `ruff check` pass 100%.
- Running `scansieve analyze-geometry` on a stress-test folder (daylight frames, dark night frames, B&W frames, and a synthetic or real multi-frame flatbed strip) accurately crops normal frames, flags dark frames for review instead of slicing them off, identifies B&W frames cleanly, and splits the multi-frame strip into N separate virtual frames.
- `before.jpg` vs `after.jpg` outputs show clean border removal, accurate ICC color, and subtle, artifact-free tonal improvement without posterization.
```

---

## Section 4: Phase 3 Prompt — Loopback Stdlib HTTP Server & Visual Review Web UI

Copy and paste the prompt below once Phase 2 passes its Acceptance Gate:

```text
Read AGENTS.md and review the Phase 1–2 codebase. We are implementing Phase 3: the loopback-only Python standard-library HTTP server (mirroring ShotSieve's `ThreadingHTTPServer` pattern) and a fast, zero-build-step Vanilla HTML/CSS/JS review UI featuring a contact sheet, interactive crop/split editor, visual Before/After comparison slider, tonal sliders, and roll-level date propagation.

### Deliverables for Phase 3
1. **Loopback Stdlib HTTP Server (`src/scansieve/web/app.py` & `routes/`):**
   - Use Python stdlib `http.server.ThreadingHTTPServer` bound strictly to `127.0.0.1` (default port `8420`, configurable). Add Host-header validation rejecting non-loopback Host headers (`localhost`, `127.0.0.1`, `[::1]`).
   - Serve static frontend assets directly from `src/scansieve/web/static/` (no Node/npm).
   - Implement clean REST API (and document endpoints in `docs/api.md`):
     - `GET /api/roots`, `POST /api/roots` (add folder + trigger background scan & geometry job).
     - `GET /api/jobs`, `GET /api/jobs/{id}` (live progress polling for scan, geometry, VLM, export jobs).
     - `GET /api/frames` (paginated, filterable by `root_id`, `folder`, `status`, `needs_review`, `is_bw`, `is_uninverted_neg`, `is_multiframe`, `date_state=dated|undated|ambiguous`, plus sort by path/date/confidence).
     - `GET /api/frames/{id}` (full frame metadata, source metadata, recipe, review reasons).
     - `PATCH /api/frames/{id}` (update crop box, deskew, rotation, recipe, date_iso, status, clear needs_review).
     - `POST /api/frames/batch` (batch approve, batch rotate, batch apply tonal recipe, batch propagate/assign date across selected frame IDs or a folder).
     - `POST /api/sources/{id}/frames` and `DELETE /api/frames/{id}` (manually add/delete/re-split virtual frame boxes on a multi-frame flatbed scan).
     - `GET /api/frames/{id}/thumb` (fast cached cropped thumbnail for the contact sheet).
     - `GET /api/frames/{id}/render?mode=before|after&preview_recipe=<optional>` (renders live Before or After sRGB JPEG directly from the 16-bit working proxy using Phase 2's shared `pipeline.py` engine so slider tweaks preview in real time).
     - `GET /api/sources/{id}/preview` (full uncropped source preview for multi-frame box editing).

2. **Interactive Web Review UI (`src/scansieve/web/static/`):**
   - Clean, darkroom-neutral dark theme (`#141414` background, neutral grays so color judgments aren't biased by UI chrome).
   - **Left Sidebar:** Source roots, folder tree, smart filters (`All`, `Needs Review`, `Multi-Frame`, `Uninverted`, `B&W`, `Undated`, `Ambiguous Dates`, `Approved`), and a subtle background job progress bar.
   - **Contact Sheet Grid View:**
     - Fast lazy-loaded thumbnail grid showing frame badges (review warning icon, B&W tag, Negative tag, `1/4` multi-frame badge, detected date pill, approval border).
     - Multi-select (Click, Shift+Click, Ctrl/Cmd+Click) with a floating batch action bar: **Approve**, **Rotate 90°**, **Apply Recipe from Active Frame**, and **Propagate Date to Selection**.
   - **Single-Frame Inspector View (Split Layout):**
     - **Interactive Before / After Split-Screen Comparison Canvas:** Draggable vertical divider comparing raw cropped scan (`Before`) against toned/inverted output (`After`), plus a quick hold-to-peek (`Space` or `\`) toggle and 100% zoom/pan.
     - **Crop & Multi-Frame Overlay Mode:** Switch canvas to "Edit Crop / Split" to show the full uncropped source image with draggable crop handles, fine deskew slider, and buttons to add/remove/auto-re-split multiple frames on flatbed scans.
     - **Right Control Panel:**
       - Rotation buttons (`-90°`, `+90°`, `180°`).
       - Tonal & Inversion controls mapped to `FrameRecipe`: Invert Negative toggle, Auto-Levels toggle + Low/High clip sliders, Auto-WB toggle + Strength slider, Exposure EV, Contrast, Warmth, Tint, Saturation, Reset to Auto, and "Copy Recipe / Paste to Selected".
       - Date panel: shows raw detected stamp text (when available), ISO date picker, format quick-swap button (`YY-MM-DD ↔ MM-DD-YY` when ambiguous), and "Apply Date to Same Folder".
     - **Keyboard Shortcuts:** `Left/Right` navigate frames, `A` approve & advance, `X` reject, `R`/`L` rotate CW/CCW, `C` toggle crop editor, `Space` hold for Before view, `?` shortcut overlay.

3. **CLI Launch Command:**
   - `scansieve serve [--port 8420] [--open]` starts the loopback `ThreadingHTTPServer` on `127.0.0.1` and optionally opens the browser.

4. **Tests:**
   - Loopback HTTP integration tests (ephemeral `127.0.0.1:0` server + `urllib.request`/`http.client`) covering Host-header rejection, frame filtering, PATCH recipe updates, live before/after JPEG rendering, multi-frame add/delete, and batch date propagation.

### Phase 3 Acceptance Gate
- `pytest` and `ruff check` pass 100%.
- Launching `scansieve serve --open` displays the scanned archive cleanly, renders instant Before/After split-slider previews when adjusting sliders, allows dragging crop handles and adding/removing frames on a multi-frame strip, and persists all changes non-destructively to SQLite.
```

---

## Section 5: Phase 4 Prompt — Coupled Local VLM Runtime (`llama-server`) for Orientation & Quartz Date OCR

Copy and paste the prompt below once Phase 3 passes its Acceptance Gate:

```text
Read AGENTS.md and review the Phase 1–3 codebase. We are implementing Phase 4: a coupled, cross-platform local Vision-Language Model (VLM) runtime powered by managed `llama.cpp` (`llama-server`) downloaded on demand into `data/runtime/`, used to detect upright image orientation and read imprinted quartz camera date stamps with roll-level disambiguation.

### Deliverables for Phase 4
1. **Runtime & Model Manifest (`src/scansieve/ai/manifest.py`):**
   - Define a clean JSON/Python manifest of pinned, verified releases:
     - Official `llama.cpp` prebuilt `llama-server` archives for:
       - Windows x64 (`cuda` for NVIDIA GPUs, `vulkan` for AMD/Intel GPUs, `cpu` fallback)
       - Linux x64 (`cuda`, `vulkan`, `cpu`)
       - macOS arm64 (`metal`)
     - At least two selectable open-weight quantized Vision GGUF + `mmproj` model profiles (e.g., a fast ~4–6 GB default VLM like Qwen2.5-VL-7B-Instruct Q4_K_M + mmproj, and a smaller ~2–3 GB lightweight profile for low-VRAM/CPU laptops), with direct Hugging Face download URLs and SHA256 checksums.
   - Implement hardware auto-detection (`detect_recommended_backend()`) checking for NVIDIA GPU (`nvidia-smi` / CUDA), Apple Silicon (Metal), Vulkan capability, or CPU fallback—without requiring PyTorch.

2. **Managed Runtime Downloader & Process Supervisor (`src/scansieve/ai/runtime.py`):**
   - Downloads and extracts the selected `llama-server` binary and VLM GGUF + `mmproj` into `data/runtime/bin/` and `data/runtime/models/` with atomic temp-file writes, resume/retry support, SHA256 verification, and streaming progress updates into the `jobs` table.
   - Process supervisor (`LlamaServerManager`):
     - Starts `llama-server` bound strictly to `127.0.0.1` on an ephemeral free port with sensible GPU layer offloading (`-ngl 99` on GPU backends, `0` on CPU), bounded context size (`-c 4096`), and single/low-parallelism slots sized to fit comfortably in 8–16 GB VRAM.
     - Polls `/health` until ready, captures stderr into `data/logs/llama-server.log`, and guarantees clean process termination (`atexit`, signal handlers, and idle timeout auto-shutdown after batch completion so VRAM is released).
   - Also support **External Endpoint Mode** (user supplies an OpenAI-compatible base URL like `[http://127.0.0.1:8080/v1](http://127.0.0.1:8080/v1)` + model name) AND **`--no-ai` Mode** (all non-AI features work with zero runtime downloaded).

3. **Structured VLM Analyzer & Roll Date Disambiguation (`src/scansieve/ai/analyzer.py`):**
   - For each cropped frame (using the color-managed sRGB preview, resized to max ~1024 px):
     - Send an OpenAI-compatible `/v1/chat/completions` vision request using strict JSON schema / grammar output requesting:
```json
{
  "rotation_deg": 0 | 90 | 180 | 270,
  "rotation_confidence": 0.0,
  "has_date_stamp": true | false,
  "raw_date_text": "'98 07 14" | null,
  "stamp_corner": "bottom_right" | "bottom_left" | "top_right" | "top_left" | null,
  "parsed_year": 1998 | null,
  "parsed_month": 7 | null,
  "parsed_day": 14 | null,
  "date_ambiguous": true | false,
  "date_confidence": 0.0,
  "is_blank_or_corrupt": false,
  "notes": "short factual note or null"
}
```
     - **Two-Pass Corner Zoom for Quartz Dates:** When `has_date_stamp` is true (or `date_confidence < 0.85`), optionally crop the detected corner at full preview resolution (rotated upright) and run a targeted second micro-query to confirm the exact 7-segment orange/red digits before writing to SQLite.
     - **Rotation Convention Clarity:** Explicitly define and test clockwise degrees needed to make the photo upright (e.g., if the subject's head is pointing right, `rotation_deg = 270` or `90`—document and unit-test the exact sign convention so preview, canvas, and `np.rot90` agree 100%).
     - **Roll-Level Date Format Disambiguation:** Group frames by parent folder (proxy for roll). If unambiguous frames in the same folder establish a format (e.g., `'98 07 24` proves `YY MM DD` because `24 > 12`), automatically resolve ambiguous sibling frames (like `'98 07 04`) in the same folder while still flagging date jumps greater than 12 months or invalid calendar dates for human review.
     - Populate `needs_review = 1` + specific `review_reasons_json` entries (`"low_rotation_confidence"`, `"ambiguous_date"`, `"blank_or_corrupt"`) whenever confidence falls below configurable thresholds (default `0.80`).

4. **Settings UI & CLI Integration:**
   - Add a **Settings -> AI Runtime** modal/tab in the web UI showing detected hardware, installed status, one-click "Download Runtime & Model" button with live progress bar, External Endpoint toggle, and "Run AI Analysis on Unanalyzed Frames" button.
   - Add CLI commands:
     - `scansieve ai download [--backend auto|cuda|vulkan|metal|cpu] [--model default|lite]`
     - `scansieve analyze-ai [--endpoint URL] [--reanalyze]`

5. **Tests:**
   - Mock OpenAI-compatible HTTP server tests verifying JSON parsing, corner-zoom trigger, rotation sign convention consistency with `pipeline.py`, roll-level `YY/MM/DD` vs `MM/DD/YY` disambiguation, and clean process lifecycle / `--no-ai` degradation.

### Phase 4 Acceptance Gate
- `pytest` and `ruff check` pass 100%.
- Downloading the runtime on your machine sets up `data/runtime/` cleanly without touching system Python or installing PyTorch.
- Running `scansieve analyze-ai` against a mixed folder of sideways, upside-down, and quartz-dated film scans correctly predicts upright rotation, extracts accurate ISO dates, resolves roll ambiguity, and shuts down `llama-server` cleanly when finished (releasing GPU VRAM).
```

---

## Section 6: Phase 5 Prompt — Parallel 16-Bit Archival Exporter, EXIF & Cross-Platform Release

Copy and paste the prompt below once Phase 4 passes its Acceptance Gate:

```text
Read AGENTS.md and review the Phase 1–4 codebase. We are implementing Phase 5: the parallel, resumable 16-bit archival exporter, EXIF/TIFF provenance writing, configurable folder organization, and cross-platform open-source GitHub release packaging.

### Deliverables for Phase 5
1. **Configurable Export Profiles (`src/scansieve/export/`):**
   - Support generating **Archival Masters**, **Viewing Copies**, or **Both** (fully configurable via Settings UI and CLI):
     - **Archival 16-Bit TIFF Master:**
       - Uses full-resolution untouched source via `loader.py` + `pipeline.py` (with option for `"toned_master"` applying full `FrameRecipe`, or `"geometry_only_master"` applying crop/deskew/rotation only).
       - Lossless compression selector: `zstd` (default, via `imagecodecs`), `adobe_deflate`, `lzw`, or `none`.
       - Preserves original embedded ICC profile (Tag `34675`) byte-for-byte, original scan DPI (`XResolution`, `YResolution`, `ResolutionUnit`), and `uint16` depth.
     - **Viewing Copy (for Immich / Lightroom / Gallery):**
       - Formats: `jpeg` (configurable quality, default 92) or `avif` / `webp` (when supported by Pillow/imagecodecs).
       - Optional max long-edge resize (or full resolution).
       - Converts cleanly to sRGB via LittleCMS2 (`color.py`) and embeds standard sRGB ICC profile.
   - **Configurable Output Folder Templates:**
     - Dated frames: default `{year}/{year}-{month}/{stem}_f{frame:02d}` (with single-frame suffix optional, e.g., omit `_f01` when `is_multiframe == 0`).
     - Undated frames: default `Undated/{rel_dir}/{stem}`.
     - Safe collision handling (deterministic numeric suffix if two frames map to the same output path; never overwrite silently unless `--overwrite` is enabled).

2. **Metadata & Provenance Writer (`src/scansieve/export/metadata.py`):**
   - Write standardized metadata onto both 16-bit TIFF masters and viewing copies:
     - Confirmed photo date → `EXIF:DateTimeOriginal` (formatted `YYYY:MM:DD HH:MM:SS`, defaulting time to `12:00:00` when only a calendar date is known; write partial-date tag or omit safely if unknown).
     - Original scan timestamp → `XMP:DateCreated` / `EXIF:CreateDate` (preserving when the Nikon/Epson scan actually occurred).
     - Scanner provenance → `Make`, `Model`, `Software` (appending `ScanSieve <version>` without erasing the original `Nikon Scan 4.0.3 W` / scanner model).
     - Optional custom tag recording source relative path + frame index for full archival traceability.
   - Use `exiftool` automatically when found on `PATH` (batched or per-worker for speed and rock-solid Lightroom/Immich/DigiKam compatibility), with a pure-Python TIFF/EXIF tag writer fallback when `exiftool` is not installed.

3. **Parallel Resumable Export Runner (`src/scansieve/export/runner.py`):**
   - Runs across `ProcessPoolExecutor` (`--workers`, default `min(os.cpu_count(), 16)`).
   - Creates an `export_runs` record storing the exact export profile snapshot and one `export_items` row per approved (or selected) frame.
   - Writes every file atomically (`.tmp` → rename) so interrupted exports never leave corrupted half-written TIFFs.
   - Supports **Resume / Retry Failed Items** from both CLI (`scansieve export --retry <run_id>`) and the web UI Export drawer.

4. **Web UI Export Drawer & CLI:**
   - Add an **Export** modal/drawer to the web UI: select scope (`Approved only`, `Current selection`, `All non-rejected`), choose output root, toggle 16-bit TIFF master + compression, toggle viewing copies + format/quality, preview sample output paths, run with live per-file progress bar, and inspect/retry any failed items.
   - Add CLI command `scansieve export --out <dir> [--scope approved|all] [--masters/--no-masters] [--viewing/--no-viewing] [--compression zstd|deflate|none] [--workers N]`.

5. **Cross-Platform Packaging & Open-Source Polish:**
   - Add portable launcher scripts: `run.bat` (Windows) and `run.sh` (macOS/Linux) that launch via `.venv/Scripts/scansieve serve --open` (Windows) or `.venv/bin/scansieve serve --open` (macOS/Linux).
   - Write comprehensive `README.md` (clear pitch, supported scanners, hardware acceleration matrix, quickstart, architecture overview, screenshots placeholder, safety guarantees).
   - Write `THIRD_PARTY_LICENSES.md` documenting licenses of bundled/downloaded dependencies (`tifffile`, `imagecodecs`, `OpenCV`, `Pillow/LittleCMS2`, `llama.cpp`, optional VLM weights).
   - Add `.github/workflows/ci.yml` running `ruff check` and `pytest` across `ubuntu-latest`, `macos-latest`, and `windows-latest`.

6. **Tests:**
   - End-to-end export integration tests verifying:
     (a) 16-bit `uint16` preservation + embedded ICC byte equality on exported TIFF.
     (b) ZSTD compression achieves lossless pixel identity (`np.array_equal` after round-trip decode).
     (c) Viewing JPEG is 8-bit sRGB with valid `DateTimeOriginal` EXIF tag.
     (d) Folder routing places dated frames under `YYYY/YYYY-MM/` and undated frames under `Undated/`.
     (e) Interrupted/failed export item can be retried cleanly without re-exporting completed items.

### Phase 5 Acceptance Gate
- `pytest`, `ruff check`, and cross-platform CI workflow pass 100%.
- Exporting a test batch of real Nikon Coolscan `.NEF` and Epson V600 `.TIFF` files produces:
  - Lossless 16-bit compressed TIFFs (verified ~30–50% smaller than raw 136 MiB `.NEF`s, bit-depth = 16, ICC = `Nikon Adobe RGB 4.0.0.3000`, cropped & upright).
  - Color-accurate sRGB viewing copies that import into Immich / Lightroom with the confirmed `DateTimeOriginal` date and scanner provenance intact.
- Original source folder checksums remain 100% unchanged.
```