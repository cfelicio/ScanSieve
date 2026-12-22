# ScanSieve Local REST API (`127.0.0.1`)

ScanSieve exposes a local-only HTTP/1.1 REST API via Python's standard-library `http.server.ThreadingHTTPServer` bound strictly to `127.0.0.1` (default port `8420`).

## Security Invariants
- **Loopback Binding:** The server binds exclusively to `127.0.0.1`.
- **Host-Header Validation:** Every request must include a loopback `Host` header (`127.0.0.1`, `localhost`, or `[::1]`, with optional `:port`). Non-loopback or missing `Host` headers are rejected with `403 Forbidden`.
- **CSRF Protection:** State-changing `/api/*` requests (`POST`, `PATCH`, `DELETE`) enforce loopback+port `Origin` (when present), `Sec-Fetch-Site` (`same-origin` or `none`, when present), and `Content-Type: application/json` (`415 Unsupported Media Type` otherwise) for body-bearing requests. (`PUT` is not currently implemented on the HTTP handler.)
- **Read-Only Sources:** No endpoint modifies, renames, moves, or deletes original scan files. All edits persist solely in `data/catalog.db` and cached previews in `data/previews/`.

---

## Endpoints

### Roots & Scanning

#### `GET /api/roots`
Returns all configured scan roots with online status, source/frame counts, folder breakdown, and global filter counts.

**Response `200 OK`:**
```json
{
  "roots": [
    {
      "id": 1,
      "path": "d:\\scans\\roll01",
      "label": "roll01",
      "is_online": true,
      "created_at": "2026-11-26T10:00:00+00:00",
      "last_scanned_at": "2026-11-26T10:01:00+00:00",
      "source_count": 24,
      "frame_count": 24,
      "needs_review_count": 2,
      "folders": [
        { "folder": "", "frame_count": 24, "needs_review_count": 2 }
      ]
    }
  ],
  "counts": {
    "all": 24,
    "needs_review": 2,
    "multiframe": 0,
    "uninverted": 1,
    "bw": 4,
    "undated": 24,
    "ambiguous_dates": 0,
    "approved": 0,
    "rejected": 0,
    "pending": 24
  }
}
```

#### `POST /api/roots`
Registers a folder root and triggers a background scan job (followed automatically by geometry & state analysis when `auto_analyze` is `true`).

**Request JSON:**
```json
{
  "path": "D:\\FilmScans\\Roll01",
  "label": "Roll 01",
  "auto_analyze": true
}
```

**Response `202 Accepted`:**
```json
{
  "root": { "id": 1, "path": "...", "label": "Roll 01", "is_online": true },
  "job": { "id": 1, "job_type": "scan", "status": "queued" }
}
```

#### `POST /api/roots/{id}/rescan`
Triggers an incremental rescan + geometry pass for an existing root. Returns `202 Accepted`.

#### `DELETE /api/roots/{id}`
Removes a configured root and its cataloged source/frame records from `catalog.db`, cleaning up cached previews and thumbnails inside `data/` without modifying or deleting any original scan files on disk. Returns `200 OK` with `{"deleted_root_id", "path", "removed_frames"}` (`404 Not Found` if missing).

#### `GET /api/fs/roots`
Returns browsable local filesystem roots (Home directory plus Windows drive letters or `/`) for the web UI folder picker.

#### `GET /api/fs/list`
Lists subdirectories of `path` (query parameter; defaults to Home directory), returning `{"path", "parent", "items": [{"name", "path"}], "scan_file_count"}`.

#### `POST /api/fs/mkdir`
Creates a single new subdirectory inside `parent_path` (`{"parent_path": "...", "name": "NewFolder"}`) for the export destination picker. Returns `201 Created` with `{"name", "path"}`.

---

### Background Jobs

#### `POST /api/jobs/analyze-geometry`
Triggers a background geometry & state analysis job. Optional JSON body: `{"recompute": false, "force_split": false}`. Returns `202 Accepted`.

#### `POST /api/jobs/analyze-ai`
Triggers a background VLM orientation & quartz date OCR job across unanalyzed frames (or all frames with `{"reanalyze": true}`). Optional JSON fields: `endpoint_url`, `model_name`, `confidence_threshold`, `corner_zoom`. Automatically starts managed `llama-server` when needed and shuts it down on completion. Returns `202 Accepted`.

### AI Runtime & Settings

#### `GET /api/ai/status`
Returns detected hardware capabilities (`cuda`, `vulkan`, `metal`, `cpu`), installed runtime/model paths, persisted AI settings (with `has_external_api_key: bool` instead of the raw API key), manifest options (`manifest`), `unanalyzed_count`, and live `llama-server` status.

#### `POST /api/ai/settings`
Validates and persists AI runtime configuration (`mode`: `managed|external|disabled`, `backend`, `model_profile`, `external_base_url` strictly `http://`/`https://`, `external_model`, `external_api_key` preserved when omitted or `null`, `clear_external_api_key`: bool, `gpu_layers`, `ctx_size`, `parallel_slots`, `idle_timeout_s`, `setup_wizard_completed`, `confidence_threshold`, `corner_zoom`, `date_format`: `auto|YY_MM_DD|MM_DD_YY|DD_MM_YY`). Response matches `get_runtime_status()` without `manifest` or `unanalyzed_count`.

#### `GET /api/crop/settings` & `POST /api/crop/settings`
Reads or persists the default Inspector crop aspect ratio mode (`{"aspect_mode": "keep|free|source|3:2|2:3|4:3|3:4|6:7|1:1|16:9"}`).

#### `POST /api/ai/download`
Queues a background `ai_download` job downloading and SHA256-verifying the selected `llama-server` binary and VLM GGUF + `mmproj` into `data/runtime/`. Optional body: `{"backend": "auto", "model_profile": "default", "force": false}`. Returns `202 Accepted`.

#### `GET /api/jobs`
Lists recent jobs (newest first). Query params: `limit` (1–100, default `25`), `status` (optional). `active_count` reflects queued/running jobs within the returned `limit` slice.

**Response `200 OK`:**
```json
{
  "jobs": [
    {
      "id": 1,
      "job_type": "scan",
      "status": "completed",
      "total_items": 10,
      "completed_items": 10,
      "failed_items": 0,
      "message": "Scanned 10 files (10 ingested, 0 unchanged)",
      "started_at": "2026-11-26T10:00:00+00:00",
      "finished_at": "2026-11-26T10:00:04+00:00"
    }
  ],
  "active_count": 0
}
```

#### `GET /api/jobs/{id}`
Returns a single job record (`404 Not Found` if missing).

#### `POST /api/jobs/{id}/cancel`
Requests cancellation of a queued or running background job. Only `analyze_vlm` currently exposes cooperative cancellation (stopping managed `llama-server` immediately so VRAM is freed without discarding already-analyzed frames). Active non-VLM jobs return `409 Conflict` rather than falsely claiming `cancelled` (cooperative cancellation for non-VLM workers remains deferred under `AUD-021`). Returns `200 OK` with `{"job": ...}` (`404 Not Found` if missing).

---

### Frames & Catalog Queries

#### `GET /api/summary`
Returns smart-filter counts (`counts`), aggregate catalog counts (`catalog`), `unanalyzed_geometry`, and `crop_settings`. Optional query params: `root_id`, `folder`.

#### `GET /api/frames`
Returns paginated, filtered, sorted virtual frames.

**Query Parameters:**
- `root_id` (int)
- `folder` (string; `""` or `"."` for root-level files, `"__all__"` for no folder filter)
- `exact_folder` (`true|false`, default `false`)
- `status` (`pending|approved|rejected`)
- `needs_review` (`true|false|1|0`)
- `is_bw` (`true|false|1|0`)
- `is_uninverted_neg` (`true|false|1|0`)
- `is_multiframe` (`true|false|1|0`)
- `date_state` (`dated|undated|ambiguous`)
- `q` (search substring against `rel_path`, `date_raw_text`, `date_iso`)
- `sort` (`path|date|confidence|id`, default `path`)
- `order` (`asc|desc`, default `asc`)
- `page` (1-based, default `1`)
- `per_page` (1–500, default `100`)

**Response `200 OK`:**
```json
{
  "items": [ ... ],
  "total": 42,
  "page": 1,
  "per_page": 100,
  "total_pages": 1,
  "counts": { ... }
}
```

#### `GET /api/frames/{id}`
Returns full metadata for a single frame, including `source` metadata, `recipe`, `review_reasons`, and `siblings` (all virtual frames sharing the same `source_file_id`).

#### `PATCH /api/frames/{id}`
Updates any subset of frame properties non-destructively in SQLite and invalidates the frame's cached thumbnail.

**Request JSON (all fields optional):**
```json
{
  "crop_x": 0.05,
  "crop_y": 0.05,
  "crop_w": 0.90,
  "crop_h": 0.90,
  "deskew_deg": -0.6,
  "rotation_deg": 90,
  "is_bw": false,
  "is_uninverted_neg": false,
  "recipe": {
    "invert_negative": false,
    "auto_levels": true,
    "clip_low_pct": 0.1,
    "clip_high_pct": 0.1,
    "auto_wb": false,
    "wb_strength": 0.5,
    "exposure_ev": 0.25,
    "contrast": 0.15,
    "warmth": 0.0,
    "tint": 0.0,
    "saturation": 0.1
  },
  "date_iso": "1998-07-14",
  "date_source": "manual",
  "date_ambiguous": false,
  "status": "approved",
  "needs_review": false,
  "clear_needs_review": true
}
```

**Response `200 OK`:** Updated frame detail object (same shape as `GET /api/frames/{id}`).

#### `POST /api/frames/batch`
Applies a batch action across `frame_ids` or a folder scope (`root_id` + `folder`).

**Request JSON:**
- `action`: `"approve"` | `"reject"` | `"pending"` | `"clear_review"` | `"rotate"` | `"apply_recipe"` | `"propagate_date"` | `"assign_date"`
- Target scope: `frame_ids: [1, 2, 3]` **or** `root_id` + `folder` (with optional `exact_folder`, default `true`)
- Action parameters:
  - `approve` / `reject` / `pending`: optional `clear_needs_review` (bool; defaults to `true` for `approve`, `false` otherwise)
  - `rotate`: `delta_deg` (any multiple of `90`, default `90`) or `rotation_deg` (`0`, `90`, `180`, `270`)
  - `apply_recipe`: `recipe` object or `source_frame_id`
  - `propagate_date` / `assign_date`: `date_iso` or `source_frame_id`, optional `date_source`, optional `only_undated` (bool)

**Response `200 OK`:**
```json
{
  "updated_count": 4,
  "frame_ids": [1, 2, 3, 4]
}
```

---

### Multi-Frame Virtual Box Editing

#### `POST /api/sources/{id}/frames`
Adds a new virtual frame box to a source scan or re-runs automatic strip splitting.

- **Add manual box (`action: "add"`, default):**
  - Body: `{"crop_x": 0.25, "crop_y": 0.25, "crop_w": 0.4, "crop_h": 0.4, "deskew_deg": 0.0, "rotation_deg": 0}`
  - Returns `201 Created` with `{"frame": ..., "frames": [...]}`.
- **Auto re-split (`action: "auto_resplit"`):**
  - Body: `{"action": "auto_resplit", "force_split": true}`
  - Returns `200 OK` with `{"source_file_id": id, "is_multiframe": true, "frames": [...]}`.

#### `DELETE /api/frames/{id}`
Deletes a virtual frame box and re-numbers remaining sibling `frame_index` values sequentially. Returns `400 Bad Request` if attempting to delete the sole remaining frame of a source scan.

**Response `200 OK`:**
```json
{
  "deleted_frame_id": 12,
  "source_file_id": 5,
  "remaining_frames": [ ... ]
}
```

---

### Image Previews & Live Before/After Rendering

#### `GET /api/frames/{id}/thumb`
Returns a fast cached cropped, rotated, toned sRGB JPEG thumbnail (`max_edge=400`). Passing `?v=` sets `Cache-Control: public, max-age=3600` (otherwise `no-cache`).

#### `GET /api/frames/{id}/render`
Renders a live color-managed sRGB JPEG directly from the 16-bit working proxy using `scansieve.imaging.pipeline`.

**Query Parameters:**
- `mode`: `"before"` (geometry only) or `"after"` (geometry + `FrameRecipe`), default `"after"`.
- `preview_recipe`: optional URL-encoded JSON `FrameRecipe` object for live slider previews without mutating the database.
- Optional transient geometry/state overrides: `crop_x`, `crop_y`, `crop_w`, `crop_h`, `deskew_deg`, `rotation_deg`, `is_bw`.

#### `GET /api/sources/{id}/preview`
Returns the full uncropped color-managed sRGB JPEG preview for crop and multi-frame box editing.

---

### Export Profiles & Resumable Export Runs

#### `GET /api/export/settings`
Returns persisted export defaults (`destination_path`, `profile`) and host export capabilities (`jpeg_supported`, `webp_supported`, `avif_supported`, `littlecms2_supported`, `exiftool_available`).

#### `POST /api/export/settings`
Validates and persists default `destination_path` and `ExportProfile` settings (`scope`, `export_masters`, `master_mode`, `master_compression`, `export_viewing`, `viewing_format`, `viewing_quality`, `viewing_max_edge`, `folder_organization` [`preserve|preserve_by_date|by_date|custom`], `dated_template`, `undated_template`, `omit_single_frame_suffix`, `masters_subdir`, `viewing_subdir`, `overwrite`, `record_source_provenance`). Preset `folder_organization` values override custom templates unless `"custom"` is selected. Transient `selection` scopes are never persisted as defaults.

#### `POST /api/export/preview`
Plans collision-safe output paths without writing files. Accepts optional `frame_ids`, `root_id`, `folder`, and `limit` (1–25, default `8`), returning `{destination_path, total_frames, skipped_offline_count, warning, samples}` for live preview in the Export drawer.

#### `POST /api/exports`
Creates an `export_runs` record + queued `export_items` rows and dispatches a background parallel `ProcessPoolExecutor` export job. Accepts optional `frame_ids`, `root_id`, `folder`, and `workers` (`1`–`32`, capped further by RAM budget). Returns `202 Accepted` with `{"run": ..., "job": ..., "skipped_offline_count": ..., "warning": ...}`.

#### `GET /api/exports`
Lists recent export runs (newest first). Optional query param: `limit` (default `20`, clamped 1–100).

#### `GET /api/exports/{id}`
Returns export run detail and `items` (optional `?status=queued|done|failed` filter).

#### `POST /api/exports/{id}/retry`
Re-queues `failed` items (and also processes any `queued` items) in export run `{id}` without re-exporting already-completed (`done`) items and dispatches a background export job. Accepts optional `workers` (`1`–`32`). Returns `202 Accepted`.
