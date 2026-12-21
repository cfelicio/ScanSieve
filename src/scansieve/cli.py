"""ScanSieve CLI entry point."""

from __future__ import annotations

import multiprocessing
from pathlib import Path
from typing import Annotated

import typer

from scansieve.ai.analyzer import analyze_catalog_vlm
from scansieve.ai.manifest import detect_hardware_capabilities
from scansieve.ai.runtime import download_runtime_and_model, get_runtime_status
from scansieve.config import DEFAULT_SERVER_HOST, DEFAULT_SERVER_PORT, get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.db.scanner import scan_root
from scansieve.export.profile import ExportProfile
from scansieve.export.runner import retry_export_run, run_export
from scansieve.imaging.analyze import analyze_catalog_geometry
from scansieve.imaging.color import load_proxy_image
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.loader import inspect_file, load_full_image
from scansieve.imaging.pipeline import FrameRecipe, compute_before_after
from scansieve.web.app import run_server

app = typer.Typer(
    name="scansieve",
    no_args_is_help=True,
    help="ScanSieve: local-first 16-bit film scan processor.",
)

ai_app = typer.Typer(
    name="ai",
    no_args_is_help=True,
    help="Manage local llama.cpp runtime and open-weight VLM models.",
)
app.add_typer(ai_app, name="ai")


@app.command()
def inspect(
    file: Annotated[
        Path, typer.Argument(help="Path to a .NEF, .TIF, or .TIFF scan file.")
    ],
    header_only: Annotated[
        bool,
        typer.Option(
            "--header-only",
            help="Inspect IFD headers without decoding full pixel array.",
        ),
    ] = False,
) -> None:
    """Inspect SubIFD selection, 16-bit dimensions, ICC profile, and scanner metadata."""
    try:
        if header_only:
            meta = inspect_file(file)
            dtype_str = f"uint{meta.bit_depth}"
            timing_label = f"Inspect time : {meta.inspect_ms:.2f} ms (header only)"
        else:
            arr, meta = load_full_image(file)
            dtype_str = str(arr.dtype)
            timing_label = f"Load time    : {meta.load_ms:.2f} ms (inspect {meta.inspect_ms:.2f} ms)"
    except Exception as exc:
        typer.secho(f"Error inspecting {file}: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    dpi_str = (
        f"{meta.dpi_x:g} x {meta.dpi_y:g} DPI"
        if meta.dpi_x is not None and meta.dpi_y is not None
        else "unknown"
    )
    typer.echo(f"File         : {meta.path}")
    typer.echo(f"Selected IFD : {meta.selected_ifd_label}")
    typer.echo(f"Dimensions   : {meta.width} x {meta.height} px")
    typer.echo(f"Bit depth    : {meta.bit_depth}-bit ({dtype_str})")
    typer.echo(
        f"Channels     : {meta.channels} (IR channel: {'yes' if meta.has_ir_channel else 'no'})"
    )
    typer.echo(f"ICC profile  : {meta.icc_name or 'none'}")
    typer.echo(f"Make         : {meta.scanner_make or 'unknown'}")
    typer.echo(f"Model        : {meta.scanner_model or 'unknown'}")
    typer.echo(f"Software     : {meta.scanner_software or 'unknown'}")
    typer.echo(f"Scan time    : {meta.scan_datetime or 'unknown'}")
    typer.echo(f"Resolution   : {dpi_str}")
    typer.echo(timing_label)


@app.command()
def scan(
    folder: Annotated[
        Path, typer.Argument(help="Root folder of scanned .NEF/.TIFF files.")
    ],
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers", min=1, help="Worker processes (default: min(cpu_count, 16))."
        ),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Ingest a folder of film scans into catalog.db and generate color-managed previews."""
    paths = get_app_paths(data_dir)
    try:
        summary = scan_root(folder, paths=paths, workers=workers)
    except Exception as exc:
        typer.secho(f"Scan failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if not summary.root_online:
        typer.secho(
            f"Root offline/unmounted ({summary.root_path}); existing catalog records preserved.",
            fg=typer.colors.YELLOW,
        )
        return

    typer.echo(f"Root         : {summary.root_path} (id={summary.root_id})")
    typer.echo(f"Discovered   : {summary.total_discovered}")
    typer.echo(f"Ingested     : {summary.ingested}")
    typer.echo(
        f"Skipped      : {summary.skipped_unchanged} (restored online: {summary.restored_online})"
    )
    typer.echo(f"Marked offline: {summary.marked_offline}")
    typer.echo(f"Errors       : {summary.errors}")
    typer.echo(f"Elapsed      : {summary.elapsed_ms:.2f} ms")
    typer.echo(f"Catalog DB   : {paths.db_path}")
    if summary.errors > 0 and summary.ingested == 0 and summary.skipped_unchanged == 0:
        raise typer.Exit(code=1)


@app.command()
def status(
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Print summary counts of cataloged roots, source files, frames, and errors."""
    paths = get_app_paths(data_dir)
    if not paths.db_path.exists():
        typer.echo(f"No catalog found at {paths.db_path}")
        return

    try:
        repo = CatalogRepository(paths.db_path)
        summary = repo.get_status_summary()
    except Exception as exc:
        typer.secho(
            f"Failed to read catalog status: {exc}", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=1) from exc
    roots = summary["roots"]
    sources = summary["source_files"]
    frames = summary["frames"]

    typer.echo(f"Catalog      : {paths.db_path}")
    typer.echo(
        f"Roots        : {roots['total']} total ({roots['online']} online, {roots['offline']} offline)"
    )
    typer.echo(
        f"Source files : {sources['total']} total "
        f"({sources['active']} active, {sources['offline']} offline, {sources['error']} error)"
    )
    typer.echo(
        f"Frames       : {frames['total']} total "
        f"({frames['pending']} pending, {frames['approved']} approved, "
        f"{frames['rejected']} rejected, {frames['needs_review']} needs review)"
    )
    if summary["errors"]:
        typer.echo("Recent errors:")
        for err in summary["errors"]:
            typer.echo(f"  - {err['path']}: {err['error']}")


@app.command("analyze-geometry")
def analyze_geometry_cmd(
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers", min=1, help="Worker processes (default: min(cpu_count, 16))."
        ),
    ] = None,
    recompute: Annotated[
        bool,
        typer.Option(
            "--recompute",
            help="Re-run geometry and state analysis on already analyzed files.",
        ),
    ] = False,
    force_split: Annotated[
        bool,
        typer.Option(
            "--force-split",
            help="Force multi-frame strip splitting even on borderline layouts.",
        ),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Detect frame borders, deskew, multi-frame strips, B&W, and uninverted negatives."""
    paths = get_app_paths(data_dir)
    if not paths.db_path.exists():
        typer.secho(
            f"No catalog found at {paths.db_path}. Run 'scansieve scan' first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        summary = analyze_catalog_geometry(
            paths=paths,
            workers=workers,
            recompute=recompute,
            force_split=force_split,
        )
    except Exception as exc:
        typer.secho(f"Geometry analysis failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Active sources : {summary.total_sources}")
    typer.echo(
        f"Analyzed       : {summary.analyzed} (skipped: {summary.skipped}, errors: {summary.errors})"
    )
    typer.echo(
        f"Multi-frame    : {summary.multiframe_sources} sources -> {summary.total_frames_written} total frames"
    )
    typer.echo(f"B&W frames     : {summary.bw_frames}")
    typer.echo(f"Uninverted neg : {summary.uninverted_frames}")
    typer.echo(f"Needs review   : {summary.needs_review_frames}")
    typer.echo(f"Elapsed        : {summary.elapsed_ms:.2f} ms")
    if summary.errors > 0 and summary.analyzed == 0:
        raise typer.Exit(code=1)


@app.command("test-render")
def test_render_cmd(
    frame_id: Annotated[
        int, typer.Argument(help="Frame ID from catalog.db to render.")
    ],
    out_dir: Annotated[
        Path,
        typer.Option(
            "--out-dir",
            help="Directory where before.jpg and after.jpg will be written.",
        ),
    ],
    full_res: Annotated[
        bool,
        typer.Option(
            "--full-res",
            help="Render from original full-resolution scan instead of 16-bit proxy.",
        ),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Render side-by-side before.jpg and after.jpg for a cataloged frame."""
    paths = get_app_paths(data_dir)
    if not paths.db_path.exists():
        typer.secho(
            f"No catalog found at {paths.db_path}", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=1)

    try:
        repo = CatalogRepository(paths.db_path)
        row = repo.get_frame_with_source(frame_id)
        if row is None:
            typer.secho(
                f"Frame {frame_id} not found in catalog.", fg=typer.colors.RED, err=True
            )
            raise typer.Exit(code=1)

        proxy_rel = row["proxy_rel_path"]
        proxy_abs = (paths.data_dir / proxy_rel) if proxy_rel else None
        if not full_res and proxy_abs is not None and proxy_abs.is_file():
            img = load_proxy_image(proxy_abs)
            src_mode = "16-bit proxy"
        else:
            img, _ = load_full_image(Path(str(row["abs_path_norm"])))
            src_mode = "full-res source"

        frame_geom = FrameGeometry(
            frame_index=int(row["frame_index"]),
            crop_x=float(row["crop_x"]),
            crop_y=float(row["crop_y"]),
            crop_w=float(row["crop_w"]),
            crop_h=float(row["crop_h"]),
            deskew_deg=float(row["deskew_deg"]),
            crop_confidence=float(row["crop_confidence"]),
            rotation_deg=int(row["rotation_deg"]),
        )
        recipe = FrameRecipe.from_json_str(row["recipe_json"])
        icc_bytes = bytes(row["icc_bytes"]) if row["icc_bytes"] is not None else None
        is_bw = bool(row["is_bw"])

        before_bytes, after_bytes = compute_before_after(
            img,
            frame_geom,
            recipe,
            icc_bytes=icc_bytes,
            is_bw=is_bw,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        before_path = out_dir / "before.jpg"
        after_path = out_dir / "after.jpg"
        before_path.write_bytes(before_bytes)
        after_path.write_bytes(after_bytes)
    except typer.Exit:
        raise
    except Exception as exc:
        typer.secho(f"Render failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Frame ID       : {frame_id} (source_file_id={row['source_file_id']}, index={row['frame_index']})"
    )
    typer.echo(
        f"Input          : {src_mode} ({img.shape[1]}x{img.shape[0]} {img.dtype})"
    )
    typer.echo(
        f"Crop           : ({frame_geom.crop_x:.4f}, {frame_geom.crop_y:.4f}, {frame_geom.crop_w:.4f}, {frame_geom.crop_h:.4f}) deskew={frame_geom.deskew_deg:+.2f}°"
    )
    typer.echo(
        f"State          : is_bw={is_bw}, invert_negative={recipe.invert_negative}"
    )
    typer.echo(f"Wrote before   : {before_path}")
    typer.echo(f"Wrote after    : {after_path}")


@app.command()
def serve(
    port: Annotated[
        int,
        typer.Option(
            "--port", min=1, max=65535, help="Loopback TCP port to listen on."
        ),
    ] = DEFAULT_SERVER_PORT,
    open_browser: Annotated[
        bool,
        typer.Option(
            "--open", help="Open the ScanSieve review UI in the default browser."
        ),
    ] = False,
    no_ai: Annotated[
        bool,
        typer.Option(
            "--no-ai", help="Run without local AI runtime downloads or inference."
        ),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Start the loopback-only ScanSieve web review server on 127.0.0.1."""
    paths = get_app_paths(data_dir)
    typer.echo(f"ScanSieve Web UI : http://{DEFAULT_SERVER_HOST}:{port}/")
    typer.echo(f"Data directory   : {paths.data_dir}")
    if no_ai:
        typer.echo("AI mode          : disabled (--no-ai)")
    typer.echo("Press Ctrl+C to stop.")
    try:
        run_server(
            port=port, data_dir=paths.data_dir, open_browser=open_browser, no_ai=no_ai
        )
    except Exception as exc:
        typer.secho(f"Server failed to start: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@ai_app.command("status")
def ai_status_cmd(
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Show detected hardware capabilities and local VLM runtime installation status."""
    paths = get_app_paths(data_dir)
    try:
        repo = CatalogRepository(paths.db_path) if paths.db_path.exists() else None
        st = get_runtime_status(paths, repo)
    except Exception as exc:
        typer.secho(f"Failed to read AI status: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    hw = st["hardware"]
    inst = st["installed"]
    typer.echo(f"Platform         : {hw['os_name']}/{hw['arch']}")
    typer.echo(
        f"Recommended      : {hw['recommended_backend']} (available: {', '.join(hw['available_backends']) or 'cpu'})"
    )
    if hw["gpu_name"]:
        typer.echo(f"GPU              : {hw['gpu_name']}")
    typer.echo(
        f"Binary installed : {'yes' if inst['binary_installed'] else 'no'} ({inst['binary_path'] or '-'})"
    )
    typer.echo(
        f"Model installed  : {'yes' if inst['model_installed'] else 'no'} ({inst['model_profile'] or '-'})"
    )


@ai_app.command("download")
def ai_download_cmd(
    backend: Annotated[
        str,
        typer.Option(
            "--backend", help="Acceleration backend: auto, cuda, vulkan, metal, or cpu."
        ),
    ] = "auto",
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="VLM model profile: lite, default, qwen3_8b, quality (Qwen3-VL-8B Q8_0), or ultra (Qwen3-VL-30B-A3B).",
        ),
    ] = "default",
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Re-download and re-verify files even if already installed."
        ),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Download pinned llama-server binary and VLM GGUF + mmproj into data/runtime/."""
    paths = get_app_paths(data_dir)
    hw = detect_hardware_capabilities()
    typer.echo(
        f"Hardware         : {hw.os_name}/{hw.arch} (recommended={hw.recommended_backend}"
        f"{', gpu=' + hw.gpu_name if hw.gpu_name else ''})"
    )
    typer.echo(f"Target           : backend={backend}, model={model}")
    typer.echo(f"Runtime dir      : {paths.runtime_dir}")
    try:
        info = download_runtime_and_model(
            paths=paths,
            backend=backend,
            model_profile=model,
            force=force,
        )
    except Exception as exc:
        typer.secho(f"Download failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Installed binary : {info.binary_path} ({info.release_tag}, {info.backend})"
    )
    typer.echo(f"Installed model  : {info.model_path}")
    typer.echo(f"Installed mmproj : {info.mmproj_path}")


@app.command("analyze-ai")
def analyze_ai_cmd(
    endpoint: Annotated[
        str | None,
        typer.Option(
            "--endpoint",
            help="External OpenAI-compatible vision API base URL (e.g. http://127.0.0.1:8080/v1).",
        ),
    ] = None,
    model_name: Annotated[
        str | None,
        typer.Option("--model-name", help="Model name to send when using --endpoint."),
    ] = None,
    reanalyze: Annotated[
        bool,
        typer.Option(
            "--reanalyze",
            help="Re-run VLM analysis on frames that were already analyzed.",
        ),
    ] = False,
    no_ai: Annotated[
        bool,
        typer.Option(
            "--no-ai",
            help="Skip AI analysis cleanly without downloading or launching llama-server.",
        ),
    ] = False,
    threshold: Annotated[
        float | None,
        typer.Option(
            "--threshold",
            min=0.0,
            max=1.0,
            help="Confidence threshold below which needs_review is flagged.",
        ),
    ] = None,
    no_corner_zoom: Annotated[
        bool,
        typer.Option(
            "--no-corner-zoom",
            help="Disable second-pass corner zoom for quartz date stamps.",
        ),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Detect upright orientation and imprinted quartz dates via local or external VLM."""
    if no_ai:
        if endpoint:
            typer.secho(
                "Warning: --endpoint is ignored when --no-ai is set.",
                fg=typer.colors.YELLOW,
                err=True,
            )
        typer.echo(
            "AI analysis skipped (--no-ai mode active; non-AI features unaffected)."
        )
        return

    paths = get_app_paths(data_dir)
    if not paths.db_path.exists():
        typer.secho(
            f"No catalog found at {paths.db_path}. Run 'scansieve scan' first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        summary = analyze_catalog_vlm(
            paths=paths,
            reanalyze=reanalyze,
            endpoint_url=endpoint,
            model_name=model_name,
            confidence_threshold=threshold,
            corner_zoom=(False if no_corner_zoom else None),
        )
    except Exception as exc:
        typer.secho(f"AI analysis failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Target frames  : {summary.total_frames}")
    typer.echo(f"Analyzed       : {summary.analyzed} (errors: {summary.errors})")
    typer.echo(f"Rotated        : {summary.rotated_frames}")
    typer.echo(
        f"Dated          : {summary.dated_frames} (corner zooms: {summary.corner_zoom_queries}, roll-resolved: {summary.roll_resolved_frames})"
    )
    typer.echo(f"Needs review   : {summary.needs_review_frames}")
    typer.echo(f"Elapsed        : {summary.elapsed_ms:.2f} ms")
    if summary.errors > 0 and summary.analyzed == 0:
        raise typer.Exit(code=1)


@app.command("export")
def export_cmd(
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Destination root folder for exported masters and viewing copies.",
        ),
    ] = None,
    retry: Annotated[
        int | None,
        typer.Option(
            "--retry",
            min=1,
            help="Retry failed/queued items from an existing export run ID.",
        ),
    ] = None,
    scope: Annotated[
        str,
        typer.Option("--scope", help="Frame scope: approved, non_rejected, or all."),
    ] = "approved",
    folder_mode: Annotated[
        str,
        typer.Option(
            "--folder-mode",
            help="Folder structure: preserve (default), preserve_by_date, by_date, or custom.",
        ),
    ] = "preserve",
    dated_template: Annotated[
        str | None,
        typer.Option(
            "--dated-template",
            help="Custom output template for dated frames (with --folder-mode custom).",
        ),
    ] = None,
    undated_template: Annotated[
        str | None,
        typer.Option(
            "--undated-template",
            help="Custom output template for undated frames (with --folder-mode custom).",
        ),
    ] = None,
    masters: Annotated[
        bool,
        typer.Option(
            "--masters/--no-masters",
            help="Export 16-bit lossless archival TIFF masters.",
        ),
    ] = True,
    viewing: Annotated[
        bool,
        typer.Option("--viewing/--no-viewing", help="Export sRGB viewing copies."),
    ] = True,
    master_mode: Annotated[
        str,
        typer.Option(
            "--master-mode",
            help="Master render mode: toned_master or geometry_only_master.",
        ),
    ] = "toned_master",
    compression: Annotated[
        str,
        typer.Option(
            "--compression",
            help="TIFF lossless compression: deflate (universal), lzw, zstd, or none.",
        ),
    ] = "deflate",
    viewing_format: Annotated[
        str,
        typer.Option(
            "--viewing-format", help="Viewing copy format: jpeg, avif, or webp."
        ),
    ] = "jpeg",
    quality: Annotated[
        int,
        typer.Option("--quality", min=1, max=100, help="Viewing copy quality (1-100)."),
    ] = 92,
    max_edge: Annotated[
        int | None,
        typer.Option(
            "--max-edge",
            min=64,
            help="Optional max long-edge resize for viewing copies.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output files instead of adding numeric suffixes.",
        ),
    ] = False,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers", min=1, help="Worker processes (default: min(cpu_count, 16))."
        ),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir", help="Override portable data directory (default: ./data)."
        ),
    ] = None,
) -> None:
    """Export 16-bit archival TIFF masters and/or sRGB viewing copies in parallel."""
    paths = get_app_paths(data_dir)
    if not paths.db_path.exists():
        typer.secho(
            f"No catalog found at {paths.db_path}. Run 'scansieve scan' first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if retry is not None:
        if out is not None:
            typer.secho(
                "Warning: --out is ignored when --retry is specified.",
                fg=typer.colors.YELLOW,
                err=True,
            )
        try:
            summary = retry_export_run(retry, paths=paths, workers=workers)
        except Exception as exc:
            typer.secho(f"Export retry failed: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc
    else:
        if out is None:
            typer.secho(
                "Either --out <dir> or --retry <run_id> is required.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)

        resolved_mode = master_mode.strip().lower()
        try:
            profile_kwargs: dict[str, object] = {
                "scope": scope.strip().lower(),
                "folder_organization": folder_mode.strip().lower(),
                "export_masters": masters,
                "master_mode": resolved_mode,
                "master_compression": compression,
                "export_viewing": viewing,
                "viewing_format": viewing_format,
                "viewing_quality": quality,
                "viewing_max_edge": max_edge,
                "overwrite": overwrite,
            }
            if dated_template is not None:
                profile_kwargs["dated_template"] = dated_template
            if undated_template is not None:
                profile_kwargs["undated_template"] = undated_template
            profile = ExportProfile(**profile_kwargs)  # type: ignore[arg-type]
            summary = run_export(out, profile, paths=paths, workers=workers)
        except Exception as exc:
            typer.secho(f"Export failed: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

    typer.echo(f"Export Run     : #{summary.run_id} ({summary.status})")
    typer.echo(f"Destination    : {summary.destination_path}")
    typer.echo(
        f"Exported       : {summary.completed_items}/{summary.total_items} "
        f"(failed: {summary.failed_items}, skipped already-done: {summary.skipped_done})"
    )
    typer.echo(f"Elapsed        : {summary.elapsed_ms:.2f} ms")
    if summary.skipped_offline_count > 0:
        typer.secho(
            summary.warning_message
            or f"Warning: skipped {summary.skipped_offline_count} frame(s) from offline source folder(s).",
            fg=typer.colors.YELLOW,
        )
    if summary.failed_items > 0:
        typer.secho(
            f"Some items failed. Retry failed items with: scansieve export --retry {summary.run_id}",
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(code=1)


def main() -> None:
    """CLI entry point."""
    multiprocessing.freeze_support()
    app()


if __name__ == "__main__":
    main()
