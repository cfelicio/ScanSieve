"""Background job runner for web-triggered scans, geometry, AI downloads, and VLM analysis."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scansieve.ai.analyzer import analyze_catalog_vlm
from scansieve.ai.runtime import (
    LlamaServerManager,
    download_runtime_and_model,
    load_ai_settings,
)
from scansieve.config import AppPaths
from scansieve.db.repository import CatalogRepository
from scansieve.db.scanner import scan_root
from scansieve.export.runner import execute_export_run
from scansieve.imaging.analyze import analyze_catalog_geometry


class JobNotCancellableError(RuntimeError):
    """Raised when attempting to cancel an active job type without cooperative cancellation."""


class BackgroundJobRunner:
    """Single-lane background executor so catalog jobs never contend on SQLite."""

    def __init__(
        self, paths: AppPaths, repo: CatalogRepository, *, no_ai: bool = False
    ) -> None:
        self.paths = paths
        self.repo = repo
        self.no_ai = no_ai
        # Clear any orphaned queued/running jobs left behind if the app previously exited mid-job.
        self.repo.reconcile_interrupted_jobs()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="scansieve-job"
        )
        self._lock = threading.Lock()
        self._closed = False
        self._active_llama: LlamaServerManager | None = None
        self._active_llama_job_id: int | None = None
        self._cancel_events: dict[int, threading.Event] = {}
        self._live_job_ids: set[int] = set()
        self._active_export_run_ids: set[int] = set()

    def _ensure_open(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("Job runner is shutting down")

    def _is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def _fail_job_preserving_counts(self, job_id: int, exc: Exception) -> None:
        existing = self.repo.get_job(job_id) or {}
        completed = int(existing.get("completed_items") or 0)
        failed = max(int(existing.get("failed_items") or 0), 1)
        self.repo.finish_job(
            job_id,
            status="failed",
            completed_items=completed,
            failed_items=failed,
            message=f"{type(exc).__name__}: {exc}",
        )

    def get_llama_server_info(self) -> tuple[bool, int | None]:
        with self._lock:
            mgr = self._active_llama
            if mgr is None:
                return False, None
            return mgr.is_running, mgr.port

    def submit_scan_and_geometry(
        self,
        root_path: Path,
        *,
        auto_analyze: bool = True,
        workers: int | None = None,
    ) -> int:
        """Queue a root scan (and optional geometry pass) and return the scan job ID immediately."""
        self._ensure_open()
        scan_job_id = self.repo.create_job(
            "scan",
            total_items=0,
            message=f"Queued scan for {root_path}",
            status="queued",
        )
        with self._lock:
            if self._closed:
                self.repo.finish_job(
                    scan_job_id,
                    status="cancelled",
                    completed_items=0,
                    failed_items=0,
                    message="Server shutting down before start",
                )
                raise RuntimeError("Job runner is shutting down")
            self._live_job_ids.add(scan_job_id)

        def _run() -> None:
            try:
                try:
                    scan_root(
                        root_path, paths=self.paths, workers=workers, job_id=scan_job_id
                    )
                except Exception as exc:
                    self._fail_job_preserving_counts(scan_job_id, exc)
                    return

                if auto_analyze and not self._is_closed():
                    geom_job_id = self.repo.create_job(
                        "analyze_geometry",
                        total_items=0,
                        message="Queued geometry & state analysis",
                        status="queued",
                    )
                    with self._lock:
                        self._live_job_ids.add(geom_job_id)
                    try:
                        analyze_catalog_geometry(
                            paths=self.paths,
                            workers=workers,
                            recompute=False,
                            job_id=geom_job_id,
                        )
                    except Exception as exc:
                        self._fail_job_preserving_counts(geom_job_id, exc)
                    finally:
                        with self._lock:
                            self._live_job_ids.discard(geom_job_id)
            finally:
                with self._lock:
                    self._live_job_ids.discard(scan_job_id)

        with self._lock:
            if self._closed:
                self._live_job_ids.discard(scan_job_id)
                self.repo.finish_job(
                    scan_job_id,
                    status="cancelled",
                    completed_items=0,
                    failed_items=0,
                    message="Server shutting down before start",
                )
                raise RuntimeError("Job runner is shutting down")
            self._executor.submit(_run)
        return scan_job_id

    def submit_geometry_analysis(
        self,
        *,
        recompute: bool = False,
        force_split: bool = False,
        workers: int | None = None,
    ) -> int:
        """Queue a standalone geometry & image-state analysis job."""
        self._ensure_open()
        job_id = self.repo.create_job(
            "analyze_geometry",
            total_items=0,
            message="Queued geometry & state analysis",
            status="queued",
        )
        with self._lock:
            self._live_job_ids.add(job_id)

        def _run() -> None:
            try:
                analyze_catalog_geometry(
                    paths=self.paths,
                    workers=workers,
                    recompute=recompute,
                    force_split=force_split,
                    job_id=job_id,
                )
            except Exception as exc:
                self._fail_job_preserving_counts(job_id, exc)
            finally:
                with self._lock:
                    self._live_job_ids.discard(job_id)

        with self._lock:
            if self._closed:
                self._live_job_ids.discard(job_id)
                self.repo.finish_job(
                    job_id,
                    status="cancelled",
                    completed_items=0,
                    failed_items=0,
                    message="Server shutting down before start",
                )
                raise RuntimeError("Job runner is shutting down")
            self._executor.submit(_run)
        return job_id

    def submit_ai_download(
        self,
        *,
        backend: str = "auto",
        model_profile: str = "default",
        force: bool = False,
    ) -> int:
        """Queue managed llama-server + VLM GGUF download job."""
        if self.no_ai:
            raise ValueError(
                "Server was started with --no-ai; AI downloads are disabled."
            )
        self._ensure_open()
        job_id = self.repo.create_job(
            "ai_download",
            total_items=0,
            message=f"Queued download ({backend}, {model_profile})",
            status="queued",
        )
        with self._lock:
            self._live_job_ids.add(job_id)

        def _run() -> None:
            try:
                download_runtime_and_model(
                    paths=self.paths,
                    backend=backend,
                    model_profile=model_profile,
                    job_id=job_id,
                    repo=self.repo,
                    force=force,
                )
            except Exception as exc:
                self._fail_job_preserving_counts(job_id, exc)
            finally:
                with self._lock:
                    self._live_job_ids.discard(job_id)

        with self._lock:
            if self._closed:
                self._live_job_ids.discard(job_id)
                self.repo.finish_job(
                    job_id,
                    status="cancelled",
                    completed_items=0,
                    failed_items=0,
                    message="Server shutting down before start",
                )
                raise RuntimeError("Job runner is shutting down")
            self._executor.submit(_run)
        return job_id

    def submit_vlm_analysis(
        self,
        *,
        reanalyze: bool = False,
        endpoint_url: str | None = None,
        model_name: str | None = None,
        confidence_threshold: float | None = None,
        corner_zoom: bool | None = None,
    ) -> int:
        """Queue VLM orientation & quartz date OCR analysis job."""
        settings = load_ai_settings(self.repo)
        if self.no_ai or (settings.mode == "disabled" and not endpoint_url):
            raise ValueError("AI analysis is disabled (--no-ai mode).")
        self._ensure_open()

        job_id = self.repo.create_job(
            "analyze_vlm",
            total_items=0,
            message="Queued AI orientation & date OCR analysis",
            status="queued",
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[job_id] = cancel_ev
            self._live_job_ids.add(job_id)

        def _run() -> None:
            mgr: LlamaServerManager | None = None
            try:
                if cancel_ev.is_set():
                    self.repo.finish_job(
                        job_id,
                        status="cancelled",
                        completed_items=0,
                        failed_items=0,
                        message="Cancelled by user",
                    )
                    return

                use_managed = not endpoint_url and settings.mode == "managed"
                if use_managed:
                    mgr = LlamaServerManager(
                        self.paths,
                        backend=settings.backend,
                        model_profile=settings.model_profile,
                        gpu_layers=settings.gpu_layers,
                        ctx_size=settings.ctx_size,
                        parallel_slots=settings.parallel_slots,
                        idle_timeout_s=float(settings.idle_timeout_s),
                    )
                    with self._lock:
                        if cancel_ev.is_set():
                            self.repo.finish_job(
                                job_id,
                                status="cancelled",
                                completed_items=0,
                                failed_items=0,
                                message="Cancelled by user",
                            )
                            return
                        self._active_llama = mgr
                        self._active_llama_job_id = job_id

                analyze_catalog_vlm(
                    paths=self.paths,
                    reanalyze=reanalyze,
                    endpoint_url=endpoint_url,
                    model_name=model_name,
                    confidence_threshold=confidence_threshold,
                    corner_zoom=corner_zoom,
                    job_id=job_id,
                    supervisor=mgr,
                    stop_supervisor_on_finish=True,
                    cancel_event=cancel_ev,
                )
            except Exception as exc:
                if cancel_ev.is_set():
                    existing = self.repo.get_job(job_id) or {}
                    self.repo.finish_job(
                        job_id,
                        status="cancelled",
                        completed_items=int(existing.get("completed_items") or 0),
                        failed_items=int(existing.get("failed_items") or 0),
                        message="Cancelled by user",
                    )
                else:
                    self._fail_job_preserving_counts(job_id, exc)
            finally:
                if mgr is not None:
                    mgr.stop()
                with self._lock:
                    if self._active_llama is mgr:
                        self._active_llama = None
                        self._active_llama_job_id = None
                    self._cancel_events.pop(job_id, None)
                    self._live_job_ids.discard(job_id)

        with self._lock:
            if self._closed:
                self._cancel_events.pop(job_id, None)
                self._live_job_ids.discard(job_id)
                self.repo.finish_job(
                    job_id,
                    status="cancelled",
                    completed_items=0,
                    failed_items=0,
                    message="Server shutting down before start",
                )
                raise RuntimeError("Job runner is shutting down")
            self._executor.submit(_run)
        return job_id

    def cancel_job(self, job_id: int) -> dict[str, Any] | None:
        """Request cooperative cancellation of a queued or running background job."""
        job = self.repo.get_job(job_id)
        if job is None:
            return None
        if job["status"] not in ("queued", "running"):
            return job

        mgr_to_stop: LlamaServerManager | None = None
        has_cancel_hook = False
        is_live_job = False
        with self._lock:
            cancel_ev = self._cancel_events.get(job_id)
            if cancel_ev is not None:
                cancel_ev.set()
                has_cancel_hook = True
            is_live_job = job_id in self._live_job_ids
            if self._active_llama is not None and self._active_llama_job_id == job_id:
                mgr_to_stop = self._active_llama

        if has_cancel_hook:
            if job["status"] == "queued":
                self.repo.finish_job(
                    job_id,
                    status="cancelled",
                    completed_items=int(job.get("completed_items") or 0),
                    failed_items=int(job.get("failed_items") or 0),
                    message="Cancelled by user",
                    only_active=True,
                )
            else:
                self.repo.update_job(job_id, message="Cancelling...", only_active=True)
        elif is_live_job:
            raise JobNotCancellableError(
                f"Job #{job_id} ({job['job_type']}) does not support cooperative cancellation yet"
            )
        else:
            # Orphaned DB job record with no live worker -> mark cancelled cleanly
            self.repo.finish_job(
                job_id,
                status="cancelled",
                completed_items=int(job.get("completed_items") or 0),
                failed_items=int(job.get("failed_items") or 0),
                message="Cancelled by user",
                only_active=True,
            )

        if mgr_to_stop is not None:
            mgr_to_stop.stop()

        return self.repo.get_job(job_id)

    def submit_export_run(
        self,
        run_id: int,
        *,
        workers: int | None = None,
        skipped_offline_count: int = 0,
    ) -> int:
        """Queue execution of an export_runs record in the background."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Job runner is shutting down")
            if run_id in self._active_export_run_ids:
                raise ValueError(f"Export run #{run_id} is already queued or running")
            self._active_export_run_ids.add(run_id)
        try:
            job_id = self.repo.create_job(
                "export",
                total_items=0,
                message=f"Queued export run #{run_id}",
                status="queued",
            )
        except Exception:
            with self._lock:
                self._active_export_run_ids.discard(run_id)
            raise
        with self._lock:
            self._live_job_ids.add(job_id)

        def _run() -> None:
            try:
                execute_export_run(
                    run_id,
                    paths=self.paths,
                    workers=workers,
                    job_id=job_id,
                    skipped_offline_count=skipped_offline_count,
                )
            except Exception as exc:
                self.repo.update_export_run(run_id, status="failed")
                self._fail_job_preserving_counts(job_id, exc)
            finally:
                with self._lock:
                    self._active_export_run_ids.discard(run_id)
                    self._live_job_ids.discard(job_id)

        with self._lock:
            if self._closed:
                self._active_export_run_ids.discard(run_id)
                self._live_job_ids.discard(job_id)
                self.repo.finish_job(
                    job_id,
                    status="cancelled",
                    completed_items=0,
                    failed_items=0,
                    message="Server shutting down before start",
                )
                raise RuntimeError("Job runner is shutting down")
            self._executor.submit(_run)
        return job_id

    def submit_export_retry(
        self,
        run_id: int,
        *,
        workers: int | None = None,
    ) -> int:
        """Queue retry of failed/queued items in an existing export run."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Job runner is shutting down")
            if run_id in self._active_export_run_ids:
                raise ValueError(f"Export run #{run_id} is already queued or running")
            self._active_export_run_ids.add(run_id)
        try:
            self.repo.prepare_export_retry(run_id)
            job_id = self.repo.create_job(
                "export",
                total_items=0,
                message=f"Queued retry for export run #{run_id}",
                status="queued",
            )
        except Exception:
            with self._lock:
                self._active_export_run_ids.discard(run_id)
            raise
        with self._lock:
            self._live_job_ids.add(job_id)

        def _run() -> None:
            try:
                execute_export_run(
                    run_id, paths=self.paths, workers=workers, job_id=job_id
                )
            except Exception as exc:
                self.repo.update_export_run(run_id, status="failed")
                self._fail_job_preserving_counts(job_id, exc)
            finally:
                with self._lock:
                    self._active_export_run_ids.discard(run_id)
                    self._live_job_ids.discard(job_id)

        with self._lock:
            if self._closed:
                self._active_export_run_ids.discard(run_id)
                self._live_job_ids.discard(job_id)
                self.repo.finish_job(
                    job_id,
                    status="cancelled",
                    completed_items=0,
                    failed_items=0,
                    message="Server shutting down before start",
                )
                raise RuntimeError("Job runner is shutting down")
            self._executor.submit(_run)
        return job_id

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            for ev in self._cancel_events.values():
                ev.set()
            mgr = self._active_llama
            self._active_llama = None
            self._active_llama_job_id = None
        if mgr is not None:
            mgr.stop()
        self._executor.shutdown(wait=True, cancel_futures=False)
