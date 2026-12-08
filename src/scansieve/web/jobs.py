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


class BackgroundJobRunner:
    """Single-lane background executor so catalog jobs never contend on SQLite."""

    def __init__(self, paths: AppPaths, repo: CatalogRepository, *, no_ai: bool = False) -> None:
        self.paths = paths
        self.repo = repo
        self.no_ai = no_ai
        # Clear any orphaned queued/running jobs left behind if the app previously exited mid-job.
        self.repo.reconcile_interrupted_jobs()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scansieve-job")
        self._lock = threading.Lock()
        self._closed = False
        self._active_llama: LlamaServerManager | None = None
        self._active_llama_job_id: int | None = None
        self._cancel_events: dict[int, threading.Event] = {}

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
        scan_job_id = self.repo.create_job(
            "scan",
            total_items=0,
            message=f"Queued scan for {root_path}",
            status="queued",
        )

        def _run() -> None:
            try:
                scan_root(root_path, paths=self.paths, workers=workers, job_id=scan_job_id)
            except Exception as exc:
                self.repo.finish_job(
                    scan_job_id,
                    status="failed",
                    completed_items=0,
                    failed_items=1,
                    message=f"{type(exc).__name__}: {exc}",
                )
                return

            if auto_analyze and not self._closed:
                geom_job_id = self.repo.create_job(
                    "analyze_geometry",
                    total_items=0,
                    message="Queued geometry & state analysis",
                    status="queued",
                )
                try:
                    analyze_catalog_geometry(
                        paths=self.paths,
                        workers=workers,
                        recompute=False,
                        job_id=geom_job_id,
                    )
                except Exception as exc:
                    self.repo.finish_job(
                        geom_job_id,
                        status="failed",
                        completed_items=0,
                        failed_items=1,
                        message=f"{type(exc).__name__}: {exc}",
                    )

        with self._lock:
            if not self._closed:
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
        job_id = self.repo.create_job(
            "analyze_geometry",
            total_items=0,
            message="Queued geometry & state analysis",
            status="queued",
        )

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
                self.repo.finish_job(
                    job_id,
                    status="failed",
                    completed_items=0,
                    failed_items=1,
                    message=f"{type(exc).__name__}: {exc}",
                )

        with self._lock:
            if not self._closed:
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
            raise ValueError("Server was started with --no-ai; AI downloads are disabled.")
        job_id = self.repo.create_job(
            "ai_download",
            total_items=0,
            message=f"Queued download ({backend}, {model_profile})",
            status="queued",
        )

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
                self.repo.finish_job(
                    job_id,
                    status="failed",
                    completed_items=0,
                    failed_items=1,
                    message=f"{type(exc).__name__}: {exc}",
                )

        with self._lock:
            if not self._closed:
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

        job_id = self.repo.create_job(
            "analyze_vlm",
            total_items=0,
            message="Queued AI orientation & date OCR analysis",
            status="queued",
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[job_id] = cancel_ev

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
                    self.repo.finish_job(
                        job_id,
                        status="cancelled",
                        completed_items=0,
                        failed_items=0,
                        message="Cancelled by user",
                    )
                else:
                    self.repo.finish_job(
                        job_id,
                        status="failed",
                        completed_items=0,
                        failed_items=1,
                        message=f"{type(exc).__name__}: {exc}",
                    )
            finally:
                if mgr is not None:
                    mgr.stop()
                with self._lock:
                    if self._active_llama is mgr:
                        self._active_llama = None
                        self._active_llama_job_id = None
                    self._cancel_events.pop(job_id, None)

        with self._lock:
            if not self._closed:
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
        with self._lock:
            cancel_ev = self._cancel_events.get(job_id)
            if cancel_ev is not None:
                cancel_ev.set()
                has_cancel_hook = True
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
                )
            else:
                self.repo.update_job(job_id, message="Cancelling...")
        else:
            # No live worker hook (e.g. stale job record) -> mark cancelled immediately
            self.repo.finish_job(
                job_id,
                status="cancelled",
                completed_items=int(job.get("completed_items") or 0),
                failed_items=int(job.get("failed_items") or 0),
                message="Cancelled by user",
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
        job_id = self.repo.create_job(
            "export",
            total_items=0,
            message=f"Queued export run #{run_id}",
            status="queued",
        )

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
                self.repo.finish_job(
                    job_id,
                    status="failed",
                    completed_items=0,
                    failed_items=1,
                    message=f"{type(exc).__name__}: {exc}",
                )

        with self._lock:
            if not self._closed:
                self._executor.submit(_run)
        return job_id

    def submit_export_retry(
        self,
        run_id: int,
        *,
        workers: int | None = None,
    ) -> int:
        """Queue retry of failed/queued items in an existing export run."""
        self.repo.prepare_export_retry(run_id)
        job_id = self.repo.create_job(
            "export",
            total_items=0,
            message=f"Queued retry for export run #{run_id}",
            status="queued",
        )

        def _run() -> None:
            try:
                execute_export_run(run_id, paths=self.paths, workers=workers, job_id=job_id)
            except Exception as exc:
                self.repo.update_export_run(run_id, status="failed")
                self.repo.finish_job(
                    job_id,
                    status="failed",
                    completed_items=0,
                    failed_items=1,
                    message=f"{type(exc).__name__}: {exc}",
                )

        with self._lock:
            if not self._closed:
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
