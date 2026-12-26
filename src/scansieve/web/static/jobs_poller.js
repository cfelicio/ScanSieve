/**
 * Background job polling, progress bar/banner sync, and VLM cancellation controller.
 */

import * as api from "/api.js";

export function createJobsPoller({
  el,
  state,
  showToast,
  refreshRoots,
  refreshFrames,
  refreshAiStatus,
  updateAiTopbarButton,
  refreshExportRuns,
}) {
  function trackStartedJob(job) {
    if (!job || !job.id) return;
    state.lastActiveJobIds.add(job.id);
    state.knownFinishedJobIds.delete(job.id);
  }

  function scheduleJobPoll(ms) {
    clearTimeout(state.jobTimer);
    state.jobTimer = setTimeout(pollJobs, ms);
  }

  function pollJobsSoon() {
    clearTimeout(state.jobTimer);
    state.jobTimer = setTimeout(pollJobs, 200);
  }

  async function pollJobs() {
    try {
      const data = await api.fetchJobs(12);
      const jobs = data.jobs || [];
      const active = jobs.find((j) => j.status === "queued" || j.status === "running");

      if (!state.jobsInitialized) {
        for (const j of jobs) {
          if (
            (j.status === "completed" || j.status === "failed" || j.status === "cancelled") &&
            !state.lastActiveJobIds.has(j.id)
          ) {
            state.knownFinishedJobIds.add(j.id);
          }
        }
        state.jobsInitialized = true;
      }

      const nowActiveIds = new Set(
        jobs.filter((j) => j.status === "queued" || j.status === "running").map((j) => j.id)
      );
      let anyFinished = false;
      let newlyFailedJob = null;
      let newlyWarnJob = null;
      let newlyCompletedJob = null;

      for (const j of jobs) {
        if (j.status === "completed" || j.status === "failed" || j.status === "cancelled") {
          const wasTracked = state.lastActiveJobIds.has(j.id);
          const isNewlyFinished = !state.knownFinishedJobIds.has(j.id);
          if (wasTracked || isNewlyFinished) {
            anyFinished = true;
            state.knownFinishedJobIds.add(j.id);
            if (j.status === "failed") {
              newlyFailedJob = j;
            } else if (j.status === "completed" && j.failed_items > 0) {
              newlyWarnJob = j;
            } else if (!newlyCompletedJob) {
              newlyCompletedJob = j;
            }
          }
        }
      }
      state.lastActiveJobIds = nowActiveIds;
      if (anyFinished) {
        const aiModalOpen = !el.aiSettingsModal.classList.contains("hidden");
        await Promise.all([refreshRoots(), refreshFrames(), refreshAiStatus(aiModalOpen)]);
        if (!el.exportModal.classList.contains("hidden")) {
          await refreshExportRuns();
        }
        if (newlyFailedJob) {
          showToast(
            `${newlyFailedJob.job_type.replaceAll("_", " ")} failed: ${newlyFailedJob.message || "see job bar"}`
          );
        } else if (newlyWarnJob) {
          showToast(
            `${newlyWarnJob.job_type.replaceAll("_", " ")} finished with ${newlyWarnJob.failed_items} error(s)`
          );
        } else if (newlyCompletedJob?.message) {
          showToast(newlyCompletedJob.message);
        }
      } else if (active && active.total_items > 0) {
        const progressTick = `${active.id}:${active.completed_items}`;
        const nowMs = Date.now();
        if (progressTick !== state.lastProgressTick && nowMs - state.lastPeriodicRefreshAt > 4000) {
          state.lastProgressTick = progressTick;
          state.lastPeriodicRefreshAt = nowMs;
          await refreshRoots();
          await refreshFrames();
        }
      }

      const exportJob = jobs.find(
        (j) => j.job_type === "export" && (j.status === "queued" || j.status === "running")
      );
      if (exportJob) {
        el.exportProgressWrap.classList.remove("hidden");
        const total = Math.max(1, exportJob.total_items || 0);
        const pct = exportJob.total_items
          ? Math.min(100, Math.round((exportJob.completed_items / total) * 100))
          : 5;
        el.exportProgressLabel.textContent = "Exporting";
        el.exportProgressPct.textContent = exportJob.total_items
          ? `${exportJob.completed_items}/${exportJob.total_items}`
          : "...";
        el.exportProgressFill.style.width = `${pct}%`;
        el.exportProgressMsg.textContent = exportJob.message || "";
        el.btnStartExport.disabled = true;
        if (!el.exportModal.classList.contains("hidden")) {
          await refreshExportRuns();
        }
      } else {
        el.btnStartExport.disabled = false;
        const lastExportJob = jobs[0]?.job_type === "export" ? jobs[0] : null;
        if (lastExportJob && lastExportJob.status === "failed") {
          el.exportProgressWrap.classList.remove("hidden");
          el.exportProgressLabel.textContent = "Export failed";
          el.exportProgressPct.textContent = "!";
          el.exportProgressFill.style.width = "100%";
          el.exportProgressMsg.textContent = lastExportJob.message || "";
        } else {
          el.exportProgressWrap.classList.add("hidden");
        }
      }

      const aiJob = jobs.find(
        (j) => j.job_type === "ai_download" && (j.status === "queued" || j.status === "running")
      );
      const lastAiJob = jobs[0]?.job_type === "ai_download" ? jobs[0] : null;
      const syncDownloadProgress = (wrapEl, lblEl, pctEl, fillEl, msgEl) => {
        if (aiJob) {
          wrapEl.classList.remove("hidden");
          const total = Math.max(1, aiJob.total_items || 0);
          const pct = aiJob.total_items
            ? Math.min(100, Math.round((aiJob.completed_items / total) * 100))
            : 5;
          lblEl.textContent = "Downloading Runtime & Model";
          pctEl.textContent = aiJob.total_items ? `${pct}%` : "...";
          fillEl.style.width = `${pct}%`;
          msgEl.textContent = aiJob.message || "";
        } else if (lastAiJob && lastAiJob.status === "failed") {
          wrapEl.classList.remove("hidden");
          lblEl.textContent = "Download failed";
          pctEl.textContent = "!";
          fillEl.style.width = "100%";
          msgEl.textContent = lastAiJob.message || "";
        } else {
          wrapEl.classList.add("hidden");
        }
      };
      syncDownloadProgress(
        el.aiDownloadProgressWrap,
        el.aiDownloadLabel,
        el.aiDownloadPct,
        el.aiDownloadFill,
        el.aiDownloadMsg
      );
      syncDownloadProgress(
        el.wizDownloadProgressWrap,
        el.wizDownloadLabel,
        el.wizDownloadPct,
        el.wizDownloadFill,
        el.wizDownloadMsg
      );
      el.btnAiDownload.disabled = Boolean(aiJob);
      el.btnWizDownload.disabled = Boolean(aiJob);

      const vlmJob = jobs.find(
        (j) => j.job_type === "analyze_vlm" && (j.status === "queued" || j.status === "running")
      );
      state.activeVlmJobId = vlmJob ? vlmJob.id : null;
      const isCancellingVlm = Boolean(vlmJob && state.cancellingJobId === vlmJob.id);
      if (!vlmJob) {
        state.cancellingJobId = null;
      }

      if (vlmJob) {
        el.aiAnalyzeProgressWrap.classList.remove("hidden");
        const total = Math.max(1, vlmJob.total_items || 0);
        const pct = vlmJob.total_items
          ? Math.min(100, Math.round((vlmJob.completed_items / total) * 100))
          : 5;
        el.aiAnalyzeLabel.textContent = isCancellingVlm
          ? "Cancelling AI Analysis..."
          : "AI Analysis Running";
        el.aiAnalyzePct.textContent = vlmJob.total_items
          ? `${vlmJob.completed_items}/${vlmJob.total_items} (${pct}%)`
          : "...";
        el.aiAnalyzeFill.style.width = `${pct}%`;
        el.aiAnalyzeMsg.textContent = vlmJob.message || "";
        el.btnAiRunAnalysis.disabled = true;
        el.btnCancelAiJob.classList.remove("hidden");
        el.btnCancelAiJob.disabled = isCancellingVlm;
        el.btnCancelAiJob.textContent = isCancellingVlm ? "Cancelling..." : "Cancel";
      } else {
        el.btnAiRunAnalysis.disabled = el.chkAiDisabled.checked;
        el.btnCancelAiJob.classList.add("hidden");
        const lastVlmJob = jobs[0]?.job_type === "analyze_vlm" ? jobs[0] : null;
        if (lastVlmJob && lastVlmJob.status === "failed") {
          el.aiAnalyzeProgressWrap.classList.remove("hidden");
          el.aiAnalyzeLabel.textContent = "AI Analysis Failed";
          el.aiAnalyzePct.textContent = "!";
          el.aiAnalyzeFill.style.width = "100%";
          el.aiAnalyzeMsg.textContent = lastVlmJob.message || "";
        } else {
          el.aiAnalyzeProgressWrap.classList.add("hidden");
        }
      }

      const displayJob =
        active ||
        (jobs[0] && (jobs[0].status === "completed" || jobs[0].status === "cancelled")
          ? null
          : jobs[0]);
      if (active) {
        const total = Math.max(1, active.total_items || 0);
        const pct = active.total_items
          ? Math.min(100, Math.round((active.completed_items / total) * 100))
          : 12;
        const labelText = active.job_type.replaceAll("_", " ");
        const pctText = active.total_items
          ? `${active.completed_items}/${active.total_items} (${pct}%)`
          : "...";
        const canCancelActive = active.job_type === "analyze_vlm";
        const cancellingActive = canCancelActive && state.cancellingJobId === active.id;

        el.jobBar.classList.remove("hidden");
        el.jobLabel.textContent = labelText;
        el.jobPct.textContent = pctText;
        el.jobFill.style.width = `${pct}%`;
        el.jobMessage.textContent = active.message || "";
        el.btnCancelJob.classList.toggle("hidden", !canCancelActive);
        el.btnCancelJob.disabled = cancellingActive;
        el.btnCancelJob.textContent = cancellingActive ? "Cancelling..." : "Cancel";

        el.stageJobBanner.classList.remove("hidden");
        el.stageJobLabel.textContent = labelText;
        el.stageJobPct.textContent = pctText;
        el.stageJobFill.style.width = `${pct}%`;
        el.stageJobMsg.textContent = active.message || "";
        el.btnCancelStageJob.classList.toggle("hidden", !canCancelActive);
        el.btnCancelStageJob.disabled = cancellingActive;
        el.btnCancelStageJob.textContent = cancellingActive ? "Cancelling..." : "Cancel";

        scheduleJobPoll(900);
      } else if (displayJob && displayJob.status === "failed") {
        const labelText = `${displayJob.job_type.replaceAll("_", " ")} failed`;
        el.jobBar.classList.remove("hidden");
        el.jobLabel.textContent = labelText;
        el.jobPct.textContent = "!";
        el.jobFill.style.width = "100%";
        el.jobMessage.textContent = displayJob.message || "";
        el.btnCancelJob.classList.add("hidden");

        el.stageJobBanner.classList.remove("hidden");
        el.stageJobLabel.textContent = labelText;
        el.stageJobPct.textContent = "!";
        el.stageJobFill.style.width = "100%";
        el.stageJobMsg.textContent = displayJob.message || "";
        el.btnCancelStageJob.classList.add("hidden");

        scheduleJobPoll(6000);
      } else {
        el.jobBar.classList.add("hidden");
        el.stageJobBanner.classList.add("hidden");
        el.btnCancelJob.classList.add("hidden");
        el.btnCancelStageJob.classList.add("hidden");
        scheduleJobPoll(7000);
      }
      updateAiTopbarButton(jobs);
    } catch {
      scheduleJobPoll(8000);
    }
  }

  function bindCancelButtons() {
    const handleCancelVlmJob = async () => {
      const jobId = state.activeVlmJobId;
      if (!jobId || state.cancellingJobId === jobId) return;
      state.cancellingJobId = jobId;
      for (const btn of [el.btnCancelJob, el.btnCancelStageJob, el.btnCancelAiJob]) {
        if (btn) {
          btn.disabled = true;
          btn.textContent = "Cancelling...";
        }
      }
      try {
        await api.cancelJob(jobId);
        showToast("Cancelling AI analysis...");
        pollJobsSoon();
      } catch (err) {
        state.cancellingJobId = null;
        showToast(`Cancel failed: ${err.message}`);
        pollJobsSoon();
      }
    };
    el.btnCancelJob.addEventListener("click", handleCancelVlmJob);
    el.btnCancelStageJob.addEventListener("click", handleCancelVlmJob);
    el.btnCancelAiJob.addEventListener("click", handleCancelVlmJob);
  }

  return {
    trackStartedJob,
    pollJobs,
    pollJobsSoon,
    bindCancelButtons,
  };
}
