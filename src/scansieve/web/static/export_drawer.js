/**
 * Export Drawer controller: profile settings, path preview, run history, and retries.
 */

import * as api from "/api.js";
import { debounce, escapeHtml } from "/ui_utils.js";

const FOLDER_PRESETS = {
  preserve: ["{rel_dir}/{stem}_f{frame:02d}", "{rel_dir}/{stem}"],
  preserve_by_date: [
    "{rel_dir}/{year}/{year}-{month}/{stem}_f{frame:02d}",
    "{rel_dir}/Undated/{stem}",
  ],
  by_date: ["{year}/{year}-{month}/{stem}_f{frame:02d}", "Undated/{rel_dir}/{stem}"],
};

export function createExportController({
  el,
  state,
  openModal,
  trackStartedJob,
  showToast,
  pollJobsSoon,
}) {
  let activeRetryRunId = null;
  let exportPreviewSeq = 0;
  let exportFailedSeq = 0;

  function applyFolderPresetToInputs(mode) {
    const pair = FOLDER_PRESETS[mode];
    if (!pair) return;
    el.inpExportDatedTpl.value = pair[0];
    el.inpExportUndatedTpl.value = pair[1];
  }

  function syncExportModalVisibility() {
    const mOn = el.chkExportMasters.checked;
    const vOn = el.chkExportViewing.checked;
    el.exportMastersOptions.classList.toggle("disabled", !mOn);
    el.exportViewingOptions.classList.toggle("disabled", !vOn);
    el.selExportMasterMode.disabled = !mOn;
    el.selExportCompression.disabled = !mOn;
    el.selExportViewingFormat.disabled = !vOn;
    el.inpExportQuality.disabled = !vOn;
    el.inpExportMaxEdge.disabled = !vOn;
  }

  function readExportPayload() {
    const maxEdgeRaw = el.inpExportMaxEdge.value.trim();
    const maxEdge = maxEdgeRaw ? Math.max(64, parseInt(maxEdgeRaw, 10) || 0) : null;
    const scope = el.selExportScope.value;
    const folderMode = el.selExportFolderMode.value || "preserve";
    const profile = {
      scope,
      export_masters: el.chkExportMasters.checked,
      master_mode: el.selExportMasterMode.value,
      master_compression: el.selExportCompression.value,
      export_viewing: el.chkExportViewing.checked,
      viewing_format: el.selExportViewingFormat.value,
      viewing_quality: Math.max(1, Math.min(100, parseInt(el.inpExportQuality.value, 10) || 92)),
      viewing_max_edge: maxEdge,
      folder_organization: folderMode,
      omit_single_frame_suffix: el.chkExportOmitSingleSuffix.checked,
      overwrite: el.chkExportOverwrite.checked,
    };
    if (folderMode === "custom") {
      profile.dated_template = el.inpExportDatedTpl.value.trim();
      profile.undated_template = el.inpExportUndatedTpl.value.trim();
    }
    return {
      destination_path: el.inpExportDest.value.trim(),
      frame_ids: scope === "selection" ? [...state.selectedIds] : null,
      profile,
    };
  }

  async function refreshExportPreview() {
    const reqSeq = ++exportPreviewSeq;
    el.exportError.classList.add("hidden");
    const payload = readExportPayload();
    if (!payload.destination_path) {
      el.exportPreviewCount.textContent = "-";
      el.exportPreviewList.textContent = "Enter an output root folder to preview output paths.";
      return;
    }
    try {
      const res = await api.previewExport({ ...payload, limit: 5 });
      if (reqSeq !== exportPreviewSeq) return;
      const offlineSuffix =
        res.skipped_offline_count > 0 ? ` (${res.skipped_offline_count} offline skipped)` : "";
      el.exportPreviewCount.textContent = `${res.total_frames} frame(s)${offlineSuffix}`;
      if (!res.samples || res.samples.length === 0) {
        el.exportPreviewList.textContent = res.warning || "No frames match the selected scope.";
        return;
      }
      const lines = [];
      if (res.warning) {
        lines.push(`Warning: ${res.warning}`);
      }
      for (const s of res.samples) {
        if (s.master_rel_path) lines.push(s.master_rel_path);
        if (s.viewing_rel_path) lines.push(s.viewing_rel_path);
      }
      if (res.total_frames > res.samples.length) {
        lines.push(`... +${res.total_frames - res.samples.length} more frame(s)`);
      }
      el.exportPreviewList.textContent = lines.join("\n");
    } catch (err) {
      if (reqSeq !== exportPreviewSeq) return;
      el.exportPreviewCount.textContent = "0 frames";
      el.exportPreviewList.textContent = err.message;
    }
  }

  const refreshExportPreviewDebounced = debounce(refreshExportPreview, 200);

  async function inspectFailedExportRun(runId) {
    const reqSeq = ++exportFailedSeq;
    try {
      const detail = await api.fetchExportRunDetail(runId, "failed");
      if (reqSeq !== exportFailedSeq) return;
      const items = detail.items || [];
      if (items.length > 0) {
        activeRetryRunId = runId;
        el.btnRetryExportRun.classList.remove("hidden");
        el.btnRetryExportRun.textContent = `Retry ${items.length} Failed (#${runId})`;
        el.exportFailedList.classList.remove("hidden");
        el.exportFailedList.innerHTML = items
          .map(
            (it) =>
              `<div>#${it.frame_id} ${escapeHtml(it.rel_path)}: ${escapeHtml(it.error_message || "Failed")}</div>`
          )
          .join("");
      } else {
        activeRetryRunId = null;
        el.btnRetryExportRun.classList.add("hidden");
        el.exportFailedList.classList.add("hidden");
      }
    } catch {
      if (reqSeq === exportFailedSeq) el.exportFailedList.classList.add("hidden");
    }
  }

  async function refreshExportRuns() {
    try {
      const data = await api.fetchExportRuns(5);
      const runs = data.runs || [];
      el.exportRunsWrap.classList.toggle("hidden", runs.length === 0);
      if (runs.length === 0) return;

      el.exportRunsList.innerHTML = "";
      let firstFailedRunId = null;
      let selectedStillFailed = false;
      for (const run of runs) {
        if (run.failed_items > 0) {
          if (firstFailedRunId === null) firstFailedRunId = run.id;
          if (activeRetryRunId === run.id) selectedStillFailed = true;
        }
        const row = document.createElement("div");
        row.className = "export-run-row";
        row.title = run.destination_path;
        row.innerHTML = `
          <span>#${run.id} &bull; ${escapeHtml(run.status)} (${run.completed_items}/${run.total_items}${run.failed_items ? `, ${run.failed_items} failed` : ""})</span>
          <span class="muted-val">${escapeHtml(run.destination_path)}</span>
        `;
        row.addEventListener("click", () => inspectFailedExportRun(run.id));
        el.exportRunsList.appendChild(row);
      }
      const targetFailedId = selectedStillFailed ? activeRetryRunId : firstFailedRunId;
      if (targetFailedId !== null) {
        await inspectFailedExportRun(targetFailedId);
      } else {
        activeRetryRunId = null;
        el.btnRetryExportRun.classList.add("hidden");
        el.exportFailedList.classList.add("hidden");
      }
    } catch {
      // Ignore transient polling errors
    }
  }

  async function openExportDrawer() {
    el.exportError.classList.add("hidden");
    const selOpt = el.selExportScope.querySelector('option[value="selection"]');
    if (selOpt) {
      selOpt.textContent = `Current selection (${state.selectedIds.size})`;
      selOpt.disabled = state.selectedIds.size === 0;
    }
    openModal("exportModal");
    try {
      const data = await api.fetchExportSettings();
      const prof = data.profile || {};
      const caps = data.capabilities || {};
      if (!el.inpExportDest.value && data.destination_path) {
        el.inpExportDest.value = data.destination_path;
      }
      el.selExportScope.value =
        prof.scope && prof.scope !== "selection" ? prof.scope : "approved";
      el.chkExportMasters.checked = prof.export_masters !== false;
      el.selExportMasterMode.value = prof.master_mode || "toned_master";
      el.selExportCompression.value = prof.master_compression || "adobe_deflate";
      el.chkExportViewing.checked = prof.export_viewing !== false;
      el.selExportViewingFormat.value = prof.viewing_format || "jpeg";
      el.inpExportQuality.value = String(prof.viewing_quality ?? 92);
      el.inpExportMaxEdge.value = prof.viewing_max_edge ? String(prof.viewing_max_edge) : "";
      const folderMode = prof.folder_organization || "preserve";
      el.selExportFolderMode.value = folderMode;
      el.inpExportDatedTpl.value = prof.dated_template || "{rel_dir}/{stem}_f{frame:02d}";
      el.inpExportUndatedTpl.value = prof.undated_template || "{rel_dir}/{stem}";
      el.chkExportOmitSingleSuffix.checked = prof.omit_single_frame_suffix !== false;
      el.chkExportOverwrite.checked = Boolean(prof.overwrite);

      const avifOpt = el.selExportViewingFormat.querySelector('option[value="avif"]');
      if (avifOpt) avifOpt.disabled = !caps.avif_supported;
      const webpOpt = el.selExportViewingFormat.querySelector('option[value="webp"]');
      if (webpOpt) webpOpt.disabled = !caps.webp_supported;

      syncExportModalVisibility();
      await Promise.all([refreshExportPreview(), refreshExportRuns()]);
    } catch (err) {
      el.exportError.textContent = err.message;
      el.exportError.classList.remove("hidden");
    }
  }

  function bindExportEvents() {
    el.btnOpenExport.addEventListener("click", openExportDrawer);
    el.selExportFolderMode.addEventListener("change", () => {
      if (el.selExportFolderMode.value !== "custom") {
        applyFolderPresetToInputs(el.selExportFolderMode.value);
      }
      refreshExportPreviewDebounced();
    });
    for (const tplInput of [el.inpExportDatedTpl, el.inpExportUndatedTpl]) {
      tplInput.addEventListener("input", () => {
        el.selExportFolderMode.value = "custom";
      });
    }
    const exportPreviewTriggers = [
      el.selExportScope,
      el.inpExportDest,
      el.chkExportMasters,
      el.selExportMasterMode,
      el.selExportCompression,
      el.chkExportViewing,
      el.selExportViewingFormat,
      el.inpExportQuality,
      el.inpExportMaxEdge,
      el.inpExportDatedTpl,
      el.inpExportUndatedTpl,
      el.chkExportOmitSingleSuffix,
      el.chkExportOverwrite,
    ];
    for (const node of exportPreviewTriggers) {
      const evtName = node.tagName === "INPUT" && node.type !== "checkbox" ? "input" : "change";
      node.addEventListener(evtName, () => {
        syncExportModalVisibility();
        refreshExportPreviewDebounced();
      });
    }

    el.btnSaveExportSettings.addEventListener("click", async () => {
      el.exportError.classList.add("hidden");
      try {
        await api.saveExportSettings(readExportPayload());
        showToast("Export defaults saved");
      } catch (err) {
        el.exportError.textContent = err.message;
        el.exportError.classList.remove("hidden");
      }
    });

    el.btnStartExport.addEventListener("click", async () => {
      el.exportError.classList.add("hidden");
      try {
        const payload = readExportPayload();
        if (!payload.destination_path) {
          throw new Error("Please specify an output root folder.");
        }
        const res = await api.startExport(payload);
        trackStartedJob(res?.job);
        const warnSuffix = res?.warning ? ` (${res.warning})` : "";
        showToast(`Export run #${res.run.id} started${warnSuffix}`);
        await refreshExportRuns();
        pollJobsSoon();
      } catch (err) {
        el.exportError.textContent = err.message;
        el.exportError.classList.remove("hidden");
      }
    });

    el.btnRetryExportRun.addEventListener("click", async () => {
      if (!activeRetryRunId) return;
      el.exportError.classList.add("hidden");
      try {
        const res = await api.retryExportRun(activeRetryRunId);
        trackStartedJob(res?.job);
        showToast(`Retrying failed items in run #${activeRetryRunId}`);
        pollJobsSoon();
      } catch (err) {
        el.exportError.textContent = err.message;
        el.exportError.classList.remove("hidden");
      }
    });
  }

  return {
    openExportDrawer,
    refreshExportRuns,
    refreshExportPreview,
    bindExportEvents,
  };
}
