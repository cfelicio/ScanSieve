/**
 * ScanSieve Web Review UI coordinator (Contact Sheet, Sidebar, Job Polling & Shortcuts).
 */

import * as api from "/api.js";
import { createAiController } from "/ai_modal.js";
import { ReviewCanvasController } from "/canvas.js";
import { createExportController } from "/export_drawer.js";
import { bindFolderModals } from "/folder_nav.js";
import { createInspectorController } from "/inspector.js";
import { createJobsPoller } from "/jobs_poller.js";
import { createModalStack, createToast, debounce, escapeHtml } from "/ui_utils.js";

const state = {
  view: "grid", // 'grid' | 'inspector'
  smartFilter: "all",
  rootId: null,
  folder: null,
  q: "",
  sort: "path",
  order: "asc",
  page: 1,
  perPage: 100,
  total: 0,
  totalPages: 1,
  frames: [],
  roots: [],
  counts: {},
  selectedIds: new Set(),
  lastClickedId: null,
  activeFrameId: null,
  activeFrame: null,
  copiedRecipe: null,
  cropMode: false,
  jobTimer: null,
  lastActiveJobIds: new Set(),
  jobsInitialized: false,
  knownFinishedJobIds: new Set(),
  lastProgressTick: "",
  lastPeriodicRefreshAt: 0,
  activeVlmJobId: null,
  cancellingJobId: null,
  aiStatus: null,
  wizardShownThisSession: false,
  pendingConfirmCallback: null,
};

const el = {};

function cacheElements() {
  const ids = [
    "btnViewGrid", "btnViewInspector", "searchInput", "sortSelect",
    "btnAddRoot", "btnAnalyzeGeom", "btnAnalyzeAi", "btnHelp", "smartFilters", "rootsTree",
    "btnClearFolder", "jobBar", "jobLabel", "jobPct", "jobFill", "jobMessage", "btnCancelJob",
    "stageJobBanner", "stageJobLabel", "stageJobPct", "stageJobFill", "stageJobMsg", "btnCancelStageJob",
    "gridView", "gridEmpty", "btnEmptyAddRoot", "contactGrid", "paginationBar",
    "btnPrevPage", "pageLabel", "btnNextPage", "batchBar", "batchCount",
    "btnBatchSelectAll", "btnBatchClear", "btnBatchApprove", "btnBatchReject",
    "btnBatchRotate", "btnBatchApplyRecipe", "btnBatchPropagateDate",
    "inspectorView", "btnBackToGrid", "btnPrevFrame", "inspectorCounter",
    "btnNextFrame", "inspectorFilename", "siblingPills", "btnZoomFit",
    "btnZoom100", "btnPeekBefore", "btnToggleCropMode", "cropToolbar",
    "deskewSlider", "deskewVal", "btnResetDeskew", "selCropAspect", "btnAddFrameBox",
    "btnDeleteFrameBox", "btnAutoResplit", "btnResetCrop", "reviewCanvas",
    "canvasOverlayStatus", "statusBadge", "btnClearReview", "reviewReasons",
    "btnApprove", "btnReject", "rotationReadout", "btnRotCCW", "btnRot180",
    "btnRotCW", "btnResetRecipe", "chkInvertNeg", "chkAutoLevels",
    "chkAutoWb", "autoWbRow", "chkIsBw", "valClipLow", "sldClipLow",
    "valClipHigh", "sldClipHigh", "wbStrengthWrap", "valWbStrength",
    "sldWbStrength", "valExposure", "sldExposure", "valContrast", "sldContrast",
    "valWarmth", "sldWarmth", "valTint", "sldTint", "valSaturation",
    "sldSaturation", "btnCopyRecipe", "btnPasteRecipe", "dateSourcePill",
    "rawDateBox", "rawDateText", "dateIsoInput", "btnClearDate",
    "btnSwapDateFormat", "btnApplyDateFolder", "sourceMetaList",
    "addRootForm", "rootPathInput", "btnAddRootGo",
    "addRootFsRoots", "btnAddRootUp", "addRootBreadcrumbs", "addRootScanHint",
    "addRootDirList", "rootLabelInput",
    "rootAutoAnalyze", "addRootError", "datePromptForm",
    "datePromptInput", "shortcutsModal", "toast",
    "fbPathInput", "btnFbGo", "fbFsRoots", "btnFbUp",
    "fbBreadcrumbs", "btnFbNewFolder", "fbNewFolderRow", "fbNewFolderInput",
    "btnFbCreateFolder", "btnFbCancelFolder", "fbError", "fbDirList", "btnFbSelect",
    "btnBrowseExportDest",
    "btnAiSettings", "aiSettingsModal", "aiHardwareSummary", "aiInstallStatus",
    "aiInstallDetails", "chkAiExternalMode", "chkAiDisabled", "aiManagedSection",
    "selAiBackend", "selAiModelProfile", "btnAiDownload", "aiDownloadProgressWrap",
    "aiDownloadLabel", "aiDownloadPct", "aiDownloadFill", "aiDownloadMsg",
    "aiAnalyzeProgressWrap", "aiAnalyzeLabel", "aiAnalyzePct", "aiAnalyzeFill", "aiAnalyzeMsg", "btnCancelAiJob",
    "aiExternalSection", "inpAiEndpointUrl", "inpAiExternalModel",
    "inpAiExternalApiKey", "btnAiClearApiKey", "aiApiKeyStatus",
    "inpAiThreshold", "selAiDateFormat", "chkAiCornerZoom", "chkAiReanalyze", "aiSettingsError",
    "btnAiSaveSettings", "btnAiRunAnalysis",
    "setupWizardModal", "btnWizClose", "wizWarningBanner", "wizHardwareSummary",
    "wizInstallStatus", "wizSelBackend", "wizSelModelProfile",
    "wizDownloadProgressWrap", "wizDownloadLabel", "wizDownloadPct",
    "wizDownloadFill", "wizDownloadMsg", "wizError", "btnWizSkip",
    "btnWizExternal", "btnWizDownload",
    "confirmModal", "confirmModalTitle", "confirmModalBody",
    "btnConfirmProceed",
    "btnOpenExport", "exportModal", "selExportScope", "inpExportDest",
    "chkExportMasters", "exportMastersOptions", "selExportMasterMode",
    "selExportCompression", "chkExportViewing", "exportViewingOptions",
    "selExportViewingFormat", "inpExportQuality", "inpExportMaxEdge",
    "selExportFolderMode", "inpExportDatedTpl", "inpExportUndatedTpl", "chkExportOmitSingleSuffix",
    "chkExportOverwrite", "exportPreviewCount", "exportPreviewList",
    "exportProgressWrap", "exportProgressLabel", "exportProgressPct",
    "exportProgressFill", "exportProgressMsg", "exportRunsWrap",
    "btnRetryExportRun", "exportRunsList", "exportFailedList",
    "exportError", "btnSaveExportSettings", "btnStartExport",
  ];
  for (const id of ids) {
    el[id] = document.getElementById(id);
  }
}

let showToast = () => {};
let canvasCtrl = null;
let aiCtrl = null;
let exportCtrl = null;
let inspectorCtrl = null;
let jobsPoller = null;

const { openModal, closeModal, getTopmostOpenModalId, isAnyModalOpen } = createModalStack({
  onConfirmClose: () => {
    state.pendingConfirmCallback = null;
  },
});

function openConfirmDialog({ title, body, confirmLabel = "Continue", onConfirm }) {
  el.confirmModalTitle.textContent = title;
  el.confirmModalBody.textContent = body;
  el.btnConfirmProceed.textContent = confirmLabel;
  state.pendingConfirmCallback = onConfirm;
  openModal("confirmModal");
}

function buildFrameQueryParams() {
  const params = {
    root_id: state.rootId,
    folder: state.folder,
    q: state.q,
    sort: state.sort,
    order: state.order,
    page: state.page,
    per_page: state.perPage,
  };
  switch (state.smartFilter) {
    case "needs_review":
      params.needs_review = "true";
      break;
    case "multiframe":
      params.is_multiframe = "true";
      break;
    case "uninverted":
      params.is_uninverted_neg = "true";
      break;
    case "bw":
      params.is_bw = "true";
      break;
    case "undated":
      params.date_state = "undated";
      break;
    case "ambiguous":
      params.date_state = "ambiguous";
      break;
    case "approved":
      params.status = "approved";
      break;
    default:
      break;
  }
  return params;
}

async function refreshRoots() {
  const data = await api.fetchRoots();
  state.roots = data.roots || [];
  renderRootsTree();
}

let refreshFramesSeq = 0;

async function refreshFrames() {
  const reqSeq = ++refreshFramesSeq;
  const data = await api.fetchFrames(buildFrameQueryParams());
  if (reqSeq !== refreshFramesSeq) return;
  state.frames = data.items || [];
  state.total = data.total || 0;
  state.page = data.page || 1;
  state.totalPages = data.total_pages || 1;
  state.counts = data.counts || {};
  renderFilterCounts();
  renderContactGrid();
  updateBatchBar();
}

function renderFilterCounts() {
  const badges = el.smartFilters.querySelectorAll("[data-count]");
  for (const badge of badges) {
    const key = badge.dataset.count;
    badge.textContent = String(state.counts[key] ?? 0);
  }
}

async function refreshSidebarFilterCounts() {
  try {
    const data = await api.fetchSummary({
      root_id: state.rootId,
      folder: state.folder,
    });
    if (data?.counts) {
      state.counts = data.counts;
      renderFilterCounts();
    }
  } catch {
    // Non-fatal sidebar count refresh failure
  }
}

function renderRootsTree() {
  if (!state.roots.length) {
    el.rootsTree.innerHTML = '<p class="empty-hint">No scan folders added yet.</p>';
    el.btnClearFolder.classList.add("hidden");
    return;
  }
  el.btnClearFolder.classList.toggle("hidden", state.rootId === null && state.folder === null);

  const frag = document.createDocumentFragment();
  for (const root of state.roots) {
    const group = document.createElement("div");
    group.className = "root-group";

    const row = document.createElement("div");
    row.className = "root-row";

    const rootBtn = document.createElement("button");
    rootBtn.type = "button";
    rootBtn.className = `root-btn ${state.rootId === root.id && state.folder === null ? "active" : ""}`;
    rootBtn.title = root.path;
    rootBtn.innerHTML = `
      <span class="dot ${root.is_online ? "online" : "offline"}"></span>
      <span class="root-label">${escapeHtml(root.label || root.path)}</span>
      <span class="count-badge">${root.frame_count}</span>
    `;
    rootBtn.addEventListener("click", () => {
      state.rootId = root.id;
      state.folder = null;
      state.page = 1;
      renderRootsTree();
      refreshFrames();
    });

    const rescanBtn = document.createElement("button");
    rescanBtn.type = "button";
    rescanBtn.className = "btn btn-ghost btn-xs";
    rescanBtn.title = "Rescan folder";
    rescanBtn.textContent = "↻";
    rescanBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      try {
        const res = await api.rescanRoot(root.id);
        trackStartedJob(res?.job);
        showToast("Rescan started");
        pollJobsSoon();
      } catch (err) {
        showToast(`Rescan failed: ${err.message}`);
      }
    });

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn btn-ghost btn-xs";
    removeBtn.title = "Remove folder from catalog (keeps original files on disk)";
    removeBtn.setAttribute("aria-label", `Remove ${root.label || root.path} from catalog`);
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const label = root.label || root.path;
      openConfirmDialog({
        title: "Remove Folder from Catalog?",
        body: `Remove "${label}" from ScanSieve's catalog? Your original scan files on disk will NOT be modified or deleted. Cached previews and unexported edits for this folder will be cleared.`,
        confirmLabel: "Remove Folder",
        onConfirm: async () => {
          await api.deleteRoot(root.id);
          if (state.rootId === root.id) {
            state.rootId = null;
            state.folder = null;
            state.page = 1;
          }
          if (
            state.activeFrame &&
            state.activeFrame.source &&
            state.activeFrame.source.root_id === root.id
          ) {
            state.activeFrameId = null;
            state.activeFrame = null;
            if (state.view === "inspector") {
              switchView("grid");
            }
          }
          state.selectedIds.clear();
          await Promise.all([refreshRoots(), refreshFrames(), aiCtrl.refreshAiStatus()]);
          showToast(`Removed "${label}" from catalog (original files untouched)`);
        },
      });
    });

    row.append(rootBtn, rescanBtn, removeBtn);
    group.appendChild(row);

    const folders = root.folders || [];
    if (folders.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "folder-list";
      for (const f of folders) {
        const li = document.createElement("li");
        const fBtn = document.createElement("button");
        fBtn.type = "button";
        const isActive = state.rootId === root.id && state.folder === f.folder;
        fBtn.className = `folder-btn ${isActive ? "active" : ""}`;
        const label = f.folder === "" ? "(root)" : f.folder;
        fBtn.innerHTML = `
          <span class="folder-name">${escapeHtml(label)}</span>
          <span>${f.frame_count}</span>
        `;
        fBtn.addEventListener("click", () => {
          state.rootId = root.id;
          state.folder = f.folder;
          state.page = 1;
          renderRootsTree();
          refreshFrames();
        });
        li.appendChild(fBtn);
        ul.appendChild(li);
      }
      group.appendChild(ul);
    }

    frag.appendChild(group);
  }
  el.rootsTree.innerHTML = "";
  el.rootsTree.appendChild(frag);
}

function renderContactGrid() {
  el.contactGrid.innerHTML = "";
  const isEmpty = state.frames.length === 0;
  el.gridEmpty.classList.toggle("hidden", !isEmpty);
  el.paginationBar.classList.toggle("hidden", state.totalPages <= 1);
  el.pageLabel.textContent = `Page ${state.page} of ${state.totalPages} (${state.total} frames)`;
  el.btnPrevPage.disabled = state.page <= 1;
  el.btnNextPage.disabled = state.page >= state.totalPages;

  if (isEmpty) return;

  const frag = document.createDocumentFragment();
  for (const frame of state.frames) {
    const card = document.createElement("div");
    const selected = state.selectedIds.has(frame.id);
    card.className = `thumb-card status-${frame.status} ${selected ? "selected" : ""}`;
    card.dataset.frameId = String(frame.id);

    const badgesLeft = [];
    if (frame.needs_review) {
      const reasons = (frame.review_reasons || []).join(", ") || "Needs review";
      badgesLeft.push(`<span class="badge warn" title="${escapeHtml(reasons)}">!</span>`);
    }
    if (frame.is_bw) badgesLeft.push('<span class="badge bw">B&amp;W</span>');
    if (frame.is_uninverted_neg) badgesLeft.push('<span class="badge neg">NEG</span>');

    const badgesRight = [];
    if (frame.is_multiframe) {
      badgesRight.push(`<span class="badge">${frame.frame_index + 1}/${frame.frame_count}</span>`);
    }

    const dateHtml = frame.date_iso
      ? `<span class="date-pill ${frame.date_ambiguous ? "ambiguous" : ""}">${escapeHtml(frame.date_iso)}</span>`
      : `<span class="muted-val">${frame.date_ambiguous ? "Ambiguous" : "Undated"}</span>`;

    const subLabel = frame.folder ? `${frame.folder}/` : "";
    card.innerHTML = `
      <div class="thumb-media">
        <img loading="lazy" decoding="async" src="${api.thumbUrl(frame.id, frame.updated_at)}" alt="${escapeHtml(frame.filename)}" />
        <div class="thumb-badges">
          <div class="badge-group">${badgesLeft.join("")}</div>
          <div class="badge-group">${badgesRight.join("")}</div>
        </div>
      </div>
      <div class="thumb-footer">
        <div class="thumb-title" title="${escapeHtml(frame.rel_path)}">${escapeHtml(subLabel + frame.filename)}</div>
        <div class="thumb-meta-row">
          <span>${frame.status}</span>
          ${dateHtml}
        </div>
      </div>
    `;

    card.addEventListener("click", (e) => handleCardClick(e, frame));
    card.addEventListener("dblclick", () => inspectorCtrl.openInspector(frame.id));
    frag.appendChild(card);
  }
  el.contactGrid.appendChild(frag);
}

function handleCardClick(evt, frame) {
  const id = frame.id;
  if (evt.shiftKey && state.lastClickedId !== null) {
    const ids = state.frames.map((f) => f.id);
    const a = ids.indexOf(state.lastClickedId);
    const b = ids.indexOf(id);
    if (a !== -1 && b !== -1) {
      const [lo, hi] = a < b ? [a, b] : [b, a];
      if (!evt.ctrlKey && !evt.metaKey) state.selectedIds.clear();
      for (let i = lo; i <= hi; i++) state.selectedIds.add(ids[i]);
    }
  } else if (evt.ctrlKey || evt.metaKey) {
    if (state.selectedIds.has(id)) {
      state.selectedIds.delete(id);
    } else {
      state.selectedIds.add(id);
    }
  } else {
    state.selectedIds.clear();
    state.selectedIds.add(id);
  }
  state.lastClickedId = id;
  state.activeFrameId = id;
  updateSelectionUI();
}

function updateSelectionUI() {
  for (const card of el.contactGrid.querySelectorAll(".thumb-card")) {
    const fid = Number(card.dataset.frameId);
    card.classList.toggle("selected", state.selectedIds.has(fid));
  }
  updateBatchBar();
}

function updateBatchBar() {
  const count = state.selectedIds.size;
  el.batchBar.classList.toggle("hidden", count === 0 || state.view !== "grid");
  el.batchCount.textContent = `${count} selected`;
  const hasRecipeSource = state.copiedRecipe !== null || state.activeFrameId !== null;
  el.btnBatchApplyRecipe.disabled = !hasRecipeSource || count === 0;
}

async function switchView(view) {
  if (view !== "inspector") {
    inspectorCtrl.cancelPendingInspectorOpen();
    await inspectorCtrl.flushPendingRecipeSave();
  }
  state.view = view;
  el.btnViewGrid.classList.toggle("active", view === "grid");
  el.btnViewInspector.classList.toggle("active", view === "inspector");
  el.gridView.classList.toggle("hidden", view !== "grid");
  el.inspectorView.classList.toggle("hidden", view !== "inspector");
  updateBatchBar();

  if (view === "inspector") {
    const targetId = state.activeFrameId || (state.frames[0] && state.frames[0].id);
    if (targetId) {
      inspectorCtrl.openInspector(targetId);
    } else {
      switchView("grid");
    }
  } else {
    refreshFrames();
  }
}

function trackStartedJob(job) {
  jobsPoller?.trackStartedJob(job);
}

function pollJobsSoon() {
  jobsPoller?.pollJobsSoon();
}

function bindShellEvents() {
  el.btnViewGrid.addEventListener("click", () => switchView("grid"));
  el.btnViewInspector.addEventListener("click", () => switchView("inspector"));
  jobsPoller.bindCancelButtons();

  el.smartFilters.addEventListener("click", (e) => {
    const btn = e.target.closest(".filter-item");
    if (!btn) return;
    for (const item of el.smartFilters.querySelectorAll(".filter-item")) {
      item.classList.remove("active");
    }
    btn.classList.add("active");
    state.smartFilter = btn.dataset.filter;
    state.page = 1;
    refreshFrames();
  });

  el.btnClearFolder.addEventListener("click", () => {
    state.rootId = null;
    state.folder = null;
    state.page = 1;
    renderRootsTree();
    refreshFrames();
  });

  el.searchInput.addEventListener(
    "input",
    debounce(() => {
      state.q = el.searchInput.value.trim();
      state.page = 1;
      refreshFrames();
    }, 220)
  );

  el.sortSelect.addEventListener("change", () => {
    const [sort, order] = el.sortSelect.value.split(":");
    state.sort = sort;
    state.order = order;
    state.page = 1;
    refreshFrames();
  });

  el.btnPrevPage.addEventListener("click", () => {
    if (state.page > 1) {
      state.page -= 1;
      refreshFrames();
    }
  });
  el.btnNextPage.addEventListener("click", () => {
    if (state.page < state.totalPages) {
      state.page += 1;
      refreshFrames();
    }
  });

  el.btnAnalyzeGeom.addEventListener("click", async () => {
    try {
      const summary = await api.fetchSummary();
      const activeSources = summary?.catalog?.source_files?.active ?? 0;
      const unanalyzedGeom = summary?.unanalyzed_geometry ?? 0;
      if (activeSources === 0) {
        showToast("Add & scan a folder first (+ Add Folder).");
        return;
      }
      if (unanalyzedGeom > 0) {
        const res = await api.triggerAnalyzeGeometry(false, false);
        trackStartedJob(res?.job);
        showToast(`Geometry analysis queued for ${unanalyzedGeom} source(s)`);
        pollJobsSoon();
        return;
      }
      openConfirmDialog({
        title: "Geometry Already Analyzed",
        body:
          `Analyze Geometry automatically detects film borders, tilt deskew, multi-frame strip splits, B&W, and uninverted negatives, and it already ran during import for all ${activeSources} active source file(s).\n\n` +
          "Do you want to re-run geometry detection across all active files? (Existing manual crop edits will be replaced.)",
        confirmLabel: "Re-run All Geometry",
        onConfirm: async () => {
          const res = await api.triggerAnalyzeGeometry(true, false);
          trackStartedJob(res?.job);
          showToast(`Re-running geometry analysis on ${activeSources} source(s)`);
          pollJobsSoon();
        },
      });
    } catch (err) {
      showToast(`Failed: ${err.message}`);
    }
  });

  el.btnConfirmProceed.addEventListener("click", async () => {
    const cb = state.pendingConfirmCallback;
    state.pendingConfirmCallback = null;
    closeModal("confirmModal");
    if (cb) {
      try {
        await cb();
      } catch (err) {
        showToast(`Failed: ${err.message}`);
      }
    }
  });

  for (const btn of document.querySelectorAll("[data-close]")) {
    btn.addEventListener("click", () => closeModal(btn.dataset.close));
  }
  for (const modal of document.querySelectorAll(".modal-backdrop")) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) {
        if (modal.id === "setupWizardModal") {
          aiCtrl.dismissWizard();
        } else {
          closeModal(modal.id);
        }
      }
    });
  }
  el.btnHelp.addEventListener("click", () => openModal("shortcutsModal"));

  el.btnBatchSelectAll.addEventListener("click", () => {
    for (const f of state.frames) state.selectedIds.add(f.id);
    updateSelectionUI();
  });
  el.btnBatchClear.addEventListener("click", () => {
    state.selectedIds.clear();
    updateSelectionUI();
  });

  async function runBatch(payload, toastText) {
    try {
      const res = await api.batchFrames({ frame_ids: [...state.selectedIds], ...payload });
      showToast(`${toastText} (${res.updated_count} frames)`);
      await refreshFrames();
    } catch (err) {
      showToast(`Batch failed: ${err.message}`);
    }
  }

  el.btnBatchApprove.addEventListener("click", () => runBatch({ action: "approve" }, "Approved"));
  el.btnBatchReject.addEventListener("click", () => runBatch({ action: "reject" }, "Rejected"));
  el.btnBatchRotate.addEventListener("click", () =>
    runBatch({ action: "rotate", delta_deg: 90 }, "Rotated +90°")
  );
  el.btnBatchApplyRecipe.addEventListener("click", () => {
    if (state.copiedRecipe) {
      runBatch({ action: "apply_recipe", recipe: state.copiedRecipe }, "Applied copied recipe");
    } else if (state.activeFrameId) {
      runBatch(
        { action: "apply_recipe", source_frame_id: state.activeFrameId },
        "Applied active recipe"
      );
    }
  });
  el.btnBatchPropagateDate.addEventListener("click", () => {
    const active = state.frames.find((f) => f.id === state.activeFrameId);
    if (active && active.date_iso) {
      runBatch(
        { action: "propagate_date", source_frame_id: active.id },
        `Set date ${active.date_iso}`
      );
    } else {
      openModal("datePromptModal");
      el.datePromptInput.focus();
    }
  });

  el.datePromptForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const val = el.datePromptInput.value;
    if (!val) return;
    closeModal("datePromptModal");
    await runBatch({ action: "propagate_date", date_iso: val }, `Set date ${val}`);
  });

  window.addEventListener("blur", () => {
    canvasCtrl.setPeekBefore(false);
  });

  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    const inTextInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    const onInteractive = tag === "BUTTON" || tag === "A" || tag === "SUMMARY";
    const hasModifier = e.ctrlKey || e.metaKey || e.altKey;

    if (e.key === "Escape") {
      const topModalId = getTopmostOpenModalId();
      if (topModalId) {
        e.preventDefault();
        if (topModalId === "setupWizardModal") {
          aiCtrl.dismissWizard();
        } else {
          closeModal(topModalId);
        }
        return;
      }
      if (state.view === "inspector") {
        if (state.cropMode) {
          inspectorCtrl.toggleCropMode(false);
        } else {
          switchView("grid");
        }
      }
      return;
    }

    if (inTextInput || isAnyModalOpen()) return;

    if (e.key === "?" && !hasModifier) {
      e.preventDefault();
      if (el.shortcutsModal.classList.contains("hidden")) {
        openModal("shortcutsModal");
      } else {
        closeModal("shortcutsModal");
      }
      return;
    }

    if (hasModifier) return;

    if (state.view === "grid") {
      if (e.key === "Enter" && !onInteractive && state.activeFrameId) {
        e.preventDefault();
        inspectorCtrl.openInspector(state.activeFrameId);
      }
      return;
    }

    if (e.key === "ArrowLeft") {
      e.preventDefault();
      inspectorCtrl.navigateInspector(-1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      inspectorCtrl.navigateInspector(1);
    } else if (e.key.toLowerCase() === "a") {
      e.preventDefault();
      inspectorCtrl.setActiveStatus("approved", true);
    } else if (e.key.toLowerCase() === "x") {
      e.preventDefault();
      inspectorCtrl.setActiveStatus("rejected", false);
    } else if (e.key.toLowerCase() === "r") {
      e.preventDefault();
      inspectorCtrl.rotateActiveFrame(90);
    } else if (e.key.toLowerCase() === "l") {
      e.preventDefault();
      inspectorCtrl.rotateActiveFrame(-90);
    } else if (e.key.toLowerCase() === "c") {
      e.preventDefault();
      inspectorCtrl.toggleCropMode();
    } else if ((e.key === " " || e.key === "\\") && !onInteractive) {
      if (!state.cropMode) {
        e.preventDefault();
        canvasCtrl.setPeekBefore(true);
      }
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.key === " " || e.key === "\\") {
      canvasCtrl.setPeekBefore(false);
    }
  });
}

async function init() {
  cacheElements();
  showToast = createToast(el.toast);

  inspectorCtrl = createInspectorController({
    el,
    state,
    getCanvasCtrl: () => canvasCtrl,
    showToast,
    refreshFrames,
    refreshRoots,
    refreshSidebarFilterCounts,
    updateBatchBar,
    switchView,
  });

  aiCtrl = createAiController({
    el,
    state,
    openModal,
    closeModal,
    openConfirmDialog,
    trackStartedJob,
    showToast,
    pollJobsSoon,
  });

  exportCtrl = createExportController({
    el,
    state,
    openModal,
    trackStartedJob,
    showToast,
    pollJobsSoon,
  });

  jobsPoller = createJobsPoller({
    el,
    state,
    showToast,
    refreshRoots,
    refreshFrames,
    refreshAiStatus: (preserveForm) => aiCtrl.refreshAiStatus(preserveForm),
    updateAiTopbarButton: (jobs) => aiCtrl.updateAiTopbarButton(jobs),
    refreshExportRuns: () => exportCtrl.refreshExportRuns(),
  });

  canvasCtrl = new ReviewCanvasController(el.reviewCanvas, {
    onCropCommit: async (box) => {
      if (!state.activeFrame) return;
      const targetId = state.activeFrame.id;
      try {
        const updated = await api.patchFrame(targetId, box);
        inspectorCtrl.syncListFrame(updated);
        if (state.activeFrameId === updated.id) {
          state.activeFrame = updated;
        }
      } catch (err) {
        showToast(`Crop save failed: ${err.message}`);
      }
    },
    onSelectSibling: (siblingId) => {
      inspectorCtrl.openInspector(siblingId);
    },
    onOverlayStatus: (text) => {
      el.canvasOverlayStatus.textContent = text;
      el.canvasOverlayStatus.classList.toggle("hidden", !text);
    },
  });

  el.wizSelModelProfile.innerHTML = el.selAiModelProfile.innerHTML;
  bindShellEvents();
  bindFolderModals({
    el,
    state,
    openModal,
    closeModal,
    trackStartedJob,
    showToast,
    refreshRoots,
    pollJobsSoon,
  });
  aiCtrl.bindAiEvents();
  exportCtrl.bindExportEvents();
  inspectorCtrl.bindInspectorEvents();

  const [, , , summaryData] = await Promise.all([
    refreshRoots(),
    refreshFrames(),
    aiCtrl.refreshAiStatus(),
    api.fetchSummary().catch(() => null),
  ]);
  const savedAspect = summaryData?.crop_settings?.aspect_mode || "keep";
  el.selCropAspect.value = savedAspect;
  canvasCtrl.setAspectMode(savedAspect);
  if (
    !state.wizardShownThisSession &&
    state.aiStatus &&
    !state.aiStatus.no_ai &&
    state.aiStatus.settings?.mode === "managed" &&
    !state.aiStatus.installed?.installed &&
    !state.aiStatus.settings?.setup_wizard_completed
  ) {
    state.wizardShownThisSession = true;
    aiCtrl.openSetupWizard();
  }
  jobsPoller.pollJobs();
}

init();
