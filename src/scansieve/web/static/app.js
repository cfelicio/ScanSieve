import * as api from "/api.js";
import { ReviewCanvasController } from "/canvas.js";

const DEFAULT_RECIPE = {
  invert_negative: false,
  auto_levels: true,
  clip_low_pct: 0.1,
  clip_high_pct: 0.1,
  auto_wb: false,
  wb_strength: 0.5,
  exposure_ev: 0.0,
  contrast: 0.0,
  warmth: 0.0,
  tint: 0.0,
  saturation: 0.0,
};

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

let toastTimer = null;
function showToast(msg) {
  el.toast.textContent = msg;
  el.toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.add("hidden"), 3600);
}

function debounce(fn, delayMs) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delayMs);
  };
}

let canvasCtrl = null;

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
let openInspectorSeq = 0;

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
          if (state.activeFrame && state.activeFrame.source && state.activeFrame.source.root_id === root.id) {
            state.activeFrameId = null;
            state.activeFrame = null;
            if (state.view === "inspector") {
              switchView("grid");
            }
          }
          state.selectedIds.clear();
          await Promise.all([refreshRoots(), refreshFrames(), refreshAiStatus()]);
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

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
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
    card.addEventListener("dblclick", () => openInspector(frame.id));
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
    openInspectorSeq += 1;
    await flushPendingRecipeSave();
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
      openInspector(targetId);
    } else {
      switchView("grid");
    }
  } else {
    refreshFrames();
  }
}

async function openInspector(frameId) {
  const reqSeq = ++openInspectorSeq;
  await flushPendingRecipeSave();
  if (reqSeq !== openInspectorSeq) return;
  state.activeFrameId = frameId;
  state.view = "inspector";
  el.btnViewGrid.classList.remove("active");
  el.btnViewInspector.classList.add("active");
  el.gridView.classList.add("hidden");
  el.inspectorView.classList.remove("hidden");
  updateBatchBar();

  try {
    const detail = await api.fetchFrameDetail(frameId);
    if (reqSeq !== openInspectorSeq) return;
    state.activeFrameId = detail.id;
    state.activeFrame = detail;
    renderInspectorPanel(detail);

    if (state.cropMode) {
      canvasCtrl.setMode("crop");
      canvasCtrl.setCropBoxes(detail.siblings || [], detail.id, detail.deskew_deg);
      await canvasCtrl.loadSourceImage(api.sourcePreviewUrl(detail.source_file_id));
    } else {
      canvasCtrl.setMode("compare");
      const recipe = readRecipeFromUI();
      await canvasCtrl.loadCompareImages(
        api.renderUrl(detail.id, "before"),
        api.renderUrl(detail.id, "after", recipe, { is_bw: detail.is_bw ? "1" : "0" })
      );
    }
  } catch (err) {
    if (reqSeq !== openInspectorSeq) return;
    showToast(`Failed to load frame: ${err.message}`);
  }
}

function renderInspectorPanel(frame) {
  const idx = state.frames.findIndex((f) => f.id === frame.id);
  const globalIdx = idx >= 0 ? (state.page - 1) * state.perPage + idx + 1 : -1;
  const globalTotal = state.total || state.frames.length;
  el.inspectorCounter.textContent = globalIdx > 0 ? `${globalIdx} / ${globalTotal}` : `#${frame.id}`;
  el.btnPrevFrame.disabled = idx < 0 || (idx <= 0 && state.page <= 1);
  el.btnNextFrame.disabled = idx < 0 || (idx >= state.frames.length - 1 && state.page >= state.totalPages);

  el.inspectorFilename.textContent = frame.rel_path;

  // Sibling strip pills for multi-frame scans
  const siblings = frame.siblings || [];
  el.siblingPills.innerHTML = "";
  if (siblings.length > 1) {
    for (const s of siblings) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `sibling-chip ${s.id === frame.id ? "active" : ""}`;
      chip.textContent = `${s.frame_index + 1}/${siblings.length}`;
      chip.addEventListener("click", () => openInspector(s.id));
      el.siblingPills.appendChild(chip);
    }
  }

  // Status & review reasons
  el.statusBadge.className = `status-pill ${frame.status}`;
  el.statusBadge.textContent = frame.status;
  el.btnClearReview.classList.toggle("hidden", !frame.needs_review);
  const reasons = frame.review_reasons || [];
  el.reviewReasons.classList.toggle("hidden", reasons.length === 0);
  el.reviewReasons.innerHTML = reasons.map((r) => `<span class="reason-tag">${escapeHtml(r)}</span>`).join("");

  // Rotation & Deskew
  el.rotationReadout.textContent = `${frame.rotation_deg}°`;
  el.deskewSlider.value = String(frame.deskew_deg || 0);
  el.deskewVal.textContent = `${Number(frame.deskew_deg || 0).toFixed(1)}°`;
  el.btnDeleteFrameBox.disabled = siblings.length <= 1;

  // Recipe controls
  const r = { ...DEFAULT_RECIPE, ...(frame.recipe || {}) };
  el.chkInvertNeg.checked = Boolean(r.invert_negative);
  el.chkAutoLevels.checked = Boolean(r.auto_levels);
  el.chkAutoWb.checked = Boolean(r.auto_wb);
  el.chkIsBw.checked = Boolean(frame.is_bw);

  el.sldClipLow.value = String(r.clip_low_pct);
  el.valClipLow.textContent = Number(r.clip_low_pct).toFixed(2);
  el.sldClipHigh.value = String(r.clip_high_pct);
  el.valClipHigh.textContent = Number(r.clip_high_pct).toFixed(2);
  el.sldWbStrength.value = String(r.wb_strength);
  el.valWbStrength.textContent = Number(r.wb_strength).toFixed(2);
  el.sldExposure.value = String(r.exposure_ev);
  el.valExposure.textContent = Number(r.exposure_ev).toFixed(2);
  el.sldContrast.value = String(r.contrast);
  el.valContrast.textContent = Number(r.contrast).toFixed(2);
  el.sldWarmth.value = String(r.warmth);
  el.valWarmth.textContent = Number(r.warmth).toFixed(2);
  el.sldTint.value = String(r.tint);
  el.valTint.textContent = Number(r.tint).toFixed(2);
  el.sldSaturation.value = String(r.saturation);
  el.valSaturation.textContent = Number(r.saturation).toFixed(2);

  syncBwDisabledControls();
  el.btnPasteRecipe.disabled = state.copiedRecipe === null;

  // Date panel
  el.dateSourcePill.textContent = frame.date_source || "none";
  if (frame.date_raw_text) {
    el.rawDateBox.classList.remove("hidden");
    el.rawDateText.textContent = frame.date_raw_text;
  } else {
    el.rawDateBox.classList.add("hidden");
  }
  el.dateIsoInput.value = frame.date_iso || "";
  el.btnSwapDateFormat.classList.toggle("hidden", !canSwapDate(frame));

  // Source metadata
  const src = frame.source || {};
  const metaPairs = [
    ["Dimensions", src.width && src.height ? `${src.width} × ${src.height} px` : "-"],
    ["Bit Depth", src.bit_depth ? `${src.bit_depth}-bit (${src.channels} ch)` : "-"],
    ["ICC Profile", src.icc_name || "sRGB / none"],
    ["Scanner", [src.scanner_make, src.scanner_model].filter(Boolean).join(" ") || "-"],
    ["Software", src.scanner_software || "-"],
    ["Scan Time", src.scan_datetime || "-"],
  ];
  if (frame.vlm_notes) {
    metaPairs.push(["VLM Notes", frame.vlm_notes]);
  }
  el.sourceMetaList.innerHTML = metaPairs
    .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
    .join("");
}

function syncBwDisabledControls() {
  const isBw = el.chkIsBw.checked;
  el.autoWbRow.classList.toggle("disabled", isBw);
  el.wbStrengthWrap.classList.toggle("disabled", isBw || !el.chkAutoWb.checked);
  el.sldSaturation.closest(".slider-item").classList.toggle("disabled", isBw);
}

function readRecipeFromUI() {
  return {
    invert_negative: el.chkInvertNeg.checked,
    auto_levels: el.chkAutoLevels.checked,
    clip_low_pct: parseFloat(el.sldClipLow.value),
    clip_high_pct: parseFloat(el.sldClipHigh.value),
    auto_wb: el.chkAutoWb.checked,
    wb_strength: parseFloat(el.sldWbStrength.value),
    exposure_ev: parseFloat(el.sldExposure.value),
    contrast: parseFloat(el.sldContrast.value),
    warmth: parseFloat(el.sldWarmth.value),
    tint: parseFloat(el.sldTint.value),
    saturation: parseFloat(el.sldSaturation.value),
  };
}

function syncSliderReadouts() {
  el.valClipLow.textContent = Number(el.sldClipLow.value).toFixed(2);
  el.valClipHigh.textContent = Number(el.sldClipHigh.value).toFixed(2);
  el.valWbStrength.textContent = Number(el.sldWbStrength.value).toFixed(2);
  el.valExposure.textContent = Number(el.sldExposure.value).toFixed(2);
  el.valContrast.textContent = Number(el.sldContrast.value).toFixed(2);
  el.valWarmth.textContent = Number(el.sldWarmth.value).toFixed(2);
  el.valTint.textContent = Number(el.sldTint.value).toFixed(2);
  el.valSaturation.textContent = Number(el.sldSaturation.value).toFixed(2);
  syncBwDisabledControls();
}

const previewRecipeDebounced = debounce(() => {
  if (!state.activeFrame || state.cropMode) return;
  const recipe = readRecipeFromUI();
  const isBw = el.chkIsBw.checked ? "1" : "0";
  canvasCtrl.updateAfterImage(api.renderUrl(state.activeFrame.id, "after", recipe, { is_bw: isBw }));
}, 90);

let pendingRecipeSave = null;
const recipeSaveSeqByFrame = new Map();

async function commitRecipeSave(frameId, payload) {
  const seq = (recipeSaveSeqByFrame.get(frameId) || 0) + 1;
  recipeSaveSeqByFrame.set(frameId, seq);
  try {
    const updated = await api.patchFrame(frameId, payload);
    if (recipeSaveSeqByFrame.get(frameId) !== seq) return;
    if (state.activeFrameId === updated.id) {
      state.activeFrame = updated;
    }
    syncListFrame(updated);
  } catch (err) {
    if (recipeSaveSeqByFrame.get(frameId) === seq) {
      showToast(`Failed saving tone: ${err.message}`);
    }
  }
}

function flushPendingRecipeSave() {
  if (!pendingRecipeSave) return Promise.resolve();
  const { timerId, frameId, payload } = pendingRecipeSave;
  clearTimeout(timerId);
  pendingRecipeSave = null;
  return commitRecipeSave(frameId, payload);
}

function discardPendingRecipeSave(frameIds) {
  const drop = new Set(frameIds);
  if (pendingRecipeSave && drop.has(pendingRecipeSave.frameId)) {
    clearTimeout(pendingRecipeSave.timerId);
    pendingRecipeSave = null;
  }
  for (const fid of drop) {
    recipeSaveSeqByFrame.set(fid, (recipeSaveSeqByFrame.get(fid) || 0) + 1);
  }
}

function saveRecipeDebounced() {
  if (state.activeFrameId === null) return;
  const targetFrameId = state.activeFrameId;
  const payload = { recipe: readRecipeFromUI(), is_bw: el.chkIsBw.checked };
  if (pendingRecipeSave && pendingRecipeSave.frameId !== targetFrameId) {
    flushPendingRecipeSave();
  } else if (pendingRecipeSave) {
    clearTimeout(pendingRecipeSave.timerId);
  }
  const timerId = setTimeout(() => {
    if (!pendingRecipeSave || pendingRecipeSave.timerId !== timerId) return;
    const item = pendingRecipeSave;
    pendingRecipeSave = null;
    commitRecipeSave(item.frameId, item.payload);
  }, 260);
  pendingRecipeSave = { timerId, frameId: targetFrameId, payload };
}

function syncListFrame(updated) {
  const idx = state.frames.findIndex((f) => f.id === updated.id);
  if (idx >= 0) {
    state.frames[idx] = { ...state.frames[idx], ...updated };
  }
}

async function rotateActiveFrame(deltaDeg) {
  if (!state.activeFrame) return;
  await flushPendingRecipeSave();
  if (!state.activeFrame) return;
  const targetFrameId = state.activeFrame.id;
  const nextRot = ((state.activeFrame.rotation_deg + deltaDeg) % 360 + 360) % 360;
  try {
    const updated = await api.patchFrame(targetFrameId, { rotation_deg: nextRot });
    syncListFrame(updated);
    if (state.activeFrameId !== updated.id) return;
    state.activeFrame = updated;
    el.rotationReadout.textContent = `${updated.rotation_deg}°`;
    if (!state.cropMode) {
      const recipe = readRecipeFromUI();
      await canvasCtrl.loadCompareImages(
        api.renderUrl(updated.id, "before"),
        api.renderUrl(updated.id, "after", recipe, { is_bw: updated.is_bw ? "1" : "0" })
      );
    }
  } catch (err) {
    showToast(`Rotate failed: ${err.message}`);
  }
}

async function setActiveStatus(status, advance = false) {
  if (!state.activeFrame) return;
  await flushPendingRecipeSave();
  if (!state.activeFrame) return;
  const targetFrameId = state.activeFrame.id;
  try {
    const payload = { status };
    if (status === "approved") payload.clear_needs_review = true;
    const updated = await api.patchFrame(targetFrameId, payload);
    syncListFrame(updated);
    refreshSidebarFilterCounts();
    if (state.activeFrameId === updated.id) {
      state.activeFrame = updated;
      renderInspectorPanel(updated);
      if (advance) {
        navigateInspector(1);
      }
    }
  } catch (err) {
    showToast(`Update failed: ${err.message}`);
  }
}

let isPagingInspector = false;

async function navigateInspector(offset) {
  if (isPagingInspector || !state.frames.length || state.activeFrameId === null) return;
  const idx = state.frames.findIndex((f) => f.id === state.activeFrameId);
  if (idx < 0) return;
  const nextIdx = idx + offset;
  if (nextIdx >= 0 && nextIdx < state.frames.length) {
    openInspector(state.frames[nextIdx].id);
    return;
  }
  if (nextIdx >= state.frames.length && state.page < state.totalPages) {
    isPagingInspector = true;
    try {
      state.page += 1;
      await refreshFrames();
      if (state.frames.length > 0) {
        openInspector(state.frames[0].id);
      }
    } catch (err) {
      state.page = Math.max(1, state.page - 1);
      showToast(`Failed loading next page: ${err.message}`);
    } finally {
      isPagingInspector = false;
    }
    return;
  }
  if (nextIdx < 0 && state.page > 1) {
    isPagingInspector = true;
    try {
      state.page -= 1;
      await refreshFrames();
      if (state.frames.length > 0) {
        openInspector(state.frames[state.frames.length - 1].id);
      }
    } catch (err) {
      state.page = Math.min(state.totalPages, state.page + 1);
      showToast(`Failed loading previous page: ${err.message}`);
    } finally {
      isPagingInspector = false;
    }
  }
}

async function toggleCropMode(forceState = null) {
  if (!state.activeFrame) return;
  state.cropMode = forceState === null ? !state.cropMode : Boolean(forceState);
  el.btnToggleCropMode.classList.toggle("active", state.cropMode);
  el.cropToolbar.classList.toggle("hidden", !state.cropMode);
  el.btnZoomFit.disabled = state.cropMode;
  el.btnZoom100.disabled = state.cropMode;
  el.btnPeekBefore.disabled = state.cropMode;

  if (state.cropMode) {
    canvasCtrl.setMode("crop");
    canvasCtrl.setCropBoxes(
      state.activeFrame.siblings || [],
      state.activeFrame.id,
      state.activeFrame.deskew_deg
    );
    await canvasCtrl.loadSourceImage(api.sourcePreviewUrl(state.activeFrame.source_file_id));
  } else {
    canvasCtrl.setMode("compare");
    const recipe = readRecipeFromUI();
    await canvasCtrl.loadCompareImages(
      api.renderUrl(state.activeFrame.id, "before"),
      api.renderUrl(state.activeFrame.id, "after", recipe, { is_bw: el.chkIsBw.checked ? "1" : "0" })
    );
  }
}

function computeSwappedDate(frame) {
  if (!frame.date_iso) return null;
  const parts = frame.date_iso.split("-").map(Number);
  if (parts.length !== 3) return null;
  const [y, m, d] = parts;

  // Check if raw stamp has 3 two-digit tokens allowing YY-MM-DD <-> MM-DD-YY
  if (frame.date_raw_text) {
    const tokens = frame.date_raw_text.match(/\d{2}/g);
    if (tokens && tokens.length === 3) {
      const [a, b, c] = tokens.map(Number);
      const twoY = y % 100;
      if (twoY === a && m === b && d === c && a >= 1 && a <= 12 && b >= 1 && b <= 31) {
        const fullYear = c >= 70 ? 1900 + c : 2000 + c;
        if (isValidCalendarDate(fullYear, a, b)) {
          return `${fullYear}-${String(a).padStart(2, "0")}-${String(b).padStart(2, "0")}`;
        }
      } else if (twoY === c && m === a && d === b && b >= 1 && b <= 12 && c >= 1 && c <= 31) {
        const fullYear = a >= 70 ? 1900 + a : 2000 + a;
        if (isValidCalendarDate(fullYear, b, c)) {
          return `${fullYear}-${String(b).padStart(2, "0")}-${String(c).padStart(2, "0")}`;
        }
      }
    }
  }

  // Fallback MM <-> DD swap when day <= 12 and m !== d
  if (d >= 1 && d <= 12 && m !== d && isValidCalendarDate(y, d, m)) {
    return `${y}-${String(d).padStart(2, "0")}-${String(m).padStart(2, "0")}`;
  }
  return null;
}

function isValidCalendarDate(y, m, d) {
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
}

function canSwapDate(frame) {
  return computeSwappedDate(frame) !== null;
}

function trackStartedJob(job) {
  if (!job || !job.id) return;
  state.lastActiveJobIds.add(job.id);
  state.knownFinishedJobIds.delete(job.id);
}

async function pollJobs() {
  try {
    const data = await api.fetchJobs(12);
    const jobs = data.jobs || [];
    const active = jobs.find((j) => j.status === "queued" || j.status === "running");

    // Seed historical terminal jobs on initial load so we don't spuriously reload on startup
    if (!state.jobsInitialized) {
      for (const j of jobs) {
        if ((j.status === "completed" || j.status === "failed" || j.status === "cancelled") && !state.lastActiveJobIds.has(j.id)) {
          state.knownFinishedJobIds.add(j.id);
        }
      }
      state.jobsInitialized = true;
    }

    // Detect recently finished jobs (including fast scans that finished before the first poll saw them)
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
        showToast(`${newlyFailedJob.job_type.replaceAll("_", " ")} failed: ${newlyFailedJob.message || "see job bar"}`);
      } else if (newlyWarnJob) {
        showToast(`${newlyWarnJob.job_type.replaceAll("_", " ")} finished with ${newlyWarnJob.failed_items} error(s)`);
      } else if (newlyCompletedJob?.message) {
        showToast(newlyCompletedJob.message);
      }
    } else if (active && active.total_items > 0) {
      const progressTick = `${active.id}:${active.completed_items}`;
      const nowMs = Date.now();
      if (progressTick !== state.lastProgressTick && (nowMs - state.lastPeriodicRefreshAt) > 4000) {
        state.lastProgressTick = progressTick;
        state.lastPeriodicRefreshAt = nowMs;
        await refreshRoots();
        await refreshFrames();
      }
    }

    const exportJob = jobs.find((j) => j.job_type === "export" && (j.status === "queued" || j.status === "running"));
    if (exportJob) {
      el.exportProgressWrap.classList.remove("hidden");
      const total = Math.max(1, exportJob.total_items || 0);
      const pct = exportJob.total_items ? Math.min(100, Math.round((exportJob.completed_items / total) * 100)) : 5;
      el.exportProgressLabel.textContent = "Exporting";
      el.exportProgressPct.textContent = exportJob.total_items ? `${exportJob.completed_items}/${exportJob.total_items}` : "...";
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

    const aiJob = jobs.find((j) => j.job_type === "ai_download" && (j.status === "queued" || j.status === "running"));
    const lastAiJob = jobs[0]?.job_type === "ai_download" ? jobs[0] : null;
    const syncDownloadProgress = (wrapEl, lblEl, pctEl, fillEl, msgEl) => {
      if (aiJob) {
        wrapEl.classList.remove("hidden");
        const total = Math.max(1, aiJob.total_items || 0);
        const pct = aiJob.total_items ? Math.min(100, Math.round((aiJob.completed_items / total) * 100)) : 5;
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
      el.aiDownloadProgressWrap, el.aiDownloadLabel, el.aiDownloadPct, el.aiDownloadFill, el.aiDownloadMsg
    );
    syncDownloadProgress(
      el.wizDownloadProgressWrap, el.wizDownloadLabel, el.wizDownloadPct, el.wizDownloadFill, el.wizDownloadMsg
    );
    el.btnAiDownload.disabled = Boolean(aiJob);
    el.btnWizDownload.disabled = Boolean(aiJob);

    const vlmJob = jobs.find((j) => j.job_type === "analyze_vlm" && (j.status === "queued" || j.status === "running"));
    state.activeVlmJobId = vlmJob ? vlmJob.id : null;
    const isCancellingVlm = Boolean(vlmJob && state.cancellingJobId === vlmJob.id);
    if (!vlmJob) {
      state.cancellingJobId = null;
    }

    if (vlmJob) {
      el.aiAnalyzeProgressWrap.classList.remove("hidden");
      const total = Math.max(1, vlmJob.total_items || 0);
      const pct = vlmJob.total_items ? Math.min(100, Math.round((vlmJob.completed_items / total) * 100)) : 5;
      el.aiAnalyzeLabel.textContent = isCancellingVlm ? "Cancelling AI Analysis..." : "AI Analysis Running";
      el.aiAnalyzePct.textContent = vlmJob.total_items ? `${vlmJob.completed_items}/${vlmJob.total_items} (${pct}%)` : "...";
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

    const displayJob = active || (jobs[0] && (jobs[0].status === "completed" || jobs[0].status === "cancelled") ? null : jobs[0]);
    if (active) {
      const total = Math.max(1, active.total_items || 0);
      const pct = active.total_items ? Math.min(100, Math.round((active.completed_items / total) * 100)) : 12;
      const labelText = active.job_type.replaceAll("_", " ");
      const pctText = active.total_items ? `${active.completed_items}/${active.total_items} (${pct}%)` : "...";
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

function scheduleJobPoll(ms) {
  clearTimeout(state.jobTimer);
  state.jobTimer = setTimeout(pollJobs, ms);
}

function pollJobsSoon() {
  clearTimeout(state.jobTimer);
  state.jobTimer = setTimeout(pollJobs, 200);
}

const openModalStack = [];

function openModal(id) {
  const node = document.getElementById(id);
  if (!node) return;
  node.classList.remove("hidden");
  const idx = openModalStack.indexOf(id);
  if (idx >= 0) openModalStack.splice(idx, 1);
  openModalStack.push(id);
}

function closeModal(id) {
  const node = document.getElementById(id);
  if (node) node.classList.add("hidden");
  const idx = openModalStack.indexOf(id);
  if (idx >= 0) openModalStack.splice(idx, 1);
  if (id === "confirmModal") {
    state.pendingConfirmCallback = null;
  }
}

function getTopmostOpenModalId() {
  for (let i = openModalStack.length - 1; i >= 0; i--) {
    const id = openModalStack[i];
    const node = document.getElementById(id);
    if (node && !node.classList.contains("hidden")) {
      return id;
    }
    openModalStack.splice(i, 1);
  }
  const visible = document.querySelectorAll(".modal-backdrop:not(.hidden)");
  if (visible.length > 0) {
    return visible[visible.length - 1].id || null;
  }
  return null;
}

function isAnyModalOpen() {
  return getTopmostOpenModalId() !== null;
}

function syncAiModalModeVisibility() {
  const isDisabled = el.chkAiDisabled.checked;
  const isExternal = !isDisabled && el.chkAiExternalMode.checked;
  el.chkAiExternalMode.disabled = isDisabled;
  el.aiManagedSection.classList.toggle("hidden", isDisabled || isExternal);
  el.aiExternalSection.classList.toggle("hidden", isDisabled || !isExternal);
  el.btnAiRunAnalysis.disabled = isDisabled;
}

function updateAiTopbarButton(jobs = []) {
  if (!el.btnAnalyzeAi) return;
  const dlRunning = jobs.some((j) => j.job_type === "ai_download" && (j.status === "queued" || j.status === "running"));
  const vlmRunning = jobs.some((j) => j.job_type === "analyze_vlm" && (j.status === "queued" || j.status === "running"));
  el.btnAnalyzeAi.classList.remove("btn-ai-setup-needed", "btn-ai-unavailable");

  if (dlRunning) {
    el.btnAnalyzeAi.disabled = true;
    el.btnAnalyzeAi.textContent = "Setting Up AI...";
    el.btnAnalyzeAi.title = "Downloading local AI runtime and model weights";
    return;
  }
  if (vlmRunning) {
    el.btnAnalyzeAi.disabled = true;
    el.btnAnalyzeAi.textContent = "Analyzing AI...";
    el.btnAnalyzeAi.title = "Running VLM orientation & date OCR analysis";
    return;
  }

  el.btnAnalyzeAi.disabled = false;
  const st = state.aiStatus;
  if (!st) {
    el.btnAnalyzeAi.textContent = "Analyze AI";
    return;
  }

  if (st.no_ai || st.effective_mode === "disabled") {
    el.btnAnalyzeAi.textContent = "Analyze AI (Off)";
    el.btnAnalyzeAi.classList.add("btn-ai-unavailable");
    el.btnAnalyzeAi.title = "AI analysis is disabled (--no-ai or Settings). Click to configure.";
    return;
  }

  const extReady = st.effective_mode === "external" && Boolean((st.settings?.external_base_url || "").trim());
  const managedReady = st.effective_mode === "managed" && Boolean(st.installed?.installed);
  if (!extReady && !managedReady) {
    el.btnAnalyzeAi.textContent = "Analyze AI (Setup)";
    el.btnAnalyzeAi.classList.add("btn-ai-setup-needed");
    el.btnAnalyzeAi.title = "Setup needed: download local AI runtime & model (or set an external endpoint) first.";
    return;
  }

  const unanalyzed = st.unanalyzed_count ?? 0;
  el.btnAnalyzeAi.textContent = unanalyzed > 0 ? `Analyze AI (${unanalyzed})` : "Analyze AI";
  el.btnAnalyzeAi.title = unanalyzed > 0
    ? `Run AI upright orientation & quartz date OCR on ${unanalyzed} unanalyzed frame(s)`
    : "All frames analyzed (click to re-analyze)";
}

function syncProfileInstallStatus(pillEl, profileId, inst, buttonEl = null) {
  const onDisk = Array.isArray(inst?.installed_profiles) ? inst.installed_profiles : [];
  const binOk = Boolean(inst?.binary_installed);
  const profileOk = binOk && onDisk.includes(profileId);
  if (profileOk) {
    pillEl.className = "status-pill approved";
    pillEl.textContent = "Installed & Ready";
    if (buttonEl) buttonEl.textContent = "Use Installed Model";
  } else if (binOk) {
    pillEl.className = "status-pill pending";
    pillEl.textContent = onDisk.length > 0
      ? `Binary Ready (On disk: ${onDisk.join(", ")})`
      : "Binary Ready (Model Not Downloaded)";
    if (buttonEl) buttonEl.textContent = "Download Selected Model";
  } else {
    pillEl.className = "status-pill pending";
    pillEl.textContent = "Not Installed";
    if (buttonEl) buttonEl.textContent = "Download Runtime & Model";
  }
}

function openSetupWizard({ warningText = "" } = {}) {
  const st = state.aiStatus || {};
  const hw = st.hardware || {};
  const inst = st.installed || {};
  const cfg = st.settings || {};

  const gpuStr = hw.gpu_name ? ` (${hw.gpu_name})` : "";
  el.wizHardwareSummary.textContent = hw.os_name
    ? `${hw.os_name}/${hw.arch} • Recommended: ${hw.recommended_backend}${gpuStr}`
    : "Detecting hardware...";
  el.wizSelBackend.value = cfg.backend || "auto";
  el.wizSelModelProfile.value = cfg.model_profile || "default";
  syncProfileInstallStatus(el.wizInstallStatus, el.wizSelModelProfile.value, inst, el.btnWizDownload);
  el.wizError.classList.add("hidden");
  if (warningText) {
    el.wizWarningBanner.textContent = warningText;
    el.wizWarningBanner.classList.remove("hidden");
  } else {
    el.wizWarningBanner.classList.add("hidden");
  }
  openModal("setupWizardModal");
}

function openConfirmDialog({ title, body, confirmLabel = "Continue", onConfirm }) {
  el.confirmModalTitle.textContent = title;
  el.confirmModalBody.textContent = body;
  el.btnConfirmProceed.textContent = confirmLabel;
  state.pendingConfirmCallback = onConfirm;
  openModal("confirmModal");
}

function formatGiB(bytes) {
  return `${(Number(bytes || 0) / (1024 ** 3)).toFixed(1)} GiB`;
}

function populateAiModelDropdowns(manifest) {
  const models = manifest?.models;
  if (!Array.isArray(models) || models.length === 0) return;
  const targets = [el.selAiModelProfile, el.wizSelModelProfile].filter(Boolean);
  for (const selectEl of targets) {
    const prevValue = selectEl.value;
    selectEl.innerHTML = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      const sizeStr = formatGiB(m.total_size_bytes);
      const vramStr = m.vram_estimate_gb ? `${m.vram_estimate_gb} GB VRAM` : "";
      opt.textContent = `${m.name} (~${sizeStr}${vramStr ? `, ${vramStr}` : ""})`;
      selectEl.appendChild(opt);
    }
    if (prevValue && models.some((m) => m.id === prevValue)) {
      selectEl.value = prevValue;
    }
  }
}

async function refreshAiStatus(preserveForm = false) {
  el.aiSettingsError.classList.add("hidden");
  try {
    const st = await api.fetchAiStatus();
    state.aiStatus = st;
    populateAiModelDropdowns(st.manifest);
    const hw = st.hardware || {};
    const inst = st.installed || {};
    const cfg = st.settings || {};

    const gpuStr = hw.gpu_name ? ` (${hw.gpu_name})` : "";
    el.aiHardwareSummary.textContent =
      `${hw.os_name}/${hw.arch} • Recommended: ${hw.recommended_backend}${gpuStr}`;

    if (st.no_ai || st.effective_mode === "disabled") {
      el.aiInstallStatus.className = "status-pill pending";
      el.aiInstallStatus.textContent = "Disabled (--no-ai)";
      el.aiInstallDetails.textContent = "AI downloads and analysis are disabled. All non-AI features remain active.";
    } else if (st.effective_mode === "external") {
      el.aiInstallStatus.className = "status-pill approved";
      el.aiInstallStatus.textContent = "External Endpoint";
      el.aiInstallDetails.textContent = cfg.external_base_url || "No endpoint URL configured yet.";
    } else if (inst.installed) {
      el.aiInstallStatus.className = "status-pill approved";
      el.aiInstallStatus.textContent = st.server?.running ? `Ready (port ${st.server.port})` : "Installed";
      const onDisk = (inst.installed_profiles || []).join(", ") || inst.model_profile || "-";
      el.aiInstallDetails.textContent =
        `Binary: ${inst.binary_path || "-"} (${inst.backend || "auto"})\nModel: ${inst.model_path || "-"}\nInstalled profiles: ${onDisk}`;
    } else {
      syncProfileInstallStatus(el.aiInstallStatus, cfg.model_profile || "default", inst);
      const onDisk = Array.isArray(inst.installed_profiles) && inst.installed_profiles.length > 0
        ? ` Installed on disk: ${inst.installed_profiles.join(", ")}.`
        : "";
      el.aiInstallDetails.textContent =
        `Download managed llama-server + selected VLM into data/runtime/ or toggle External Endpoint.${onDisk}`;
    }

    if (!preserveForm) {
      el.chkAiDisabled.checked = st.effective_mode === "disabled";
      el.chkAiExternalMode.checked = cfg.mode === "external";
      el.selAiBackend.value = cfg.backend || "auto";
      el.selAiModelProfile.value = cfg.model_profile || "default";
      el.inpAiEndpointUrl.value = cfg.external_base_url || "";
      el.inpAiExternalModel.value = cfg.external_model || "";
      el.inpAiExternalApiKey.value = "";
      el.inpAiThreshold.value = String(cfg.confidence_threshold ?? 0.80);
      el.selAiDateFormat.value = cfg.date_format || "auto";
      el.chkAiCornerZoom.checked = cfg.corner_zoom !== false;
    }

    const hasKey = Boolean(cfg.has_external_api_key);
    el.btnAiClearApiKey.classList.toggle("hidden", !hasKey);
    el.aiApiKeyStatus.textContent = hasKey
      ? "A saved API key is stored in local settings (leave field blank to keep it)."
      : "No API key stored.";

    const unanalyzed = st.unanalyzed_count ?? 0;
    el.btnAiRunAnalysis.textContent = unanalyzed > 0
      ? `Run AI Analysis on Unanalyzed Frames (${unanalyzed})`
      : "Run AI Analysis on Unanalyzed Frames";

    syncAiModalModeVisibility();
    updateAiTopbarButton();
    if (!el.setupWizardModal.classList.contains("hidden") && inst.installed) {
      el.wizInstallStatus.className = "status-pill approved";
      el.wizInstallStatus.textContent = "Installed & Ready";
      el.wizWarningBanner.classList.add("hidden");
    }
  } catch (err) {
    el.aiSettingsError.textContent = `Failed loading AI status: ${err.message}`;
    el.aiSettingsError.classList.remove("hidden");
  }
}

function readAiSettingsPayload() {
  const mode = el.chkAiDisabled.checked
    ? "disabled"
    : (el.chkAiExternalMode.checked ? "external" : "managed");
  const payload = {
    mode,
    backend: el.selAiBackend.value,
    model_profile: el.selAiModelProfile.value,
    external_base_url: el.inpAiEndpointUrl.value.trim(),
    external_model: el.inpAiExternalModel.value.trim(),
    confidence_threshold: Math.max(0, Math.min(1, parseFloat(el.inpAiThreshold.value) || 0.80)),
    date_format: el.selAiDateFormat.value || "auto",
    corner_zoom: el.chkAiCornerZoom.checked,
  };
  const enteredKey = el.inpAiExternalApiKey.value.trim();
  if (enteredKey) {
    payload.external_api_key = enteredKey;
  }
  return payload;
}

let activeRetryRunId = null;

const FOLDER_PRESETS = {
  preserve: ["{rel_dir}/{stem}_f{frame:02d}", "{rel_dir}/{stem}"],
  preserve_by_date: ["{rel_dir}/{year}/{year}-{month}/{stem}_f{frame:02d}", "{rel_dir}/Undated/{stem}"],
  by_date: ["{year}/{year}-{month}/{stem}_f{frame:02d}", "Undated/{rel_dir}/{stem}"],
};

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

let exportPreviewSeq = 0;
let exportFailedSeq = 0;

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
    const offlineSuffix = res.skipped_offline_count > 0 ? ` (${res.skipped_offline_count} offline skipped)` : "";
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
        .map((it) => `<div>#${it.frame_id} ${escapeHtml(it.rel_path)}: ${escapeHtml(it.error_message || "Failed")}</div>`)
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
    el.selExportScope.value = prof.scope && prof.scope !== "selection" ? prof.scope : "approved";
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

function bindEvents() {
  el.btnViewGrid.addEventListener("click", () => switchView("grid"));
  el.btnViewInspector.addEventListener("click", () => switchView("inspector"));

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

  // Smart filters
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

  // Folder Navigator helper (shared by Add Scan Folder and Export Destination browser)
  function buildBreadcrumbs(rawPath) {
    const norm = String(rawPath || "").replace(/\\/g, "/");
    if (/^[a-zA-Z]:/.test(norm)) {
      const drive = norm.slice(0, 2);
      const rest = norm.slice(2).split("/").filter(Boolean);
      let acc = `${drive}\\`;
      const crumbs = [{ label: drive, path: acc }];
      for (const part of rest) {
        acc += (acc.endsWith("\\") ? "" : "\\") + part;
        crumbs.push({ label: part, path: acc });
      }
      return crumbs;
    }
    const parts = norm.split("/").filter(Boolean);
    let acc = "/";
    const crumbs = [{ label: "/", path: "/" }];
    for (const part of parts) {
      acc += (acc.endsWith("/") ? "" : "/") + part;
      crumbs.push({ label: part, path: acc });
    }
    return crumbs;
  }

  function createFolderNavigator({ pathInput, rootsEl, upBtn, breadcrumbsEl, dirListEl, hintEl = null }) {
    let currentPath = "";
    let parentPath = null;
    let seq = 0;

    async function loadRoots() {
      try {
        const res = await api.fetchFsRoots();
        const items = res.items || [];
        rootsEl.innerHTML = items
          .map(
            (r) =>
              `<button type="button" class="fs-root-pill" data-path="${escapeHtml(r.path)}">${escapeHtml(r.name)}</button>`
          )
          .join("");
        for (const btn of rootsEl.querySelectorAll(".fs-root-pill")) {
          btn.addEventListener("click", () => navigate(btn.dataset.path));
        }
        return items;
      } catch {
        rootsEl.innerHTML = "";
        return [];
      }
    }

    async function navigate(targetPath = "", { rethrow = false } = {}) {
      const mySeq = ++seq;
      dirListEl.innerHTML = '<div class="empty-hint">Loading folders...</div>';
      try {
        const data = await api.listDirectory(targetPath);
        if (mySeq !== seq) return false;
        currentPath = data.path;
        parentPath = data.parent || null;
        if (pathInput) pathInput.value = currentPath;
        upBtn.disabled = !parentPath;
        if (hintEl) {
          hintEl.textContent = data.scan_file_count > 0 ? `${data.scan_file_count} scan(s) here` : "";
        }

        const crumbs = buildBreadcrumbs(currentPath);
        breadcrumbsEl.innerHTML = crumbs
          .map(
            (c) =>
              `<button type="button" class="fs-crumb" data-path="${escapeHtml(c.path)}">${escapeHtml(c.label)}</button>`
          )
          .join('<span class="fs-crumb-sep">/</span>');
        for (const btn of breadcrumbsEl.querySelectorAll(".fs-crumb")) {
          btn.addEventListener("click", () => navigate(btn.dataset.path));
        }

        for (const pill of rootsEl.querySelectorAll(".fs-root-pill")) {
          pill.classList.toggle("active", pill.dataset.path === currentPath);
        }

        const dirs = data.items || [];
        if (dirs.length === 0) {
          dirListEl.innerHTML = '<div class="empty-hint">No subfolders in this directory.</div>';
        } else {
          dirListEl.innerHTML = dirs
            .map(
              (d) =>
                `<button type="button" class="fs-dir-item" data-path="${escapeHtml(d.path)}">` +
                `<span class="fs-dir-icon">&#128193;</span>` +
                `<span class="fs-dir-name">${escapeHtml(d.name)}</span>` +
                `</button>`
            )
            .join("");
          for (const btn of dirListEl.querySelectorAll(".fs-dir-item")) {
            btn.addEventListener("click", () => navigate(btn.dataset.path));
          }
        }
      } catch (err) {
        if (rethrow) throw err;
        if (mySeq !== seq) return false;
        dirListEl.innerHTML = `<div class="error-text">${escapeHtml(err.message)}</div>`;
        return false;
      }
      return true;
    }

    upBtn.addEventListener("click", () => {
      if (parentPath) navigate(parentPath);
    });

    return {
      async openAt(preferredPath = "") {
        const roots = await loadRoots();
        const fallback = roots[0]?.path || "";
        const raw = (preferredPath || "").trim();
        if (raw) {
          try {
            await navigate(raw, { rethrow: true });
            return;
          } catch {
            // Walk up to parent directory if the typed destination does not exist yet
            const crumbs = buildBreadcrumbs(raw);
            for (let i = crumbs.length - 2; i >= 0; i--) {
              try {
                await navigate(crumbs[i].path, { rethrow: true });
                return;
              } catch {
                // continue walking up
              }
            }
          }
        }
        await navigate(fallback);
      },
      navigate,
      getCurrentPath: () => currentPath || (pathInput ? pathInput.value.trim() : ""),
    };
  }

  const addRootNav = createFolderNavigator({
    pathInput: el.rootPathInput,
    rootsEl: el.addRootFsRoots,
    upBtn: el.btnAddRootUp,
    breadcrumbsEl: el.addRootBreadcrumbs,
    dirListEl: el.addRootDirList,
    hintEl: el.addRootScanHint,
  });

  const exportFolderNav = createFolderNavigator({
    pathInput: el.fbPathInput,
    rootsEl: el.fbFsRoots,
    upBtn: el.btnFbUp,
    breadcrumbsEl: el.fbBreadcrumbs,
    dirListEl: el.fbDirList,
  });

  // Add Root Modal
  const openAddRoot = async () => {
    el.addRootError.classList.add("hidden");
    openModal("addRootModal");
    const lastRoot = state.roots[state.roots.length - 1]?.path || "";
    await addRootNav.openAt(el.rootPathInput.value.trim() || lastRoot);
  };
  el.btnAddRoot.addEventListener("click", openAddRoot);
  el.btnEmptyAddRoot.addEventListener("click", openAddRoot);
  el.btnAddRootGo.addEventListener("click", () => {
    addRootNav.navigate(el.rootPathInput.value.trim());
  });
  el.rootPathInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.ctrlKey && !e.metaKey) {
      // Allow Enter in path bar when editing path to browse if not submitting via Scan button
      const typed = el.rootPathInput.value.trim();
      if (typed && typed !== addRootNav.getCurrentPath()) {
        e.preventDefault();
        addRootNav.navigate(typed);
      }
    }
  });

  // Export Destination Folder Browser Modal
  el.btnBrowseExportDest.addEventListener("click", async () => {
    el.fbError.classList.add("hidden");
    el.fbNewFolderRow.classList.add("hidden");
    openModal("folderBrowserModal");
    await exportFolderNav.openAt(el.inpExportDest.value.trim());
  });
  el.btnFbGo.addEventListener("click", () => {
    el.fbError.classList.add("hidden");
    exportFolderNav.navigate(el.fbPathInput.value.trim());
  });
  el.fbPathInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      el.fbError.classList.add("hidden");
      exportFolderNav.navigate(el.fbPathInput.value.trim());
    }
  });
  el.btnFbNewFolder.addEventListener("click", () => {
    el.fbError.classList.add("hidden");
    el.fbNewFolderRow.classList.remove("hidden");
    el.fbNewFolderInput.value = "";
    el.fbNewFolderInput.focus();
  });
  el.btnFbCancelFolder.addEventListener("click", () => {
    el.fbNewFolderRow.classList.add("hidden");
    el.fbError.classList.add("hidden");
  });
  const submitNewExportFolder = async () => {
    const parent = exportFolderNav.getCurrentPath();
    const name = el.fbNewFolderInput.value.trim();
    if (!parent || !name) return;
    el.fbError.classList.add("hidden");
    try {
      const created = await api.createDirectory(parent, name);
      el.fbNewFolderRow.classList.add("hidden");
      await exportFolderNav.navigate(created.path);
    } catch (err) {
      el.fbError.textContent = err.message;
      el.fbError.classList.remove("hidden");
    }
  };
  el.btnFbCreateFolder.addEventListener("click", submitNewExportFolder);
  el.fbNewFolderInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      submitNewExportFolder();
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      el.fbNewFolderRow.classList.add("hidden");
    }
  });
  el.btnFbSelect.addEventListener("click", () => {
    const picked = exportFolderNav.getCurrentPath();
    if (picked) {
      el.inpExportDest.value = picked;
      el.inpExportDest.dispatchEvent(new Event("input", { bubbles: true }));
    }
    closeModal("folderBrowserModal");
  });

  el.addRootForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    el.addRootError.classList.add("hidden");
    try {
      const res = await api.addRoot(
        el.rootPathInput.value.trim(),
        el.rootLabelInput.value.trim() || null,
        el.rootAutoAnalyze.checked
      );
      trackStartedJob(res?.job);
      closeModal("addRootModal");
      el.addRootForm.reset();
      el.rootAutoAnalyze.checked = true;
      showToast("Scan queued");
      await refreshRoots();
      pollJobsSoon();
    } catch (err) {
      el.addRootError.textContent = err.message;
      el.addRootError.classList.remove("hidden");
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

  el.btnAnalyzeAi.addEventListener("click", async () => {
    try {
      if (!state.aiStatus) {
        await refreshAiStatus();
      }
      const st = state.aiStatus || {};
      const cfg = st.settings || {};
      const inst = st.installed || {};

      if (st.no_ai || st.effective_mode === "disabled") {
        showToast("AI analysis is disabled. Enable Local AI or an External Endpoint in Settings / AI.");
        openModal("aiSettingsModal");
        await refreshAiStatus();
        return;
      }

      if (st.effective_mode === "external" && !(cfg.external_base_url || "").trim()) {
        showToast("Configure an external OpenAI-compatible vision URL first.");
        openModal("aiSettingsModal");
        await refreshAiStatus();
        return;
      }

      if (st.effective_mode === "managed" && !inst.installed) {
        openSetupWizard({
          warningText: "Local AI runtime & vision model setup is required before running Analyze AI. Choose a hardware backend and model below to download once into data/runtime/.",
        });
        return;
      }

      if ((state.counts.all ?? 0) === 0) {
        showToast("Add & scan a folder first before running AI analysis.");
        return;
      }

      const unanalyzed = st.unanalyzed_count ?? 0;
      const runAi = async (reanalyze) => {
        const res = await api.triggerAnalyzeAi({
          reanalyze,
          confidence_threshold: cfg.confidence_threshold ?? 0.80,
          corner_zoom: cfg.corner_zoom !== false,
        });
        trackStartedJob(res?.job);
        showToast(reanalyze ? "Re-running AI analysis on all frames" : `AI orientation & date OCR queued for ${unanalyzed} frame(s)`);
        pollJobsSoon();
      };

      if (unanalyzed > 0) {
        await runAi(false);
      } else {
        openConfirmDialog({
          title: "Re-run AI Analysis?",
          body: "All active frames already have AI orientation & date OCR results. Do you want to re-analyze all frames?",
          confirmLabel: "Re-run AI on All",
          onConfirm: () => runAi(true),
        });
      }
    } catch (err) {
      showToast(`AI analysis failed: ${err.message}`);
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

  const dismissWizard = async () => {
    closeModal("setupWizardModal");
    try {
      await api.saveAiSettings({ setup_wizard_completed: true });
      await refreshAiStatus();
    } catch {
      // Ignore dismiss persistence errors cleanly
    }
  };
  el.btnWizClose.addEventListener("click", dismissWizard);
  el.btnWizSkip.addEventListener("click", () => {
    dismissWizard();
    showToast("Skipped AI setup. Click 'Analyze AI' or 'Settings / AI' anytime to set up.");
  });
  el.btnWizExternal.addEventListener("click", async () => {
    await dismissWizard();
    openModal("aiSettingsModal");
    el.chkAiExternalMode.checked = true;
    syncAiModalModeVisibility();
  });
  el.wizSelModelProfile.addEventListener("change", () => {
    syncProfileInstallStatus(
      el.wizInstallStatus,
      el.wizSelModelProfile.value,
      state.aiStatus?.installed,
      el.btnWizDownload
    );
  });
  el.selAiModelProfile.addEventListener("change", () => {
    if (!el.chkAiDisabled.checked && !el.chkAiExternalMode.checked) {
      syncProfileInstallStatus(
        el.aiInstallStatus,
        el.selAiModelProfile.value,
        state.aiStatus?.installed
      );
    }
  });
  el.btnWizDownload.addEventListener("click", async () => {
    el.wizError.classList.add("hidden");
    try {
      const backend = el.wizSelBackend.value;
      const modelProfile = el.wizSelModelProfile.value;
      const inst = state.aiStatus?.installed || {};
      const onDisk = Array.isArray(inst.installed_profiles) ? inst.installed_profiles : [];
      await api.saveAiSettings({
        mode: "managed",
        backend,
        model_profile: modelProfile,
        setup_wizard_completed: true,
      });
      if (inst.binary_installed && onDisk.includes(modelProfile)) {
        await refreshAiStatus();
        closeModal("setupWizardModal");
        showToast(`Activated installed ${modelProfile} model`);
        return;
      }
      const res = await api.triggerAiDownload(backend, modelProfile, false);
      trackStartedJob(res?.job);
      showToast("Downloading AI runtime & model (watch progress below)");
      pollJobsSoon();
    } catch (err) {
      el.wizError.textContent = err.message;
      el.wizError.classList.remove("hidden");
    }
  });

  // Modal close buttons & backdrop clicks
  for (const btn of document.querySelectorAll("[data-close]")) {
    btn.addEventListener("click", () => closeModal(btn.dataset.close));
  }
  for (const modal of document.querySelectorAll(".modal-backdrop")) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) {
        if (modal.id === "setupWizardModal") {
          dismissWizard();
        } else {
          closeModal(modal.id);
        }
      }
    });
  }
  el.btnHelp.addEventListener("click", () => openModal("shortcutsModal"));

  // Settings -> AI Runtime modal
  el.btnAiSettings.addEventListener("click", async () => {
    openModal("aiSettingsModal");
    await refreshAiStatus();
  });
  el.chkAiExternalMode.addEventListener("change", syncAiModalModeVisibility);
  el.chkAiDisabled.addEventListener("change", syncAiModalModeVisibility);

  el.btnAiSaveSettings.addEventListener("click", async () => {
    el.aiSettingsError.classList.add("hidden");
    try {
      await api.saveAiSettings(readAiSettingsPayload());
      await refreshAiStatus();
      showToast("AI settings saved");
    } catch (err) {
      el.aiSettingsError.textContent = err.message;
      el.aiSettingsError.classList.remove("hidden");
    }
  });

  el.btnAiClearApiKey.addEventListener("click", async () => {
    el.aiSettingsError.classList.add("hidden");
    try {
      await api.saveAiSettings({ clear_external_api_key: true });
      el.inpAiExternalApiKey.value = "";
      await refreshAiStatus(true);
      showToast("Saved external API key cleared");
    } catch (err) {
      el.aiSettingsError.textContent = err.message;
      el.aiSettingsError.classList.remove("hidden");
    }
  });

  el.btnAiDownload.addEventListener("click", async () => {
    el.aiSettingsError.classList.add("hidden");
    try {
      await api.saveAiSettings(readAiSettingsPayload());
      const res = await api.triggerAiDownload(el.selAiBackend.value, el.selAiModelProfile.value, false);
      trackStartedJob(res?.job);
      showToast("AI runtime & model download started");
      pollJobsSoon();
    } catch (err) {
      el.aiSettingsError.textContent = err.message;
      el.aiSettingsError.classList.remove("hidden");
    }
  });

  el.btnAiRunAnalysis.addEventListener("click", async () => {
    el.aiSettingsError.classList.add("hidden");
    try {
      const payload = readAiSettingsPayload();
      await api.saveAiSettings(payload);
      const res = await api.triggerAnalyzeAi({
        reanalyze: el.chkAiReanalyze.checked,
        confidence_threshold: payload.confidence_threshold,
        corner_zoom: payload.corner_zoom,
      });
      trackStartedJob(res?.job);
      closeModal("aiSettingsModal");
      showToast("AI orientation & date analysis queued");
      pollJobsSoon();
    } catch (err) {
      el.aiSettingsError.textContent = err.message;
      el.aiSettingsError.classList.remove("hidden");
    }
  });

  // Export Drawer Modal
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
    el.selExportScope, el.inpExportDest, el.chkExportMasters, el.selExportMasterMode,
    el.selExportCompression, el.chkExportViewing, el.selExportViewingFormat,
    el.inpExportQuality, el.inpExportMaxEdge, el.inpExportDatedTpl,
    el.inpExportUndatedTpl, el.chkExportOmitSingleSuffix, el.chkExportOverwrite,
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

  // Batch Action Bar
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
  el.btnBatchRotate.addEventListener("click", () => runBatch({ action: "rotate", delta_deg: 90 }, "Rotated +90°"));
  el.btnBatchApplyRecipe.addEventListener("click", () => {
    if (state.copiedRecipe) {
      runBatch({ action: "apply_recipe", recipe: state.copiedRecipe }, "Applied copied recipe");
    } else if (state.activeFrameId) {
      runBatch({ action: "apply_recipe", source_frame_id: state.activeFrameId }, "Applied active recipe");
    }
  });
  el.btnBatchPropagateDate.addEventListener("click", () => {
    const active = state.frames.find((f) => f.id === state.activeFrameId);
    if (active && active.date_iso) {
      runBatch({ action: "propagate_date", source_frame_id: active.id }, `Set date ${active.date_iso}`);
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

  // Inspector controls
  el.btnBackToGrid.addEventListener("click", () => switchView("grid"));
  el.btnPrevFrame.addEventListener("click", () => navigateInspector(-1));
  el.btnNextFrame.addEventListener("click", () => navigateInspector(1));
  el.btnToggleCropMode.addEventListener("click", () => toggleCropMode());

  el.btnZoomFit.addEventListener("click", () => {
    el.btnZoomFit.classList.add("active");
    el.btnZoom100.classList.remove("active");
    canvasCtrl.setZoomMode("fit");
  });
  el.btnZoom100.addEventListener("click", () => {
    el.btnZoom100.classList.add("active");
    el.btnZoomFit.classList.remove("active");
    canvasCtrl.setZoomMode("actual");
  });

  el.btnPeekBefore.addEventListener("pointerdown", () => canvasCtrl.setPeekBefore(true));
  el.btnPeekBefore.addEventListener("pointerup", () => canvasCtrl.setPeekBefore(false));
  el.btnPeekBefore.addEventListener("pointerleave", () => canvasCtrl.setPeekBefore(false));

  el.btnApprove.addEventListener("click", () => setActiveStatus("approved", true));
  el.btnReject.addEventListener("click", () => setActiveStatus("rejected", false));
  el.btnClearReview.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    await flushPendingRecipeSave();
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    try {
      const updated = await api.patchFrame(targetId, { clear_needs_review: true });
      syncListFrame(updated);
      refreshSidebarFilterCounts();
      if (state.activeFrameId === updated.id) {
        state.activeFrame = updated;
        renderInspectorPanel(updated);
      }
      showToast("Review flag cleared");
    } catch (err) {
      showToast(`Clear review failed: ${err.message}`);
    }
  });

  el.btnRotCCW.addEventListener("click", () => rotateActiveFrame(-90));
  el.btnRot180.addEventListener("click", () => rotateActiveFrame(180));
  el.btnRotCW.addEventListener("click", () => rotateActiveFrame(90));

  // Tone sliders & checkboxes
  const toneInputs = [
    el.chkInvertNeg, el.chkAutoLevels, el.chkAutoWb, el.chkIsBw,
    el.sldClipLow, el.sldClipHigh, el.sldWbStrength, el.sldExposure,
    el.sldContrast, el.sldWarmth, el.sldTint, el.sldSaturation,
  ];
  for (const input of toneInputs) {
    input.addEventListener("input", () => {
      syncSliderReadouts();
      previewRecipeDebounced();
      saveRecipeDebounced();
    });
    if (input.type === "range") {
      input.addEventListener("change", () => input.blur());
      input.addEventListener("pointerup", () => input.blur());
    }
  }

  el.btnResetRecipe.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    await flushPendingRecipeSave();
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    const reset = {
      ...DEFAULT_RECIPE,
      invert_negative: Boolean(state.activeFrame.is_uninverted_neg),
    };
    try {
      const updated = await api.patchFrame(targetId, { recipe: reset });
      syncListFrame(updated);
      if (state.activeFrameId === updated.id) {
        state.activeFrame = updated;
        renderInspectorPanel(updated);
        previewRecipeDebounced();
      }
      showToast("Reset to auto defaults");
    } catch (err) {
      showToast(`Reset failed: ${err.message}`);
    }
  });

  el.btnCopyRecipe.addEventListener("click", () => {
    state.copiedRecipe = readRecipeFromUI();
    el.btnPasteRecipe.disabled = false;
    updateBatchBar();
    showToast("Recipe copied");
  });

  el.btnPasteRecipe.addEventListener("click", async () => {
    if (!state.copiedRecipe || !state.activeFrame) return;
    await flushPendingRecipeSave();
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    try {
      if (state.selectedIds.size > 1) {
        await api.batchFrames({
          frame_ids: [...state.selectedIds],
          action: "apply_recipe",
          recipe: state.copiedRecipe,
        });
        showToast(`Pasted recipe to ${state.selectedIds.size} selected frames`);
        if (state.activeFrameId === targetId) openInspector(targetId);
      } else {
        const updated = await api.patchFrame(targetId, { recipe: state.copiedRecipe });
        syncListFrame(updated);
        if (state.activeFrameId === updated.id) {
          state.activeFrame = updated;
          renderInspectorPanel(updated);
          previewRecipeDebounced();
        }
        showToast("Recipe pasted");
      }
    } catch (err) {
      showToast(`Paste failed: ${err.message}`);
    }
  });

  // Crop & Multi-frame toolbar
  el.deskewSlider.addEventListener("input", () => {
    const deg = parseFloat(el.deskewSlider.value);
    el.deskewVal.textContent = `${deg.toFixed(1)}°`;
    canvasCtrl.setDeskewDeg(deg);
  });
  el.deskewSlider.addEventListener("change", async () => {
    el.deskewSlider.blur();
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    const deg = parseFloat(el.deskewSlider.value);
    try {
      const updated = await api.patchFrame(targetId, { deskew_deg: deg });
      syncListFrame(updated);
      if (state.activeFrameId === updated.id) {
        state.activeFrame = updated;
      }
    } catch (err) {
      showToast(`Deskew update failed: ${err.message}`);
    }
  });
  el.deskewSlider.addEventListener("pointerup", () => el.deskewSlider.blur());
  el.btnResetDeskew.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    el.deskewSlider.value = "0";
    el.deskewVal.textContent = "0.0°";
    canvasCtrl.setDeskewDeg(0);
    try {
      const updated = await api.patchFrame(targetId, { deskew_deg: 0 });
      syncListFrame(updated);
      if (state.activeFrameId === updated.id) {
        state.activeFrame = updated;
      }
    } catch (err) {
      showToast(`Deskew reset failed: ${err.message}`);
    }
  });
  el.selCropAspect.addEventListener("change", async () => {
    const mode = el.selCropAspect.value || "keep";
    canvasCtrl.setAspectMode(mode);
    try {
      await api.saveCropSettings({ aspect_mode: mode });
    } catch {
      // Ignore non-fatal setting save failure
    }
    if (mode !== "keep" && mode !== "free" && state.activeFrame) {
      const targetId = state.activeFrame.id;
      const box = canvasCtrl.fitActiveBoxToAspect(mode);
      if (box) {
        try {
          const updated = await api.patchFrame(targetId, box);
          syncListFrame(updated);
          if (state.activeFrameId === updated.id) {
            state.activeFrame = updated;
          }
        } catch (err) {
          showToast(`Crop update failed: ${err.message}`);
        }
      }
    }
  });
  el.btnResetCrop.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    try {
      const updated = await api.patchFrame(targetId, {
        crop_x: 0, crop_y: 0, crop_w: 1, crop_h: 1, deskew_deg: 0,
      });
      syncListFrame(updated);
      if (state.activeFrameId === updated.id) {
        state.activeFrame = updated;
        canvasCtrl.setCropBoxes(updated.siblings || [], updated.id, 0);
        el.deskewSlider.value = "0";
        el.deskewVal.textContent = "0.0°";
      }
    } catch (err) {
      showToast(`Crop reset failed: ${err.message}`);
    }
  });

  el.btnAddFrameBox.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    try {
      const res = await api.addSourceFrame(state.activeFrame.source_file_id, {
        crop_x: 0.25, crop_y: 0.25, crop_w: 0.4, crop_h: 0.4,
      });
      await openInspector(res.frame.id);
      await refreshRoots();
      showToast("Added virtual frame box");
    } catch (err) {
      showToast(`Add frame failed: ${err.message}`);
    }
  });

  el.btnDeleteFrameBox.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    const deletedId = state.activeFrame.id;
    discardPendingRecipeSave([deletedId]);
    try {
      const res = await api.deleteFrame(deletedId);
      state.selectedIds.delete(deletedId);
      const nextId = res.remaining_frames[0]?.id;
      await refreshFrames();
      await refreshRoots();
      if (nextId) await openInspector(nextId);
      showToast("Deleted frame box");
    } catch (err) {
      showToast(`Delete failed: ${err.message}`);
    }
  });

  el.btnAutoResplit.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    const srcId = state.activeFrame.source_file_id;
    const oldSibIds = (state.activeFrame.siblings || []).map((s) => s.id);
    discardPendingRecipeSave(oldSibIds);
    try {
      const res = await api.autoResplitSource(srcId, true);
      for (const oldId of oldSibIds) state.selectedIds.delete(oldId);
      const firstId = res.frames[0]?.id;
      await refreshFrames();
      await refreshRoots();
      if (firstId) await openInspector(firstId);
      showToast(`Split into ${res.frames.length} frame(s)`);
    } catch (err) {
      showToast(`Auto re-split failed: ${err.message}`);
    }
  });

  // Date panel
  el.dateIsoInput.addEventListener("change", async () => {
    if (!state.activeFrame) return;
    await flushPendingRecipeSave();
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    const val = el.dateIsoInput.value || null;
    try {
      const updated = await api.patchFrame(targetId, { date_iso: val });
      syncListFrame(updated);
      refreshSidebarFilterCounts();
      if (state.activeFrameId === updated.id) {
        state.activeFrame = updated;
        renderInspectorPanel(updated);
      }
    } catch (err) {
      showToast(`Date update failed: ${err.message}`);
    }
  });

  el.btnClearDate.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    await flushPendingRecipeSave();
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    try {
      const updated = await api.patchFrame(targetId, { date_iso: null });
      syncListFrame(updated);
      refreshSidebarFilterCounts();
      if (state.activeFrameId === updated.id) {
        state.activeFrame = updated;
        renderInspectorPanel(updated);
      }
    } catch (err) {
      showToast(`Clear date failed: ${err.message}`);
    }
  });

  el.btnSwapDateFormat.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    await flushPendingRecipeSave();
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    const swapped = computeSwappedDate(state.activeFrame);
    if (!swapped) return;
    try {
      const updated = await api.patchFrame(targetId, {
        date_iso: swapped,
        date_ambiguous: false,
      });
      syncListFrame(updated);
      refreshSidebarFilterCounts();
      if (state.activeFrameId === updated.id) {
        state.activeFrame = updated;
        renderInspectorPanel(updated);
      }
      showToast(`Swapped date to ${swapped}`);
    } catch (err) {
      showToast(`Swap date failed: ${err.message}`);
    }
  });

  el.btnApplyDateFolder.addEventListener("click", async () => {
    if (!state.activeFrame) return;
    await flushPendingRecipeSave();
    if (!state.activeFrame) return;
    const targetId = state.activeFrame.id;
    const dateVal = el.dateIsoInput.value || state.activeFrame.date_iso;
    if (!dateVal) {
      showToast("Set a date first before applying to folder");
      return;
    }
    try {
      const res = await api.batchFrames({
        action: "propagate_date",
        root_id: state.activeFrame.root_id,
        folder: state.activeFrame.folder,
        exact_folder: true,
        date_iso: dateVal,
      });
      showToast(`Applied ${dateVal} to ${res.updated_count} frame(s) in folder`);
      await refreshFrames();
      if (state.activeFrameId === targetId) {
        const updated = await api.fetchFrameDetail(targetId);
        if (state.activeFrameId === updated.id) {
          state.activeFrame = updated;
          syncListFrame(updated);
          renderInspectorPanel(updated);
        }
      }
    } catch (err) {
      showToast(`Folder date update failed: ${err.message}`);
    }
  });

  window.addEventListener("blur", () => {
    canvasCtrl.setPeekBefore(false);
  });

  // Global keyboard shortcuts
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
          dismissWizard();
        } else {
          closeModal(topModalId);
        }
        return;
      }
      if (state.view === "inspector") {
        if (state.cropMode) {
          toggleCropMode(false);
        } else {
          switchView("grid");
        }
      }
      return;
    }

    if (inTextInput || isAnyModalOpen()) return;

    if (e.key === "?" && !e.ctrlKey && !e.metaKey && !e.altKey) {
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
        openInspector(state.activeFrameId);
      }
      return;
    }

    // Inspector shortcuts
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      navigateInspector(-1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      navigateInspector(1);
    } else if (e.key.toLowerCase() === "a") {
      e.preventDefault();
      setActiveStatus("approved", true);
    } else if (e.key.toLowerCase() === "x") {
      e.preventDefault();
      setActiveStatus("rejected", false);
    } else if (e.key.toLowerCase() === "r") {
      e.preventDefault();
      rotateActiveFrame(90);
    } else if (e.key.toLowerCase() === "l") {
      e.preventDefault();
      rotateActiveFrame(-90);
    } else if (e.key.toLowerCase() === "c") {
      e.preventDefault();
      toggleCropMode();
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
  canvasCtrl = new ReviewCanvasController(el.reviewCanvas, {
    onCropCommit: async (box) => {
      if (!state.activeFrame) return;
      const targetId = state.activeFrame.id;
      try {
        const updated = await api.patchFrame(targetId, box);
        syncListFrame(updated);
        if (state.activeFrameId === updated.id) {
          state.activeFrame = updated;
        }
      } catch (err) {
        showToast(`Crop save failed: ${err.message}`);
      }
    },
    onSelectSibling: (siblingId) => {
      openInspector(siblingId);
    },
    onOverlayStatus: (text) => {
      el.canvasOverlayStatus.textContent = text;
      el.canvasOverlayStatus.classList.toggle("hidden", !text);
    },
  });

  el.wizSelModelProfile.innerHTML = el.selAiModelProfile.innerHTML;
  bindEvents();
  const [, , , summaryData] = await Promise.all([
    refreshRoots(),
    refreshFrames(),
    refreshAiStatus(),
    api.fetchSummary().catch(() => null),
  ]);
  const savedAspect = summaryData?.crop_settings?.aspect_mode || "keep";
  el.selCropAspect.value = savedAspect;
  canvasCtrl.setAspectMode(savedAspect);
  if (
    !state.wizardShownThisSession
    && state.aiStatus
    && !state.aiStatus.no_ai
    && state.aiStatus.settings?.mode === "managed"
    && !state.aiStatus.installed?.installed
    && !state.aiStatus.settings?.setup_wizard_completed
  ) {
    state.wizardShownThisSession = true;
    openSetupWizard();
  }
  pollJobs();
}

init();
