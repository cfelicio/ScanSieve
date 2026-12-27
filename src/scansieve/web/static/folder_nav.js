/**
 * Local filesystem folder navigator shared by Add Scan Folder and Export Destination modals.
 */

import * as api from "/api.js";
import { escapeHtml } from "/ui_utils.js";

export function buildBreadcrumbs(rawPath) {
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

export function createFolderNavigator({
  pathInput,
  rootsEl,
  upBtn,
  breadcrumbsEl,
  dirListEl,
  hintEl = null,
}) {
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

export function bindFolderModals({
  el,
  state,
  openModal,
  closeModal,
  trackStartedJob,
  showToast,
  refreshRoots,
  pollJobsSoon,
}) {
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
      const typed = el.rootPathInput.value.trim();
      if (typed && typed !== addRootNav.getCurrentPath()) {
        e.preventDefault();
        addRootNav.navigate(typed);
      }
    }
  });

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
      if (!el.fbNewFolderRow.classList.contains("hidden")) {
        e.preventDefault();
        e.stopPropagation();
        el.fbNewFolderRow.classList.add("hidden");
        el.fbNewFolderInput.blur();
      }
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
}
