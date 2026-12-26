/**
 * Thin REST API client for the ScanSieve loopback backend.
 */

async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { error: text };
    }
  }
  if (!res.ok) {
    const msg = (data && data.error) || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data;
}

export function fetchRoots() {
  return requestJson("/api/roots");
}

export function fetchSummary(params = {}) {
  const qs = new URLSearchParams();
  for (const [key, val] of Object.entries(params)) {
    if (val !== null && val !== undefined && val !== "") {
      qs.set(key, String(val));
    }
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson(`/api/summary${suffix}`);
}

export function fetchFsRoots() {
  return requestJson("/api/fs/roots");
}

export function listDirectory(path = "") {
  const qs = path ? `?path=${encodeURIComponent(path)}` : "";
  return requestJson(`/api/fs/list${qs}`);
}

export function createDirectory(parentPath, name) {
  return requestJson("/api/fs/mkdir", {
    method: "POST",
    body: JSON.stringify({ parent_path: parentPath, name }),
  });
}

export function addRoot(path, label = null, autoAnalyze = true) {
  return requestJson("/api/roots", {
    method: "POST",
    body: JSON.stringify({ path, label, auto_analyze: autoAnalyze }),
  });
}

export function rescanRoot(rootId) {
  return requestJson(`/api/roots/${rootId}/rescan`, { method: "POST", body: "{}" });
}

export function deleteRoot(rootId) {
  return requestJson(`/api/roots/${rootId}`, { method: "DELETE" });
}

export function triggerAnalyzeGeometry(recompute = false, forceSplit = false) {
  return requestJson("/api/jobs/analyze-geometry", {
    method: "POST",
    body: JSON.stringify({ recompute, force_split: forceSplit }),
  });
}

export function fetchJobs(limit = 10) {
  return requestJson(`/api/jobs?limit=${limit}`);
}

export function fetchFrames(params = {}) {
  const qs = new URLSearchParams();
  for (const [key, val] of Object.entries(params)) {
    if (val !== null && val !== undefined && val !== "") {
      qs.set(key, String(val));
    }
  }
  return requestJson(`/api/frames?${qs.toString()}`);
}

export function fetchFrameDetail(frameId) {
  return requestJson(`/api/frames/${frameId}`);
}

export function patchFrame(frameId, payload) {
  return requestJson(`/api/frames/${frameId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function batchFrames(payload) {
  return requestJson("/api/frames/batch", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function addSourceFrame(sourceId, box) {
  return requestJson(`/api/sources/${sourceId}/frames`, {
    method: "POST",
    body: JSON.stringify({ action: "add", ...box }),
  });
}

export function autoResplitSource(sourceId, forceSplit = true) {
  return requestJson(`/api/sources/${sourceId}/frames`, {
    method: "POST",
    body: JSON.stringify({ action: "auto_resplit", force_split: forceSplit }),
  });
}

export function deleteFrame(frameId) {
  return requestJson(`/api/frames/${frameId}`, { method: "DELETE" });
}

export function thumbUrl(frameId, version = "") {
  const v = version ? `?v=${encodeURIComponent(version)}` : "";
  return `/api/frames/${frameId}/thumb${v}`;
}

export function sourcePreviewUrl(sourceId) {
  return `/api/sources/${sourceId}/preview`;
}

export function renderUrl(frameId, mode, previewRecipe = null, extra = {}) {
  const qs = new URLSearchParams({ mode });
  if (previewRecipe) {
    qs.set("preview_recipe", JSON.stringify(previewRecipe));
  }
  for (const [k, v] of Object.entries(extra)) {
    if (v !== null && v !== undefined) {
      qs.set(k, String(v));
    }
  }
  return `/api/frames/${frameId}/render?${qs.toString()}`;
}

export function fetchAiStatus() {
  return requestJson("/api/ai/status");
}

export function saveAiSettings(payload) {
  return requestJson("/api/ai/settings", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function saveCropSettings(payload) {
  return requestJson("/api/crop/settings", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function triggerAiDownload(backend, modelProfile, force = false) {
  return requestJson("/api/ai/download", {
    method: "POST",
    body: JSON.stringify({ backend, model_profile: modelProfile, force }),
  });
}

export function triggerAnalyzeAi(payload = {}) {
  return requestJson("/api/jobs/analyze-ai", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function cancelJob(jobId) {
  return requestJson(`/api/jobs/${jobId}/cancel`, {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export function fetchExportSettings() {
  return requestJson("/api/export/settings");
}

export function saveExportSettings(payload) {
  return requestJson("/api/export/settings", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function previewExport(payload) {
  return requestJson("/api/export/preview", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function startExport(payload) {
  return requestJson("/api/exports", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchExportRuns(limit = 10) {
  return requestJson(`/api/exports?limit=${limit}`);
}

export function fetchExportRunDetail(runId, status = null) {
  const qs = status ? `?status=${encodeURIComponent(status)}` : "";
  return requestJson(`/api/exports/${runId}${qs}`);
}

export function retryExportRun(runId) {
  return requestJson(`/api/exports/${runId}/retry`, {
    method: "POST",
    body: "{}",
  });
}
