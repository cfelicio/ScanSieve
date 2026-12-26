/**
 * Single-frame Inspector controller: tone sliders, debounced saves, rotation,
 * crop/multi-frame editing, date tools, and cross-page navigation.
 */

import * as api from "/api.js";
import { DEFAULT_RECIPE, debounce, escapeHtml } from "/ui_utils.js";

function isValidCalendarDate(y, m, d) {
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
}

export function computeSwappedDate(frame) {
  if (!frame.date_iso) return null;
  const parts = frame.date_iso.split("-").map(Number);
  if (parts.length !== 3) return null;
  const [y, m, d] = parts;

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

  if (d >= 1 && d <= 12 && m !== d && isValidCalendarDate(y, d, m)) {
    return `${y}-${String(d).padStart(2, "0")}-${String(m).padStart(2, "0")}`;
  }
  return null;
}

export function createInspectorController({
  el,
  state,
  getCanvasCtrl,
  showToast,
  refreshFrames,
  refreshRoots,
  refreshSidebarFilterCounts,
  updateBatchBar,
  switchView,
}) {
  let openInspectorSeq = 0;
  let pendingRecipeSave = null;
  let isPagingInspector = false;
  const recipeSaveSeqByFrame = new Map();

  function syncListFrame(updated) {
    const idx = state.frames.findIndex((f) => f.id === updated.id);
    if (idx >= 0) {
      state.frames[idx] = { ...state.frames[idx], ...updated };
    }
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
    getCanvasCtrl().updateAfterImage(
      api.renderUrl(state.activeFrame.id, "after", recipe, { is_bw: isBw })
    );
  }, 90);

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

  function cancelPendingInspectorOpen() {
    openInspectorSeq += 1;
  }

  function renderInspectorPanel(frame) {
    const idx = state.frames.findIndex((f) => f.id === frame.id);
    const globalIdx = idx >= 0 ? (state.page - 1) * state.perPage + idx + 1 : -1;
    const globalTotal = state.total || state.frames.length;
    el.inspectorCounter.textContent =
      globalIdx > 0 ? `${globalIdx} / ${globalTotal}` : `#${frame.id}`;
    el.btnPrevFrame.disabled = idx < 0 || (idx <= 0 && state.page <= 1);
    el.btnNextFrame.disabled =
      idx < 0 || (idx >= state.frames.length - 1 && state.page >= state.totalPages);

    el.inspectorFilename.textContent = frame.rel_path;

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

    el.statusBadge.className = `status-pill ${frame.status}`;
    el.statusBadge.textContent = frame.status;
    el.btnClearReview.classList.toggle("hidden", !frame.needs_review);
    const reasons = frame.review_reasons || [];
    el.reviewReasons.classList.toggle("hidden", reasons.length === 0);
    el.reviewReasons.innerHTML = reasons
      .map((r) => `<span class="reason-tag">${escapeHtml(r)}</span>`)
      .join("");

    el.rotationReadout.textContent = `${frame.rotation_deg}°`;
    el.deskewSlider.value = String(frame.deskew_deg || 0);
    el.deskewVal.textContent = `${Number(frame.deskew_deg || 0).toFixed(1)}°`;
    el.btnDeleteFrameBox.disabled = siblings.length <= 1;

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

    el.dateSourcePill.textContent = frame.date_source || "none";
    if (frame.date_raw_text) {
      el.rawDateBox.classList.remove("hidden");
      el.rawDateText.textContent = frame.date_raw_text;
    } else {
      el.rawDateBox.classList.add("hidden");
    }
    el.dateIsoInput.value = frame.date_iso || "";
    el.btnSwapDateFormat.classList.toggle("hidden", computeSwappedDate(frame) === null);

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

      const canvasCtrl = getCanvasCtrl();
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

  async function rotateActiveFrame(deltaDeg) {
    if (!state.activeFrame) return;
    await flushPendingRecipeSave();
    if (!state.activeFrame) return;
    const targetFrameId = state.activeFrame.id;
    const nextRot = (((state.activeFrame.rotation_deg + deltaDeg) % 360) + 360) % 360;
    try {
      const updated = await api.patchFrame(targetFrameId, { rotation_deg: nextRot });
      syncListFrame(updated);
      if (state.activeFrameId !== updated.id) return;
      state.activeFrame = updated;
      el.rotationReadout.textContent = `${updated.rotation_deg}°`;
      if (!state.cropMode) {
        const recipe = readRecipeFromUI();
        await getCanvasCtrl().loadCompareImages(
          api.renderUrl(updated.id, "before"),
          api.renderUrl(updated.id, "after", recipe, { is_bw: updated.is_bw ? "1" : "0" })
        );
      }
    } catch (err) {
      showToast(`Rotate failed: ${err.message}`);
    }
  }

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

  async function toggleCropMode(forceState = null) {
    if (!state.activeFrame) return;
    state.cropMode = forceState === null ? !state.cropMode : Boolean(forceState);
    el.btnToggleCropMode.classList.toggle("active", state.cropMode);
    el.cropToolbar.classList.toggle("hidden", !state.cropMode);
    el.btnZoomFit.disabled = state.cropMode;
    el.btnZoom100.disabled = state.cropMode;
    el.btnPeekBefore.disabled = state.cropMode;

    const canvasCtrl = getCanvasCtrl();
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
        api.renderUrl(state.activeFrame.id, "after", recipe, {
          is_bw: el.chkIsBw.checked ? "1" : "0",
        })
      );
    }
  }

  function bindInspectorEvents() {
    el.btnBackToGrid.addEventListener("click", () => switchView("grid"));
    el.btnPrevFrame.addEventListener("click", () => navigateInspector(-1));
    el.btnNextFrame.addEventListener("click", () => navigateInspector(1));
    el.btnToggleCropMode.addEventListener("click", () => toggleCropMode());

    el.btnZoomFit.addEventListener("click", () => {
      el.btnZoomFit.classList.add("active");
      el.btnZoom100.classList.remove("active");
      getCanvasCtrl().setZoomMode("fit");
    });
    el.btnZoom100.addEventListener("click", () => {
      el.btnZoom100.classList.add("active");
      el.btnZoomFit.classList.remove("active");
      getCanvasCtrl().setZoomMode("actual");
    });

    el.btnPeekBefore.addEventListener("pointerdown", () => getCanvasCtrl().setPeekBefore(true));
    el.btnPeekBefore.addEventListener("pointerup", () => getCanvasCtrl().setPeekBefore(false));
    el.btnPeekBefore.addEventListener("pointerleave", () => getCanvasCtrl().setPeekBefore(false));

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

    const toneInputs = [
      el.chkInvertNeg,
      el.chkAutoLevels,
      el.chkAutoWb,
      el.chkIsBw,
      el.sldClipLow,
      el.sldClipHigh,
      el.sldWbStrength,
      el.sldExposure,
      el.sldContrast,
      el.sldWarmth,
      el.sldTint,
      el.sldSaturation,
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

    el.deskewSlider.addEventListener("input", () => {
      const deg = parseFloat(el.deskewSlider.value);
      el.deskewVal.textContent = `${deg.toFixed(1)}°`;
      getCanvasCtrl().setDeskewDeg(deg);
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
      getCanvasCtrl().setDeskewDeg(0);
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
      const canvasCtrl = getCanvasCtrl();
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
          crop_x: 0,
          crop_y: 0,
          crop_w: 1,
          crop_h: 1,
          deskew_deg: 0,
        });
        syncListFrame(updated);
        if (state.activeFrameId === updated.id) {
          state.activeFrame = updated;
          getCanvasCtrl().setCropBoxes(updated.siblings || [], updated.id, 0);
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
          crop_x: 0.25,
          crop_y: 0.25,
          crop_w: 0.4,
          crop_h: 0.4,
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
  }

  return {
    openInspector,
    renderInspectorPanel,
    toggleCropMode,
    navigateInspector,
    rotateActiveFrame,
    setActiveStatus,
    flushPendingRecipeSave,
    discardPendingRecipeSave,
    cancelPendingInspectorOpen,
    syncListFrame,
    bindInspectorEvents,
  };
}
