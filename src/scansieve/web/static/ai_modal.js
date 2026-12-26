/**
 * AI Runtime Settings modal, Setup Wizard, and Analyze AI trigger controller.
 */

import * as api from "/api.js";
import { formatGiB } from "/ui_utils.js";

export function createAiController({
  el,
  state,
  openModal,
  closeModal,
  openConfirmDialog,
  trackStartedJob,
  showToast,
  pollJobsSoon,
}) {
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
    const dlRunning = jobs.some(
      (j) => j.job_type === "ai_download" && (j.status === "queued" || j.status === "running")
    );
    const vlmRunning = jobs.some(
      (j) => j.job_type === "analyze_vlm" && (j.status === "queued" || j.status === "running")
    );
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

    const extReady =
      st.effective_mode === "external" && Boolean((st.settings?.external_base_url || "").trim());
    const managedReady = st.effective_mode === "managed" && Boolean(st.installed?.installed);
    if (!extReady && !managedReady) {
      el.btnAnalyzeAi.textContent = "Analyze AI (Setup)";
      el.btnAnalyzeAi.classList.add("btn-ai-setup-needed");
      el.btnAnalyzeAi.title =
        "Setup needed: download local AI runtime & model (or set an external endpoint) first.";
      return;
    }

    const unanalyzed = st.unanalyzed_count ?? 0;
    el.btnAnalyzeAi.textContent = unanalyzed > 0 ? `Analyze AI (${unanalyzed})` : "Analyze AI";
    el.btnAnalyzeAi.title =
      unanalyzed > 0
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
      pillEl.textContent =
        onDisk.length > 0
          ? `Binary Ready (On disk: ${onDisk.join(", ")})`
          : "Binary Ready (Model Not Downloaded)";
      if (buttonEl) buttonEl.textContent = "Download Selected Model";
    } else {
      pillEl.className = "status-pill pending";
      pillEl.textContent = "Not Installed";
      if (buttonEl) buttonEl.textContent = "Download Runtime & Model";
    }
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
    syncProfileInstallStatus(
      el.wizInstallStatus,
      el.wizSelModelProfile.value,
      inst,
      el.btnWizDownload
    );
    el.wizError.classList.add("hidden");
    if (warningText) {
      el.wizWarningBanner.textContent = warningText;
      el.wizWarningBanner.classList.remove("hidden");
    } else {
      el.wizWarningBanner.classList.add("hidden");
    }
    openModal("setupWizardModal");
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
      el.aiHardwareSummary.textContent = `${hw.os_name}/${hw.arch} • Recommended: ${hw.recommended_backend}${gpuStr}`;

      if (st.no_ai || st.effective_mode === "disabled") {
        el.aiInstallStatus.className = "status-pill pending";
        el.aiInstallStatus.textContent = "Disabled (--no-ai)";
        el.aiInstallDetails.textContent =
          "AI downloads and analysis are disabled. All non-AI features remain active.";
      } else if (st.effective_mode === "external") {
        el.aiInstallStatus.className = "status-pill approved";
        el.aiInstallStatus.textContent = "External Endpoint";
        el.aiInstallDetails.textContent =
          cfg.external_base_url || "No endpoint URL configured yet.";
      } else if (inst.installed) {
        el.aiInstallStatus.className = "status-pill approved";
        el.aiInstallStatus.textContent = st.server?.running
          ? `Ready (port ${st.server.port})`
          : "Installed";
        const onDisk = (inst.installed_profiles || []).join(", ") || inst.model_profile || "-";
        el.aiInstallDetails.textContent = `Binary: ${inst.binary_path || "-"} (${inst.backend || "auto"})\nModel: ${inst.model_path || "-"}\nInstalled profiles: ${onDisk}`;
      } else {
        syncProfileInstallStatus(el.aiInstallStatus, cfg.model_profile || "default", inst);
        const onDisk =
          Array.isArray(inst.installed_profiles) && inst.installed_profiles.length > 0
            ? ` Installed on disk: ${inst.installed_profiles.join(", ")}.`
            : "";
        el.aiInstallDetails.textContent = `Download managed llama-server + selected VLM into data/runtime/ or toggle External Endpoint.${onDisk}`;
      }

      if (!preserveForm) {
        el.chkAiDisabled.checked = st.effective_mode === "disabled";
        el.chkAiExternalMode.checked = cfg.mode === "external";
        el.selAiBackend.value = cfg.backend || "auto";
        el.selAiModelProfile.value = cfg.model_profile || "default";
        el.inpAiEndpointUrl.value = cfg.external_base_url || "";
        el.inpAiExternalModel.value = cfg.external_model || "";
        el.inpAiExternalApiKey.value = "";
        el.inpAiThreshold.value = String(cfg.confidence_threshold ?? 0.8);
        el.selAiDateFormat.value = cfg.date_format || "auto";
        el.chkAiCornerZoom.checked = cfg.corner_zoom !== false;
      }

      const hasKey = Boolean(cfg.has_external_api_key);
      el.btnAiClearApiKey.classList.toggle("hidden", !hasKey);
      el.aiApiKeyStatus.textContent = hasKey
        ? "A saved API key is stored in local settings (leave field blank to keep it)."
        : "No API key stored.";

      const unanalyzed = st.unanalyzed_count ?? 0;
      el.btnAiRunAnalysis.textContent =
        unanalyzed > 0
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
      : el.chkAiExternalMode.checked
        ? "external"
        : "managed";
    const payload = {
      mode,
      backend: el.selAiBackend.value,
      model_profile: el.selAiModelProfile.value,
      external_base_url: el.inpAiEndpointUrl.value.trim(),
      external_model: el.inpAiExternalModel.value.trim(),
      confidence_threshold: Math.max(0, Math.min(1, parseFloat(el.inpAiThreshold.value) || 0.8)),
      date_format: el.selAiDateFormat.value || "auto",
      corner_zoom: el.chkAiCornerZoom.checked,
    };
    const enteredKey = el.inpAiExternalApiKey.value.trim();
    if (enteredKey) {
      payload.external_api_key = enteredKey;
    }
    return payload;
  }

  async function dismissWizard() {
    closeModal("setupWizardModal");
    try {
      await api.saveAiSettings({ setup_wizard_completed: true });
      await refreshAiStatus();
    } catch {
      // Ignore dismiss persistence errors cleanly
    }
  }

  function bindAiEvents() {
    el.btnAnalyzeAi.addEventListener("click", async () => {
      try {
        if (!state.aiStatus) {
          await refreshAiStatus();
        }
        const st = state.aiStatus || {};
        const cfg = st.settings || {};
        const inst = st.installed || {};

        if (st.no_ai || st.effective_mode === "disabled") {
          showToast(
            "AI analysis is disabled. Enable Local AI or an External Endpoint in Settings / AI."
          );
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
            warningText:
              "Local AI runtime & vision model setup is required before running Analyze AI. Choose a hardware backend and model below to download once into data/runtime/.",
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
            confidence_threshold: cfg.confidence_threshold ?? 0.8,
            corner_zoom: cfg.corner_zoom !== false,
          });
          trackStartedJob(res?.job);
          showToast(
            reanalyze
              ? "Re-running AI analysis on all frames"
              : `AI orientation & date OCR queued for ${unanalyzed} frame(s)`
          );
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
        const res = await api.triggerAiDownload(
          el.selAiBackend.value,
          el.selAiModelProfile.value,
          false
        );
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
  }

  return {
    refreshAiStatus,
    updateAiTopbarButton,
    openSetupWizard,
    dismissWizard,
    bindAiEvents,
  };
}
