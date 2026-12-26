/**
 * Shared UI helpers, toast notifications, and modal stack management.
 */

export const DEFAULT_RECIPE = {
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

export function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function debounce(fn, delayMs) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delayMs);
  };
}

export function formatGiB(bytes) {
  return `${(Number(bytes || 0) / (1024 ** 3)).toFixed(1)} GiB`;
}

export function createToast(toastEl) {
  let toastTimer = null;
  return function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 3600);
  };
}

export function createModalStack({ onConfirmClose } = {}) {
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
    if (id === "confirmModal" && onConfirmClose) {
      onConfirmClose();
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

  return {
    openModal,
    closeModal,
    getTopmostOpenModalId,
    isAnyModalOpen,
  };
}
