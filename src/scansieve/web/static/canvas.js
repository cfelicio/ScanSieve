/**
 * HTML5 Canvas controller supporting:
 * 1. Before / After split-screen comparison with zoom/pan and hold-to-peek
 * 2. Interactive Crop & Multi-Frame box editing on full source previews
 */

const BASE_HANDLE_HIT_PX = 10;
const MIN_BOX_NORM = 0.02;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export class ReviewCanvasController {
  constructor(canvas, { onCropCommit, onSelectSibling, onOverlayStatus }) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onCropCommit = onCropCommit;
    this.onSelectSibling = onSelectSibling;
    this.onOverlayStatus = onOverlayStatus;

    this.mode = "compare"; // 'compare' | 'crop'
    this.splitRatio = 0.5;
    this.peekBefore = false;
    this.zoomMode = "fit"; // 'fit' | 'actual'
    this.zoomScale = 1.0;
    this.panX = 0;
    this.panY = 0;

    this.beforeBitmap = null;
    this.afterBitmap = null;
    this.sourceBitmap = null;

    this.siblings = [];
    this.activeFrameId = null;
    this.activeDeskewDeg = 0;
    this.aspectMode = "keep";

    this._dragState = null;
    this._afterAbort = null;
    this._beforeAbort = null;
    this._sourceAbort = null;

    this._resizeObserver = new ResizeObserver(() => {
      this._resizeCanvas();
      this.draw();
    });
    this._resizeObserver.observe(this.canvas.parentElement);
    this._bindEvents();
    this._resizeCanvas();
  }

  _resizeCanvas() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, parent.clientWidth);
    const h = Math.max(1, parent.clientHeight);
    if (this.canvas.width !== Math.floor(w * dpr) || this.canvas.height !== Math.floor(h * dpr)) {
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
    }
    this.dpr = dpr;
    this.viewW = w;
    this.viewH = h;
  }

  async _fetchBitmap(url, abortKey) {
    if (!this._fetchSeq) {
      this._fetchSeq = {};
    }
    const seq = (this._fetchSeq[abortKey] || 0) + 1;
    this._fetchSeq[abortKey] = seq;
    if (this[abortKey]) {
      this[abortKey].abort();
    }
    const ctrl = new AbortController();
    this[abortKey] = ctrl;
    const res = await fetch(url, { signal: ctrl.signal });
    if (!res.ok) {
      throw new Error(`Image fetch failed (${res.status})`);
    }
    const blob = await res.blob();
    if (ctrl.signal.aborted || this._fetchSeq[abortKey] !== seq) {
      return null;
    }
    const bmp = await createImageBitmap(blob);
    if (ctrl.signal.aborted || this._fetchSeq[abortKey] !== seq) {
      if (bmp && bmp.close) bmp.close();
      return null;
    }
    return bmp;
  }

  async loadCompareImages(beforeUrl, afterUrl) {
    const reqSeq = (this._compareSeq = (this._compareSeq || 0) + 1);
    this._afterSeq = (this._afterSeq || 0) + 1;
    try {
      const [bBmp, aBmp] = await Promise.all([
        this._fetchBitmap(beforeUrl, "_beforeAbort"),
        this._fetchBitmap(afterUrl, "_compareAfterAbort"),
      ]);
      if (reqSeq !== this._compareSeq || !bBmp || !aBmp) {
        if (bBmp && bBmp.close) bBmp.close();
        if (aBmp && aBmp.close) aBmp.close();
        return;
      }
      if (this._afterAbort) {
        this._afterAbort.abort();
        this._afterAbort = null;
      }
      if (this.beforeBitmap && this.beforeBitmap.close) this.beforeBitmap.close();
      if (this.afterBitmap && this.afterBitmap.close) this.afterBitmap.close();
      this.beforeBitmap = bBmp;
      this.afterBitmap = aBmp;
      this.draw();
    } catch (err) {
      if (err.name !== "AbortError") {
        console.warn("Compare image load error:", err);
      }
    }
  }

  async updateAfterImage(afterUrl) {
    const reqSeq = (this._afterSeq = (this._afterSeq || 0) + 1);
    try {
      const aBmp = await this._fetchBitmap(afterUrl, "_afterAbort");
      if (!aBmp || reqSeq !== this._afterSeq) {
        if (aBmp && aBmp.close) aBmp.close();
        return;
      }
      if (this.afterBitmap && this.afterBitmap.close) this.afterBitmap.close();
      this.afterBitmap = aBmp;
      this.draw();
    } catch (err) {
      if (err.name !== "AbortError") {
        console.warn("After image load error:", err);
      }
    }
  }

  async loadSourceImage(url) {
    try {
      const sBmp = await this._fetchBitmap(url, "_sourceAbort");
      if (!sBmp) return;
      if (this.sourceBitmap && this.sourceBitmap.close) this.sourceBitmap.close();
      this.sourceBitmap = sBmp;
      this.draw();
    } catch (err) {
      if (err.name !== "AbortError") {
        console.warn("Source preview load error:", err);
      }
    }
  }

  setMode(mode) {
    this._dragState = null;
    this.mode = mode;
    this.resetZoom();
    this.draw();
  }

  setPeekBefore(active) {
    if (this.peekBefore === active) return;
    this.peekBefore = active;
    if (this.onOverlayStatus) {
      this.onOverlayStatus(active ? "BEFORE (RAW SCAN)" : "");
    }
    this.draw();
  }

  setZoomMode(zoomMode) {
    this.zoomMode = zoomMode;
    this.panX = 0;
    this.panY = 0;
    if (zoomMode === "fit") {
      this.zoomScale = 1.0;
    } else if (this.beforeBitmap || this.afterBitmap) {
      const bmp = this.afterBitmap || this.beforeBitmap;
      const fit = this._computeFitRect(bmp.width, bmp.height);
      this.zoomScale = fit.scale > 0 ? 1.0 / fit.scale : 1.0;
    }
    this.draw();
  }

  resetZoom() {
    this.zoomMode = "fit";
    this.zoomScale = 1.0;
    this.panX = 0;
    this.panY = 0;
  }

  setCropBoxes(siblings, activeFrameId, deskewDeg = 0) {
    this.siblings = siblings.map((s) => ({
      id: s.id,
      frame_index: s.frame_index,
      crop_x: s.crop_x,
      crop_y: s.crop_y,
      crop_w: s.crop_w,
      crop_h: s.crop_h,
    }));
    this.activeFrameId = activeFrameId;
    this.activeDeskewDeg = deskewDeg;
    this.draw();
  }

  setDeskewDeg(deg) {
    this.activeDeskewDeg = deg;
    this.draw();
  }

  setAspectMode(mode) {
    this.aspectMode = mode || "keep";
  }

  _resolveNormRatio(box, mode = this.aspectMode) {
    if (!mode || mode === "free" || !this.sourceBitmap) return null;
    const srcW = Math.max(1, this.sourceBitmap.width);
    const srcH = Math.max(1, this.sourceBitmap.height);
    const srcAspect = srcW / srcH;
    let targetPixelAspect = null;
    if (mode === "keep") {
      if (!box) return null;
      targetPixelAspect = (box.crop_w * srcW) / Math.max(1e-6, box.crop_h * srcH);
    } else if (mode === "source") {
      targetPixelAspect = srcAspect;
    } else if (mode.includes(":")) {
      const [rw, rh] = mode.split(":").map(Number);
      if (rw > 0 && rh > 0) targetPixelAspect = rw / rh;
    }
    if (!targetPixelAspect || !Number.isFinite(targetPixelAspect)) return null;
    return targetPixelAspect / srcAspect;
  }

  fitActiveBoxToAspect(mode) {
    const active = this.siblings.find((b) => b.id === this.activeFrameId);
    if (!active) return null;
    const normRatio = this._resolveNormRatio(active, mode);
    if (!normRatio) return null;
    const cx = active.crop_x + active.crop_w * 0.5;
    const cy = active.crop_y + active.crop_h * 0.5;
    const maxHalfW = Math.max(MIN_BOX_NORM * 0.5, Math.min(cx, 1 - cx));
    const maxHalfH = Math.max(MIN_BOX_NORM * 0.5, Math.min(cy, 1 - cy));
    let w = active.crop_w;
    let h = w / normRatio;
    if (h > active.crop_h) {
      h = active.crop_h;
      w = h * normRatio;
    }
    const maxW = Math.min(maxHalfW * 2, maxHalfH * 2 * normRatio);
    w = clamp(w, Math.min(MIN_BOX_NORM, maxW), maxW);
    h = w / normRatio;
    active.crop_x = clamp(cx - w * 0.5, 0, 1 - w);
    active.crop_y = clamp(cy - h * 0.5, 0, 1 - h);
    active.crop_w = w;
    active.crop_h = h;
    this.draw();
    return {
      crop_x: Number(active.crop_x.toFixed(6)),
      crop_y: Number(active.crop_y.toFixed(6)),
      crop_w: Number(active.crop_w.toFixed(6)),
      crop_h: Number(active.crop_h.toFixed(6)),
    };
  }

  _uiScale() {
    const fs = parseFloat(getComputedStyle(document.documentElement).fontSize) || 13;
    return clamp(fs / 13, 1, 2);
  }

  _computeFitRect(imgW, imgH) {
    const s = this._uiScale();
    const pad = 16 * s;
    const availW = Math.max(10, this.viewW - pad * 2);
    const availH = Math.max(10, this.viewH - pad * 2);
    const fitScale = Math.min(availW / imgW, availH / imgH);
    const scale = this.mode === "compare" ? fitScale * this.zoomScale : fitScale;
    const drawW = imgW * scale;
    const drawH = imgH * scale;
    const cx = this.viewW * 0.5 + (this.mode === "compare" ? this.panX : 0);
    const cy = this.viewH * 0.5 + (this.mode === "compare" ? this.panY : 0);
    return {
      x: cx - drawW * 0.5,
      y: cy - drawH * 0.5,
      w: drawW,
      h: drawH,
      scale,
      fitScale,
    };
  }

  draw() {
    const ctx = this.ctx;
    if (!ctx) return;
    this._resizeCanvas();
    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = "#141414";
    ctx.fillRect(0, 0, this.viewW, this.viewH);

    if (this.mode === "crop") {
      this._drawCropMode(ctx);
    } else {
      this._drawCompareMode(ctx);
    }
    ctx.restore();
  }

  _drawCompareMode(ctx) {
    const s = this._uiScale();
    const bmp = this.afterBitmap || this.beforeBitmap;
    if (!bmp) {
      ctx.fillStyle = "#707070";
      ctx.font = `${Math.round(13 * s)}px system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText("Loading preview...", this.viewW * 0.5, this.viewH * 0.5);
      return;
    }

    const rect = this._computeFitRect(bmp.width, bmp.height);

    if (this.peekBefore && this.beforeBitmap) {
      ctx.drawImage(this.beforeBitmap, rect.x, rect.y, rect.w, rect.h);
      return;
    }

    const splitX = rect.x + rect.w * this.splitRatio;

    // Left: Before
    if (this.beforeBitmap) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(rect.x, rect.y, Math.max(0, splitX - rect.x), rect.h);
      ctx.clip();
      ctx.drawImage(this.beforeBitmap, rect.x, rect.y, rect.w, rect.h);
      ctx.restore();
    }

    // Right: After
    if (this.afterBitmap) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(splitX, rect.y, Math.max(0, rect.x + rect.w - splitX), rect.h);
      ctx.clip();
      ctx.drawImage(this.afterBitmap, rect.x, rect.y, rect.w, rect.h);
      ctx.restore();
    }

    // Divider line & handle
    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = 1.5 * s;
    ctx.beginPath();
    ctx.moveTo(splitX, rect.y);
    ctx.lineTo(splitX, rect.y + rect.h);
    ctx.stroke();

    const handleY = rect.y + rect.h * 0.5;
    ctx.fillStyle = "rgba(24, 24, 24, 0.88)";
    ctx.strokeStyle = "#e6e6e6";
    ctx.lineWidth = 1.5 * s;
    ctx.beginPath();
    ctx.arc(splitX, handleY, 13 * s, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Left/right arrows inside handle
    ctx.fillStyle = "#e6e6e6";
    ctx.font = `${Math.round(11 * s)}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("◀▶", splitX, handleY + 0.5 * s);

    // Subtle BEFORE / AFTER labels
    ctx.font = `600 ${Math.round(10 * s)}px system-ui, sans-serif`;
    ctx.textBaseline = "top";
    if (splitX - rect.x > 64 * s) {
      ctx.fillStyle = "rgba(20, 20, 20, 0.72)";
      ctx.fillRect(rect.x + 8 * s, rect.y + 8 * s, 52 * s, 18 * s);
      ctx.fillStyle = "#d8d8d8";
      ctx.textAlign = "left";
      ctx.fillText("BEFORE", rect.x + 14 * s, rect.y + 12 * s);
    }
    if (rect.x + rect.w - splitX > 64 * s) {
      ctx.fillStyle = "rgba(20, 20, 20, 0.72)";
      ctx.fillRect(rect.x + rect.w - 56 * s, rect.y + 8 * s, 48 * s, 18 * s);
      ctx.fillStyle = "#d8d8d8";
      ctx.textAlign = "right";
      ctx.fillText("AFTER", rect.x + rect.w - 14 * s, rect.y + 12 * s);
    }
  }

  _drawCropMode(ctx) {
    const s = this._uiScale();
    if (!this.sourceBitmap) {
      ctx.fillStyle = "#707070";
      ctx.font = `${Math.round(13 * s)}px system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText("Loading full source preview...", this.viewW * 0.5, this.viewH * 0.5);
      return;
    }

    const rect = this._computeFitRect(this.sourceBitmap.width, this.sourceBitmap.height);
    ctx.drawImage(this.sourceBitmap, rect.x, rect.y, rect.w, rect.h);

    const active = this.siblings.find((b) => b.id === this.activeFrameId);

    // Dim everything outside the active crop box
    if (active) {
      const ax = rect.x + active.crop_x * rect.w;
      const ay = rect.y + active.crop_y * rect.h;
      const aw = active.crop_w * rect.w;
      const ah = active.crop_h * rect.h;

      ctx.fillStyle = "rgba(0, 0, 0, 0.52)";
      ctx.beginPath();
      ctx.rect(rect.x, rect.y, rect.w, rect.h);
      ctx.rect(ax, ay, aw, ah);
      ctx.fill("evenodd");
    }

    // Draw inactive sibling boxes
    for (const box of this.siblings) {
      if (box.id === this.activeFrameId) continue;
      const bx = rect.x + box.crop_x * rect.w;
      const by = rect.y + box.crop_y * rect.h;
      const bw = box.crop_w * rect.w;
      const bh = box.crop_h * rect.h;

      ctx.save();
      ctx.strokeStyle = "rgba(200, 200, 200, 0.65)";
      ctx.lineWidth = 1.5 * s;
      ctx.setLineDash([5 * s, 4 * s]);
      ctx.strokeRect(bx, by, bw, bh);
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(20, 20, 20, 0.8)";
      ctx.fillRect(bx + 4 * s, by + 4 * s, 24 * s, 16 * s);
      ctx.fillStyle = "#cccccc";
      ctx.font = `600 ${Math.round(11 * s)}px system-ui, sans-serif`;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(`#${box.frame_index + 1}`, bx + 8 * s, by + 6 * s);
      ctx.restore();
    }

    // Draw active crop box + tilted deskew grid + 8 handles
    if (active) {
      const ax = rect.x + active.crop_x * rect.w;
      const ay = rect.y + active.crop_y * rect.h;
      const aw = active.crop_w * rect.w;
      const ah = active.crop_h * rect.h;

      // Alignment grid inside active box (rotates gently with deskew_deg for visual leveling)
      ctx.save();
      ctx.beginPath();
      ctx.rect(ax, ay, aw, ah);
      ctx.clip();
      const cx = ax + aw * 0.5;
      const cy = ay + ah * 0.5;
      ctx.translate(cx, cy);
      ctx.rotate((this.activeDeskewDeg * Math.PI) / 180);
      ctx.translate(-cx, -cy);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
      ctx.lineWidth = 1;
      for (let i = 1; i <= 2; i++) {
        const gx = ax + (aw * i) / 3;
        const gy = ay + (ah * i) / 3;
        ctx.beginPath();
        ctx.moveTo(gx, ay - 20);
        ctx.lineTo(gx, ay + ah + 20);
        ctx.moveTo(ax - 20, gy);
        ctx.lineTo(ax + aw + 20, gy);
        ctx.stroke();
      }
      ctx.restore();

      ctx.strokeStyle = "#f2f2f2";
      ctx.lineWidth = 2 * s;
      ctx.strokeRect(ax, ay, aw, ah);

      // 8 handles
      const handles = this._getHandlePoints(ax, ay, aw, ah);
      const hs = 9 * s;
      ctx.fillStyle = "#f2f2f2";
      ctx.strokeStyle = "#141414";
      ctx.lineWidth = 1;
      for (const h of handles) {
        ctx.fillRect(h.x - hs * 0.5, h.y - hs * 0.5, hs, hs);
        ctx.strokeRect(h.x - hs * 0.5, h.y - hs * 0.5, hs, hs);
      }
    }
  }

  _getHandlePoints(ax, ay, aw, ah) {
    const mx = ax + aw * 0.5;
    const my = ay + ah * 0.5;
    return [
      { id: "nw", x: ax, y: ay, cursor: "nwse-resize" },
      { id: "n", x: mx, y: ay, cursor: "ns-resize" },
      { id: "ne", x: ax + aw, y: ay, cursor: "nesw-resize" },
      { id: "e", x: ax + aw, y: my, cursor: "ew-resize" },
      { id: "se", x: ax + aw, y: ay + ah, cursor: "nwse-resize" },
      { id: "s", x: mx, y: ay + ah, cursor: "ns-resize" },
      { id: "sw", x: ax, y: ay + ah, cursor: "nesw-resize" },
      { id: "w", x: ax, y: my, cursor: "ew-resize" },
    ];
  }

  _canvasPoint(evt) {
    const bounds = this.canvas.getBoundingClientRect();
    return {
      x: evt.clientX - bounds.left,
      y: evt.clientY - bounds.top,
    };
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      const pt = this._canvasPoint(e);
      if (this.mode === "compare") {
        const bmp = this.afterBitmap || this.beforeBitmap;
        if (!bmp) return;
        const rect = this._computeFitRect(bmp.width, bmp.height);
        const splitX = rect.x + rect.w * this.splitRatio;
        const s = this._uiScale();
        const inVert = pt.y >= rect.y && pt.y <= rect.y + rect.h;
        if (!this.peekBefore && inVert && Math.abs(pt.x - splitX) <= 16 * s) {
          this._dragState = { type: "divider", rect };
          this.canvas.setPointerCapture(e.pointerId);
          return;
        }
        if (this.zoomScale > 1.02 || this.zoomMode === "actual") {
          this._dragState = {
            type: "pan",
            startX: pt.x,
            startY: pt.y,
            origPanX: this.panX,
            origPanY: this.panY,
          };
          this.canvas.setPointerCapture(e.pointerId);
        }
        return;
      }

      if (this.mode === "crop" && this.sourceBitmap) {
        const rect = this._computeFitRect(this.sourceBitmap.width, this.sourceBitmap.height);
        const active = this.siblings.find((b) => b.id === this.activeFrameId);
        if (active) {
          const ax = rect.x + active.crop_x * rect.w;
          const ay = rect.y + active.crop_y * rect.h;
          const aw = active.crop_w * rect.w;
          const ah = active.crop_h * rect.h;
          const handles = this._getHandlePoints(ax, ay, aw, ah);
          const hitRadius = BASE_HANDLE_HIT_PX * this._uiScale();
          const hit = handles.find(
            (h) => Math.abs(pt.x - h.x) <= hitRadius && Math.abs(pt.y - h.y) <= hitRadius
          );
          if (hit) {
            this._dragState = {
              type: "resize",
              handle: hit.id,
              rect,
              startPt: pt,
              origBox: { ...active },
              normRatio: this._resolveNormRatio(active, this.aspectMode),
            };
            this.canvas.setPointerCapture(e.pointerId);
            return;
          }
          if (pt.x >= ax && pt.x <= ax + aw && pt.y >= ay && pt.y <= ay + ah) {
            this._dragState = {
              type: "move",
              rect,
              startPt: pt,
              origBox: { ...active },
            };
            this.canvas.setPointerCapture(e.pointerId);
            return;
          }
        }

        // Check if user clicked an inactive sibling box to select it
        for (const box of this.siblings) {
          if (box.id === this.activeFrameId) continue;
          const bx = rect.x + box.crop_x * rect.w;
          const by = rect.y + box.crop_y * rect.h;
          const bw = box.crop_w * rect.w;
          const bh = box.crop_h * rect.h;
          if (pt.x >= bx && pt.x <= bx + bw && pt.y >= by && pt.y <= by + bh) {
            if (this.onSelectSibling) {
              this.onSelectSibling(box.id);
            }
            return;
          }
        }
      }
    });

    this.canvas.addEventListener("pointermove", (e) => {
      const pt = this._canvasPoint(e);
      if (!this._dragState) {
        this._updateHoverCursor(pt);
        return;
      }

      if (this._dragState.type === "divider") {
        const { rect } = this._dragState;
        this.splitRatio = clamp((pt.x - rect.x) / Math.max(1, rect.w), 0.02, 0.98);
        this.draw();
        return;
      }

      if (this._dragState.type === "pan") {
        this.panX = this._dragState.origPanX + (pt.x - this._dragState.startX);
        this.panY = this._dragState.origPanY + (pt.y - this._dragState.startY);
        this.draw();
        return;
      }

      if (this._dragState.type === "move" || this._dragState.type === "resize") {
        const active = this.siblings.find((b) => b.id === this.activeFrameId);
        if (!active) return;
        const { rect, startPt, origBox } = this._dragState;
        const dx = (pt.x - startPt.x) / Math.max(1, rect.w);
        const dy = (pt.y - startPt.y) / Math.max(1, rect.h);

        if (this._dragState.type === "move") {
          active.crop_x = clamp(origBox.crop_x + dx, 0, 1 - origBox.crop_w);
          active.crop_y = clamp(origBox.crop_y + dy, 0, 1 - origBox.crop_h);
        } else {
          let x0 = origBox.crop_x;
          let y0 = origBox.crop_y;
          let x1 = origBox.crop_x + origBox.crop_w;
          let y1 = origBox.crop_y + origBox.crop_h;
          const h = this._dragState.handle;
          const ratio = this._dragState.normRatio;
          if (!ratio) {
            if (h.includes("w")) x0 = clamp(x0 + dx, 0, x1 - MIN_BOX_NORM);
            if (h.includes("e")) x1 = clamp(x1 + dx, x0 + MIN_BOX_NORM, 1);
            if (h.includes("n")) y0 = clamp(y0 + dy, 0, y1 - MIN_BOX_NORM);
            if (h.includes("s")) y1 = clamp(y1 + dy, y0 + MIN_BOX_NORM, 1);
          } else if (h.length === 2) {
            const ax = h.includes("e") ? x0 : x1;
            const ay = h.includes("s") ? y0 : y1;
            const rawW = h.includes("e") ? Math.max(MIN_BOX_NORM, x1 + dx - x0) : Math.max(MIN_BOX_NORM, x1 - (x0 + dx));
            const rawH = h.includes("s") ? Math.max(MIN_BOX_NORM, y1 + dy - y0) : Math.max(MIN_BOX_NORM, y1 - (y0 + dy));
            const maxW = h.includes("e") ? 1 - ax : ax;
            const maxH = h.includes("s") ? 1 - ay : ay;
            const maxAllowedW = Math.min(maxW, maxH * ratio);
            const minAllowedW = Math.max(MIN_BOX_NORM, MIN_BOX_NORM * ratio);
            const candW = Math.abs(dx) >= Math.abs(dy) * ratio ? rawW : rawH * ratio;
            const newW = clamp(candW, Math.min(minAllowedW, maxAllowedW), maxAllowedW);
            const newH = newW / ratio;
            x0 = h.includes("e") ? ax : ax - newW;
            x1 = x0 + newW;
            y0 = h.includes("s") ? ay : ay - newH;
            y1 = y0 + newH;
          } else if (h === "e" || h === "w") {
            const ax = h === "e" ? x0 : x1;
            const cy = (y0 + y1) * 0.5;
            const rawW = h === "e" ? Math.max(MIN_BOX_NORM, x1 + dx - x0) : Math.max(MIN_BOX_NORM, x1 - (x0 + dx));
            const maxW = Math.min(h === "e" ? 1 - ax : ax, 2 * Math.min(cy, 1 - cy) * ratio);
            const minAllowedW = Math.max(MIN_BOX_NORM, MIN_BOX_NORM * ratio);
            const newW = clamp(rawW, Math.min(minAllowedW, maxW), maxW);
            const newH = newW / ratio;
            x0 = h === "e" ? ax : ax - newW;
            x1 = x0 + newW;
            y0 = cy - newH * 0.5;
            y1 = cy + newH * 0.5;
          } else {
            const ay = h === "s" ? y0 : y1;
            const cx = (x0 + x1) * 0.5;
            const rawH = h === "s" ? Math.max(MIN_BOX_NORM, y1 + dy - y0) : Math.max(MIN_BOX_NORM, y1 - (y0 + dy));
            const maxH = Math.min(h === "s" ? 1 - ay : ay, (2 * Math.min(cx, 1 - cx)) / ratio);
            const minAllowedH = Math.max(MIN_BOX_NORM, MIN_BOX_NORM / ratio);
            const newH = clamp(rawH, Math.min(minAllowedH, maxH), maxH);
            const newW = newH * ratio;
            y0 = h === "s" ? ay : ay - newH;
            y1 = y0 + newH;
            x0 = cx - newW * 0.5;
            x1 = cx + newW * 0.5;
          }
          active.crop_x = x0;
          active.crop_y = y0;
          active.crop_w = x1 - x0;
          active.crop_h = y1 - y0;
        }
        this._dragState.changed = true;
        this.draw();
      }
    });

    const finishDrag = (e) => {
      if (!this._dragState) return;
      const state = this._dragState;
      this._dragState = null;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
      if ((state.type === "move" || state.type === "resize") && state.changed) {
        const active = this.siblings.find((b) => b.id === this.activeFrameId);
        if (active && this.onCropCommit) {
          this.onCropCommit({
            crop_x: Number(active.crop_x.toFixed(6)),
            crop_y: Number(active.crop_y.toFixed(6)),
            crop_w: Number(active.crop_w.toFixed(6)),
            crop_h: Number(active.crop_h.toFixed(6)),
          });
        }
      }
    };

    this.canvas.addEventListener("pointerup", finishDrag);
    this.canvas.addEventListener("pointercancel", finishDrag);

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (this.mode !== "compare") return;
        e.preventDefault();
        const pt = this._canvasPoint(e);
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        const prevScale = this.zoomScale;
        const nextScale = clamp(prevScale * factor, 0.5, 6.0);
        if (Math.abs(nextScale - 1.0) < 0.05) {
          this.zoomScale = 1.0;
          this.zoomMode = "fit";
          this.panX = 0;
          this.panY = 0;
        } else {
          const ratio = nextScale / prevScale;
          const dx = pt.x - (this.viewW * 0.5 + this.panX);
          const dy = pt.y - (this.viewH * 0.5 + this.panY);
          this.panX -= dx * (ratio - 1);
          this.panY -= dy * (ratio - 1);
          this.zoomScale = nextScale;
          this.zoomMode = "custom";
        }
        this.draw();
      },
      { passive: false }
    );
  }

  _updateHoverCursor(pt) {
    if (this.mode === "compare") {
      const bmp = this.afterBitmap || this.beforeBitmap;
      if (!bmp) {
        this.canvas.style.cursor = "default";
        return;
      }
      const rect = this._computeFitRect(bmp.width, bmp.height);
      const splitX = rect.x + rect.w * this.splitRatio;
      const s = this._uiScale();
      const inVert = pt.y >= rect.y && pt.y <= rect.y + rect.h;
      if (!this.peekBefore && inVert && Math.abs(pt.x - splitX) <= 16 * s) {
        this.canvas.style.cursor = "ew-resize";
      } else if (this.zoomScale > 1.02 || this.zoomMode === "actual") {
        this.canvas.style.cursor = "grab";
      } else {
        this.canvas.style.cursor = "default";
      }
      return;
    }

    if (this.mode === "crop" && this.sourceBitmap) {
      const rect = this._computeFitRect(this.sourceBitmap.width, this.sourceBitmap.height);
      const active = this.siblings.find((b) => b.id === this.activeFrameId);
      if (active) {
        const ax = rect.x + active.crop_x * rect.w;
        const ay = rect.y + active.crop_y * rect.h;
        const aw = active.crop_w * rect.w;
        const ah = active.crop_h * rect.h;
        const handles = this._getHandlePoints(ax, ay, aw, ah);
        const hitRadius = BASE_HANDLE_HIT_PX * this._uiScale();
        const hit = handles.find(
          (h) => Math.abs(pt.x - h.x) <= hitRadius && Math.abs(pt.y - h.y) <= hitRadius
        );
        if (hit) {
          this.canvas.style.cursor = hit.cursor;
          return;
        }
        if (pt.x >= ax && pt.x <= ax + aw && pt.y >= ay && pt.y <= ay + ah) {
          this.canvas.style.cursor = "move";
          return;
        }
      }
      this.canvas.style.cursor = "crosshair";
    }
  }
}
