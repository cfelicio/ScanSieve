"""Deterministic single-frame border cropping, deskew, and multi-frame flatbed splitter."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_INSET_PCT = 0.013
DEFAULT_MAX_DESKEW_DEG = 5.0
DARK_FRAME_MAX_TRIM = 0.16
LOW_CROP_CONFIDENCE_REASON = "low_crop_confidence"
AMBIGUOUS_SKEW_REASON = "ambiguous_skew"


@dataclass(frozen=True, slots=True)
class FrameGeometry:
    """Normalized geometry and review flags for one virtual frame."""

    frame_index: int = 0
    crop_x: float = 0.0
    crop_y: float = 0.0
    crop_w: float = 1.0
    crop_h: float = 1.0
    deskew_deg: float = 0.0
    crop_confidence: float = 1.0
    rotation_deg: int = 0
    needs_review: bool = False
    review_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GeometryAnalysisResult:
    """Geometry result for a source scan (1 frame or N split virtual frames)."""

    is_multiframe: bool
    frames: list[FrameGeometry]


def _to_float32_rgb(img: np.ndarray) -> np.ndarray:
    """Convert uint16, uint8, or float image to contiguous float32 [0.0, 1.0] RGB."""
    if img.ndim == 2:
        rgb = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] >= 3:
        rgb = img[..., :3]
    elif img.ndim == 3 and img.shape[2] == 1:
        ch = img[..., 0]
        rgb = np.stack([ch, ch, ch], axis=-1)
    else:
        raise ValueError(f"Unsupported image shape for geometry analysis: {img.shape}")

    if rgb.dtype == np.uint16:
        return rgb.astype(np.float32) / 65535.0
    if rgb.dtype == np.uint8:
        return rgb.astype(np.float32) / 255.0
    return np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)


def _downscale_working_copy(
    rgb_f32: np.ndarray, max_edge: int = 800
) -> tuple[np.ndarray, float]:
    """Downscale float32 RGB image so its longest edge is <= max_edge."""
    h, w = rgb_f32.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return rgb_f32, 1.0
    scale = max_edge / float(long_edge)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    small = cv2.resize(rgb_f32, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return small, scale


def _luminance(rgb_f32: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb_f32[..., 0] + 0.7152 * rgb_f32[..., 1] + 0.0722 * rgb_f32[..., 2]
    )


def _local_gradient_map(lum: np.ndarray) -> np.ndarray:
    """Fast local spatial gradient magnitude on float32 luminance."""
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    return np.hypot(gx, gy)


def _is_border_line(
    line_lum: np.ndarray,
    line_grad: np.ndarray,
    edge_ref_lum: float,
    edge_is_uniform: bool,
) -> bool:
    """Determine if a single row or column looks like a dark/white/uniform scanner border."""
    med = float(np.median(line_lum))
    p10 = float(np.percentile(line_lum, 10))
    p90 = float(np.percentile(line_lum, 90))
    spread = p90 - p10
    grad_mean = float(np.mean(line_grad))
    grad_p90 = float(np.percentile(line_grad, 90))

    # Very dark rebate / holder edge (require tight uniformity & consistency with outer edge
    # so dense dark sky in uninverted negatives or low-key subjects are not eaten away).
    if (
        p90 < 0.11
        and med < 0.065
        and spread < 0.045
        and grad_mean < 0.015
        and grad_p90 < 0.035
        and abs(med - edge_ref_lum) < 0.045
    ):
        return True
    # Very bright white scanner border
    if (
        p10 > 0.89
        and med > 0.92
        and spread < 0.045
        and grad_mean < 0.015
        and grad_p90 < 0.035
        and abs(med - edge_ref_lum) < 0.045
    ):
        return True
    # General uniform rebate (e.g. orange film base margin or mid-gray scanner mask)
    # matching the outermost edge strip closely with near-zero internal texture.
    if (
        edge_is_uniform
        and abs(med - edge_ref_lum) < 0.055
        and spread < 0.045
        and grad_mean < 0.015
        and grad_p90 < 0.035
    ):
        return True
    return False


def _detect_edge_border_indices(
    lum: np.ndarray,
    grad: np.ndarray,
) -> tuple[int, int, int, int, tuple[bool, bool, bool, bool]]:
    """Scan inward from all 4 edges to find raw pixel border bounds (x0, y0, x1, y1)."""
    h, w = lum.shape
    max_x_scan = max(1, int(w * 0.45))
    max_y_scan = max(1, int(h * 0.45))

    def _edge_ref(patch: np.ndarray) -> tuple[float, bool]:
        med = float(np.median(patch))
        spread = float(np.percentile(patch, 90) - np.percentile(patch, 10))
        return med, spread < 0.05

    strip_w = max(1, min(2, w // 200))
    strip_h = max(1, min(2, h // 200))

    left_ref, left_uni = _edge_ref(lum[:, :strip_w])
    right_ref, right_uni = _edge_ref(lum[:, w - strip_w :])
    top_ref, top_uni = _edge_ref(lum[:strip_h, :])
    bot_ref, bot_uni = _edge_ref(lum[h - strip_h :, :])

    def _scan_inward(
        max_scan: int, get_line: Callable, ref: float, uni: bool
    ) -> tuple[int, bool]:
        border_px = 0
        # Allow a tiny 1-px dust glitch inside a border if followed by >= 2 border lines
        consec_non_border = 0
        for idx in range(max_scan):
            l_lum, l_grad = get_line(idx)
            if _is_border_line(l_lum, l_grad, ref, uni):
                border_px = idx + 1
                consec_non_border = 0
            else:
                consec_non_border += 1
                if consec_non_border >= 2:
                    break
        if border_px < 1:
            return 0, False

        # Skip any narrow (1-3 px) bright scanner-lip bevel halo immediately inside a dark holder border,
        # or narrow dark bevel line immediately inside a white scanner border.
        if ref < 0.08 or ref > 0.90:
            inner_start = border_px + 3
            inner_end = min(max_scan, inner_start + 6)
            if inner_end > inner_start:
                inner_med = float(
                    np.median(
                        [
                            np.median(get_line(j)[0])
                            for j in range(inner_start, inner_end)
                        ]
                    )
                )
                lip_end = border_px
                for j in range(border_px, min(max_scan, border_px + 3)):
                    j_med = float(np.median(get_line(j)[0]))
                    is_dark_halo = ref < 0.08 and j_med > max(0.22, inner_med + 0.12)
                    is_white_halo = ref > 0.90 and j_med < min(0.75, inner_med - 0.12)
                    if is_dark_halo or is_white_halo:
                        lip_end = j + 1
                    else:
                        break
                border_px = lip_end

        return border_px, True

    left_px, has_left = _scan_inward(
        max_x_scan, lambda i: (lum[:, i], grad[:, i]), left_ref, left_uni
    )
    right_px, has_right = _scan_inward(
        max_x_scan,
        lambda i: (lum[:, w - 1 - i], grad[:, w - 1 - i]),
        right_ref,
        right_uni,
    )
    top_px, has_top = _scan_inward(
        max_y_scan, lambda i: (lum[i, :], grad[i, :]), top_ref, top_uni
    )
    bot_px, has_bot = _scan_inward(
        max_y_scan, lambda i: (lum[h - 1 - i, :], grad[h - 1 - i, :]), bot_ref, bot_uni
    )

    x0 = left_px
    x1 = w - right_px
    y0 = top_px
    y1 = h - bot_px

    if x1 <= x0 + 4:
        x0, x1 = 0, w
        has_left = has_right = False
    if y1 <= y0 + 4:
        y0, y1 = 0, h
        has_top = has_bot = False

    return x0, y0, x1, y1, (has_left, has_top, has_right, has_bot)


def _foreground_mask_for_deskew(rgb_f32: np.ndarray) -> np.ndarray | None:
    """Build a binary mask of the inner frame against outer uniform dark/white borders."""
    h, w = rgb_f32.shape[:2]
    lum = _luminance(rgb_f32)
    grad = _local_gradient_map(lum)

    # Sample outer 2% rim to identify border luminance/color
    rim_x = max(2, int(w * 0.02))
    rim_y = max(2, int(h * 0.02))
    rim_pixels = np.concatenate(
        [
            rgb_f32[:rim_y, :, :].reshape(-1, 3),
            rgb_f32[-rim_y:, :, :].reshape(-1, 3),
            rgb_f32[:, :rim_x, :].reshape(-1, 3),
            rgb_f32[:, -rim_x:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    rim_lum = _luminance(rim_pixels)
    rim_spread = float(np.percentile(rim_lum, 85) - np.percentile(rim_lum, 15))
    if rim_spread > 0.14:
        # Outer rim is already heterogeneous scene content -> no clear frame border for deskew
        return None

    bg_color = np.median(rim_pixels, axis=0)
    color_dist = np.linalg.norm(rgb_f32 - bg_color, axis=-1)
    fg = ((color_dist > 0.08) | (grad > 0.025)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

    fg_frac = float(np.mean(fg > 0))
    if fg_frac < 0.25 or fg_frac > 0.992:
        return None
    return fg


def _estimate_deskew_deg(
    rgb_f32: np.ndarray,
    center_xy: tuple[float, float],
    max_deskew_deg: float,
) -> float:
    """Estimate fine deskew angle (degrees) via projection-gradient maximization."""
    if max_deskew_deg <= 0.0:
        return 0.0

    small, scale = _downscale_working_copy(rgb_f32, max_edge=320)
    fg = _foreground_mask_for_deskew(small)
    if fg is None:
        return 0.0

    h, w = fg.shape
    cx = center_xy[0] * w
    cy = center_xy[1] * h

    def _score_angle(angle: float) -> float:
        if abs(angle) < 1e-6:
            warped = fg
        else:
            mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            warped = cv2.warpAffine(
                fg,
                mat,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        col_prof = warped.astype(np.float32).sum(axis=0) / 255.0
        row_prof = warped.astype(np.float32).sum(axis=1) / 255.0
        dx = np.diff(col_prof)
        dy = np.diff(row_prof)
        return float(np.sum(dx * dx) + np.sum(dy * dy))

    zero_score = _score_angle(0.0)
    if zero_score <= 0.0:
        return 0.0

    coarse_angles = np.linspace(-max_deskew_deg, max_deskew_deg, 41)
    best_angle = 0.0
    best_score = zero_score
    for ang in coarse_angles:
        sc = _score_angle(float(ang))
        if sc > best_score:
            best_score = sc
            best_angle = float(ang)

    # Fine refinement around best coarse angle
    lo = max(-max_deskew_deg, best_angle - 0.5)
    hi = min(max_deskew_deg, best_angle + 0.5)
    for ang in np.linspace(lo, hi, 21):
        sc = _score_angle(float(ang))
        if sc > best_score:
            best_score = sc
            best_angle = float(ang)

    # Require meaningful improvement over 0° to avoid false tilt on borderless/straight frames
    if abs(best_angle) < 0.15 or best_score < zero_score * 1.08:
        return 0.0

    return round(float(np.clip(best_angle, -max_deskew_deg, max_deskew_deg)), 3)


def _estimate_edge_line_deskew_deg(
    lum: np.ndarray,
    *,
    border_box: tuple[int, int, int, int],
    detected_edges: tuple[bool, bool, bool, bool],
    max_deskew_deg: float,
) -> tuple[float, bool]:
    """Estimate subtle border tilt strictly along detected outer border boundaries.

    Returns ``(deskew_deg, skew_ambiguous)``. Scans only narrow bands around edges
    where a scanner/film border was actually detected so angled interior scene lines
    (fences, walls, furniture) never twist an already-straight scan.
    """
    max_edge_deg = min(max_deskew_deg, 2.5)
    if max_edge_deg <= 0.0 or not any(detected_edges):
        return 0.0, False
    h, w = lum.shape
    if h < 48 or w < 48:
        return 0.0, False

    x0, y0, x1, y1 = border_box
    has_left, has_top, has_right, has_bot = detected_edges

    # Narrow band centered on each detected border boundary (never deep into interior scene)
    pad_y = max(12, min(28, int(h * 0.038)))
    pad_x = max(12, min(28, int(w * 0.038)))
    gray_u8 = np.clip(lum * 255.0, 0.0, 255.0).astype(np.uint8)
    edges = cv2.Canny(gray_u8, 45, 130)

    all_lines: list[tuple[float, float, str]] = []  # (angle_deg, length, edge_name)

    def _collect_band(roi: np.ndarray, *, horizontal: bool, edge_name: str) -> None:
        if roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
            return
        min_len = int((w if horizontal else h) * 0.45)
        if min_len < 24:
            return
        lines = cv2.HoughLinesP(
            roi,
            rho=1.0,
            theta=np.pi / 720.0,  # 0.25-degree angular resolution
            threshold=max(24, min_len // 2),
            minLineLength=min_len,
            maxLineGap=max(6, min_len // 12),
        )
        if lines is None:
            return
        for row in lines.reshape(-1, 4):
            lx1, ly1, lx2, ly2 = (int(v) for v in row)
            dx = float(lx2 - lx1)
            dy = float(ly2 - ly1)
            length = float(np.hypot(dx, dy))
            if length < min_len:
                continue
            if horizontal:
                if abs(dx) < 1e-3:
                    continue
                # cv2.getRotationMatrix2D(+angle) rotates CCW in image coords,
                # so a line sloping down-right (dy > 0, dx > 0) needs +angle CCW to level it.
                angle = float(np.degrees(np.arctan2(dy, dx)))
                if angle > 90.0:
                    angle -= 180.0
                elif angle < -90.0:
                    angle += 180.0
            else:
                if abs(dy) < 1e-3:
                    continue
                # For a vertical line sloping right-down (dx > 0, dy > 0), rotating CCW
                # by -arctan2(dx, dy) aligns it vertically.
                angle = -float(np.degrees(np.arctan2(dx, dy)))
                if angle > 90.0:
                    angle -= 180.0
                elif angle < -90.0:
                    angle += 180.0
            if abs(angle) <= max_edge_deg:
                all_lines.append((angle, length, edge_name))

    if has_top:
        _collect_band(
            edges[max(0, y0 - pad_y) : min(h, y0 + pad_y), :],
            horizontal=True,
            edge_name="top",
        )
    if has_bot:
        _collect_band(
            edges[max(0, y1 - pad_y) : min(h, y1 + pad_y), :],
            horizontal=True,
            edge_name="bot",
        )
    if has_left:
        _collect_band(
            edges[:, max(0, x0 - pad_x) : min(w, x0 + pad_x)],
            horizontal=False,
            edge_name="left",
        )
    if has_right:
        _collect_band(
            edges[:, max(0, x1 - pad_x) : min(w, x1 + pad_x)],
            horizontal=False,
            edge_name="right",
        )

    if not all_lines:
        return 0.0, False

    straight_lines = [item for item in all_lines if abs(item[0]) < 0.15]
    tilted_lines = [item for item in all_lines if abs(item[0]) >= 0.15]
    if not tilted_lines:
        return 0.0, False

    tilted_lines.sort(key=lambda item: item[1], reverse=True)
    anchor_angle, anchor_len, _ = tilted_lines[0]
    cluster = [item for item in tilted_lines if abs(item[0] - anchor_angle) <= 0.6]
    total_w = sum(item[1] for item in cluster)
    if total_w <= 0.0:
        return 0.0, False

    weighted_angle = sum(item[0] * item[1] for item in cluster) / total_w
    if abs(weighted_angle) < 0.15:
        return 0.0, False

    cluster_edges = {item[2] for item in cluster}

    # If a strong straight (0 deg) border line exists alongside a steep (> 1.2 deg) tilted line,
    # the straight line is the true film border and the tilted line is interior perspective/noise.
    if straight_lines:
        straight_max_len = max(item[1] for item in straight_lines)
        if straight_max_len >= anchor_len * 0.90 and abs(weighted_angle) > 1.2:
            return 0.0, False

    # Flag conflicting strong border tilt signals across edges rather than blindly twisting.
    conflicting = [
        item
        for item in tilted_lines
        if abs(item[0] - weighted_angle) > 0.8 and item[1] >= anchor_len * 0.60
    ]
    if conflicting:
        return 0.0, True

    # Single-edge noticeable tilt (>= 1.2 deg) is plausible but warrants human review.
    skew_ambiguous = len(cluster_edges) == 1 and abs(weighted_angle) >= 1.2
    clamped = round(float(np.clip(weighted_angle, -max_edge_deg, max_edge_deg)), 3)
    return clamped, skew_ambiguous


def _trim_residual_edge_slivers(
    lum: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[int, int, int, int, tuple[bool, bool, bool, bool]]:
    """Trim narrow (<= 3.5%) residual bright paper/lip slivers immediately inside a rough crop."""
    crop_h = y1 - y0
    crop_w = x1 - x0
    if crop_h < 40 or crop_w < 40:
        return x0, y0, x1, y1, (False, False, False, False)

    max_x_trim = max(2, int(crop_w * 0.035))
    max_y_trim = max(2, int(crop_h * 0.035))

    def _trim_side(max_trim: int, get_line: Callable, inner_slice: np.ndarray) -> int:
        if inner_slice.size == 0:
            return 0
        inner_med = float(np.median(inner_slice))
        inner_p85 = float(np.percentile(inner_slice, 85))
        trimmed = 0
        for idx in range(max_trim):
            line = get_line(idx)
            l_med = float(np.median(line))
            l_p80 = float(np.percentile(line, 80))
            is_bright_sliver = (l_med > 0.72 and l_med > inner_med + 0.20) or (
                l_p80 > 0.78 and l_p80 > inner_p85 + 0.25
            )
            if is_bright_sliver:
                trimmed = idx + 1
            else:
                break
        return trimmed

    ref_x = max(4, int(crop_w * 0.05))
    ref_y = max(4, int(crop_h * 0.05))

    dl = _trim_side(
        max_x_trim,
        lambda i: lum[y0:y1, x0 + i],
        lum[y0:y1, min(x1, x0 + max_x_trim) : min(x1, x0 + max_x_trim + ref_x)],
    )
    dr = _trim_side(
        max_x_trim,
        lambda i: lum[y0:y1, x1 - 1 - i],
        lum[y0:y1, max(x0, x1 - max_x_trim - ref_x) : max(x0, x1 - max_x_trim)],
    )
    dt = _trim_side(
        max_y_trim,
        lambda i: lum[y0 + i, x0:x1],
        lum[min(y1, y0 + max_y_trim) : min(y1, y0 + max_y_trim + ref_y), x0:x1],
    )
    db = _trim_side(
        max_y_trim,
        lambda i: lum[y1 - 1 - i, x0:x1],
        lum[max(y0, y1 - max_y_trim - ref_y) : max(y0, y1 - max_y_trim), x0:x1],
    )

    nx0, ny0, nx1, ny1 = x0 + dl, y0 + dt, x1 - dr, y1 - db
    if nx1 <= nx0 + 4 or ny1 <= ny0 + 4:
        return x0, y0, x1, y1, (False, False, False, False)
    return nx0, ny0, nx1, ny1, (dl > 0, dt > 0, dr > 0, db > 0)


def _rotate_working_copy(
    rgb_f32: np.ndarray, angle_deg: float, center_xy: tuple[float, float]
) -> np.ndarray:
    if abs(angle_deg) < 1e-4:
        return rgb_f32
    h, w = rgb_f32.shape[:2]
    mat = cv2.getRotationMatrix2D((center_xy[0] * w, center_xy[1] * h), angle_deg, 1.0)
    warped = cv2.warpAffine(
        rgb_f32,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.clip(warped, 0.0, 1.0)


def detect_single_frame_crop(
    img: np.ndarray,
    *,
    inset_pct: float = DEFAULT_INSET_PCT,
    max_deskew_deg: float = DEFAULT_MAX_DESKEW_DEG,
    dark_frame_max_trim: float = DARK_FRAME_MAX_TRIM,
    frame_index: int = 0,
) -> FrameGeometry:
    """Detect normalized inner crop bounds, deskew angle, and confidence for a single frame."""
    rgb_f32 = _to_float32_rgb(img)
    work, _ = _downscale_working_copy(rgb_f32, max_edge=800)
    h, w = work.shape[:2]

    lum0 = _luminance(work)
    grad0 = _local_gradient_map(lum0)
    x0, y0, x1, y1, detected_edges0 = _detect_edge_border_indices(lum0, grad0)

    rough_cx = ((x0 + x1) * 0.5) / w
    rough_cy = ((y0 + y1) * 0.5) / h
    deskew_deg = _estimate_deskew_deg(
        work, (rough_cx, rough_cy), max_deskew_deg=max_deskew_deg
    )
    skew_ambiguous = False
    if abs(deskew_deg) < 0.15:
        deskew_deg, skew_ambiguous = _estimate_edge_line_deskew_deg(
            lum0,
            border_box=(x0, y0, x1, y1),
            detected_edges=detected_edges0,
            max_deskew_deg=max_deskew_deg,
        )

    if abs(deskew_deg) >= 0.15:
        work_aligned = _rotate_working_copy(work, deskew_deg, (rough_cx, rough_cy))
        lum = _luminance(work_aligned)
        grad = _local_gradient_map(lum)
        x0, y0, x1, y1, detected_edges = _detect_edge_border_indices(lum, grad)
    else:
        lum = lum0
        grad = grad0
        x0, y0, x1, y1, detected_edges = _detect_edge_border_indices(lum0, grad0)

    x0, y0, x1, y1, sliver_trimmed = _trim_residual_edge_slivers(lum, x0, y0, x1, y1)
    has_left = detected_edges[0] or sliver_trimmed[0]
    has_top = detected_edges[1] or sliver_trimmed[1]
    has_right = detected_edges[2] or sliver_trimmed[2]
    has_bot = detected_edges[3] or sliver_trimmed[3]

    norm_left = x0 / float(w)
    norm_top = y0 / float(h)
    norm_right = (w - x1) / float(w)
    norm_bot = (h - y1) / float(h)

    # Apply safety inset only on edges where a border was actually detected.
    if has_left:
        norm_left += inset_pct
    if has_right:
        norm_right += inset_pct
    if has_top:
        norm_top += inset_pct
    if has_bot:
        norm_bot += inset_pct

    crop_x = float(np.clip(norm_left, 0.0, 0.48))
    crop_y = float(np.clip(norm_top, 0.0, 0.48))
    crop_w = float(np.clip(1.0 - norm_left - norm_right, 0.05, 1.0 - crop_x))
    crop_h = float(np.clip(1.0 - norm_top - norm_bot, 0.05, 1.0 - crop_y))

    removed_w = 1.0 - crop_w
    removed_h = 1.0 - crop_h

    def _is_low_contrast_unopposed(
        norm_trim: float,
        opp_detected: bool,
        edge_slice: np.ndarray,
        inner_slice: np.ndarray,
    ) -> bool:
        if norm_trim <= 0.09 or opp_detected:
            return False
        if norm_trim > 0.18:
            return True
        if edge_slice.size == 0 or inner_slice.size == 0:
            return True
        edge_med = float(np.median(edge_slice))
        # Dark outer bands (< 0.15) are always treated conservatively to protect dark skies/night shots.
        if edge_med < 0.15:
            return True
        return abs(edge_med - float(np.median(inner_slice))) < 0.18

    strip_x = max(2, int(w * 0.02))
    strip_y = max(2, int(h * 0.02))
    unopposed_deep_trim = (
        _is_low_contrast_unopposed(
            norm_left,
            has_right,
            lum[:, :strip_x],
            lum[:, min(w - 1, x0) : min(w, x0 + strip_x * 2)],
        )
        or _is_low_contrast_unopposed(
            norm_right,
            has_left,
            lum[:, w - strip_x :],
            lum[:, max(0, x1 - strip_x * 2) : max(1, x1)],
        )
        or _is_low_contrast_unopposed(
            norm_top,
            has_bot,
            lum[:strip_y, :],
            lum[min(h - 1, y0) : min(h, y0 + strip_y * 2), :],
        )
        or _is_low_contrast_unopposed(
            norm_bot,
            has_top,
            lum[h - strip_y :, :],
            lum[max(0, y1 - strip_y * 2) : max(1, y1), :],
        )
    )

    # Dark-Frame Protection: never over-crop night shots, low-key frames, or dense negative skies.
    if (
        removed_w > dark_frame_max_trim
        or removed_h > dark_frame_max_trim
        or unopposed_deep_trim
    ):
        # Keep high-contrast non-dark flatbed/holder borders (up to 18%) and thin border trims
        # (<= 4%), while falling back conservatively on low-contrast or dark scene edges.
        def _safe_edge_trim(
            norm_trim: float, edge_slice: np.ndarray, inner_slice: np.ndarray
        ) -> float:
            if norm_trim <= 0.08:
                return min(norm_trim, 0.04)
            if norm_trim <= 0.18 and edge_slice.size > 0 and inner_slice.size > 0:
                edge_med = float(np.median(edge_slice))
                if (
                    edge_med >= 0.15
                    and abs(edge_med - float(np.median(inner_slice))) >= 0.18
                ):
                    return norm_trim
            return 0.0

        safe_left = _safe_edge_trim(
            norm_left,
            lum[:, :strip_x],
            lum[:, min(w - 1, x0) : min(w, x0 + strip_x * 2)],
        )
        safe_right = _safe_edge_trim(
            norm_right,
            lum[:, w - strip_x :],
            lum[:, max(0, x1 - strip_x * 2) : max(1, x1)],
        )
        safe_top = _safe_edge_trim(
            norm_top,
            lum[:strip_y, :],
            lum[min(h - 1, y0) : min(h, y0 + strip_y * 2), :],
        )
        safe_bot = _safe_edge_trim(
            norm_bot,
            lum[h - strip_y :, :],
            lum[max(0, y1 - strip_y * 2) : max(1, y1), :],
        )

        crop_x = round(safe_left, 6)
        crop_y = round(safe_top, 6)
        crop_w = round(1.0 - safe_left - safe_right, 6)
        crop_h = round(1.0 - safe_top - safe_bot, 6)

        reasons_dark = (
            (LOW_CROP_CONFIDENCE_REASON, AMBIGUOUS_SKEW_REASON)
            if skew_ambiguous
            else (LOW_CROP_CONFIDENCE_REASON,)
        )
        return FrameGeometry(
            frame_index=frame_index,
            crop_x=crop_x,
            crop_y=crop_y,
            crop_w=crop_w,
            crop_h=crop_h,
            deskew_deg=deskew_deg,
            crop_confidence=0.45,
            rotation_deg=0,
            needs_review=True,
            review_reasons=reasons_dark,
        )

    # Confidence scoring based on inner vs border contrast & detected edges
    inner_lum = lum[
        max(0, int(crop_y * h)) : min(h, int((crop_y + crop_h) * h)),
        max(0, int(crop_x * w)) : min(w, int((crop_x + crop_w) * w)),
    ]
    inner_spread = (
        float(np.percentile(inner_lum, 95) - np.percentile(inner_lum, 5))
        if inner_lum.size
        else 0.0
    )
    any_border = has_left or has_top or has_right or has_bot

    if inner_spread < 0.03 and not any_border:
        confidence = 0.72
    elif any_border:
        edge_bonus = 0.05 * sum((has_left, has_top, has_right, has_bot))
        spread_bonus = min(0.15, inner_spread * 0.35)
        confidence = min(0.99, 0.72 + edge_bonus + spread_bonus)
    else:
        confidence = min(0.95, 0.80 + min(0.15, inner_spread * 0.3))

    if skew_ambiguous:
        confidence = min(confidence, 0.72)

    review_reasons = (AMBIGUOUS_SKEW_REASON,) if skew_ambiguous else ()

    return FrameGeometry(
        frame_index=frame_index,
        crop_x=round(crop_x, 6),
        crop_y=round(crop_y, 6),
        crop_w=round(crop_w, 6),
        crop_h=round(crop_h, 6),
        deskew_deg=deskew_deg,
        crop_confidence=round(float(confidence), 4),
        rotation_deg=0,
        needs_review=bool(review_reasons),
        review_reasons=review_reasons,
    )


def _find_gutter_splits(
    fg_mask: np.ndarray,
    rgb_f32: np.ndarray,
    holder_color: np.ndarray,
    axis: int,
    *,
    min_gutter_px: int,
    max_fg_frac: float,
    max_color_dist: float,
    min_cell_px: int,
) -> list[tuple[int, int]]:
    """Find contiguous foreground intervals along axis (0=columns/X, 1=rows/Y) separated by uniform gutters."""
    length = fg_mask.shape[1] if axis == 0 else fg_mask.shape[0]
    if axis == 0:
        fg_frac = (fg_mask > 0).mean(axis=0)
        line_med = np.median(rgb_f32, axis=0)
    else:
        fg_frac = (fg_mask > 0).mean(axis=1)
        line_med = np.median(rgb_f32, axis=1)

    color_dist = np.linalg.norm(line_med - holder_color, axis=-1)
    is_gutter = (fg_frac <= max_fg_frac) & (color_dist <= max_color_dist)

    # Identify active (non-gutter) segments
    raw_segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for i in range(length):
        if not is_gutter[i]:
            if not in_seg:
                in_seg = True
                seg_start = i
        else:
            if in_seg:
                raw_segments.append((seg_start, i))
                in_seg = False
    if in_seg:
        raw_segments.append((seg_start, length))

    if not raw_segments:
        return []

    # Merge segments separated by narrow gaps (< min_gutter_px)
    merged: list[tuple[int, int]] = [raw_segments[0]]
    for s, e in raw_segments[1:]:
        prev_s, prev_e = merged[-1]
        if (s - prev_e) < min_gutter_px:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    # Keep only substantial segments
    valid = [(s, e) for (s, e) in merged if (e - s) >= min_cell_px]
    return valid


def _detect_holder_and_mask(work: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate flatbed film-holder color and build foreground mask on working copy."""
    h, w = work.shape[:2]
    rim_x = max(2, int(w * 0.015))
    rim_y = max(2, int(h * 0.015))
    rim_pixels = np.concatenate(
        [
            work[:rim_y, :, :].reshape(-1, 3),
            work[-rim_y:, :, :].reshape(-1, 3),
            work[:, :rim_x, :].reshape(-1, 3),
            work[:, -rim_x:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    holder_color = np.median(rim_pixels, axis=0)
    rim_lum = _luminance(rim_pixels)
    rim_spread = float(np.percentile(rim_lum, 85) - np.percentile(rim_lum, 15))

    lum = _luminance(work)
    grad = _local_gradient_map(lum)
    color_dist = np.linalg.norm(work - holder_color, axis=-1)

    fg = ((color_dist > 0.075) | (grad > 0.025)).astype(np.uint8) * 255
    # Close interior shadows within a single frame without bridging holder gutters
    k_sz = max(3, min(7, int(min(h, w) * 0.012) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(
        fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    return holder_color, fg, rim_spread


def _extract_grid_cells(
    work: np.ndarray,
    fg: np.ndarray,
    holder_color: np.ndarray,
    *,
    relaxed: bool = False,
) -> list[tuple[int, int, int, int]]:
    """Detect 1D strip or 2D grid cells (x0, y0, x1, y1) in working-copy pixels."""
    h, w = work.shape[:2]
    min_dim = min(h, w)
    long_dim = max(h, w)

    min_gutter_x = max(3, int(round(w * (0.008 if relaxed else 0.015))))
    min_gutter_y = max(3, int(round(h * (0.008 if relaxed else 0.015))))
    min_cell_w = max(24, int(round(w * 0.11)))
    min_cell_h = max(24, int(round(h * 0.11)))
    max_fg_frac = 0.12 if relaxed else 0.07
    max_cdist = 0.11 if relaxed else 0.07

    # Try X-then-Y and Y-then-X splits and pick the cleaner decomposition.
    def _split_xy() -> list[tuple[int, int, int, int]]:
        x_segs = _find_gutter_splits(
            fg,
            work,
            holder_color,
            axis=0,
            min_gutter_px=min_gutter_x,
            max_fg_frac=max_fg_frac,
            max_color_dist=max_cdist,
            min_cell_px=min_cell_w,
        )
        cells: list[tuple[int, int, int, int]] = []
        for x0, x1 in x_segs:
            y_segs = _find_gutter_splits(
                fg[:, x0:x1],
                work[:, x0:x1],
                holder_color,
                axis=1,
                min_gutter_px=min_gutter_y,
                max_fg_frac=max_fg_frac,
                max_color_dist=max_cdist,
                min_cell_px=min_cell_h,
            )
            for y0, y1 in y_segs:
                cells.append((x0, y0, x1, y1))
        return cells

    def _split_yx() -> list[tuple[int, int, int, int]]:
        y_segs = _find_gutter_splits(
            fg,
            work,
            holder_color,
            axis=1,
            min_gutter_px=min_gutter_y,
            max_fg_frac=max_fg_frac,
            max_color_dist=max_cdist,
            min_cell_px=min_cell_h,
        )
        cells: list[tuple[int, int, int, int]] = []
        for y0, y1 in y_segs:
            x_segs = _find_gutter_splits(
                fg[y0:y1, :],
                work[y0:y1, :],
                holder_color,
                axis=0,
                min_gutter_px=min_gutter_x,
                max_fg_frac=max_fg_frac,
                max_color_dist=max_cdist,
                min_cell_px=min_cell_w,
            )
            for x0, x1 in x_segs:
                cells.append((x0, y0, x1, y1))
        return cells

    cells_xy = _split_xy()
    cells_yx = _split_yx()
    candidates = cells_xy if len(cells_xy) >= len(cells_yx) else cells_yx

    if len(candidates) < 2:
        return []

    # Validate individual cell aspect ratios and area regularity
    areas = [(x1 - x0) * (y1 - y0) for (x0, y0, x1, y1) in candidates]
    med_area = float(np.median(areas))
    valid_cells: list[tuple[int, int, int, int]] = []
    for (x0, y0, x1, y1), area in zip(candidates, areas, strict=True):
        cw = x1 - x0
        ch = y1 - y0
        ar = cw / float(max(ch, 1))
        if not (0.35 <= ar <= 2.85):
            continue
        if area < 0.35 * med_area:
            continue
        if min(cw, ch) < min_dim * 0.12 and long_dim > 0:
            continue
        valid_cells.append((x0, y0, x1, y1))

    if len(valid_cells) < 2:
        return []

    # Guard against falsely splitting a single-frame Coolscan 35mm scan (e.g. ~3:2 or 2:3)
    if not relaxed and len(valid_cells) == 2:
        img_ar = w / float(max(h, 1))
        is_strip_aspect = img_ar >= 1.90 or img_ar <= (1.0 / 1.90)
        if not is_strip_aspect:
            return []

    return valid_cells


def _order_cells_reading_order(
    cells: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Order cells left-to-right, top-to-bottom (row-major)."""
    if len(cells) <= 1:
        return list(cells)
    # Sort by vertical center first to cluster into horizontal rows
    with_centers = [
        ((x0 + x1) * 0.5, (y0 + y1) * 0.5, y1 - y0, (x0, y0, x1, y1))
        for (x0, y0, x1, y1) in cells
    ]
    with_centers.sort(key=lambda item: item[1])

    rows: list[list[tuple[float, float, int, tuple[int, int, int, int]]]] = []
    for item in with_centers:
        if not rows:
            rows.append([item])
            continue
        row_cy = float(np.mean([r[1] for r in rows[-1]]))
        row_h = float(np.mean([r[2] for r in rows[-1]]))
        if abs(item[1] - row_cy) <= 0.45 * min(row_h, item[2]):
            rows[-1].append(item)
        else:
            rows.append([item])

    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        row.sort(key=lambda item: item[0])
        ordered.extend(item[3] for item in row)
    return ordered


def _force_split_halves(
    rgb_f32: np.ndarray,
    *,
    inset_pct: float,
    max_deskew_deg: float,
) -> list[FrameGeometry]:
    """Fallback forced split along the longest axis near the deepest projection valley."""
    h, w = rgb_f32.shape[:2]
    work, _ = _downscale_working_copy(rgb_f32, max_edge=600)
    wh, ww = work.shape[:2]
    lum = _luminance(work)

    if ww >= wh:
        # Search middle 30%..70% for the minimum-contrast/darkest valley column
        if ww < 4:
            split_x = max(1, w // 2)
        else:
            lo = int(ww * 0.30)
            hi = max(lo + 1, int(ww * 0.70))
            col_energy = np.std(lum, axis=0) + np.mean(lum, axis=0)
            split_col = lo + int(np.argmin(col_energy[lo:hi]))
            split_x = max(1, min(w - 1, int(round((split_col / float(ww)) * w))))
        boxes = [(0, 0, split_x, h), (split_x, 0, w, h)]
    else:
        if wh < 4:
            split_y = max(1, h // 2)
        else:
            lo = int(wh * 0.30)
            hi = max(lo + 1, int(wh * 0.70))
            row_energy = np.std(lum, axis=1) + np.mean(lum, axis=1)
            split_row = lo + int(np.argmin(row_energy[lo:hi]))
            split_y = max(1, min(h - 1, int(round((split_row / float(wh)) * h))))
        boxes = [(0, 0, w, split_y), (0, split_y, w, h)]

    frames: list[FrameGeometry] = []
    for idx, (bx0, by0, bx1, by1) in enumerate(boxes):
        roi = rgb_f32[by0:by1, bx0:bx1]
        sub = detect_single_frame_crop(
            roi,
            inset_pct=inset_pct,
            max_deskew_deg=max_deskew_deg,
            frame_index=idx,
        )
        rw = (bx1 - bx0) / float(w)
        rh = (by1 - by0) / float(h)
        frames.append(
            FrameGeometry(
                frame_index=idx,
                crop_x=round(bx0 / float(w) + sub.crop_x * rw, 6),
                crop_y=round(by0 / float(h) + sub.crop_y * rh, 6),
                crop_w=round(sub.crop_w * rw, 6),
                crop_h=round(sub.crop_h * rh, 6),
                deskew_deg=sub.deskew_deg,
                crop_confidence=min(sub.crop_confidence, 0.75),
                rotation_deg=0,
                needs_review=sub.needs_review,
                review_reasons=sub.review_reasons,
            )
        )
    return frames


def detect_multiframe_layout(
    img: np.ndarray,
    *,
    inset_pct: float = DEFAULT_INSET_PCT,
    max_deskew_deg: float = DEFAULT_MAX_DESKEW_DEG,
    force_split: bool = False,
) -> GeometryAnalysisResult:
    """Detect whether a scan contains N >= 2 discrete film frames or a single frame."""
    rgb_f32 = _to_float32_rgb(img)
    h, w = rgb_f32.shape[:2]
    work, _ = _downscale_working_copy(rgb_f32, max_edge=1000)
    wh, ww = work.shape[:2]

    holder_color, fg, rim_spread = _detect_holder_and_mask(work)
    # Single-frame scans with heterogeneous outer margins (borderless photos) cannot be
    # flatbed multi-frame strips unless force_split is explicitly requested.
    cells: list[tuple[int, int, int, int]] = []
    if rim_spread < 0.16 or force_split:
        cells = _extract_grid_cells(work, fg, holder_color, relaxed=force_split)

    if len(cells) >= 2:
        ordered = _order_cells_reading_order(cells)
        frames: list[FrameGeometry] = []
        # Pad each cell relative to its own dimensions so the single-frame detector sees
        # only a thin border margin (~3% per side) and never triggers dark-frame protection.
        for idx, (cx0, cy0, cx1, cy1) in enumerate(ordered):
            pad_x = max(2, int(round((cx1 - cx0) * 0.03)))
            pad_y = max(2, int(round((cy1 - cy0) * 0.03)))
            px0 = max(0, cx0 - pad_x)
            py0 = max(0, cy0 - pad_y)
            px1 = min(ww, cx1 + pad_x)
            py1 = min(wh, cy1 + pad_y)

            sx0 = int(math.floor((px0 / float(ww)) * w))
            sy0 = int(math.floor((py0 / float(wh)) * h))
            sx1 = min(w, int(math.ceil((px1 / float(ww)) * w)))
            sy1 = min(h, int(math.ceil((py1 / float(wh)) * h)))
            roi = rgb_f32[sy0:sy1, sx0:sx1]

            sub = detect_single_frame_crop(
                roi,
                inset_pct=inset_pct,
                max_deskew_deg=max_deskew_deg,
                frame_index=idx,
            )
            rw = (sx1 - sx0) / float(w)
            rh = (sy1 - sy0) / float(h)
            frames.append(
                FrameGeometry(
                    frame_index=idx,
                    crop_x=round(
                        float(np.clip(sx0 / float(w) + sub.crop_x * rw, 0.0, 1.0)), 6
                    ),
                    crop_y=round(
                        float(np.clip(sy0 / float(h) + sub.crop_y * rh, 0.0, 1.0)), 6
                    ),
                    crop_w=round(float(np.clip(sub.crop_w * rw, 0.01, 1.0)), 6),
                    crop_h=round(float(np.clip(sub.crop_h * rh, 0.01, 1.0)), 6),
                    deskew_deg=sub.deskew_deg,
                    crop_confidence=sub.crop_confidence,
                    rotation_deg=0,
                    needs_review=sub.needs_review,
                    review_reasons=sub.review_reasons,
                )
            )
        return GeometryAnalysisResult(is_multiframe=True, frames=frames)

    if force_split:
        forced = _force_split_halves(
            rgb_f32,
            inset_pct=inset_pct,
            max_deskew_deg=max_deskew_deg,
        )
        return GeometryAnalysisResult(is_multiframe=True, frames=forced)

    single = detect_single_frame_crop(
        rgb_f32,
        inset_pct=inset_pct,
        max_deskew_deg=max_deskew_deg,
        frame_index=0,
    )
    return GeometryAnalysisResult(is_multiframe=False, frames=[single])


def analyze_image_geometry(
    img: np.ndarray,
    *,
    inset_pct: float = DEFAULT_INSET_PCT,
    max_deskew_deg: float = DEFAULT_MAX_DESKEW_DEG,
    force_split: bool = False,
) -> GeometryAnalysisResult:
    """Run full Phase 2 geometry analysis (multi-frame split + single-frame border crop & deskew)."""
    return detect_multiframe_layout(
        img,
        inset_pct=inset_pct,
        max_deskew_deg=max_deskew_deg,
        force_split=force_split,
    )
