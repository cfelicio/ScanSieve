"""Frame query, preview/render, edit, batch, and virtual-frame route handlers."""

from __future__ import annotations

import math
from http import HTTPStatus
from pathlib import Path
from typing import Any

from scansieve.config import PREVIEW_JPEG_MAX_EDGE, PREVIEW_JPEG_QUALITY
from scansieve.db.repository import FrameAnalysisPayload
from scansieve.imaging.color import encode_srgb_jpeg, resize_max_edge
from scansieve.imaging.detect import detect_image_state
from scansieve.imaging.geometry import FrameGeometry, analyze_image_geometry
from scansieve.imaging.pipeline import FrameRecipe
from scansieve.web.cache import (
    get_or_build_thumbnail,
    invalidate_thumbnail,
    invalidate_thumbnails,
    render_frame_jpeg,
)
from scansieve.web.routes._common import (
    _VALID_DATE_SOURCES,
    _VALID_ROTATIONS,
    _VALID_STATUSES,
    ApiResponse,
    _first,
    _parse_bool_param,
    _parse_int_param,
    _parse_json_body,
    _require_bool,
    _require_float,
    _require_int,
    _require_int_list,
    _validate_iso_date,
    _validate_unit_float,
    json_response,
)


class _FramesRoutesMixin:
    """Frame and source-preview endpoints mixed into ``ApiRouter``."""

    paths: Any
    repo: Any
    proxy_cache: Any

    def _get_frames(self, qs: dict[str, list[str]]) -> ApiResponse:
        root_id = _parse_int_param(_first(qs, "root_id"))
        folder = _first(qs, "folder")
        if folder is not None and folder == "__all__":
            folder = None
        exact_folder = _parse_bool_param(_first(qs, "exact_folder")) or False
        status = _first(qs, "status") or None
        if status is not None and status not in _VALID_STATUSES:
            raise ValueError(f"Invalid status filter: {status!r}")
        needs_review = _parse_bool_param(_first(qs, "needs_review"))
        is_bw = _parse_bool_param(_first(qs, "is_bw"))
        is_uninverted_neg = _parse_bool_param(_first(qs, "is_uninverted_neg"))
        is_multiframe = _parse_bool_param(_first(qs, "is_multiframe"))
        date_state = _first(qs, "date_state") or None
        if date_state is not None and date_state not in (
            "dated",
            "undated",
            "ambiguous",
        ):
            raise ValueError(f"Invalid date_state filter: {date_state!r}")
        q = _first(qs, "q") or None
        sort = _first(qs, "sort") or "path"
        order = _first(qs, "order") or "asc"
        page = max(1, _parse_int_param(_first(qs, "page"), default=1) or 1)
        per_page = max(
            1,
            min(500, _parse_int_param(_first(qs, "per_page"), default=100) or 100),
        )

        items, total = self.repo.list_frames(
            root_id=root_id,
            folder=folder,
            exact_folder=exact_folder,
            status=status,
            needs_review=needs_review,
            is_bw=is_bw,
            is_uninverted_neg=is_uninverted_neg,
            is_multiframe=is_multiframe,
            date_state=date_state,
            q=q,
            sort=sort,
            order=order,
            page=page,
            per_page=per_page,
        )
        counts = self.repo.get_filter_counts(
            root_id=root_id,
            folder=folder,
            exact_folder=exact_folder,
        )
        total_pages = max(1, math.ceil(total / per_page)) if total > 0 else 1
        return json_response(
            {
                "items": items,
                "total": total,
                "page": page,
                "per_page": per_page,
                "total_pages": total_pages,
                "counts": counts,
            }
        )

    def _get_frame_detail(self, frame_id: int) -> ApiResponse:
        detail = self.repo.get_frame_detail(frame_id)
        if detail is None:
            raise LookupError(f"Frame {frame_id} not found")
        return json_response(detail)

    def _get_frame_thumb(self, frame_id: int, qs: dict[str, list[str]]) -> ApiResponse:
        row = self.repo.get_frame_with_source(frame_id)
        if row is None:
            raise LookupError(f"Frame {frame_id} not found")
        jpeg_bytes = get_or_build_thumbnail(self.paths, self.proxy_cache, row)
        cache_header = "public, max-age=3600" if _first(qs, "v") else "no-cache"
        return ApiResponse(
            status=HTTPStatus.OK,
            content_type="image/jpeg",
            body=jpeg_bytes,
            cache_control=cache_header,
        )

    def _get_frame_render(self, frame_id: int, qs: dict[str, list[str]]) -> ApiResponse:
        row = self.repo.get_frame_with_source(frame_id)
        if row is None:
            raise LookupError(f"Frame {frame_id} not found")

        mode = (_first(qs, "mode") or "after").strip().lower()
        if mode not in ("before", "after"):
            raise ValueError(
                f"Invalid render mode {mode!r}; expected 'before' or 'after'"
            )

        recipe_override: FrameRecipe | None = None
        raw_recipe = _first(qs, "preview_recipe")
        if raw_recipe:
            recipe_override = FrameRecipe.from_json_str(raw_recipe)

        # Optional transient geometry/bw overrides for instant canvas tweaking
        geom_override: FrameGeometry | None = None
        has_geom_override = any(
            _first(qs, k) is not None
            for k in (
                "crop_x",
                "crop_y",
                "crop_w",
                "crop_h",
                "deskew_deg",
                "rotation_deg",
            )
        )
        if has_geom_override:

            def _qf(name: str, fallback: float) -> float:
                raw_v = _first(qs, name)
                val = fallback if raw_v in (None, "") else float(raw_v)
                if not math.isfinite(val):
                    raise ValueError(f"{name} must be finite")
                return val

            cx = _qf("crop_x", float(row["crop_x"]))
            cy = _qf("crop_y", float(row["crop_y"]))
            cw = _qf("crop_w", float(row["crop_w"]))
            ch = _qf("crop_h", float(row["crop_h"]))
            deskew = _qf("deskew_deg", float(row["deskew_deg"]))
            raw_rot = _first(qs, "rotation_deg")
            rot = (
                int(row["rotation_deg"]) if raw_rot in (None, "") else int(raw_rot)
            ) % 360
            if rot not in _VALID_ROTATIONS:
                raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
            geom_override = FrameGeometry(
                frame_index=int(row["frame_index"]),
                crop_x=max(0.0, min(0.98, cx)),
                crop_y=max(0.0, min(0.98, cy)),
                crop_w=max(0.02, min(1.0, cw)),
                crop_h=max(0.02, min(1.0, ch)),
                deskew_deg=max(-15.0, min(15.0, deskew)),
                crop_confidence=float(row["crop_confidence"]),
                rotation_deg=rot,
            )

        is_bw_override = _parse_bool_param(_first(qs, "is_bw"))
        jpeg_bytes = render_frame_jpeg(
            self.paths,
            self.proxy_cache,
            row,
            mode=mode,
            recipe_override=recipe_override,
            geom_override=geom_override,
            is_bw_override=is_bw_override,
            max_edge=PREVIEW_JPEG_MAX_EDGE,
            jpeg_quality=90,
        )
        return ApiResponse(
            status=HTTPStatus.OK,
            content_type="image/jpeg",
            body=jpeg_bytes,
            cache_control="no-store",
        )

    def _get_source_preview(self, source_id: int) -> ApiResponse:
        src = self.repo.get_source_info(source_id)
        if src is None:
            raise LookupError(f"Source file {source_id} not found")
        previews_root = self.paths.previews_dir.resolve()
        preview_rel = src["preview_rel_path"]
        if preview_rel:
            try:
                preview_abs = (self.paths.data_dir / str(preview_rel)).resolve()
            except OSError:
                preview_abs = None
            if (
                preview_abs is not None
                and preview_abs.is_relative_to(previews_root)
                and preview_abs.is_file()
            ):
                return ApiResponse(
                    status=HTTPStatus.OK,
                    content_type="image/jpeg",
                    body=preview_abs.read_bytes(),
                    cache_control="public, max-age=3600",
                )

        # Regenerate on-the-fly from proxy or source if missing on disk
        proxy_rel = src["proxy_rel_path"]
        proxy_abs: Path | None = None
        if proxy_rel:
            try:
                cand_proxy = (self.paths.data_dir / str(proxy_rel)).resolve()
                if cand_proxy.is_relative_to(previews_root):
                    proxy_abs = cand_proxy
            except OSError:
                proxy_abs = None
        arr = self.proxy_cache.get_source_image(
            source_id, proxy_abs, Path(str(src["abs_path_norm"]))
        )
        arr_resized = resize_max_edge(arr, PREVIEW_JPEG_MAX_EDGE)
        icc_raw = src["icc_bytes"]
        icc_bytes = bytes(icc_raw) if icc_raw is not None else None
        return ApiResponse(
            status=HTTPStatus.OK,
            content_type="image/jpeg",
            body=encode_srgb_jpeg(arr_resized, icc_bytes, quality=PREVIEW_JPEG_QUALITY),
            cache_control="no-store",
        )

    def _patch_frame(self, frame_id: int, raw_body: bytes) -> ApiResponse:
        existing = self.repo.get_frame_detail(frame_id)
        if existing is None:
            raise LookupError(f"Frame {frame_id} not found")

        body = _parse_json_body(raw_body)
        updates: dict[str, Any] = {}

        # Crop box update (validate bounds consistently together)
        if any(k in body for k in ("crop_x", "crop_y", "crop_w", "crop_h")):
            cx = _validate_unit_float(body.get("crop_x", existing["crop_x"]), "crop_x")
            cy = _validate_unit_float(body.get("crop_y", existing["crop_y"]), "crop_y")
            cw = _validate_unit_float(body.get("crop_w", existing["crop_w"]), "crop_w")
            ch = _validate_unit_float(body.get("crop_h", existing["crop_h"]), "crop_h")
            if cw < 0.02 or ch < 0.02:
                raise ValueError("crop_w and crop_h must be at least 0.02")
            if cx + cw > 1.0:
                cx = round(min(cx, 0.98), 6)
                cw = round(max(0.02, 1.0 - cx), 6)
            if cy + ch > 1.0:
                cy = round(min(cy, 0.98), 6)
                ch = round(max(0.02, 1.0 - cy), 6)
            updates["crop_x"] = cx
            updates["crop_y"] = cy
            updates["crop_w"] = cw
            updates["crop_h"] = ch

        if "deskew_deg" in body:
            deskew = _require_float(body["deskew_deg"], "deskew_deg")
            if deskew < -15.0 or deskew > 15.0:
                raise ValueError("deskew_deg must be within [-15.0, 15.0]")
            updates["deskew_deg"] = round(deskew, 3)

        if "rotation_deg" in body:
            rot = _require_int(body["rotation_deg"], "rotation_deg")
            if rot not in _VALID_ROTATIONS:
                raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
            updates["rotation_deg"] = rot

        if "is_bw" in body:
            updates["is_bw"] = 1 if _require_bool(body["is_bw"], "is_bw") else 0

        if "is_uninverted_neg" in body:
            updates["is_uninverted_neg"] = (
                1
                if _require_bool(body["is_uninverted_neg"], "is_uninverted_neg")
                else 0
            )

        if "recipe" in body:
            raw_recipe = body["recipe"]
            if not isinstance(raw_recipe, dict):
                raise ValueError("recipe must be an object")
            merged = {**existing["recipe"], **raw_recipe}
            validated_recipe = FrameRecipe.model_validate(merged)
            updates["recipe_json"] = validated_recipe.model_dump_json()

        if "date_iso" in body:
            raw_date = body["date_iso"]
            if raw_date is None or str(raw_date).strip() == "":
                updates["date_iso"] = None
                updates["date_source"] = body.get("date_source", "none")
                updates["date_ambiguous"] = 0
            else:
                updates["date_iso"] = _validate_iso_date(str(raw_date))
                updates["date_source"] = body.get("date_source", "manual")
                updates["date_ambiguous"] = (
                    (
                        1
                        if _require_bool(body["date_ambiguous"], "date_ambiguous")
                        else 0
                    )
                    if "date_ambiguous" in body
                    else 0
                )

        if "date_source" in body and "date_source" not in updates:
            ds = str(body["date_source"])
            if ds not in _VALID_DATE_SOURCES:
                raise ValueError(f"Invalid date_source: {ds!r}")
            updates["date_source"] = ds

        if "date_ambiguous" in body and "date_ambiguous" not in updates:
            updates["date_ambiguous"] = (
                1 if _require_bool(body["date_ambiguous"], "date_ambiguous") else 0
            )

        if (
            "date_source" in updates
            and updates["date_source"] not in _VALID_DATE_SOURCES
        ):
            raise ValueError(f"Invalid date_source: {updates['date_source']!r}")

        if "status" in body:
            st = str(body["status"])
            if st not in _VALID_STATUSES:
                raise ValueError(f"Invalid status: {st!r}")
            updates["status"] = st

        if "clear_needs_review" in body and _require_bool(
            body["clear_needs_review"], "clear_needs_review"
        ):
            updates["needs_review"] = 0
            updates["review_reasons_json"] = "[]"
        elif "needs_review" in body:
            updates["needs_review"] = (
                1 if _require_bool(body["needs_review"], "needs_review") else 0
            )

        updated = self.repo.update_frame(frame_id, updates)
        if updated is None:
            raise LookupError(f"Frame {frame_id} not found")
        invalidate_thumbnail(self.paths, frame_id)
        return json_response(updated)

    def _delete_frame(self, frame_id: int) -> ApiResponse:
        source_file_id, remaining = self.repo.delete_virtual_frame(frame_id)
        invalidate_thumbnail(self.paths, frame_id, evict_state=True)
        invalidate_thumbnails(self.paths, [int(r["id"]) for r in remaining])
        return json_response(
            {
                "deleted_frame_id": frame_id,
                "source_file_id": source_file_id,
                "remaining_frames": remaining,
            }
        )

    def _handle_batch_frames(self, body: dict[str, Any]) -> ApiResponse:
        action = str(body.get("action") or "").strip().lower()
        if not action:
            raise ValueError("'action' is required")

        frame_ids = body.get("frame_ids")
        if frame_ids is not None:
            frame_ids = _require_int_list(frame_ids, "frame_ids")

        root_id = (
            _require_int(body["root_id"], "root_id")
            if body.get("root_id") is not None
            else None
        )
        folder = str(body["folder"]) if body.get("folder") is not None else None
        exact_folder = (
            _require_bool(body["exact_folder"], "exact_folder")
            if "exact_folder" in body
            else True
        )

        target_ids = self.repo.resolve_batch_frame_ids(
            frame_ids=frame_ids,
            root_id=root_id,
            folder=folder,
            exact_folder=exact_folder,
        )
        if not target_ids:
            return json_response({"updated_count": 0, "frame_ids": []})

        affected_ids: list[int] = []
        if action in ("approve", "reject", "pending"):
            st = (
                "approved"
                if action == "approve"
                else ("rejected" if action == "reject" else "pending")
            )
            clear_review = (
                _require_bool(body["clear_needs_review"], "clear_needs_review")
                if "clear_needs_review" in body
                else (action == "approve")
            )
            affected_ids = self.repo.batch_update_frames(
                target_ids,
                status=st,
                clear_needs_review=clear_review,
            )
        elif action == "clear_review":
            affected_ids = self.repo.batch_update_frames(
                target_ids, clear_needs_review=True
            )
        elif action == "rotate":
            if body.get("rotation_deg") is not None:
                rot = _require_int(body["rotation_deg"], "rotation_deg")
                if rot not in _VALID_ROTATIONS:
                    raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
                affected_ids = self.repo.batch_update_frames(
                    target_ids, rotation_deg=rot
                )
            else:
                delta = (
                    _require_int(body["delta_deg"], "delta_deg")
                    if "delta_deg" in body
                    else 90
                )
                if delta % 90 != 0:
                    raise ValueError("delta_deg must be a multiple of 90")
                affected_ids = self.repo.batch_update_frames(
                    target_ids, delta_rotation_deg=delta
                )
        elif action == "apply_recipe":
            recipe_json: str
            if body.get("source_frame_id") is not None:
                src_frame_id = _require_int(body["source_frame_id"], "source_frame_id")
                src_frame = self.repo.get_frame_detail(src_frame_id)
                if src_frame is None:
                    raise LookupError(f"Source frame {src_frame_id} not found")
                recipe_json = FrameRecipe.model_validate(
                    src_frame["recipe"]
                ).model_dump_json()
            elif isinstance(body.get("recipe"), dict):
                recipe_json = FrameRecipe.model_validate(
                    body["recipe"]
                ).model_dump_json()
            else:
                raise ValueError(
                    "'recipe' or 'source_frame_id' is required for apply_recipe"
                )
            affected_ids = self.repo.batch_update_frames(
                target_ids, recipe_json=recipe_json
            )
        elif action in ("propagate_date", "assign_date"):
            date_iso: str | None = None
            if body.get("source_frame_id") is not None:
                src_frame_id = _require_int(body["source_frame_id"], "source_frame_id")
                src_frame = self.repo.get_frame_detail(src_frame_id)
                if src_frame is None:
                    raise LookupError(f"Source frame {src_frame_id} not found")
                raw_date = src_frame["date_iso"]
                if not raw_date:
                    raise ValueError(
                        "Source frame does not have a date_iso to propagate"
                    )
                date_iso = _validate_iso_date(str(raw_date))
                default_source = "roll_propagated"
            elif "date_iso" in body:
                raw_date = body["date_iso"]
                if raw_date is None or str(raw_date).strip() == "":
                    date_iso = None
                    default_source = "none"
                else:
                    date_iso = _validate_iso_date(str(raw_date))
                    default_source = (
                        "roll_propagated"
                        if (folder is not None or action == "propagate_date")
                        else "manual"
                    )
            else:
                raise ValueError("'date_iso' or 'source_frame_id' is required")

            date_source = str(body.get("date_source") or default_source)
            if date_source not in _VALID_DATE_SOURCES:
                raise ValueError(f"Invalid date_source: {date_source!r}")
            only_undated = (
                _require_bool(body["only_undated"], "only_undated")
                if "only_undated" in body
                else False
            )
            affected_ids = self.repo.batch_update_frames(
                target_ids,
                date_iso=date_iso,
                set_date=True,
                date_source=date_source,
                date_ambiguous=False,
                only_undated=only_undated,
            )
        else:
            raise ValueError(f"Unsupported batch action: {action!r}")

        invalidate_thumbnails(self.paths, affected_ids)
        return json_response(
            {"updated_count": len(affected_ids), "frame_ids": affected_ids}
        )

    def _handle_source_frames(
        self, source_id: int, body: dict[str, Any]
    ) -> ApiResponse:
        src = self.repo.get_source_info(source_id)
        if src is None:
            raise LookupError(f"Source file {source_id} not found")

        proxy_rel = src["proxy_rel_path"]
        proxy_abs = (self.paths.data_dir / str(proxy_rel)) if proxy_rel else None
        arr = self.proxy_cache.get_source_image(
            source_id, proxy_abs, Path(str(src["abs_path_norm"]))
        )
        icc_raw = src["icc_bytes"]
        icc_bytes = bytes(icc_raw) if icc_raw is not None else None

        action = str(body.get("action") or "add").strip().lower()
        if action == "auto_resplit":
            old_ids = self.repo.get_source_frame_ids(source_id)
            force_split = (
                _require_bool(body["force_split"], "force_split")
                if "force_split" in body
                else True
            )
            geom_res = analyze_image_geometry(arr, force_split=force_split)
            payloads: list[FrameAnalysisPayload] = []
            for fg in geom_res.frames:
                state = detect_image_state(arr, fg, icc_bytes=icc_bytes)
                recipe = FrameRecipe(invert_negative=state.is_uninverted_neg)
                reasons = tuple(
                    dict.fromkeys([*fg.review_reasons, *state.review_reasons])
                )
                payloads.append(
                    FrameAnalysisPayload(
                        frame_index=fg.frame_index,
                        crop_x=fg.crop_x,
                        crop_y=fg.crop_y,
                        crop_w=fg.crop_w,
                        crop_h=fg.crop_h,
                        deskew_deg=fg.deskew_deg,
                        crop_confidence=fg.crop_confidence,
                        is_bw=state.is_bw,
                        is_uninverted_neg=state.is_uninverted_neg,
                        recipe_json=recipe.model_dump_json(),
                        needs_review=fg.needs_review or bool(reasons),
                        review_reasons=reasons,
                    )
                )
            applied = self.repo.apply_geometry_analysis(
                source_id,
                is_multiframe=geom_res.is_multiframe,
                frames=payloads,
            )
            if not applied:
                if self.repo.get_source_info(source_id) is None:
                    raise LookupError(f"Source file {source_id} not found")
                raise ValueError(f"Source file {source_id} is not active")
            new_ids = self.repo.get_source_frame_ids(source_id)
            removed_ids = list(set(old_ids) - set(new_ids))
            if removed_ids:
                invalidate_thumbnails(self.paths, removed_ids, evict_state=True)
            invalidate_thumbnails(self.paths, new_ids)
            if not new_ids:
                raise LookupError(f"Source file {source_id} not found")
            first_detail = self.repo.get_frame_detail(new_ids[0])
            if first_detail is None:
                raise LookupError(f"Source file {source_id} not found")
            return json_response(
                {
                    "source_file_id": source_id,
                    "is_multiframe": geom_res.is_multiframe,
                    "frames": first_detail["siblings"],
                }
            )

        if action != "add":
            raise ValueError(f"Unsupported source frames action: {action!r}")

        cx = _validate_unit_float(body.get("crop_x", 0.25), "crop_x")
        cy = _validate_unit_float(body.get("crop_y", 0.25), "crop_y")
        cw = _validate_unit_float(body.get("crop_w", 0.4), "crop_w")
        ch = _validate_unit_float(body.get("crop_h", 0.4), "crop_h")
        if cw < 0.02 or ch < 0.02:
            raise ValueError("crop_w and crop_h must be at least 0.02")
        if cx + cw > 1.0:
            cx = round(min(cx, 0.98), 6)
            cw = round(max(0.02, 1.0 - cx), 6)
        if cy + ch > 1.0:
            cy = round(min(cy, 0.98), 6)
            ch = round(max(0.02, 1.0 - cy), 6)

        deskew = _require_float(body.get("deskew_deg", 0.0), "deskew_deg")
        if deskew < -15.0 or deskew > 15.0:
            raise ValueError("deskew_deg must be within [-15.0, 15.0]")
        rot = _require_int(body.get("rotation_deg", 0), "rotation_deg")
        if rot not in _VALID_ROTATIONS:
            raise ValueError("rotation_deg must be one of 0, 90, 180, 270")

        fg = FrameGeometry(
            frame_index=0,
            crop_x=cx,
            crop_y=cy,
            crop_w=cw,
            crop_h=ch,
            deskew_deg=round(deskew, 3),
            rotation_deg=rot,
        )
        state = detect_image_state(arr, fg, icc_bytes=icc_bytes)
        recipe = FrameRecipe(invert_negative=state.is_uninverted_neg)

        detail = self.repo.add_virtual_frame(
            source_id,
            crop_x=cx,
            crop_y=cy,
            crop_w=cw,
            crop_h=ch,
            deskew_deg=round(deskew, 3),
            rotation_deg=rot,
            is_bw=state.is_bw,
            is_uninverted_neg=state.is_uninverted_neg,
            recipe_json=recipe.model_dump_json(),
        )
        invalidate_thumbnails(self.paths, [int(s["id"]) for s in detail["siblings"]])
        return json_response(
            {
                "frame": detail,
                "frames": detail["siblings"],
            },
            status=HTTPStatus.CREATED,
        )
