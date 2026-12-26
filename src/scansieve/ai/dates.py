"""Quartz camera date-stamp parsing and roll-level format disambiguation."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from scansieve.db.repository import CatalogRepository

DEFAULT_CONFIDENCE_THRESHOLD = 0.80
MAX_ROLL_DATE_SPAN_DAYS = 366
REVIEW_REASON_AMBIGUOUS_DATE = "ambiguous_date"

_DATE_TOKEN_RE = re.compile(r"('?)(\d{1,4})")


@dataclass(frozen=True, slots=True)
class _DateToken:
    value: int
    has_apostrophe: bool
    digits: int


def expand_two_digit_year(year_val: int) -> int | None:
    """Expand 2-digit film-era year to 4-digit year (00..69 -> 20xx, 70..99 -> 19xx)."""
    if 1900 <= year_val <= 2099:
        return year_val
    if 0 <= year_val <= 99:
        if year_val >= 70:
            return 1900 + year_val
        return 2000 + year_val
    return None


def is_valid_calendar_date(
    year: int | None, month: int | None, day: int | None
) -> bool:
    """Return True if (year, month, day) represents a plausible valid calendar date."""
    if year is None or month is None or day is None:
        return False
    if year < 1950 or year > 2099:
        return False
    try:
        dt.date(year, month, day)
        return True
    except ValueError:
        return False


def _tokenize_raw_date(raw_text: str) -> list[_DateToken]:
    tokens: list[_DateToken] = []
    for apos, num_str in _DATE_TOKEN_RE.findall(raw_text):
        tokens.append(
            _DateToken(
                value=int(num_str),
                has_apostrophe=bool(apos),
                digits=len(num_str),
            )
        )
    return tokens


def infer_date_candidates(raw_text: str | None) -> dict[str, dt.date]:
    """Infer all valid calendar interpretations keyed by format ('YY_MM_DD', 'YY_DD_MM', 'MM_DD_YY', 'DD_MM_YY')."""
    if not raw_text:
        return {}
    tokens = _tokenize_raw_date(raw_text)
    if len(tokens) != 3:
        return {}

    t0, t1, t2 = tokens
    candidates: dict[str, dt.date] = {}

    t0_forced_year = t0.has_apostrophe or t0.digits == 4 or t0.value > 31
    t2_forced_year = t2.has_apostrophe or t2.digits == 4 or t2.value > 31

    if not t2_forced_year:
        y0 = expand_two_digit_year(t0.value)
        if y0 is not None:
            if is_valid_calendar_date(y0, t1.value, t2.value):
                candidates["YY_MM_DD"] = dt.date(y0, t1.value, t2.value)
            if is_valid_calendar_date(y0, t2.value, t1.value) and t1.value != t2.value:
                if (t1.value <= 12 and t2.value <= 12) or "YY_MM_DD" not in candidates:
                    candidates["YY_DD_MM"] = dt.date(y0, t2.value, t1.value)

    if not t0_forced_year:
        y2 = expand_two_digit_year(t2.value)
        if y2 is not None:
            if is_valid_calendar_date(y2, t0.value, t1.value):
                candidates["MM_DD_YY"] = dt.date(y2, t0.value, t1.value)
            if is_valid_calendar_date(y2, t1.value, t0.value):
                candidates["DD_MM_YY"] = dt.date(y2, t1.value, t0.value)

    return candidates


def _resolve_single_frame_date(
    *,
    has_date_stamp: bool,
    raw_date_text: str | None,
    parsed_year: int | None,
    parsed_month: int | None,
    parsed_day: int | None,
    model_ambiguous: bool,
    preferred_format: str = "auto",
) -> tuple[str | None, bool, str | None]:
    """Validate and resolve a single frame's date without roll context.

    Returns ``(date_iso, date_ambiguous, inferred_format_tag)``.
    """
    if not has_date_stamp:
        return None, False, None

    candidates = infer_date_candidates(raw_date_text)
    if candidates:
        if preferred_format != "auto" and preferred_format in candidates:
            return candidates[preferred_format].isoformat(), False, preferred_format

        primary_keys = [k for k in candidates if k != "YY_DD_MM"]
        unique_dates = set(candidates.values())
        if len(candidates) == 1 or len(unique_dates) == 1:
            fmt, d = next(iter(candidates.items()))
            return d.isoformat(), False, fmt

        if not model_ambiguous and len(primary_keys) == 1 and "YY_MM_DD" in candidates:
            return candidates["YY_MM_DD"].isoformat(), False, "YY_MM_DD"

        norm_parsed_y = (
            expand_two_digit_year(parsed_year) if parsed_year is not None else None
        )
        if is_valid_calendar_date(norm_parsed_y, parsed_month, parsed_day):
            tentative = dt.date(int(norm_parsed_y), int(parsed_month), int(parsed_day))  # type: ignore[arg-type]
            for cand in candidates.values():
                if cand == tentative:
                    return tentative.isoformat(), True, None
        first_date = next(iter(candidates.values()))
        return first_date.isoformat(), True, None

    if parsed_year is not None or parsed_month is not None or parsed_day is not None:
        norm_y = expand_two_digit_year(parsed_year) if parsed_year is not None else None
        if is_valid_calendar_date(norm_y, parsed_month, parsed_day):
            iso = dt.date(int(norm_y), int(parsed_month), int(parsed_day)).isoformat()  # type: ignore[arg-type]
            return iso, bool(model_ambiguous), None
        return None, True, None

    return None, True, None


def disambiguate_roll_dates(
    repo: CatalogRepository,
    folder_keys: set[tuple[int, str]],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> int:
    """Disambiguate ambiguous quartz dates per folder (roll) and flag >12-month jumps."""
    if not folder_keys:
        return 0

    rows = repo.list_active_frames_in_folders(folder_keys)
    by_folder: dict[tuple[int, str], list[Any]] = {}
    for row in rows:
        rel_path = str(row["rel_path"])
        idx = rel_path.rfind("/")
        folder = rel_path[:idx] if idx >= 0 else ""
        by_folder.setdefault((int(row["root_id"]), folder), []).append(row)

    resolved_count = 0
    for folder_rows in by_folder.values():
        format_votes: Counter[str] = Counter()
        for row in folder_rows:
            if str(row["date_source"]) not in ("vlm", "roll_propagated"):
                continue
            raw_text = row["date_raw_text"]
            cands = infer_date_candidates(raw_text)
            if not cands:
                continue
            primary = [k for k in cands if k != "YY_DD_MM"]
            if len(cands) == 1:
                format_votes[next(iter(cands))] += 1
            elif (
                len(primary) == 1
                and "YY_MM_DD" in cands
                and not bool(row["date_ambiguous"])
            ):
                format_votes["YY_MM_DD"] += 1

        dominant_fmt: str | None = None
        if len(format_votes) == 1:
            dominant_fmt = next(iter(format_votes))

        effective_dates: dict[int, dt.date] = {}
        pending_updates: dict[int, dict[str, Any]] = {}

        for row in folder_rows:
            fid = int(row["id"])
            raw_text = row["date_raw_text"]
            cur_iso = row["date_iso"]
            cur_source = str(row["date_source"] or "")
            cur_ambig = bool(row["date_ambiguous"])
            cur_conf = float(row["date_confidence"])

            if (
                cur_source != "manual"
                and cur_ambig
                and raw_text
                and dominant_fmt is not None
            ):
                cands = infer_date_candidates(raw_text)
                if dominant_fmt in cands:
                    resolved_dt = cands[dominant_fmt]
                    effective_dates[fid] = resolved_dt
                    try:
                        reasons = [
                            str(r)
                            for r in json.loads(row["review_reasons_json"] or "[]")
                        ]
                    except (TypeError, json.JSONDecodeError):
                        reasons = []
                    new_reasons = [
                        r for r in reasons if r != REVIEW_REASON_AMBIGUOUS_DATE
                    ]
                    if (
                        cur_conf < confidence_threshold
                        and REVIEW_REASON_AMBIGUOUS_DATE not in new_reasons
                    ):
                        new_reasons.append(REVIEW_REASON_AMBIGUOUS_DATE)
                    note_suffix = f"Resolved {dominant_fmt} from roll"
                    existing_note = row["vlm_notes"]
                    new_note = (
                        f"{existing_note}; {note_suffix}"
                        if existing_note
                        else note_suffix
                    )
                    pending_updates[fid] = {
                        "date_iso": resolved_dt.isoformat(),
                        "date_source": "roll_propagated",
                        "date_ambiguous": False,
                        "needs_review": bool(new_reasons),
                        "review_reasons": new_reasons,
                        "vlm_notes": new_note,
                    }
                    resolved_count += 1
                    continue

            if cur_iso:
                try:
                    effective_dates[fid] = dt.date.fromisoformat(str(cur_iso))
                except ValueError:
                    pass

        if len(effective_dates) >= 2:
            ordinals = sorted(d.toordinal() for d in effective_dates.values())
            if len(ordinals) == 2:
                jump_ids = (
                    set(effective_dates.keys())
                    if (ordinals[1] - ordinals[0]) > MAX_ROLL_DATE_SPAN_DAYS
                    else set()
                )
            else:
                mid = len(ordinals) // 2
                median_ord = (
                    ordinals[mid]
                    if len(ordinals) % 2 == 1
                    else (ordinals[mid - 1] + ordinals[mid]) // 2
                )
                jump_ids = {
                    fid
                    for fid, eff_dt in effective_dates.items()
                    if abs(eff_dt.toordinal() - median_ord) > MAX_ROLL_DATE_SPAN_DAYS
                }

            for row in folder_rows:
                fid = int(row["id"])
                if str(row["date_source"] or "") == "manual":
                    continue
                eff_dt = effective_dates.get(fid)
                if eff_dt is None or fid not in jump_ids:
                    continue
                if fid in pending_updates:
                    upd = pending_updates[fid]
                    reasons = list(upd["review_reasons"])
                    if REVIEW_REASON_AMBIGUOUS_DATE not in reasons:
                        reasons.append(REVIEW_REASON_AMBIGUOUS_DATE)
                    upd["date_ambiguous"] = True
                    upd["needs_review"] = True
                    upd["review_reasons"] = reasons
                    resolved_count = max(0, resolved_count - 1)
                else:
                    try:
                        reasons = [
                            str(r)
                            for r in json.loads(row["review_reasons_json"] or "[]")
                        ]
                    except (TypeError, json.JSONDecodeError):
                        reasons = []
                    if REVIEW_REASON_AMBIGUOUS_DATE not in reasons:
                        reasons.append(REVIEW_REASON_AMBIGUOUS_DATE)
                    pending_updates[fid] = {
                        "date_iso": eff_dt.isoformat(),
                        "date_source": str(row["date_source"]),
                        "date_ambiguous": True,
                        "needs_review": True,
                        "review_reasons": reasons,
                        "vlm_notes": row["vlm_notes"],
                    }

        revs_by_id = {int(r["id"]): int(r["revision"]) for r in folder_rows}
        for fid, upd in pending_updates.items():
            updated = repo.update_frame_roll_date(
                fid,
                date_iso=upd["date_iso"],
                date_source=upd["date_source"],
                date_ambiguous=upd["date_ambiguous"],
                needs_review=upd["needs_review"],
                review_reasons=upd["review_reasons"],
                vlm_notes=upd.get("vlm_notes"),
                expected_revision=revs_by_id.get(fid),
            )
            if not updated and not upd["date_ambiguous"]:
                resolved_count = max(0, resolved_count - 1)

    return resolved_count
