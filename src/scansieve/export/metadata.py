"""EXIF, TIFF IFD, and XMP provenance writer with ExifTool + pure-Python fallback."""

from __future__ import annotations

import html
import logging
import os
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from scansieve import __version__

logger = logging.getLogger(__name__)

_FULL_ISO_DATE_RE = re.compile(
    r"^\s*(\d{4})-(\d{2})-(\d{2})(?:[T\s]+(\d{2}):(\d{2}):(\d{2}))?\s*$"
)
_PARTIAL_ISO_DATE_RE = re.compile(r"^\s*(\d{4})(?:-(\d{2}))?\s*$")
_EXIF_IFD_TAG = 34665
_EXIF_DATETIME_ORIGINAL = 36867
_EXIF_CREATE_DATE = 36868
_EXIF_USER_COMMENT = 37510
_XML_ILLEGAL_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_ARGFILE_WS_RE = re.compile(r"[\r\n\t]+")
_ARGFILE_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _sanitize_xml_text(value: str) -> str:
    """Strip control characters illegal in XML 1.0 text/attributes."""
    return _XML_ILLEGAL_CTRL_RE.sub("", value)


def _sanitize_argfile_value(
    value: str, field_name: str, *, reject_newlines: bool = False
) -> str:
    """Ensure a value written into ExifTool's line-delimited -@ argfile stays strictly single-line."""
    if reject_newlines:
        if any(ch in value for ch in ("\r", "\n", "\x00")):
            raise ValueError(
                f"Unsafe control character or newline in ExifTool {field_name}: {value!r}"
            )
        return value
    cleaned = _ARGFILE_WS_RE.sub(" ", value)
    cleaned = _ARGFILE_CTRL_RE.sub("", cleaned).strip()
    return cleaned


@dataclass(frozen=True, slots=True)
class FrameExportMetadata:
    """Standardized provenance and date metadata written to exported masters & viewing copies."""

    date_iso: str | None = None
    scan_datetime: str | None = None
    scanner_make: str | None = None
    scanner_model: str | None = None
    scanner_software: str | None = None
    source_rel_path: str = ""
    frame_index: int = 0
    frame_count: int = 1
    is_multiframe: bool = False
    dpi_x: float | None = None
    dpi_y: float | None = None
    record_source_provenance: bool = True


def find_exiftool() -> str | None:
    """Locate exiftool on PATH when installed."""
    return shutil.which("exiftool")


def format_exif_datetime(
    raw_iso: str | None, *, default_time: str = "12:00:00"
) -> str | None:
    """Convert full YYYY-MM-DD[THH:MM:SS] into EXIF 'YYYY:MM:DD HH:MM:SS' format."""
    if not raw_iso or not raw_iso.strip():
        return None
    m = _FULL_ISO_DATE_RE.match(raw_iso)
    if not m:
        return None
    year, month, day, hh, mm, ss = m.groups()
    if hh is not None and mm is not None and ss is not None:
        return f"{year}:{month}:{day} {hh}:{mm}:{ss}"
    return f"{year}:{month}:{day} {default_time}"


def build_software_string(scanner_software: str | None) -> str:
    """Append ScanSieve version to original scanner software without erasing provenance."""
    tag = f"ScanSieve {__version__}"
    clean = (scanner_software or "").strip()
    if not clean:
        return tag
    if tag.lower() in clean.lower():
        return clean
    if "scansieve" in clean.lower():
        return clean
    return f"{clean}; {tag}"


def build_provenance_comment(meta: FrameExportMetadata) -> str | None:
    """Build archival traceability string recording source relative path and frame index."""
    if not meta.record_source_provenance:
        return None
    rel = meta.source_rel_path.replace("\\", "/").strip()
    if not rel:
        return f"ScanSieve {__version__} frame={meta.frame_index + 1}"
    return f"ScanSieve source={rel}#frame={meta.frame_index + 1}"


def build_xmp_packet(meta: FrameExportMetadata) -> bytes:
    """Build a compact UTF-8 XMP RDF packet preserving scan timestamp and source provenance."""
    attrs: list[str] = []
    software = _sanitize_xml_text(build_software_string(meta.scanner_software))
    attrs.append(f'xmp:CreatorTool="{html.escape(software, quote=True)}"')
    if meta.scan_datetime and meta.scan_datetime.strip():
        attrs.append(
            f'xmp:CreateDate="{html.escape(_sanitize_xml_text(meta.scan_datetime.strip()), quote=True)}"'
        )
    if meta.date_iso and meta.date_iso.strip():
        clean_photo_date = _sanitize_xml_text(meta.date_iso.strip())
        attrs.append(
            f'photoshop:DateCreated="{html.escape(clean_photo_date, quote=True)}"'
        )
        attrs.append(
            f'scansieve:PhotoDate="{html.escape(clean_photo_date, quote=True)}"'
        )
    if meta.scanner_make:
        attrs.append(
            f'tiff:Make="{html.escape(_sanitize_xml_text(meta.scanner_make.strip()), quote=True)}"'
        )
    if meta.scanner_model:
        attrs.append(
            f'tiff:Model="{html.escape(_sanitize_xml_text(meta.scanner_model.strip()), quote=True)}"'
        )

    extra_elems: list[str] = []
    if meta.record_source_provenance:
        prov = build_provenance_comment(meta)
        if prov:
            extra_elems.append(
                f"<dc:source>{html.escape(_sanitize_xml_text(prov))}</dc:source>"
            )
        rel_clean = _sanitize_xml_text(meta.source_rel_path.replace(chr(92), "/"))
        extra_elems.append(
            f"<scansieve:SourceRelPath>{html.escape(rel_clean)}</scansieve:SourceRelPath>"
        )
        extra_elems.append(
            f"<scansieve:FrameIndex>{int(meta.frame_index)}</scansieve:FrameIndex>"
        )

    body_xml = "".join(extra_elems)
    packet = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
        'xmlns:tiff="http://ns.adobe.com/tiff/1.0/" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:scansieve="https://scansieve.org/ns/1.0/" '
        + " ".join(attrs)
        + (f">{body_xml}</rdf:Description>" if body_xml else "/>")
        + "</rdf:RDF>"
        "</x:xmpmeta>"
        '<?xpacket end="w"?>'
    )
    return packet.encode("utf-8")


def _format_exif_date_or_partial(
    raw_iso: str | None, *, default_time: str = "12:00:00"
) -> str | None:
    full = format_exif_datetime(raw_iso, default_time=default_time)
    if full is not None:
        return full
    if not raw_iso or not raw_iso.strip():
        return None
    pm = _PARTIAL_ISO_DATE_RE.match(raw_iso)
    if not pm:
        return None
    y_part, m_part = pm.groups()
    return f"{y_part}:{m_part}" if m_part else y_part


def _encode_exif_user_comment(text: str, *, little_endian: bool) -> bytes:
    if text.isascii():
        return b"ASCII\x00\x00\x00" + text.encode("ascii")
    encoding = "utf-16-le" if little_endian else "utf-16-be"
    return b"UNICODE\x00" + text.encode(encoding)


def build_pillow_exif_bytes(meta: FrameExportMetadata) -> bytes:
    """Build standard EXIF bytes for JPEG/AVIF/WebP viewing copies using Pillow (big-endian MM)."""
    exif = Image.Exif()
    if meta.scanner_make:
        exif[271] = meta.scanner_make.strip()
    if meta.scanner_model:
        exif[272] = meta.scanner_model.strip()
    exif[305] = build_software_string(meta.scanner_software)

    scan_dt_exif = format_exif_datetime(meta.scan_datetime, default_time="12:00:00")
    if scan_dt_exif:
        exif[306] = scan_dt_exif

    exif_ifd = exif.get_ifd(0x8769)
    photo_dt_exif = _format_exif_date_or_partial(meta.date_iso, default_time="12:00:00")
    if photo_dt_exif:
        exif_ifd[_EXIF_DATETIME_ORIGINAL] = photo_dt_exif
    if scan_dt_exif:
        exif_ifd[_EXIF_CREATE_DATE] = scan_dt_exif

    prov = build_provenance_comment(meta)
    if prov:
        exif_ifd[_EXIF_USER_COMMENT] = _encode_exif_user_comment(
            prov, little_endian=False
        )

    return exif.tobytes()


def append_tiff_exif_ifd(tiff_path: Path, meta: FrameExportMetadata) -> bool:
    """Append a classic little-endian TIFF ExifIFD (Tag 34665) in-place without reading the whole file."""
    photo_dt_exif = _format_exif_date_or_partial(meta.date_iso, default_time="12:00:00")
    scan_dt_exif = format_exif_datetime(meta.scan_datetime, default_time="12:00:00")
    prov = build_provenance_comment(meta)

    exif_entries: list[tuple[int, int, int, bytes]] = []
    if photo_dt_exif:
        val = photo_dt_exif.encode("ascii") + b"\x00"
        exif_entries.append((_EXIF_DATETIME_ORIGINAL, 2, len(val), val))
    if scan_dt_exif:
        val = scan_dt_exif.encode("ascii") + b"\x00"
        exif_entries.append((_EXIF_CREATE_DATE, 2, len(val), val))
    if prov:
        val = _encode_exif_user_comment(prov, little_endian=True)
        exif_entries.append((_EXIF_USER_COMMENT, 7, len(val), val))

    if not exif_entries:
        return False

    with tiff_path.open("r+b") as fh:
        file_size = fh.seek(0, os.SEEK_END)
        if file_size < 16:
            return False
        if file_size > 0xFFFF0000:
            logger.warning(
                "Skipping classic TIFF ExifIFD append on >4 GiB file: %s",
                tiff_path.name,
            )
            return False

        fh.seek(0)
        header = fh.read(8)
        if header[:4] != b"II\x2a\x00":
            logger.warning(
                "Skipping classic LE TIFF ExifIFD append on non-classic header: %s",
                tiff_path.name,
            )
            return False

        ifd0_off = struct.unpack_from("<I", header, 4)[0]
        if ifd0_off + 2 > file_size:
            return False
        fh.seek(ifd0_off)
        count_bytes = fh.read(2)
        if len(count_bytes) != 2:
            return False
        entry_count = struct.unpack("<H", count_bytes)[0]
        ifd0_body_len = entry_count * 12 + 4
        if ifd0_off + 2 + ifd0_body_len > file_size:
            return False
        ifd0_body = fh.read(ifd0_body_len)
        if len(ifd0_body) != ifd0_body_len:
            return False

        existing_entries: list[tuple[int, bytes]] = []
        for i in range(entry_count):
            e = ifd0_body[i * 12 : (i + 1) * 12]
            tag_id = struct.unpack_from("<H", e, 0)[0]
            if tag_id != _EXIF_IFD_TAG:
                existing_entries.append((tag_id, e))
        next_ifd = struct.unpack_from("<I", ifd0_body, entry_count * 12)[0]

        tail_buf = bytearray()
        cursor = file_size
        if cursor % 2:
            tail_buf.append(0)
            cursor += 1
        exif_ifd_off = cursor
        exif_entries.sort(key=lambda item: item[0])
        val_cursor = exif_ifd_off + 2 + len(exif_entries) * 12 + 4

        exif_block = bytearray(struct.pack("<H", len(exif_entries)))
        exif_values = bytearray()
        for tag_id, field_type, count, payload in exif_entries:
            if len(payload) <= 4:
                padded4 = payload.ljust(4, b"\x00")
                exif_block.extend(
                    struct.pack("<HHI", tag_id, field_type, count) + padded4
                )
            else:
                exif_block.extend(
                    struct.pack(
                        "<HHII",
                        tag_id,
                        field_type,
                        count,
                        val_cursor + len(exif_values),
                    )
                )
                exif_values.extend(payload)
                if len(exif_values) % 2:
                    exif_values.append(0)
        exif_block.extend(struct.pack("<I", 0))
        tail_buf.extend(exif_block)
        tail_buf.extend(exif_values)

        if (file_size + len(tail_buf)) % 2:
            tail_buf.append(0)
        new_ifd0_off = file_size + len(tail_buf)
        if new_ifd0_off > 0xFFFF0000:
            logger.warning(
                "Skipping ExifIFD append; offset exceeds 32-bit classic TIFF limit: %s",
                tiff_path.name,
            )
            return False

        existing_entries.append(
            (_EXIF_IFD_TAG, struct.pack("<HHII", _EXIF_IFD_TAG, 4, 1, exif_ifd_off))
        )
        existing_entries.sort(key=lambda item: item[0])

        tail_buf.extend(struct.pack("<H", len(existing_entries)))
        for _, entry_bytes in existing_entries:
            tail_buf.extend(entry_bytes)
        tail_buf.extend(struct.pack("<I", next_ifd))

        fh.seek(0, os.SEEK_END)
        fh.write(tail_buf)
        fh.seek(4)
        fh.write(struct.pack("<I", new_ifd0_off))
    return True


def apply_exiftool_metadata(
    target_path: Path, meta: FrameExportMetadata, exiftool_bin: str
) -> None:
    """Run exiftool on a staged output file via a UTF-8 argfile for Unicode safety."""
    import tempfile

    arg_lines: list[str] = [
        "-overwrite_original",
        "-q",
        "-q",
        "-charset",
        "utf8",
        "-charset",
        "filename=utf8",
    ]

    photo_raw = (
        _sanitize_argfile_value(meta.date_iso, "date_iso")
        if meta.date_iso and meta.date_iso.strip()
        else None
    )
    if photo_raw:
        photo_dt = format_exif_datetime(photo_raw, default_time="12:00:00")
        if photo_dt:
            arg_lines.append(f"-EXIF:DateTimeOriginal={photo_dt}")
        else:
            pm = _PARTIAL_ISO_DATE_RE.match(photo_raw)
            if pm:
                y_part, m_part = pm.groups()
                partial_exif = f"{y_part}:{m_part}" if m_part else y_part
                arg_lines.append(f"-EXIF:DateTimeOriginal={partial_exif}")
            else:
                arg_lines.append(f"-EXIF:DateTimeOriginal={photo_raw}")
        arg_lines.append(f"-XMP-photoshop:DateCreated={photo_raw}")

    if meta.scan_datetime and meta.scan_datetime.strip():
        scan_clean = _sanitize_argfile_value(meta.scan_datetime, "scan_datetime")
        if scan_clean:
            scan_exif = format_exif_datetime(scan_clean, default_time="12:00:00")
            if scan_exif:
                arg_lines.append(f"-EXIF:CreateDate={scan_exif}")
            arg_lines.append(f"-XMP-xmp:CreateDate={scan_clean}")

    if meta.scanner_make:
        make_clean = _sanitize_argfile_value(meta.scanner_make, "scanner_make")
        if make_clean:
            arg_lines.append(f"-Make={make_clean}")
    if meta.scanner_model:
        model_clean = _sanitize_argfile_value(meta.scanner_model, "scanner_model")
        if model_clean:
            arg_lines.append(f"-Model={model_clean}")
    sw_clean = _sanitize_argfile_value(
        build_software_string(meta.scanner_software), "software"
    )
    if sw_clean:
        arg_lines.append(f"-Software={sw_clean}")

    prov = build_provenance_comment(meta)
    if prov:
        prov_clean = _sanitize_argfile_value(prov, "provenance")
        if prov_clean:
            arg_lines.append(f"-EXIF:UserComment={prov_clean}")
            arg_lines.append(f"-XMP-dc:Source={prov_clean}")

    safe_target = _sanitize_argfile_value(
        str(target_path), "target_path", reject_newlines=True
    )
    if safe_target.startswith("#"):
        safe_target = str(target_path.resolve())
        safe_target = _sanitize_argfile_value(
            safe_target, "target_path", reject_newlines=True
        )
    arg_lines.append("--")
    arg_lines.append(safe_target)

    if any(ch in line for line in arg_lines for ch in ("\r", "\n", "\x00")):
        raise ValueError(
            "ExifTool argfile line contains forbidden newline or NUL character"
        )

    argfile_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix="scansieve_exiftool_",
            suffix=".args",
            delete=False,
        ) as fh:
            fh.write("\n".join(arg_lines) + "\n")
            argfile_path = Path(fh.name)

        proc = subprocess.run(
            [exiftool_bin, "-@", str(argfile_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            raise RuntimeError(f"exiftool failed on {target_path.name}: {err}")
    finally:
        if argfile_path is not None:
            argfile_path.unlink(missing_ok=True)
