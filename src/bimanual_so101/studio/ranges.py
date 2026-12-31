"""RFC 7233 single-range byte serving helpers for MP4/GIF/PNG media files (read-only)."""

from __future__ import annotations

import mimetypes
import os
import re
from email.utils import formatdate
from pathlib import Path
from typing import Any

CHUNK_SIZE = 256 * 1024
_RANGE_RE = re.compile(r"^\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*$", re.IGNORECASE)

mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/mp4", ".m4v")
mimetypes.add_type("video/webm", ".webm")
mimetypes.add_type("image/gif", ".gif")
mimetypes.add_type("image/png", ".png")
mimetypes.add_type("image/svg+xml", ".svg")


class RangeNotSatisfiable(ValueError):
    """Raised when a syntactically valid ``Range`` header lies outside file bounds."""


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """Return inclusive ``(start, end)`` or ``None`` if absent/unparseable.

    Honours the first range of a multi-range header (browsers send single ranges for media).
    Raises :class:`RangeNotSatisfiable` for out-of-bounds byte ranges.
    """
    if not header:
        return None
    m = _RANGE_RE.match(header.split(",", 1)[0])
    if not m:
        return None
    s, e = m.group(1), m.group(2)
    if s == "" and e == "":
        return None
    if s == "":
        n = int(e)
        if n == 0 or size == 0:
            raise RangeNotSatisfiable(header)
        return max(0, size - n), size - 1
    start = int(s)
    end = int(e) if e != "" else size - 1
    if start >= size or start > end:
        raise RangeNotSatisfiable(header)
    return start, min(end, size - 1)


def send_range_file(handler: Any, path: Path, *, head_only: bool = False) -> None:
    """Stream ``path`` to a stdlib ``BaseHTTPRequestHandler`` with RFC 7233 Range support."""
    st = os.stat(path)
    size = st.st_size
    etag = f'"{st.st_ino:x}-{int(st.st_mtime_ns):x}-{size:x}"'
    last_mod = formatdate(st.st_mtime, usegmt=True)
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"

    range_header = handler.headers.get("Range", "") or ""
    if_range = handler.headers.get("If-Range")
    if if_range and if_range not in (etag, last_mod):
        range_header = ""

    try:
        rng = parse_range(range_header, size)
    except RangeNotSatisfiable:
        handler.send_response(416)
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Range", f"bytes */{size}")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return

    if rng is None:
        start, length = 0, size
        handler.send_response(200)
    else:
        start, end = rng
        length = end - start + 1
        handler.send_response(206)
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")

    handler.send_header("Content-Type", media_type)
    handler.send_header("Content-Length", str(length))
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("ETag", etag)
    handler.send_header("Last-Modified", last_mod)
    handler.send_header("Cache-Control", "private, max-age=3600")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()

    if head_only or length == 0:
        return
    with path.open("rb") as fh:
        fh.seek(start)
        remaining = length
        while remaining > 0:
            chunk = fh.read(min(CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            handler.wfile.write(chunk)
