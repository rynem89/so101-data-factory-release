"""Lightweight, read-only HTTP server for Eval Studio v3 (Python 3.12 stdlib only).

Security invariants:
  - Strictly ``GET`` and ``HEAD`` only (all mutating methods return ``405 Method Not Allowed``).
  - Every served file and media stream passes :func:`resolve_jailed` (blocks ``..``, NUL bytes,
    symlinks escaping configured roots, and disallowed suffixes).
  - Never writes to any scanned directory.
"""

from __future__ import annotations

import json
import mimetypes
import socket
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .exporter import export_standalone_html, render_markdown_leaderboard
from .pathjail import DataRoot, PathJailError, resolve_jailed
from .ranges import send_range_file
from .scanner import MEDIA_SUFFIXES, EvalRun, scan_sources

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_SUFFIXES: tuple[str, ...] = (".html", ".css", ".js", ".svg", ".png", ".ico")


def _detect_lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            return ip if ip and not ip.startswith("127.") else None
    except OSError:
        return None


class StudioState:
    """Thread-safe read-only catalog state backed by explicitly configured roots."""

    def __init__(
        self,
        runs_dirs: list[Path],
        videos_dirs: list[Path],
        *,
        host: str = "127.0.0.1",
        port: int = 8420,
    ) -> None:
        self.runs_roots: list[DataRoot] = [
            DataRoot.from_path(f"runs-{i}", "runs", p, label=str(p.name or p))
            for i, p in enumerate(runs_dirs)
        ]
        self.videos_roots: list[DataRoot] = [
            DataRoot.from_path(f"videos-{i}", "videos", p, label=str(p.name or p))
            for i, p in enumerate(videos_dirs)
        ]
        self.host = host
        self.port = port
        self.runs: list[EvalRun] = []
        self.videos: list[dict[str, Any]] = []
        self.scanned_at: str = ""
        self.rescan()

    def rescan(self) -> None:
        self.runs, self.videos = scan_sources(self.runs_roots, self.videos_roots)
        self.scanned_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    def available_subdirs(self) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for root in self.runs_roots:
            if not root.path.is_dir():
                continue
            out.append({"root_id": root.id, "rel": ".", "label": str(root.path)})
            for child in sorted(root.path.iterdir()):
                if child.is_dir() and not child.is_symlink() and not child.name.startswith(".") and child.name != "schema":
                    out.append({"root_id": root.id, "rel": child.name, "label": f"{root.label}/{child.name}"})
        return out

    def filter_runs(
        self,
        *,
        locked40_only: bool = True,
        champions_only: bool = False,
        root_id: str | None = None,
        subdir: str | None = None,
    ) -> list[EvalRun]:
        res = list(self.runs)
        if root_id:
            res = [r for r in res if r.source_root_id == root_id]
        if subdir and subdir not in (".", ""):
            norm = subdir.strip("/").replace("\\", "/")
            res = [r for r in res if r.source_file == norm or r.source_file.startswith(norm + "/")]
        if locked40_only:
            res = [r for r in res if r.is_locked40]
        if champions_only:
            res = [r for r in res if r.is_champion]
        return res

    def sources_payload(self, *, active_subdir: str = ".") -> dict[str, Any]:
        locked_cnt = sum(1 for r in self.runs if r.is_locked40)
        lan_ip = _detect_lan_ip() if self.host == "0.0.0.0" else None
        local_url = f"http://127.0.0.1:{self.port}"
        lan_url = f"http://{lan_ip}:{self.port}" if lan_ip else None
        return {
            "read_only": True,
            "version": "3.1",
            "scanned_at": self.scanned_at,
            "runs_roots": [r.to_dict() for r in self.runs_roots],
            "videos_roots": [r.to_dict() for r in self.videos_roots],
            "active_runs_dir": ", ".join(str(r.path) for r in self.runs_roots),
            "active_videos_dir": ", ".join(str(r.path) for r in self.videos_roots) or "(none)",
            "active_subdir": active_subdir,
            "available_subdirs": self.available_subdirs(),
            "locked40_count": locked_cnt,
            "total_runs_count": len(self.runs),
            "video_count": len(self.videos),
            "local_url": local_url,
            "lan_url": lan_url,
        }


def _make_handler(state: StudioState) -> type[BaseHTTPRequestHandler]:
    static_root = DataRoot.from_path("static", "static", STATIC_DIR, label="static")

    class _Handler(BaseHTTPRequestHandler):
        server_version = "SO101EvalStudio/3.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def _send_json(self, code: int, payload: Any, *, head_only: bool = False) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(raw)

        def _send_bytes(
            self,
            code: int,
            raw: bytes,
            content_type: str,
            *,
            head_only: bool = False,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if not head_only:
                self.wfile.write(raw)

        def _method_not_allowed(self) -> None:
            raw = json.dumps({"error": "read-only server; only GET and HEAD are allowed"}).encode("utf-8")
            self._send_bytes(
                405,
                raw,
                "application/json; charset=utf-8",
                extra_headers={"Allow": "GET, HEAD"},
            )

        def do_POST(self) -> None:  # noqa: N802
            self._method_not_allowed()

        def do_PUT(self) -> None:  # noqa: N802
            self._method_not_allowed()

        def do_DELETE(self) -> None:  # noqa: N802
            self._method_not_allowed()

        def do_PATCH(self) -> None:  # noqa: N802
            self._method_not_allowed()

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._method_not_allowed()

        def do_HEAD(self) -> None:  # noqa: N802
            self._dispatch(head_only=True)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch(head_only=False)

        def _dispatch(self, *, head_only: bool) -> None:
            parsed = urlparse(self.path)
            route = unquote(parsed.path)
            qs = parse_qs(parsed.query)

            if route == "/" or route == "/index.html":
                fp = resolve_jailed("index.html", [static_root], allowed_suffixes=STATIC_SUFFIXES)
                self._send_bytes(200, fp.read_bytes(), "text/html; charset=utf-8", head_only=head_only)
                return

            if route.startswith("/static/"):
                rel = route[len("/static/"):]
                try:
                    fp = resolve_jailed(rel, [static_root], allowed_suffixes=STATIC_SUFFIXES)
                except PathJailError as exc:
                    self._send_json(403, {"error": str(exc)}, head_only=head_only)
                    return
                except FileNotFoundError:
                    self._send_json(404, {"error": "static asset not found"}, head_only=head_only)
                    return
                ctype = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype == "application/javascript":
                    ctype += "; charset=utf-8"
                self._send_bytes(200, fp.read_bytes(), ctype, head_only=head_only)
                return

            if route == "/api/health":
                self._send_json(200, {"ok": True, "version": "3.1", "read_only": True}, head_only=head_only)
                return

            if route == "/api/sources":
                if qs.get("rescan", ["0"])[0] == "1":
                    state.rescan()
                subdir = qs.get("subdir", ["."])[0]
                if subdir not in (".", ""):
                    try:
                        resolve_jailed(subdir, state.runs_roots, must_exist=True, allow_dir=True)
                    except PathJailError as exc:
                        self._send_json(403, {"error": str(exc)}, head_only=head_only)
                        return
                    except FileNotFoundError:
                        self._send_json(404, {"error": f"subdir not found: {subdir}"}, head_only=head_only)
                        return
                self._send_json(200, state.sources_payload(active_subdir=subdir), head_only=head_only)
                return

            if route == "/api/runs":
                if qs.get("rescan", ["0"])[0] == "1":
                    state.rescan()
                locked40_only = qs.get("locked40_only", ["1"])[0] != "0"
                champions_only = qs.get("champions_only", ["0"])[0] == "1"
                root_id = qs.get("root", [None])[0]
                subdir = qs.get("subdir", [None])[0]
                if subdir and subdir not in (".", ""):
                    try:
                        resolve_jailed(subdir, state.runs_roots, must_exist=True, allow_dir=True)
                    except PathJailError as exc:
                        self._send_json(403, {"error": str(exc)}, head_only=head_only)
                        return
                    except FileNotFoundError:
                        self._send_json(404, {"error": "subdir not found"}, head_only=head_only)
                        return
                runs = state.filter_runs(
                    locked40_only=locked40_only,
                    champions_only=champions_only,
                    root_id=root_id,
                    subdir=subdir,
                )
                self._send_json(
                    200,
                    {
                        "runs": [r.to_dict() for r in runs],
                        "count": len(runs),
                        "locked40_only": locked40_only,
                        "champions_only": champions_only,
                    },
                    head_only=head_only,
                )
                return

            if route.startswith("/api/runs/"):
                run_id = route[len("/api/runs/"):]
                match = next((r for r in state.runs if r.id == run_id), None)
                if match is None:
                    self._send_json(404, {"error": f"run not found: {run_id}"}, head_only=head_only)
                    return
                self._send_json(200, match.to_dict(), head_only=head_only)
                return

            if route == "/api/compare":
                raw_ids = qs.get("ids", [""])[0]
                ids = [x.strip() for x in raw_ids.split(",") if x.strip()][:4]
                by_id = {r.id: r for r in state.runs}
                selected = [by_id[i].to_dict() for i in ids if i in by_id]
                self._send_json(200, {"runs": selected, "count": len(selected)}, head_only=head_only)
                return

            if route == "/api/media":
                root_id = qs.get("root", [""])[0]
                rel = qs.get("path", [""])[0]
                target_roots = [r for r in state.videos_roots if not root_id or r.id == root_id]
                if not target_roots:
                    self._send_json(403, {"error": "unknown media root"}, head_only=head_only)
                    return
                try:
                    fp = resolve_jailed(rel, target_roots, must_exist=True, allowed_suffixes=MEDIA_SUFFIXES)
                except PathJailError as exc:
                    self._send_json(403, {"error": str(exc)}, head_only=head_only)
                    return
                except FileNotFoundError:
                    self._send_json(404, {"error": "media file not found"}, head_only=head_only)
                    return
                send_range_file(self, fp, head_only=head_only)
                return

            if route == "/api/export/html":
                locked40_only = qs.get("locked40_only", ["1"])[0] != "0"
                runs = state.filter_runs(locked40_only=locked40_only)
                doc = export_standalone_html(
                    runs,
                    sources={
                        "runs_dirs": [str(r.path) for r in state.runs_roots],
                        "videos_dirs": [str(r.path) for r in state.videos_roots],
                    },
                )
                self._send_bytes(
                    200,
                    doc.encode("utf-8"),
                    "text/html; charset=utf-8",
                    head_only=head_only,
                    extra_headers={"Content-Disposition": 'attachment; filename="so101_eval_studio_snapshot.html"'},
                )
                return

            if route == "/api/export/markdown":
                locked40_only = qs.get("locked40_only", ["1"])[0] != "0"
                runs = state.filter_runs(locked40_only=locked40_only)
                md = render_markdown_leaderboard(runs)
                self._send_bytes(200, md.encode("utf-8"), "text/markdown; charset=utf-8", head_only=head_only)
                return

            self._send_json(404, {"error": f"unknown endpoint: {route}"}, head_only=head_only)

    return _Handler


def create_server(
    runs_dirs: list[Path],
    videos_dirs: list[Path] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8420,
) -> tuple[ThreadingHTTPServer, StudioState]:
    """Instantiate a read-only Eval Studio v3 HTTP server bound to ``host:port``."""
    vdirs = list(videos_dirs) if videos_dirs is not None else []
    state = StudioState(list(runs_dirs), vdirs, host=host, port=port)
    srv = ThreadingHTTPServer((host, port), _make_handler(state))
    state.port = int(srv.server_address[1])
    return srv, state
