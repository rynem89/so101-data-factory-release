"""Eval Studio v3 — clean, read-only benchmark leaderboard, video inspector & snapshot exporter.

Zero Node.js or external server dependencies required (pure Python 3.12 standard library).
Enforces strict read-only path-jail security (``GET`` and ``HEAD`` only, symlink/traversal rejection,
RFC 7233 HTTP byte-range streaming for MP4 rollouts).
"""

from __future__ import annotations

from .exporter import export_standalone_html, render_markdown_leaderboard
from .pathjail import DataRoot, PathJailError, resolve_jailed
from .scanner import EvalRun, scan_sources
from .server import StudioState, create_server

__all__ = [
    "DataRoot",
    "EvalRun",
    "PathJailError",
    "StudioState",
    "create_server",
    "export_standalone_html",
    "render_markdown_leaderboard",
    "resolve_jailed",
    "scan_sources",
]
