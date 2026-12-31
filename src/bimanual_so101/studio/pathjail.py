"""Strict read-only path jail for Eval Studio v3.

Every filesystem path read or served on behalf of a client must resolve (after following
symlinks via ``os.path.realpath``) inside one of the explicitly configured read-only roots.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataRoot:
    """Immutable configured read-only directory root."""

    id: str
    kind: str  # "runs" or "videos"
    path: Path
    label: str

    @classmethod
    def from_path(cls, root_id: str, kind: str, raw: str | os.PathLike[str], label: str | None = None) -> DataRoot:
        resolved = Path(os.path.realpath(os.path.expanduser(os.fspath(raw))))
        return cls(id=root_id, kind=kind, path=resolved, label=label or resolved.name or str(resolved))

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "path": str(self.path),
            "label": self.label,
            "exists": self.path.is_dir(),
        }


class PathJailError(PermissionError):
    """Raised when a requested path escapes configured read-only roots or uses a disallowed type."""


DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        ".pytest_cache",
        ".ruff_cache",
        "schema",
    }
)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath([str(child), str(parent)]) == str(parent)
    except ValueError:
        return False


def find_root(path: Path, roots: Iterable[DataRoot]) -> DataRoot | None:
    """Return the first configured root containing ``path`` (already realpath-resolved)."""
    for root in roots:
        if _is_within(path, root.path):
            return root
    return None


def resolve_jailed(
    raw: str | os.PathLike[str],
    roots: Iterable[DataRoot],
    *,
    must_exist: bool = True,
    allowed_suffixes: tuple[str, ...] | None = None,
    allow_dir: bool = False,
) -> Path:
    """Resolve ``raw`` to a real path strictly inside one of ``roots``.

    Rejects empty paths, NUL bytes, ``..`` traversal escaping roots, symlinks pointing
    outside roots, and disallowed file extensions with :class:`PathJailError`.
    """
    root_list = list(roots)
    if not root_list:
        raise PathJailError("no read-only data roots configured")
    text = os.fspath(raw)
    if not text or "\x00" in text:
        raise PathJailError("invalid path")

    p = Path(os.path.expanduser(text))
    candidates = [p] if p.is_absolute() else [r.path / p for r in root_list]

    inside_any = False
    for cand in candidates:
        real = Path(os.path.realpath(cand))
        if find_root(real, root_list) is None:
            continue
        inside_any = True
        if allow_dir and real.is_dir():
            return real
        if allowed_suffixes is not None and real.suffix.lower() not in allowed_suffixes:
            raise PathJailError(f"file type not allowed: {real.suffix or '<none>'}")
        if must_exist and not real.is_file():
            continue
        return real

    if must_exist and inside_any:
        raise FileNotFoundError(text)
    raise PathJailError("path is outside the configured read-only data roots")


def walk_limited(
    root: Path,
    *,
    max_depth: int = 4,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
) -> Iterator[tuple[Path, list[str]]]:
    """Depth-bounded ``os.walk`` that never follows symlinks and skips bulky dataset trees."""
    if not root.is_dir():
        return
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        depth = len(d.parts) - base_depth
        prune = set(skip_dirs)
        if "meta" in dirnames and (d / "meta" / "info.json").is_file():
            prune |= {"data", "videos"}
        dirnames[:] = sorted(n for n in dirnames if n not in prune and not n.startswith("."))
        if depth >= max_depth:
            dirnames[:] = []
        yield d, sorted(filenames)
