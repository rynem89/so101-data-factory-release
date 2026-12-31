"""Cross-platform exclusive file lock helper (POSIX ``fcntl`` + Windows ``msvcrt``).

Replaces unconditional ``import fcntl`` and hardcoded ``/tmp/...`` lock paths so native
Windows 11 runs cleanly without WSL2 while preserving identical POSIX lock semantics.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

if os.name == "nt":  # pragma: no cover - exercised via unit mocks on POSIX
    import msvcrt
else:
    import fcntl


def default_gpu_lock_path() -> str:
    """Return OS-appropriate temp path for the exclusive single-GPU owner lock."""
    return str(Path(tempfile.gettempdir()) / "so101_gpu_verify.lock")


def _fileno(fd_or_file: int | Any) -> int:
    return fd_or_file if isinstance(fd_or_file, int) else int(fd_or_file.fileno())


def acquire_file_lock(fd_or_file: int | Any, *, blocking: bool = False) -> None:
    """Acquire an exclusive lock; raises ``BlockingIOError`` when non-blocking and contended."""
    fd = _fileno(fd_or_file)
    if os.name == "nt":  # pragma: no cover
        mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
        try:
            msvcrt.locking(fd, mode, 1)
        except OSError as exc:
            raise BlockingIOError(str(exc)) from exc
    else:
        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        fcntl.flock(fd, flags)


def release_file_lock(fd_or_file: int | Any) -> None:
    """Release an acquired exclusive file lock."""
    fd = _fileno(fd_or_file)
    if os.name == "nt":  # pragma: no cover
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def is_file_locked(lock_path: str | Path) -> bool:
    """Return True if another process currently holds an exclusive lock on ``lock_path``."""
    with open(lock_path, "rb") as fh:
        try:
            acquire_file_lock(fh, blocking=False)
        except BlockingIOError:
            return True
        else:
            release_file_lock(fh)
            return False
