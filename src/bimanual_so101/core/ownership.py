"""Fail-closed canonical parent-owner PID verification (POSIX direct + Windows venv shim).

On POSIX, requires an exact ``int(os.environ[owner_pid_env]) == os.getppid()`` match.
On Windows, ``uv`` / Python virtualenv ``Scripts\\python.exe`` launchers insert a single
shim hop (``owner_pid -> venvlauncher.exe/python.exe -> base python.exe``). When
``allow_windows_venv_shim=True``, that SINGLE hop is accepted if and only if ALL hold:

  1. ``launcher_pid == os.getppid()`` and ``parent_of(launcher_pid) == owner_pid``
     (from a properly typed 64-bit Win32 Toolhelp32 snapshot).
  2. Anti-PID-reuse creation-time monotonicity: ``GetProcessTimes`` succeeds on all three
     PIDs (``owner_pid``, ``launcher_pid``, ``worker_pid``) and
     ``owner_ctime <= launcher_ctime <= worker_ctime``.
  3. Verified Python venv launcher identity: ``QueryFullProcessImageNameW(launcher_pid)``
     resolves to a Python/venv launcher executable inside ``sys.prefix`` (never
     ``cmd.exe``, ``powershell.exe``, or an arbitrary directory), AND
     ``QueryFullProcessImageNameW(worker_pid)`` resolves to a Python executable matching
     ``sys.executable`` or located under ``sys.base_prefix`` / ``sys.prefix``.
  4. Optional Win32 Job Object membership check (``IsProcessInJob``) recorded in the
     diagnostic payload (fails closed if an explicit verifier reports ``False``).

Any other ancestry, depth > 2, unreadable path/times, or timestamp inversion fails closed.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path, PureWindowsPath
from typing import Any

_VENV_LAUNCHER_RE = re.compile(r"^(?:venv(?:w)?launcher|pythonw?(?:3(?:\.\d+)?)?)\.exe$", re.IGNORECASE)
_PYTHON_WORKER_RE = re.compile(r"^pythonw?(?:3(?:\.\d+)?)?\.exe$", re.IGNORECASE)
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _strip_win_extended_prefix(raw: str) -> str:
    """Strip Windows extended-length path prefixes (``\\\\?\\UNC\\`` or ``\\\\?\\``)."""
    s = raw.strip()
    if s.startswith("\\\\?\\UNC\\") or s.startswith("\\\\?\\unc\\"):
        return "\\\\" + s[8:]
    if s.startswith("\\\\?\\"):
        return s[4:]
    return s


def _norm_win_path(raw: str) -> str:
    return str(PureWindowsPath(_strip_win_extended_prefix(raw))).rstrip("\\").lower()


def _canonicalize_path(raw: str | None, *, resolve_fn: Callable[[str], str] | None = None) -> str | None:
    """Resolve symlinks/junctions (stripping ``\\\\?\\``); fall back to cleaned input if non-existent."""
    if not raw:
        return None
    cleaned = _strip_win_extended_prefix(str(raw))
    if not cleaned:
        return None
    if resolve_fn is not None:
        try:
            resolved = resolve_fn(cleaned)
            return _strip_win_extended_prefix(str(resolved)) if resolved else cleaned
        except (OSError, RuntimeError, ValueError):
            return cleaned
    try:
        return _strip_win_extended_prefix(str(Path(cleaned).resolve(strict=True)))
    except (OSError, RuntimeError, ValueError):
        return cleaned


def _same_file_safe(
    path_a: str | None,
    path_b: str | None,
    *,
    samefile_fn: Callable[[str, str], bool] | None = None,
) -> bool:
    """Return True if two paths refer to the same filesystem object (junction/symlink safe)."""
    if not path_a or not path_b:
        return False
    a = _strip_win_extended_prefix(str(path_a))
    b = _strip_win_extended_prefix(str(path_b))
    if not a or not b:
        return False
    if samefile_fn is not None:
        try:
            return bool(samefile_fn(a, b))
        except (OSError, ValueError):
            return False
    try:
        return os.path.samefile(a, b)
    except (OSError, ValueError):
        return False


def _is_under_win_dir(path_str: str, root_str: str) -> bool:
    if not path_str or not root_str:
        return False
    p = _norm_win_path(path_str)
    r = _norm_win_path(root_str)
    return p == r or p.startswith(r + "\\")


def _is_under_win_dir_canonical(
    path_str: str,
    root_str: str,
    *,
    resolve_fn: Callable[[str], str] | None = None,
    samefile_fn: Callable[[str, str], bool] | None = None,
) -> bool:
    """Check directory containment across Windows junctions/symlinks and extended-length paths."""
    if not path_str or not root_str:
        return False
    if _is_under_win_dir(path_str, root_str):
        return True
    p_can = _canonicalize_path(path_str, resolve_fn=resolve_fn)
    r_can = _canonicalize_path(root_str, resolve_fn=resolve_fn)
    if p_can and r_can and _is_under_win_dir(p_can, r_can):
        return True
    p_clean = _strip_win_extended_prefix(path_str)
    r_clean = _strip_win_extended_prefix(root_str)
    if samefile_fn is not None or (os.path.exists(p_clean) and os.path.exists(r_clean)):
        cur = Path(p_clean)
        for cand in (cur, *cur.parents):
            if _same_file_safe(str(cand), r_clean, samefile_fn=samefile_fn):
                return True
    return False


def _snapshot_windows_ppid_map_typed() -> dict[int, int]:
    """Snapshot ``{pid: parent_pid}`` using 64-bit typed Win32 Toolhelp32 APIs."""
    from ctypes import wintypes

    if os.name != "nt":
        raise RuntimeError("_snapshot_windows_ppid_map_typed is Windows-only")

    th32cs_snapprocess = 0x00000002
    invalid_handle_value = ctypes.c_void_p(-1).value

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    snap = k32.CreateToolhelp32Snapshot(th32cs_snapprocess, 0)
    if not snap or snap == invalid_handle_value:
        raise RuntimeError("CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS) failed")
    ppid_map: dict[int, int] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        if not ok:
            raise RuntimeError("Process32FirstW failed")
        while ok:
            ppid_map[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        try:
            k32.CloseHandle(snap)
        except Exception:
            pass
    return ppid_map


def _query_windows_process_creation_time(pid: int) -> int | None:
    """Return 64-bit Win32 FILETIME creation timestamp for ``pid``, or ``None`` if unavailable."""
    from ctypes import wintypes

    if os.name != "nt" or pid <= 0:
        return None

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    k32 = ctypes.windll.kernel32
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
    ]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        ctime, etime, ktime, utime = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
        if not k32.GetProcessTimes(handle, ctypes.byref(ctime), ctypes.byref(etime), ctypes.byref(ktime), ctypes.byref(utime)):
            return None
        return (int(ctime.dwHighDateTime) << 32) | int(ctime.dwLowDateTime)
    finally:
        try:
            k32.CloseHandle(handle)
        except Exception:
            pass


def _query_windows_process_image(pid: int) -> str | None:
    """Return full executable path for ``pid`` via ``QueryFullProcessImageNameW``."""
    from ctypes import wintypes

    if os.name != "nt" or pid <= 0:
        return None

    k32 = ctypes.windll.kernel32
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        size = wintypes.DWORD(32768)
        buf = ctypes.create_unicode_buffer(size.value)
        if not k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return None
        return str(buf.value) if buf.value else None
    finally:
        try:
            k32.CloseHandle(handle)
        except Exception:
            pass


def _query_windows_current_in_job() -> bool | None:
    """Query ``IsProcessInJob(GetCurrentProcess(), None, &in_job)``."""
    from ctypes import wintypes

    if os.name != "nt":
        return None
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    k32.IsProcessInJob.restype = wintypes.BOOL
    in_job = wintypes.BOOL(False)
    if not k32.IsProcessInJob(k32.GetCurrentProcess(), None, ctypes.byref(in_job)):
        return None
    return bool(in_job.value)


def check_canonical_owner_pid(
    owner_pid_env: str = "SO101_OWNER_PID",
    *,
    allow_windows_venv_shim: bool = True,
    os_name: str | None = None,
    env: Mapping[str, str] | None = None,
    current_pid: int | None = None,
    parent_pid: int | None = None,
    ppid_map_fn: Callable[[], Mapping[int, int]] | None = None,
    process_times_fn: Callable[[int], int | None] | None = None,
    process_image_fn: Callable[[int], str | None] | None = None,
    sys_prefix: str | None = None,
    sys_base_prefix: str | None = None,
    sys_executable: str | None = None,
    sys_base_executable: str | None = None,
    resolve_path_fn: Callable[[str], str] | None = None,
    samefile_fn: Callable[[str, str], bool] | None = None,
    in_job_fn: Callable[[], bool | None] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Validate canonical parent ownership, returning ``(ok, diagnostics)``."""
    eff_os = os.name if os_name is None else os_name
    eff_env = os.environ if env is None else env
    cur_pid = os.getpid() if current_pid is None else int(current_pid)
    ppid = os.getppid() if parent_pid is None else int(parent_pid)
    eff_prefix = sys.prefix if sys_prefix is None else str(sys_prefix)
    eff_base_prefix = sys.base_prefix if sys_base_prefix is None else str(sys_base_prefix)
    eff_exe = sys.executable if sys_executable is None else str(sys_executable)
    raw_base_exe = getattr(sys, "_base_executable", None) if sys_base_executable is None else sys_base_executable
    eff_base_exe = str(raw_base_exe) if raw_base_exe else None

    raw_owner = eff_env.get(owner_pid_env)
    diag: dict[str, Any] = {
        "owner_pid_env": owner_pid_env,
        "owner_pid": None,
        "worker_pid": cur_pid,
        "ppid": ppid,
        "launcher_pid": None,
        "mode": None,
        "reason": None,
        "launcher_image": None,
        "launcher_image_resolved": None,
        "worker_image": None,
        "worker_image_resolved": None,
        "sys_base_executable": eff_base_exe,
        "owner_ctime": None,
        "launcher_ctime": None,
        "worker_ctime": None,
        "worker_in_job": None,
    }
    if not raw_owner or not str(raw_owner).strip().isdigit():
        diag["reason"] = "missing_or_invalid_owner_pid_env"
        return False, diag
    owner_pid = int(str(raw_owner).strip())
    diag["owner_pid"] = owner_pid
    if owner_pid <= 0:
        diag["reason"] = "non_positive_owner_pid"
        return False, diag

    # Fast exact direct-parent match (identical on POSIX and Windows).
    if ppid == owner_pid:
        diag["mode"] = "direct_parent"
        diag["reason"] = "ok"
        return True, diag

    # POSIX is strictly direct-parent only — never permit shim hops.
    if eff_os != "nt":
        diag["reason"] = "posix_parent_pid_mismatch"
        return False, diag

    if not allow_windows_venv_shim:
        diag["reason"] = "windows_shim_disabled_parent_mismatch"
        return False, diag

    # Windows single-hop venv-launcher shim validation (worker -> launcher -> owner).
    diag["launcher_pid"] = ppid
    snap_fn = _snapshot_windows_ppid_map_typed if ppid_map_fn is None else ppid_map_fn
    try:
        ppid_map = snap_fn()
    except Exception as exc:
        diag["reason"] = f"ppid_snapshot_failed:{type(exc).__name__}"
        return False, diag

    launcher_parent = ppid_map.get(ppid)
    if launcher_parent is None:
        diag["reason"] = "launcher_pid_missing_in_snapshot"
        return False, diag
    if int(launcher_parent) != owner_pid:
        diag["reason"] = "ancestry_depth_exceeded_or_owner_mismatch"
        return False, diag

    # 2. Anti-PID-reuse creation-time monotonicity: owner_ctime <= launcher_ctime <= worker_ctime.
    times_fn = _query_windows_process_creation_time if process_times_fn is None else process_times_fn
    owner_ctime = times_fn(owner_pid)
    launcher_ctime = times_fn(ppid)
    worker_ctime = times_fn(cur_pid)
    diag["owner_ctime"] = owner_ctime
    diag["launcher_ctime"] = launcher_ctime
    diag["worker_ctime"] = worker_ctime
    if owner_ctime is None or launcher_ctime is None or worker_ctime is None:
        diag["reason"] = "process_creation_time_unavailable"
        return False, diag
    if not (int(owner_ctime) <= int(launcher_ctime) <= int(worker_ctime)):
        diag["reason"] = "process_creation_time_inversion_possible_pid_reuse"
        return False, diag

    # 3. Verified Python venv launcher identity & worker executable identity.
    img_fn = _query_windows_process_image if process_image_fn is None else process_image_fn
    launcher_image = img_fn(ppid)
    worker_image = img_fn(cur_pid)
    diag["launcher_image"] = launcher_image
    diag["worker_image"] = worker_image
    if not launcher_image or not worker_image:
        diag["reason"] = "process_image_path_unavailable"
        return False, diag

    launcher_can = _canonicalize_path(launcher_image, resolve_fn=resolve_path_fn)
    worker_can = _canonicalize_path(worker_image, resolve_fn=resolve_path_fn)
    diag["launcher_image_resolved"] = launcher_can
    diag["worker_image_resolved"] = worker_can

    launcher_win = PureWindowsPath(_strip_win_extended_prefix(launcher_image))
    if not _VENV_LAUNCHER_RE.match(launcher_win.name):
        diag["reason"] = "launcher_not_python_or_venv_shim"
        return False, diag
    launcher_in_prefix = _is_under_win_dir_canonical(
        str(launcher_win.parent),
        eff_prefix,
        resolve_fn=resolve_path_fn,
        samefile_fn=samefile_fn,
    ) or _same_file_safe(launcher_image, eff_exe, samefile_fn=samefile_fn)
    if not launcher_in_prefix:
        diag["reason"] = "launcher_outside_active_venv_prefix"
        return False, diag

    worker_win = PureWindowsPath(_strip_win_extended_prefix(worker_image))
    exe_can = _canonicalize_path(eff_exe, resolve_fn=resolve_path_fn)
    base_exe_can = _canonicalize_path(eff_base_exe, resolve_fn=resolve_path_fn)
    worker_exe_match = any(
        worker_can is not None and cand_can is not None and _norm_win_path(worker_can) == _norm_win_path(cand_can)
        for cand_can in (exe_can, base_exe_can)
    ) or any(
        _same_file_safe(worker_image, cand, samefile_fn=samefile_fn)
        for cand in (eff_exe, eff_base_exe)
        if cand
    )
    worker_under_prefix = _is_under_win_dir_canonical(
        worker_image,
        eff_base_prefix,
        resolve_fn=resolve_path_fn,
        samefile_fn=samefile_fn,
    ) or _is_under_win_dir_canonical(
        worker_image,
        eff_prefix,
        resolve_fn=resolve_path_fn,
        samefile_fn=samefile_fn,
    )
    if not _PYTHON_WORKER_RE.match(worker_win.name) or not (worker_exe_match or worker_under_prefix):
        diag["reason"] = "worker_image_not_python_in_venv_or_base_prefix"
        return False, diag

    # 4. Optional Job Object cross-check.
    job_fn = _query_windows_current_in_job if in_job_fn is None else in_job_fn
    worker_in_job = job_fn()
    diag["worker_in_job"] = worker_in_job
    if worker_in_job is False and in_job_fn is not None:
        diag["reason"] = "worker_not_in_expected_job_object"
        return False, diag

    diag["mode"] = "windows_venv_shim_single_hop"
    diag["reason"] = "ok"
    return True, diag


def verify_canonical_owner_pid(
    owner_pid_env: str = "SO101_OWNER_PID",
    *,
    allow_windows_venv_shim: bool = True,
    message: str = "Canonical owner required",
    **kwargs: Any,
) -> dict[str, Any]:
    """Raise ``PermissionError`` with structured JSON diagnostics unless ownership is verified."""
    ok, diag = check_canonical_owner_pid(
        owner_pid_env=owner_pid_env,
        allow_windows_venv_shim=allow_windows_venv_shim,
        **kwargs,
    )
    if not ok:
        raise PermissionError(f"{message}: {json.dumps(diag, sort_keys=True)}")
    return diag
