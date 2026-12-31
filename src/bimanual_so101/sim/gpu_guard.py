"""GPU ownership guards, flock locking, strict resource telemetry, and PGID-safe subprocess owner.

Never allocates CUDA memory, never signals external processes, and never acquires
the GPU lock unless called inside an explicit ``--execute --explicit-go`` path.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from bimanual_so101.core.file_lock import acquire_file_lock, default_gpu_lock_path, release_file_lock

DEFAULT_GPU_LOCK_PATH = default_gpu_lock_path()
DEFAULT_MAX_TOTAL_VRAM_MIB: float = 28_672.0
DEFAULT_MAX_IDLE_VRAM_MIB: float = 4_096.0
DEFAULT_MIN_ADMISSION_RAM_GIB: float = 16.0
DEFAULT_HARD_MIN_RAM_GIB: float = 6.0
_CONFLICT_TOKENS = ("lerobot-train", "lerobot_train", "train_act.py", "train_diffusion.py")


class InterruptFlag:
    """Signal flag translating ``SIGTERM`` / ``SIGINT`` into deterministic owner holds."""

    def __init__(self) -> None:
        self.signum: int | None = None

    def handler(self, signum: int, _frame: Any) -> None:
        self.signum = int(signum)

    def check(self) -> None:
        if self.signum is not None:
            raise InterruptedError(f"owner interrupted by signal {self.signum}")


class WorkerExecutionError(RuntimeError):
    """Raised by ``dispatch_isolated_worker`` preserving exact child returncode and result."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stdout_tail: str = "",
        stderr_tail: str = "",
        worker_result: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.returncode = int(returncode)
        self.stdout_tail = stdout_tail
        self.stderr_tail = stderr_tail
        self.worker_result = worker_result


_WINDOWS_BENIGN_GPU_PROCESSES: frozenset[str] = frozenset(
    {
        "dwm.exe",
        "explorer.exe",
        "csrss.exe",
        "nvcontainer.exe",
        "searchhost.exe",
        "textinputhost.exe",
        "shellhost.exe",
        "systemsettings.exe",
        "applicationframehost.exe",
        "startmenuexperiencehost.exe",
        "widgets.exe",
        "lockapp.exe",
        "sihost.exe",
        "taskhostw.exe",
        "winlogon.exe",
    }
)


def _read_windows_memory_status() -> dict[str, float]:
    """Read physical and commit/pagefile memory in GiB via Win32 GlobalMemoryStatusEx."""
    import ctypes

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        raise RuntimeError("GlobalMemoryStatusEx failed")
    gib = 1024.0 ** 3
    return {
        "total_phys_gib": float(stat.ullTotalPhys) / gib,
        "avail_phys_gib": float(stat.ullAvailPhys) / gib,
        "total_pagefile_gib": float(stat.ullTotalPageFile) / gib,
        "avail_pagefile_gib": float(stat.ullAvailPageFile) / gib,
    }


def read_host_memory_telemetry(meminfo_path: Path = Path("/proc/meminfo")) -> dict[str, Any]:
    """Return cross-platform host physical & virtual/commit RAM telemetry in GiB."""
    if os.name == "nt":  # pragma: no cover
        ms = _read_windows_memory_status()
        return {"platform": "windows", **ms}
    text = Path(meminfo_path).read_text(encoding="utf-8")
    total_kb: float | None = None
    avail_kb: float | None = None
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                total_kb = float(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                avail_kb = float(parts[1])
    if avail_kb is None or not math.isfinite(avail_kb) or avail_kb < 0.0:
        raise RuntimeError(f"MemAvailable unavailable in {meminfo_path}")
    return {
        "platform": "posix",
        "total_phys_gib": (total_kb / (1024.0 * 1024.0)) if total_kb is not None else None,
        "avail_phys_gib": avail_kb / (1024.0 * 1024.0),
        "total_pagefile_gib": None,
        "avail_pagefile_gib": None,
    }


def read_host_available_ram_gib(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    """Fail-closed reader of available host RAM in GiB (POSIX ``/proc/meminfo`` or Windows API)."""
    if os.name == "nt":  # pragma: no cover
        return _read_windows_memory_status()["avail_phys_gib"]
    text = Path(meminfo_path).read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                val_kb = float(parts[1])
                if math.isfinite(val_kb) and val_kb >= 0.0:
                    return val_kb / (1024.0 * 1024.0)
            raise RuntimeError(f"Invalid MemAvailable entry in {meminfo_path}: {line!r}")
    raise RuntimeError(f"MemAvailable unavailable in {meminfo_path}")


def read_shm_used_mib(shm_dir: Path = Path("/dev/shm")) -> float:
    """Return ``/dev/shm`` used MiB on POSIX, or ``0.0`` on Windows (commit guarded via Win32 API)."""
    if os.name == "nt":
        return 0.0
    st = os.statvfs(str(shm_dir))
    used_bytes = max(0, (st.f_blocks - st.f_bavail) * st.f_frsize)
    return float(used_bytes) / (1024.0 * 1024.0)


def query_total_gpu_vram_mib_strict(
    nvidia_smi_bin: str = "nvidia-smi",
    timeout_s: float = 5.0,
) -> float:
    """Fail-closed single-GPU VRAM reading in MiB (raises on any telemetry failure)."""
    proc = subprocess.run(
        [str(nvidia_smi_bin), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=float(timeout_s),
        check=False,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-240:]
        raise RuntimeError(f"nvidia-smi exited {proc.returncode}: {tail}")
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"Expected single-GPU telemetry line, got {len(lines)}: {lines!r}")
    val = float(lines[0])
    if not math.isfinite(val) or val < 0.0:
        raise RuntimeError(f"Invalid GPU VRAM telemetry value: {lines[0]!r}")
    return val


def _configure_win32_job_apis(k32: Any) -> None:
    """Apply explicit 64-bit ctypes argtypes/restype to Win32 Job Object & handle APIs."""
    import ctypes
    from ctypes import wintypes

    if getattr(k32, "CreateJobObjectW", None) is not None:
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
    if getattr(k32, "SetInformationJobObject", None) is not None:
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
    if getattr(k32, "AssignProcessToJobObject", None) is not None:
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
    if getattr(k32, "TerminateJobObject", None) is not None:
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateJobObject.restype = wintypes.BOOL
    if getattr(k32, "CloseHandle", None) is not None:
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL


def _create_windows_kill_on_close_job() -> Any | None:
    """Create a Win32 Job Object configured with KILL_ON_JOB_CLOSE (best-effort on Windows)."""
    if os.name != "nt":
        return None
    import ctypes

    k32 = ctypes.windll.kernel32
    _configure_win32_job_apis(k32)
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _BASIC_LIMIT(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _EXT_LIMIT(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BASIC_LIMIT),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    info = _EXT_LIMIT()
    # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000; JobObjectExtendedLimitInformation = 9.
    info.BasicLimitInformation.LimitFlags = 0x2000
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        k32.CloseHandle(job)
        return None
    return job


def _assign_windows_job(job: Any, child: subprocess.Popen[Any]) -> bool:
    if os.name != "nt" or not job:
        return False
    import ctypes

    k32 = ctypes.windll.kernel32
    _configure_win32_job_apis(k32)
    proc_handle = getattr(child, "_handle", None)
    if proc_handle is None:
        return False
    return bool(k32.AssignProcessToJobObject(job, int(proc_handle)))


def _terminate_and_close_windows_job(job: Any, *, terminate: bool = True) -> None:
    if os.name != "nt" or not job:
        return
    import ctypes

    k32 = ctypes.windll.kernel32
    _configure_win32_job_apis(k32)
    if terminate:
        with contextlib.suppress(Exception):
            k32.TerminateJobObject(job, 1)
    with contextlib.suppress(Exception):
        k32.CloseHandle(job)


def close_owned_subprocess_resources(
    child: subprocess.Popen[Any] | None,
    *,
    close_handle_fn: Callable[[Any], Any] | None = None,
) -> bool:
    """Explicitly release any attached Win32 Job Object handle even on normal exit."""
    if child is None:
        return False
    job = getattr(child, "_so101_win_job", None)
    if job is None:
        return False
    try:
        if close_handle_fn is not None:
            close_handle_fn(job)
        else:
            _terminate_and_close_windows_job(job, terminate=False)
        return True
    finally:
        child._so101_win_job = None  # type: ignore[attr-defined]


def _build_windows_taskkill_cmd(pid: int) -> list[str]:
    """Return taskkill argv scoped strictly to a single owned child PID tree."""
    pid_i = int(pid)
    if pid_i <= 0:
        raise ValueError(f"Refusing taskkill for non-positive PID: {pid!r}")
    return ["taskkill", "/PID", str(pid_i), "/T", "/F"]


def spawn_owned_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    stdout: Any = None,
    stderr: Any = None,
    text: bool = False,
) -> subprocess.Popen[Any]:
    """Spawn an owned subprocess isolated in a POSIX session or Win32 process group + Job Object."""
    kwargs: dict[str, Any] = {
        "env": dict(env) if env is not None else None,
        "cwd": str(cwd) if cwd is not None else None,
        "stdout": stdout,
        "stderr": stderr,
        "text": text,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        child = subprocess.Popen(list(cmd), **kwargs)
        job = _create_windows_kill_on_close_job()
        if job and _assign_windows_job(job, child):
            child._so101_win_job = job  # type: ignore[attr-defined]
        elif job:
            _terminate_and_close_windows_job(job)
        return child
    kwargs["start_new_session"] = True
    return subprocess.Popen(list(cmd), **kwargs)


def _collect_descendant_pids(root_pid: int, ppid_map: Mapping[int, int]) -> set[int]:
    """Return strict descendant PIDs of ``root_pid`` from a ``{pid: ppid}`` snapshot."""
    root = int(root_pid)
    children_by_parent: dict[int, list[int]] = {}
    for pid, ppid in ppid_map.items():
        p_i, pp_i = int(pid), int(ppid)
        if p_i <= 0 or p_i == pp_i:
            continue
        children_by_parent.setdefault(pp_i, []).append(p_i)
    descendants: set[int] = set()
    stack = list(children_by_parent.get(root, ()))
    while stack:
        cur = stack.pop()
        if cur == root or cur in descendants:
            continue
        descendants.add(cur)
        stack.extend(children_by_parent.get(cur, ()))
    return descendants


def _snapshot_windows_ppid_map() -> dict[int, int]:
    """Snapshot Windows ``{pid: parent_pid}`` via Win32 Toolhelp32 (fail-closed on API errors)."""
    if os.name != "nt":
        raise RuntimeError("_snapshot_windows_ppid_map is Windows-only")
    import ctypes
    from ctypes import wintypes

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
    snap = k32.CreateToolhelp32Snapshot(th32cs_snapprocess, 0)
    if snap == invalid_handle_value or not snap:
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
        with contextlib.suppress(Exception):
            k32.CloseHandle(snap)
    return ppid_map


def _reap_windows_owned_child(
    child: subprocess.Popen[Any],
    *,
    term_seconds: float = 5.0,
    kill_seconds: float = 3.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ppid_snapshot_fn: Callable[[], Mapping[int, int]] | None = None,
) -> bool:
    """Terminate ONLY ``child.pid``'s owned Windows tree and fail closed if exit is unverified.

    When a Win32 Job Object is attached, terminates and closes the job, then verifies root
    exit. When Job Object creation/assignment failed (``job is None``), snapshots the exact
    owned descendant PID tree via Toolhelp32 BEFORE terminating, issues ``taskkill /T /F``
    strictly against owned PIDs only (never unrelated apps), and polls until the root AND
    every owned descendant are verified gone. Returns ``False`` if ownership snapshot or
    descendant exit cannot be verified.
    """
    job = getattr(child, "_so101_win_job", None)
    snap_fn = _snapshot_windows_ppid_map if ppid_snapshot_fn is None else ppid_snapshot_fn
    owned_pids: set[int] = {int(child.pid)}
    snapshot_ok = False
    if job is None:
        try:
            snap0 = snap_fn()
            owned_pids |= _collect_descendant_pids(int(child.pid), snap0)
            snapshot_ok = True
        except Exception:
            snapshot_ok = False
    try:
        if child.poll() is None:
            with contextlib.suppress(OSError):
                child.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=float(term_seconds))
        if job is not None:
            _terminate_and_close_windows_job(job)
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=float(kill_seconds))
            if child.poll() is None:
                with contextlib.suppress(FileNotFoundError, subprocess.TimeoutExpired, OSError):
                    runner(
                        _build_windows_taskkill_cmd(child.pid),
                        capture_output=True,
                        text=True,
                        timeout=10.0,
                        check=False,
                    )
                with contextlib.suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=float(kill_seconds))
            return child.poll() is not None

        # Job Object unavailable/failed: strictly scoped recursive owned-PID cleanup.
        target_pids = sorted(owned_pids)
        if child.poll() is None or snapshot_ok:
            for pid in target_pids:
                with contextlib.suppress(FileNotFoundError, subprocess.TimeoutExpired, OSError):
                    runner(
                        _build_windows_taskkill_cmd(pid),
                        capture_output=True,
                        text=True,
                        timeout=10.0,
                        check=False,
                    )
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=float(kill_seconds))
        if not snapshot_ok:
            # Cannot prove descendants exited without an initial ownership snapshot.
            return False

        deadline = time.monotonic() + float(kill_seconds)
        while True:
            try:
                cur_map = snap_fn()
            except Exception:
                return False
            # Capture any newly spawned owned descendants while root was still exiting.
            owned_pids |= _collect_descendant_pids(int(child.pid), cur_map)
            survivors = sorted(pid for pid in owned_pids if pid in cur_map)
            if child.poll() is not None and not survivors:
                return True
            if time.monotonic() >= deadline:
                return False
            for pid in survivors:
                with contextlib.suppress(FileNotFoundError, subprocess.TimeoutExpired, OSError):
                    runner(
                        _build_windows_taskkill_cmd(pid),
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                        check=False,
                    )
            time.sleep(0.05)
    finally:
        if job is not None:
            child._so101_win_job = None  # type: ignore[attr-defined]
        close_owned_subprocess_resources(child)


def reap_owned_child_group(
    child: subprocess.Popen[Any],
    *,
    term_seconds: float = 5.0,
    kill_seconds: float = 3.0,
) -> bool:
    """Terminate ONLY ``child.pid``'s dedicated session/tree and verify full exit."""
    if os.name == "nt":
        return _reap_windows_owned_child(child, term_seconds=term_seconds, kill_seconds=kill_seconds)

    def _group_present() -> bool:
        try:
            os.killpg(child.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    if not _group_present():
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=float(kill_seconds))
        return child.poll() is not None

    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        child.wait(timeout=float(term_seconds))

    deadline = time.monotonic() + float(term_seconds)
    while _group_present() and time.monotonic() < deadline:
        time.sleep(0.05)

    if _group_present():
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=float(kill_seconds))
        k_deadline = time.monotonic() + float(kill_seconds)
        while _group_present() and time.monotonic() < k_deadline:
            time.sleep(0.05)

    return child.poll() is not None and not _group_present()


def await_gpu_idle(
    flag: InterruptFlag,
    deadline: float,
    *,
    max_seconds: float = 30.0,
    max_idle_vram_mib: float = DEFAULT_MAX_IDLE_VRAM_MIB,
    min_ram_gib: float = DEFAULT_MIN_ADMISSION_RAM_GIB,
    vram_fn: Callable[[], float] | None = None,
    ram_fn: Callable[[], float] | None = None,
    check_interrupt: bool = True,
    poll_interval_s: float = 0.5,
) -> tuple[float, float]:
    """Wait until VRAM & RAM return to idle admission thresholds or fail closed."""
    q_vram = query_total_gpu_vram_mib_strict if vram_fn is None else vram_fn
    q_ram = read_host_available_ram_gib if ram_fn is None else ram_fn
    end = min(float(deadline), time.monotonic() + float(max_seconds))
    while True:
        if check_interrupt:
            flag.check()
        vram = float(q_vram())
        ram = float(q_ram())
        if vram < float(max_idle_vram_mib) and ram >= float(min_ram_gib):
            return vram, ram
        if time.monotonic() >= end:
            raise TimeoutError(
                f"Owned resource release not verified before deadline "
                f"(vram={vram:.1f} MiB, need < {max_idle_vram_mib:.1f}; ram={ram:.2f} GiB, need >= {min_ram_gib:.2f})"
            )
        time.sleep(float(poll_interval_s))


def _parse_nvidia_smi_compute_apps(
    stdout: str,
    *,
    my_pid: int,
    parent_pid: int,
) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-compute-apps=pid,process_name,used_memory`` CSV fail-closed.

    Raises ``RuntimeError`` on any non-empty unparseable line so corrupted telemetry
    blocks GPU admission rather than silently reporting zero conflicts.
    Preserves ``used_memory_mib`` (float or ``None`` for ``[N/A]``) so WDDM classification
    can distinguish verified graphics-only clients from real compute/CUDA processes.
    """
    conflicts: list[dict[str, Any]] = []
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            raise RuntimeError(f"Unparseable nvidia-smi compute-apps line: {raw_line!r}")
        try:
            pid = int(parts[0])
        except ValueError as exc:
            raise RuntimeError(f"Non-integer PID in nvidia-smi compute-apps line: {raw_line!r}") from exc
        if pid <= 0:
            raise RuntimeError(f"Invalid PID in nvidia-smi compute-apps line: {raw_line!r}")
        if pid in (my_pid, parent_pid):
            continue
        proc_name = parts[1]
        if not proc_name:
            raise RuntimeError(f"Empty process name in nvidia-smi compute-apps line: {raw_line!r}")
        leaf = proc_name.replace("\\", "/").rsplit("/", 1)[-1].lower()
        if leaf in _WINDOWS_BENIGN_GPU_PROCESSES:
            continue
        mem_text = parts[2] if len(parts) >= 3 else ""
        mem_mib: float | None = None
        if mem_text and mem_text.upper() not in ("[N/A]", "N/A", "NA", "[UNKNOWN ERROR]", "[INSUFFICIENT PERMISSIONS]"):
            try:
                val = float(mem_text)
                if math.isfinite(val) and val >= 0.0:
                    mem_mib = val
            except ValueError as exc:
                raise RuntimeError(f"Unparseable used_memory in nvidia-smi line: {raw_line!r}") from exc
        conflicts.append(
            {
                "pid": pid,
                "process_name": proc_name,
                "used_memory_mib": mem_mib,
                "cmd_preview": f"{proc_name} ({mem_text} MiB)".strip()[:200],
            }
        )
    return conflicts


def _query_windows_process_image_path(pid: int) -> str | None:
    """Resolve Windows full executable image path via QueryFullProcessImageNameW (64-bit safe)."""
    if os.name != "nt" or int(pid) <= 0:
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.windll.kernel32
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h_proc = k32.OpenProcess(0x1000, False, int(pid))
    if not h_proc:
        return None
    try:
        buf_len = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(buf_len.value)
        if not k32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_len)):
            return None
        return buf.value
    finally:
        with contextlib.suppress(Exception):
            k32.CloseHandle(h_proc)


def _parse_windows_gpu_engine_counters(stdout: str) -> dict[int, dict[str, float]]:
    """Parse ``Get-Counter '\\GPU Engine(*)\\Utilization Percentage'`` output by PID & engtype."""
    import re as _re

    pat = _re.compile(r"pid_(\d+)_.*?_engtype_([A-Za-z0-9]+).*?=([0-9eE.+-]+)")
    result: dict[int, dict[str, float]] = {}
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = pat.search(line)
        if not m:
            continue
        pid = int(m.group(1))
        eng = m.group(2).lower()
        try:
            util = float(m.group(3))
        except ValueError:
            continue
        if not math.isfinite(util) or util < 0.0:
            continue
        eng_map = result.setdefault(pid, {})
        eng_map[eng] = max(eng_map.get(eng, 0.0), util)
    return result


def _query_windows_gpu_engine_usage(
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[int, dict[str, float]] | None:
    """Query authoritative Windows GPU-Engine performance counters; return None on error."""
    if os.name != "nt":
        return None
    ps_cmd = [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        r"(Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction Stop).CounterSamples | "
        r"ForEach-Object { $_.InstanceName + '=' + $_.CookedValue }",
    ]
    try:
        proc = runner(ps_cmd, capture_output=True, text=True, timeout=8.0, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    parsed = _parse_windows_gpu_engine_counters(proc.stdout)
    return parsed if parsed else None


def _classify_windows_wddm_compute_apps(
    entries: Sequence[Mapping[str, Any]],
    *,
    gpu_engines: Mapping[int, Mapping[str, float]] | None,
    process_path_fn: Callable[[int], str | None] = _query_windows_process_image_path,
) -> list[dict[str, Any]]:
    """Classify Windows WDDM ``nvidia-smi`` entries without weakening fail-closed safety.

    - Any entry with nonzero numeric ``used_memory_mib`` -> BLOCK (conflict).
    - Any entry with ``used_memory_mib`` ``None`` (``[N/A]``) or ``0.0``:
      * If ``gpu_engines`` is unavailable (``None``) -> BLOCK fail-closed.
      * If the PID uses any ``compute*`` or ``cuda*`` engine -> BLOCK (conflict).
      * Only if verified graphics-only (zero compute/CUDA engines) AND process identity is
        either verified via ``process_path_fn`` or explicitly protected system UI
        (``[Insufficient Permissions]`` / ``[Unknown Error]``) -> ignore as graphics-only.
    """
    conflicts: list[dict[str, Any]] = []
    for raw in entries:
        entry = dict(raw)
        pid = int(entry["pid"])
        mem_mib = entry.get("used_memory_mib")
        if isinstance(mem_mib, (int, float)) and float(mem_mib) > 0.0:
            entry["classification"] = "nonzero_compute_vram"
            conflicts.append(entry)
            continue
        if gpu_engines is None:
            entry["classification"] = "unverified_na_no_engine_counters"
            conflicts.append(entry)
            continue
        pid_engines = gpu_engines.get(pid, {})
        has_compute = any(
            eng.startswith("compute") or eng.startswith("cuda")
            for eng in pid_engines
        )
        if has_compute:
            entry["classification"] = "active_compute_or_cuda_engine"
            conflicts.append(entry)
            continue
        proc_name = str(entry.get("process_name", ""))
        is_protected_ui = proc_name.strip().lower() in (
            "[insufficient permissions]",
            "[unknown error]",
            "[not found]",
        )
        img_path = None if is_protected_ui else process_path_fn(pid)
        if not is_protected_ui and not img_path and not pid_engines:
            entry["classification"] = "unverified_na_no_identity_or_engine"
            conflicts.append(entry)
            continue
        # Verified zero compute/CUDA engines (graphics/display/copy only) -> safe to skip.
    return conflicts


def _query_windows_gpu_conflicts(
    *,
    ps_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    my_pid: int | None = None,
    parent_pid: int | None = None,
    gpu_engine_fn: Callable[[], Mapping[int, Mapping[str, float]] | None] | None = None,
    process_path_fn: Callable[[int], str | None] = _query_windows_process_image_path,
) -> list[dict[str, Any]]:
    """Fail-closed Windows GPU conflict scan using ``nvidia-smi`` + WDDM GPU-Engine counters."""
    try:
        proc = ps_runner(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        raise RuntimeError(f"FAIL-CLOSED: nvidia-smi compute-apps telemetry failed: {type(exc).__name__}: {exc}") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-240:]
        raise RuntimeError(f"FAIL-CLOSED: nvidia-smi compute-apps exited {proc.returncode}: {tail}")
    raw_entries = _parse_nvidia_smi_compute_apps(
        proc.stdout,
        my_pid=os.getpid() if my_pid is None else int(my_pid),
        parent_pid=os.getppid() if parent_pid is None else int(parent_pid),
    )
    if not raw_entries:
        return []
    # Only query GPU Engine counters when there are [N/A] or 0 MiB entries needing WDDM classification.
    needs_wddm = any(
        e.get("used_memory_mib") is None or float(e.get("used_memory_mib") or 0.0) <= 0.0
        for e in raw_entries
    )
    if not needs_wddm:
        return raw_entries
    eng_data = (
        _query_windows_gpu_engine_usage(runner=ps_runner)
        if gpu_engine_fn is None
        else gpu_engine_fn()
    )
    return _classify_windows_wddm_compute_apps(
        raw_entries,
        gpu_engines=eng_data,
        process_path_fn=process_path_fn,
    )


def detect_conflicting_gpu_training_processes(
    *,
    ps_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Read-only scan detecting active conflicting GPU training/compute processes."""
    if os.name == "nt":
        return _query_windows_gpu_conflicts(ps_runner=ps_runner)
    try:
        proc = ps_runner(
            ["ps", "-eo", "pid,cmd"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []

    my_pid = os.getpid()
    parent_pid = os.getppid()
    conflicts: list[dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines()[1:]:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in (my_pid, parent_pid):
            continue
        cmd = parts[1]
        low = cmd.lower()
        if (
            "grep " in low
            or "pytest" in low
            or "verify_policy_and_dataset_compat" in low
            or ("run_newton_policy_eval_and_train.py" in low and "--mode eval" in low)
        ):
            continue
        if any(tok in low for tok in _CONFLICT_TOKENS) and (
            "python" in low or "lerobot-train" in low or "train_m8_local" in low
        ):
            conflicts.append({"pid": pid, "cmd_preview": cmd[:200]})
    return conflicts


def enforce_live_gpu_guards(
    *,
    execute: bool,
    explicit_go: bool,
    device: str = "cuda:0",
    lock_path: str = DEFAULT_GPU_LOCK_PATH,
    check_conflicts: bool = True,
    require_offline: bool = False,
    ps_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Fail-closed GPU guard evaluated before any live simulator/render/policy launch."""
    if not execute:
        return {"mode": "plan_only", "allowed": True, "gpu_guard_checked": False, "lock_path": lock_path}

    if not explicit_go:
        raise PermissionError(
            "BLOCKED: --execute requires --explicit-go after exclusive GPU release from any other GPU job."
        )

    if require_offline and (
        os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"
    ):
        raise PermissionError(
            "BLOCKED: live execution requires HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1."
        )

    dev = str(device).strip().lower()
    if dev.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise PermissionError(
            f"BLOCKED: device={device!r} requested while CUDA_VISIBLE_DEVICES is explicitly empty (''). "
            "Do not override CPU-only safety mode until GPU is released."
        )

    conflicts: list[dict[str, Any]] = []
    if check_conflicts and dev.startswith("cuda"):
        conflicts = detect_conflicting_gpu_training_processes(ps_runner=ps_runner)
        if conflicts:
            summary = ", ".join(f"pid={c['pid']}" for c in conflicts)
            raise PermissionError(
                f"BLOCKED: conflicting active training process(es) detected ({summary}). "
                "Wait until other GPU training jobs exit and release the GPU lock."
            )

    return {
        "mode": "execute_authorized",
        "allowed": True,
        "gpu_guard_checked": True,
        "device": device,
        "lock_path": lock_path,
        "conflicts_found": len(conflicts),
    }


@contextlib.contextmanager
def acquire_gpu_lock(
    lock_path: str = DEFAULT_GPU_LOCK_PATH,
    *,
    timeout_s: float = 60.0,
    poll_interval_s: float = 0.25,
) -> Iterator[str]:
    """Acquire non-blocking cross-platform exclusive lock with bounded timeout (live execute paths only)."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o644)
    deadline = time.monotonic() + float(timeout_s)
    acquired = False
    try:
        while True:
            try:
                acquire_file_lock(fd, blocking=False)
                acquired = True
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting {timeout_s:.1f}s for GPU lock {path}") from exc
                time.sleep(poll_interval_s)
        yield str(path)
    finally:
        if acquired:
            with contextlib.suppress(OSError):
                release_file_lock(fd)
        with contextlib.suppress(OSError):
            os.close(fd)


def run_owned_gpu_subprocess(
    cmd: Sequence[str],
    *,
    lock_path: str | Path = DEFAULT_GPU_LOCK_PATH,
    lock_timeout_s: float = 60.0,
    wall_s: float = 3600.0,
    cap_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
    max_idle_vram_mib: float = DEFAULT_MAX_IDLE_VRAM_MIB,
    min_admission_ram_gib: float = DEFAULT_MIN_ADMISSION_RAM_GIB,
    hard_min_ram_gib: float = DEFAULT_HARD_MIN_RAM_GIB,
    poll_interval_s: float = 0.5,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    log_path: str | Path | None = None,
    require_offline: bool = True,
    require_idle_release: bool = True,
    post_idle_timeout_s: float = 30.0,
    vram_fn: Callable[[], float] | None = None,
    ram_fn: Callable[[], float] | None = None,
    ps_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    check_conflicts: bool = True,
    device: str = "cuda:0",
    owner_pid_env_key: str = "SO101_OWNER_PID",
) -> dict[str, Any]:
    """Run one owned child subprocess under exclusive flock, admission checks, caps, and PGID reaping.

    Returns a telemetry dict with ``status`` (``"pass"`` or ``"hold"``), ``exit_code``,
    ``idle_vram_mib``, ``peak_vram_mib``, ``min_host_ram_gib``, ``after_vram_mib``,
    ``after_host_ram_gib``, ``wall_s``, ``cleanup_completed``, ``owner_signal``, and ``error``.
    """
    enforce_live_gpu_guards(
        execute=True,
        explicit_go=True,
        device=device,
        lock_path=str(lock_path),
        check_conflicts=check_conflicts,
        require_offline=require_offline,
        ps_runner=ps_runner,
    )
    q_vram = query_total_gpu_vram_mib_strict if vram_fn is None else vram_fn
    q_ram = read_host_available_ram_gib if ram_fn is None else ram_fn

    result: dict[str, Any] = {
        "status": "hold",
        "exit_code": None,
        "idle_vram_mib": None,
        "peak_vram_mib": 0.0,
        "min_host_ram_gib": None,
        "after_vram_mib": None,
        "after_host_ram_gib": None,
        "wall_s": 0.0,
        "pgid_reaped": False,
        "post_idle_verified": None,
        "post_idle_error": None,
        "cleanup_completed": False,
        "owner_signal": None,
        "lock_path": str(lock_path),
        "cap_vram_mib": float(cap_vram_mib),
        "error": None,
    }
    flag = InterruptFlag()
    prev_handlers = {sig: signal.signal(sig, flag.handler) for sig in (signal.SIGTERM, signal.SIGINT)}
    t0 = time.monotonic()
    deadline = t0 + float(wall_s)
    peak_vram = 0.0
    min_ram = float("inf")
    child: subprocess.Popen[Any] | None = None
    log_fh = None

    try:
        with acquire_gpu_lock(str(lock_path), timeout_s=float(lock_timeout_s)):
            flag.check()
            idle_vram = float(q_vram())
            idle_ram = float(q_ram())
            result["idle_vram_mib"] = idle_vram
            peak_vram = idle_vram
            min_ram = idle_ram
            if idle_vram >= float(max_idle_vram_mib):
                raise RuntimeError(
                    f"GPU not idle at admission: {idle_vram:.1f} MiB >= {max_idle_vram_mib:.1f} MiB"
                )
            if idle_ram < float(min_admission_ram_gib):
                raise RuntimeError(
                    f"Host RAM below admission floor: {idle_ram:.2f} GiB < {min_admission_ram_gib:.2f} GiB"
                )

            child_env = dict(os.environ)
            if env:
                child_env.update({str(k): str(v) for k, v in env.items()})
            child_env[owner_pid_env_key] = str(os.getpid())
            child_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
            child_env.setdefault("SO101_IDLE_MIB", f"{idle_vram:.3f}")

            stdout_target: Any = None
            stderr_target: Any = None
            if log_path is not None:
                lp = Path(log_path)
                lp.parent.mkdir(parents=True, exist_ok=True)
                log_fh = lp.open("x", encoding="utf-8")
                stdout_target = log_fh
                stderr_target = subprocess.STDOUT

            child = spawn_owned_subprocess(
                cmd,
                env=child_env,
                cwd=cwd,
                stdout=stdout_target,
                stderr=stderr_target,
            )
            primary_exc: Exception | None = None
            try:
                while child.poll() is None:
                    flag.check()
                    v_now = float(q_vram())
                    r_now = float(q_ram())
                    peak_vram = max(peak_vram, v_now)
                    min_ram = min(min_ram, r_now)
                    if v_now > float(cap_vram_mib):
                        raise RuntimeError(f"Total GPU VRAM cap exceeded: {v_now:.1f} > {cap_vram_mib:.1f} MiB")
                    if r_now < float(hard_min_ram_gib):
                        raise RuntimeError(f"Host RAM hard floor breached: {r_now:.2f} < {hard_min_ram_gib:.2f} GiB")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Owned subprocess exceeded wall budget ({wall_s:.1f} s)")
                    time.sleep(float(poll_interval_s))
                flag.check()
                result["exit_code"] = int(child.returncode)
                if int(child.returncode) != 0:
                    raise RuntimeError(f"Owned child exited non-zero: {child.returncode}")
            except Exception as exc:
                primary_exc = exc
            finally:
                # Reap owned PGID and release attached Win32 Job Object handle before releasing flock.
                cleaned = reap_owned_child_group(child)
                close_owned_subprocess_resources(child)
                result["pgid_reaped"] = cleaned
                if require_idle_release:
                    try:
                        after_v, after_r = await_gpu_idle(
                            flag,
                            time.monotonic() + float(post_idle_timeout_s),
                            max_seconds=float(post_idle_timeout_s),
                            max_idle_vram_mib=max_idle_vram_mib,
                            min_ram_gib=min_admission_ram_gib,
                            vram_fn=q_vram,
                            ram_fn=q_ram,
                            check_interrupt=False,
                            poll_interval_s=min(0.5, float(poll_interval_s)),
                        )
                        result["after_vram_mib"] = after_v
                        result["after_host_ram_gib"] = after_r
                        result["post_idle_verified"] = True
                        peak_vram = max(peak_vram, after_v)
                        min_ram = min(min_ram, after_r)
                    except Exception as idle_exc:
                        result["post_idle_verified"] = False
                        result["post_idle_error"] = f"{type(idle_exc).__name__}: {idle_exc}"
                result["cleanup_completed"] = bool(
                    cleaned and (not require_idle_release or result["post_idle_verified"] is True)
                )

            if primary_exc is not None:
                raise primary_exc
            if not result["cleanup_completed"]:
                raise RuntimeError(
                    result["post_idle_error"] or "Owned child PGID cleanup or post-idle verification failed"
                )
            result["status"] = "pass"
    except Exception as exc:
        result["status"] = "hold"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if log_fh is not None:
            with contextlib.suppress(OSError):
                log_fh.close()
        result["peak_vram_mib"] = round(peak_vram, 2)
        result["min_host_ram_gib"] = round(min_ram, 3) if math.isfinite(min_ram) else None
        result["wall_s"] = round(time.monotonic() - t0, 3)
        result["owner_signal"] = flag.signum
        if flag.signum is not None:
            result["status"] = "hold"
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)
    return result


def dispatch_isolated_worker(
    script_path: str | Path,
    worker_spec: Mapping[str, Any],
    result_out: str | Path,
    *,
    extra_env: Mapping[str, str] | None = None,
    timeout_s: float = 1800.0,
    python_exe: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Run one backend/task worker inside a fresh isolated child subprocess."""
    script = Path(script_path).resolve()
    out_path = Path(result_out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    spec_fd, spec_tmp = tempfile.mkstemp(prefix="so101_worker_spec_", suffix=".json", dir=str(out_path.parent))
    spec_path = Path(spec_tmp)
    try:
        with os.fdopen(spec_fd, "w", encoding="utf-8") as f:
            json.dump(dict(worker_spec), f, indent=2)
        env = os.environ.copy()
        if extra_env:
            env.update({str(k): str(v) for k, v in extra_env.items()})
        cmd = [
            python_exe or sys.executable,
            str(script),
            "--_worker-spec-json",
            str(spec_path),
            "--_worker-result-out",
            str(out_path),
        ]
        proc = runner(cmd, env=env, capture_output=True, text=True, timeout=float(timeout_s))
        if proc.returncode != 0:
            partial_res: dict[str, Any] | None = None
            if out_path.is_file():
                with contextlib.suppress(Exception):
                    loaded = json.loads(out_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        partial_res = loaded
            raise WorkerExecutionError(
                f"Isolated worker {script.name} failed (rc={proc.returncode}): "
                f"stderr={proc.stderr[-1500:]!r} stdout={proc.stdout[-800:]!r}",
                returncode=int(proc.returncode),
                stdout_tail=proc.stdout[-1500:],
                stderr_tail=proc.stderr[-1500:],
                worker_result=partial_res,
            )
        if not out_path.is_file():
            raise RuntimeError(f"Isolated worker {script.name} exited 0 but did not write {out_path}")
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        with contextlib.suppress(OSError):
            spec_path.unlink()


def _query_nvidia_smi_pid_mib(pid: int) -> float | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode != 0:
            return None
        total = 0.0
        found = False
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                if int(parts[0]) == pid:
                    total += float(parts[1])
                    found = True
            except ValueError:
                continue
        return total if found else None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


class ProcessVramMonitor:
    """PID-scoped peak GPU VRAM tracker across PyTorch, Warp, OptiX, and OVRTX allocations."""

    def __init__(self, interval_s: float = 0.15) -> None:
        self._pid = os.getpid()
        self._interval_s = float(interval_s)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.peak_nvml_mib: float = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def sample(self) -> None:
        val = _query_nvidia_smi_pid_mib(self._pid)
        if val is not None:
            with self._lock:
                if val > self.peak_nvml_mib:
                    self.peak_nvml_mib = val

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self._interval_s)

    def peak_mib(self) -> float:
        torch_peak = 0.0
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch_peak = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        with self._lock:
            return max(self.peak_nvml_mib, torch_peak)

    def __enter__(self) -> ProcessVramMonitor:
        self.sample()
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.sample()


__all__ = [
    "DEFAULT_GPU_LOCK_PATH",
    "DEFAULT_HARD_MIN_RAM_GIB",
    "DEFAULT_MAX_IDLE_VRAM_MIB",
    "DEFAULT_MAX_TOTAL_VRAM_MIB",
    "DEFAULT_MIN_ADMISSION_RAM_GIB",
    "InterruptFlag",
    "ProcessVramMonitor",
    "WorkerExecutionError",
    "acquire_gpu_lock",
    "await_gpu_idle",
    "detect_conflicting_gpu_training_processes",
    "dispatch_isolated_worker",
    "enforce_live_gpu_guards",
    "query_total_gpu_vram_mib_strict",
    "read_host_available_ram_gib",
    "read_host_memory_telemetry",
    "read_shm_used_mib",
    "reap_owned_child_group",
    "run_owned_gpu_subprocess",
    "spawn_owned_subprocess",
]
