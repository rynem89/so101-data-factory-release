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
from bimanual_so101.core.ownership import check_canonical_owner_pid, verify_canonical_owner_pid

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


_WINDOWS_KNOWN_GFX_ENGINES: frozenset[str] = frozenset(
    {
        "3d",
        "copy",
        "videodecode",
        "videoencode",
        "videoprocessing",
        "videocodec",
        "vr",
        "overlay",
        "legacyoverlay",
        "ofa",
        "gdi",
        "highpriority3d",
        "highprioritygraphics",
        "legacympeg",
        "security",
        "graphics",
    }
)
_WINDOWS_NUMBERED_GFX_PREFIXES: tuple[str, ...] = (
    "ofa_",
    "copy_",
    "videodecode_",
    "videoencode_",
    "videoprocessing_",
    "videocodec_",
)
_WINDOWS_AUTH_VENDOR_TOKENS: tuple[str, ...] = (
    "microsoft windows",
    "microsoft corporation",
    "intel corporation",
    "intel(r)",
    "nvidia corporation",
    "advanced micro devices",
)
_WINDOWS_TYPED_COMPUTE_TYPES: frozenset[str] = frozenset({"C", "C+G"})
_WINDOWS_STRICT_COMPUTE_ONLY_TYPES: frozenset[str] = frozenset({"C"})
_WINDOWS_CUDA_DLL_EXACT: frozenset[str] = frozenset({"nvcuda.dll", "nvcuda64.dll"})
_WINDOWS_CUDA_DLL_PREFIXES: tuple[str, ...] = (
    "cudart",
    "cublas",
    "cudnn",
    "nvrtc",
    "cusolver",
    "cufft",
    "curand",
    "cusparse",
)
_WINDOWS_DEFAULT_WDDM_IDLE_CAP_MIB: float = 2048.0
_WIN_JOB_FALLBACK_LOCK = threading.Lock()


def _is_windows_known_non_compute_engine(eng: str) -> bool:
    """Return True strictly for verified fixed-function graphics/media engines.

    Any ``compute*``, ``cuda*``, or unrecognized engine string returns False (fail-closed).
    Recognizes Microsoft ``LegacyOverlay`` and NVIDIA Optical Flow Accelerator (``OFA``/``OFA_0``).
    """
    eng_low = str(eng).strip().lower()
    if not eng_low:
        return False
    if "compute" in eng_low or "cuda" in eng_low:
        return False
    if eng_low in _WINDOWS_KNOWN_GFX_ENGINES:
        return True
    for pfx in _WINDOWS_NUMBERED_GFX_PREFIXES:
        if eng_low.startswith(pfx) and eng_low[len(pfx) :].isdigit():
            return True
    return False


def _is_cuda_dll_name(name: str) -> bool:
    leaf = str(name).replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
    if leaf in _WINDOWS_CUDA_DLL_EXACT:
        return True
    return leaf.endswith(".dll") and any(leaf.startswith(pfx) for pfx in _WINDOWS_CUDA_DLL_PREFIXES)


def _is_authoritative_windows_protected_path(path: str | None) -> bool:
    """Verify strictly that an executable path resides in an authoritative OS/GPU directory.

    Allowed roots:
    - ``%SystemRoot%\\System32\\`` (including ``DriverStore\\FileRepository\\``)
    - ``%SystemRoot%\\SystemApps\\``
    - ``%ProgramFiles%\\WindowsApps\\``
    - ``%ProgramFiles%\\Intel\\``
    """
    import ntpath

    if not path or not isinstance(path, str):
        return False
    raw = path.strip()
    if not raw or raw.startswith("\\\\") or raw.startswith("//"):
        return False
    if len(raw) < 4 or raw[1] != ":" or not raw[0].isalpha():
        return False
    if ".." in raw.replace("/", "\\").split("\\"):
        return False
    norm = ntpath.normpath(raw.replace("/", "\\")).lower()
    if norm.endswith("\\") or not norm.endswith(".exe"):
        return False
    sys_root = ntpath.normpath((os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows").replace("/", "\\")).rstrip("\\").lower()
    prog_files = ntpath.normpath((os.environ.get("ProgramFiles") or r"C:\Program Files").replace("/", "\\")).rstrip("\\").lower()
    allowed_prefixes = (
        f"{sys_root}\\system32\\",
        f"{sys_root}\\systemapps\\",
        f"{prog_files}\\windowsapps\\",
        f"{prog_files}\\intel\\",
    )
    return any(norm.startswith(pfx) for pfx in allowed_prefixes)


def _is_verified_windows_system_compositor_path(path: str | None) -> bool:
    """Backward-compatible wrapper around ``_is_authoritative_windows_protected_path``."""
    return _is_authoritative_windows_protected_path(path)


def _verify_windows_authenticode_vendor(image_path: str) -> tuple[bool, str]:
    """Verify Windows Authenticode signature AND OS/GPU vendor publisher (fail-closed).

    Uses ``wintrust.dll`` ``WinVerifyTrust`` (``WINTRUST_ACTION_GENERIC_VERIFY_V2``) with
    ``WTD_REVOKE_NONE`` (no network hangs) and extracts the signer certificate display/RDN
    subject via ``crypt32.dll``. Never whitelists app filenames.
    """
    if os.name != "nt":
        return False, "not_windows"
    if not image_path or not isinstance(image_path, str):
        return False, "empty_path"
    import ctypes
    from ctypes import wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _WINTRUST_FILE_INFO(ctypes.Structure):
        _fields_ = [
            ("cbStruct", wintypes.DWORD),
            ("pcwszFilePath", wintypes.LPCWSTR),
            ("hFile", wintypes.HANDLE),
            ("pgKnownSubject", ctypes.POINTER(_GUID)),
        ]

    class _WINTRUST_DATA(ctypes.Structure):
        _fields_ = [
            ("cbStruct", wintypes.DWORD),
            ("pPolicyCallbackData", ctypes.c_void_p),
            ("pSIPClientData", ctypes.c_void_p),
            ("dwUIChoice", wintypes.DWORD),
            ("fdwRevocationChecks", wintypes.DWORD),
            ("dwUnionChoice", wintypes.DWORD),
            ("pFile", ctypes.POINTER(_WINTRUST_FILE_INFO)),
            ("dwStateAction", wintypes.DWORD),
            ("hWVTStateData", wintypes.HANDLE),
            ("pwszURLReference", wintypes.LPCWSTR),
            ("dwProvFlags", wintypes.DWORD),
            ("dwUIContext", wintypes.DWORD),
            ("pSignatureSettings", ctypes.c_void_p),
        ]

    try:
        # WINTRUST_ACTION_GENERIC_VERIFY_V2 = {00AAC56B-CD44-11D0-8CC2-00C04FC295EE}
        action_guid = _GUID(
            0x00AAC56B,
            0xCD44,
            0x11D0,
            (ctypes.c_ubyte * 8)(0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE),
        )
        file_info = _WINTRUST_FILE_INFO()
        file_info.cbStruct = ctypes.sizeof(_WINTRUST_FILE_INFO)
        file_info.pcwszFilePath = image_path
        file_info.hFile = None
        file_info.pgKnownSubject = None

        wt_data = _WINTRUST_DATA()
        wt_data.cbStruct = ctypes.sizeof(_WINTRUST_DATA)
        wt_data.dwUIChoice = 2  # WTD_UI_NONE
        wt_data.fdwRevocationChecks = 0  # WTD_REVOKE_NONE
        wt_data.dwUnionChoice = 1  # WTD_CHOICE_FILE
        wt_data.pFile = ctypes.pointer(file_info)
        wt_data.dwStateAction = 1  # WTD_STATEACTION_VERIFY
        wt_data.dwProvFlags = 0x00001000  # WTD_CACHE_ONLY_URL_RETRIEVAL

        wintrust = ctypes.WinDLL("wintrust", use_last_error=True)  # type: ignore[attr-defined]
        wintrust.WinVerifyTrust.argtypes = [wintypes.HWND, ctypes.POINTER(_GUID), ctypes.c_void_p]
        wintrust.WinVerifyTrust.restype = ctypes.c_long

        status = int(wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data)))
        try:
            if status != 0:
                return False, f"winverifytrust_status=0x{(status & 0xFFFFFFFF):08X}"
        finally:
            wt_data.dwStateAction = 2  # WTD_STATEACTION_CLOSE
            with contextlib.suppress(Exception):
                wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data))

        # Extract verified signer certificate subject via crypt32.dll.
        crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)  # type: ignore[attr-defined]
        crypt32.CryptQueryObject.argtypes = [
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(wintypes.HANDLE),
            ctypes.POINTER(wintypes.HANDLE),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        crypt32.CryptQueryObject.restype = wintypes.BOOL
        crypt32.CryptMsgGetParam.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.DWORD),
        ]
        crypt32.CryptMsgGetParam.restype = wintypes.BOOL
        crypt32.CertFindCertificateInStore.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        crypt32.CertFindCertificateInStore.restype = ctypes.c_void_p
        crypt32.CertGetNameStringW.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.LPWSTR,
            wintypes.DWORD,
        ]
        crypt32.CertGetNameStringW.restype = wintypes.DWORD
        crypt32.CertFreeCertificateContext.argtypes = [ctypes.c_void_p]
        crypt32.CertFreeCertificateContext.restype = wintypes.BOOL
        crypt32.CertCloseStore.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        crypt32.CertCloseStore.restype = wintypes.BOOL
        crypt32.CryptMsgClose.argtypes = [wintypes.HANDLE]
        crypt32.CryptMsgClose.restype = wintypes.BOOL

        class _CRYPTOAPI_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

        class _CRYPT_ALGORITHM_IDENTIFIER(ctypes.Structure):
            _fields_ = [
                ("pszObjId", ctypes.c_char_p),
                ("Parameters", _CRYPTOAPI_BLOB),
            ]

        class _CERT_INFO(ctypes.Structure):
            _fields_ = [
                ("dwVersion", wintypes.DWORD),
                ("SerialNumber", _CRYPTOAPI_BLOB),
                ("SignatureAlgorithm", _CRYPT_ALGORITHM_IDENTIFIER),
                ("Issuer", _CRYPTOAPI_BLOB),
            ]

        encoding = wintypes.DWORD(0)
        content_type = wintypes.DWORD(0)
        format_type = wintypes.DWORD(0)
        h_store = wintypes.HANDLE()
        h_msg = wintypes.HANDLE()
        # CERT_QUERY_OBJECT_FILE=1, CONTENT_FLAG_PKCS7_SIGNED_EMBED=0x400, FORMAT_FLAG_BINARY=2
        ok_q = crypt32.CryptQueryObject(
            1,
            ctypes.c_wchar_p(image_path),
            0x400,
            2,
            0,
            ctypes.byref(encoding),
            ctypes.byref(content_type),
            ctypes.byref(format_type),
            ctypes.byref(h_store),
            ctypes.byref(h_msg),
            None,
        )
        signer_text = ""
        if ok_q and h_store and h_msg:
            try:
                # CMSG_SIGNER_INFO_PARAM = 6
                info_sz = wintypes.DWORD(0)
                if crypt32.CryptMsgGetParam(h_msg, 6, 0, None, ctypes.byref(info_sz)) and info_sz.value > 0:
                    buf = (ctypes.c_ubyte * info_sz.value)()
                    if crypt32.CryptMsgGetParam(h_msg, 6, 0, buf, ctypes.byref(info_sz)):
                        # CMSG_SIGNER_INFO starts with dwVersion, Issuer blob, SerialNumber blob.
                        class _CMSG_SIGNER_INFO_HEAD(ctypes.Structure):
                            _fields_ = [
                                ("dwVersion", wintypes.DWORD),
                                ("Issuer", _CRYPTOAPI_BLOB),
                                ("SerialNumber", _CRYPTOAPI_BLOB),
                            ]

                        si_head = _CMSG_SIGNER_INFO_HEAD.from_buffer(buf)
                        cert_info = _CERT_INFO()
                        cert_info.Issuer = si_head.Issuer
                        cert_info.SerialNumber = si_head.SerialNumber
                        # CERT_FIND_SUBJECT_CERT = 0x000B0000; X509_ASN_ENCODING|PKCS_7_ASN_ENCODING = 0x10001
                        p_ctx = crypt32.CertFindCertificateInStore(
                            h_store,
                            0x00010001,
                            0,
                            0x000B0000,
                            ctypes.byref(cert_info),
                            None,
                        )
                        if p_ctx:
                            try:
                                # CERT_NAME_RDN_TYPE = 2
                                ch_len = crypt32.CertGetNameStringW(p_ctx, 2, 0, None, None, 0)
                                if ch_len > 1:
                                    name_buf = ctypes.create_unicode_buffer(ch_len)
                                    crypt32.CertGetNameStringW(p_ctx, 2, 0, None, name_buf, ch_len)
                                    signer_text = name_buf.value.strip()
                            finally:
                                crypt32.CertFreeCertificateContext(p_ctx)
            finally:
                with contextlib.suppress(Exception):
                    crypt32.CertCloseStore(h_store, 0)
                with contextlib.suppress(Exception):
                    crypt32.CryptMsgClose(h_msg)

        if not signer_text:
            # Fallback for catalog-signed Windows OS binaries (e.g. dwm.exe) where embedded PKCS7 is absent.
            try:
                ps = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        "$s = Get-AuthenticodeSignature -LiteralPath $env:_SO101_SIG_PATH; "
                        "if ($s.Status -eq 'Valid' -and $s.SignerCertificate) { $s.SignerCertificate.Subject }",
                    ],
                    env={**os.environ, "_SO101_SIG_PATH": image_path},
                    capture_output=True,
                    text=True,
                    timeout=8.0,
                    check=False,
                )
                if ps.returncode == 0:
                    signer_text = (ps.stdout or "").strip()
            except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                signer_text = ""

        if not signer_text:
            return False, "signer_subject_unavailable"
        low = signer_text.lower()
        if any(tok in low for tok in _WINDOWS_AUTH_VENDOR_TOKENS):
            return True, signer_text[:240]
        return False, f"untrusted_signer:{signer_text[:160]}"
    except Exception as exc:
        return False, f"authenticode_error:{type(exc).__name__}"


def _query_windows_target_adapter_luid(
    *,
    target_product_name: str | None = None,
    target_gpu_index: int = 0,
) -> str | None:
    """Resolve the target NVIDIA (``VendorId=0x10DE``) DXGI ``AdapterLuid`` on Windows.

    Formats strictly as ``luid_0x{HighPart:08X}_0x{LowPart:08X}`` matching Windows PDH
    ``GPU Engine`` instance names. Cross-checks ``target_product_name`` when multiple
    NVIDIA hardware adapters are present; returns ``None`` if unresolvable or ambiguous.
    """
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _LUID(ctypes.Structure):
        _fields_ = [
            ("LowPart", wintypes.DWORD),
            ("HighPart", wintypes.LONG),
        ]

    class _DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [
            ("Description", wintypes.WCHAR * 128),
            ("VendorId", wintypes.UINT),
            ("DeviceId", wintypes.UINT),
            ("SubSysId", wintypes.UINT),
            ("Revision", wintypes.UINT),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", _LUID),
            ("Flags", wintypes.UINT),
        ]

    def _com_release(ptr: ctypes.c_void_p) -> None:
        if not ptr or not ptr.value:
            return
        try:
            vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            release_fn = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])  # type: ignore[attr-defined]
            release_fn(ptr)
        except Exception:
            pass

    try:
        dxgi = ctypes.WinDLL("dxgi")  # type: ignore[attr-defined]
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long
        # IID_IDXGIFactory1 = {770AAE78-F26F-4DBA-A829-253C83D1B387}
        iid_factory1 = _GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        factory = ctypes.c_void_p()
        hr = int(dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory)))
        if hr != 0 or not factory.value:
            return None
        try:
            f_vtbl = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            # IDXGIFactory1::EnumAdapters1 is vtable slot 12.
            enum_adapters1 = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
                ctypes.c_long,
                ctypes.c_void_p,
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
            )(f_vtbl[12])
            nvidia_adapters: list[tuple[str, str]] = []
            idx = 0
            while True:
                adapter = ctypes.c_void_p()
                ehr = int(enum_adapters1(factory, wintypes.UINT(idx), ctypes.byref(adapter)))
                idx += 1
                if ehr != 0 or not adapter.value:
                    break
                try:
                    a_vtbl = ctypes.cast(adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                    # IDXGIAdapter1::GetDesc1 is vtable slot 10.
                    get_desc1 = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
                        ctypes.c_long,
                        ctypes.c_void_p,
                        ctypes.POINTER(_DXGI_ADAPTER_DESC1),
                    )(a_vtbl[10])
                    desc = _DXGI_ADAPTER_DESC1()
                    if int(get_desc1(adapter, ctypes.byref(desc))) != 0:
                        continue
                    # Skip software renderers (DXGI_ADAPTER_FLAG_SOFTWARE = 2).
                    if desc.Flags & 2:
                        continue
                    if int(desc.VendorId) == 0x10DE:
                        high_u32 = int(desc.AdapterLuid.HighPart) & 0xFFFFFFFF
                        low_u32 = int(desc.AdapterLuid.LowPart) & 0xFFFFFFFF
                        luid_str = f"luid_0x{high_u32:08X}_0x{low_u32:08X}"
                        nvidia_adapters.append((luid_str, str(desc.Description).strip()))
                finally:
                    _com_release(adapter)
            if not nvidia_adapters:
                return None
            if len(nvidia_adapters) == 1:
                return nvidia_adapters[0][0]
            if target_product_name:
                needle = target_product_name.strip().lower()
                matches = [lu for lu, nm in nvidia_adapters if needle in nm.lower() or nm.lower() in needle]
                if len(matches) == 1:
                    return matches[0]
            if 0 <= int(target_gpu_index) < len(nvidia_adapters) and not target_product_name:
                return nvidia_adapters[int(target_gpu_index)][0]
            return None
        finally:
            _com_release(factory)
    except Exception:
        return None


def _query_windows_process_modules(pid: int) -> tuple[str, list[str]]:
    """Inspect loaded DLL names of ``pid`` via Win32 Toolhelp32 snapshot.

    Returns ``("ok", modules)``, ``("access_denied", [])`` (ERROR_ACCESS_DENIED=5),
    or ``("error", [])`` (fail-closed on any unexpected failure).
    """
    if os.name != "nt" or int(pid) <= 0:
        return "error", []
    import ctypes
    from ctypes import wintypes

    th32cs_snapmodule = 0x00000008
    th32cs_snapmodule32 = 0x00000010
    invalid_handle = ctypes.c_void_p(-1).value
    error_access_denied = 5
    error_bad_length = 24

    class _MODULEENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("th32ModuleID", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("GlblcntUsage", wintypes.DWORD),
            ("ProccntUsage", wintypes.DWORD),
            ("modBaseAddr", ctypes.c_void_p),
            ("modBaseSize", wintypes.DWORD),
            ("hModule", wintypes.HANDLE),
            ("szModule", wintypes.WCHAR * 256),
            ("szExePath", wintypes.WCHAR * 260),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Module32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MODULEENTRY32W)]
    k32.Module32FirstW.restype = wintypes.BOOL
    k32.Module32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MODULEENTRY32W)]
    k32.Module32NextW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    snap = None
    for _ in range(3):
        ctypes.set_last_error(0)
        snap = k32.CreateToolhelp32Snapshot(th32cs_snapmodule | th32cs_snapmodule32, int(pid))
        if snap and snap != invalid_handle:
            break
        err = ctypes.get_last_error()
        if err == error_bad_length:
            time.sleep(0.02)
            continue
        if err == error_access_denied:
            return "access_denied", []
        return "error", []
    if not snap or snap == invalid_handle:
        return "error", []
    try:
        entry = _MODULEENTRY32W()
        entry.dwSize = ctypes.sizeof(_MODULEENTRY32W)
        modules: list[str] = []
        if k32.Module32FirstW(snap, ctypes.byref(entry)):
            while True:
                if entry.szModule:
                    modules.append(str(entry.szModule))
                if not k32.Module32NextW(snap, ctypes.byref(entry)):
                    break
        return "ok", modules
    except Exception:
        return "error", []
    finally:
        with contextlib.suppress(Exception):
            k32.CloseHandle(snap)


def _get_win_job_lock(child: Any) -> threading.Lock:
    lock = getattr(child, "_so101_win_job_lock", None)
    if isinstance(lock, type(_WIN_JOB_FALLBACK_LOCK)):
        return lock
    return _WIN_JOB_FALLBACK_LOCK


def close_owned_subprocess_resources(
    child: subprocess.Popen[Any] | None,
    *,
    close_handle_fn: Callable[[Any], Any] | None = None,
    terminate_job: bool = False,
) -> bool:
    """Explicitly release any attached Win32 Job Object handle at most once (lock-serialized)."""
    if child is None:
        return False
    lock = _get_win_job_lock(child)
    with lock:
        if getattr(child, "_so101_win_job_closed", False):
            return False
        job = getattr(child, "_so101_win_job", None)
        if job is None:
            return False
        child._so101_win_job = None  # type: ignore[attr-defined]
        child._so101_win_job_closed = True  # type: ignore[attr-defined]
    if close_handle_fn is not None:
        close_handle_fn(job)
    else:
        _terminate_and_close_windows_job(job, terminate=terminate_job)
    return True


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
        child._so101_win_job_lock = threading.Lock()  # type: ignore[attr-defined]
        child._so101_win_job_closed = False  # type: ignore[attr-defined]
        child._so101_win_job = None  # type: ignore[attr-defined]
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
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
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
    has_job = getattr(child, "_so101_win_job", None) is not None
    snap_fn = _snapshot_windows_ppid_map if ppid_snapshot_fn is None else ppid_snapshot_fn
    owned_pids: set[int] = {int(child.pid)}
    snapshot_ok = False
    if not has_job:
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
        if has_job:
            close_owned_subprocess_resources(child, terminate_job=True)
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
        close_owned_subprocess_resources(child, terminate_job=has_job)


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


def _set_sedebug_privilege(enable: bool) -> bool:
    """Enable or disable ``SeDebugPrivilege`` on the current Windows token (read-only helper).

    Clean no-op returning ``False`` when running non-elevated (``ERROR_NOT_ALL_ASSIGNED=1300``).
    Always pair ``enable=True`` with ``enable=False`` via ``_scoped_sedebug_privilege()`` so
    elevated privilege is NEVER left active across child simulation or training processes.
    """
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class _LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class _LUID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Luid", _LUID), ("Attributes", wintypes.DWORD)]

    class _TOKEN_PRIVILEGES(ctypes.Structure):
        _fields_ = [("PrivilegeCount", wintypes.DWORD), ("Privileges", _LUID_AND_ATTRIBUTES * 1)]

    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        adv = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
        adv.OpenProcessToken.restype = wintypes.BOOL
        adv.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.POINTER(_LUID)]
        adv.LookupPrivilegeValueW.restype = wintypes.BOOL
        adv.AdjustTokenPrivileges.argtypes = [
            wintypes.HANDLE,
            wintypes.BOOL,
            ctypes.POINTER(_TOKEN_PRIVILEGES),
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        adv.AdjustTokenPrivileges.restype = wintypes.BOOL

        h_tok = wintypes.HANDLE()
        # TOKEN_ADJUST_PRIVILEGES (0x0020) | TOKEN_QUERY (0x0008) = 0x0028
        if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0028, ctypes.byref(h_tok)):
            return False
        try:
            luid = _LUID()
            if not adv.LookupPrivilegeValueW(None, "SeDebugPrivilege", ctypes.byref(luid)):
                return False
            tp = _TOKEN_PRIVILEGES()
            tp.PrivilegeCount = 1
            tp.Privileges[0].Luid = luid
            tp.Privileges[0].Attributes = 0x00000002 if enable else 0  # SE_PRIVILEGE_ENABLED or 0
            ctypes.set_last_error(0)
            ok = bool(adv.AdjustTokenPrivileges(h_tok, False, ctypes.byref(tp), ctypes.sizeof(tp), None, None))
            return ok and ctypes.get_last_error() == 0
        finally:
            with contextlib.suppress(Exception):
                k32.CloseHandle(h_tok)
    except Exception:
        return False


def _try_enable_sedebug_privilege() -> bool:
    """Backward-compatible wrapper returning whether ``SeDebugPrivilege`` could be enabled."""
    return _set_sedebug_privilege(True)


@contextlib.contextmanager
def _scoped_sedebug_privilege() -> Iterator[bool]:
    """Enable ``SeDebugPrivilege`` ONLY for the enclosed read-only query, then disable in ``finally:``."""
    enabled = _set_sedebug_privilege(True)
    try:
        yield enabled
    finally:
        if enabled:
            _set_sedebug_privilege(False)


def _query_windows_process_image_path(pid: int) -> str | None:
    """Resolve Windows full executable image path via QueryFullProcessImageNameW (64-bit safe).

    On ``ERROR_ACCESS_DENIED`` (5), scopes read-only ``SeDebugPrivilege`` strictly around the
    single retry of ``OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`` + ``QueryFullProcessImageNameW``
    and immediately disables it in ``finally:``.
    """
    if os.name != "nt" or int(pid) <= 0:
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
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

    def _read_from_handle(h_proc: Any) -> str | None:
        try:
            buf_len = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            if not k32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_len)):
                return None
            return buf.value
        finally:
            with contextlib.suppress(Exception):
                k32.CloseHandle(h_proc)

    # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    ctypes.set_last_error(0)
    h_proc = k32.OpenProcess(0x1000, False, int(pid))
    if h_proc:
        return _read_from_handle(h_proc)
    if ctypes.get_last_error() == 5:
        with _scoped_sedebug_privilege() as enabled:
            if not enabled:
                return None
            h_retry = k32.OpenProcess(0x1000, False, int(pid))
            if not h_retry:
                return None
            return _read_from_handle(h_retry)
    return None


def _query_windows_wts_process_sid(pid: int) -> dict[str, Any]:
    """Query session ID, process name, and kernel ``pUserSid`` via ``WTSEnumerateProcessesExW``."""
    out: dict[str, Any] = {
        "current_session_id": None,
        "pid_session_id": None,
        "wts_process_name": None,
        "wts_user_sid": None,
    }
    if os.name != "nt" or int(pid) <= 0:
        return out
    import ctypes
    from ctypes import wintypes

    class _WTS_PROCESS_INFO_EXW(ctypes.Structure):
        _fields_ = [
            ("SessionId", wintypes.DWORD),
            ("ProcessId", wintypes.DWORD),
            ("pProcessName", wintypes.LPWSTR),
            ("pUserSid", ctypes.c_void_p),
            ("NumberOfThreads", wintypes.DWORD),
            ("HandleCount", wintypes.DWORD),
            ("PagefileUsage", wintypes.DWORD),
            ("PeakPagefileUsage", wintypes.DWORD),
            ("WorkingSetSize", wintypes.DWORD),
            ("PeakWorkingSetSize", wintypes.DWORD),
            ("UserTime", ctypes.c_int64),
            ("KernelTime", ctypes.c_int64),
        ]

    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        wts = ctypes.WinDLL("wtsapi32", use_last_error=True)  # type: ignore[attr-defined]
        adv = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]

        k32.ProcessIdToSessionId.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        k32.ProcessIdToSessionId.restype = wintypes.BOOL
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        k32.LocalFree.restype = ctypes.c_void_p

        wts.WTSEnumerateProcessesExW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(wintypes.DWORD),
        ]
        wts.WTSEnumerateProcessesExW.restype = wintypes.BOOL
        wts.WTSFreeMemoryExW.argtypes = [wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        wts.WTSFreeMemoryExW.restype = wintypes.BOOL

        adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        adv.ConvertSidToStringSidW.restype = wintypes.BOOL

        cur_sess = wintypes.DWORD(0)
        pid_sess = wintypes.DWORD(0)
        if not k32.ProcessIdToSessionId(wintypes.DWORD(os.getpid()), ctypes.byref(cur_sess)):
            return out
        out["current_session_id"] = int(cur_sess.value)
        if k32.ProcessIdToSessionId(wintypes.DWORD(int(pid)), ctypes.byref(pid_sess)):
            out["pid_session_id"] = int(pid_sess.value)

        level = wintypes.DWORD(1)
        pp_info = ctypes.c_void_p()
        count = wintypes.DWORD(0)
        # WTS_CURRENT_SERVER_HANDLE = None
        if not wts.WTSEnumerateProcessesExW(None, ctypes.byref(level), cur_sess, ctypes.byref(pp_info), ctypes.byref(count)):
            return out
        try:
            if not pp_info.value or count.value == 0:
                return out
            arr = ctypes.cast(pp_info, ctypes.POINTER(_WTS_PROCESS_INFO_EXW * int(count.value))).contents
            target_pid = int(pid)
            for i in range(int(count.value)):
                row = arr[i]
                if int(row.ProcessId) != target_pid:
                    continue
                out["pid_session_id"] = int(row.SessionId)
                out["wts_process_name"] = str(row.pProcessName) if row.pProcessName else None
                if row.pUserSid:
                    sid_ptr = ctypes.c_void_p()
                    if adv.ConvertSidToStringSidW(row.pUserSid, ctypes.byref(sid_ptr)) and sid_ptr.value:
                        try:
                            out["wts_user_sid"] = ctypes.wstring_at(sid_ptr.value)
                        finally:
                            with contextlib.suppress(Exception):
                                k32.LocalFree(sid_ptr)
                break
        finally:
            with contextlib.suppress(Exception):
                # WTSTypeProcessInfoLevel1 = 1
                wts.WTSFreeMemoryExW(wintypes.DWORD(1), pp_info, count)
    except Exception:
        return out
    return out


def _parse_windows_gpu_engine_counters(
    stdout: str,
    *,
    target_luid: str | None = None,
) -> dict[int, dict[str, float]]:
    """Parse ``Get-Counter '\\GPU Engine(*)\\Utilization Percentage'`` output by PID & engtype.

    When ``target_luid`` is provided (e.g. ``"luid_0x00000000_0x00012345"``), only counter
    samples matching that adapter LUID are included.
    """
    import re as _re

    pat = _re.compile(r"pid_(\d+)_.*?_engtype_([A-Za-z0-9_]+)(?:[^=]*)=([0-9eE.+-]+)")
    luid_needle = target_luid.strip().lower() if target_luid else None
    result: dict[int, dict[str, float]] = {}
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if luid_needle and luid_needle not in line.lower():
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
    target_luid: str | None = None,
) -> dict[int, dict[str, float]] | None:
    """Query authoritative Windows GPU-Engine performance counters bound to ``target_luid``.

    Returns ``None`` on command failure so callers fail closed; returns ``{}`` when the query
    succeeded with zero samples matching ``target_luid`` (causing per-PID presence check to block).
    """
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
    return _parse_windows_gpu_engine_counters(proc.stdout, target_luid=target_luid)


def _parse_optional_mib(raw_text: str | None) -> float | None:
    """Parse MiB telemetry value; return None (unknown) for N/A — NEVER coerce unknown to 0.0."""
    if raw_text is None:
        return None
    text = str(raw_text).strip()
    if not text:
        return None
    up = text.upper()
    if up in ("[N/A]", "N/A", "NA", "NOT AVAILABLE", "[UNKNOWN ERROR]", "[INSUFFICIENT PERMISSIONS]", "[NOT FOUND]"):
        return None
    for suffix in ("MIB", "MB"):
        if up.endswith(suffix):
            text = text[: -len(suffix)].strip()
            break
    try:
        val = float(text)
    except ValueError:
        return None
    return val if (math.isfinite(val) and val >= 0.0) else None


def _parse_nvidia_smi_xml_processes(
    xml_text: str,
    *,
    my_pid: int,
    parent_pid: int,
) -> dict[str, Any]:
    """Parse authoritative ``nvidia-smi -q -x`` XML keeping exact process type (C/C+G/G) & memory.

    Distinguishes ``driver_total_vram_mib`` (device-level fb used) from ``per_process_vram_mib``
    (``None`` when WDDM reports ``N/A`` — never coerced to ``0.0``). Fails closed with
    ``RuntimeError`` on malformed XML or missing ``<gpu>`` elements.
    """
    import xml.etree.ElementTree as ET

    if not (xml_text or "").strip():
        raise RuntimeError("FAIL-CLOSED: empty nvidia-smi -q -x XML output")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise RuntimeError(f"FAIL-CLOSED: malformed nvidia-smi XML: {exc}") from exc
    gpus = root.findall("gpu")
    if not gpus:
        raise RuntimeError("FAIL-CLOSED: nvidia-smi XML contained no <gpu> elements")
    entries: list[dict[str, Any]] = []
    driver_total_vram_mib: float | None = None
    target_product_name: str | None = None
    for gpu_idx, gpu in enumerate(gpus):
        if gpu_idx == 0:
            prod_el = gpu.find("product_name")
            if prod_el is not None and (prod_el.text or "").strip():
                target_product_name = (prod_el.text or "").strip()
        fb_used_el = gpu.find("fb_memory_usage/used")
        if fb_used_el is not None:
            parsed_total = _parse_optional_mib(fb_used_el.text)
            if parsed_total is not None:
                driver_total_vram_mib = max(driver_total_vram_mib or 0.0, parsed_total)
        procs_el = gpu.find("processes")
        if procs_el is None:
            raise RuntimeError(f"FAIL-CLOSED: nvidia-smi XML gpu[{gpu_idx}] missing <processes> section")
        if len(procs_el) == 0:
            ptext = (procs_el.text or "").strip().lower()
            if ptext not in ("", "none"):
                raise RuntimeError(
                    f"FAIL-CLOSED: nvidia-smi XML gpu[{gpu_idx}] <processes> unsupported/unavailable: {procs_el.text!r}"
                )
        for pinfo in procs_el.findall("process_info"):
            pid_el = pinfo.find("pid")
            type_el = pinfo.find("type")
            name_el = pinfo.find("process_name")
            mem_el = pinfo.find("used_memory")
            pid_text = (pid_el.text or "").strip() if pid_el is not None else ""
            try:
                pid = int(pid_text)
            except ValueError:
                entries.append(
                    {
                        "pid": None,
                        "gpu_index": gpu_idx,
                        "process_type": (type_el.text or "").strip().upper() if type_el is not None else "UNKNOWN",
                        "process_name": (name_el.text or "").strip() if name_el is not None else "",
                        "used_memory_mib": None,
                        "per_process_vram_mib": None,
                        "driver_total_vram_mib": driver_total_vram_mib,
                        "cmd_preview": f"unknown-pid {pid_text!r}",
                        "source": "nvidia_smi_xml",
                    }
                )
                continue
            if pid <= 0:
                entries.append(
                    {
                        "pid": pid,
                        "gpu_index": gpu_idx,
                        "process_type": "UNKNOWN",
                        "process_name": (name_el.text or "").strip() if name_el is not None else "",
                        "used_memory_mib": None,
                        "per_process_vram_mib": None,
                        "driver_total_vram_mib": driver_total_vram_mib,
                        "cmd_preview": f"invalid-pid {pid}",
                        "source": "nvidia_smi_xml",
                    }
                )
                continue
            if pid in (my_pid, parent_pid):
                continue
            ptype = ((type_el.text or "").strip().upper() if type_el is not None else "") or "UNKNOWN"
            pname = (name_el.text or "").strip() if name_el is not None else ""
            mem_mib = _parse_optional_mib(mem_el.text if mem_el is not None else None)
            mem_label = f"{mem_mib:.1f} MiB" if mem_mib is not None else "N/A (unknown)"
            entries.append(
                {
                    "pid": pid,
                    "gpu_index": gpu_idx,
                    "process_type": ptype,
                    "process_name": pname,
                    "used_memory_mib": mem_mib,
                    "per_process_vram_mib": mem_mib,
                    "driver_total_vram_mib": driver_total_vram_mib,
                    "cmd_preview": f"[{ptype}] {pname} ({mem_label})"[:200],
                    "source": "nvidia_smi_xml",
                }
            )
    return {
        "driver_total_vram_mib": driver_total_vram_mib,
        "target_product_name": target_product_name,
        "pytorch_allocated_mib": None,
        "pytorch_reserved_mib": None,
        "processes": entries,
    }


def _query_nvml_adapter_processes(
    *,
    my_pid: int,
    parent_pid: int,
    adapter_index: int = 0,
    nvml_dll_path: str = "nvml.dll",
) -> list[dict[str, Any]] | None:
    """Query authoritative Windows NVML compute + graphics running processes on one adapter.

    Returns ``None`` if ``nvml.dll`` is unavailable or fails so caller falls back to
    ``nvidia-smi -q -x`` XML (never silently returning an empty allow result on error).
    """
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    nvml_na = 0xFFFFFFFFFFFFFFFF

    class _nvmlProcessInfo_t(ctypes.Structure):
        _fields_ = [
            ("pid", wintypes.UINT),
            ("usedGpuMemory", ctypes.c_ulonglong),
            ("gpuInstanceId", wintypes.UINT),
            ("computeInstanceId", wintypes.UINT),
        ]

    try:
        nvml = ctypes.WinDLL(nvml_dll_path)  # type: ignore[attr-defined]
    except OSError:
        return None
    try:
        nvml.nvmlInit_v2.argtypes = []
        nvml.nvmlInit_v2.restype = ctypes.c_int
        nvml.nvmlShutdown.argtypes = []
        nvml.nvmlShutdown.restype = ctypes.c_int
        nvml.nvmlDeviceGetHandleByIndex_v2.argtypes = [wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)]
        nvml.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        if nvml.nvmlInit_v2() != 0:
            return None
        try:
            dev = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(wintypes.UINT(adapter_index), ctypes.byref(dev)) != 0:
                return None

            def _read_list(fn_name: str) -> dict[int, float | None] | None:
                fn = getattr(nvml, fn_name, None)
                if fn is None:
                    return None
                fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.UINT), ctypes.POINTER(_nvmlProcessInfo_t)]
                fn.restype = ctypes.c_int
                count = wintypes.UINT(64)
                for _ in range(4):
                    buf = (_nvmlProcessInfo_t * count.value)()
                    rc = fn(dev, ctypes.byref(count), buf)
                    if rc == 0:
                        out: dict[int, float | None] = {}
                        for i in range(int(count.value)):
                            pid = int(buf[i].pid)
                            raw_mem = int(buf[i].usedGpuMemory)
                            mem_mib = None if raw_mem == nvml_na else (float(raw_mem) / (1024.0 * 1024.0))
                            out[pid] = mem_mib
                        return out
                    if rc == 7:  # NVML_ERROR_INSUFFICIENT_SIZE
                        count = wintypes.UINT(max(int(count.value) * 2, 128))
                        continue
                    return None
                return None

            comp = _read_list("nvmlDeviceGetComputeRunningProcesses_v3")
            gfx = _read_list("nvmlDeviceGetGraphicsRunningProcesses_v3")
            if comp is None or gfx is None:
                return None
            all_pids = sorted(set(comp) | set(gfx))
            entries: list[dict[str, Any]] = []
            for pid in all_pids:
                if pid in (my_pid, parent_pid):
                    continue
                in_c = pid in comp
                in_g = pid in gfx
                ptype = "C+G" if (in_c and in_g) else ("C" if in_c else "G")
                mem_mib = comp.get(pid) if in_c else gfx.get(pid)
                mem_label = f"{mem_mib:.1f} MiB" if mem_mib is not None else "N/A (unknown)"
                entries.append(
                    {
                        "pid": pid,
                        "gpu_index": adapter_index,
                        "process_type": ptype,
                        "process_name": _query_windows_process_image_path(pid) or "",
                        "used_memory_mib": mem_mib,
                        "per_process_vram_mib": mem_mib,
                        "driver_total_vram_mib": None,
                        "cmd_preview": f"[{ptype}] pid={pid} ({mem_label})",
                        "source": "nvml",
                    }
                )
            return entries
        finally:
            with contextlib.suppress(Exception):
                nvml.nvmlShutdown()
    except Exception:
        return None


def _classify_windows_wddm_typed_processes(
    entries: Sequence[Mapping[str, Any]],
    *,
    gpu_engines: Mapping[int, Mapping[str, float]] | None = None,
    process_path_fn: Callable[[int], str | None] = _query_windows_process_image_path,
    module_inspector_fn: Callable[[int], tuple[str, Sequence[str]]] | None = None,
    authenticode_fn: Callable[[str], tuple[bool, str]] | None = None,
    wts_sid_fn: Callable[[int], Mapping[str, Any] | None] | None = None,
    dwm_exists_fn: Callable[[str], bool] | None = None,
    driver_total_vram_mib: float | None = None,
    max_idle_vram_mib: float | None = None,
    max_total_vram_mib: float | None = None,
    resolved_adapter_luid: str | None = None,
) -> list[dict[str, Any]]:
    """Strict fail-closed WDDM classifier using authoritative process type (``C``, ``C+G``, ``G``).

    Rules (zero false negatives on WDDM ``[N/A]`` CUDA processes, zero app-name whitelisting):
    1. Unknown / missing / non-positive PID -> **BLOCK** fail-closed.
    2. Unknown / missing process type (not in ``{"C", "C+G", "G"}``) -> **BLOCK** fail-closed.
    3. Type ``C`` -> **BLOCK** unconditionally (even when ``per_process_vram_mib`` is
       ``None``/``[N/A]`` and even when GPU-Engine compute utilization is ``0%`` or absent).
    4. Type ``C+G`` -> admitted **only** when ALL hold:
       - ``driver_total_vram_mib`` is known (not ``None``, finite) and ``<= max_idle_vram_mib``,
       - target-RTX-LUID GPU-Engine counters are present (not ``None``) AND contain at least one
         verified non-compute engine for that PID (missing per-PID RTX engines -> **BLOCK**!),
       - zero ``compute*``, ``cuda*``, or unknown engine types for that PID, AND
       - EITHER Win32 loaded-module inspection returns ``("ok", modules)`` with zero CUDA DLLs
         (``nvcuda*.dll``, ``cudart*``, ``cublas*``, ``cudnn*``, ``nvrtc*``, ``cusolver*``,
         ``cufft*``, ``curand*``, ``cusparse*``), OR returns ``("access_denied", [])`` AND:
         (i) ``QueryFullProcessImageNameW`` resolves an authoritative protected OS/GPU directory
             passing Authenticode verification for an authoritative OS/GPU display vendor, OR
         (ii) when ``QueryFullProcessImageNameW`` returns ``None``, kernel-returned
              ``WTSEnumerateProcessesExW`` proves ``pid_session_id == current_session_id >= 1``,
              ``wts_user_sid == f"S-1-5-90-0-{current_session_id}"`` (reserved Window Manager SID),
              ``wts_process_name.lower() == "dwm.exe"``, AND on-disk
              ``%SystemRoot%\\System32\\dwm.exe`` exists and passes Microsoft Authenticode verification.
       Otherwise -> **BLOCK** fail-closed with full structured diagnostic JSON.
    5. Type ``G`` (absent from ``C`` list) with zero compute/CUDA/unknown engines -> **ALLOWED**
       (device-level VRAM caps still apply separately).
    """
    import ntpath

    _dwm_setup_hint = (
        "If Windows denies pUserSid or QueryFullProcessImageNameW for dwm.exe in a non-elevated shell, "
        "re-run the live preflight/simulation from an elevated PowerShell (read-only SeDebugPrivilege). "
        "No VRAM, RAM, or compute guard is weakened."
    )
    compute_only_pids = {
        int(e["pid"])
        for e in entries
        if isinstance(e.get("pid"), int)
        and int(e["pid"]) > 0
        and str(e.get("process_type") or "").strip().upper() in _WINDOWS_STRICT_COMPUTE_ONLY_TYPES
    }
    inspector = module_inspector_fn if module_inspector_fn is not None else (_query_windows_process_modules if os.name == "nt" else None)
    verifier = authenticode_fn if authenticode_fn is not None else (_verify_windows_authenticode_vendor if os.name == "nt" else None)
    wts_query = wts_sid_fn if wts_sid_fn is not None else (_query_windows_wts_process_sid if os.name == "nt" else None)
    exists_fn = dwm_exists_fn if dwm_exists_fn is not None else os.path.isfile

    def _attach_diagnostic(
        entry: dict[str, Any],
        *,
        reason: str,
        pid_val: Any,
        img_path: str | None = None,
        wts_sid: str | None = None,
        setup_hint: str | None = None,
    ) -> None:
        observed_engines = (
            dict(gpu_engines.get(pid_val, {}))
            if (gpu_engines is not None and isinstance(pid_val, int) and pid_val in gpu_engines)
            else None
        )
        diag = {
            "reason": reason,
            "pid": pid_val,
            "resolved_adapter_luid": resolved_adapter_luid,
            "driver_total_vram_mib": driver_total_vram_mib,
            "max_idle_vram_mib": max_idle_vram_mib,
            "max_total_vram_mib": max_total_vram_mib,
            "observed_target_luid_engines": observed_engines,
            "image_path": img_path,
            "wts_user_sid": wts_sid,
            "setup_hint": setup_hint,
        }
        entry["classification"] = reason
        entry.update(diag)
        entry["diagnostic"] = diag

    def _has_bad_engine(pid_val: int) -> str | None:
        if gpu_engines is None or pid_val not in gpu_engines:
            return None
        for eng_name in gpu_engines.get(pid_val, {}):
            eng_low = str(eng_name).strip().lower()
            if "compute" in eng_low or "cuda" in eng_low:
                return "blocked_compute_or_cuda_engine"
            if not _is_windows_known_non_compute_engine(eng_low):
                return "blocked_unknown_engine_type"
        return None

    conflicts: list[dict[str, Any]] = []
    for raw in entries:
        entry = dict(raw)
        pid = entry.get("pid")
        ptype = str(entry.get("process_type") or "").strip().upper()
        mem_mib = entry.get("per_process_vram_mib", entry.get("used_memory_mib"))
        entry["per_process_vram_mib"] = mem_mib
        entry["used_memory_mib"] = mem_mib

        if not isinstance(pid, int) or pid <= 0:
            _attach_diagnostic(entry, reason="blocked_unknown_pid", pid_val=pid)
            conflicts.append(entry)
            continue
        if ptype not in ("C", "C+G", "G"):
            _attach_diagnostic(entry, reason="blocked_unknown_process_type", pid_val=pid)
            conflicts.append(entry)
            continue
        if ptype in _WINDOWS_STRICT_COMPUTE_ONLY_TYPES or pid in compute_only_pids:
            reason_c = (
                "blocked_compute_or_mixed_process_na_vram"
                if mem_mib is None
                else "blocked_compute_or_mixed_process"
            )
            _attach_diagnostic(entry, reason=reason_c, pid_val=pid)
            conflicts.append(entry)
            continue

        if ptype == "C+G":
            if driver_total_vram_mib is None or not math.isfinite(float(driver_total_vram_mib)):
                _attach_diagnostic(entry, reason="blocked_mixed_process_unknown_device_vram", pid_val=pid)
                conflicts.append(entry)
                continue
            if max_idle_vram_mib is not None and float(driver_total_vram_mib) > float(max_idle_vram_mib):
                _attach_diagnostic(entry, reason="blocked_mixed_process_over_idle_cap", pid_val=pid)
                conflicts.append(entry)
                continue
            if gpu_engines is None:
                _attach_diagnostic(entry, reason="blocked_mixed_process_no_engine_counters", pid_val=pid)
                conflicts.append(entry)
                continue
            pid_eng_map = gpu_engines.get(pid)
            if not pid_eng_map:
                _attach_diagnostic(entry, reason="blocked_mixed_process_missing_target_luid_engines", pid_val=pid)
                conflicts.append(entry)
                continue
            bad_eng = _has_bad_engine(pid)
            if bad_eng is not None:
                _attach_diagnostic(entry, reason=bad_eng, pid_val=pid)
                conflicts.append(entry)
                continue
            if inspector is None:
                _attach_diagnostic(entry, reason="blocked_compute_or_mixed_process_na_vram", pid_val=pid)
                conflicts.append(entry)
                continue
            mod_status, modules = inspector(pid)
            if mod_status == "ok":
                loaded_cuda = [m for m in modules if _is_cuda_dll_name(m)]
                if loaded_cuda:
                    entry["cuda_modules"] = loaded_cuda[:8]
                    _attach_diagnostic(entry, reason="blocked_mixed_process_cuda_dll_loaded", pid_val=pid)
                    conflicts.append(entry)
                    continue
                # Verified non-CUDA WDDM desktop/Direct3D graphics client under idle cap
                # with positive non-compute engine presence on target RTX LUID.
                continue
            if mod_status == "access_denied":
                img_path = process_path_fn(pid)
                if img_path is not None:
                    if not _is_authoritative_windows_protected_path(img_path):
                        _attach_diagnostic(
                            entry,
                            reason="blocked_mixed_process_access_denied_non_protected_path",
                            pid_val=pid,
                            img_path=img_path,
                        )
                        conflicts.append(entry)
                        continue
                    if verifier is None:
                        _attach_diagnostic(
                            entry,
                            reason="blocked_mixed_process_access_denied_unverified",
                            pid_val=pid,
                            img_path=img_path,
                        )
                        conflicts.append(entry)
                        continue
                    sig_ok, sig_info = verifier(str(img_path))
                    if not sig_ok:
                        entry["authenticode_detail"] = sig_info
                        _attach_diagnostic(
                            entry,
                            reason="blocked_mixed_process_access_denied_unsigned_or_untrusted",
                            pid_val=pid,
                            img_path=img_path,
                        )
                        conflicts.append(entry)
                        continue
                    # Verified protected OS/GPU binary + valid Authenticode vendor signature
                    # + positive target-RTX-LUID non-compute engine presence.
                    continue

                # QueryFullProcessImageNameW returned None -> require ALL FOUR kernel-backed DWM proofs:
                # (a) pid_session_id == current_session_id >= 1,
                # (b) wts_user_sid == S-1-5-90-0-<current_session_id> AND wts_process_name == "dwm.exe",
                # (c) on-disk %SystemRoot%\System32\dwm.exe exists and passes Microsoft Authenticode,
                # (d) driver_total_vram_mib <= max_idle_vram_mib & non-compute target-RTX-LUID engines (verified above).
                wts_info = wts_query(pid) if wts_query is not None else None
                cur_sess = wts_info.get("current_session_id") if isinstance(wts_info, Mapping) else None
                pid_sess = wts_info.get("pid_session_id") if isinstance(wts_info, Mapping) else None
                wts_name = wts_info.get("wts_process_name") if isinstance(wts_info, Mapping) else None
                wts_sid = wts_info.get("wts_user_sid") if isinstance(wts_info, Mapping) else None
                expected_sid = f"S-1-5-90-0-{cur_sess}" if isinstance(cur_sess, int) and cur_sess >= 1 else None
                sess_ok = (
                    isinstance(cur_sess, int)
                    and cur_sess >= 1
                    and isinstance(pid_sess, int)
                    and pid_sess == cur_sess
                )
                sid_ok = (
                    expected_sid is not None
                    and isinstance(wts_sid, str)
                    and wts_sid.strip().upper() == expected_sid
                    and isinstance(wts_name, str)
                    and wts_name.strip().lower() == "dwm.exe"
                )
                if sess_ok and sid_ok and verifier is not None:
                    sys_root = (os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows").rstrip("\\/")
                    dwm_disk_path = ntpath.join(sys_root, "System32", "dwm.exe")
                    if exists_fn(dwm_disk_path):
                        sig_ok, sig_info = verifier(dwm_disk_path)
                        sig_low = str(sig_info).lower()
                        if sig_ok and ("microsoft windows" in sig_low or "microsoft corporation" in sig_low):
                            continue
                _attach_diagnostic(
                    entry,
                    reason="blocked_mixed_process_access_denied_unverified_identity",
                    pid_val=pid,
                    img_path=None,
                    wts_sid=str(wts_sid) if isinstance(wts_sid, str) else None,
                    setup_hint=_dwm_setup_hint,
                )
                conflicts.append(entry)
                continue
            _attach_diagnostic(entry, reason="blocked_mixed_process_module_scan_failed", pid_val=pid)
            conflicts.append(entry)
            continue

        # Strictly type == "G" and absent from compute list.
        bad_eng = _has_bad_engine(pid)
        if bad_eng is not None:
            reason_g = (
                "blocked_graphics_pid_has_compute_engine"
                if bad_eng == "blocked_compute_or_cuda_engine"
                else bad_eng
            )
            _attach_diagnostic(entry, reason=reason_g, pid_val=pid)
            conflicts.append(entry)
            continue
    return conflicts


def _classify_windows_wddm_compute_apps(
    entries: Sequence[Mapping[str, Any]],
    *,
    gpu_engines: Mapping[int, Mapping[str, float]] | None,
    process_path_fn: Callable[[int], str | None] = _query_windows_process_image_path,
) -> list[dict[str, Any]]:
    """Fail-closed classifier for legacy CSV ``nvidia-smi --query-compute-apps`` entries.

    CSV ``compute-apps`` does not distinguish ``G`` from ``C``; therefore any explicit
    ``C``/``C+G`` type, unknown/protected PID with absent engine data, unknown engine type,
    or nonzero compute VRAM is **BLOCKED** fail-closed.
    """
    conflicts: list[dict[str, Any]] = []
    for raw in entries:
        entry = dict(raw)
        pid = int(entry["pid"])
        ptype = str(entry.get("process_type") or "").strip().upper()
        mem_mib = entry.get("per_process_vram_mib", entry.get("used_memory_mib"))
        entry["per_process_vram_mib"] = mem_mib
        entry["used_memory_mib"] = mem_mib
        if ptype in _WINDOWS_TYPED_COMPUTE_TYPES:
            entry["classification"] = "blocked_compute_or_mixed_process"
            conflicts.append(entry)
            continue
        if isinstance(mem_mib, (int, float)) and float(mem_mib) > 0.0:
            entry["classification"] = "nonzero_compute_vram"
            conflicts.append(entry)
            continue
        if gpu_engines is None:
            entry["classification"] = "unverified_na_no_engine_counters"
            conflicts.append(entry)
            continue
        pid_engines = gpu_engines.get(pid, {})
        if not pid_engines:
            entry["classification"] = "unverified_na_absent_engine_data"
            conflicts.append(entry)
            continue
        has_compute = any(
            eng.startswith("compute") or eng.startswith("cuda")
            for eng in pid_engines
        )
        if has_compute:
            entry["classification"] = "active_compute_or_cuda_engine"
            conflicts.append(entry)
            continue
        has_unknown = any(not _is_windows_known_non_compute_engine(str(eng)) for eng in pid_engines)
        if has_unknown:
            entry["classification"] = "blocked_unknown_engine_type"
            conflicts.append(entry)
            continue
        proc_name = str(entry.get("process_name", ""))
        is_protected_ui = proc_name.strip().lower() in (
            "[insufficient permissions]",
            "[unknown error]",
            "[not found]",
        )
        img_path = None if is_protected_ui else process_path_fn(pid)
        if not is_protected_ui and not img_path:
            entry["classification"] = "unverified_na_no_identity"
            conflicts.append(entry)
            continue
        # Verified nonzero graphics-only engine footprint and zero compute/CUDA/unknown engines.
    return conflicts


def _query_windows_gpu_conflicts(
    *,
    ps_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    my_pid: int | None = None,
    parent_pid: int | None = None,
    gpu_engine_fn: Callable[[], Mapping[int, Mapping[str, float]] | None] | None = None,
    process_path_fn: Callable[[int], str | None] = _query_windows_process_image_path,
    nvml_processes_fn: Callable[[], Sequence[Mapping[str, Any]] | None] | None = None,
    module_inspector_fn: Callable[[int], tuple[str, Sequence[str]]] | None = None,
    authenticode_fn: Callable[[str], tuple[bool, str]] | None = None,
    wts_sid_fn: Callable[[int], Mapping[str, Any] | None] | None = None,
    dwm_exists_fn: Callable[[str], bool] | None = None,
    target_luid_fn: Callable[[], str | None] | None = None,
    max_idle_vram_mib: float | None = None,
    max_total_vram_mib: float | None = None,
) -> list[dict[str, Any]]:
    """Fail-closed Windows GPU conflict scan using authoritative typed NVML / ``nvidia-smi -q -x``."""
    me = os.getpid() if my_pid is None else int(my_pid)
    pp = os.getppid() if parent_pid is None else int(parent_pid)
    eff_idle_cap = _WINDOWS_DEFAULT_WDDM_IDLE_CAP_MIB if max_idle_vram_mib is None else float(max_idle_vram_mib)
    use_default_runner = ps_runner is None or ps_runner is subprocess.run
    eff_runner = subprocess.run if ps_runner is None else ps_runner

    # 1. Try authoritative NVML compute+graphics running processes first (real Windows hosts).
    typed_entries: list[dict[str, Any]] | None = None
    driver_total_vram_mib: float | None = None
    target_product_name: str | None = None
    if nvml_processes_fn is not None:
        nvml_res = nvml_processes_fn()
        typed_entries = [dict(x) for x in nvml_res] if nvml_res is not None else None
    elif use_default_runner:
        typed_entries = _query_nvml_adapter_processes(my_pid=me, parent_pid=pp)

    if typed_entries is None:
        # 2. Authoritative nvidia-smi full XML query (exact <type> C / C+G / G + <used_memory>).
        try:
            proc = eff_runner(
                ["nvidia-smi", "-q", "-x"],
                capture_output=True,
                text=True,
                timeout=8.0,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            raise RuntimeError(
                f"FAIL-CLOSED: nvidia-smi -q -x telemetry failed: {type(exc).__name__}: {exc}"
            ) from exc
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-240:]
            raise RuntimeError(f"FAIL-CLOSED: nvidia-smi -q -x exited {proc.returncode}: {tail}")
        parsed_xml = _parse_nvidia_smi_xml_processes(proc.stdout, my_pid=me, parent_pid=pp)
        typed_entries = list(parsed_xml["processes"])
        driver_total_vram_mib = parsed_xml.get("driver_total_vram_mib")
        target_product_name = parsed_xml.get("target_product_name")
    else:
        for e in typed_entries:
            val = e.get("driver_total_vram_mib")
            if isinstance(val, (int, float)):
                driver_total_vram_mib = max(driver_total_vram_mib or 0.0, float(val))

    if not typed_entries:
        return []

    # Wire target-RTX-LUID-bound live GPU-Engine counter inspection on real Windows hosts
    # (never merges across laptop iGPU/Basic Render Driver LUIDs; never downgrades type C).
    eng_data: Mapping[int, Mapping[str, float]] | None = None
    resolved_luid: str | None = None
    if gpu_engine_fn is not None:
        if target_luid_fn is not None:
            resolved_luid = target_luid_fn()
        eng_data = gpu_engine_fn()
    elif os.name == "nt" and use_default_runner:
        resolved_luid = (
            target_luid_fn()
            if target_luid_fn is not None
            else _query_windows_target_adapter_luid(target_product_name=target_product_name)
        )
        if not resolved_luid:
            raise RuntimeError(
                "FAIL-CLOSED: could not resolve target NVIDIA adapter DXGI AdapterLuid on Windows"
            )
        eng_data = _query_windows_gpu_engine_usage(target_luid=resolved_luid)

    if driver_total_vram_mib is None and os.name == "nt" and use_default_runner:
        with contextlib.suppress(Exception):
            driver_total_vram_mib = query_total_gpu_vram_mib_strict()

    return _classify_windows_wddm_typed_processes(
        typed_entries,
        gpu_engines=eng_data,
        process_path_fn=process_path_fn,
        module_inspector_fn=module_inspector_fn,
        authenticode_fn=authenticode_fn,
        wts_sid_fn=wts_sid_fn,
        dwm_exists_fn=dwm_exists_fn,
        driver_total_vram_mib=driver_total_vram_mib,
        max_idle_vram_mib=eff_idle_cap,
        max_total_vram_mib=max_total_vram_mib,
        resolved_adapter_luid=resolved_luid,
    )


def detect_conflicting_gpu_training_processes(
    *,
    ps_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    max_idle_vram_mib: float | None = None,
    max_total_vram_mib: float | None = None,
) -> list[dict[str, Any]]:
    """Read-only scan detecting active conflicting GPU training/compute processes."""
    if os.name == "nt":
        return _query_windows_gpu_conflicts(
            ps_runner=ps_runner,
            max_idle_vram_mib=max_idle_vram_mib,
            max_total_vram_mib=max_total_vram_mib,
        )
    eff_runner = subprocess.run if ps_runner is None else ps_runner
    try:
        proc = eff_runner(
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
    ps_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    max_idle_vram_mib: float | None = None,
    max_total_vram_mib: float | None = None,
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
        conflicts = detect_conflicting_gpu_training_processes(
            ps_runner=ps_runner,
            max_idle_vram_mib=max_idle_vram_mib,
            max_total_vram_mib=max_total_vram_mib,
        )
        if conflicts:
            summary = ", ".join(f"pid={c['pid']}" for c in conflicts)
            diagnostics = [
                c["diagnostic"]
                if isinstance(c.get("diagnostic"), Mapping)
                else {
                    "reason": c.get("classification") or "conflicting_gpu_process",
                    "pid": c.get("pid"),
                    "resolved_adapter_luid": c.get("resolved_adapter_luid"),
                    "driver_total_vram_mib": c.get("driver_total_vram_mib"),
                    "max_idle_vram_mib": max_idle_vram_mib,
                    "max_total_vram_mib": max_total_vram_mib,
                    "observed_target_luid_engines": c.get("observed_target_luid_engines"),
                    "image_path": c.get("image_path"),
                    "wts_user_sid": c.get("wts_user_sid"),
                    "setup_hint": c.get("setup_hint"),
                }
                for c in conflicts
            ]
            diag_json = json.dumps(diagnostics, sort_keys=True)
            exc = PermissionError(
                f"BLOCKED: conflicting active training process(es) detected ({summary}). "
                f"diagnostics={diag_json}"
            )
            exc.diagnostics = diagnostics  # type: ignore[attr-defined]
            raise exc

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
    ps_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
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
        max_idle_vram_mib=max_idle_vram_mib,
        max_total_vram_mib=cap_vram_mib,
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
