"""Measured adaptive hardware ceiling framework and CPU qualification harnesses.

Implements the ongoing adaptive-ceiling principle across every SO-101 Data Factory
workflow (planning, physics certification, rendering/encoding/export, policy training,
and policy evaluation): sweep bounded resource/concurrency ladders from a baseline
until throughput plateaus, a resource limit is hit, or a correctness, parity, guard,
or quality check fails — never copying arbitrary old defaults and never weakening guards.

Strict scope boundaries:
- Zero top-level ``torch``, ``isaaclab``, ``warp``, or CUDA imports (``torch`` is
  lazy-imported solely inside ``benchmark_training_ceiling_cpu`` on CPU).
- Never calls ``nvidia-smi`` unless ``allow_gpu_probe=True`` AND
  ``CUDA_VISIBLE_DEVICES != ""``.
- Separately labels ``cpu_measured``, ``gpu_measured``, and
  ``gpu_plan_only_unmeasured`` receipts; never fabricates GPU speed claims or
  ranks unmatched configurations.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
try:
    import resource
except ImportError:  # Windows native
    resource = None  # type: ignore[assignment]
import shutil
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_so101.core.task_contract import M16_CONTROL_HZ, NATIVE_ARM_JOINT_NAMES, to_native_arm_targets
from bimanual_so101.data.clean100_manifest import audit_lerobot_dataset_causality, sha256_file
from bimanual_so101.data.lerobot_v3_exporter import (
    CANONICAL_FPS,
    StreamingMP4Writer,
    validate_lerobot_v3_layout,
    verify_mp4_container,
    write_unified_lerobot_v3_from_streamed_episodes,
)
from bimanual_so101.data.stage2_pack import (
    prepare_canonical_stage2_pose_batch,
    prepare_task_stage2_pose_batch,
    schedule_stage2_waves,
)
from bimanual_so101.evaluation.batched_closed_loop_v4 import compare_reproducible_outcomes
from bimanual_so101.evaluation.eval_safety_guards import FOLDED_HOME_12, build_safe_wave_commands
from bimanual_so101.evaluation.eval_semantics import DualEvalTracker

ADAPTIVE_CEILING_RECEIPT_SCHEMA: str = "so101_adaptive_ceiling_receipt_v1"

STOP_REASON_THROUGHPUT_PLATEAU: str = "throughput_plateau"
STOP_REASON_RESOURCE_LIMIT: str = "resource_limit"
STOP_REASON_CORRECTNESS_OR_PARITY_FAILURE: str = "correctness_or_parity_failure"
STOP_REASON_GUARD_FAILURE: str = "guard_failure"
STOP_REASON_QUALITY_FAILURE: str = "quality_failure"
STOP_REASON_CANDIDATE_LADDER_EXHAUSTED: str = "candidate_ladder_exhausted"
STOP_REASON_BASELINE_FAILED: str = "baseline_failed"

ALL_STOP_REASONS: tuple[str, ...] = (
    STOP_REASON_THROUGHPUT_PLATEAU,
    STOP_REASON_RESOURCE_LIMIT,
    STOP_REASON_CORRECTNESS_OR_PARITY_FAILURE,
    STOP_REASON_GUARD_FAILURE,
    STOP_REASON_QUALITY_FAILURE,
    STOP_REASON_CANDIDATE_LADDER_EXHAUSTED,
    STOP_REASON_BASELINE_FAILED,
)

VALID_WORKFLOW_STAGES: tuple[str, ...] = (
    "stage0_planning",
    "stage1_physics_cert",
    "stage2_render_encode_export",
    "factory_composite_cpu",
    "factory_end_to_end_gpu",
    "policy_training",
    "policy_evaluation",
)

VALID_EXECUTION_DOMAINS: tuple[str, ...] = (
    "cpu_measured",
    "gpu_measured",
    "gpu_plan_only_unmeasured",
)

MATCHING_IDENTITY_FIELDS: tuple[str, ...] = (
    "task_id",
    "method_id",
    "generator_id",
    "render_profile",
    "resolution_hw",
    "fps",
    "camera_keys",
    "seeds",
    "output_count",
    "physics_backend",
    "environment_profile",
    "arm_layout_preset",
    "home_pose_preset",
    "effective_batch_size",
)

_IDENTITY_EXACT_KEYS: frozenset[str] = frozenset({"workflow_stage", *MATCHING_IDENTITY_FIELDS})
_POLICY_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "min_rel_gain",
        "plateau_patience",
        "max_rss_mib",
        "max_vram_mib",
        "max_wall_s",
        "min_luma",
        "min_std",
        "max_grad_diff",
        "require_zero_outcome_flips",
        "allow_guard_weakening",
    }
)
_POLICY_COMPARE_KEYS: tuple[str, ...] = (
    "min_luma",
    "min_std",
    "max_grad_diff",
    "require_zero_outcome_flips",
    "allow_guard_weakening",
    "max_rss_mib",
    "max_vram_mib",
    "max_wall_s",
)
_HARDWARE_COMPARE_KEYS: tuple[str, ...] = (
    "logical_cpus",
    "cpu_count_available",
    "ffmpeg_available",
    "ffprobe_available",
    "gpus",
)

_COMPOSITE_TASK_OBJECTS: dict[str, tuple[str, ...]] = {
    "cube_stack_v1": ("RedCube", "BlueBaseBlock"),
    "cooperative_stack_native_v0": ("RedCube", "BlueBaseBlock"),
    "bimanual_cube_sort_v1": ("RedCubeLeft", "BlueCubeRight"),
}

_BENCH_CAMERA_KEYS: tuple[str, ...] = ("overview", "left_wrist", "right_wrist")
_BENCH_LEFT_NAMES: tuple[str, ...] = tuple(NATIVE_ARM_JOINT_NAMES)
_BENCH_RIGHT_NAMES: tuple[str, ...] = tuple(NATIVE_ARM_JOINT_NAMES)
_MAX_DECODED_FRAME_MAE: float = 10.0


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _json_equal(a: Any, b: Any) -> bool:
    """Strict JSON-type-aware equality where bool never equals int/float."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return type(a) is type(b) and float(a) == float(b)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a.keys()) == set(b.keys()) and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def _normalize_static_gpus(hw: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Strip volatile fields (e.g. ``memory_free_mib``) before cross-run GPU comparability checks."""
    raw = hw.get("gpus")
    if type(raw) is not list:
        raise ValueError(f"host_hardware.gpus must be a list, got {type(raw).__name__}")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"host_hardware.gpus[{idx}] must be a mapping, got {type(item).__name__}")
        name = item.get("name")
        mem_total = item.get("memory_total_mib")
        drv = item.get("driver_version")
        if type(name) is not str or not name.strip():
            raise ValueError(f"host_hardware.gpus[{idx}].name must be a non-empty string")
        if not _is_finite_real(mem_total) or float(mem_total) <= 0.0:
            raise ValueError(f"host_hardware.gpus[{idx}].memory_total_mib must be finite > 0.0")
        if type(drv) is not str or not drv.strip():
            raise ValueError(f"host_hardware.gpus[{idx}].driver_version must be a non-empty string")
        out.append(
            {
                "name": name,
                "memory_total_mib": float(mem_total),
                "driver_version": drv,
            }
        )
    return out


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_json_strict(path: Path) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
            obj[k] = v
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dups)


def _read_windows_meminfo_mib() -> tuple[float | None, float | None]:
    """Read total/available physical RAM in MiB via Win32 GlobalMemoryStatusEx."""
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
        return None, None
    return (
        round(float(stat.ullTotalPhys) / (1024.0 * 1024.0), 2),
        round(float(stat.ullAvailPhys) / (1024.0 * 1024.0), 2),
    )


def _read_proc_meminfo_mib() -> tuple[float | None, float | None]:
    if os.name == "nt":
        return _read_windows_meminfo_mib()
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    total_kb: int | None = None
    avail_kb: int | None = None
    for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
    total_mib = round(total_kb / 1024.0, 2) if total_kb is not None else None
    avail_mib = round(avail_kb / 1024.0, 2) if avail_kb is not None else None
    return total_mib, avail_mib


def _configure_win32_memory_apis(k32: Any, ps: Any, pmc_cls: type[Any]) -> None:
    """Apply explicit 64-bit Win32 ctypes argtypes/restype so HANDLEs are never truncated."""
    import ctypes
    import types
    from ctypes import wintypes

    def _bind(fn: Any, argtypes: list[Any], restype: Any) -> None:
        if fn is None or (os.name != "nt" and isinstance(fn, types.MethodType)):
            return
        fn.argtypes = argtypes
        fn.restype = restype

    _bind(getattr(k32, "GetCurrentProcess", None), [], wintypes.HANDLE)
    _bind(
        getattr(ps, "GetProcessMemoryInfo", None),
        [wintypes.HANDLE, ctypes.POINTER(pmc_cls), wintypes.DWORD],
        wintypes.BOOL,
    )
    _bind(
        getattr(k32, "QueryInformationJobObject", None),
        [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ],
        wintypes.BOOL,
    )


def _read_windows_memory_breakdown(*, kernel32: Any = None, psapi: Any = None) -> dict[str, float | None]:
    """Return separated physical working set and Job Object commit peaks in MiB on Windows."""
    import ctypes
    from ctypes import wintypes

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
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

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = kernel32 if kernel32 is not None else ctypes.windll.kernel32
    ps = psapi if psapi is not None else ctypes.windll.psapi
    _configure_win32_memory_apis(k32, ps, _PROCESS_MEMORY_COUNTERS)

    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    proc_handle = k32.GetCurrentProcess()
    if not ps.GetProcessMemoryInfo(proc_handle, ctypes.byref(pmc), pmc.cb):
        raise RuntimeError("Win32 GetProcessMemoryInfo failed while measuring peak working set")
    working_set_bytes = int(pmc.PeakWorkingSetSize)
    job_commit_bytes: int | None = None
    proc_commit_bytes: int | None = None

    jinfo = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    with contextlib.suppress(Exception):
        if k32.QueryInformationJobObject(None, 9, ctypes.byref(jinfo), ctypes.sizeof(jinfo), None):
            job_commit_bytes = int(jinfo.PeakJobMemoryUsed)
            proc_commit_bytes = int(jinfo.PeakProcessMemoryUsed)

    mib = 1024.0 * 1024.0
    ws_mib = round(float(working_set_bytes) / mib, 2)
    job_mib = round(float(job_commit_bytes) / mib, 2) if job_commit_bytes is not None else None
    proc_mib = round(float(proc_commit_bytes) / mib, 2) if proc_commit_bytes is not None else None
    effective_mib = max(v for v in (ws_mib, job_mib, proc_mib) if v is not None)
    return {
        "peak_working_set_mib": ws_mib,
        "job_peak_commit_mib": job_mib,
        "process_peak_commit_mib": proc_mib,
        "effective_peak_mib": effective_mib,
    }


def _read_windows_peak_rss_mib(*, kernel32: Any = None, psapi: Any = None) -> float:
    return float(_read_windows_memory_breakdown(kernel32=kernel32, psapi=psapi)["effective_peak_mib"])


def read_process_peak_rss_mib() -> float:
    """Return peak resident set size in MiB across self and largest waited child."""
    if os.name == "nt" or resource is None:
        return _read_windows_peak_rss_mib()
    self_ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    child_ru = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    scale = (1024.0 * 1024.0) if platform.system() == "Darwin" else 1024.0
    return round(max(self_ru, child_ru) / scale, 2)


def discover_host_hardware(*, allow_gpu_probe: bool = False) -> dict[str, Any]:
    """Inspect host CPU, RAM, and media binaries without touching GPUs by default.

    ``nvidia-smi`` is executed ONLY when ``allow_gpu_probe=True`` AND
    ``CUDA_VISIBLE_DEVICES != ""``.
    """
    logical_cpus = max(1, int(os.cpu_count() or 1))
    try:
        aff_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        aff_cpus = logical_cpus
    total_ram_mib, avail_ram_mib = _read_proc_meminfo_mib()
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus: list[dict[str, Any]] = []
    gpu_probe_attempted = False
    gpu_probe_error: str | None = None

    if allow_gpu_probe and cuda_vis != "":
        smi = shutil.which("nvidia-smi")
        if smi is not None:
            gpu_probe_attempted = True
            try:
                proc = subprocess.run(
                    [
                        smi,
                        "--query-gpu=name,memory.total,memory.free,driver_version",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if proc.returncode == 0:
                    for line in proc.stdout.strip().splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 4:
                            gpus.append(
                                {
                                    "name": parts[0],
                                    "memory_total_mib": float(parts[1]),
                                    "memory_free_mib": float(parts[2]),
                                    "driver_version": parts[3],
                                }
                            )
                else:
                    gpu_probe_error = (proc.stderr or f"rc={proc.returncode}").strip()
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                gpu_probe_error = f"{type(exc).__name__}: {exc}"
        else:
            gpu_probe_error = "nvidia-smi not found on PATH"

    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "logical_cpus": logical_cpus,
        "cpu_count_available": int(aff_cpus),
        "total_ram_mib": total_ram_mib,
        "available_ram_mib": avail_ram_mib,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "ffprobe_available": shutil.which("ffprobe") is not None,
        "cuda_visible_devices": cuda_vis,
        "gpu_probe_allowed": bool(allow_gpu_probe),
        "gpu_probe_attempted": gpu_probe_attempted,
        "gpu_probe_error": gpu_probe_error,
        "gpus": gpus,
    }


@dataclass(frozen=True)
class WorkflowIdentity:
    """Immutable workload identity bound into every adaptive ceiling receipt."""

    workflow_stage: str
    task_id: str
    method_id: str
    generator_id: str
    render_profile: str
    resolution_hw: tuple[int, int]
    fps: int
    camera_keys: tuple[str, ...]
    seeds: tuple[int, ...]
    output_count: int
    physics_backend: str
    environment_profile: str
    arm_layout_preset: str = "tabletop_parallel_v1"
    home_pose_preset: str = "folded_home_v1"
    effective_batch_size: int | None = None

    def __post_init__(self) -> None:
        if type(self.workflow_stage) is not str or self.workflow_stage not in VALID_WORKFLOW_STAGES:
            raise ValueError(
                f"Invalid workflow_stage {self.workflow_stage!r}; expected one of {VALID_WORKFLOW_STAGES}"
            )
        for fname in (
            "task_id",
            "method_id",
            "generator_id",
            "render_profile",
            "physics_backend",
            "environment_profile",
            "arm_layout_preset",
            "home_pose_preset",
        ):
            val = getattr(self, fname)
            if type(val) is not str or not val.strip():
                raise ValueError(f"WorkflowIdentity.{fname} must be a non-empty string, got {val!r}")
        if (
            type(self.resolution_hw) is not tuple
            or len(self.resolution_hw) != 2
            or any(not _is_strict_int(d) or d <= 0 for d in self.resolution_hw)
        ):
            raise ValueError(f"resolution_hw must be a 2-tuple of positive strict ints, got {self.resolution_hw!r}")
        if not _is_strict_int(self.fps) or self.fps <= 0:
            raise ValueError(f"fps must be a strict positive int, got {self.fps!r}")
        if type(self.camera_keys) is not tuple or any(type(c) is not str or not c for c in self.camera_keys):
            raise ValueError(f"camera_keys must be a tuple of non-empty strings, got {self.camera_keys!r}")
        if len(set(self.camera_keys)) != len(self.camera_keys):
            raise ValueError(f"Duplicate camera_keys refused: {self.camera_keys!r}")
        if type(self.seeds) is not tuple or any(not _is_strict_int(s) or s < 0 for s in self.seeds):
            raise ValueError(f"seeds must be a tuple of non-negative strict ints, got {self.seeds!r}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"Duplicate seeds refused: {self.seeds!r}")
        if not _is_strict_int(self.output_count) or self.output_count < 0:
            raise ValueError(f"output_count must be a non-negative strict int, got {self.output_count!r}")
        if self.effective_batch_size is not None and (
            not _is_strict_int(self.effective_batch_size) or self.effective_batch_size < 1
        ):
            raise ValueError(
                f"effective_batch_size must be a strict int >= 1 or None, got {self.effective_batch_size!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_stage": self.workflow_stage,
            "task_id": self.task_id,
            "method_id": self.method_id,
            "generator_id": self.generator_id,
            "render_profile": self.render_profile,
            "resolution_hw": [self.resolution_hw[0], self.resolution_hw[1]],
            "fps": self.fps,
            "camera_keys": list(self.camera_keys),
            "seeds": list(self.seeds),
            "output_count": self.output_count,
            "physics_backend": self.physics_backend,
            "environment_profile": self.environment_profile,
            "arm_layout_preset": self.arm_layout_preset,
            "home_pose_preset": self.home_pose_preset,
            "effective_batch_size": self.effective_batch_size,
        }

    def identity_digest(self) -> str:
        return _canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class AdaptiveCeilingPolicy:
    """Stop criteria and hard non-weakening safety bounds for adaptive sweeps."""

    min_rel_gain: float = 0.05
    plateau_patience: int = 1
    max_rss_mib: float | None = None
    max_vram_mib: float | None = None
    max_wall_s: float | None = None
    min_luma: float = 25.0
    min_std: float = 5.0
    max_grad_diff: float = 1e-4
    require_zero_outcome_flips: bool = True
    allow_guard_weakening: bool = False

    def __post_init__(self) -> None:
        if self.allow_guard_weakening is not False:
            raise ValueError("Guard weakening is strictly forbidden in adaptive hardware ceiling sweeps")
        if self.require_zero_outcome_flips is not True:
            raise ValueError(
                "Guard weakening is strictly forbidden: require_zero_outcome_flips must be strict True"
            )
        if not _is_finite_real(self.min_rel_gain) or float(self.min_rel_gain) < 0.0:
            raise ValueError(f"min_rel_gain must be finite >= 0.0, got {self.min_rel_gain!r}")
        if not _is_strict_int(self.plateau_patience) or self.plateau_patience < 1:
            raise ValueError(f"plateau_patience must be strict int >= 1, got {self.plateau_patience!r}")
        for cap_name in ("max_rss_mib", "max_vram_mib", "max_wall_s"):
            cap = getattr(self, cap_name)
            if cap is not None and (not _is_finite_real(cap) or float(cap) <= 0.0):
                raise ValueError(f"{cap_name} must be finite > 0.0 or None, got {cap!r}")
        for q_name in ("min_luma", "min_std", "max_grad_diff"):
            qv = getattr(self, q_name)
            if not _is_finite_real(qv) or float(qv) < 0.0:
                raise ValueError(f"{q_name} must be finite >= 0.0, got {qv!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_rel_gain": float(self.min_rel_gain),
            "plateau_patience": int(self.plateau_patience),
            "max_rss_mib": float(self.max_rss_mib) if self.max_rss_mib is not None else None,
            "max_vram_mib": float(self.max_vram_mib) if self.max_vram_mib is not None else None,
            "max_wall_s": float(self.max_wall_s) if self.max_wall_s is not None else None,
            "min_luma": float(self.min_luma),
            "min_std": float(self.min_std),
            "max_grad_diff": float(self.max_grad_diff),
            "require_zero_outcome_flips": True,
            "allow_guard_weakening": False,
        }


@dataclass
class CeilingCandidateResult:
    """Measured outcome for a single candidate knob point in a ceiling sweep."""

    candidate_label: str
    knobs: dict[str, Any]
    primary_metric_name: str
    primary_throughput: float
    composite_wall_s: float
    stage_breakdown_s: dict[str, float]
    peak_rss_mib: float
    peak_vram_mib: float | None
    correctness_ok: bool
    parity_ok: bool
    guard_ok: bool
    quality_ok: bool
    resource_ok: bool
    verified_usable_count: int
    total_count: int
    failure_reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    verified_usable: bool | None = None

    def __post_init__(self) -> None:
        if type(self.candidate_label) is not str or not self.candidate_label.strip():
            raise ValueError("candidate_label must be a non-empty string")
        if not isinstance(self.knobs, dict):
            raise ValueError("knobs must be a dict")
        if type(self.primary_metric_name) is not str or not self.primary_metric_name.strip():
            raise ValueError("primary_metric_name must be a non-empty string")
        if not _is_finite_real(self.primary_throughput) or float(self.primary_throughput) < 0.0:
            raise ValueError(f"primary_throughput must be finite >= 0.0, got {self.primary_throughput!r}")
        if not _is_finite_real(self.composite_wall_s) or float(self.composite_wall_s) < 0.0:
            raise ValueError(f"composite_wall_s must be finite >= 0.0, got {self.composite_wall_s!r}")
        if not isinstance(self.stage_breakdown_s, dict) or any(
            type(k) is not str or not _is_finite_real(v) or float(v) < 0.0
            for k, v in self.stage_breakdown_s.items()
        ):
            raise ValueError("stage_breakdown_s must map str keys to finite non-negative numbers")
        if not _is_finite_real(self.peak_rss_mib) or float(self.peak_rss_mib) < 0.0:
            raise ValueError(f"peak_rss_mib must be finite >= 0.0, got {self.peak_rss_mib!r}")
        if self.peak_vram_mib is not None and (
            not _is_finite_real(self.peak_vram_mib) or float(self.peak_vram_mib) < 0.0
        ):
            raise ValueError(f"peak_vram_mib must be finite >= 0.0 or None, got {self.peak_vram_mib!r}")
        for bname in ("correctness_ok", "parity_ok", "guard_ok", "quality_ok", "resource_ok"):
            if type(getattr(self, bname)) is not bool:
                raise ValueError(f"{bname} must be strict bool")
        if not _is_strict_int(self.verified_usable_count) or not _is_strict_int(self.total_count):
            raise ValueError("verified_usable_count and total_count must be strict ints")
        if self.verified_usable_count < 0 or self.total_count < 0 or self.verified_usable_count > self.total_count:
            raise ValueError(
                f"Invalid counts: verified_usable_count={self.verified_usable_count}, total_count={self.total_count}"
            )
        computed = bool(
            self.correctness_ok
            and self.parity_ok
            and self.guard_ok
            and self.quality_ok
            and self.resource_ok
            and self.total_count > 0
            and self.verified_usable_count == self.total_count
        )
        if self.verified_usable is not None:
            if type(self.verified_usable) is not bool or self.verified_usable != computed:
                raise ValueError(
                    f"verified_usable={self.verified_usable!r} conflicts with gate flags/counts (expected {computed!r})"
                )
        self.verified_usable = computed

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_label": self.candidate_label,
            "knobs": dict(self.knobs),
            "primary_metric_name": self.primary_metric_name,
            "primary_throughput": round(float(self.primary_throughput), 6),
            "composite_wall_s": round(float(self.composite_wall_s), 6),
            "stage_breakdown_s": {str(k): round(float(v), 6) for k, v in self.stage_breakdown_s.items()},
            "peak_rss_mib": round(float(self.peak_rss_mib), 3),
            "peak_vram_mib": round(float(self.peak_vram_mib), 3) if self.peak_vram_mib is not None else None,
            "correctness_ok": self.correctness_ok,
            "parity_ok": self.parity_ok,
            "guard_ok": self.guard_ok,
            "quality_ok": self.quality_ok,
            "resource_ok": self.resource_ok,
            "verified_usable": bool(self.verified_usable),
            "verified_usable_count": self.verified_usable_count,
            "total_count": self.total_count,
            "failure_reason": self.failure_reason,
            "diagnostics": dict(self.diagnostics),
        }


def compute_adaptive_ceiling_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over a receipt dict excluding ``receipt_sha256``."""
    stripped = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return _canonical_sha256(stripped)


def _check_policy_resource_caps(
    *,
    peak_rss_mib: float,
    peak_vram_mib: float | None,
    composite_wall_s: float,
    policy: AdaptiveCeilingPolicy,
    execution_domain: str,
) -> list[str]:
    reasons: list[str] = []
    if policy.max_rss_mib is not None and float(peak_rss_mib) > float(policy.max_rss_mib):
        reasons.append(f"peak_rss_mib {float(peak_rss_mib):.2f} > max_rss_mib {float(policy.max_rss_mib):.2f}")
    if policy.max_vram_mib is not None:
        if execution_domain == "gpu_measured" and peak_vram_mib is None:
            reasons.append("missing peak_vram_mib telemetry on gpu_measured")
        elif peak_vram_mib is not None and float(peak_vram_mib) > float(policy.max_vram_mib):
            reasons.append(f"peak_vram_mib {float(peak_vram_mib):.2f} > max_vram_mib {float(policy.max_vram_mib):.2f}")
    if policy.max_wall_s is not None and float(composite_wall_s) > float(policy.max_wall_s):
        reasons.append(f"composite_wall_s {float(composite_wall_s):.3f} > max_wall_s {float(policy.max_wall_s):.3f}")
    return reasons


def _apply_policy_resource_caps(
    res: CeilingCandidateResult,
    policy: AdaptiveCeilingPolicy,
    *,
    execution_domain: str,
) -> CeilingCandidateResult:
    reasons = _check_policy_resource_caps(
        peak_rss_mib=res.peak_rss_mib,
        peak_vram_mib=res.peak_vram_mib,
        composite_wall_s=res.composite_wall_s,
        policy=policy,
        execution_domain=execution_domain,
    )
    if not reasons:
        return res
    joined = "; ".join(reasons)
    failure_msg = f"{res.failure_reason}; {joined}" if res.failure_reason else joined
    return CeilingCandidateResult(
        candidate_label=res.candidate_label,
        knobs=dict(res.knobs),
        primary_metric_name=res.primary_metric_name,
        primary_throughput=res.primary_throughput,
        composite_wall_s=res.composite_wall_s,
        stage_breakdown_s=dict(res.stage_breakdown_s),
        peak_rss_mib=res.peak_rss_mib,
        peak_vram_mib=res.peak_vram_mib,
        correctness_ok=res.correctness_ok,
        parity_ok=res.parity_ok,
        guard_ok=res.guard_ok,
        quality_ok=res.quality_ok,
        resource_ok=False,
        verified_usable_count=res.verified_usable_count,
        total_count=res.total_count,
        failure_reason=failure_msg,
        diagnostics=dict(res.diagnostics),
    )


def _classify_failure_stop_reason(res: CeilingCandidateResult) -> str:
    if not res.guard_ok:
        return STOP_REASON_GUARD_FAILURE
    if not res.quality_ok:
        return STOP_REASON_QUALITY_FAILURE
    if not res.correctness_ok or not res.parity_ok:
        return STOP_REASON_CORRECTNESS_OR_PARITY_FAILURE
    if not res.resource_ok:
        return STOP_REASON_RESOURCE_LIMIT
    if res.total_count <= 0 or res.verified_usable_count < res.total_count:
        return STOP_REASON_CORRECTNESS_OR_PARITY_FAILURE
    raise RuntimeError(f"Unexpected verified_usable=False without failing flag on {res.candidate_label!r}")


def run_adaptive_ceiling_sweep(
    *,
    workflow_stage: str,
    execution_domain: str,
    identity: WorkflowIdentity,
    policy: AdaptiveCeilingPolicy,
    candidates: Sequence[Mapping[str, Any]],
    eval_fn: Callable[[Mapping[str, Any], CeilingCandidateResult | None], CeilingCandidateResult],
    primary_metric_name: str = "verified_usable_demos_per_min",
    host_hardware: Mapping[str, Any] | None = None,
    unmeasured_stages: Mapping[str, str] | None = None,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Evaluate a candidate ladder sequentially and stop adaptively at the measured ceiling."""
    if workflow_stage not in VALID_WORKFLOW_STAGES:
        raise ValueError(f"Invalid workflow_stage {workflow_stage!r}")
    if identity.workflow_stage != workflow_stage:
        raise ValueError(
            f"identity.workflow_stage ({identity.workflow_stage!r}) != workflow_stage ({workflow_stage!r})"
        )
    if execution_domain not in VALID_EXECUTION_DOMAINS:
        raise ValueError(f"Invalid execution_domain {execution_domain!r}")
    if execution_domain == "gpu_plan_only_unmeasured":
        raise ValueError("Refusing to run an adaptive sweep under execution_domain='gpu_plan_only_unmeasured'")
    if type(primary_metric_name) is not str or not primary_metric_name.strip():
        raise ValueError(f"primary_metric_name must be a non-empty string, got {primary_metric_name!r}")
    if policy.allow_guard_weakening is not False or policy.require_zero_outcome_flips is not True:
        raise ValueError("Guard weakening is strictly forbidden")
    if not candidates:
        raise ValueError("candidates must be non-empty")

    declared_labels: set[str] = set()
    for idx, cand in enumerate(candidates):
        if not isinstance(cand, Mapping):
            raise ValueError(f"candidates[{idx}] must be a mapping")
        dlbl = cand.get("candidate_label")
        if dlbl is not None:
            if type(dlbl) is not str or not dlbl.strip():
                raise ValueError(f"candidates[{idx}].candidate_label must be a non-empty string")
            if dlbl in declared_labels:
                raise ValueError(f"Duplicate candidate_label refused in sweep: {dlbl!r}")
            declared_labels.add(dlbl)

    hw = dict(host_hardware) if host_hardware is not None else discover_host_hardware(allow_gpu_probe=False)
    results: list[CeilingCandidateResult] = []
    seen_result_labels: set[str] = set()
    baseline_res: CeilingCandidateResult | None = None
    best_res: CeilingCandidateResult | None = None
    no_gain_streak = 0
    stop_reason = STOP_REASON_CANDIDATE_LADDER_EXHAUSTED
    boundary_label: str | None = None
    boundary_failure_reason: str | None = None
    status = "pass"

    for idx, cand in enumerate(candidates):
        raw_res = eval_fn(cand, baseline_res)
        if not isinstance(raw_res, CeilingCandidateResult):
            raise TypeError(f"eval_fn must return CeilingCandidateResult, got {type(raw_res).__name__}")
        res = _apply_policy_resource_caps(raw_res, policy, execution_domain=execution_domain)
        if res.candidate_label in seen_result_labels:
            raise ValueError(f"Duplicate candidate_label returned by eval_fn: {res.candidate_label!r}")
        seen_result_labels.add(res.candidate_label)
        if res.primary_metric_name != primary_metric_name:
            raise ValueError(
                f"Candidate {res.candidate_label!r} metric {res.primary_metric_name!r} != {primary_metric_name!r}"
            )
        results.append(res)

        if idx == 0:
            if not res.verified_usable:
                stop_reason = STOP_REASON_BASELINE_FAILED
                boundary_label = res.candidate_label
                boundary_failure_reason = res.failure_reason or _classify_failure_stop_reason(res)
                status = "fail"
                best_res = None
                break
            baseline_res = res
            best_res = res
            continue

        assert best_res is not None
        if not res.verified_usable:
            stop_reason = _classify_failure_stop_reason(res)
            boundary_label = res.candidate_label
            boundary_failure_reason = res.failure_reason or stop_reason
            break

        denom = max(float(best_res.primary_throughput), 1e-12)
        rel_gain = (float(res.primary_throughput) - float(best_res.primary_throughput)) / denom
        if rel_gain >= float(policy.min_rel_gain):
            best_res = res
            no_gain_streak = 0
        else:
            no_gain_streak += 1
            if no_gain_streak >= int(policy.plateau_patience):
                stop_reason = STOP_REASON_THROUGHPUT_PLATEAU
                boundary_label = res.candidate_label
                boundary_failure_reason = (
                    f"rel_gain={rel_gain:.4f} < min_rel_gain={policy.min_rel_gain:.4f} "
                    f"(plateau_patience={policy.plateau_patience})"
                )
                break

    unmeas_clean = {str(k): str(v) for k, v in (unmeasured_stages or {}).items()}
    base_thr_val = round(float(results[0].primary_throughput), 6) if results else None
    sel_thr_val = round(float(best_res.primary_throughput), 6) if best_res is not None else None
    speedup_val: float | None = (
        round(float(sel_thr_val) / float(base_thr_val), 4)
        if (status == "pass" and sel_thr_val is not None and base_thr_val is not None and base_thr_val > 0.0)
        else None
    )
    receipt: dict[str, Any] = {
        "schema_version": ADAPTIVE_CEILING_RECEIPT_SCHEMA,
        "workflow_stage": workflow_stage,
        "execution_domain": execution_domain,
        "status": status,
        "stop_reason": stop_reason,
        "primary_metric_name": primary_metric_name,
        "identity": identity.to_dict(),
        "identity_digest": identity.identity_digest(),
        "policy": policy.to_dict(),
        "host_hardware": hw,
        "selected_candidate": best_res.candidate_label if best_res is not None else None,
        "selected_knobs": dict(best_res.knobs) if best_res is not None else None,
        "selected_primary_throughput": sel_thr_val,
        "selected_composite_wall_s": round(float(best_res.composite_wall_s), 6) if best_res is not None else None,
        "selected_peak_rss_mib": round(float(best_res.peak_rss_mib), 3) if best_res is not None else None,
        "selected_peak_vram_mib": (
            round(float(best_res.peak_vram_mib), 3)
            if (best_res is not None and best_res.peak_vram_mib is not None)
            else None
        ),
        "baseline_candidate": results[0].candidate_label if results else None,
        "baseline_primary_throughput": base_thr_val,
        "speedup_vs_baseline": speedup_val,
        "boundary_candidate": boundary_label,
        "boundary_failure_reason": boundary_failure_reason,
        "candidates_evaluated": len(results),
        "candidates_total": len(candidates),
        "candidates": [r.to_dict() for r in results],
        "unmeasured_stages": unmeas_clean,
        "gpu_touched": execution_domain == "gpu_measured",
        "notes": [str(n) for n in notes],
    }
    receipt["receipt_sha256"] = compute_adaptive_ceiling_receipt_sha256(receipt)
    return receipt


def _validate_raw_policy(raw_pol: Any) -> AdaptiveCeilingPolicy:
    if not isinstance(raw_pol, Mapping):
        raise ValueError("Missing or invalid 'policy' object")
    if set(raw_pol.keys()) != _POLICY_EXACT_KEYS:
        raise ValueError(
            f"policy keys mismatch: got {sorted(raw_pol.keys())}, expected {sorted(_POLICY_EXACT_KEYS)}"
        )
    if raw_pol["allow_guard_weakening"] is not False:
        raise ValueError("Receipt violates policy invariant: allow_guard_weakening must be strict False")
    if raw_pol["require_zero_outcome_flips"] is not True:
        raise ValueError("Receipt violates policy invariant: require_zero_outcome_flips must be strict True")
    for fn in ("min_rel_gain", "min_luma", "min_std", "max_grad_diff"):
        if not _is_finite_real(raw_pol[fn]):
            raise ValueError(f"policy.{fn} must be a finite real number, got {raw_pol[fn]!r}")
    for cap in ("max_rss_mib", "max_vram_mib", "max_wall_s"):
        if raw_pol[cap] is not None and not _is_finite_real(raw_pol[cap]):
            raise ValueError(f"policy.{cap} must be a finite real number or None, got {raw_pol[cap]!r}")
    if not _is_strict_int(raw_pol["plateau_patience"]):
        raise ValueError(f"policy.plateau_patience must be strict int, got {raw_pol['plateau_patience']!r}")
    return AdaptiveCeilingPolicy(
        min_rel_gain=float(raw_pol["min_rel_gain"]),
        plateau_patience=raw_pol["plateau_patience"],
        max_rss_mib=float(raw_pol["max_rss_mib"]) if raw_pol["max_rss_mib"] is not None else None,
        max_vram_mib=float(raw_pol["max_vram_mib"]) if raw_pol["max_vram_mib"] is not None else None,
        max_wall_s=float(raw_pol["max_wall_s"]) if raw_pol["max_wall_s"] is not None else None,
        min_luma=float(raw_pol["min_luma"]),
        min_std=float(raw_pol["min_std"]),
        max_grad_diff=float(raw_pol["max_grad_diff"]),
        require_zero_outcome_flips=raw_pol["require_zero_outcome_flips"],
        allow_guard_weakening=raw_pol["allow_guard_weakening"],
    )


def _validate_raw_identity(raw_id: Any) -> WorkflowIdentity:
    if not isinstance(raw_id, Mapping):
        raise ValueError("Missing or invalid 'identity' object")
    if set(raw_id.keys()) != _IDENTITY_EXACT_KEYS:
        raise ValueError(
            f"identity keys mismatch: got {sorted(raw_id.keys())}, expected {sorted(_IDENTITY_EXACT_KEYS)}"
        )
    res_hw = raw_id["resolution_hw"]
    if type(res_hw) is not list or len(res_hw) != 2 or any(not _is_strict_int(x) for x in res_hw):
        raise ValueError(f"identity.resolution_hw must be a 2-element list of strict ints, got {res_hw!r}")
    cam_keys = raw_id["camera_keys"]
    if type(cam_keys) is not list or any(type(x) is not str for x in cam_keys):
        raise ValueError(f"identity.camera_keys must be a list of strict strings, got {cam_keys!r}")
    seeds = raw_id["seeds"]
    if type(seeds) is not list or any(not _is_strict_int(x) for x in seeds):
        raise ValueError(f"identity.seeds must be a list of strict ints, got {seeds!r}")
    id_obj = WorkflowIdentity(
        workflow_stage=raw_id["workflow_stage"],
        task_id=raw_id["task_id"],
        method_id=raw_id["method_id"],
        generator_id=raw_id["generator_id"],
        render_profile=raw_id["render_profile"],
        resolution_hw=(res_hw[0], res_hw[1]),
        fps=raw_id["fps"],
        camera_keys=tuple(cam_keys),
        seeds=tuple(seeds),
        output_count=raw_id["output_count"],
        physics_backend=raw_id["physics_backend"],
        environment_profile=raw_id["environment_profile"],
        arm_layout_preset=raw_id["arm_layout_preset"],
        home_pose_preset=raw_id["home_pose_preset"],
        effective_batch_size=raw_id["effective_batch_size"],
    )
    if not _json_equal(id_obj.to_dict(), dict(raw_id)):
        raise ValueError("identity failed strict canonical roundtrip check")
    return id_obj


def validate_adaptive_ceiling_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Cryptographically and semantically validate an adaptive ceiling receipt (fail-closed)."""
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            raise FileNotFoundError(f"Adaptive ceiling receipt not found: {p}")
        doc = _load_json_strict(p)
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        raise ValueError(f"Expected receipt mapping or path, got {type(receipt_or_path).__name__}")

    if not isinstance(doc, Mapping):
        raise ValueError("Adaptive ceiling receipt must be a JSON object")
    if doc.get("schema_version") != ADAPTIVE_CEILING_RECEIPT_SCHEMA:
        raise ValueError(
            f"Unexpected schema_version {doc.get('schema_version')!r}; expected {ADAPTIVE_CEILING_RECEIPT_SCHEMA!r}"
        )
    wf_stage = doc.get("workflow_stage")
    if type(wf_stage) is not str or wf_stage not in VALID_WORKFLOW_STAGES:
        raise ValueError(f"Invalid workflow_stage: {wf_stage!r}")
    exec_dom = doc.get("execution_domain")
    if type(exec_dom) is not str or exec_dom not in VALID_EXECUTION_DOMAINS:
        raise ValueError(f"Invalid execution_domain: {exec_dom!r}")
    status = doc.get("status")
    if type(status) is not str or status not in ("pass", "fail"):
        raise ValueError(f"Invalid status: {status!r}")
    stop_reason = doc.get("stop_reason")
    if type(stop_reason) is not str or stop_reason not in ALL_STOP_REASONS:
        raise ValueError(f"Invalid stop_reason: {stop_reason!r}")
    prim_metric = doc.get("primary_metric_name")
    if type(prim_metric) is not str or not prim_metric.strip():
        raise ValueError(f"primary_metric_name must be a non-empty string, got {prim_metric!r}")

    rec_sha = doc.get("receipt_sha256")
    recomp_sha = compute_adaptive_ceiling_receipt_sha256(doc)
    if type(rec_sha) is not str or len(rec_sha) != 64 or rec_sha != recomp_sha:
        raise ValueError(f"receipt_sha256 mismatch: recorded={rec_sha!r}, recomputed={recomp_sha}")

    if type(doc.get("unmeasured_stages")) is not dict or any(
        type(k) is not str or type(v) is not str for k, v in doc["unmeasured_stages"].items()
    ):
        raise ValueError("unmeasured_stages must be a dict mapping str -> str")
    if type(doc.get("host_hardware")) is not dict:
        raise ValueError("host_hardware must be a dict")

    policy_obj = _validate_raw_policy(doc.get("policy"))
    id_obj = _validate_raw_identity(doc.get("identity"))
    if id_obj.workflow_stage != wf_stage:
        raise ValueError("identity.workflow_stage mismatches top-level workflow_stage")
    recomp_id_digest = id_obj.identity_digest()
    if doc.get("identity_digest") != recomp_id_digest:
        raise ValueError(
            f"identity_digest mismatch: recorded={doc.get('identity_digest')!r}, recomputed={recomp_id_digest}"
        )

    cands = doc.get("candidates")
    if type(cands) is not list or not cands:
        raise ValueError("Receipt 'candidates' must be a non-empty list")
    if exec_dom == "gpu_plan_only_unmeasured" and any(
        isinstance(c, Mapping) and c.get("verified_usable") is True for c in cands
    ):
        raise ValueError("gpu_plan_only_unmeasured receipt may not claim verified_usable measured candidates")
    if type(doc.get("gpu_touched")) is not bool or doc.get("gpu_touched") != (exec_dom == "gpu_measured"):
        raise ValueError(
            f"gpu_touched={doc.get('gpu_touched')!r} conflicts with execution_domain={exec_dom!r}"
        )

    c_eval = doc.get("candidates_evaluated")
    c_tot = doc.get("candidates_total")
    if not _is_strict_int(c_eval) or not _is_strict_int(c_tot) or c_eval != len(cands) or c_tot < len(cands):
        raise ValueError(
            f"Invalid candidates_evaluated/candidates_total: {c_eval!r}/{c_tot!r} for len(candidates)={len(cands)}"
        )

    by_label: dict[str, Mapping[str, Any]] = {}
    for idx, c in enumerate(cands):
        if not isinstance(c, Mapping):
            raise ValueError(f"candidates[{idx}] must be a mapping")
        lbl = c.get("candidate_label")
        if type(lbl) is not str or not lbl.strip():
            raise ValueError(f"candidates[{idx}] missing valid candidate_label")
        if lbl in by_label:
            raise ValueError(f"Duplicate candidate_label in receipt: {lbl!r}")
        if type(c.get("knobs")) is not dict:
            raise ValueError(f"candidates[{idx}].knobs must be a dict")
        sbd = c.get("stage_breakdown_s")
        if type(sbd) is not dict or any(
            type(k) is not str or not _is_finite_real(v) or float(v) < 0.0 for k, v in sbd.items()
        ):
            raise ValueError(f"candidates[{idx}].stage_breakdown_s must map str -> finite >= 0.0")
        for bf in ("correctness_ok", "parity_ok", "guard_ok", "quality_ok", "resource_ok", "verified_usable"):
            if type(c.get(bf)) is not bool:
                raise ValueError(f"candidates[{idx}].{bf} must be strict bool")
        vc = c.get("verified_usable_count")
        tc = c.get("total_count")
        if not _is_strict_int(vc) or not _is_strict_int(tc) or vc < 0 or tc < 0 or vc > tc:
            raise ValueError(f"candidates[{idx}] invalid verified_usable_count/total_count: {vc!r}/{tc!r}")
        for nf in ("primary_throughput", "composite_wall_s", "peak_rss_mib"):
            if not _is_finite_real(c.get(nf)) or float(c[nf]) < 0.0:
                raise ValueError(f"candidates[{idx}].{nf} must be finite >= 0.0")
        vram = c.get("peak_vram_mib")
        if vram is not None and (not _is_finite_real(vram) or float(vram) < 0.0):
            raise ValueError(f"candidates[{idx}].peak_vram_mib must be finite >= 0.0 or None")
        expected_ok = bool(
            c["correctness_ok"]
            and c["parity_ok"]
            and c["guard_ok"]
            and c["quality_ok"]
            and c["resource_ok"]
            and tc > 0
            and vc == tc
        )
        if c["verified_usable"] != expected_ok:
            raise ValueError(
                f"candidates[{idx}] ({lbl!r}) verified_usable={c['verified_usable']!r} != gate flags/counts ({expected_ok!r})"
            )
        if c["resource_ok"]:
            cap_errs = _check_policy_resource_caps(
                peak_rss_mib=float(c["peak_rss_mib"]),
                peak_vram_mib=float(vram) if vram is not None else None,
                composite_wall_s=float(c["composite_wall_s"]),
                policy=policy_obj,
                execution_domain=exec_dom,
            )
            if cap_errs:
                raise ValueError(f"candidates[{idx}] ({lbl!r}) violates policy resource caps: {'; '.join(cap_errs)}")
        if c.get("primary_metric_name") != prim_metric:
            raise ValueError(
                f"candidates[{idx}].primary_metric_name mismatch vs top-level {prim_metric!r}"
            )
        by_label[lbl] = c

    base_c = cands[0]
    if doc.get("baseline_candidate") != base_c["candidate_label"]:
        raise ValueError(
            f"baseline_candidate {doc.get('baseline_candidate')!r} != candidates[0] {base_c['candidate_label']!r}"
        )
    if not _json_equal(doc.get("baseline_primary_throughput"), base_c["primary_throughput"]):
        raise ValueError("baseline_primary_throughput does not match candidates[0]")

    sel_lbl = doc.get("selected_candidate")
    if status == "pass":
        if exec_dom == "gpu_plan_only_unmeasured":
            raise ValueError("gpu_plan_only_unmeasured receipt may not report status='pass'")
        if stop_reason == STOP_REASON_BASELINE_FAILED:
            raise ValueError("status='pass' cannot carry stop_reason='baseline_failed'")
        if base_c["verified_usable"] is not True:
            raise ValueError("status='pass' requires verified_usable=True baseline candidate")
        if type(sel_lbl) is not str or sel_lbl not in by_label:
            raise ValueError(f"selected_candidate {sel_lbl!r} not found in receipt candidates")
        sel = by_label[sel_lbl]
        if sel["verified_usable"] is not True:
            raise ValueError(f"selected_candidate {sel_lbl!r} is NOT verified_usable")
        if not _json_equal(doc.get("selected_knobs"), sel["knobs"]):
            raise ValueError("selected_knobs does not match selected candidate")
        if not _json_equal(doc.get("selected_primary_throughput"), sel["primary_throughput"]):
            raise ValueError("selected_primary_throughput does not match selected candidate")
        if not _json_equal(doc.get("selected_composite_wall_s"), sel["composite_wall_s"]):
            raise ValueError("selected_composite_wall_s does not match selected candidate")
        if not _json_equal(doc.get("selected_peak_rss_mib"), sel["peak_rss_mib"]):
            raise ValueError("selected_peak_rss_mib does not match selected candidate")
        if not _json_equal(doc.get("selected_peak_vram_mib"), sel["peak_vram_mib"]):
            raise ValueError("selected_peak_vram_mib does not match selected candidate")
        sel_cap_errs = _check_policy_resource_caps(
            peak_rss_mib=float(sel["peak_rss_mib"]),
            peak_vram_mib=float(sel["peak_vram_mib"]) if sel["peak_vram_mib"] is not None else None,
            composite_wall_s=float(sel["composite_wall_s"]),
            policy=policy_obj,
            execution_domain=exec_dom,
        )
        if sel_cap_errs:
            raise ValueError(f"selected_candidate violates policy resource caps: {'; '.join(sel_cap_errs)}")
        if "speedup_vs_baseline" in doc:
            sp_val = doc.get("speedup_vs_baseline")
            base_t = float(base_c["primary_throughput"])
            if base_t > 0.0:
                exp_sp = round(float(sel["primary_throughput"]) / base_t, 4)
                if not _is_finite_real(sp_val) or float(sp_val) < 1.0 or abs(float(sp_val) - exp_sp) > 1e-4:
                    raise ValueError(
                        f"speedup_vs_baseline mismatch: got {sp_val!r}, expected {exp_sp!r}"
                    )
            elif sp_val is not None:
                raise ValueError(f"speedup_vs_baseline must be None when baseline throughput is 0, got {sp_val!r}")
    else:
        if stop_reason != STOP_REASON_BASELINE_FAILED:
            raise ValueError(f"status='fail' requires stop_reason='baseline_failed', got {stop_reason!r}")
        if base_c["verified_usable"] is not False:
            raise ValueError("status='fail' requires verified_usable=False on baseline candidate")
        for sf in (
            "selected_candidate",
            "selected_knobs",
            "selected_primary_throughput",
            "selected_composite_wall_s",
            "selected_peak_rss_mib",
            "selected_peak_vram_mib",
        ):
            if doc.get(sf) is not None:
                raise ValueError(f"status='fail' must have {sf}=None, got {doc.get(sf)!r}")
        if doc.get("speedup_vs_baseline") is not None:
            raise ValueError(f"status='fail' must have speedup_vs_baseline=None, got {doc.get('speedup_vs_baseline')!r}")

    return {
        "valid": True,
        "receipt_sha256": recomp_sha,
        "identity_digest": recomp_id_digest,
        "workflow_stage": wf_stage,
        "execution_domain": exec_dom,
        "status": status,
        "stop_reason": stop_reason,
        "selected_candidate": sel_lbl,
        "selected_primary_throughput": doc.get("selected_primary_throughput"),
        "candidates_evaluated": len(cands),
        "gpu_touched": bool(doc.get("gpu_touched", False)),
    }


def compare_adaptive_ceiling_receipts(
    receipts: Sequence[Mapping[str, Any] | str | Path],
) -> dict[str, Any]:
    """Compare adaptive ceiling receipts; refuse ranking whenever workloads/policies/domains differ."""
    if len(receipts) < 2:
        raise ValueError("Need at least 2 receipts to compare")

    loaded: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    for idx, item in enumerate(receipts):
        if isinstance(item, (str, Path)):
            doc = _load_json_strict(Path(item))
        elif isinstance(item, Mapping):
            doc = dict(item)
        else:
            raise ValueError(f"receipts[{idx}] must be mapping or path")
        check = validate_adaptive_ceiling_receipt(doc)
        if check["receipt_sha256"] in seen_shas:
            raise ValueError(f"Duplicate receipt SHA-256 refused in comparison: {check['receipt_sha256']}")
        seen_shas.add(check["receipt_sha256"])
        loaded.append(doc)

    separate_labels: list[dict[str, Any]] = []
    for doc in loaded:
        ident = doc["identity"]
        separate_labels.append(
            {
                "label": (
                    f"{doc['execution_domain']}|{doc['workflow_stage']}|"
                    f"{ident['method_id']}|{ident['render_profile']}|{doc['selected_candidate']}"
                ),
                "receipt_sha256": doc["receipt_sha256"],
                "execution_domain": doc["execution_domain"],
                "workflow_stage": doc["workflow_stage"],
                "status": doc["status"],
                "stop_reason": doc["stop_reason"],
                "method_id": ident["method_id"],
                "generator_id": ident["generator_id"],
                "render_profile": ident["render_profile"],
                "resolution_hw": ident["resolution_hw"],
                "task_id": ident["task_id"],
                "primary_metric_name": doc["primary_metric_name"],
                "selected_candidate": doc["selected_candidate"],
                "selected_primary_throughput": doc["selected_primary_throughput"],
                "selected_composite_wall_s": doc["selected_composite_wall_s"],
                "selected_peak_rss_mib": doc["selected_peak_rss_mib"],
                "selected_peak_vram_mib": doc["selected_peak_vram_mib"],
            }
        )

    mismatches: list[str] = []
    ref = loaded[0]
    ref_id = ref["identity"]
    ref_pol = ref["policy"]
    ref_hw = ref["host_hardware"]
    ref_unm = ref["unmeasured_stages"]
    for idx, doc in enumerate(loaded):
        if doc["execution_domain"] == "gpu_plan_only_unmeasured":
            mismatches.append(f"receipts[{idx}] is gpu_plan_only_unmeasured (no measured ranking allowed)")
        if doc["status"] != "pass" or doc["selected_candidate"] is None:
            mismatches.append(f"receipts[{idx}] status={doc['status']!r} (unsuccessful sweep cannot rank)")
        if idx > 0:
            if not _json_equal(doc["execution_domain"], ref["execution_domain"]):
                mismatches.append(
                    f"execution_domain mismatch: {doc['execution_domain']!r} != {ref['execution_domain']!r}"
                )
            if not _json_equal(doc["workflow_stage"], ref["workflow_stage"]):
                mismatches.append(f"workflow_stage mismatch: {doc['workflow_stage']!r} != {ref['workflow_stage']!r}")
            if not _json_equal(doc["primary_metric_name"], ref["primary_metric_name"]):
                mismatches.append(
                    f"primary_metric_name mismatch: {doc['primary_metric_name']!r} != {ref['primary_metric_name']!r}"
                )
            if not _json_equal(doc["identity"], ref_id):
                for key in sorted(set(doc["identity"].keys()) | set(ref_id.keys())):
                    if not _json_equal(doc["identity"].get(key), ref_id.get(key)):
                        mismatches.append(
                            f"identity.{key} mismatch: {doc['identity'].get(key)!r} != {ref_id.get(key)!r}"
                        )
            for pkey in _POLICY_COMPARE_KEYS:
                if not _json_equal(doc["policy"].get(pkey), ref_pol.get(pkey)):
                    mismatches.append(
                        f"policy.{pkey} mismatch: {doc['policy'].get(pkey)!r} != {ref_pol.get(pkey)!r}"
                    )
            if not _json_equal(doc["unmeasured_stages"], ref_unm):
                mismatches.append(
                    f"unmeasured_stages mismatch: {doc['unmeasured_stages']!r} != {ref_unm!r}"
                )
            for hkey in _HARDWARE_COMPARE_KEYS:
                if hkey == "gpus":
                    if not _json_equal(_normalize_static_gpus(doc["host_hardware"]), _normalize_static_gpus(ref_hw)):
                        mismatches.append(
                            f"host_hardware.gpus mismatch: {_normalize_static_gpus(doc['host_hardware'])!r} != {_normalize_static_gpus(ref_hw)!r}"
                        )
                elif not _json_equal(doc["host_hardware"].get(hkey), ref_hw.get(hkey)):
                    mismatches.append(
                        f"host_hardware.{hkey} mismatch: {doc['host_hardware'].get(hkey)!r} != {ref_hw.get(hkey)!r}"
                    )

    if mismatches:
        return {
            "comparable": False,
            "ranking_allowed": False,
            "status": "UNMATCHED_SEPARATE_LABELS",
            "mismatches": mismatches,
            "separate_labels": separate_labels,
            "ranking": [],
        }

    ranked = sorted(
        separate_labels,
        key=lambda row: (-float(row["selected_primary_throughput"]), float(row["selected_composite_wall_s"])),
    )
    return {
        "comparable": True,
        "ranking_allowed": True,
        "status": "MATCHED_RANKED",
        "mismatches": [],
        "separate_labels": separate_labels,
        "ranking": ranked,
    }


# ---------------------------------------------------------------------------
# Harness 1: Stage 0 CPU Planning Ceiling
# ---------------------------------------------------------------------------


def benchmark_stage0_planning_cpu(
    *,
    task_id: str = "cube_stack_v1",
    generator_id: str | None = None,
    seeds: Sequence[int] = (995100, 995101, 995102, 995103),
    worker_ladder: Sequence[int] = (1, 2, 4, 8),
    category: str = "default",
    arm_layout_preset: str = "tabletop_parallel_v1",
    home_pose_preset: str = "folded_home_v1",
    scene_overrides: Mapping[str, Any] | None = None,
    policy: AdaptiveCeilingPolicy | None = None,
) -> dict[str, Any]:
    """Benchmark Stage 0 pure-CPU ``plan_task_episodes`` worker scaling with bit-exact parity."""
    from bimanual_so101.factory.contracts import (
        CANONICAL_RESOLUTION_HW,
        canonical_so101_embodiment,
        check_seed_pool_conflicts,
    )
    from bimanual_so101.factory.generators import plan_task_episodes
    from bimanual_so101.factory.tasks import get_task_spec

    seed_list: list[int] = []
    for s in seeds:
        if not _is_strict_int(s) or s < 0:
            raise ValueError(f"seeds entries must be strict non-negative ints, got {s!r}")
        seed_list.append(s)
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be non-empty and unique")
    seed_chk = check_seed_pool_conflicts(seed_list, purpose="fresh_generation")
    if not seed_chk["ok"]:
        raise ValueError(f"Fresh Stage 0 benchmark refuses reserved/protected seeds: {seed_chk['conflicts']}")

    try:
        aff = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        aff = int(os.cpu_count() or 8)
    max_host = max(8, aff)
    clean_ladder: list[int] = []
    for w in worker_ladder:
        if not _is_strict_int(w) or w < 1 or w > max_host:
            raise ValueError(f"worker_ladder entries must be strict ints in [1, {max_host}], got {w!r}")
        clean_ladder.append(w)
    if not clean_ladder or len(set(clean_ladder)) != len(clean_ladder):
        raise ValueError("worker_ladder must be non-empty and unique")

    task = get_task_spec(task_id)
    emb = canonical_so101_embodiment(arm_layout_preset=arm_layout_preset, home_pose_preset=home_pose_preset)
    eff_gen_id = generator_id or task.default_generator_id
    eff_policy = policy or AdaptiveCeilingPolicy()
    identity = WorkflowIdentity(
        workflow_stage="stage0_planning",
        task_id=task.task_id,
        method_id="schedulegen_or_cpu_planner_stage0",
        generator_id=eff_gen_id,
        render_profile="none_cpu_planning",
        resolution_hw=CANONICAL_RESOLUTION_HW,
        fps=M16_CONTROL_HZ,
        camera_keys=(),
        seeds=tuple(seed_list),
        output_count=len(seed_list),
        physics_backend="none",
        environment_profile="cpu_planning_only",
        arm_layout_preset=arm_layout_preset,
        home_pose_preset=home_pose_preset,
    )
    baseline_sigs: dict[int, tuple[str, str, int]] = {}
    candidates = [{"candidate_label": f"cpu_workers_{w}", "cpu_workers": w} for w in clean_ladder]

    def _eval(cand: Mapping[str, Any], _base: CeilingCandidateResult | None) -> CeilingCandidateResult:
        w = cand["cpu_workers"]
        with tempfile.TemporaryDirectory(prefix="so101_s0_bench_") as tmp_s:
            t0 = time.perf_counter()
            res = plan_task_episodes(
                task,
                emb,
                seed_list,
                generator_id=eff_gen_id,
                category=category,
                scene_overrides=scene_overrides,
                out_dir=Path(tmp_s) / "bundles",
                cpu_workers=w,
            )
            wall_s = time.perf_counter() - t0
        rss_mib = read_process_peak_rss_mib()
        eps = list(res.get("episodes") or [])
        rejected = list(res.get("rejected_episodes") or [])
        ok_status = bool(res.get("ok")) and len(eps) == len(seed_list) and not rejected
        eligible_ok = ok_status and all(bool(ep.get("eligible")) for ep in eps)
        sigs: dict[int, tuple[str, str, int]] = {}
        for ep in eps:
            sigs[int(ep["seed"])] = (
                str(ep.get("joint_targets_sha256", "")),
                str(ep.get("scene_digest", "")),
                int(ep.get("num_steps", -1)),
            )
        if not baseline_sigs:
            if eligible_ok:
                baseline_sigs.update(sigs)
            parity_ok = eligible_ok
            parity_detail = "baseline"
        else:
            parity_ok = sigs == baseline_sigs
            parity_detail = "exact_match" if parity_ok else "trajectory_or_scene_digest_mismatch"
        usable = len(eps) if (eligible_ok and parity_ok) else 0
        thr = (60.0 * usable / wall_s) if (wall_s > 0.0 and usable > 0) else 0.0
        fail_reason = None
        if not eligible_ok:
            fail_reason = f"planning_failed_or_ineligible (ok={res.get('ok')}, rejected={len(rejected)}, failures={res.get('failures')})"
        elif not parity_ok:
            fail_reason = parity_detail
        return CeilingCandidateResult(
            candidate_label=str(cand["candidate_label"]),
            knobs={"cpu_workers": w, "execution_mode": res.get("execution_mode")},
            primary_metric_name="verified_usable_demos_per_min",
            primary_throughput=thr,
            composite_wall_s=wall_s,
            stage_breakdown_s={"plan_s": wall_s},
            peak_rss_mib=rss_mib,
            peak_vram_mib=None,
            correctness_ok=ok_status,
            parity_ok=parity_ok,
            guard_ok=eligible_ok,
            quality_ok=eligible_ok,
            resource_ok=True,
            verified_usable_count=usable,
            total_count=len(seed_list),
            failure_reason=fail_reason,
            diagnostics={
                "parity": parity_detail,
                "execution_mode": res.get("execution_mode"),
                "bundle_manifest_sha256": res.get("bundle_manifest_sha256"),
            },
        )

    return run_adaptive_ceiling_sweep(
        workflow_stage="stage0_planning",
        execution_domain="cpu_measured",
        identity=identity,
        policy=eff_policy,
        candidates=candidates,
        eval_fn=_eval,
        primary_metric_name="verified_usable_demos_per_min",
        notes=(
            "Pure-CPU Stage 0 trajectory planning throughput (no physics certification, no GPU rendering).",
        ),
    )


# ---------------------------------------------------------------------------
# Harness 2: Stage 2 CPU Pose-Pack + 3-Cam FFmpeg Encode + LeRobot v3 Export
# ---------------------------------------------------------------------------


def _synthesize_rgb_frame(ep_idx: int, cam_idx: int, tick: int, height: int, width: int) -> np.ndarray:
    """Deterministic moving gradient + checkerboard uint8 frame (guaranteed luma >= 25, std >= 5)."""
    yy = np.arange(height, dtype=np.uint16)[:, None]
    xx = np.arange(width, dtype=np.uint16)[None, :]
    shift_x = (ep_idx * 17 + tick * 3 + cam_idx * 11) % 256
    shift_y = (ep_idx * 29 + tick * 5 + cam_idx * 19) % 256
    checker = (((yy // 16) + (xx // 16) + ep_idx + cam_idx + tick) & 1).astype(np.uint16) * 40
    r = ((xx * 255) // max(1, width - 1) + shift_x + checker) % 220 + 28
    g = ((yy * 255) // max(1, height - 1) + shift_y + checker) % 200 + 36
    b = (((xx + yy) * 127) // max(1, width + height - 2) + cam_idx * 37 + tick * 7) % 190 + 40
    return np.ascontiguousarray(np.stack([r, g, b], axis=-1).astype(np.uint8))


def _synthesize_canonical_episode_payload(ep_idx: int, ep_len: int) -> dict[str, np.ndarray]:
    """Build causal synthetic canonical episode payload matching Stage 2 NPZ arrays."""
    t = np.linspace(0.0, 2.0 * math.pi, ep_len, dtype=np.float64)[:, None]
    joints = np.arange(12, dtype=np.float64)[None, :]
    phase = float(ep_idx + 1) * 0.23
    q = 0.25 * np.sin(t + 0.15 * joints + phase)
    qd = 0.25 * np.cos(t + 0.15 * joints + phase)
    actions = q + 0.02 * np.cos(t * 1.5 + 0.1 * joints + phase)
    prev_actions = np.zeros_like(actions)
    prev_actions[1:] = actions[:-1]
    states_36 = np.concatenate([q, qd, prev_actions], axis=1)
    actions_delta = np.zeros_like(actions)
    actions_delta[1:] = actions[1:] - actions[:-1]

    cube = np.zeros((ep_len, 13), dtype=np.float64)
    cube[:, 0] = 0.05 * np.sin(t[:, 0] + phase)
    cube[:, 1] = 0.04 * np.cos(t[:, 0] + phase)
    cube[:, 2] = 0.02 + 0.03 * np.abs(np.sin(0.5 * t[:, 0]))
    cube[:, 6] = 1.0
    distractors = np.zeros((ep_len, 2, 7), dtype=np.float64)
    distractors[:, 0, :3] = [0.22, 0.15, 0.02]
    distractors[:, 0, 6] = 1.0
    distractors[:, 1, :3] = [-0.22, 0.15, 0.02]
    distractors[:, 1, 6] = 1.0
    return {
        "q_20hz": q,
        "qd_20hz": qd,
        "cube_20hz_xyzw": cube,
        "distractors_20hz_xyzw": distractors,
        "distractor_slot_names": np.asarray(["distractor_0", "distractor_1"]),
        "states_12": q.astype(np.float32),
        "states_36": states_36.astype(np.float32),
        "actions_12": actions.astype(np.float32),
        "actions_delta_12": actions_delta.astype(np.float32),
    }


def _scalar_pack_canonical_reference(
    loaded: Sequence[Mapping[str, Any]],
    left_names: Sequence[str],
    right_names: Sequence[str],
    num_envs: int,
) -> dict[str, np.ndarray]:
    b_sz = len(loaded)
    ep_lens = [int(d["q_20hz"].shape[0]) for d in loaded]
    t_max = max(ep_lens)
    n_dist = int(np.asarray(loaded[0]["distractor_slot_names"]).shape[0])
    q_exp = np.zeros((t_max, num_envs, 12), dtype=np.float64)
    lq_nat = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    rq_nat = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    lqd_nat = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    rqd_nat = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    cube_p = np.zeros((t_max, num_envs, 7), dtype=np.float32)
    cube_v = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    dist_p = np.zeros((t_max, num_envs, n_dist, 7), dtype=np.float32)
    for t in range(t_max):
        for i in range(num_envs):
            src_i = i if i < b_sz else 0
            ti = min(t, ep_lens[src_i] - 1)
            q12 = np.asarray(loaded[src_i]["q_20hz"][ti], dtype=np.float64)
            qd12 = np.asarray(loaded[src_i]["qd_20hz"][ti], dtype=np.float64)
            q_exp[t, i] = q12
            lq_nat[t, i], rq_nat[t, i] = to_native_arm_targets(q12, left_names, right_names)
            lqd_nat[t, i], rqd_nat[t, i] = to_native_arm_targets(qd12, left_names, right_names)
            cs = np.asarray(loaded[src_i]["cube_20hz_xyzw"][ti], dtype=np.float32)
            cube_p[t, i] = cs[:7]
            cube_v[t, i] = cs[7:13]
            dist_p[t, i] = np.asarray(loaded[src_i]["distractors_20hz_xyzw"][ti], dtype=np.float32)
    return {
        "q_exp": q_exp,
        "lq_nat": lq_nat,
        "rq_nat": rq_nat,
        "lqd_nat": lqd_nat,
        "rqd_nat": rqd_nat,
        "cube_p": cube_p,
        "cube_v": cube_v,
        "dist_p": dist_p,
    }


def _scalar_pack_task_reference(
    loaded: Sequence[Mapping[str, Any]],
    req_objs: Sequence[str],
    left_names: Sequence[str],
    right_names: Sequence[str],
    num_envs: int,
) -> dict[str, np.ndarray]:
    b_sz = len(loaded)
    ep_lens = [int(d["q_20hz"].shape[0]) for d in loaded]
    t_max = max(ep_lens)
    n_objs = len(req_objs)
    q_exp = np.zeros((t_max, num_envs, 12), dtype=np.float64)
    lq_nat = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    rq_nat = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    lqd_nat = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    rqd_nat = np.zeros((t_max, num_envs, 6), dtype=np.float32)
    objects_p = np.zeros((t_max, num_envs, n_objs, 7), dtype=np.float32)
    for t in range(t_max):
        for i in range(num_envs):
            src_i = i if i < b_sz else 0
            ti = min(t, ep_lens[src_i] - 1)
            q12 = np.asarray(loaded[src_i]["q_20hz"][ti], dtype=np.float64)
            qd12 = np.asarray(loaded[src_i]["qd_20hz"][ti], dtype=np.float64)
            q_exp[t, i] = q12
            lq_nat[t, i], rq_nat[t, i] = to_native_arm_targets(q12, left_names, right_names)
            lqd_nat[t, i], rqd_nat[t, i] = to_native_arm_targets(qd12, left_names, right_names)
            objects_p[t, i] = np.asarray(loaded[src_i]["objects_20hz_xyzw"][ti, :, :7], dtype=np.float32)
    return {
        "q_exp": q_exp,
        "lq_nat": lq_nat,
        "rq_nat": rq_nat,
        "lqd_nat": lqd_nat,
        "rqd_nat": rqd_nat,
        "objects_p": objects_p,
    }


def _decode_mp4_rgb_frames(mp4_path: Path, width: int, height: int, expected_frames: int) -> np.ndarray:
    """Decode an H.264 MP4 back to exact RGB24 uint8 frames via ``ffmpeg``."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg decode failed for {mp4_path.name}: {err}")
    frame_bytes = width * height * 3
    expected_bytes = expected_frames * frame_bytes
    if len(proc.stdout) != expected_bytes:
        raise RuntimeError(
            f"Decoded byte count mismatch for {mp4_path.name}: got {len(proc.stdout)}, expected {expected_bytes}"
        )
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(expected_frames, height, width, 3)


def _verify_exported_dataset(
    ds_root: Path,
    ep_lens: Sequence[int],
    *,
    width: int,
    height: int,
    fps: int,
    camera_keys: Sequence[str],
    min_luma: float,
    min_std: float,
    source_frames: Sequence[Mapping[str, Sequence[np.ndarray]]] | None = None,
    check_ffprobe: bool = True,
) -> tuple[bool, bool, bool, str | None, dict[str, Any]]:
    """Run layout, causality, MP4 atom, ffprobe, and decoded RGB quality/fidelity checks."""
    from bimanual_so101.data.batched_factory import ffprobe_video_info

    try:
        layout = validate_lerobot_v3_layout(ds_root)
        if not layout.get("valid"):
            return False, False, False, "lerobot_v3_layout_invalid", {}
        causal = audit_lerobot_dataset_causality(ds_root)
        s36 = causal.get("state_36d_audit") or {}
        if not s36.get("causal_prev_action_verified") or s36.get("same_tick_leak_detected"):
            return False, False, True, f"causality_failed:{s36}", {}
        if check_ffprobe and shutil.which("ffprobe") is None:
            return False, False, False, "ffprobe_missing_on_PATH", {}

        min_dec_luma = 999.0
        min_dec_std = 999.0
        max_dec_mae = 0.0
        for ep_idx, ep_len in enumerate(ep_lens):
            for cam in camera_keys:
                mp4_p = ds_root / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{ep_idx:03d}.mp4"
                verify_mp4_container(
                    mp4_p,
                    expected_frames=int(ep_len),
                    expected_width=int(width),
                    expected_height=int(height),
                    expected_fps=int(fps),
                )
                if check_ffprobe:
                    info = ffprobe_video_info(mp4_p)
                    if (
                        int(info["frame_count"]) != int(ep_len)
                        or int(info["width"]) != int(width)
                        or int(info["height"]) != int(height)
                    ):
                        return False, True, False, f"ffprobe_mismatch:ep={ep_idx},cam={cam},got={info}", {}
                dec = _decode_mp4_rgb_frames(mp4_p, width, height, int(ep_len))
                for t in range(int(ep_len)):
                    fr = dec[t]
                    min_dec_luma = min(min_dec_luma, float(np.mean(fr)))
                    min_dec_std = min(min_dec_std, float(np.std(fr)))
                if source_frames is not None:
                    src = np.stack(source_frames[ep_idx][cam], axis=0)
                    mae = float(np.mean(np.abs(dec.astype(np.float32) - src.astype(np.float32))))
                    max_dec_mae = max(max_dec_mae, mae)
                    if mae > _MAX_DECODED_FRAME_MAE:
                        return (
                            False,
                            True,
                            False,
                            f"decoded_video_fidelity_mismatch:ep={ep_idx},cam={cam},mae={mae:.3f}",
                            {},
                        )
        hashes: dict[str, Any] = {
            "data_parquet_sha256": sha256_file(ds_root / "data" / "chunk-000" / "file-000.parquet"),
            "episodes_parquet_sha256": sha256_file(
                ds_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
            ),
            "min_decoded_luma": round(min_dec_luma, 3),
            "min_decoded_std": round(min_dec_std, 3),
            "max_decoded_mae": round(max_dec_mae, 3),
        }
        quality_ok = bool(min_dec_luma >= float(min_luma) and min_dec_std >= float(min_std))
        if not quality_ok:
            return (
                True,
                True,
                False,
                f"decoded_rgb_quality_below_floor(luma={min_dec_luma:.2f},std={min_dec_std:.2f})",
                hashes,
            )
        return True, True, True, None, hashes
    except Exception as exc:
        return False, False, False, f"{type(exc).__name__}: {exc}", {}


def benchmark_stage2_encode_export_cpu(
    *,
    episode_lengths: Sequence[int] = (20, 40, 20, 40),
    resolution_hw: tuple[int, int] = (256, 256),
    num_envs: int = 2,
    candidates: Sequence[Mapping[str, Any]] | None = None,
    policy: AdaptiveCeilingPolicy | None = None,
) -> dict[str, Any]:
    """Benchmark real CPU Stage 2 pose-pack + 3-cam ffmpeg H.264 encode + LeRobot v3 export."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("benchmark_stage2_encode_export_cpu requires ffmpeg on PATH (no stub fallback)")
    ep_lens: list[int] = []
    for x in episode_lengths:
        if not _is_strict_int(x) or x < 2:
            raise ValueError(f"episode_lengths entries must be strict ints >= 2, got {x!r}")
        ep_lens.append(x)
    if not ep_lens:
        raise ValueError("episode_lengths must be non-empty")
    if (
        type(resolution_hw) not in (tuple, list)
        or len(resolution_hw) != 2
        or any(not _is_strict_int(d) or d < 32 or d % 2 != 0 for d in resolution_hw)
    ):
        raise ValueError(f"resolution_hw must be 2 even strict ints >= 32, got {resolution_hw!r}")
    h, w = resolution_hw[0], resolution_hw[1]
    if not _is_strict_int(num_envs) or num_envs < 1:
        raise ValueError(f"num_envs must be strict int >= 1, got {num_envs!r}")

    eff_policy = policy or AdaptiveCeilingPolicy()
    cand_list: list[Mapping[str, Any]] = (
        list(candidates)
        if candidates is not None
        else [
            {
                "candidate_label": "baseline_sync_scalar",
                "vectorized_pose_pack": False,
                "pack_waves_by_length": False,
                "encode_queue_depth": 0,
                "ffmpeg_threads": 1,
            },
            {
                "candidate_label": "vec_pack_sync_q0_t1",
                "vectorized_pose_pack": True,
                "pack_waves_by_length": True,
                "encode_queue_depth": 0,
                "ffmpeg_threads": 1,
            },
            {
                "candidate_label": "vec_pack_async_q4_t1",
                "vectorized_pose_pack": True,
                "pack_waves_by_length": True,
                "encode_queue_depth": 4,
                "ffmpeg_threads": 1,
            },
            {
                "candidate_label": "vec_pack_async_q8_t2",
                "vectorized_pose_pack": True,
                "pack_waves_by_length": True,
                "encode_queue_depth": 8,
                "ffmpeg_threads": 2,
            },
        ]
    )

    payloads = [_synthesize_canonical_episode_payload(i, el) for i, el in enumerate(ep_lens)]
    cert_recs = [
        {"episode_index": i, "seed": 995300 + i, "steps_executed": el}
        for i, el in enumerate(ep_lens)
    ]
    frames_by_ep_cam: list[dict[str, list[np.ndarray]]] = []
    for ep_idx, el in enumerate(ep_lens):
        cam_map: dict[str, list[np.ndarray]] = {}
        for ci, cam in enumerate(_BENCH_CAMERA_KEYS):
            cam_map[cam] = [_synthesize_rgb_frame(ep_idx, ci, t, h, w) for t in range(el)]
        frames_by_ep_cam.append(cam_map)

    identity = WorkflowIdentity(
        workflow_stage="stage2_render_encode_export",
        task_id="cube_handover_v1",
        method_id="cpu_ffmpeg_pose_pack_export_only",
        generator_id="synthetic_stage2_cpu_fixture",
        render_profile=f"cpu_ffmpeg_only_{h}x{w}",
        resolution_hw=(h, w),
        fps=CANONICAL_FPS,
        camera_keys=_BENCH_CAMERA_KEYS,
        seeds=tuple(995300 + i for i in range(len(ep_lens))),
        output_count=len(ep_lens),
        physics_backend="none",
        environment_profile="cpu_encode_export_only",
    )
    baseline_parquet_hashes: dict[str, str] = {}
    total_frames = sum(ep_lens)

    def _eval(cand: Mapping[str, Any], _base: CeilingCandidateResult | None) -> CeilingCandidateResult:
        vec_pack = bool(cand.get("vectorized_pose_pack", False))
        pack_waves = bool(cand.get("pack_waves_by_length", False))
        q_depth = cand.get("encode_queue_depth", 0)
        if not _is_strict_int(q_depth) or not (0 <= q_depth <= 64):
            raise ValueError(f"encode_queue_depth must be strict int in [0, 64], got {q_depth!r}")
        ff_thr = cand.get("ffmpeg_threads")
        if ff_thr is not None and (not _is_strict_int(ff_thr) or ff_thr < 1):
            raise ValueError(f"ffmpeg_threads must be strict int >= 1 or None, got {ff_thr!r}")
        lbl = str(cand["candidate_label"])

        with tempfile.TemporaryDirectory(prefix="so101_s2_bench_") as tmp_s:
            ds_root = Path(tmp_s) / "lerobot_v3_dataset"
            t_pack0 = time.perf_counter()
            wave_plan = schedule_stage2_waves(cert_recs, num_envs, pack_by_length=pack_waves)
            pose_parity_ok = True
            for wave in wave_plan["waves"]:
                w_loaded = [payloads[ep_i] for ep_i, _ in wave]
                ref_packed = _scalar_pack_canonical_reference(w_loaded, _BENCH_LEFT_NAMES, _BENCH_RIGHT_NAMES, num_envs)
                if vec_pack:
                    got_packed = prepare_canonical_stage2_pose_batch(
                        w_loaded, _BENCH_LEFT_NAMES, _BENCH_RIGHT_NAMES, num_envs
                    )
                    for k, rv in ref_packed.items():
                        if got_packed[k].dtype != rv.dtype or not np.array_equal(got_packed[k], rv):
                            pose_parity_ok = False
                            break
            pack_s = time.perf_counter() - t_pack0

            t_enc0 = time.perf_counter()
            rgb_samples: dict[str, list[np.ndarray]] = {c: [] for c in _BENCH_CAMERA_KEYS}
            for wave in wave_plan["waves"]:
                ep_ids = [ep_i for ep_i, _ in wave]
                t_max = max(ep_lens[ep_i] for ep_i in ep_ids)
                with contextlib.ExitStack() as stack:
                    writers: dict[tuple[int, str], StreamingMP4Writer] = {}
                    for ep_i in ep_ids:
                        for cam in _BENCH_CAMERA_KEYS:
                            mp4_p = ds_root / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{ep_i:03d}.mp4"
                            writers[(ep_i, cam)] = stack.enter_context(
                                StreamingMP4Writer(
                                    mp4_p,
                                    width=w,
                                    height=h,
                                    fps=CANONICAL_FPS,
                                    backend="ffmpeg",
                                    allow_stub=False,
                                    threads=ff_thr,
                                    queue_depth=q_depth,
                                )
                            )
                    for t in range(t_max):
                        for ep_i in ep_ids:
                            if t >= ep_lens[ep_i]:
                                continue
                            for cam in _BENCH_CAMERA_KEYS:
                                fr = frames_by_ep_cam[ep_i][cam][t]
                                if t == 0 or t == ep_lens[ep_i] - 1:
                                    rgb_samples[cam].append(fr[None, ...])
                                writers[(ep_i, cam)].write_frame(fr)
            enc_s = time.perf_counter() - t_enc0

            t_exp0 = time.perf_counter()
            episodes_doc = [
                {
                    "episode_index": i,
                    "accepted": True,
                    "task_prompt": "Synthetic CPU Stage 2 encode/export benchmark trajectory.",
                    "states_12": payloads[i]["states_12"],
                    "states_36": payloads[i]["states_36"],
                    "actions_12": payloads[i]["actions_12"],
                    "actions_delta_12": payloads[i]["actions_delta_12"],
                }
                for i in range(len(ep_lens))
            ]
            write_unified_lerobot_v3_from_streamed_episodes(
                ds_root,
                episodes_doc,
                fps=CANONICAL_FPS,
                task_prompt="Synthetic CPU Stage 2 encode/export benchmark trajectory.",
                camera_keys=_BENCH_CAMERA_KEYS,
                image_hw=(h, w),
                rgb_samples_per_cam=rgb_samples,
                video_backends=("ffmpeg",),
                category_tag="adaptive_cpu_bench",
                require_accepted=True,
            )
            exp_s = time.perf_counter() - t_exp0

            t_ver0 = time.perf_counter()
            corr_ok, guard_ok, quality_ok, err_msg, vinfo = _verify_exported_dataset(
                ds_root,
                ep_lens,
                width=w,
                height=h,
                fps=CANONICAL_FPS,
                camera_keys=_BENCH_CAMERA_KEYS,
                min_luma=eff_policy.min_luma,
                min_std=eff_policy.min_std,
                source_frames=frames_by_ep_cam,
                check_ffprobe=True,
            )
            ver_s = time.perf_counter() - t_ver0

        wall_s = pack_s + enc_s + exp_s + ver_s
        rss_mib = read_process_peak_rss_mib()
        pq_pair = {
            "data_parquet_sha256": str(vinfo.get("data_parquet_sha256", "")),
            "episodes_parquet_sha256": str(vinfo.get("episodes_parquet_sha256", "")),
        }
        if not baseline_parquet_hashes:
            if corr_ok and pq_pair["data_parquet_sha256"]:
                baseline_parquet_hashes.update(pq_pair)
            pq_parity_ok = corr_ok
        else:
            pq_parity_ok = pq_pair == baseline_parquet_hashes
        parity_ok = bool(pose_parity_ok and pq_parity_ok)
        all_ok = bool(corr_ok and parity_ok and guard_ok and quality_ok)
        usable = len(ep_lens) if all_ok else 0
        thr = (60.0 * usable / wall_s) if (wall_s > 0.0 and usable > 0) else 0.0
        fail_reason = err_msg
        if fail_reason is None and not pose_parity_ok:
            fail_reason = "vectorized_pose_pack_parity_mismatch"
        elif fail_reason is None and not pq_parity_ok:
            fail_reason = "parquet_sha256_mismatch_vs_baseline"
        return CeilingCandidateResult(
            candidate_label=lbl,
            knobs={
                "vectorized_pose_pack": vec_pack,
                "pack_waves_by_length": pack_waves,
                "encode_queue_depth": q_depth,
                "ffmpeg_threads": ff_thr,
                "num_envs": num_envs,
            },
            primary_metric_name="verified_usable_demos_per_min",
            primary_throughput=thr,
            composite_wall_s=wall_s,
            stage_breakdown_s={
                "pose_pack_s": pack_s,
                "encode_stream_s": enc_s,
                "export_s": exp_s,
                "verify_s": ver_s,
            },
            peak_rss_mib=rss_mib,
            peak_vram_mib=None,
            correctness_ok=corr_ok,
            parity_ok=parity_ok,
            guard_ok=guard_ok,
            quality_ok=quality_ok,
            resource_ok=True,
            verified_usable_count=usable,
            total_count=len(ep_lens),
            failure_reason=fail_reason,
            diagnostics={
                "verified_usable_frames_per_s": round(total_frames / wall_s, 3) if (wall_s > 0 and all_ok) else 0.0,
                "saved_wave_ticks": wave_plan["saved_wave_ticks"],
                "min_decoded_luma": vinfo.get("min_decoded_luma"),
                "min_decoded_std": vinfo.get("min_decoded_std"),
                "max_decoded_mae": vinfo.get("max_decoded_mae"),
            },
        )

    return run_adaptive_ceiling_sweep(
        workflow_stage="stage2_render_encode_export",
        execution_domain="cpu_measured",
        identity=identity,
        policy=eff_policy,
        candidates=cand_list,
        eval_fn=_eval,
        primary_metric_name="verified_usable_demos_per_min",
        unmeasured_stages={"stage2_gpu_rendering": "gpu_pending_unmeasured"},
        notes=(
            "Real CPU pose-pack + 3-camera ffmpeg H.264 encode + LeRobot v3 export + container/ffprobe/decoded-frame/causality verification. "
            "Deterministic synthetic RGB frames used; zero GPU/OVRTX rendering.",
        ),
    )


# ---------------------------------------------------------------------------
# Harness 3: Composite Stage 0 -> Bundle Bridge -> Stage 2 CPU Pipeline
# ---------------------------------------------------------------------------


def benchmark_factory_composite_cpu(
    *,
    task_id: str = "cube_stack_v1",
    seeds: Sequence[int] = (995400, 995401),
    resolution_hw: tuple[int, int] = (256, 256),
    frames_per_episode: int = 24,
    candidates: Sequence[Mapping[str, Any]] | None = None,
    policy: AdaptiveCeilingPolicy | None = None,
) -> dict[str, Any]:
    """Composite CPU-only pipeline: Stage 0 plan -> bridge verify -> Stage 2 encode/export/verify."""
    from bimanual_so101.factory.contracts import canonical_so101_embodiment, check_seed_pool_conflicts
    from bimanual_so101.factory.generators import plan_task_episodes
    from bimanual_so101.factory.stage_bridge import load_and_verify_plan_bundles
    from bimanual_so101.factory.tasks import get_task_spec

    if task_id not in _COMPOSITE_TASK_OBJECTS:
        raise ValueError(
            f"Unsupported task_id {task_id!r} for benchmark_factory_composite_cpu; "
            f"expected one of {sorted(_COMPOSITE_TASK_OBJECTS)}"
        )
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("benchmark_factory_composite_cpu requires ffmpeg on PATH (no stub fallback)")
    seed_list: list[int] = []
    for s in seeds:
        if not _is_strict_int(s) or s < 0:
            raise ValueError(f"seeds entries must be strict non-negative ints, got {s!r}")
        seed_list.append(s)
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be non-empty and unique")
    seed_chk = check_seed_pool_conflicts(seed_list, purpose="fresh_generation")
    if not seed_chk["ok"]:
        raise ValueError(f"Fresh composite CPU benchmark refuses reserved seeds: {seed_chk['conflicts']}")
    if (
        type(resolution_hw) not in (tuple, list)
        or len(resolution_hw) != 2
        or any(not _is_strict_int(d) or d < 32 or d % 2 != 0 for d in resolution_hw)
    ):
        raise ValueError(f"resolution_hw must be 2 even strict ints >= 32, got {resolution_hw!r}")
    h, w = resolution_hw[0], resolution_hw[1]
    if not _is_strict_int(frames_per_episode) or frames_per_episode < 4:
        raise ValueError(f"frames_per_episode must be strict int >= 4, got {frames_per_episode!r}")
    n_fr = frames_per_episode

    task = get_task_spec(task_id)
    emb = canonical_so101_embodiment()
    eff_policy = policy or AdaptiveCeilingPolicy()
    cand_list: list[Mapping[str, Any]] = (
        list(candidates)
        if candidates is not None
        else [
            {
                "candidate_label": "w1_sync_q0_t1",
                "cpu_workers": 1,
                "vectorized_pose_pack": False,
                "encode_queue_depth": 0,
                "ffmpeg_threads": 1,
            },
            {
                "candidate_label": "w2_vec_q4_t1",
                "cpu_workers": 2,
                "vectorized_pose_pack": True,
                "encode_queue_depth": 4,
                "ffmpeg_threads": 1,
            },
            {
                "candidate_label": "w2_vec_q8_t2",
                "cpu_workers": 2,
                "vectorized_pose_pack": True,
                "encode_queue_depth": 8,
                "ffmpeg_threads": 2,
            },
        ]
    )
    identity = WorkflowIdentity(
        workflow_stage="factory_composite_cpu",
        task_id=task.task_id,
        method_id="stage0_bridge_stage2_cpu_composite",
        generator_id=task.default_generator_id,
        render_profile=f"cpu_ffmpeg_only_{h}x{w}",
        resolution_hw=(h, w),
        fps=CANONICAL_FPS,
        camera_keys=_BENCH_CAMERA_KEYS,
        seeds=tuple(seed_list),
        output_count=len(seed_list),
        physics_backend="none",
        environment_profile="cpu_composite_no_gpu_physics_or_rtpt",
    )
    req_objs = _COMPOSITE_TASK_OBJECTS[task_id]
    base_sig: tuple[tuple[tuple[int, str, str], ...], str, str] | None = None
    frames_by_ep_cam: list[dict[str, list[np.ndarray]]] = [
        {cam: [_synthesize_rgb_frame(ep_idx, ci, t, h, w) for t in range(n_fr)] for ci, cam in enumerate(_BENCH_CAMERA_KEYS)}
        for ep_idx in range(len(seed_list))
    ]

    def _eval(cand: Mapping[str, Any], _base: CeilingCandidateResult | None) -> CeilingCandidateResult:
        nonlocal base_sig
        cw = cand.get("cpu_workers", 1)
        if not _is_strict_int(cw) or cw < 1:
            raise ValueError(f"cpu_workers must be strict int >= 1, got {cw!r}")
        vec_pack = bool(cand.get("vectorized_pose_pack", False))
        q_depth = cand.get("encode_queue_depth", 0)
        if not _is_strict_int(q_depth) or not (0 <= q_depth <= 64):
            raise ValueError(f"encode_queue_depth must be strict int in [0, 64], got {q_depth!r}")
        ff_thr = cand.get("ffmpeg_threads")
        if ff_thr is not None and (not _is_strict_int(ff_thr) or ff_thr < 1):
            raise ValueError(f"ffmpeg_threads must be strict int >= 1 or None, got {ff_thr!r}")
        lbl = str(cand["candidate_label"])

        with tempfile.TemporaryDirectory(prefix="so101_comp_bench_") as tmp_s:
            tmp_p = Path(tmp_s)
            bdir = tmp_p / "bundles"
            ds_root = tmp_p / "lerobot_v3_dataset"

            t0 = time.perf_counter()
            plan_res = plan_task_episodes(
                task,
                emb,
                seed_list,
                cpu_workers=cw,
                out_dir=bdir,
            )
            plan_s = time.perf_counter() - t0
            if not plan_res.get("ok"):
                return CeilingCandidateResult(
                    candidate_label=lbl,
                    knobs={"cpu_workers": cw, "vectorized_pose_pack": vec_pack, "encode_queue_depth": q_depth, "ffmpeg_threads": ff_thr},
                    primary_metric_name="verified_usable_demos_per_min",
                    primary_throughput=0.0,
                    composite_wall_s=plan_s,
                    stage_breakdown_s={"stage0_plan_s": plan_s},
                    peak_rss_mib=read_process_peak_rss_mib(),
                    peak_vram_mib=None,
                    correctness_ok=False,
                    parity_ok=False,
                    guard_ok=False,
                    quality_ok=False,
                    resource_ok=True,
                    verified_usable_count=0,
                    total_count=len(seed_list),
                    failure_reason="stage0_plan_failed",
                )

            t1 = time.perf_counter()
            bridged = load_and_verify_plan_bundles(
                bdir,
                expected_task_id=task.task_id,
                expected_embodiment=emb,
                expected_bundle_manifest_sha256=plan_res["bundle_manifest_sha256"],
            )
            bridge_s = time.perf_counter() - t1

            t2 = time.perf_counter()
            loaded_task: list[dict[str, Any]] = []
            episodes_doc: list[dict[str, Any]] = []
            for ep_idx, case in enumerate(bridged["planned_cases"]):
                with np.load(Path(case["npz_path"]), allow_pickle=False) as arc:
                    jt = np.asarray(arc["joint_targets_12d"], dtype=np.float64)[:n_fr]
                if jt.shape[0] < n_fr:
                    pad = np.repeat(jt[-1:], n_fr - jt.shape[0], axis=0)
                    jt = np.concatenate([jt, pad], axis=0)
                qd = np.zeros_like(jt)
                qd[1:] = (jt[1:] - jt[:-1]) * float(CANONICAL_FPS)
                prev_a = np.zeros_like(jt)
                prev_a[1:] = jt[:-1]
                s36 = np.concatenate([jt, qd, prev_a], axis=1)
                ad = np.zeros_like(jt)
                ad[1:] = jt[1:] - jt[:-1]
                objs = np.zeros((n_fr, len(req_objs), 13), dtype=np.float64)
                objs[:, :, 6] = 1.0
                loaded_task.append(
                    {
                        "q_20hz": jt,
                        "qd_20hz": qd,
                        "objects_20hz_xyzw": objs,
                        "object_names": req_objs,
                    }
                )
                episodes_doc.append(
                    {
                        "episode_index": ep_idx,
                        "accepted": True,
                        "task_prompt": task.language_intent,
                        "states_12": jt.astype(np.float32),
                        "states_36": s36.astype(np.float32),
                        "actions_12": jt.astype(np.float32),
                        "actions_delta_12": ad.astype(np.float32),
                    }
                )
            pose_parity_ok = True
            if vec_pack:
                ref_task_packed = _scalar_pack_task_reference(
                    loaded_task, req_objs, _BENCH_LEFT_NAMES, _BENCH_RIGHT_NAMES, len(loaded_task)
                )
                got_task_packed = prepare_task_stage2_pose_batch(
                    loaded_task, req_objs, _BENCH_LEFT_NAMES, _BENCH_RIGHT_NAMES, len(loaded_task)
                )
                for k, rv in ref_task_packed.items():
                    if got_task_packed[k].dtype != rv.dtype or not np.array_equal(got_task_packed[k], rv):
                        pose_parity_ok = False
                        break

            rgb_samples: dict[str, list[np.ndarray]] = {c: [] for c in _BENCH_CAMERA_KEYS}
            with contextlib.ExitStack() as stack:
                writers: dict[tuple[int, str], StreamingMP4Writer] = {}
                for ep_idx in range(len(seed_list)):
                    for cam in _BENCH_CAMERA_KEYS:
                        mp4_p = ds_root / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{ep_idx:03d}.mp4"
                        writers[(ep_idx, cam)] = stack.enter_context(
                            StreamingMP4Writer(
                                mp4_p,
                                width=w,
                                height=h,
                                fps=CANONICAL_FPS,
                                backend="ffmpeg",
                                allow_stub=False,
                                threads=ff_thr,
                                queue_depth=q_depth,
                            )
                        )
                for t in range(n_fr):
                    for ep_idx in range(len(seed_list)):
                        for cam in _BENCH_CAMERA_KEYS:
                            fr = frames_by_ep_cam[ep_idx][cam][t]
                            if t == 0 or t == n_fr - 1:
                                rgb_samples[cam].append(fr[None, ...])
                            writers[(ep_idx, cam)].write_frame(fr)
            enc_s = time.perf_counter() - t2

            t3 = time.perf_counter()
            write_unified_lerobot_v3_from_streamed_episodes(
                ds_root,
                episodes_doc,
                fps=CANONICAL_FPS,
                task_prompt=task.language_intent,
                camera_keys=_BENCH_CAMERA_KEYS,
                image_hw=(h, w),
                rgb_samples_per_cam=rgb_samples,
                video_backends=("ffmpeg",),
                category_tag=f"{task.task_id}_composite_cpu_bench",
                require_accepted=True,
            )
            exp_s = time.perf_counter() - t3

            t4 = time.perf_counter()
            corr_ok, guard_ok, quality_ok, err_msg, vinfo = _verify_exported_dataset(
                ds_root,
                [n_fr] * len(seed_list),
                width=w,
                height=h,
                fps=CANONICAL_FPS,
                camera_keys=_BENCH_CAMERA_KEYS,
                min_luma=eff_policy.min_luma,
                min_std=eff_policy.min_std,
                source_frames=frames_by_ep_cam,
                check_ffprobe=True,
            )
            ver_s = time.perf_counter() - t4

        cur_sig = (
            tuple(sorted((int(c["seed"]), str(c["joint_targets_sha256"]), str(c["scene_digest"])) for c in bridged["planned_cases"])),
            str(vinfo.get("data_parquet_sha256", "")),
            str(vinfo.get("episodes_parquet_sha256", "")),
        )
        if base_sig is None:
            if corr_ok:
                base_sig = cur_sig
            sig_parity_ok = corr_ok
        else:
            sig_parity_ok = cur_sig == base_sig
        parity_ok = bool(pose_parity_ok and sig_parity_ok)
        wall_s = plan_s + bridge_s + enc_s + exp_s + ver_s
        all_ok = bool(corr_ok and parity_ok and guard_ok and quality_ok)
        usable = len(seed_list) if all_ok else 0
        thr = (60.0 * usable / wall_s) if (wall_s > 0.0 and usable > 0) else 0.0
        fail_reason = err_msg
        if fail_reason is None and not pose_parity_ok:
            fail_reason = "task_vectorized_pose_pack_parity_mismatch"
        elif fail_reason is None and not sig_parity_ok:
            fail_reason = "bridge_or_parquet_parity_mismatch"
        return CeilingCandidateResult(
            candidate_label=lbl,
            knobs={
                "cpu_workers": cw,
                "vectorized_pose_pack": vec_pack,
                "encode_queue_depth": q_depth,
                "ffmpeg_threads": ff_thr,
            },
            primary_metric_name="verified_usable_demos_per_min",
            primary_throughput=thr,
            composite_wall_s=wall_s,
            stage_breakdown_s={
                "stage0_plan_s": plan_s,
                "bridge_verify_s": bridge_s,
                "encode_stream_s": enc_s,
                "export_s": exp_s,
                "verify_s": ver_s,
            },
            peak_rss_mib=read_process_peak_rss_mib(),
            peak_vram_mib=None,
            correctness_ok=corr_ok,
            parity_ok=parity_ok,
            guard_ok=guard_ok,
            quality_ok=quality_ok,
            resource_ok=True,
            verified_usable_count=usable,
            total_count=len(seed_list),
            failure_reason=fail_reason,
            diagnostics={
                "bundle_manifest_sha256": str(bridged["bundle_manifest_sha256"]),
                "min_decoded_luma": vinfo.get("min_decoded_luma"),
                "min_decoded_std": vinfo.get("min_decoded_std"),
                "max_decoded_mae": vinfo.get("max_decoded_mae"),
            },
        )

    return run_adaptive_ceiling_sweep(
        workflow_stage="factory_composite_cpu",
        execution_domain="cpu_measured",
        identity=identity,
        policy=eff_policy,
        candidates=cand_list,
        eval_fn=_eval,
        primary_metric_name="verified_usable_demos_per_min",
        unmeasured_stages={
            "stage1_physics_certification": "gpu_pending_unmeasured",
            "stage2_gpu_rendering": "gpu_pending_unmeasured",
        },
        notes=(
            "End-to-end CPU-only composite path (Stage 0 plan -> bridge verify -> pose-pack parity -> 3-cam ffmpeg -> LeRobot v3 export -> decoded-frame verify). "
            "Native physics certification and OVRTX rendering remain gpu_pending_unmeasured.",
        ),
    )


# ---------------------------------------------------------------------------
# Harness 4: Downstream Training Ceiling (CPU-only, lazy torch import)
# ---------------------------------------------------------------------------


def _default_training_candidates(eff_bs: int) -> list[dict[str, Any]]:
    pbs: list[int] = []
    for raw_pb in (eff_bs, max(1, eff_bs // 2), max(1, eff_bs // 4)):
        if eff_bs % raw_pb == 0 and raw_pb not in pbs:
            pbs.append(raw_pb)
    if len(pbs) < 2 and 1 not in pbs:
        pbs.append(1)
    return [
        {
            "candidate_label": f"bs{pb}_ga{eff_bs // pb}_w0",
            "physical_batch_size": pb,
            "grad_accum_steps": eff_bs // pb,
            "dataloader_num_workers": 0,
        }
        for pb in pbs
    ]


def benchmark_training_ceiling_cpu(
    *,
    effective_batch_size: int = 16,
    num_samples: int = 64,
    num_epochs: int = 2,
    candidates: Sequence[Mapping[str, Any]] | None = None,
    policy: AdaptiveCeilingPolicy | None = None,
) -> dict[str, Any]:
    """Benchmark physical-vs-effective batch & multi-step grad-accum equivalence on CPU (lazy ``torch``)."""
    if not _is_strict_int(effective_batch_size) or effective_batch_size < 2:
        raise ValueError(f"effective_batch_size must be strict int >= 2, got {effective_batch_size!r}")
    if not _is_strict_int(num_samples) or num_samples < effective_batch_size or num_samples % effective_batch_size != 0:
        raise ValueError(
            f"num_samples ({num_samples}) must be a strict int positive multiple of effective_batch_size ({effective_batch_size})"
        )
    if not _is_strict_int(num_epochs) or num_epochs < 1:
        raise ValueError(f"num_epochs must be strict int >= 1, got {num_epochs!r}")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(min(2, max(1, int(os.cpu_count() or 1))))
    eff_bs = effective_batch_size
    eff_policy = policy or AdaptiveCeilingPolicy()
    cand_list: list[Mapping[str, Any]] = (
        list(candidates) if candidates is not None else _default_training_candidates(eff_bs)
    )

    gen = torch.Generator(device="cpu").manual_seed(12345)
    x_data = torch.randn((num_samples, 24), generator=gen, dtype=torch.float32)
    y_data = torch.randn((num_samples, 12), generator=gen, dtype=torch.float32)
    dataset = TensorDataset(x_data, y_data)

    def _make_model() -> nn.Module:
        g_m = torch.Generator(device="cpu").manual_seed(67890)
        m = nn.Sequential(nn.Linear(24, 64), nn.SiLU(), nn.Linear(64, 12))
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(torch.randn(p.shape, generator=g_m, dtype=torch.float32) * 0.1)
        return m

    init_state = {k: v.clone() for k, v in _make_model().state_dict().items()}
    # Reference full-batch trajectory across ALL optimizer steps (grad_accum=1).
    ref_model = _make_model()
    ref_model.load_state_dict(init_state)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-3)
    ref_loader = DataLoader(dataset, batch_size=eff_bs, shuffle=False, num_workers=0)
    ref_grads: list[torch.Tensor] = []
    ref_losses: list[float] = []
    for _ep in range(num_epochs):
        for xb, yb in ref_loader:
            ref_opt.zero_grad(set_to_none=True)
            rloss = F.mse_loss(ref_model(xb), yb)
            rloss.backward()
            ref_grads.append(
                torch.cat([p.grad.detach().reshape(-1).clone() for p in ref_model.parameters() if p.grad is not None])
            )
            ref_losses.append(float(rloss.item()))
            ref_opt.step()

    identity = WorkflowIdentity(
        workflow_stage="policy_training",
        task_id="cube_handover_v1",
        method_id="synthetic_mlp_grad_accum_cpu_contract",
        generator_id="synthetic_tensor_dataset",
        render_profile="none_cpu_training_probe",
        resolution_hw=(1, 1),
        fps=M16_CONTROL_HZ,
        camera_keys=(),
        seeds=(12345,),
        output_count=num_samples * num_epochs,
        physics_backend="none",
        environment_profile="cpu_torch_only",
        effective_batch_size=eff_bs,
    )

    def _eval(cand: Mapping[str, Any], _base: CeilingCandidateResult | None) -> CeilingCandidateResult:
        phys_bs = cand.get("physical_batch_size")
        grad_accum = cand.get("grad_accum_steps")
        workers = cand.get("dataloader_num_workers", 0)
        if not _is_strict_int(phys_bs) or not _is_strict_int(grad_accum) or not _is_strict_int(workers):
            raise ValueError(f"Training candidate knobs must be strict ints: {cand!r}")
        lbl = str(cand["candidate_label"])

        if phys_bs < 1 or grad_accum < 1 or workers < 0 or phys_bs * grad_accum != eff_bs:
            return CeilingCandidateResult(
                candidate_label=lbl,
                knobs={
                    "physical_batch_size": phys_bs,
                    "grad_accum_steps": grad_accum,
                    "effective_batch_size": phys_bs * grad_accum,
                    "dataloader_num_workers": workers,
                },
                primary_metric_name="verified_usable_samples_per_s",
                primary_throughput=0.0,
                composite_wall_s=0.0,
                stage_breakdown_s={"train_s": 0.0},
                peak_rss_mib=read_process_peak_rss_mib(),
                peak_vram_mib=None,
                correctness_ok=False,
                parity_ok=False,
                guard_ok=False,
                quality_ok=False,
                resource_ok=True,
                verified_usable_count=0,
                total_count=num_samples * num_epochs,
                failure_reason=f"physical_batch_size*grad_accum_steps ({phys_bs}*{grad_accum}) != effective_batch_size ({eff_bs})",
            )

        model = _make_model()
        model.load_state_dict(init_state)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loader = DataLoader(dataset, batch_size=phys_bs, shuffle=False, num_workers=workers)

        samples_seen = 0
        opt_steps = 0
        finite_ok = True
        max_grad_diff_all = 0.0
        max_loss_diff_all = 0.0
        t0 = time.perf_counter()
        accum_count = 0
        accum_loss = 0.0
        opt.zero_grad(set_to_none=True)

        for _ep in range(num_epochs):
            for xb, yb in loader:
                samples_seen += int(xb.shape[0])
                loss = F.mse_loss(model(xb), yb) / float(grad_accum)
                if not torch.isfinite(loss):
                    finite_ok = False
                    break
                loss.backward()
                accum_loss += float(loss.item())
                accum_count += 1
                if accum_count == grad_accum:
                    grad_vec = torch.cat(
                        [p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel()) for p in model.parameters()]
                    )
                    if not torch.isfinite(grad_vec).all():
                        finite_ok = False
                        break
                    if opt_steps < len(ref_grads):
                        g_d = float(torch.max(torch.abs(grad_vec - ref_grads[opt_steps])).item())
                        l_d = abs(accum_loss - ref_losses[opt_steps])
                        max_grad_diff_all = max(max_grad_diff_all, g_d)
                        max_loss_diff_all = max(max_loss_diff_all, l_d)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_steps += 1
                    accum_count = 0
                    accum_loss = 0.0
            if not finite_ok:
                break

        wall_s = time.perf_counter() - t0
        expected_total = num_samples * num_epochs
        expected_opt_steps = expected_total // eff_bs
        corr_ok = bool(samples_seen == expected_total and opt_steps == expected_opt_steps and finite_ok)
        parity_ok = bool(
            finite_ok
            and opt_steps == len(ref_grads)
            and max_grad_diff_all <= eff_policy.max_grad_diff
            and max_loss_diff_all <= eff_policy.max_grad_diff
        )
        all_ok = corr_ok and parity_ok
        usable = samples_seen if all_ok else 0
        thr = (usable / wall_s) if (wall_s > 0.0 and usable > 0) else 0.0
        fail_reason = None
        if not finite_ok:
            fail_reason = "non_finite_loss_or_gradient"
        elif not corr_ok:
            fail_reason = f"sample_or_step_mismatch(samples={samples_seen}/{expected_total},steps={opt_steps}/{expected_opt_steps})"
        elif not parity_ok:
            fail_reason = f"grad_equiv_failed(max_abs_grad_diff={max_grad_diff_all:.3e},loss_diff={max_loss_diff_all:.3e})"
        return CeilingCandidateResult(
            candidate_label=lbl,
            knobs={
                "physical_batch_size": phys_bs,
                "grad_accum_steps": grad_accum,
                "effective_batch_size": eff_bs,
                "dataloader_num_workers": workers,
            },
            primary_metric_name="verified_usable_samples_per_s",
            primary_throughput=thr,
            composite_wall_s=wall_s,
            stage_breakdown_s={"train_s": wall_s},
            peak_rss_mib=read_process_peak_rss_mib(),
            peak_vram_mib=None,
            correctness_ok=corr_ok,
            parity_ok=parity_ok,
            guard_ok=finite_ok,
            quality_ok=finite_ok,
            resource_ok=True,
            verified_usable_count=usable,
            total_count=expected_total,
            failure_reason=fail_reason,
            diagnostics={
                "actual_samples_seen": samples_seen,
                "actual_optimizer_steps": opt_steps,
                "steps_parity_checked": len(ref_grads),
                "max_abs_grad_diff_all_steps": round(max_grad_diff_all, 8) if math.isfinite(max_grad_diff_all) else None,
                "max_abs_loss_diff_all_steps": round(max_loss_diff_all, 8) if math.isfinite(max_loss_diff_all) else None,
            },
        )

    return run_adaptive_ceiling_sweep(
        workflow_stage="policy_training",
        execution_domain="cpu_measured",
        identity=identity,
        policy=eff_policy,
        candidates=cand_list,
        eval_fn=_eval,
        primary_metric_name="verified_usable_samples_per_s",
        unmeasured_stages={"gpu_bf16_act_diffusion_training": "gpu_pending_unmeasured"},
        notes=(
            "CPU-only physical-vs-effective batch and all-step gradient-accumulation parity harness (synthetic MLP, lazy torch). "
            "Does not benchmark real ACT/Diffusion GPU throughput.",
        ),
    )


# ---------------------------------------------------------------------------
# Harness 5: Downstream Eval Orchestration Ceiling (pure CPU)
# ---------------------------------------------------------------------------


class _BenchSlot:
    def __init__(self, slot_idx: int, seed: int) -> None:
        self.slot_idx = slot_idx
        self.seed = seed
        self.active = True
        self.action_queue: deque[np.ndarray] = deque()
        self.prev_cmd_12: np.ndarray | None = None
        self.q_hist: list[np.ndarray] = [np.asarray(FOLDED_HOME_12, dtype=np.float32)]


class _BenchEval:
    def __init__(self, *, pass_at_tick: int | None, fail_at_tick: int | None = None, retreat: bool = False) -> None:
        self.pass_at_tick = pass_at_tick
        self.fail_at_tick = fail_at_tick
        self.retreat = retreat
        self.success = False
        self.failure: str | None = None
        self.flags: dict[str, bool] = {"retreat_bonus": False}

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = str(reason)

    def update(self, frame: Any, *, camera_clip: bool = False) -> None:
        tick = int(frame)
        if camera_clip and self.failure is None:
            self.failure = "wrist_camera_clearance_clip"
            return
        if self.fail_at_tick is not None and tick >= self.fail_at_tick and self.failure is None:
            self.failure = "drop_timeout"
        elif self.pass_at_tick is not None and tick >= self.pass_at_tick and self.failure is None:
            self.success = True
            self.flags["retreat_bonus"] = self.retreat

    def report(self) -> dict[str, Any]:
        return {
            "success": bool(self.success and self.failure is None),
            "failure": self.failure,
            "flags": dict(self.flags),
        }


def _simulate_eval_wave_cpu(seeds: Sequence[int], num_envs: int, ticks_per_ep: int) -> tuple[list[dict[str, Any]], int, int]:
    """Run deterministic pure-CPU wave scheduling using real guards & ``DualEvalTracker``."""
    records: list[dict[str, Any]] = []
    padded_safe_ticks = 0
    waves = [list(seeds[i : i + num_envs]) for i in range(0, len(seeds), num_envs)]
    for wave_seeds in waves:
        b_sz = len(wave_seeds)
        slots = [_BenchSlot(i, s) for i, s in enumerate(wave_seeds)]
        trackers = [DualEvalTracker(strict_900_steps=16, strict_max_steps=24, max_rw_steps=ticks_per_ep) for _ in wave_seeds]
        strict_evals: list[_BenchEval] = []
        rw_evals: list[_BenchEval] = []
        for s in wave_seeds:
            mod = s % 4
            if mod == 0:
                strict_evals.append(_BenchEval(pass_at_tick=12, retreat=True))
                rw_evals.append(_BenchEval(pass_at_tick=12, retreat=True))
            elif mod == 1:
                strict_evals.append(_BenchEval(pass_at_tick=20, retreat=False))
                rw_evals.append(_BenchEval(pass_at_tick=20, retreat=True))
            elif mod == 2:
                strict_evals.append(_BenchEval(pass_at_tick=None, fail_at_tick=10))
                rw_evals.append(_BenchEval(pass_at_tick=22, retreat=True))
            else:
                strict_evals.append(_BenchEval(pass_at_tick=None, fail_at_tick=8))
                rw_evals.append(_BenchEval(pass_at_tick=None, fail_at_tick=8))

        for t in range(ticks_per_ep):
            for i in range(b_sz):
                if not trackers[i].lane_done and not slots[i].action_queue:
                    base_act = np.asarray(FOLDED_HOME_12, dtype=np.float64) + 0.01 * math.sin(0.2 * (t + wave_seeds[i]))
                    for k in range(8):
                        slots[i].action_queue.append(base_act + 0.001 * k)
            cmds, active_mask, _ = build_safe_wave_commands(slots, num_envs)
            if cmds.shape != (num_envs, 12) or not np.isfinite(cmds).all():
                raise RuntimeError("build_safe_wave_commands produced invalid command matrix")
            for p_i in range(b_sz, num_envs):
                if active_mask[p_i] or not np.allclose(cmds[p_i], FOLDED_HOME_12):
                    raise RuntimeError("Padded eval lane failed to hold safe folded home pose")
                padded_safe_ticks += 1
            all_done = True
            for i in range(b_sz):
                if trackers[i].lane_done:
                    slots[i].active = False
                    continue
                g_fail = "torque_guard_mock" if (wave_seeds[i] % 7 == 0 and t == 9) else None
                trackers[i].record_substep(
                    strict_evals[i],
                    rw_evals[i],
                    control_tick=t,
                    frame=t,
                    guard_failure=g_fail,
                )
                if not trackers[i].record_tick_complete(strict_evals[i], rw_evals[i], steps_done=t + 1):
                    all_done = False
                else:
                    slots[i].active = False
            if all_done:
                break

        for i, s in enumerate(wave_seeds):
            fin = trackers[i].finalize(strict_evals[i], rw_evals[i])
            rw_rep = rw_evals[i].report()
            st_ok = bool(fin["strict_passed"])
            rw_ok = bool(fin["real_world_passed"])
            ret_ok = bool(rw_rep["flags"].get("retreat_bonus", False))
            records.append(
                {
                    "seed": s,
                    "split": "cpu_eval_bench",
                    "strict_passed": st_ok,
                    "strict900_crosscheck_passed": bool(fin["strict900_crosscheck_passed"]),
                    "real_world_passed": rw_ok,
                    "retreat_bonus": ret_ok,
                    "strict_failure": fin.get("strict_failure"),
                    "rw_reason": fin.get("rw_reason", "success" if rw_ok else "timeout"),
                    "guard_failure": fin["guard_failure"],
                    "distractor_contact": fin["distractor_contact"],
                    "strict_stages": {"success": st_ok, "retreat_bonus": False},
                    "rw_stages": {"success": rw_ok, "retreat_bonus": ret_ok},
                    "control_steps": int(fin["rw_control_steps"]),
                    "strict_control_steps": int(fin["strict_control_steps"]),
                    "rw_control_steps": int(fin["rw_control_steps"]),
                    "wall_clock_s": 0.0,
                }
            )
    return records, len(waves), padded_safe_ticks


def benchmark_eval_ceiling_cpu(
    *,
    seeds: Sequence[int] | None = None,
    num_envs_ladder: Sequence[int] = (1, 2, 4, 8, 16),
    ticks_per_ep: int = 32,
    policy: AdaptiveCeilingPolicy | None = None,
) -> dict[str, Any]:
    """Benchmark CPU wave-orchestration eval scaling with Layer-1 outcome parity checks."""
    if seeds is not None:
        seed_list: list[int] = []
        for s in seeds:
            if not _is_strict_int(s) or s < 0:
                raise ValueError(f"seeds entries must be strict non-negative ints, got {s!r}")
            seed_list.append(s)
    else:
        seed_list = [996000 + i for i in range(32)]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be non-empty and unique")
    ladder: list[int] = []
    for n in num_envs_ladder:
        if not _is_strict_int(n) or n < 1:
            raise ValueError(f"num_envs_ladder entries must be strict positive ints, got {n!r}")
        ladder.append(n)
    if not ladder or len(set(ladder)) != len(ladder):
        raise ValueError("num_envs_ladder must be non-empty and unique")
    if not _is_strict_int(ticks_per_ep) or ticks_per_ep < 12:
        raise ValueError("ticks_per_ep must be strict int >= 12")

    eff_policy = policy or AdaptiveCeilingPolicy()
    identity = WorkflowIdentity(
        workflow_stage="policy_evaluation",
        task_id="cube_handover_v1",
        method_id="cpu_eval_orchestration_only",
        generator_id="deterministic_mock_eval_frames",
        render_profile="none_cpu_eval_orchestration",
        resolution_hw=(1, 1),
        fps=M16_CONTROL_HZ,
        camera_keys=(),
        seeds=tuple(seed_list),
        output_count=len(seed_list),
        physics_backend="none",
        environment_profile="cpu_orchestration_only_no_physics_or_rendering",
    )
    baseline_records: list[dict[str, Any]] = []
    candidates = [{"candidate_label": f"eval_num_envs_{n}", "num_envs": n} for n in ladder]

    def _eval(cand: Mapping[str, Any], _base: CeilingCandidateResult | None) -> CeilingCandidateResult:
        n_envs = cand["num_envs"]
        t0 = time.perf_counter()
        recs, n_waves, pad_safe = _simulate_eval_wave_cpu(seed_list, n_envs, ticks_per_ep)
        wall_s = time.perf_counter() - t0
        if not baseline_records:
            baseline_records.extend(recs)
            parity_ok = True
            flips = 0
        else:
            cmp_res = compare_reproducible_outcomes(
                baseline_records,
                recs,
                ref_label="baseline",
                cand_label=str(cand["candidate_label"]),
                max_outcome_flips=0,
            )
            t_rep = cmp_res["task_outcome_reproducibility"]
            parity_ok = bool(t_rep["outcome_reproducible"])
            flips = int(t_rep["strict_flip_count"]) + int(t_rep["rw_flip_count"])
        corr_ok = len(recs) == len(seed_list)
        usable = len(recs) if (corr_ok and parity_ok) else 0
        thr = (60.0 * usable / wall_s) if (wall_s > 0.0 and usable > 0) else 0.0
        return CeilingCandidateResult(
            candidate_label=str(cand["candidate_label"]),
            knobs={"num_envs": n_envs, "waves": n_waves},
            primary_metric_name="verified_usable_episodes_per_min",
            primary_throughput=thr,
            composite_wall_s=wall_s,
            stage_breakdown_s={"eval_orchestration_s": wall_s},
            peak_rss_mib=read_process_peak_rss_mib(),
            peak_vram_mib=None,
            correctness_ok=corr_ok,
            parity_ok=parity_ok,
            guard_ok=True,
            quality_ok=True,
            resource_ok=True,
            verified_usable_count=usable,
            total_count=len(seed_list),
            failure_reason=None if parity_ok else f"layer1_outcome_flips={flips}",
            diagnostics={
                "outcome_flips": flips,
                "padded_slots_held_safe_ticks": pad_safe,
                "note": "cpu_orchestration_only_no_physics_or_rendering",
            },
        )

    return run_adaptive_ceiling_sweep(
        workflow_stage="policy_evaluation",
        execution_domain="cpu_measured",
        identity=identity,
        policy=eff_policy,
        candidates=candidates,
        eval_fn=_eval,
        primary_metric_name="verified_usable_episodes_per_min",
        unmeasured_stages={
            "gpu_physics_eval": "gpu_pending_unmeasured",
            "gpu_ovrtx_rendering": "gpu_pending_unmeasured",
            "policy_server_inference": "gpu_pending_unmeasured",
        },
        notes=(
            "Pure-CPU eval wave orchestration benchmark using build_safe_wave_commands, DualEvalTracker, "
            "and Layer-1 compare_reproducible_outcomes. No physics or rendering executed.",
        ),
    )


# ---------------------------------------------------------------------------
# GPU Follow-Up Matrix (plan-only, zero fabricated throughput claims)
# ---------------------------------------------------------------------------


def build_gpu_followup_matrix(
    *,
    host_hw: Mapping[str, Any] | None = None,
    target_gpu_vram_gib: float | None = None,
    target_gpu_count: int | None = None,
    include_unqualified_tasks: bool = True,
    profile_id: str | None = None,
    preference: str = "balanced",
    seed_base: int = 990000,
    total_episodes: int = 100,
) -> dict[str, Any]:
    """Emit a plan-only GPU autotuning matrix scaling from entry-level to datacenter/multi-GPU."""
    from bimanual_so101.factory.profiles import (
        VALID_PROFILE_PREFERENCES,
        get_hardware_profile,
        plan_multi_gpu_seed_shards,
        select_hardware_profile,
    )

    if target_gpu_vram_gib is not None and (not _is_finite_real(target_gpu_vram_gib) or float(target_gpu_vram_gib) <= 0.0):
        raise ValueError("target_gpu_vram_gib must be finite > 0 or None")
    if target_gpu_count is not None and (not _is_strict_int(target_gpu_count) or target_gpu_count < 1):
        raise ValueError(f"target_gpu_count must be strict int >= 1 or None, got {target_gpu_count!r}")
    if preference not in VALID_PROFILE_PREFERENCES:
        raise ValueError(f"Invalid preference {preference!r}; expected one of {VALID_PROFILE_PREFERENCES}")
    if not _is_strict_int(seed_base) or seed_base < 0:
        raise ValueError(f"seed_base must be strict int >= 0, got {seed_base!r}")
    if not _is_strict_int(total_episodes) or total_episodes < 1:
        raise ValueError(f"total_episodes must be strict int >= 1, got {total_episodes!r}")

    hw = dict(host_hw) if host_hw is not None else discover_host_hardware(allow_gpu_probe=False)
    prof_meta: dict[str, Any] | None = None
    profile_selection: dict[str, Any] | None = None
    default_res = [480, 480]
    eff_gpu_count = int(target_gpu_count) if target_gpu_count is not None else 1
    eff_vram_gib = float(target_gpu_vram_gib) if target_gpu_vram_gib is not None else 32.0
    max_vram_mib = round(eff_vram_gib * 1024.0 * 0.875, 1)

    if profile_id == "auto":
        profile_selection = select_hardware_profile(
            profile_id="auto",
            host_hardware=hw,
            target_gpu_vram_gib=target_gpu_vram_gib,
            target_gpu_count=target_gpu_count,
            preference=preference,
        )
        prof = get_hardware_profile(profile_selection["selected_profile_id"])
        raw_sel_count = int(profile_selection["effective_gpu_count"] or 0)
        raw_sel_vram = float(profile_selection["effective_gpu_vram_gib"] or 0.0)
        eff_gpu_count = raw_sel_count
        eff_vram_gib = raw_sel_vram
        if prof.profile_id == "cpu_dev_only" or eff_vram_gib <= 0.0:
            max_vram_mib = float(prof.max_total_vram_mib)
        elif prof.profile_id == "multi_gpu_sharded_candidate":
            # Clamp per-GPU VRAM cap to actual minimum GPU memory across heterogeneous/24G/32G nodes!
            max_vram_mib = min(float(prof.max_total_vram_mib), round(eff_vram_gib * 1024.0 * 0.875, 1))
        else:
            max_vram_mib = float(prof.max_total_vram_mib)
        default_res = list(profile_selection["recommended_resolution_override"] or prof.default_resolution_hw)
        prof_meta = {
            "profile_id": prof.profile_id,
            "display_name": prof.display_name,
            "target_hardware": prof.target_hardware,
            "tier": prof.tier,
            "render_fidelity_tier": prof.render_fidelity_tier,
            "gpu_count": eff_gpu_count,
            "max_total_vram_mib": int(max_vram_mib),
            "default_resolution_hw": default_res,
            "qualification_status": prof.qualification.status,
            "blockers": list(prof.qualification.blockers),
        }
    elif profile_id is not None:
        prof = get_hardware_profile(str(profile_id))
        eff_vram_gib = float(target_gpu_vram_gib) if target_gpu_vram_gib is not None else (
            float(prof.gpu_memory_gib) if prof.gpu_memory_gib is not None else 32.0
        )
        eff_gpu_count = int(target_gpu_count) if target_gpu_count is not None else int(prof.gpu_count)
        if prof.profile_id == "multi_gpu_sharded_candidate" and target_gpu_vram_gib is not None:
            max_vram_mib = min(float(prof.max_total_vram_mib), round(eff_vram_gib * 1024.0 * 0.875, 1))
        else:
            max_vram_mib = float(prof.max_total_vram_mib)
        default_res = [int(prof.default_resolution_hw[0]), int(prof.default_resolution_hw[1])]
        prof_meta = {
            "profile_id": prof.profile_id,
            "display_name": prof.display_name,
            "target_hardware": prof.target_hardware,
            "tier": prof.tier,
            "render_fidelity_tier": prof.render_fidelity_tier,
            "gpu_count": eff_gpu_count,
            "max_total_vram_mib": int(max_vram_mib),
            "default_resolution_hw": default_res,
            "qualification_status": prof.qualification.status,
            "blockers": list(prof.qualification.blockers),
        }
    else:
        prof = None

    # Dynamic class-aware scaling across the entire spectrum (never clamping high-end GPUs down).
    if prof is not None and prof.profile_id in ("budget_8g_256_candidate", "canonical_n1", "cpu_dev_only"):
        cert_ladder, render_ladder, eval_ladder = [1], [1], [1]
        stage0_workers_ladder = [1, 2, 4]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [4, 8], [16, 32], [2, 4]
    elif prof is not None and prof.profile_id in ("midrange_16g_candidate", "entry_12g_candidate"):
        cert_ladder, render_ladder, eval_ladder = [1, 2, 4], [1, 2], [1, 2, 4]
        stage0_workers_ladder = [1, 2, 4, 8]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16], [16, 32, 64], [4, 6]
    elif prof is not None and prof.profile_id in ("cloud_l4_24g_candidate", "workstation_24g_candidate"):
        cert_ladder, render_ladder, eval_ladder = [1, 2, 4, 8], [1, 2, 4, 8], [1, 4, 8]
        stage0_workers_ladder = [1, 2, 4, 8]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16, 32], [32, 64, 128], [4, 8, 12]
    elif prof is not None and prof.profile_id == "custom_gpu_candidate":
        cert_ladder, render_ladder, eval_ladder = [1, 2, 4, 8, 16], [1, 2, 4, 8, 16], [1, 4, 8, 16]
        stage0_workers_ladder = [1, 2, 4, 8]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16, 32], [32, 64, 128], [4, 8, 12]
    elif prof is not None and prof.profile_id == "adaptive_high_end_custom_candidate":
        cert_ladder, render_ladder, eval_ladder = [1, 4, 8, 16, 32, 64, 128], [1, 4, 8, 16, 32, 64], [1, 4, 8, 16, 32]
        stage0_workers_ladder = [1, 2, 4, 8, 16, 24]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16, 32, 64, 128], [32, 64, 128, 256, 512], [4, 8, 12, 16, 24]
    elif eff_vram_gib >= 68.0:
        cert_ladder, render_ladder, eval_ladder = [1, 4, 8, 16, 32, 64, 128], [1, 4, 8, 16, 32, 64], [1, 4, 8, 16, 32]
        stage0_workers_ladder = [1, 2, 4, 8, 16, 24]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16, 32, 64, 128], [32, 64, 128, 256, 512], [4, 8, 12, 16, 24]
    elif eff_vram_gib >= 42.0:
        cert_ladder, render_ladder, eval_ladder = [1, 2, 4, 8, 16, 32, 48], [1, 2, 4, 8, 16, 24, 32], [1, 4, 8, 16, 24]
        stage0_workers_ladder = [1, 2, 4, 8, 16]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16, 32, 64], [32, 64, 128, 256], [4, 8, 12, 16]
    elif eff_vram_gib >= 28.0:
        cert_ladder, render_ladder, eval_ladder = [1, 2, 4, 8, 16, 24, 32], [1, 2, 4, 8, 16, 24], [1, 4, 8, 16]
        stage0_workers_ladder = [1, 2, 4, 8, 16]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16, 32], [32, 64, 128], [4, 8, 12]
    elif eff_vram_gib >= 20.0:
        cert_ladder, render_ladder, eval_ladder = [1, 2, 4, 8], [1, 2, 4, 8], [1, 4, 8]
        stage0_workers_ladder = [1, 2, 4, 8]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16, 32], [32, 64, 128], [4, 8, 12]
    elif eff_vram_gib >= 10.0:
        cert_ladder, render_ladder, eval_ladder = [1, 2, 4], [1, 2], [1, 2, 4]
        stage0_workers_ladder = [1, 2, 4, 8]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [8, 16], [16, 32, 64], [4, 6]
    else:
        cert_ladder, render_ladder, eval_ladder = [1], [1], [1]
        stage0_workers_ladder = [1, 2, 4]
        act_bs_ladder, diff_bs_ladder, dl_workers_ladder = [4, 8], [16, 32], [2, 4]

    res_flag = f"{default_res[0]}x{default_res[1]}"
    tasks_stage1 = ["cube_handover_v1"]
    if include_unqualified_tasks:
        tasks_stage1.extend(["cube_stack_v1", "bimanual_cube_sort_v1", "cooperative_stack_native_v0"])

    common_stop_rules = [
        "Stop on throughput plateau (relative composite gain < 5% over best verified candidate).",
        f"Stop on VRAM/RAM resource limit (e.g. peak VRAM > {max_vram_mib} MiB or RAM below admission guard).",
        "Stop immediately on any correctness, parity, guard, or quality failure (zero guard weakening).",
    ]

    render_profiles: list[dict[str, Any]] = [
        {"label": "canonical_480x480_ovrtx_pathtraced", "resolution_hw": [480, 480], "renderer_variant": "ovrtx_pathtraced"},
        {"label": "candidate_256x256_low_render_separate_label", "resolution_hw": [256, 256], "renderer_variant": "ovrtx_pathtraced"},
        {"label": "candidate_720x720_high_fidelity_separate_label", "resolution_hw": [720, 720], "renderer_variant": "ovrtx_pathtraced"},
        {"label": "candidate_1024x1024_ultra_fidelity_separate_label", "resolution_hw": [1024, 1024], "renderer_variant": "ovrtx_pathtraced"},
    ]
    # Place the selected profile's default resolution first without dropping other fidelity tiers.
    render_profiles.sort(key=lambda rp: 0 if rp["resolution_hw"] == default_res else 1)

    multi_gpu_plan: dict[str, Any] | None = None
    if eff_gpu_count > 1:
        if total_episodes < eff_gpu_count:
            raise ValueError(f"total_episodes ({total_episodes}) must be >= eff_gpu_count ({eff_gpu_count})")
        multi_gpu_plan = plan_multi_gpu_seed_shards(
            seed_base=seed_base,
            total_episodes=total_episodes,
            gpu_count=eff_gpu_count,
            seed_purpose="fresh_generation",
        )
    cuda_dev_tok = "<GPU_IDX>" if eff_gpu_count > 1 else "0"

    return {
        "schema_version": "so101_adaptive_gpu_followup_matrix_v1",
        "execution_domain": "gpu_plan_only_unmeasured",
        "measured_gpu_results_present": False,
        "live_authorized": False,
        "fabricated_speed_claims": False,
        "forced_downgrade": False,
        "simulator_stack": "isaac_lab_3.1_newton_ovphysx_ovrtx",
        "same_task_semantics_and_certification": True,
        "preference": preference,
        "profile_selection": profile_selection,
        "target_profile": prof_meta,
        "target_gpu_vram_gib": eff_vram_gib,
        "target_gpu_count": eff_gpu_count,
        "recommended_cap_vram_mib": max_vram_mib,
        "default_resolution_hw": default_res,
        "multi_gpu_sharding_plan": multi_gpu_plan,
        "host_hardware": hw,
        "lanes": [
            {
                "lane_id": "stage1_physics_cert",
                "workflow_stage": "stage1_physics_cert",
                "qualification_status": "gpu_plan_only_unmeasured",
                "tasks": tasks_stage1,
                "task_notes": {
                    "cube_handover_v1": "Canonical baseline (Stage 1/2 reference previously measured at N=1 only).",
                    "cube_stack_v1": "Unqualified live GPU HOLD — run only after explicit --allow-unqualified-task.",
                    "bimanual_cube_sort_v1": "Unqualified live GPU HOLD — run only after explicit --allow-unqualified-task.",
                    "cooperative_stack_native_v0": "Unqualified live GPU HOLD — requires two-object physical settle validation.",
                },
                "knob_ladder": {
                    "num_cert_envs": cert_ladder,
                    "quota_tight": [False, True],
                    "cpu_workers": stage0_workers_ladder,
                },
                "primary_metrics": [
                    "certified_demos_per_min",
                    "rejection_rate",
                    "peak_total_vram_mib",
                    "stage1_wall_s",
                ],
                "invariants": [
                    "Exact same seed set, task/scene/embodiment/dual-asset contract, and native torque/contact/guard tolerances.",
                    "Separate receipts per task, generator, and physics backend; never rank unmatched runs.",
                ],
                "stop_rules": common_stop_rules,
                "guarded_cli_template": (
                    f"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES={cuda_dev_tok} "
                    "python scripts/run_two_stage_factory.py --mode stage1_only "
                    f"--task <TASK_ID> [--allow-unqualified-task] --resolution {res_flag} "
                    f"--num-cert-envs <N> --num-render-envs {render_ladder[0]} --max-total-vram-mib "
                    f"{int(max_vram_mib)} --robot-usd-path <ROBOT_USD> "
                    "--analytical-usd-path <CAM_USD> --analytical-manifest-path <CAM_JSON> "
                    "--analytical-manifest-sha256 <CAM_SHA256> --out-dir <FRESH_OUT_DIR> "
                    "--execute --explicit-go"
                ),
            },
            {
                "lane_id": "stage2_render_encode_export",
                "workflow_stage": "stage2_render_encode_export",
                "qualification_status": "gpu_plan_only_unmeasured",
                "render_profiles": render_profiles,
                "knob_ladder": {
                    "num_render_envs": render_ladder,
                    "vectorized_pose_pack": [False, True],
                    "pack_waves_by_length": [False, True],
                    "encode_queue_depth": [0, 4, 8],
                    "ffmpeg_threads": [None, 1, 2],
                },
                "primary_metrics": [
                    "verified_usable_demos_per_min_composite",
                    "peak_total_vram_mib",
                    "stage2_render_encode_all_s",
                    "finalize_hash_s",
                ],
                "invariants": [
                    "Same validated Stage 1 v2 receipt + actual USD/owner hashes + readback <= 1e-5 + luma >= 25 + std >= 5.",
                    "256x256, 480x480, 720x720, 1024x1024, and alternative renderers carry separate receipt labels and cannot rank across resolutions.",
                ],
                "stop_rules": common_stop_rules,
                "guarded_cli_template": (
                    f"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES={cuda_dev_tok} "
                    "python scripts/run_two_stage_factory.py --mode stage2_only "
                    f"--task <TASK_ID> [--allow-unqualified-task] --stage1-receipt <S1_RECEIPT> --stage1-owner-receipt <S1_OWNER> "
                    f"--resolution {res_flag} --num-render-envs <N> --encode-queue-depth <Q> [--ffmpeg-threads <T>] "
                    "[--vectorized-pose-pack] [--pack-waves-by-length] "
                    f"--max-total-vram-mib {int(max_vram_mib)} --robot-usd-path <ROBOT_USD> "
                    "--analytical-usd-path <CAM_USD> --analytical-manifest-path <CAM_JSON> "
                    "--analytical-manifest-sha256 <CAM_SHA256> --out-dir <FRESH_OUT_DIR> "
                    "--execute --explicit-go"
                ),
            },
            {
                "lane_id": "policy_training",
                "workflow_stage": "policy_training",
                "qualification_status": "gpu_plan_only_unmeasured",
                "recipes": [
                    {
                        "policy": "act_clean100",
                        "knob_ladder": {"physical_batch_size": act_bs_ladder, "workers": dl_workers_ladder, "precision": ["bf16"]},
                        "note": "Exact clean100 locked baseline uses batch_size=8, workers=8; grad_accum CLI flag pending implementation.",
                    },
                    {
                        "policy": "diffusion_clean100",
                        "knob_ladder": {
                            "physical_batch_size": diff_bs_ladder,
                            "num_workers": dl_workers_ladder,
                            "LEROBOT_VIDEO_DECODER_CACHE_SIZE": [16, 32],
                            "precision": ["bf16"],
                        },
                        "note": "Preserves effective batch size if grad_accum is added; benchmark decoder cache & workers separately.",
                    },
                ],
                "primary_metrics": [
                    "verified_usable_samples_per_s",
                    "peak_total_vram_mib",
                    "step_loss_and_grad_parity_vs_baseline",
                ],
                "invariants": [
                    "Preserve effective batch size and actual samples/draws seen per epoch; zero NaN/Inf loss or grad spikes.",
                    "Separate labels for distinct model architectures, precisions, or datasets.",
                ],
                "stop_rules": common_stop_rules,
                "guarded_cli_template": (
                    "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "
                    "python scripts/train_diffusion.py --batch-size <BS> --num-workers <W> "
                    "[--custom-ablation] --output-dir <FRESH_OUT_DIR> --execute --explicit-go  "
                    "# or train_act.py --batch-size <8|16> --workers <2|4|6|8|12> --output-dir <FRESH_OUT_DIR> --execute --explicit-go"
                ),
            },
            {
                "lane_id": "policy_evaluation",
                "workflow_stage": "policy_evaluation",
                "qualification_status": "gpu_plan_only_unmeasured",
                "knob_ladder": {
                    "num_envs": eval_ladder,
                    "render_mode": ["single_env_ref", "custom", "factory_exact"],
                    "inference_micro_batch": [1],
                },
                "primary_metrics": [
                    "verified_usable_episodes_per_min",
                    "peak_total_vram_mib",
                    "layer1_outcome_flip_count",
                ],
                "invariants": [
                    "Layer-1 compare_reproducible_outcomes requires zero outcome flips on ST900/ST1050/RW1650/guard/distractor.",
                    "inference_micro_batch=1 is currently hard-enforced by serve_policy.py; label mode separately.",
                ],
                "stop_rules": common_stop_rules,
                "guarded_cli_template": (
                    "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "
                    "python scripts/eval_closed_loop.py --num-envs <N> --render-mode <MODE> "
                    "--robot-usd-path <ROBOT_USD> --analytical-usd-path <CAM_USD> "
                    "--analytical-manifest-path <CAM_JSON> --analytical-manifest-sha256 <CAM_SHA256> "
                    "--output-dir <FRESH_OUT_DIR> --execute --explicit-go"
                ),
            },
        ],
    }


def compute_experiment_budget_estimate(
    *,
    receipts: Sequence[Mapping[str, Any] | str | Path],
    target_demos: int = 100,
    target_train_draws: int | None = None,
    target_eval_episodes: int = 40,
    hourly_rate_usd: float | None = None,
) -> dict[str, Any]:
    """Project measured wall-time (and optional cost) ONLY from verified receipts; never fabricate GPU ETAs."""
    if not _is_strict_int(target_demos) or target_demos < 1:
        raise ValueError(f"target_demos must be strict int >= 1, got {target_demos!r}")
    if target_train_draws is not None and (not _is_strict_int(target_train_draws) or target_train_draws < 1):
        raise ValueError(f"target_train_draws must be strict int >= 1 or None, got {target_train_draws!r}")
    if not _is_strict_int(target_eval_episodes) or target_eval_episodes < 1:
        raise ValueError(f"target_eval_episodes must be strict int >= 1, got {target_eval_episodes!r}")
    if hourly_rate_usd is not None and (not _is_finite_real(hourly_rate_usd) or float(hourly_rate_usd) < 0.0):
        raise ValueError(f"hourly_rate_usd must be finite >= 0.0 or None, got {hourly_rate_usd!r}")
    if not receipts:
        raise ValueError("receipts must be non-empty")

    loaded: list[dict[str, Any]] = []
    for item in receipts:
        doc = _load_json_strict(Path(item)) if isinstance(item, (str, Path)) else dict(item)
        validate_adaptive_ceiling_receipt(doc)
        loaded.append(doc)

    measured_stages: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_receipt_shas: set[str] = set()
    seen_stage_domains: set[tuple[str, str]] = set()
    gpu_stage_walls: dict[str, float] = {}
    cpu_stage_walls: dict[str, float] = {}
    seen_gpu_stages_projected: set[str] = set()

    for doc in loaded:
        rec_sha = str(doc["receipt_sha256"])
        if rec_sha in seen_receipt_shas:
            raise ValueError(f"Duplicate receipt_sha256 refused in budget estimate: {rec_sha!r}")
        seen_receipt_shas.add(rec_sha)
        stage = str(doc["workflow_stage"])
        domain = str(doc["execution_domain"])
        if (stage, domain) in seen_stage_domains:
            raise ValueError(f"Duplicate ({stage!r}, {domain!r}) receipt refused in budget estimate")
        seen_stage_domains.add((stage, domain))

        status = str(doc["status"])
        stop_reason = str(doc["stop_reason"])
        metric = str(doc["primary_metric_name"])
        thr = doc.get("selected_primary_throughput")
        est_wall_s: float | None = None
        target_unit: str | None = None
        target_qty: int | None = None
        if status == "pass" and thr is not None and float(thr) > 0.0:
            if metric in ("verified_usable_demos_per_min", "certified_demos_per_min"):
                target_unit, target_qty = "demos", int(target_demos)
                est_wall_s = round(60.0 * float(target_demos) / float(thr), 3)
            elif metric == "verified_usable_episodes_per_min":
                target_unit, target_qty = "episodes", int(target_eval_episodes)
                est_wall_s = round(60.0 * float(target_eval_episodes) / float(thr), 3)
            elif metric == "verified_usable_samples_per_s" and target_train_draws is not None:
                target_unit, target_qty = "sample_draws", int(target_train_draws)
                est_wall_s = round(float(target_train_draws) / float(thr), 3)
        if domain == "gpu_measured" and status == "pass" and est_wall_s is not None:
            seen_gpu_stages_projected.add(stage)
            gpu_stage_walls[stage] = est_wall_s
        elif domain == "cpu_measured" and status == "pass" and est_wall_s is not None:
            cpu_stage_walls[stage] = est_wall_s

        if stop_reason == STOP_REASON_CANDIDATE_LADDER_EXHAUSTED:
            warnings.append(
                f"{stage} ({domain}): candidate_ladder_exhausted — true hardware ceiling may be higher; extend ladder."
            )
        elif status == "fail":
            warnings.append(f"{stage} ({domain}): baseline_failed — no valid projection available.")

        measured_stages.append(
            {
                "workflow_stage": stage,
                "execution_domain": domain,
                "status": status,
                "stop_reason": stop_reason,
                "selected_candidate": doc.get("selected_candidate"),
                "primary_metric_name": metric,
                "selected_primary_throughput": thr,
                "speedup_vs_baseline": doc.get("speedup_vs_baseline"),
                "selected_peak_rss_mib": doc.get("selected_peak_rss_mib"),
                "selected_peak_vram_mib": doc.get("selected_peak_vram_mib"),
                "target_unit": target_unit,
                "target_quantity": target_qty,
                "estimated_wall_s": est_wall_s,
                "receipt_sha256": rec_sha,
            }
        )

    # Avoid double-counting overlapping composite stages with component stages!
    cpu_has_components = ("stage0_planning" in cpu_stage_walls) or ("stage2_render_encode_export" in cpu_stage_walls)
    cpu_composite_wall_s: float | None = cpu_stage_walls.get("factory_composite_cpu")
    if cpu_composite_wall_s is not None and cpu_has_components:
        warnings.append(
            "factory_composite_cpu overlaps stage0_planning/stage2_render_encode_export; excluded from cpu_measured_subtotal_wall_s to prevent double-counting."
        )
        cpu_measured_wall_s = sum(v for k, v in cpu_stage_walls.items() if k != "factory_composite_cpu")
    else:
        cpu_measured_wall_s = sum(cpu_stage_walls.values())

    gpu_has_components = ("stage1_physics_cert" in gpu_stage_walls) or ("stage2_render_encode_export" in gpu_stage_walls)
    gpu_composite_wall_s: float | None = gpu_stage_walls.get("factory_end_to_end_gpu")
    if gpu_composite_wall_s is not None and gpu_has_components:
        warnings.append(
            "factory_end_to_end_gpu overlaps stage1_physics_cert/stage2_render_encode_export; excluded from gpu_measured_subtotal_wall_s to prevent double-counting."
        )
        gpu_measured_wall_s = sum(v for k, v in gpu_stage_walls.items() if k != "factory_end_to_end_gpu")
        gpu_measured_count = sum(1 for k in gpu_stage_walls if k != "factory_end_to_end_gpu")
    else:
        gpu_measured_wall_s = sum(gpu_stage_walls.values())
        gpu_measured_count = len(gpu_stage_walls)

    expected_gpu_stages = (
        ("stage1_physics_cert", "stage1_physics_cert"),
        ("stage2_gpu_rendering", "stage2_render_encode_export"),
        ("policy_training_gpu", "policy_training"),
        ("policy_evaluation_gpu", "policy_evaluation"),
    )
    unmeasured_gpu_stages: list[dict[str, Any]] = []
    for label, stage_key in expected_gpu_stages:
        if stage_key not in seen_gpu_stages_projected:
            unmeasured_gpu_stages.append(
                {
                    "stage_label": label,
                    "workflow_stage": stage_key,
                    "status": "unmeasured_pending_gpu",
                    "estimated_wall_s": None,
                    "estimated_cost_usd": None,
                }
            )

    est_gpu_cost: float | None = (
        round((gpu_measured_wall_s / 3600.0) * float(hourly_rate_usd), 4)
        if (hourly_rate_usd is not None and gpu_measured_count > 0)
        else None
    )
    return {
        "schema_version": "so101_experiment_budget_estimate_v1",
        "target_demos": int(target_demos),
        "target_train_draws": target_train_draws,
        "target_eval_episodes": int(target_eval_episodes),
        "hourly_rate_usd": float(hourly_rate_usd) if hourly_rate_usd is not None else None,
        "measured_stages": measured_stages,
        "unmeasured_gpu_stages": unmeasured_gpu_stages,
        "cpu_composite_wall_s": round(cpu_composite_wall_s, 3) if cpu_composite_wall_s is not None else None,
        "gpu_composite_wall_s": round(gpu_composite_wall_s, 3) if gpu_composite_wall_s is not None else None,
        "cpu_measured_subtotal_wall_s": round(cpu_measured_wall_s, 3) if cpu_measured_wall_s > 0 else None,
        "gpu_measured_subtotal_wall_s": round(gpu_measured_wall_s, 3) if gpu_measured_count > 0 else None,
        "estimated_gpu_cost_usd": est_gpu_cost,
        "end_to_end_gpu_eta_available": len(unmeasured_gpu_stages) == 0 and gpu_measured_count > 0,
        "fabricated_gpu_estimates": False,
        "warnings": warnings,
        "note": (
            "Projections cover ONLY stages backed by validated receipts in their own execution domain. "
            "CPU sub-second contract/orchestration benchmarks are never substitutes for live GPU ETAs or cloud cost."
        ),
    }


def _write_exclusive_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return path


def run_cpu_workflow_profile(
    *,
    out_dir: str | Path,
    task_id: str = "cube_stack_v1",
    target_profile: str = "midrange_16g_candidate",
    target_gpu_vram_gib: float | None = None,
    target_gpu_count: int | None = None,
    preference: str = "balanced",
    stage0_seeds: Sequence[int] = (995100, 995101),
    stage0_workers: Sequence[int] = (1, 2),
    composite_seeds: Sequence[int] = (995400, 995401),
    resolution_hw: tuple[int, int] = (256, 256),
    frames_per_episode: int = 16,
    target_demos: int = 100,
    hourly_rate_usd: float | None = None,
) -> dict[str, Any]:
    """Run all 5 CPU adaptive harnesses and save reproducible config, receipts, GPU matrix, and budget."""
    import yaml

    from bimanual_so101.factory.config_loader import evaluate_factory_config, load_factory_config
    from bimanual_so101.factory.profiles import select_hardware_profile

    out_p = Path(out_dir).expanduser().resolve()
    rec_dir = out_p / "receipts"
    expected_outputs = (
        out_p / "workflow_profile_summary.json",
        out_p / "recommended_cpu_config.yaml",
        out_p / "gpu_followup_matrix.json",
        out_p / "budget_estimate.json",
        rec_dir / "stage0_planning.json",
        rec_dir / "stage2_encode_export.json",
        rec_dir / "factory_composite_cpu.json",
        rec_dir / "policy_training_cpu.json",
        rec_dir / "policy_evaluation_cpu.json",
    )
    for ep in expected_outputs:
        if ep.exists():
            raise FileExistsError(f"Refusing to overwrite existing workflow profile output: {ep}")
    summary_p = out_p / "workflow_profile_summary.json"
    rec_dir.mkdir(parents=True, exist_ok=True)

    hw = discover_host_hardware(allow_gpu_probe=False)
    r_s0 = benchmark_stage0_planning_cpu(
        task_id=task_id,
        seeds=stage0_seeds,
        worker_ladder=stage0_workers,
    )
    r_s2 = benchmark_stage2_encode_export_cpu(
        episode_lengths=(frames_per_episode, frames_per_episode + 8),
        resolution_hw=resolution_hw,
        num_envs=2,
    )
    r_comp = benchmark_factory_composite_cpu(
        task_id=task_id,
        seeds=composite_seeds,
        resolution_hw=resolution_hw,
        frames_per_episode=frames_per_episode,
    )
    r_tr = benchmark_training_ceiling_cpu(
        effective_batch_size=16,
        num_samples=32,
        num_epochs=1,
    )
    r_ev = benchmark_eval_ceiling_cpu(
        seeds=[996000 + i for i in range(16)],
        num_envs_ladder=(1, 2, 4, 8),
        ticks_per_ep=28,
    )

    saved_receipts: dict[str, dict[str, Any]] = {}
    receipt_map = {
        "stage0_planning": r_s0,
        "stage2_encode_export": r_s2,
        "factory_composite_cpu": r_comp,
        "policy_training_cpu": r_tr,
        "policy_evaluation_cpu": r_ev,
    }
    for name, rec in receipt_map.items():
        validate_adaptive_ceiling_receipt(rec)
        rp = _write_exclusive_json(rec_dir / f"{name}.json", rec)
        saved_receipts[name] = {
            "path": rp.name,
            "receipt_sha256": rec["receipt_sha256"],
            "status": rec["status"],
            "stop_reason": rec["stop_reason"],
            "selected_candidate": rec["selected_candidate"],
            "speedup_vs_baseline": rec.get("speedup_vs_baseline"),
            "execution_domain": rec["execution_domain"],
        }

    s0_workers_sel = int((r_s0.get("selected_knobs") or {}).get("cpu_workers", 1))
    cpu_cfg_doc = {
        "schema_version": "so101_factory_config_v1",
        "task_id": task_id,
        "profile_id": "cpu_dev_only",
        "environment_profile": "m16_hybrid_legacy_overhead_v1",
        "physics_backend": "none",
        "renderer_variant": "none",
        "resolution_hw": [int(resolution_hw[0]), int(resolution_hw[1])],
        "arm_layout_preset": "tabletop_parallel_v1",
        "home_pose_preset": "folded_home_v1",
        "count": len(composite_seeds),
        "seed_base": min(int(s) for s in composite_seeds),
        "seed_purpose": "fresh_generation",
        "cpu_workers": max(1, min(2, s0_workers_sel)),
        "num_cert_envs": 1,
        "num_render_envs": 1,
        "allow_unqualified": True,
        "notes": (
            f"Auto-generated from CPU workflow profile (target GPU profile={target_profile}; "
            f"stage0 selected cpu_workers={s0_workers_sel}, capped at 2 for cpu_dev_only safety)."
        ),
    }
    cfg_p = out_p / "recommended_cpu_config.yaml"
    with cfg_p.open("x", encoding="utf-8") as fh:
        yaml.safe_dump(cpu_cfg_doc, fh, sort_keys=False)
    loaded_cfg = load_factory_config(cfg_p)
    eval_cfg = evaluate_factory_config(loaded_cfg)

    selection = select_hardware_profile(
        profile_id=target_profile,
        host_hardware=hw,
        target_gpu_vram_gib=target_gpu_vram_gib,
        target_gpu_count=target_gpu_count,
        preference=preference,
    )
    eff_target_pid = selection["selected_profile_id"]
    gpu_mat = build_gpu_followup_matrix(
        host_hw=hw,
        target_gpu_vram_gib=target_gpu_vram_gib,
        target_gpu_count=target_gpu_count,
        profile_id=target_profile,
        preference=preference,
    )
    gm_p = _write_exclusive_json(out_p / "gpu_followup_matrix.json", gpu_mat)

    budget = compute_experiment_budget_estimate(
        receipts=[r_s0, r_s2, r_comp, r_tr, r_ev],
        target_demos=target_demos,
        hourly_rate_usd=hourly_rate_usd,
    )
    bud_p = _write_exclusive_json(out_p / "budget_estimate.json", budget)

    summary_body: dict[str, Any] = {
        "schema_version": "so101_workflow_profile_summary_v1",
        "execution_domain": "cpu_measured",
        "gpu_touched": False,
        "task_id": task_id,
        "target_profile_id": eff_target_pid,
        "profile_selection": selection,
        "host_hardware": hw,
        "receipts": saved_receipts,
        "recommended_cpu_config": {
            "path": cfg_p.name,
            "sha256": sha256_file(cfg_p),
            "config_valid": bool(eval_cfg.get("ok", False)),
            "status": eval_cfg.get("status"),
        },
        "gpu_followup_matrix": {
            "path": gm_p.name,
            "sha256": sha256_file(gm_p),
            "execution_domain": gpu_mat["execution_domain"],
            "recommended_cap_vram_mib": gpu_mat["recommended_cap_vram_mib"],
        },
        "budget_estimate": {
            "path": bud_p.name,
            "sha256": sha256_file(bud_p),
            "end_to_end_gpu_eta_available": budget["end_to_end_gpu_eta_available"],
            "unmeasured_gpu_stage_count": len(budget["unmeasured_gpu_stages"]),
        },
        "warnings": list(budget["warnings"]),
    }
    summary_body["summary_sha256"] = _canonical_sha256(summary_body)
    _write_exclusive_json(summary_p, summary_body)
    return summary_body


__all__ = [
    "ADAPTIVE_CEILING_RECEIPT_SCHEMA",
    "ALL_STOP_REASONS",
    "MATCHING_IDENTITY_FIELDS",
    "STOP_REASON_BASELINE_FAILED",
    "STOP_REASON_CANDIDATE_LADDER_EXHAUSTED",
    "STOP_REASON_CORRECTNESS_OR_PARITY_FAILURE",
    "STOP_REASON_GUARD_FAILURE",
    "STOP_REASON_QUALITY_FAILURE",
    "STOP_REASON_RESOURCE_LIMIT",
    "STOP_REASON_THROUGHPUT_PLATEAU",
    "VALID_EXECUTION_DOMAINS",
    "VALID_WORKFLOW_STAGES",
    "AdaptiveCeilingPolicy",
    "CeilingCandidateResult",
    "WorkflowIdentity",
    "benchmark_eval_ceiling_cpu",
    "benchmark_factory_composite_cpu",
    "benchmark_stage0_planning_cpu",
    "benchmark_stage2_encode_export_cpu",
    "benchmark_training_ceiling_cpu",
    "build_gpu_followup_matrix",
    "compare_adaptive_ceiling_receipts",
    "compute_adaptive_ceiling_receipt_sha256",
    "compute_experiment_budget_estimate",
    "discover_host_hardware",
    "read_process_peak_rss_mib",
    "run_adaptive_ceiling_sweep",
    "run_cpu_workflow_profile",
    "validate_adaptive_ceiling_receipt",
]
