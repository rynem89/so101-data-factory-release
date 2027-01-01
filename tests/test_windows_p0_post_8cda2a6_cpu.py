"""Pure-CPU regression tests for post-8cda2a6 Windows 11 P0-1..P0-7 hardening fixes."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from bimanual_so101.core.paths import build_safe_subprocess_env
from bimanual_so101.factory import quality_report
from bimanual_so101.policies import diffusion_owner
from bimanual_so101.sim import gpu_guard

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _cpu_env() -> dict[str, str]:
    return build_safe_subprocess_env(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}",
        }
    )


# --- P0-1: Authoritative typed WDDM GPU conflict classifier ---


def test_wddm_typed_xml_blocks_compute_mixed_unknown_and_allows_gfx_only() -> None:
    xml_out = """<?xml version="1.0" ?>
<nvidia_smi_log>
  <gpu id="00000000:01:00.0">
    <fb_memory_usage>
      <total>8188 MiB</total>
      <used>673 MiB</used>
    </fb_memory_usage>
    <processes>
      <process_info>
        <pid>101</pid>
        <type>G</type>
        <process_name>C:\\Windows\\System32\\dwm.exe</process_name>
        <used_memory>N/A</used_memory>
      </process_info>
      <process_info>
        <pid>202</pid>
        <type>C</type>
        <process_name>C:\\env\\python.exe</process_name>
        <used_memory>N/A</used_memory>
      </process_info>
      <process_info>
        <pid>303</pid>
        <type>C+G</type>
        <process_name>C:\\app\\mixed.exe</process_name>
        <used_memory>N/A</used_memory>
      </process_info>
      <process_info>
        <pid>404</pid>
        <type>UNKNOWN</type>
        <process_name>[Insufficient Permissions]</process_name>
        <used_memory>N/A</used_memory>
      </process_info>
      <process_info>
        <pid>505</pid>
        <type>G</type>
        <process_name>C:\\app\\mystery_eng.exe</process_name>
        <used_memory>N/A</used_memory>
      </process_info>
    </processes>
  </gpu>
</nvidia_smi_log>
"""
    parsed = gpu_guard._parse_nvidia_smi_xml_processes(xml_out, my_pid=999, parent_pid=998)
    assert parsed["driver_total_vram_mib"] == 673.0
    assert parsed["pytorch_allocated_mib"] is None
    assert parsed["pytorch_reserved_mib"] is None
    by_pid = {e["pid"]: e for e in parsed["processes"]}
    assert by_pid[202]["per_process_vram_mib"] is None  # N/A is NEVER coerced to 0.0
    assert by_pid[202]["process_type"] == "C"

    # Absent/empty GPU-Engine data MUST still block C, C+G, and unknown/protected PIDs.
    # Only verified G (pid 101) is allowed; pid 505 has an unknown engine type so it is blocked.
    conflicts = gpu_guard._classify_windows_wddm_typed_processes(
        parsed["processes"],
        gpu_engines={202: {"compute": 0.0}, 505: {"weirdupstreamengine": 1.0}},
    )
    conflict_pids = {c["pid"] for c in conflicts}
    assert conflict_pids == {202, 303, 404, 505}
    assert 101 not in conflict_pids

    # Also verify end-to-end _query_windows_gpu_conflicts blocks on C [N/A] with 0% engine data.
    found = gpu_guard._query_windows_gpu_conflicts(
        ps_runner=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, xml_out, ""),
        my_pid=999,
        parent_pid=998,
        gpu_engine_fn=lambda: {},
        nvml_processes_fn=lambda: None,
    )
    assert {c["pid"] for c in found} == {202, 303, 404}

    # Malformed XML and unsupported <processes> fail closed.
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        gpu_guard._parse_nvidia_smi_xml_processes("<not-xml", my_pid=1, parent_pid=2)
    unsupported_xml = "<nvidia_smi_log><gpu><processes>Not Supported</processes></gpu></nvidia_smi_log>"
    with pytest.raises(RuntimeError, match="unsupported/unavailable"):
        gpu_guard._parse_nvidia_smi_xml_processes(unsupported_xml, my_pid=1, parent_pid=2)


def test_wddm_csv_fallback_blocks_protected_ui_when_engine_data_absent() -> None:
    na_prot = {"pid": 501, "process_name": "[Insufficient Permissions]", "used_memory_mib": None}
    # Absent engine entry for pid 501 MUST block fail-closed!
    conflicts = gpu_guard._classify_windows_wddm_compute_apps(
        [na_prot],
        gpu_engines={999: {"3d": 1.0}},
        process_path_fn=lambda _pid: None,
    )
    assert len(conflicts) == 1
    assert conflicts[0]["classification"] == "unverified_na_absent_engine_data"


def test_wddm_mixed_cg_live_module_and_compositor_classification() -> None:
    # (a) type=C always blocked even with zero CUDA DLLs & zero engine counters
    c_only = [{"pid": 11, "process_type": "C", "per_process_vram_mib": None, "process_name": "python.exe"}]
    out_c = gpu_guard._classify_windows_wddm_typed_processes(
        c_only,
        gpu_engines={11: {"3d": 0.0}},
        module_inspector_fn=lambda _pid: ("ok", ["kernel32.dll"]),
        driver_total_vram_mib=500.0,
        max_idle_vram_mib=2048.0,
    )
    assert [x["pid"] for x in out_c] == [11]

    # (b) type=C+G with nvcuda64.dll loaded -> BLOCKED
    cg_cuda = [{"pid": 12, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "worker.exe"}]
    out_cuda = gpu_guard._classify_windows_wddm_typed_processes(
        cg_cuda,
        gpu_engines={12: {"3d": 1.0}},
        module_inspector_fn=lambda _pid: ("ok", ["kernel32.dll", "nvcuda64.dll"]),
        driver_total_vram_mib=500.0,
        max_idle_vram_mib=2048.0,
    )
    assert len(out_cuda) == 1 and out_cuda[0]["classification"] == "blocked_mixed_process_cuda_dll_loaded"

    # (c) type=C+G with ZERO CUDA DLLs & ZERO compute/cuda counters under 2048 MiB -> ADMITTED
    #     (including positive D3D framebuffer MiB under WDDM)
    cg_desktop = [{"pid": 13, "process_type": "C+G", "per_process_vram_mib": 95.0, "process_name": "msedgewebview2.exe"}]
    out_ok = gpu_guard._classify_windows_wddm_typed_processes(
        cg_desktop,
        gpu_engines={13: {"3d": 0.4, "copy": 0.1}},
        module_inspector_fn=lambda _pid: ("ok", ["kernel32.dll", "d3d11.dll", "dxgi.dll"]),
        driver_total_vram_mib=1200.0,
        max_idle_vram_mib=2048.0,
    )
    assert out_ok == []

    # (c-cuda) Same 95 MiB C+G process WITH nvcuda64.dll loaded -> still BLOCKED
    out_d3d_cuda = gpu_guard._classify_windows_wddm_typed_processes(
        cg_desktop,
        gpu_engines={13: {"3d": 0.4, "copy": 0.1}},
        module_inspector_fn=lambda _pid: ("ok", ["kernel32.dll", "d3d11.dll", "nvcuda64.dll"]),
        driver_total_vram_mib=1200.0,
        max_idle_vram_mib=2048.0,
    )
    assert len(out_d3d_cuda) == 1 and out_d3d_cuda[0]["classification"] == "blocked_mixed_process_cuda_dll_loaded"

    # (c2) Same clean C+G process BLOCKED if baseline device VRAM exceeds idle cap (2048 MiB)
    out_over = gpu_guard._classify_windows_wddm_typed_processes(
        cg_desktop,
        gpu_engines={13: {"3d": 0.4}},
        module_inspector_fn=lambda _pid: ("ok", ["kernel32.dll", "d3d11.dll"]),
        driver_total_vram_mib=2100.0,
        max_idle_vram_mib=2048.0,
    )
    assert len(out_over) == 1 and out_over[0]["classification"] == "blocked_mixed_process_over_idle_cap"

    # (d) type=C+G unreadable non-SystemRoot process -> BLOCKED fail-closed
    cg_unreadable = [{"pid": 14, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "unknown.exe"}]
    out_deny = gpu_guard._classify_windows_wddm_typed_processes(
        cg_unreadable,
        gpu_engines={14: {"3d": 0.1}},
        module_inspector_fn=lambda _pid: ("access_denied", []),
        process_path_fn=lambda _pid: r"C:\Users\bob\mystery.exe",
        driver_total_vram_mib=500.0,
        max_idle_vram_mib=2048.0,
    )
    assert len(out_deny) == 1 and out_deny[0]["classification"] == "blocked_mixed_process_access_denied_non_protected_path"

    # (e) verified %SystemRoot%\System32\dwm.exe with access_denied + valid Authenticode + zero compute/cuda counters -> ADMITTED
    with mock.patch.dict(os.environ, {"SystemRoot": r"C:\Windows"}, clear=False):
        cg_dwm = [{"pid": 15, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "dwm.exe"}]
        out_dwm = gpu_guard._classify_windows_wddm_typed_processes(
            cg_dwm,
            gpu_engines={15: {"3d": 0.2}},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: r"C:\Windows\System32\dwm.exe",
            authenticode_fn=lambda _p: (True, "CN=Microsoft Windows, O=Microsoft Corporation"),
            driver_total_vram_mib=600.0,
            max_idle_vram_mib=2048.0,
        )
        assert out_dwm == []

    # (f) Default live path on os.name == "nt" invokes _query_windows_target_adapter_luid,
    #     _query_windows_gpu_engine_usage(target_luid=...) & _query_windows_process_modules automatically!
    xml_live = """<?xml version="1.0" ?>
<nvidia_smi_log><gpu id="0">
  <product_name>NVIDIA GeForce RTX 4070 Laptop GPU</product_name>
  <fb_memory_usage><used>700 MiB</used></fb_memory_usage>
  <processes><process_info><pid>16</pid><type>C+G</type><process_name>app.exe</process_name><used_memory>N/A</used_memory></process_info></processes>
</gpu></nvidia_smi_log>"""
    called = {"eng": 0, "mod": 0, "nvml": 0, "luid": 0}

    def _fake_luid(**kw):
        called["luid"] += 1
        assert kw.get("target_product_name") == "NVIDIA GeForce RTX 4070 Laptop GPU"
        return "luid_0x00000000_0x0000AAAA"

    def _fake_eng(*, target_luid=None):
        called["eng"] += 1
        assert target_luid == "luid_0x00000000_0x0000AAAA"
        return {16: {"3d": 0.5, "legacyoverlay": 0.0, "ofa_0": 0.0}}

    def _fake_mod(pid: int):
        called["mod"] += 1
        assert pid == 16
        return "ok", ["kernel32.dll", "d3d12.dll"]

    def _fake_nvml(**_kw):
        called["nvml"] += 1
        return None

    with (
        mock.patch.object(os, "name", "nt"),
        mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False),
        mock.patch.object(gpu_guard, "_query_nvml_adapter_processes", side_effect=_fake_nvml),
        mock.patch.object(gpu_guard, "_query_windows_target_adapter_luid", side_effect=_fake_luid),
        mock.patch.object(gpu_guard, "_query_windows_gpu_engine_usage", side_effect=_fake_eng),
        mock.patch.object(gpu_guard, "_query_windows_process_modules", side_effect=_fake_mod),
        mock.patch.object(
            gpu_guard.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["nvidia-smi", "-q", "-x"], 0, xml_live, ""),
        ),
    ):
        res_live = gpu_guard.detect_conflicting_gpu_training_processes()
        guard_live = gpu_guard.enforce_live_gpu_guards(execute=True, explicit_go=True, device="cuda:0")
    assert res_live == []
    assert guard_live["allowed"] is True and guard_live["conflicts_found"] == 0
    assert called == {"eng": 2, "mod": 2, "nvml": 2, "luid": 2}

    # Verify target_luid counter filtering isolates RTX adapter from iGPU & preserves underscore suffixes
    counters = "\n".join(
        [
            r"\\host\gpu engine(pid_20_luid_0x00000000_0x0000aaaa_phys_0_eng_0_engtype_3D)\utilization percentage=1.0",
            r"\\host\gpu engine(pid_20_luid_0x00000000_0x0000aaaa_phys_0_eng_1_engtype_OFA_0)\utilization percentage=0.0",
            r"\\host\gpu engine(pid_20_luid_0x00000000_0x0000aaaa_phys_0_eng_2_engtype_LegacyOverlay)\utilization percentage=0.0",
            r"\\host\gpu engine(pid_20_luid_0x00000000_0x0000bbbb_phys_0_eng_0_engtype_Compute_0)\utilization percentage=99.0",
        ]
    )
    only_a = gpu_guard._parse_windows_gpu_engine_counters(counters, target_luid="luid_0x00000000_0x0000AAAA")
    assert only_a == {20: {"3d": 1.0, "ofa_0": 0.0, "legacyoverlay": 0.0}}


def test_wddm_legacyoverlay_ofa_luid_isolation_authenticode_and_invariants() -> None:
    # 1. legacyoverlay + ofa + ofa_0 accepted; compute_0/cuda/unknown rejected
    assert gpu_guard._is_windows_known_non_compute_engine("legacyoverlay") is True
    assert gpu_guard._is_windows_known_non_compute_engine("OFA") is True
    assert gpu_guard._is_windows_known_non_compute_engine("OFA_0") is True
    assert gpu_guard._is_windows_known_non_compute_engine("copy_1") is True
    assert gpu_guard._is_windows_known_non_compute_engine("compute") is False
    assert gpu_guard._is_windows_known_non_compute_engine("compute_0") is False
    assert gpu_guard._is_windows_known_non_compute_engine("cuda") is False
    assert gpu_guard._is_windows_known_non_compute_engine("ofa_weird") is False
    assert gpu_guard._is_windows_known_non_compute_engine("mystery") is False

    # 2. Multi-LUID isolation: iGPU 3d does NOT satisfy RTX LUID presence -> BLOCKED!
    raw_multi = "\n".join(
        [
            r"pid_30_luid_0x00000000_0x00001111_phys_0_eng_0_engtype_3D=2.5",  # iGPU
            r"pid_31_luid_0x00000000_0x00002222_phys_0_eng_0_engtype_Compute_0=0.0",  # RTX compute
            r"pid_32_luid_0x00000000_0x00002222_phys_0_eng_0_engtype_LegacyOverlay=0.0",  # RTX non-compute
            r"pid_32_luid_0x00000000_0x00002222_phys_0_eng_1_engtype_OFA_0=0.0",  # RTX OFA
        ]
    )
    rtx_eng = gpu_guard._parse_windows_gpu_engine_counters(raw_multi, target_luid="luid_0x00000000_0x00002222")
    assert rtx_eng == {31: {"compute_0": 0.0}, 32: {"legacyoverlay": 0.0, "ofa_0": 0.0}}
    cg_multi = [
        {"pid": 30, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "igpu_only.exe"},
        {"pid": 31, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "rtx_comp.exe"},
        {"pid": 32, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "overlay.exe"},
    ]
    res_multi = gpu_guard._classify_windows_wddm_typed_processes(
        cg_multi,
        gpu_engines=rtx_eng,
        module_inspector_fn=lambda _pid: ("ok", ["kernel32.dll", "d3d11.dll"]),
        driver_total_vram_mib=800.0,
        max_idle_vram_mib=2048.0,
    )
    by_pid = {r["pid"]: r["classification"] for r in res_multi}
    assert by_pid == {
        30: "blocked_mixed_process_missing_target_luid_engines",
        31: "blocked_compute_or_cuda_engine",
    }

    # 3. Missing driver_total_vram_mib (None) MUST block C+G fail-closed!
    res_novram = gpu_guard._classify_windows_wddm_typed_processes(
        [{"pid": 32, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "overlay.exe"}],
        gpu_engines=rtx_eng,
        module_inspector_fn=lambda _pid: ("ok", ["kernel32.dll"]),
        driver_total_vram_mib=None,
        max_idle_vram_mib=2048.0,
    )
    assert len(res_novram) == 1 and res_novram[0]["classification"] == "blocked_mixed_process_unknown_device_vram"

    # 4. Authenticode + protected path checks for access_denied C+G processes
    with mock.patch.dict(os.environ, {"SystemRoot": r"C:\Windows", "ProgramFiles": r"C:\Program Files"}, clear=False):
        dwm_path = r"C:\Windows\System32\dwm.exe"
        intel_path = r"C:\Windows\System32\DriverStore\FileRepository\igcc_dch\IntelGraphicsSoftware.exe"
        user_path = r"C:\Users\bob\Downloads\dwm.exe"

        # Signed OS dwm.exe with target-LUID non-compute engines -> ADMITTED
        assert gpu_guard._classify_windows_wddm_typed_processes(
            [{"pid": 40, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "dwm.exe"}],
            gpu_engines={40: {"3d": 0.1, "legacyoverlay": 0.0}},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: dwm_path,
            authenticode_fn=lambda _p: (True, "CN=Microsoft Windows, O=Microsoft Corporation"),
            driver_total_vram_mib=600.0,
            max_idle_vram_mib=2048.0,
        ) == []

        # Signed Intel DriverStore overlay with target-LUID non-compute engines -> ADMITTED
        assert gpu_guard._classify_windows_wddm_typed_processes(
            [{"pid": 41, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "IntelGraphicsSoftware.exe"}],
            gpu_engines={41: {"legacyoverlay": 0.0, "ofa_0": 0.0}},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: intel_path,
            authenticode_fn=lambda _p: (True, "CN=Intel Corporation, O=Intel Corporation"),
            driver_total_vram_mib=600.0,
            max_idle_vram_mib=2048.0,
        ) == []

        # Signed OS binary with MISSING target-LUID engines -> BLOCKED
        miss_eng = gpu_guard._classify_windows_wddm_typed_processes(
            [{"pid": 42, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "dwm.exe"}],
            gpu_engines={99: {"3d": 0.1}},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: dwm_path,
            authenticode_fn=lambda _p: (True, "CN=Microsoft Windows"),
            driver_total_vram_mib=600.0,
            max_idle_vram_mib=2048.0,
        )
        assert miss_eng[0]["classification"] == "blocked_mixed_process_missing_target_luid_engines"

        # Unsigned binary in System32 -> BLOCKED
        unsig = gpu_guard._classify_windows_wddm_typed_processes(
            [{"pid": 43, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "dwm.exe"}],
            gpu_engines={43: {"3d": 0.1}},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: dwm_path,
            authenticode_fn=lambda _p: (False, "winverifytrust_status=0x800B0100"),
            driver_total_vram_mib=600.0,
            max_idle_vram_mib=2048.0,
        )
        assert unsig[0]["classification"] == "blocked_mixed_process_access_denied_unsigned_or_untrusted"

        # Signed binary from unknown vendor -> BLOCKED
        bad_vendor = gpu_guard._classify_windows_wddm_typed_processes(
            [{"pid": 44, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "overlay.exe"}],
            gpu_engines={44: {"3d": 0.1}},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: dwm_path,
            authenticode_fn=lambda _p: (False, "untrusted_signer:CN=Random Co"),
            driver_total_vram_mib=600.0,
            max_idle_vram_mib=2048.0,
        )
        assert bad_vendor[0]["classification"] == "blocked_mixed_process_access_denied_unsigned_or_untrusted"

        # Access-denied binary outside protected directories -> BLOCKED
        outside = gpu_guard._classify_windows_wddm_typed_processes(
            [{"pid": 45, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "dwm.exe"}],
            gpu_engines={45: {"3d": 0.1}},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: user_path,
            authenticode_fn=lambda _p: (True, "CN=Microsoft Windows"),
            driver_total_vram_mib=600.0,
            max_idle_vram_mib=2048.0,
        )
        assert outside[0]["classification"] == "blocked_mixed_process_access_denied_non_protected_path"

    # 5. Live Windows path with failed target LUID resolution -> FAIL-CLOSED RuntimeError!
    xml_live = """<?xml version="1.0" ?>
<nvidia_smi_log><gpu id="0">
  <fb_memory_usage><used>500 MiB</used></fb_memory_usage>
  <processes><process_info><pid>50</pid><type>C+G</type><process_name>app.exe</process_name><used_memory>N/A</used_memory></process_info></processes>
</gpu></nvidia_smi_log>"""
    with (
        mock.patch.object(os, "name", "nt"),
        mock.patch.object(gpu_guard, "_query_nvml_adapter_processes", return_value=None),
        mock.patch.object(gpu_guard, "_query_windows_target_adapter_luid", return_value=None),
        mock.patch.object(
            gpu_guard.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["nvidia-smi", "-q", "-x"], 0, xml_live, ""),
        ),
    ):
        with pytest.raises(RuntimeError, match="AdapterLuid"):
            gpu_guard._query_windows_gpu_conflicts()

    # 6. Type C with [N/A] memory and 3d-only engine -> ALWAYS BLOCKED
    c_res = gpu_guard._classify_windows_wddm_typed_processes(
        [{"pid": 60, "process_type": "C", "per_process_vram_mib": None, "process_name": "python.exe"}],
        gpu_engines={60: {"3d": 0.1}},
        module_inspector_fn=lambda _pid: ("ok", ["kernel32.dll"]),
        driver_total_vram_mib=400.0,
        max_idle_vram_mib=2048.0,
    )
    assert len(c_res) == 1 and c_res[0]["classification"] == "blocked_compute_or_mixed_process_na_vram"


def test_wddm_dwm_wts_sid_proof_and_structured_diagnostic_json() -> None:
    dwm_entry = [{"pid": 1448, "process_type": "C+G", "per_process_vram_mib": None, "process_name": "dwm.exe"}]
    good_engines = {1448: {"3d": 0.2, "copy": 0.0, "legacyoverlay": 0.0, "ofa_0": 0.0}}
    luid = "luid_0x00000000_0x00012345"
    required_diag_keys = {
        "reason",
        "pid",
        "resolved_adapter_luid",
        "driver_total_vram_mib",
        "max_idle_vram_mib",
        "max_total_vram_mib",
        "observed_target_luid_engines",
        "image_path",
        "wts_user_sid",
        "setup_hint",
    }

    with mock.patch.dict(os.environ, {"SystemRoot": r"C:\Windows"}, clear=False):
        # (a) Missing image_path + null wts_user_sid (dwm.exe name alone) -> BLOCKED with full diagnostic JSON
        blocked_null = gpu_guard._classify_windows_wddm_typed_processes(
            dwm_entry,
            gpu_engines=good_engines,
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: None,
            authenticode_fn=lambda _p: (True, "CN=Microsoft Windows, O=Microsoft Corporation"),
            wts_sid_fn=lambda _pid: {
                "current_session_id": 1,
                "pid_session_id": 1,
                "wts_process_name": "dwm.exe",
                "wts_user_sid": None,
            },
            dwm_exists_fn=lambda _p: True,
            driver_total_vram_mib=273.0,
            max_idle_vram_mib=2048.0,
            max_total_vram_mib=7168.0,
            resolved_adapter_luid=luid,
        )
        assert len(blocked_null) == 1
        d = blocked_null[0]["diagnostic"]
        assert required_diag_keys.issubset(d.keys())
        assert d["reason"] == "blocked_mixed_process_access_denied_unverified_identity"
        assert d["pid"] == 1448
        assert d["resolved_adapter_luid"] == luid
        assert d["driver_total_vram_mib"] == 273.0
        assert d["max_idle_vram_mib"] == 2048.0
        assert d["max_total_vram_mib"] == 7168.0
        assert d["observed_target_luid_engines"] == good_engines[1448]
        assert d["image_path"] is None and d["wts_user_sid"] is None
        assert "SeDebugPrivilege" in str(d["setup_hint"])

        # (b) Wrong user SID (regular user trying to spoof dwm.exe) -> BLOCKED fail-closed
        blocked_spoof = gpu_guard._classify_windows_wddm_typed_processes(
            dwm_entry,
            gpu_engines=good_engines,
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: None,
            authenticode_fn=lambda _p: (True, "CN=Microsoft Windows, O=Microsoft Corporation"),
            wts_sid_fn=lambda _pid: {
                "current_session_id": 1,
                "pid_session_id": 1,
                "wts_process_name": "dwm.exe",
                "wts_user_sid": "S-1-5-21-123456789-987654321-1001",
            },
            dwm_exists_fn=lambda _p: True,
            driver_total_vram_mib=273.0,
            max_idle_vram_mib=2048.0,
            max_total_vram_mib=7168.0,
            resolved_adapter_luid=luid,
        )
        assert len(blocked_spoof) == 1
        assert blocked_spoof[0]["reason"] == "blocked_mixed_process_access_denied_unverified_identity"
        assert blocked_spoof[0]["wts_user_sid"] == "S-1-5-21-123456789-987654321-1001"

        # (c) Exact DWM case: access_denied + image_path=None + S-1-5-90-0-1 + session=1
        #     + signed System32\dwm.exe + target-RTX-LUID non-compute engines + 273 MiB <= 2048 MiB -> ADMITTED
        admitted = gpu_guard._classify_windows_wddm_typed_processes(
            dwm_entry,
            gpu_engines=good_engines,
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: None,
            authenticode_fn=lambda p: (p.lower().endswith(r"\system32\dwm.exe"), "CN=Microsoft Windows, O=Microsoft Corporation"),
            wts_sid_fn=lambda _pid: {
                "current_session_id": 1,
                "pid_session_id": 1,
                "wts_process_name": "dwm.exe",
                "wts_user_sid": "S-1-5-90-0-1",
            },
            dwm_exists_fn=lambda _p: True,
            driver_total_vram_mib=273.0,
            max_idle_vram_mib=2048.0,
            max_total_vram_mib=7168.0,
            resolved_adapter_luid=luid,
        )
        assert admitted == []

        # (d) Exact DWM case with missing target-LUID engines -> BLOCKED
        miss_eng = gpu_guard._classify_windows_wddm_typed_processes(
            dwm_entry,
            gpu_engines={},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: None,
            authenticode_fn=lambda _p: (True, "CN=Microsoft Windows, O=Microsoft Corporation"),
            wts_sid_fn=lambda _pid: {
                "current_session_id": 1,
                "pid_session_id": 1,
                "wts_process_name": "dwm.exe",
                "wts_user_sid": "S-1-5-90-0-1",
            },
            dwm_exists_fn=lambda _p: True,
            driver_total_vram_mib=273.0,
            max_idle_vram_mib=2048.0,
            max_total_vram_mib=7168.0,
            resolved_adapter_luid=luid,
        )
        assert len(miss_eng) == 1 and miss_eng[0]["reason"] == "blocked_mixed_process_missing_target_luid_engines"

        # (e) Exact DWM case with compute engine present -> BLOCKED
        has_comp = gpu_guard._classify_windows_wddm_typed_processes(
            dwm_entry,
            gpu_engines={1448: {"3d": 0.2, "compute_0": 0.0}},
            module_inspector_fn=lambda _pid: ("access_denied", []),
            process_path_fn=lambda _pid: None,
            authenticode_fn=lambda _p: (True, "CN=Microsoft Windows, O=Microsoft Corporation"),
            wts_sid_fn=lambda _pid: {
                "current_session_id": 1,
                "pid_session_id": 1,
                "wts_process_name": "dwm.exe",
                "wts_user_sid": "S-1-5-90-0-1",
            },
            dwm_exists_fn=lambda _p: True,
            driver_total_vram_mib=273.0,
            max_idle_vram_mib=2048.0,
            max_total_vram_mib=7168.0,
            resolved_adapter_luid=luid,
        )
        assert len(has_comp) == 1 and has_comp[0]["reason"] == "blocked_compute_or_cuda_engine"

    # (f) enforce_live_gpu_guards embeds structured diagnostic JSON on rejection
    with (
        mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False),
        mock.patch.object(gpu_guard, "detect_conflicting_gpu_training_processes", return_value=blocked_null),
    ):
        with pytest.raises(PermissionError, match="diagnostics=") as ei:
            gpu_guard.enforce_live_gpu_guards(
                execute=True,
                explicit_go=True,
                device="cuda:0",
                max_idle_vram_mib=2048.0,
                max_total_vram_mib=7168.0,
            )
    payload_str = str(ei.value).split("diagnostics=", 1)[1]
    parsed_diags = json.loads(payload_str)
    assert isinstance(parsed_diags, list) and len(parsed_diags) == 1
    assert required_diag_keys.issubset(parsed_diags[0].keys())
    assert parsed_diags[0]["resolved_adapter_luid"] == luid


def test_prepare_portable_dual_assets_bootstrap_box_source_and_ref_parsing(tmp_path: Path) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import prepare_portable_dual_assets as ppda

    rid, rev = ppda._parse_hf_repo_ref(ppda.DEFAULT_ASSETS_HF_REF, None)
    assert rid == "rynem8/so101-newton-assets"
    assert rev == ppda.DEFAULT_ASSETS_HF_REVISION
    assert len(rev or "") == 40

    # Conflicting revision fails closed
    with pytest.raises(ValueError, match="conflicting revision"):
        ppda._parse_hf_repo_ref("rynem8/so101-newton-assets@1111111", "2222222")

    # Tampered box source bootstrap rejected
    def _bad_box_dl(repo_id: str, revision: str | None, local_dir: str, repo_type: str = "dataset", allow_patterns: str = "") -> None:
        assert repo_type == "dataset" and "handled_box_source_bundle" in allow_patterns
        d = Path(local_dir) / "handled_box_source_bundle"
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text('{"tampered": true}', encoding="utf-8")

    with pytest.raises(ValueError, match="producer-pinned"):
        ppda.bootstrap_box_source_bundle(ppda.DEFAULT_ASSETS_HF_REF, tmp_path / "box_bad", download_fn=_bad_box_dl)

    # Valid box source mock passes manifest check + SourceBundle.load (when SO101_TEST_BOX_SOURCE is set)
    real_box_env = os.environ.get("SO101_TEST_BOX_SOURCE", "").strip()
    if real_box_env and Path(real_box_env).is_dir():
        import shutil as _sh

        def _good_box_dl(repo_id: str, revision: str | None, local_dir: str, repo_type: str = "dataset", allow_patterns: str = "") -> None:
            assert repo_id == ppda.DEFAULT_ASSETS_HF_REPO and revision == ppda.DEFAULT_ASSETS_HF_REVISION
            _sh.copytree(Path(real_box_env), Path(local_dir) / "handled_box_source_bundle")

        rep = ppda.bootstrap_box_source_bundle(ppda.DEFAULT_ASSETS_HF_REF, tmp_path / "box_ok", download_fn=_good_box_dl)
        assert rep["status"] == "PASS_BOX_SOURCE_BUNDLE_VERIFIED"
        assert rep["manifest_sha256"] == ppda.PINNED_BOX_MANIFEST_SHA256


# --- P0-2: Lock-serialized idempotent Job Object closure + watchdog FD safety ---


def test_close_owned_subprocess_resources_thread_safe_idempotent() -> None:
    closed: list[int] = []
    close_lock = threading.Lock()

    def _close(h: int) -> None:
        with close_lock:
            closed.append(h)

    proc = SimpleNamespace(
        _so101_win_job=55555,
        _so101_win_job_lock=threading.Lock(),
        _so101_win_job_closed=False,
    )
    threads = [
        threading.Thread(
            target=gpu_guard.close_owned_subprocess_resources,
            args=(proc,),
            kwargs={"close_handle_fn": _close},
        )
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert closed == [55555]


def test_quality_report_watchdog_timeout_preserves_parent_stdio(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timed out"):
        quality_report.scan_decoded_rgb(
            tmp_path / "dummy.mp4",
            16,
            16,
            2,
            20,
            timeout_s=0.2,
            cmd_override=[sys.executable, "-c", "import time; time.sleep(10)"],
        )
    assert not sys.stdout.closed
    assert not sys.stderr.closed


# --- P0-3: Diffusion last_checkpoint.txt fallback on WinError 1314 ---


def test_diffusion_last_checkpoint_pointer_fallback_and_resolve(tmp_path: Path) -> None:
    ckpts = tmp_path / "checkpoints"
    ck = ckpts / "016000"
    ck.mkdir(parents=True)

    err = OSError("privilege not held")
    err.winerror = 1314  # type: ignore[attr-defined]
    with mock.patch.object(Path, "symlink_to", side_effect=err):
        mode = diffusion_owner._write_last_checkpoint_pointer(ckpts, "016000")
    assert mode == "pointer_file"
    assert (ckpts / "last_checkpoint.txt").read_text(encoding="utf-8").strip() == "016000"
    assert diffusion_owner.resolve_last_checkpoint(ckpts) == ck.resolve()


# --- P0-4: Typed Win32 HWND visibility check fails closed ---


def test_preview_native_scene_win32_hwnd_fail_closed() -> None:
    import ctypes
    from ctypes import wintypes

    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import preview_native_scene as pns

    class _Fn:
        def __init__(self, impl):
            self._impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._impl(*args)

    def _u32(valid: bool, visible: bool, rect_ok: bool, size: tuple[int, int] = (640, 480)):
        def _is_win(_h):
            return 1 if valid else 0

        def _is_vis(_h):
            return 1 if visible else 0

        def _get_rect(_h, ptr):
            if not rect_ok:
                return 0
            ptr._obj.left = 0
            ptr._obj.top = 0
            ptr._obj.right = size[0]
            ptr._obj.bottom = size[1]
            return 1

        return SimpleNamespace(
            IsWindow=_Fn(_is_win),
            IsWindowVisible=_Fn(_is_vis),
            GetWindowRect=_Fn(_get_rect),
        )

    good = pns._verify_win32_window_visible(0x12345, user32=_u32(True, True, True))
    assert good["hwnd"] == 0x12345 and good["right"] == 640
    with pytest.raises(ValueError, match="positive"):
        pns._verify_win32_window_visible(0, user32=_u32(True, True, True))
    with pytest.raises(ValueError, match="Invalid"):
        pns._verify_win32_window_visible(99, user32=_u32(False, True, True))
    with pytest.raises(ValueError, match="not visible"):
        pns._verify_win32_window_visible(99, user32=_u32(True, False, True))
    with pytest.raises(ValueError, match="empty"):
        pns._verify_win32_window_visible(99, user32=_u32(True, True, True, size=(0, 0)))
    # Verify exact typed ctypes bindings were applied
    u = _u32(True, True, True)
    pns._verify_win32_window_visible(7, user32=u)
    assert u.IsWindow.argtypes == [wintypes.HWND]
    assert u.IsWindowVisible.restype is wintypes.BOOL
    assert u.GetWindowRect.argtypes == [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]


# --- P0-5: build_safe_subprocess_env preserves Windows keys & check_env returns None backend ---


def test_build_safe_subprocess_env_preserves_windows_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setenv("SystemRoot", "C:\\Windows")
    monkeypatch.setenv("COMSPEC", "C:\\Windows\\System32\\cmd.exe")
    monkeypatch.setenv("PATH", "C:\\Windows\\System32")
    env = build_safe_subprocess_env({"CUDA_VISIBLE_DEVICES": ""})
    assert env["SystemRoot"] == "C:\\Windows"
    assert env["COMSPEC"] == "C:\\Windows\\System32\\cmd.exe"
    assert env["CUDA_VISIBLE_DEVICES"] == ""


# --- P0-6: Producer-pinned portable bundle tamper detection ---


def test_prepare_portable_dual_assets_verify_bundle_detects_tamper(tmp_path: Path) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import prepare_portable_dual_assets as ppda

    bundle = tmp_path / "portable"
    (bundle / "camera_equipped").mkdir(parents=True)
    (bundle / "source_physx_native_hulls_GEOMETRY_ONLY.usd").write_bytes(b"phys")
    (bundle / "camera_equipped/robotstudio_camera.usda").write_bytes(b"an")
    (bundle / "camera_equipped/portable_manifest.json").write_text('{"tampered":true}', encoding="utf-8")

    with pytest.raises(ValueError, match="producer-pinned"):
        ppda.verify_portable_bundle(bundle)

    # Mocked opt-in --bootstrap-hf must run verify_portable_bundle and reject tampered downloads.
    boot_dst = tmp_path / "boot_tampered"

    def _fake_download(repo_id: str, revision: str | None, local_dir: str) -> None:
        assert repo_id == "rynem8/so101-test-assets"
        assert revision == "deadbeef"
        p = Path(local_dir)
        (p / "camera_equipped").mkdir(parents=True, exist_ok=True)
        (p / "source_physx_native_hulls_GEOMETRY_ONLY.usd").write_bytes(b"phys")
        (p / "camera_equipped/robotstudio_camera.usda").write_bytes(b"an")
        (p / "camera_equipped/portable_manifest.json").write_text('{"bad":true}', encoding="utf-8")

    with pytest.raises(ValueError, match="producer-pinned"):
        ppda.bootstrap_hf_bundle(
            "rynem8/so101-test-assets",
            boot_dst,
            revision="deadbeef",
            download_fn=_fake_download,
        )


def test_canonical_lf_portable_manifest_and_crlf_rejection(tmp_path: Path) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import prepare_portable_dual_assets as ppda
    from bimanual_so101.core import dual_assets as da

    ma = tmp_path / "camera_equipped/portable_manifest.json"
    ma.parent.mkdir(parents=True)
    digest = da.write_canonical_portable_manifest(ma)
    raw = ma.read_bytes()
    assert b"\r\n" not in raw
    assert digest == da.PINNED_PORTABLE_MANIFEST_SHA256 == ppda.PINNED_PORTABLE_MANIFEST_SHA256

    # CRLF-corrupted copy has identical JSON semantics but MUST be rejected by producer-pinned SHA!
    (tmp_path / "source_physx_native_hulls_GEOMETRY_ONLY.usd").write_bytes(b"phys")
    (tmp_path / "camera_equipped/robotstudio_camera.usda").write_bytes(b"an")
    ma.write_bytes(raw.replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="producer-pinned"):
        ppda.verify_portable_bundle(tmp_path)


def test_handled_box_source_bundle_accepts_sanitized_manifest_and_rejects_drift(tmp_path: Path) -> None:
    from bimanual_so101.factory.handled_box.bundle import MANIFEST_SANITIZED, PINS_SANITIZED, SourceBundle

    # Confirm sanitized hashes match pinned box manifest digest in prepare_portable_dual_assets
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import prepare_portable_dual_assets as ppda

    mp = tmp_path / "manifest.json"
    mp.write_bytes((json.dumps(MANIFEST_SANITIZED, indent=2) + "\n").encode("utf-8"))
    assert hashlib.sha256(mp.read_bytes()).hexdigest() == ppda.PINNED_BOX_MANIFEST_SHA256
    assert set(PINS_SANITIZED) == set(MANIFEST_SANITIZED["files"])
    # Missing files under sanitized manifest must still fail closed!
    with pytest.raises(RuntimeError, match="source bundle file drift"):
        SourceBundle.load(tmp_path)


def test_sedebug_privilege_scoped_and_dropped_in_finally() -> None:
    calls: list[bool] = []

    def _fake_set(enable: bool) -> bool:
        calls.append(enable)
        return True

    with mock.patch.object(gpu_guard, "_set_sedebug_privilege", side_effect=_fake_set):
        with pytest.raises(RuntimeError, match="boom"):
            with gpu_guard._scoped_sedebug_privilege() as enabled:
                assert enabled is True
                raise RuntimeError("boom")
    assert calls == [True, False]


def test_hf_bootstrap_retries_sequentially_without_xet(tmp_path: Path) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import prepare_portable_dual_assets as ppda

    attempts: list[dict[str, object]] = []
    fake_constants = SimpleNamespace(HF_HUB_DISABLE_XET=False)

    def _fake_snapshot_download(**kwargs):
        attempts.append(
            {
                "max_workers": kwargs.get("max_workers"),
                "xet_env": os.environ.get("HF_HUB_DISABLE_XET"),
                "xet_const": fake_constants.HF_HUB_DISABLE_XET,
            }
        )
        if len(attempts) == 1:
            raise OSError("HTTPX2/Xet transient error")
        p = Path(kwargs["local_dir"]) / "portable_dual_assets"
        p.mkdir(parents=True, exist_ok=True)
        (p / "ok.txt").write_text("ok", encoding="utf-8")

    fake_hub = SimpleNamespace(snapshot_download=_fake_snapshot_download, constants=fake_constants)
    os.environ.pop("HF_HUB_DISABLE_XET", None)
    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub, "huggingface_hub.constants": fake_constants}):
        ppda._download_hf_subdir("rynem8/so101-test", "deadbeef", "portable_dual_assets", tmp_path / "dst")
    assert len(attempts) == 2
    assert attempts[1] == {"max_workers": 1, "xet_env": "1", "xet_const": True}
    assert "HF_HUB_DISABLE_XET" not in os.environ
    assert fake_constants.HF_HUB_DISABLE_XET is False
    assert (tmp_path / "dst/ok.txt").read_text(encoding="utf-8") == "ok"


def test_train_cosmos_warm_start_ema_tail_plan_and_validation(tmp_path: Path) -> None:
    warm = tmp_path / "064000" / "pretrained_model_ema"
    warm.mkdir(parents=True)
    # Missing adapter files must fail closed
    p_bad = subprocess.run(
        [
            sys.executable, "-B", str(SCRIPTS_DIR / "train_cosmos.py"),
            "--dataset", str(tmp_path), "--hub-cache", str(tmp_path),
            "--warm-start-ema", str(warm), "--tail-updates", "4000",
            "--out", str(tmp_path / "tail_out"), "--mode", "plan",
        ],
        cwd=str(REPO_ROOT), env=_cpu_env(), capture_output=True, text=True, timeout=20, check=False,
    )
    assert p_bad.returncode != 0

    (warm / "adapter_model.safetensors").write_bytes(b"stub_weights")
    (warm / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    p_ok = subprocess.run(
        [
            sys.executable, "-B", str(SCRIPTS_DIR / "train_cosmos.py"),
            "--dataset", str(tmp_path), "--hub-cache", str(tmp_path),
            "--warm-start-ema", str(warm), "--tail-updates", "4000",
            "--out", str(tmp_path / "tail_out"), "--mode", "plan",
        ],
        cwd=str(REPO_ROOT), env=_cpu_env(), capture_output=True, text=True, timeout=20, check=False,
    )
    assert p_ok.returncode == 0, p_ok.stderr + p_ok.stdout
    plan = json.loads(p_ok.stdout)
    assert plan["mode"] == "warm_start_tail_continuation"
    assert plan["tail_applied_updates"] == 4000 and plan["tail_micro_steps"] == 8000
    assert plan["peak_lr"] == 5e-5 and plan["decay_lr"] == 2.5e-6
    assert plan["num_warmup_steps"] == 200 and plan["num_decay_steps"] == 8000
    assert any(a == f"--policy.path={warm.resolve()}" for a in plan["native_argv"])
    assert not any(a.startswith("--peft.adapter_path=") for a in plan["native_argv"])
    assert set(plan["worker_patches_active"]) == {
        "drop_n_last_frames=65",
        "idle_processor.min_streak=18",
        "runtime_prompt_override_5ee9de4a",
    }


def test_snapshot_windows_ppid_map_sets_64bit_ctypes_signatures() -> None:
    import ctypes
    from ctypes import wintypes

    class _Fn:
        def __init__(self, impl):
            self.impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self.impl(*args)

    calls = {"first": 0}

    def _first(snap, entry_ref):
        entry = entry_ref._obj
        entry.th32ProcessID = 1234
        entry.th32ParentProcessID = 567
        calls["first"] += 1
        return 1

    fake_k32 = SimpleNamespace(
        CreateToolhelp32Snapshot=_Fn(lambda _flags, _pid: 42),
        Process32FirstW=_Fn(_first),
        Process32NextW=_Fn(lambda _snap, _ref: 0),
        CloseHandle=_Fn(lambda _h: 1),
    )
    fake_windll = SimpleNamespace(kernel32=fake_k32)
    with mock.patch.object(gpu_guard.os, "name", "nt"), mock.patch.object(ctypes, "windll", fake_windll, create=True):
        ppid_map = gpu_guard._snapshot_windows_ppid_map()
    assert ppid_map == {1234: 567}
    assert fake_k32.CreateToolhelp32Snapshot.argtypes == [wintypes.DWORD, wintypes.DWORD]
    assert fake_k32.CreateToolhelp32Snapshot.restype is wintypes.HANDLE
    assert fake_k32.Process32FirstW.restype is wintypes.BOOL
    assert fake_k32.Process32NextW.restype is wintypes.BOOL
    assert fake_k32.CloseHandle.argtypes == [wintypes.HANDLE]
    assert fake_k32.CloseHandle.restype is wintypes.BOOL


def test_eval_closed_loop_resolve_checkpoint_dir_latest_ema(tmp_path: Path) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import eval_closed_loop as ecl

    run_dir = tmp_path / "act_run"
    c1 = run_dir / "checkpoints" / "d960_u10" / "pretrained_model_ema"
    c2 = run_dir / "checkpoints" / "d4800_u50" / "pretrained_model_ema"
    c1.mkdir(parents=True)
    c2.mkdir(parents=True)
    (c1 / "model.safetensors").write_bytes(b"a")
    (c2 / "model.safetensors").write_bytes(b"b")

    assert ecl.resolve_checkpoint_dir(c1) == c1
    assert ecl.resolve_checkpoint_dir(run_dir) == c2
    assert ecl.resolve_checkpoint_dir(run_dir / "pretrained_model_ema") == c2
    # Nonexistent without must_exist returns unchanged; must_exist fails closed.
    missing = tmp_path / "does_not_exist"
    assert ecl.resolve_checkpoint_dir(missing, must_exist=False) == missing
    with pytest.raises(SystemExit):
        ecl.resolve_checkpoint_dir(missing, must_exist=True)


# --- P0-7: Guarded laptop_8gb train CLI for ACT & SmolVLA + Diffusion HOLD ---


def test_factory_train_laptop_8gb_act_smolvla_and_diffusion_hold(tmp_path: Path) -> None:
    env = _cpu_env()
    ds = tmp_path / "ds"
    req_rels = (
        "meta/info.json",
        "meta/stats.json",
        "meta/tasks.parquet",
        "meta/episodes/chunk-000/file-000.parquet",
        "data/chunk-000/file-000.parquet",
    )
    manifest: dict[str, str] = {}
    for rel in req_rels:
        fp = ds / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"ok")
        manifest[rel] = hashlib.sha256(b"ok").hexdigest()
    mf = tmp_path / "mf.json"
    mf.write_text(json.dumps(manifest), encoding="utf-8")
    mf_sha = hashlib.sha256(mf.read_bytes()).hexdigest()
    bb = tmp_path / "resnet18.pth"
    bb.write_bytes(b"stub")

    # 1. SmolVLA laptop_8gb bounded probe -> B8x2, 7168 cap, 12/6 RAM, pyav, push_to_hub=false
    p_sv = subprocess.run(
        [
            sys.executable, "-B", str(SCRIPTS_DIR / "factory.py"),
            "train", "--task", "handover", "--model", "smolvla",
            "--profile", "laptop_8gb", "--max-updates", "50", "--video-backend", "pyav",
            "--dataset", str(ds), "--repo-id", "local/so101-test", "--out", str(tmp_path / "sv_out"),
        ],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=False,
    )
    assert p_sv.returncode == 0, p_sv.stderr + p_sv.stdout
    sv_doc = json.loads(p_sv.stdout)
    p_sv_inner = subprocess.run(sv_doc["check"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=True)
    sv_plan = json.loads(p_sv_inner.stdout)
    assert sv_plan["phys_batch"] == 8 and sv_plan["grad_accum"] == 2 and sv_plan["eff_batch"] == 16
    assert sv_plan["steps"] == 50 and sv_plan["bounded_probe"] is True
    assert sv_plan["max_total_vram_mib"] == 7168.0 and sv_plan["max_idle_vram_mib"] == 2048.0
    assert "--policy.push_to_hub=false" in sv_plan["lerobot_train_cmd"]
    assert "--accelerator.gradient_accumulation.steps=2" in sv_plan["lerobot_train_cmd"]
    assert "--accelerator.mixed_precision=bf16" in sv_plan["lerobot_train_cmd"]
    assert "--ema.type=power" in sv_plan["lerobot_train_cmd"]
    assert "--ema.sigma_rel=0.1" in sv_plan["lerobot_train_cmd"]
    assert "--policy.n_action_steps=8" in sv_plan["lerobot_train_cmd"]
    assert "--policy.chunk_size=50" in sv_plan["lerobot_train_cmd"]
    assert "--trackio.enable=false" in sv_plan["lerobot_train_cmd"]
    assert "--dataset.video_backend=pyav" in sv_plan["lerobot_train_cmd"]

    # 2. ACT laptop_8gb bounded probe -> target_draws = 50 * 96 = 4800
    p_act = subprocess.run(
        [
            sys.executable, "-B", str(SCRIPTS_DIR / "factory.py"),
            "train", "--task", "handover", "--model", "act", "--data-profile", "fresh",
            "--profile", "laptop_8gb", "--max-updates", "50", "--video-backend", "pyav",
            "--dataset", str(ds), "--manifest", str(mf), "--manifest-sha", mf_sha,
            "--backbone", str(bb), "--out", str(tmp_path / "act_out"),
        ],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=False,
    )
    assert p_act.returncode == 0, p_act.stderr + p_act.stdout
    act_doc = json.loads(p_act.stdout)
    chk = act_doc["check"]
    assert "--profile" in chk and chk[chk.index("--profile") + 1] == "laptop_8gb"
    assert "--max-updates" in chk and chk[chk.index("--max-updates") + 1] == "50"
    assert chk[chk.index("--max-total-vram-mib") + 1] == "7168"
    p_act_inner = subprocess.run(chk, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=False)
    assert p_act_inner.returncode == 0, p_act_inner.stderr + p_act_inner.stdout
    act_plan = json.loads(p_act_inner.stdout)
    assert act_plan["target_draws"] == 4800
    assert act_plan["max_total_vram_mib"] == 7168.0

    # 3. Diffusion laptop_8gb MUST fail closed with HOLD message
    p_diff = subprocess.run(
        [
            sys.executable, "-B", str(SCRIPTS_DIR / "factory.py"),
            "train", "--task", "handover", "--model", "diffusion", "--data-profile", "fresh",
            "--profile", "laptop_8gb",
            "--dataset", str(ds), "--manifest", str(mf), "--manifest-sha", mf_sha,
            "--backbone", str(bb), "--out", str(tmp_path / "diff_out"),
        ],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=False,
    )
    assert p_diff.returncode != 0
    assert "HOLD" in (p_diff.stderr + p_diff.stdout)


def test_validate_docs_and_cli_passes() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS_DIR / "validate_docs_and_cli.py")],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK=True" in proc.stdout
