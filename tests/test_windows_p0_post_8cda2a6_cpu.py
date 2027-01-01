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
