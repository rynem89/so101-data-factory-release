"""Pure-CPU regression tests for P0-1..P0-4 Windows 11 portability & fail-closed guards."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from bimanual_so101.core.paths import (
    resolve_safe_manifest_path,
    validate_portable_manifest_key,
    validate_portable_manifest_keys,
)
from bimanual_so101.factory import quality_report
from bimanual_so101.sim import gpu_guard

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"
    return env


# --- P0-1: Portable manifest path validation ---


@pytest.mark.parametrize(
    "valid_key",
    [
        "meta/info.json",
        "meta/stats.json",
        "data/chunk-000/file-000.parquet",
        "videos/observation.images.overview/chunk-000/file-000.mp4",
    ],
)
def test_p01_validate_portable_manifest_key_accepts_valid_posix(valid_key: str) -> None:
    rel = validate_portable_manifest_key(valid_key)
    assert rel.as_posix() == valid_key


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "/etc/passwd",
        "//server/share/a.parquet",
        "../escape.parquet",
        "meta/../escape.json",
        "./meta/info.json",
        "meta/./info.json",
        "meta\\info.json",
        "C:meta/info.json",
        "C:/meta/info.json",
        "a\x00b",
        "meta/\ninfo.json",
        "meta//info.json",
        "meta/info.json/",
    ],
)
def test_p01_validate_portable_manifest_key_rejects_unsafe(bad_key: str) -> None:
    with pytest.raises(ValueError):
        validate_portable_manifest_key(bad_key)


def test_p01_resolve_safe_manifest_path_and_symlink_rejection(tmp_path: Path) -> None:
    target = tmp_path / "meta" / "info.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")
    resolved = resolve_safe_manifest_path(tmp_path, "meta/info.json", require_file=True)
    assert resolved == target

    outside = tmp_path.parent / "outside_escape_test.txt"
    outside.write_text("x", encoding="utf-8")
    link = tmp_path / "meta" / "link.json"
    try:
        os.symlink(outside, link)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            outside.unlink(missing_ok=True)
            pytest.skip("Unprivileged Windows symlink creation (WinError 1314)")
        raise
    try:
        with pytest.raises(ValueError, match="Symlink"):
            resolve_safe_manifest_path(tmp_path, "meta/link.json", require_file=True)
    finally:
        link.unlink(missing_ok=True)
        outside.unlink(missing_ok=True)


def test_p01_factory_verified_manifest_accepts_posix_keys(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    for rel in (
        "meta/info.json",
        "meta/stats.json",
        "meta/tasks.parquet",
        "meta/episodes/chunk-000/file-000.parquet",
        "data/chunk-000/file-000.parquet",
    ):
        fp = ds / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"ok")
    manifest = {
        rel: hashlib.sha256((ds / rel).read_bytes()).hexdigest()
        for rel in (
            "meta/info.json",
            "meta/stats.json",
            "meta/tasks.parquet",
            "meta/episodes/chunk-000/file-000.parquet",
            "data/chunk-000/file-000.parquet",
        )
    }
    mf_path = tmp_path / "sha256_manifest.json"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")
    mf_sha = hashlib.sha256(mf_path.read_bytes()).hexdigest()
    bb = tmp_path / "bb.pth"
    bb.write_bytes(b"stub")

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPTS_DIR / "factory.py"),
            "train",
            "--task", "handover",
            "--model", "act",
            "--data-profile", "fresh",
            "--dataset", str(ds),
            "--manifest", str(mf_path),
            "--manifest-sha", mf_sha,
            "--backbone", str(bb),
            "--video-backend", "pyav",
            "--out", str(tmp_path / "out_act"),
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    doc = json.loads(proc.stdout)
    chk = doc["check"]
    assert chk[chk.index("--video-backend") + 1] == "pyav"


# --- P0-2: check_env FFmpeg shared DLL & synthetic 480x480@20 probe ---


def test_p02_check_env_windows_dll_detection_and_synthetic_probe(tmp_path: Path) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import check_env

    # Negative: empty directory lacks FFmpeg Full Shared DLLs.
    empty_dir = tmp_path / "essentials"
    empty_dir.mkdir()
    miss = check_env._detect_windows_ffmpeg_shared_dlls(
        str(empty_dir / "ffmpeg.exe"),
        is_windows=True,
        env_path=str(empty_dir),
    )
    assert miss["checked"] is True
    assert miss["shared_dlls_found"] is False

    # Positive: directory with avcodec/avformat/avutil DLLs passes.
    full_dir = tmp_path / "full_shared"
    full_dir.mkdir()
    for name in ("avcodec-62.dll", "avformat-62.dll", "avutil-60.dll"):
        (full_dir / name).write_bytes(b"dll")
    ok = check_env._detect_windows_ffmpeg_shared_dlls(
        str(full_dir / "ffmpeg.exe"),
        is_windows=True,
        env_path=str(full_dir),
    )
    assert ok["shared_dlls_found"] is True

    # Real synthetic 480x480@20 encode+decode probe when ffmpeg is installed.
    import shutil
    if shutil.which("ffmpeg"):
        vio = check_env._check_ffmpeg_and_video_io()
        assert vio["encode_ok"] is True
        assert vio["decode_ffmpeg_ok"] is True
        assert vio["recommended_video_backend"] in ("torchcodec", "pyav", None)
        if vio["recommended_video_backend"] is None:
            assert "decoder_note" in vio


# --- P0-3: Fail-closed Windows process-tree cleanup & GPU conflict telemetry ---


def test_p03_collect_descendant_pids_excludes_unrelated() -> None:
    ppid_map = {100: 1, 200: 100, 300: 200, 400: 1, 500: 400, 999: 999}
    desc = gpu_guard._collect_descendant_pids(100, ppid_map)
    assert desc == {200, 300}
    assert 400 not in desc and 500 not in desc and 1 not in desc


def test_p03_reap_windows_owned_child_without_job_object_fail_closed() -> None:
    # Case 1: Job Object absent, owned root + descendant exit cleanly; unrelated PID untouched.
    killed_cmds: list[list[str]] = []
    snaps = iter([
        {100: 1, 200: 100, 400: 1},
        {400: 1},  # owned tree gone
    ])
    fake_child = SimpleNamespace(
        pid=100,
        _so101_win_job=None,
        poll=lambda: 0,
        terminate=lambda: None,
        wait=lambda timeout=None: 0,
    )
    ok = gpu_guard._reap_windows_owned_child(
        fake_child,  # type: ignore[arg-type]
        term_seconds=0.1,
        kill_seconds=0.3,
        runner=lambda cmd, **kw: (killed_cmds.append(list(cmd)) or subprocess.CompletedProcess(cmd, 0, "", "")),
        ppid_snapshot_fn=lambda: next(snaps),
    )
    assert ok is True
    targeted = {int(c[c.index("/PID") + 1]) for c in killed_cmds}
    assert targeted == {100, 200}
    assert 400 not in targeted

    # Case 2: Descendant survives past deadline -> MUST fail closed (False)!
    fake_child_surv = SimpleNamespace(
        pid=100,
        _so101_win_job=None,
        poll=lambda: 0,
        terminate=lambda: None,
        wait=lambda timeout=None: 0,
    )
    ok_surv = gpu_guard._reap_windows_owned_child(
        fake_child_surv,  # type: ignore[arg-type]
        term_seconds=0.05,
        kill_seconds=0.08,
        runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
        ppid_snapshot_fn=lambda: {100: 1, 200: 100, 400: 1},
    )
    assert ok_surv is False

    # Case 3: Snapshot unavailable -> MUST fail closed (False)!
    def _boom():
        raise RuntimeError("snapshot unavailable")

    ok_nosnap = gpu_guard._reap_windows_owned_child(
        fake_child_surv,  # type: ignore[arg-type]
        term_seconds=0.05,
        kill_seconds=0.08,
        runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
        ppid_snapshot_fn=_boom,
    )
    assert ok_nosnap is False


def test_p03_windows_gpu_conflict_telemetry_fails_closed() -> None:
    # Unparseable CSV line raises RuntimeError
    with pytest.raises(RuntimeError, match="Unparseable"):
        gpu_guard._parse_nvidia_smi_compute_apps("corrupted_line_no_comma", my_pid=10, parent_pid=1)
    with pytest.raises(RuntimeError, match="Non-integer"):
        gpu_guard._parse_nvidia_smi_compute_apps("abc, python.exe, 100", my_pid=10, parent_pid=1)

    # Non-zero exit raises RuntimeError
    with pytest.raises(RuntimeError, match="exited 9"):
        gpu_guard._query_windows_gpu_conflicts(
            ps_runner=lambda *a, **kw: subprocess.CompletedProcess(a[0], 9, "", "driver error")
        )

    # Timeout raises RuntimeError
    def _timeout(*a, **kw):
        raise subprocess.TimeoutExpired(a[0], 5.0)

    with pytest.raises(RuntimeError, match="TimeoutExpired"):
        gpu_guard._query_windows_gpu_conflicts(ps_runner=_timeout)

    # Missing binary raises RuntimeError
    def _missing(*a, **kw):
        raise FileNotFoundError("nvidia-smi not found")

    with pytest.raises(RuntimeError, match="FileNotFoundError"):
        gpu_guard._query_windows_gpu_conflicts(ps_runner=_missing)

    # Benign desktop apps ignored, real compute process reported
    conflicts = gpu_guard._parse_nvidia_smi_compute_apps(
        "55, C:\\Windows\\System32\\dwm.exe, 120\n777, python.exe, 4096\n",
        my_pid=10,
        parent_pid=1,
    )
    assert len(conflicts) == 1 and conflicts[0]["pid"] == 777
    assert conflicts[0]["used_memory_mib"] == 4096.0

    # enforce_live_gpu_guards blocks when Windows telemetry fails
    with mock.patch.object(gpu_guard.os, "name", "nt"), mock.patch.dict(
        os.environ, {"CUDA_VISIBLE_DEVICES": "0"}
    ):
        with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
            gpu_guard.enforce_live_gpu_guards(
                execute=True,
                explicit_go=True,
                device="cuda:0",
                ps_runner=lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, "", "boom"),
            )

    # WDDM GPU-Engine counter classifier: graphics-only [N/A] allowed, compute/CUDA or missing telemetry blocked.
    sample_counters = (
        "pid_501_luid_0x0_phys_0_eng_0_engtype_3D=1.5\n"
        "pid_501_luid_0x0_phys_0_eng_1_engtype_Copy=0.2\n"
        "pid_602_luid_0x0_phys_0_eng_0_engtype_Compute_0=12.4\n"
        "pid_703_luid_0x0_phys_0_eng_0_engtype_Cuda=0.0\n"
    )
    eng = gpu_guard._parse_windows_gpu_engine_counters(sample_counters)
    assert eng[501] == {"3d": 1.5, "copy": 0.2}
    assert "compute_0" in eng[602] and "cuda" in eng[703]

    na_gfx = {"pid": 501, "process_name": "C:\\Program Files\\App\\WebView2.exe", "used_memory_mib": None}
    na_prot = {"pid": 501, "process_name": "[Insufficient Permissions]", "used_memory_mib": None}
    na_comp = {"pid": 602, "process_name": "python.exe", "used_memory_mib": None}
    na_cuda = {"pid": 703, "process_name": "trainer.exe", "used_memory_mib": None}
    nz_vram = {"pid": 804, "process_name": "python.exe", "used_memory_mib": 2048.0}

    assert gpu_guard._classify_windows_wddm_compute_apps(
        [na_gfx], gpu_engines=eng, process_path_fn=lambda pid: "C:\\Program Files\\App\\WebView2.exe"
    ) == []
    assert gpu_guard._classify_windows_wddm_compute_apps(
        [na_prot], gpu_engines=eng, process_path_fn=lambda pid: None
    ) == []
    assert len(gpu_guard._classify_windows_wddm_compute_apps([na_comp], gpu_engines=eng, process_path_fn=lambda pid: "python.exe")) == 1
    assert len(gpu_guard._classify_windows_wddm_compute_apps([na_cuda], gpu_engines=eng, process_path_fn=lambda pid: "trainer.exe")) == 1
    assert len(gpu_guard._classify_windows_wddm_compute_apps([nz_vram], gpu_engines=eng, process_path_fn=lambda pid: "python.exe")) == 1
    # Fail closed if GPU-Engine counters are unavailable for [N/A] entry
    assert len(gpu_guard._classify_windows_wddm_compute_apps([na_gfx], gpu_engines=None)) == 1


def test_p01_quality_report_uses_fps_mode_and_closes_job_handle() -> None:
    import inspect
    src = inspect.getsource(quality_report.scan_decoded_rgb)
    assert "-fps_mode" in src and "passthrough" in src
    assert "-vsync" not in src
    assert "close_owned_subprocess_resources" in src

    closed: list[int] = []
    fake_proc = SimpleNamespace(_so101_win_job=98765)
    assert gpu_guard.close_owned_subprocess_resources(fake_proc, close_handle_fn=closed.append) is True  # type: ignore[arg-type]
    assert closed == [98765]
    assert fake_proc._so101_win_job is None
    assert gpu_guard.close_owned_subprocess_resources(fake_proc, close_handle_fn=closed.append) is False  # type: ignore[arg-type]


def test_p02_policy_checkpoint_inventories_use_posix_keys(tmp_path: Path) -> None:
    from bimanual_so101.policies import cosmos_recipe, diffusion_owner

    ck = tmp_path / "ckpt"
    fp = ck / "pretrained_model" / "train_config.json"
    fp.parent.mkdir(parents=True)
    fp.write_text("{}", encoding="utf-8")
    inv_diff = diffusion_owner.checkpoint_file_inventory(ck)
    inv_cos = cosmos_recipe.checkpoint_inventory(ck)
    assert "pretrained_model/train_config.json" in inv_diff
    assert "pretrained_model/train_config.json" in inv_cos
    assert all("\\" not in k for k in inv_diff) and all("\\" not in k for k in inv_cos)


def test_p03_adaptive_ceiling_win32_ctypes_typing_and_separation() -> None:
    import ctypes
    from ctypes import wintypes
    from bimanual_so101.factory import adaptive_ceiling as ac

    class _FakeFn:
        def __init__(self, impl):
            self.impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self.impl(*args)

    def _get_cur():
        return 0x123456789ABCDEF

    def _get_mem(handle, ptr, size):
        assert handle == 0x123456789ABCDEF
        ptr._obj.PeakWorkingSetSize = 512 * 1024 * 1024
        return True

    def _q_job(job, cls, ptr, size, retlen):
        assert cls == 9
        ptr._obj.PeakJobMemoryUsed = 1024 * 1024 * 1024
        ptr._obj.PeakProcessMemoryUsed = 768 * 1024 * 1024
        return True

    k32 = SimpleNamespace(GetCurrentProcess=_FakeFn(_get_cur), QueryInformationJobObject=_FakeFn(_q_job))
    ps = SimpleNamespace(GetProcessMemoryInfo=_FakeFn(_get_mem))
    br = ac._read_windows_memory_breakdown(kernel32=k32, psapi=ps)
    assert k32.GetCurrentProcess.restype is wintypes.HANDLE
    assert ps.GetProcessMemoryInfo.restype is wintypes.BOOL
    assert ps.GetProcessMemoryInfo.argtypes[0] is wintypes.HANDLE
    assert ps.GetProcessMemoryInfo.argtypes[2] is wintypes.DWORD
    assert k32.QueryInformationJobObject.restype is wintypes.BOOL
    assert br["peak_working_set_mib"] == 512.0
    assert br["process_peak_commit_mib"] == 768.0
    assert br["job_peak_commit_mib"] == 1024.0
    assert br["effective_peak_mib"] == 1024.0


def test_p04_runner_cosmos_external_owner_windows_shim_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bimanual_so101.core import file_lock, ownership
    from bimanual_so101.evaluation import runner_v4_1 as r

    lock = tmp_path / "owner.lock"
    lock.write_text("", encoding="utf-8")
    monkeypatch.setattr(file_lock, "is_file_locked", lambda _p: True)
    monkeypatch.setattr(ownership.os, "name", "nt")
    monkeypatch.setattr(ownership.os, "getpid", lambda: 300)
    monkeypatch.setattr(ownership.os, "getppid", lambda: 200)
    monkeypatch.setattr(ownership.sys, "prefix", r"C:\repo\.venv-sim")
    monkeypatch.setattr(ownership.sys, "base_prefix", r"C:\py312")
    monkeypatch.setattr(ownership.sys, "executable", r"C:\repo\.venv-sim\Scripts\python.exe")
    monkeypatch.setattr(ownership, "_query_windows_process_creation_time", lambda pid: {100: 1000, 200: 1050, 300: 1100}.get(pid))
    monkeypatch.setattr(
        ownership,
        "_query_windows_process_image",
        lambda pid: {
            200: r"C:\repo\.venv-sim\Scripts\venvlauncher.exe",
            300: r"C:\py312\python.exe",
        }.get(pid),
    )
    monkeypatch.setattr(ownership, "_query_windows_current_in_job", lambda: True)
    snap = {200: 100, 100: 50, 999: 1}
    monkeypatch.setenv("COSMOS_DEV4_OWNER_PID", "100")
    r.require_cosmos_external_owner(lock, ppid_snapshot_fn=lambda: snap)
    monkeypatch.setenv("COSMOS_DEV4_OWNER_PID", "999")
    with pytest.raises(RuntimeError, match="externally owned"):
        r.require_cosmos_external_owner(lock, ppid_snapshot_fn=lambda: snap)


def test_p05_check_env_strict_ok_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import check_env

    # Failing TorchCodec decode must force ok=False even when ffmpeg works
    monkeypatch.setattr(
        check_env,
        "_check_ffmpeg_and_video_io",
        lambda: {
            "encode_ok": True,
            "decode_ffmpeg_ok": True,
            "decode_pyav_ok": True,
            "decode_torchcodec_ok": False,
        },
    )
    assert check_env.run_check()["ok"] is False

    # Failing Windows KB5074109 driver advisory must force ok=False
    monkeypatch.setattr(
        check_env,
        "_check_ffmpeg_and_video_io",
        lambda: {
            "encode_ok": True,
            "decode_ffmpeg_ok": True,
            "decode_pyav_ok": None,
            "decode_torchcodec_ok": None,
        },
    )
    monkeypatch.setattr(check_env.platform, "system", lambda: "Windows")
    monkeypatch.setattr(check_env, "_check_windows_long_paths", lambda: True)
    monkeypatch.setattr(check_env, "_probe_nvidia_driver", lambda: ("570.00", "RTX 4070", 8192))
    assert check_env.run_check()["ok"] is False


@pytest.mark.parametrize(
    "win_bad_key",
    [
        "data/a.txt:fixture",
        "data/a.txt.",
        "data/a.txt ",
        "CON.txt",
        "NUL",
        "dir/lpt1.json",
        "dir/COM9",
        "aux.parquet",
        "PRN/file.bin",
    ],
)
def test_p06_validate_windows_ads_trailing_and_reserved_names(win_bad_key: str) -> None:
    with pytest.raises(ValueError):
        validate_portable_manifest_key(win_bad_key)


def test_p06_reject_case_collision_duplicate_manifest_keys() -> None:
    with pytest.raises(ValueError, match="Case-colliding"):
        validate_portable_manifest_keys(["meta/Info.json", "meta/info.json"])
    assert len(validate_portable_manifest_keys(["meta/info.json", "meta/stats.json"])) == 2


# --- P0-4: Portable bounded timeout in quality_report.scan_decoded_rgb ---


def test_p04_scan_decoded_rgb_portable_decode_and_timeout(tmp_path: Path) -> None:
    import shutil

    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        mp4 = tmp_path / "tiny.mp4"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=20:d=0.2",
                "-frames:v", "4", "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(mp4),
            ],
            check=True,
            timeout=15,
        )
        res = quality_report.scan_decoded_rgb(mp4, 64, 64, 4, 20, timeout_s=15.0)
        assert res["frames"] == 4
        assert res["black_frames"] == 0
        assert res["min_rgb_mean"] > 50.0

    # Hung subprocess is reaped cleanly by Python watchdog timer (no GNU timeout needed).
    with pytest.raises(ValueError, match="timed out"):
        quality_report.scan_decoded_rgb(
            tmp_path / "dummy.mp4",
            16,
            16,
            2,
            20,
            timeout_s=0.25,
            cmd_override=[sys.executable, "-c", "import time; time.sleep(10)"],
        )
