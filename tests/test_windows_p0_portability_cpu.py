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

from bimanual_so101.core.paths import resolve_safe_manifest_path, validate_portable_manifest_key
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
        assert vio["recommended_video_backend"] in ("torchcodec", "pyav")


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
