"""Pure-CPU tests for native Windows 11 portability, laptop_8gb profile, and --record-videos."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

from bimanual_so101.core.file_lock import (
    acquire_file_lock,
    default_gpu_lock_path,
    is_file_locked,
    release_file_lock,
)
from bimanual_so101.evaluation.studio_record import (
    VIDEO_RECORD_MODES,
    extract_checkpoint_training_recipe,
    should_retain_seed_video,
    write_eval_studio_record,
)
from bimanual_so101.studio import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cpu_env() -> dict[str, str]:
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
    )


def test_cross_platform_file_lock_acquire_contention_release(tmp_path: Path) -> None:
    lp = tmp_path / "test_gpu.lock"
    lp.write_bytes(b"\x00")
    assert default_gpu_lock_path().endswith("so101_gpu_verify.lock")
    assert is_file_locked(lp) is False
    with open(lp, "r+b") as f1:
        acquire_file_lock(f1, blocking=False)
        try:
            assert is_file_locked(lp) is True
            with open(lp, "r+b") as f2:
                with pytest.raises(BlockingIOError):
                    acquire_file_lock(f2, blocking=False)
        finally:
            release_file_lock(f1)
    assert is_file_locked(lp) is False


def test_check_env_windows_kb5074109_driver_advisory() -> None:
    spec = importlib.util.spec_from_file_location("check_env_mod", REPO_ROOT / "scripts/check_env.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.check_windows_driver_kb5074109("582.41")["ok"] is True
    assert mod.check_windows_driver_kb5074109("580.95")["ok"] is False
    assert mod.check_windows_driver_kb5074109("595.97")["ok"] is True
    assert mod.check_windows_driver_kb5074109("595.50")["ok"] is False
    assert mod.check_windows_driver_kb5074109(None)["checked"] is False

    rep = mod.run_check(strict_assets=False)
    assert rep["ok"] is True and "platform" in rep and "is_windows" in rep["platform"]


def test_laptop_8gb_profile_and_factory_cli() -> None:
    prof_path = REPO_ROOT / "configs/data_factory_profiles/laptop_8gb.json"
    assert prof_path.is_file()
    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    assert prof["max_total_vram_mib"] == 7168
    assert prof["num_cert_envs"] == 1 and prof["num_render_envs"] == 1 and prof["cpu_workers"] == 2

    hw = json.loads((REPO_ROOT / "configs/factory/hardware_profiles.json").read_text(encoding="utf-8"))
    assert "laptop_8gb" in hw["profiles"]
    assert hw["profiles"]["laptop_8gb"]["qualification"]["status"] == "unqualified"

    p_plan = subprocess.run(
        [sys.executable, "scripts/plan_factory_profile.py", "--profile", str(prof_path)],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(p_plan.stdout)["status"] == "cpu_profile_plan_only"

    p_gen = subprocess.run(
        [sys.executable, "scripts/factory.py", "generate", "--task", "handover", "--profile", "laptop_8gb", "--out", "/tmp/so101_nonexistent_laptop_out_check"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    gen_plan = json.loads(p_gen.stdout)
    assert "--max-total-vram-mib" in gen_plan["check"]
    idx = gen_plan["check"].index("--max-total-vram-mib")
    assert gen_plan["check"][idx + 1] == "7168"


def test_record_videos_truth_table_and_eval_cli_flags(tmp_path: Path) -> None:
    assert VIDEO_RECORD_MODES == ("none", "failed", "passed", "all")
    assert should_retain_seed_video("none", rw_retreat_passed=True) is False
    assert should_retain_seed_video("none", rw_retreat_passed=False) is False
    assert should_retain_seed_video("all", rw_retreat_passed=True) is True
    assert should_retain_seed_video("all", rw_retreat_passed=False) is True
    assert should_retain_seed_video("passed", rw_retreat_passed=True) is True
    assert should_retain_seed_video("passed", rw_retreat_passed=False) is False
    assert should_retain_seed_video("failed", rw_retreat_passed=True) is False
    assert should_retain_seed_video("failed", rw_retreat_passed=False) is True

    # eval_closed_loop.py --record-videos failed
    p1 = subprocess.run(
        [sys.executable, "scripts/eval_closed_loop.py", "--policy-type", "diffusion", "--split", "dev4", "--record-videos", "failed", "--output-dir", str(tmp_path / "ev_diff"), "--plan-only"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    d1 = json.loads(p1.stdout)
    assert d1["record_videos"] == "failed"
    assert d1["studio_record_path"].endswith("eval_studio_record.json")

    # factory.py evaluate forwards --record-videos failed
    p2 = subprocess.run(
        [
            sys.executable, "scripts/factory.py", "evaluate",
            "--task", "handover", "--model", "diffusion", "--split", "dev4",
            "--checkpoint", str(tmp_path / "ckpt"),
            "--lerobot-python", sys.executable,
            "--record-videos", "failed",
            "--out", str(tmp_path / "ev_fac"),
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    d2 = json.loads(p2.stdout)
    assert d2["record_videos"] == "failed" and "--record-videos" in d2["check"] and "studio" in d2["studio_command"]


def test_eval_studio_record_roundtrip_into_studio_v31(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"type": "smolvla", "chunk_size": 50, "n_action_steps": 8}), encoding="utf-8")
    (ckpt / "train_config.json").write_text(json.dumps({"steps": 32000, "batch_size": 16, "accelerator": {"mixed_precision": "bf16"}}), encoding="utf-8")
    rec = extract_checkpoint_training_recipe(ckpt, policy_type="smolvla")
    assert rec["architecture"] == "smolvla" and rec["optimizer_updates"] == 32000 and rec["precision"] == "bf16"

    eval_out = tmp_path / "eval_out"
    vids_out = eval_out / "videos"
    vids_out.mkdir(parents=True)
    (vids_out / "seed_5102.mp4").write_bytes(b"FAKE_MP4_BYTES")
    per_seed = [
        {"seed": 5000 + i, "randomized": False, "rw_retreat": True, "strict1050": True, "pickup": True, "handover": True, "steps": 600, "reason": ""}
        for i in range(20)
    ] + [
        {"seed": 5100 + i, "randomized": True, "rw_retreat": i != 2, "strict1050": i != 2, "pickup": True, "handover": i != 2, "steps": 700, "reason": "torque_guard" if i == 2 else ""}
        for i in range(20)
    ]
    dest = write_eval_studio_record(
        eval_out,
        policy_type="smolvla",
        split="locked40",
        checkpoint_dir=ckpt,
        per_seed=per_seed,
        record_videos="failed",
        video_paths={5102: "videos/seed_5102.mp4"},
        latency_ms={"mean_ms": 89.89, "p50_ms": 89.10},
        peak_vram_mib=14490.0,
        training_recipe=rec,
    )
    assert dest.is_file()

    srv, state = create_server([eval_out], [vids_out], host="127.0.0.1", port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{state.port}/api/runs", timeout=5) as resp:
            data = json.loads(resp.read())
        assert data["count"] == 1
        run = data["runs"][0]
        assert run["rw_retreat"]["passed"] == 39 and len(run["seeds"]) == 40
        assert run["training_recipe"]["optimizer_updates"] == 32000
        assert any(s["seed"] == 5102 and s.get("video_path") == "videos/seed_5102.mp4" for s in run["seeds"])
        assert any(v["seed"] == 5102 for v in run["videos"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_gitattributes_enforces_byte_exact_lf_for_pinned_assets() -> None:
    import hashlib

    ga = REPO_ROOT / ".gitattributes"
    assert ga.is_file(), ".gitattributes must exist at repo root"
    txt = ga.read_text(encoding="utf-8")
    for ext in ("*.usda text eol=lf", "*.usd text eol=lf", "*.json text eol=lf", "*.py text eol=lf", "*.stl binary", "*.png binary", "*.gif binary", "*.mp4 binary", "*.safetensors binary", "*.parquet binary"):
        assert ext in txt, f".gitattributes missing rule: {ext}"

    manifest = json.loads((REPO_ROOT / "configs/asset_manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["bundled_assets"]:
        fp = REPO_ROOT / entry["path"]
        assert fp.is_file(), f"Missing bundled asset {entry['path']}"
        raw = fp.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], f"SHA mismatch for {entry['path']}"
        if fp.suffix in {".usda", ".usd", ".json", ".yaml", ".yml", ".py", ".md", ".txt", ".toml", ".svg"}:
            assert b"\r\n" not in raw, f"CRLF found in pinned text asset {entry['path']}"


def test_no_unconditional_posix_only_imports_in_src_or_scripts() -> None:
    import ast

    posix_only = {"resource", "fcntl", "pwd", "grp", "termios", "pty", "syslog"}
    offenders: list[str] = []
    for folder in ("src", "scripts"):
        for fp in sorted((REPO_ROOT / folder).rglob("*.py")):
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
            # Only top-level unconditional imports (not inside Try/If/FunctionDef) are forbidden.
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in posix_only:
                            offenders.append(f"{fp.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in posix_only:
                        offenders.append(f"{fp.relative_to(REPO_ROOT)}:{node.lineno}: from {node.module} import ...")
    assert offenders == [], f"Unconditional POSIX-only imports found: {offenders}"


def test_adaptive_ceiling_windows_memory_measurement_helper() -> None:
    import ctypes
    from bimanual_so101.factory.adaptive_ceiling import _read_windows_peak_rss_mib

    class _CallableStub:
        def __init__(self, impl: object) -> None:
            self._impl = impl
            self.argtypes: object = None
            self.restype: object = None

        def __call__(self, *args: object) -> object:
            return self._impl(*args)  # type: ignore[operator]

    def _make_k32(job_peak_bytes: int = 0) -> object:
        def _get_cur() -> int:
            return 42

        def _q_job(_h: object, info_class: int, buf: object, _size: int, _ret: object) -> int:
            assert info_class == 9
            if job_peak_bytes <= 0:
                return 0
            # PeakJobMemoryUsed is the final c_size_t field in _JOBOBJECT_EXTENDED_LIMIT_INFORMATION.
            obj = buf._obj  # type: ignore[attr-defined]
            obj.PeakJobMemoryUsed = job_peak_bytes
            return 1

        class _FakeKernel32:
            GetCurrentProcess = _CallableStub(_get_cur)
            QueryInformationJobObject = _CallableStub(_q_job)

        return _FakeKernel32()

    def _make_ps(ok: bool, peak_ws_bytes: int) -> object:
        def _get_mem(handle: int, buf: object, cb: int) -> int:
            assert handle == 42 and cb == ctypes.sizeof(buf._obj)  # type: ignore[attr-defined]
            if not ok:
                return 0
            buf._obj.PeakWorkingSetSize = peak_ws_bytes  # type: ignore[attr-defined]
            return 1

        class _FakePsapi:
            GetProcessMemoryInfo = _CallableStub(_get_mem)

        return _FakePsapi()

    # Self working set wins when larger than job peak (or job query returns 0).
    mib_self = _read_windows_peak_rss_mib(kernel32=_make_k32(0), psapi=_make_ps(True, 256 * 1024 * 1024))
    assert mib_self == 256.0
    # Job Object peak captures child tree memory when larger than self peak.
    mib_job = _read_windows_peak_rss_mib(
        kernel32=_make_k32(768 * 1024 * 1024), psapi=_make_ps(True, 128 * 1024 * 1024)
    )
    assert mib_job == 768.0
    # Fail closed (never return dummy 0.0) when GetProcessMemoryInfo fails.
    with pytest.raises(RuntimeError, match="GetProcessMemoryInfo"):
        _read_windows_peak_rss_mib(kernel32=_make_k32(0), psapi=_make_ps(False, 0))


def test_gpu_guard_windows_shm_conflicts_and_owned_pid_reap(monkeypatch: pytest.MonkeyPatch) -> None:
    from bimanual_so101.sim import gpu_guard

    # /dev/shm skipped cleanly on Windows.
    monkeypatch.setattr(gpu_guard.os, "name", "nt")
    assert gpu_guard.read_shm_used_mib() == 0.0

    # nvidia-smi CSV parser skips self, parent, and benign desktop processes; flags active compute PIDs.
    csv_out = "\n".join(
        [
            "100, C:\\Windows\\System32\\dwm.exe, 120",
            "200, C:\\Windows\\explorer.exe, 80",
            "300, C:\\env\\python.exe, 1500",
            "400, C:\\env\\lerobot-train.exe, 4096",
            "999, C:\\env\\python.exe, 256",
        ]
    )
    found = gpu_guard._parse_nvidia_smi_compute_apps(csv_out, my_pid=999, parent_pid=111)
    assert [c["pid"] for c in found] == [300, 400]
    assert "1500 MiB" in found[0]["cmd_preview"]

    # taskkill command is strictly scoped to one positive owned PID.
    assert gpu_guard._build_windows_taskkill_cmd(12345) == ["taskkill", "/PID", "12345", "/T", "/F"]
    with pytest.raises(ValueError):
        gpu_guard._build_windows_taskkill_cmd(0)

    # Owned Windows child reaper invokes terminate and falls back to single-PID taskkill only if still alive.
    captured_cmds: list[list[str]] = []

    class _StubChild:
        def __init__(self) -> None:
            self.pid = 7777
            self.alive = True
            self.terminated = False

        def poll(self) -> int | None:
            return None if self.alive else 1

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            if not self.alive:
                return 1
            raise subprocess.TimeoutExpired(cmd="stub", timeout=0.1)

    def _fake_runner(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        stub.alive = False
        return subprocess.CompletedProcess(cmd, 0, "", "")

    stub = _StubChild()
    snaps = iter([{7777: 1, 9001: 1}, {9001: 1}])
    assert gpu_guard._reap_windows_owned_child(
        stub, term_seconds=0.01, kill_seconds=0.05, runner=_fake_runner, ppid_snapshot_fn=lambda: next(snaps)
    ) is True
    assert stub.terminated is True
    assert captured_cmds == [["taskkill", "/PID", "7777", "/T", "/F"]]


def test_laptop_8gb_profile_propagation_across_all_four_cli_ops(tmp_path: Path) -> None:
    env = _cpu_env()
    out_base = tmp_path / "laptop_ops"

    def _arg_val(argv: list[str], flag: str) -> str:
        assert flag in argv, f"{flag} missing from {argv}"
        return argv[argv.index(flag) + 1]

    # 1) view
    p_view = subprocess.run(
        [sys.executable, "scripts/factory.py", "view", "--task", "handover", "--profile", "laptop_8gb", "--out", str(out_base / "v")],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=True,
    )
    dv = json.loads(p_view.stdout)
    assert _arg_val(dv["check"], "--max-total-vram-mib") == "7168"
    assert _arg_val(dv["check"], "--max-idle-vram-mib") == "2048"
    assert _arg_val(dv["check"], "--min-admission-ram-gib") == "12"
    assert _arg_val(dv["check"], "--hard-min-ram-gib") == "6"

    # 2) expert & 3) generate
    for op in ("expert", "generate"):
        p = subprocess.run(
            [sys.executable, "scripts/factory.py", op, "--task", "handover", "--profile", "laptop_8gb", "--out", str(out_base / op)],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=True,
        )
        d = json.loads(p.stdout)
        assert _arg_val(d["check"], "--max-total-vram-mib") == "7168"
        assert _arg_val(d["check"], "--max-idle-vram-mib") == "2048"
        assert _arg_val(d["check"], "--min-admission-ram-gib") == "12"
        assert _arg_val(d["check"], "--hard-min-ram-gib") == "6"
        assert _arg_val(d["check"], "--num-cert-envs") == "1"
        assert _arg_val(d["check"], "--num-render-envs") == "1"
        assert _arg_val(d["check"], "--cpu-workers") == "2"

    # 4) evaluate (diffusion & cosmos) -> N=1 sequential eval + 7168 cap + 12/6 RAM
    p_ev = subprocess.run(
        [
            sys.executable, "scripts/factory.py", "evaluate",
            "--task", "handover", "--model", "diffusion", "--split", "dev4", "--profile", "laptop_8gb",
            "--checkpoint", str(tmp_path / "ckpt"), "--lerobot-python", sys.executable,
            "--out", str(out_base / "ev"),
        ],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=True,
    )
    de = json.loads(p_ev.stdout)
    assert _arg_val(de["check"], "--num-envs") == "1"
    assert _arg_val(de["check"], "--max-total-vram-mib") == "7168"
    assert _arg_val(de["check"], "--max-idle-vram-mib") == "2048"
    assert _arg_val(de["check"], "--min-admission-ram-gib") == "12"
    assert _arg_val(de["check"], "--hard-min-ram-gib") == "6"

    # Actionable missing-asset feedback on view --check without SO101_ASSET_ROOT
    env_no_assets = {k: v for k, v in env.items() if k != "SO101_ASSET_ROOT"}
    p_view_no_asset = subprocess.run(
        [sys.executable, "scripts/factory.py", "view", "--task", "handover", "--profile", "laptop_8gb", "--out", str(out_base / "v_missing"), "--check"],
        cwd=str(REPO_ROOT), env=env_no_assets, capture_output=True, text=True, timeout=20, check=False,
    )
    assert p_view_no_asset.returncode == 4
    assert "SO101_ASSET_ROOT" in p_view_no_asset.stderr
