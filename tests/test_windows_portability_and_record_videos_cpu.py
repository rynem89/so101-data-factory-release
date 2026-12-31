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
