"""Pure-CPU unit tests for scripts/train_smolvla.py output_dir isolation, resume, and num2words."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_smolvla as tsv  # noqa: E402


def test_requirements_lerobot_pins_num2words() -> None:
    req = (REPO_ROOT / "configs/requirements-lerobot.txt").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in req.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert any(ln == "num2words" or ln.startswith("num2words==") for ln in lines), lines


def test_smolvla_plan_targets_lerobot_run_without_precreating(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    out_dir = tmp_path / "smol_out"
    args = tsv.build_parser().parse_args(
        [
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(out_dir),
            "--lerobot-python",
            sys.executable,
            "--profile",
            "laptop_8gb",
            "--max-updates",
            "50",
            "--video-backend",
            "pyav",
            "--dry-run",
        ]
    )
    plan = tsv.build_smolvla_plan(args)
    expected_lr = (out_dir / "lerobot_run").resolve()
    assert plan["output_dir"] == str(out_dir.resolve())
    assert plan["lerobot_output_dir"] == str(expected_lr)
    assert f"--output_dir={expected_lr}" in plan["lerobot_train_cmd"]
    assert not out_dir.exists()
    assert not expected_lr.exists()


def test_smolvla_execute_creates_owner_dir_only_not_lerobot_run(tmp_path: Path, monkeypatch) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    out_dir = tmp_path / "smol_exec"
    seen: dict[str, object] = {}

    monkeypatch.setattr(tsv, "enforce_live_gpu_guards", lambda **kwargs: None)

    def _fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["log_path"] = kwargs["log_path"]
        seen["owner_dir_exists"] = out_dir.is_dir()
        seen["lerobot_run_exists_before_child"] = (out_dir / "lerobot_run").exists()
        return {"status": "pass", "exit_code": 0}

    monkeypatch.setattr(tsv, "run_owned_gpu_subprocess", _fake_run)
    rc = tsv.main(
        [
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(out_dir),
            "--lerobot-python",
            sys.executable,
            "--max-updates",
            "10",
            "--execute",
            "--explicit-go",
        ]
    )
    assert rc == 0
    assert seen["owner_dir_exists"] is True
    assert seen["lerobot_run_exists_before_child"] is False
    assert seen["log_path"] == out_dir.resolve() / "worker.log"
    rcpt = json.loads((out_dir / "owner_receipt.json").read_text(encoding="utf-8"))
    assert rcpt["status"] == "pass"
    assert rcpt["gpu_touched"] is True
    assert rcpt["lerobot_output_dir"] == str((out_dir / "lerobot_run").resolve())


def test_smolvla_windows_hub_id_resolves_to_local_snapshot_and_preserves_override(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    cached_snap = tmp_path / "hf_cache_smolvla"
    cached_snap.mkdir()
    calls: list[dict[str, object]] = []

    def _fake_snap(**kwargs):
        calls.append(kwargs)
        return str(cached_snap)

    args = tsv.build_parser().parse_args(
        [
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(tmp_path / "out_hub"),
            "--lerobot-python",
            sys.executable,
            "--execute",
        ]
    )
    plan = tsv.build_smolvla_plan(args, os_name="nt", snapshot_download_fn=_fake_snap)
    assert calls == [
        {
            "repo_id": tsv.PINNED_SMOLVLA_BASE_REPO,
            "revision": tsv.PINNED_SMOLVLA_BASE_REVISION,
            "local_files_only": True,
        }
    ]
    assert plan["pretrained_resolved_from_hf_cache"] is True
    assert plan["pretrained_path"] == str(cached_snap.resolve())
    assert f"--policy.path={cached_snap.resolve()}" in plan["lerobot_train_cmd"]
    assert not any("lerobot\\smolvla_base" in tok for tok in plan["lerobot_train_cmd"])

    # Dry-run always reports gpu_touched=False.
    args_dry = tsv.build_parser().parse_args(
        ["--dataset-dir", str(ds_dir), "--output-dir", str(tmp_path / "out_dry"), "--lerobot-python", sys.executable, "--dry-run"]
    )
    assert tsv.build_smolvla_plan(args_dry, os_name="nt", snapshot_download_fn=_fake_snap)["gpu_touched"] is False

    # Explicit local --pretrained-path override skips snapshot_download completely.
    explicit_dir = tmp_path / "explicit_snap"
    explicit_dir.mkdir()
    calls.clear()
    args_exp = tsv.build_parser().parse_args(
        [
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(tmp_path / "out_exp"),
            "--pretrained-path",
            str(explicit_dir),
            "--lerobot-python",
            sys.executable,
            "--execute",
        ]
    )
    plan_exp = tsv.build_smolvla_plan(args_exp, os_name="nt", snapshot_download_fn=_fake_snap)
    assert calls == []
    assert plan_exp["pretrained_resolved_from_hf_cache"] is False
    assert plan_exp["pretrained_path"] == str(explicit_dir.resolve())


def test_factory_train_smolvla_forwards_pretrained_path(tmp_path: Path) -> None:
    import os
    import subprocess

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    snap = tmp_path / "local_smolvla_snap"
    snap.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT / "src"))
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/factory.py"),
            "train",
            "--task",
            "handover",
            "--model",
            "smolvla",
            "--dataset",
            str(ds_dir),
            "--pretrained-path",
            str(snap),
            "--lerobot-python",
            sys.executable,
            "--out",
            str(tmp_path / "f_out"),
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    doc = json.loads(proc.stdout)
    assert "--pretrained-path" in doc["check"]
    assert str(snap) in doc["check"]
    assert "--pretrained-path" in doc["execute"]
    assert str(snap) in doc["execute"]


def test_smolvla_resume_behavior(tmp_path: Path, monkeypatch) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    out_dir = tmp_path / "smol_res"
    monkeypatch.setattr(tsv, "enforce_live_gpu_guards", lambda **kwargs: None)

    # Missing lerobot_run/ MUST fail closed on --resume.
    with pytest.raises(FileNotFoundError, match="lerobot_run"):
        tsv.main(
            [
                "--dataset-dir",
                str(ds_dir),
                "--output-dir",
                str(out_dir),
                "--lerobot-python",
                sys.executable,
                "--resume",
                "--execute",
                "--explicit-go",
            ]
        )

    # Existing lerobot_run/ passes --resume=true and preserves existing contents.
    lr_dir = out_dir / "lerobot_run"
    lr_dir.mkdir(parents=True)
    sentinel = lr_dir / "checkpoint_keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    seen_cmd: list[str] = []

    def _fake_resume_run(cmd, **kwargs):
        seen_cmd.extend(cmd)
        assert kwargs["log_path"] == out_dir.resolve() / "worker_resume.log"
        return {"status": "pass", "exit_code": 0}

    monkeypatch.setattr(tsv, "run_owned_gpu_subprocess", _fake_resume_run)
    rc = tsv.main(
        [
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(out_dir),
            "--lerobot-python",
            sys.executable,
            "--resume",
            "--execute",
            "--explicit-go",
        ]
    )
    assert rc == 0
    assert "--resume=true" in seen_cmd
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert (out_dir / "owner_receipt_resume.json").is_file()
