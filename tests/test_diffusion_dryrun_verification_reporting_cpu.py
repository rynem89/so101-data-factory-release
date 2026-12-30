"""CPU-only truthful-reporting tests for Diffusion dry-run verification status.

A dry run / plan must never claim exact clean100 verification: verification
only happens on the live path via verify_clean100_dataset_and_backbone().
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_diffusion(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    return subprocess.run(
        [sys.executable, "scripts/train_diffusion.py", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
    )


def test_diffusion_exact_dry_run_absent_dataset_is_unverified_pending(tmp_path: Path) -> None:
    absent_dataset = tmp_path / "datasets" / "clean100" / "lerobot_v3_dataset"
    assert not absent_dataset.exists()
    proc = _run_diffusion(
        "--stage", "tail_32k",
        "--dataset-dir", str(absent_dataset),
        "--dry-run",
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["benchmark_mode"] == "exact_clean100"
    # Intended exact mode is not a verification result.
    assert payload["exact_clean100_verified"] is False
    status = payload["exact_clean100_verification_status"]
    assert "unverified" in status and "pending" in status
    assert payload["non_comparable_to_clean100_benchmark"] is False


def test_diffusion_custom_dry_run_is_unverified_and_noncomparable(tmp_path: Path) -> None:
    absent_dataset = tmp_path / "missing_custom_dataset"
    assert not absent_dataset.exists()
    proc = _run_diffusion(
        "--stage", "tail_32k",
        "--dataset-dir", str(absent_dataset),
        "--custom-ablation",
        "--skip-dataset-sha256",
        "--dry-run",
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["benchmark_mode"] == "custom_ablation"
    assert payload["exact_clean100_verified"] is False
    assert payload["non_comparable_to_clean100_benchmark"] is True
    status = payload["exact_clean100_verification_status"]
    assert "unverified" in status
