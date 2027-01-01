"""Pure-CPU tests verifying Stage-1 receipt preservation and Stage-2-only retry."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FACTORY_PY = REPO_ROOT / "scripts" / "factory.py"
TWO_STAGE_PY = REPO_ROOT / "scripts" / "run_two_stage_factory.py"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_preserved_stage1_run(base: Path, *, s1_exit: int = 0) -> tuple[Path, Path, str]:
    cert_dir = base / "stage1_cert"
    cert_dir.mkdir(parents=True)
    cert_npz = cert_dir / "cat1_normal_seed985200.npz"
    cert_npz.write_bytes(b"synthetic-npz-placeholder")
    rr = hashlib.sha256(b"synth-s1-req").hexdigest()
    receipt = {
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "stage": "stage1_batched_cert",
        "num_envs": 1,
        "attempted_count": 1,
        "accepted_count": 1,
        "rejected_count": 0,
        "ledger": [{"seed": 985200, "category": "cat1_normal", "accepted": True}],
        "certified_records": [
            {
                "seed": 985200,
                "category": "cat1_normal",
                "cert_npz_path": str(cert_npz),
            }
        ],
        "provenance": {
            "task_id": "cube_handover_v1",
            "run_request_digest": rr,
            "job_spec": {"num_cert_envs": 1, "num_render_envs": 1, "cpu_workers": 2},
        },
    }
    rp = cert_dir / "stage1_cert_receipt.json"
    rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    r_sha = _sha256(rp)

    prov_owner = base / "stage1_owner_provenance.json"
    prov_owner.write_text(
        json.dumps(
            {
                "schema_version": "stage1_owner_provenance_v1",
                "status": "pass",
                "run_request_digest": rr,
                "stages": {
                    "stage1": {
                        "status": "pass" if s1_exit == 0 else "fail",
                        "exit_code": s1_exit,
                        "cleanup_completed": True,
                        "pgid_reaped": True,
                        "post_idle_verified": True,
                    }
                },
                "artifacts": {"stage1_receipt_sha256": r_sha},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    # Simulate a Stage-2 host-RAM abort in the parent owner_receipt.json!
    (base / "owner_receipt.json").write_text(
        json.dumps(
            {
                "schema_version": "two_stage_factory_owner_v1",
                "status": "hold",
                "stage1_preserved": True,
                "run_request_digest": rr,
                "stages": {
                    "stage1": {"status": "pass", "exit_code": s1_exit},
                    "stage2": {"status": "fail", "exit_code": 4, "error": "ram_guard_triggered"},
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return rp, prov_owner, r_sha


def _run_py(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    return subprocess.run([sys.executable, str(script), *args], env=env, capture_output=True, text=True, timeout=30)


def test_stage2_retry_reuses_preserved_stage1_provenance(tmp_path: Path) -> None:
    prev = tmp_path / "prev_full_run"
    rp, prov_owner, r_sha = _make_preserved_stage1_run(prev)
    before_bytes = rp.read_bytes()

    for cmd in (
        ("generate", "--task", "handover", "--resume-stage2", str(prev), "--out", str(tmp_path / "retry1"), "--dry-run"),
        ("export", "--task", "handover", "--format", "lerobot", "--source-run", str(prev), "--out", str(tmp_path / "retry2"), "--dry-run"),
    ):
        p = _run_py(FACTORY_PY, *cmd)
        assert p.returncode == 0, f"{cmd}: {p.stderr}\n{p.stdout}"
        doc = json.loads(p.stdout)
        chk = doc["check"]
        assert "--mode" in chk and "stage2_only" in chk
        assert "--stage1-owner-receipt" in chk
        assert str(prov_owner.resolve()) in chk
        assert "--expected-stage1-receipt-sha256" in chk
        assert r_sha in chk
        assert rp.read_bytes() == before_bytes


def test_stage2_render_only_alias_accepted_by_two_stage_factory(tmp_path: Path) -> None:
    prev = tmp_path / "prev_alias"
    rp, prov_owner, r_sha = _make_preserved_stage1_run(prev)
    p = _run_py(
        TWO_STAGE_PY,
        "--mode",
        "stage2_render_only",
        "--task",
        "cube_handover_v1",
        "--stage1-receipt",
        str(rp),
        "--stage1-owner-receipt",
        str(prov_owner),
        "--expected-stage1-receipt-sha256",
        r_sha,
        "--out-dir",
        str(tmp_path / "alias_out"),
    )
    assert p.returncode == 0, f"{p.stderr}\n{p.stdout}"
    doc = json.loads(p.stdout)
    assert doc["mode"] == "stage2_only"
    assert doc["task_id"] == "cube_handover_v1"


@pytest.mark.parametrize("tamper", ["receipt_sha", "stage1_exit"])
def test_stage2_retry_fails_closed_on_tampered_or_failed_stage1(tmp_path: Path, tamper: str) -> None:
    prev = tmp_path / f"bad_{tamper}"
    rp, _, _ = _make_preserved_stage1_run(prev, s1_exit=(1 if tamper == "stage1_exit" else 0))
    if tamper == "receipt_sha":
        rp.write_text(rp.read_text(encoding="utf-8") + " ", encoding="utf-8")
    p = _run_py(
        FACTORY_PY,
        "generate",
        "--task",
        "handover",
        "--resume-stage2",
        str(prev),
        "--out",
        str(tmp_path / "retry_bad"),
        "--dry-run",
    )
    assert p.returncode != 0
