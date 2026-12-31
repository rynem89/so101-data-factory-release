"""CPU verification for ACT Adaptive 1.792M reference evidence, partial-step ledger math, and RTX 5090 runbook."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bimanual_so101.core import dual_assets as da
from bimanual_so101.factory import build_experiment_ledger_entry, compute_ledger_entry_sha256, validate_ledger_entry
from bimanual_so101.factory.config_loader import check_seed_pool_conflicts

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _no_dup_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _run_py(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(SRC_DIR),
    )
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_act_adaptive_1792k_reference_evidence_integrity() -> None:
    path = REPO_ROOT / "docs" / "reference_evidence" / "act_adaptive_1792k_locked40_verified.json"
    raw = path.read_text(encoding="utf-8")
    doc = json.loads(raw, object_pairs_hook=_no_dup_pairs)

    assert doc["schema_version"] == "so101_act_adaptive_1792k_locked40_verified_v1"
    assert doc["environment_domain"] == "simulation"
    assert doc["status"] == "verified"

    tr = doc["training"]
    assert tr["physical_batch_size"] * tr["grad_accum_steps"] == tr["effective_batch_size"] == 96
    assert tr["optimizer_steps"] == 18667
    assert tr["actual_sample_draws"] == 1792000
    assert 18666 * tr["effective_batch_size"] + tr["partial_final_step_draws"] == tr["actual_sample_draws"]
    assert abs(tr["window_equivalent_epochs"] - (1792000 / 79627)) < 1e-5
    assert tr["zero_negative_losses"] is True

    sel = doc["selection_protocol"]
    assert sel["selection_split"] == "dev8"
    assert sel["locked40_untouched_at_selection"] is True

    ev = doc["evaluation_locked40"]
    assert ev["nominal_seeds"] == list(range(5000, 5020))
    assert ev["random_seeds"] == list(range(5100, 5120))
    assert ev["seeds_exact"] is True
    assert ev["rw_retreat"]["passed"] == 20 == ev["rw_retreat"]["nominal"] + ev["rw_retreat"]["random"]
    assert ev["rw_retreat"]["total"] == 40
    assert ev["rw_basket"]["passed"] == 20
    assert ev["strict1050"]["passed"] == 18 == ev["strict1050"]["nominal"] + ev["strict1050"]["random"]
    assert ev["strict900"]["passed"] == 17 == ev["strict900"]["nominal"] + ev["strict900"]["random"]
    assert sum(ev["rw_failures"].values()) == 20
    assert ev["rw_retreat"]["passed"] + sum(ev["rw_failures"].values()) == 40
    assert sum(ev["strict1050_failures"].values()) == 22
    assert ev["strict1050"]["passed"] + sum(ev["strict1050_failures"].values()) == 40
    assert ev["pgid_reaped"] is True
    assert ev["post_idle_verified"] is True
    assert ev["cleanup_completed"] is True

    prov = doc["provenance_sha256"]
    assert len(prov) == 7
    for key, val in prov.items():
        assert isinstance(val, str) and _HEX64.match(val), f"Bad SHA-256 for {key}: {val!r}"
    assert doc["dataset"]["dataset_manifest_sha256"] == prov["clean100_dataset_manifest_sha256"]
    assert doc["non_claims"]["simulation_only"] is True
    assert doc["non_claims"]["physical_robot_transfer_claimed"] is False
    assert doc["non_claims"]["legacy_act_32k_preserved_as_historical"] is True


def test_ledger_partial_final_step_math() -> None:
    base = build_experiment_ledger_entry(
        experiment_id="act_partial_step_ok",
        task_id="cube_handover_v1",
        workflow_stage="policy_evaluation",
        policy_or_method="act_adaptive_v2_ema",
        hardware_profile_id="canonical_n16_32g",
        execution_domain="gpu_measured",
        qualification_status="gpu_qualified",
        outcome="positive",
        seeds=list(range(5000, 5020)) + list(range(5100, 5120)),
        seed_purpose="eval_cohort",
        dataset_episodes=100,
        eligible_anchors_or_windows=79627,
        physical_batch_size=24,
        grad_accum_steps=4,
        effective_batch_size=96,
        optimizer_steps=18667,
        actual_sample_draws=1792000,
        eval_metrics={"rw_retreat_passed": 20, "rw_retreat_total": 40, "strict1050_passed": 18, "strict900_passed": 17},
    )
    assert validate_ledger_entry(base)["valid"] is True

    for bad_steps, bad_draws in ((18667, 1792033), (18667, 1791936), (0, 1), (50, 999)):
        tampered = dict(base)
        tampered["optimizer_steps"] = bad_steps
        tampered["actual_sample_draws"] = bad_draws
        tampered["actual_epochs_equivalent"] = round(bad_draws / 79627, 6)
        tampered["entry_sha256"] = compute_ledger_entry_sha256(tampered)
        with pytest.raises(ValueError, match="Draw math mismatch"):
            validate_ledger_entry(tampered)


def test_rtx5090_runbook_shas_and_fresh_seeds() -> None:
    rb_text = (REPO_ROOT / "docs" / "RTX5090_QUALIFICATION_RUNBOOK.md").read_text(encoding="utf-8")
    payload = da.build_portable_analytical_manifest_payload()
    portable_manifest_sha = hashlib.sha256((json.dumps(payload, indent=2) + "\n").encode("utf-8")).hexdigest()
    assert portable_manifest_sha == "046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69"

    for expected_sha in (
        da.PHYSICAL_SHA,
        da.ANALYTICAL_SHA,
        da.MANIFEST_SHA,
        da.PORTABLE_ANALYTICAL_SHA,
        da.PORTABLE_CAMERA_SOURCE_SHA,
        da.CANONICAL_PORTABLE_SEMANTIC_DIGEST,
        portable_manifest_sha,
    ):
        assert expected_sha in rb_text, f"Missing SHA in runbook: {expected_sha}"

    assert "ledger export-report" in rb_text
    assert "ledger report" not in rb_text
    seeds = [
        990100,
        990200,
        991200,
        992200,
        993200,
        990300,
        990400,
        990500,
        990600,
        991600,
        992600,
        993600,
        *range(994000, 994032),
    ]
    chk = check_seed_pool_conflicts(seeds, purpose="fresh_generation")
    assert chk["ok"] is True, f"Runbook seed conflict: {chk}"
    assert chk["conflicts"] == []


@pytest.mark.sim_deps
def test_rtx5090_runbook_cpu_plan_only_and_task_bridges(tmp_path: Path) -> None:
    # Priority 1 plan_only
    p1 = _run_py(
        "scripts/run_two_stage_factory.py",
        "--mode",
        "plan_only",
        "--task",
        "cube_handover_v1",
        "--categories",
        "cat1_normal",
        "--count-per-category",
        "1",
        "--seed-base",
        "990100",
        "--quota-tight",
        "--quota-per-category",
        "1",
        "--cpu-workers",
        "1",
        "--num-cert-envs",
        "1",
        "--num-render-envs",
        "1",
        "--wall-s",
        "900",
        "--max-total-vram-mib",
        "16384",
    )
    assert p1.returncode == 0, f"P1 plan_only failed:\n{p1.stdout}\n{p1.stderr}"
    p1_doc = json.loads(p1.stdout)
    assert p1_doc["seed_check"]["ok"] is True
    assert p1_doc["target"]["category_seeds"] == {"cat1_normal": [990100]}

    # Priority 2A 4-category plan_only
    p2a = _run_py(
        "scripts/run_two_stage_factory.py",
        "--mode",
        "plan_only",
        "--task",
        "cube_handover_v1",
        "--categories",
        "cat1_normal",
        "cat2_pickup_corr",
        "cat3_handover_corr",
        "cat4_dual_corr",
        "--count-per-category",
        "1",
        "--seed-base",
        "990200",
        "--quota-tight",
        "--quota-per-category",
        "1",
        "--cpu-workers",
        "1",
        "--num-cert-envs",
        "1",
        "--num-render-envs",
        "1",
        "--wall-s",
        "900",
        "--max-total-vram-mib",
        "16384",
    )
    assert p2a.returncode == 0, f"P2A plan_only failed:\n{p2a.stdout}\n{p2a.stderr}"
    p2a_doc = json.loads(p2a.stdout)
    assert p2a_doc["target"]["category_seeds"] == {
        "cat1_normal": [990200],
        "cat2_pickup_corr": [991200],
        "cat3_handover_corr": [992200],
        "cat4_dual_corr": [993200],
    }

    # Priority 2B / 2C / 2D: init-config -> validate-config --check-native-scene -> plan
    for task, seed, tag in (
        ("cube_stack_v1", "990300", "p2b_stack"),
        ("bimanual_cube_sort_v1", "990400", "p2c_sort"),
        ("cooperative_stack_native_v0", "990500", "p2d_coop"),
    ):
        cfg_p = tmp_path / f"{tag}.yaml"
        plan_dir = tmp_path / f"{tag}_plans"
        r_init = _run_py(
            "scripts/so101_factory.py",
            "init-config",
            "--task",
            task,
            "--profile",
            "canonical_n1",
            "--seed-base",
            seed,
            "--count",
            "1",
            "--allow-unqualified",
            "--out",
            str(cfg_p),
            "--json",
        )
        assert r_init.returncode == 0, f"{tag} init-config failed:\n{r_init.stdout}\n{r_init.stderr}"
        r_val = _run_py(
            "scripts/so101_factory.py",
            "validate-config",
            "--config",
            str(cfg_p),
            "--check-native-scene",
            "--allow-unqualified",
            "--json",
        )
        assert r_val.returncode == 0, f"{tag} validate-config failed:\n{r_val.stdout}\n{r_val.stderr}"
        r_plan = _run_py(
            "scripts/so101_factory.py",
            "plan",
            "--config",
            str(cfg_p),
            "--out-dir",
            str(plan_dir),
            "--allow-unqualified",
            "--json",
        )
        assert r_plan.returncode == 0, f"{tag} plan failed:\n{r_plan.stdout}\n{r_plan.stderr}"
        plan_doc = json.loads(r_plan.stdout)
        assert plan_doc["ok"] is True
        assert plan_doc["planned_count"] == 1
        assert len(plan_doc["saved_bundles"]) == 1

    # Priority 3 gpu-matrix commands
    for prof in ("rtx5090_32g_high_throughput_candidate", "rtx5090_32g_high_fidelity_720_candidate"):
        gm = _run_py("scripts/so101_factory.py", "autotune", "gpu-matrix", "--profile", prof, "--json")
        assert gm.returncode == 0, f"gpu-matrix {prof} failed:\n{gm.stdout}\n{gm.stderr}"


def test_rtx5090_priority1_single_episode_verify_and_all_5_adapters(tmp_path: Path) -> None:
    tests_dir = str(REPO_ROOT / "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_factory_adapters_and_cli_cpu import _make_real_mp4_lerobot_v3

    ds_dir = _make_real_mp4_lerobot_v3(
        tmp_path / "p1_ds",
        num_eps=1,
        ep_len=60,
        img_hw=(64, 64),
        leaky_36d=False,
    )
    ver = _run_py("scripts/verify_dataset.py", "--dataset-dir", str(ds_dir), "--require-causal-36d")
    assert ver.returncode == 0, f"verify_dataset failed:\n{ver.stdout}\n{ver.stderr}"
    assert json.loads(ver.stdout)["ok"] is True

    adapter_cmds = [
        ("act_lerobot_v3", ["--adapter", "act_lerobot_v3", "--dataset-dir", str(ds_dir), "--json"]),
        ("diffusion_lerobot_v3", ["--adapter", "diffusion_lerobot_v3", "--dataset-dir", str(ds_dir), "--json"]),
        (
            "cosmos3_wam_contract",
            [
                "--adapter",
                "cosmos3_wam_contract",
                "--dataset-dir",
                str(ds_dir),
                "--out-dir",
                str(tmp_path / "ad_cosmos3"),
                "--view-size",
                "256x256",
                "--chunk-size",
                "16",
                "--json",
            ],
        ),
        (
            "pi05_rel_cs50_vla",
            [
                "--adapter",
                "pi05_rel_cs50_vla",
                "--dataset-dir",
                str(ds_dir),
                "--out-dir",
                str(tmp_path / "ad_pi05"),
                "--chunk-size",
                "50",
                "--link-mode",
                "copy",
                "--json",
            ],
        ),
        (
            "groot_n17_v21_vla",
            [
                "--adapter",
                "groot_n17_v21_vla",
                "--dataset-dir",
                str(ds_dir),
                "--out-dir",
                str(tmp_path / "ad_groot"),
                "--video-mode",
                "copy",
                "--rel-horizon",
                "40",
                "--json",
            ],
        ),
    ]
    for name, cargs in adapter_cmds:
        proc = _run_py("scripts/so101_factory.py", "export-adapter", *cargs, timeout=60.0)
        assert proc.returncode == 0, f"Adapter {name} failed on 1-episode dataset:\n{proc.stdout}\n{proc.stderr}"
        assert json.loads(proc.stdout)["ok"] is True, f"Adapter {name} ok!=True:\n{proc.stdout}"
