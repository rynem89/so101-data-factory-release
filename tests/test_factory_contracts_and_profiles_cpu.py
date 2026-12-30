"""CPU positive & negative tests for contracts, profiles, strict Stage 1 gate, Stage 2 dispatch, and seed pools."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bimanual_so101.data.batched_factory import run_stage2_batched_render_and_export
from bimanual_so101.data.clean100_manifest import sha256_file
from bimanual_so101.factory import (
    RenderConfig,
    canonical_so101_embodiment,
    check_seed_pool_conflicts,
    get_hardware_profile,
    get_task_spec,
    list_hardware_profiles,
    resolve_render_config,
    validate_factory_combination,
    validate_stage1_cert_gate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_stage1_npz_arrays(steps: int = 190, *, leaky_36d: bool = False) -> dict[str, np.ndarray]:
    """Build an explicitly synthetic cube_handover_v1 NPZ fixture satisfying schema checks (NOT physical evidence)."""
    emb = canonical_so101_embodiment()
    home_12 = np.concatenate([emb.q_home_left_rad, emb.q_home_right_rad]).astype(np.float64)
    q = np.tile(home_12[None, :], (steps, 1))
    qd = np.zeros_like(q)
    act = q.copy()
    # Vary jaw command slightly during mid-trajectory so same-tick 36D leakage is detectable.
    if steps >= 10:
        act[1:min(steps - 1, 50), 5] = np.clip(home_12[5] + 0.05 + 0.002 * np.arange(min(steps - 1, 50) - 1), 0.0, 0.75)
    prev_cmd = act.copy() if leaky_36d else np.vstack([q[:1], act[:-1]])
    s36 = np.concatenate([q, qd, prev_cmd], axis=1)
    ad12 = np.zeros_like(q)
    cube = np.zeros((steps, 13), dtype=np.float64)
    cube[:, 0] = 0.34
    cube[:, 1] = -0.04
    cube[:, 2] = 0.03
    cube[:, 6] = 1.0  # unit XYZW quaternion
    # Sequential dwell segments (>= 59 ticks each @ 20 Hz): lift -> handover -> basket+home retreat.
    if steps >= 180:
        lift_end = 60
        ho_end = 120
        cube[:lift_end, 0] = -0.34
        cube[:lift_end, 2] = 0.08
        cube[lift_end:ho_end, 0] = 0.0
        cube[lift_end:ho_end, 2] = 0.18
        phases_list = ["lift"] * lift_end + ["handover"] * (ho_end - lift_end) + ["placement_home_settled"] * (steps - ho_end)
    else:
        cube[:, 2] = 0.08
        phases_list = ["lift"] * steps
    dist = np.zeros((steps, 5, 7), dtype=np.float32)
    dist[:, :, 6] = 1.0
    return {
        "q_20hz": q.astype(np.float32),
        "qd_20hz": qd.astype(np.float32),
        "cube_20hz_xyzw": cube.astype(np.float32),
        "distractors_20hz_xyzw": dist,
        "distractor_slot_names": np.asarray([f"Distractor_{i}" for i in range(5)]),
        "states_12": q.astype(np.float32),
        "states_36": s36.astype(np.float32),
        "actions_12": act.astype(np.float32),
        "actions_delta_12": ad12.astype(np.float32),
        "reset_held_target_12": q[0].astype(np.float32),
        "applied_targets_12": act.astype(np.float32),
        "requested_actions_12": act.astype(np.float32),
        "control_tick_ids": np.arange(steps, dtype=np.int64),
        "phases": np.asarray(phases_list),
        "timestamps": (np.arange(steps, dtype=np.float64) / 20.0).astype(np.float32),
    }


def _make_valid_stage1_receipt(
    tmp_path: Path,
    *,
    seed: int = 985100,
    steps: int = 190,
    leaky_36d: bool = False,
    robot_usd_sha256: str | None = None,
    arrays_override: dict[str, np.ndarray] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build an explicitly synthetic Stage 1 v2 schema fixture (NOT physical certification evidence)."""
    npz_path = tmp_path / f"cat1_normal_seed{seed}_cert.npz"
    arrays = arrays_override if arrays_override is not None else _make_synthetic_stage1_npz_arrays(steps=steps, leaky_36d=leaky_36d)
    np.savez_compressed(npz_path, **arrays)
    npz_sha = sha256_file(npz_path)
    task = get_task_spec("cube_handover_v1")
    emb = canonical_so101_embodiment()
    min_substeps = steps * 3
    doc: dict[str, Any] = {
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "stage": "stage1_batched_cert",
        "environment_profile": "m16_hybrid_legacy_overhead_v1",
        "motor_profile": "ov_physx_fallback",
        "num_envs": 1,
        "provenance": {
            "task_id": "cube_handover_v1",
            "scene_digest": task.scene_spec.spec_digest(),
            "embodiment_digest": emb.spec_digest(),
            "calibration_id": "so101_new_calib_v1_rad",
            "environment_profile": "m16_hybrid_legacy_overhead_v1",
            "motor_profile": "ov_physx_fallback",
            "profile_id": "canonical_n1",
            "source": "built_in_synthetic_templates",
            "owner": "two_stage_factory_owner_v1",
            "robot_usd_sha256": robot_usd_sha256,
            "control_hz": 20,
            "physics_hz": 60,
        },
        "control_evidence": {
            "control_hz": 20,
            "physics_hz": 60,
            "decimation": 3,
            "strict_effort_limit_nm": 3.35,
            "kp": 17.8,
            "kd": 0.6,
            "computed_minus_applied_tol_nm": 1e-6,
        },
        "attempted_count": 1,
        "accepted_count": 1,
        "rejected_count": 0,
        "certified_records": [
            {
                "category": "cat1_normal",
                "seed": seed,
                "cert_npz_path": npz_path.name,
                "cert_npz_sha256": npz_sha,
                "steps_executed": steps,
                "planned_steps": steps,
            }
        ],
        "ledger": [
            {
                "category": "cat1_normal",
                "seed": seed,
                "accepted": True,
                "strict_passed": True,
                "relaxed_passed": True,
                "strict_failure": None,
                "relaxed_failure": None,
                "guard_failure": None,
                "guard_detail": None,
                "row_guard_outcome": "pass",
                "contact_closure_verified": True,
                "contact_closure_substeps_checked": min_substeps,
                "torque_guard_substeps_checked": min_substeps,
                "max_contact_residual_n": 0.01,
                "max_computed_minus_applied_torque_nm": 0.0,
                "steps_executed": steps,
                "planned_steps": steps,
                "cert_npz_path": npz_path.name,
                "cert_npz_sha256": npz_sha,
                "strict_flags": {
                    "pickup": True,
                    "lift": True,
                    "handover": True,
                    "placement": True,
                },
                "relaxed_flags": {
                    "pickup": True,
                    "lift": True,
                    "handover": True,
                    "basket_settled": True,
                    "retreat_bonus": True,
                },
                "evaluator_summary": {
                    "strict_reset_verified": True,
                    "relaxed_reset_verified": True,
                    "final_contained_in_bin": True,
                    "final_no_pad": True,
                    "terminal_phase": "placement_home_settled",
                    "elapsed_s": float(steps) / 20.0,
                    "max_lift_dwell_s": 3.0,
                    "max_handover_dwell_s": 3.0,
                    "max_placement_dwell_s": 3.0,
                    "max_basket_settle_ticks": 30,
                    "max_retreat_dwell_ticks": 180,
                },
            }
        ],
    }
    rp = tmp_path / "stage1_cert_receipt.json"
    rp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return rp, npz_path, doc


def _make_synthetic_owner_bundle(
    tmp_path: Path,
    rp: Path,
    doc: dict[str, Any],
    usd_path: Path,
) -> Path:
    """Create a synthetic owner-artifact bundle for unit-testing hash binding (NOT physical evidence)."""
    usd_sha = sha256_file(usd_path)
    spec_p = tmp_path / "stage1_worker_spec.json"
    spec_p.write_text(
        json.dumps(
            {
                "environment_profile": doc["environment_profile"],
                "profile_id": doc["provenance"]["profile_id"],
                "robot_usd_path": str(usd_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    res_p = tmp_path / "stage1_worker_result.json"
    res_p.write_text(
        json.dumps(
            {
                "attempted_count": doc["attempted_count"],
                "accepted_count": doc["accepted_count"],
                "rejected_count": doc["rejected_count"],
                "certified_records": doc["certified_records"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    npz_hashes = {f"{r['category']}:seed{r['seed']}": r["cert_npz_sha256"] for r in doc["certified_records"]}
    owner_p = tmp_path / "stage1_owner_provenance.json"
    owner_p.write_text(
        json.dumps(
            {
                "schema_version": "stage1_owner_provenance_v1",
                "status": "pass",
                "robot_usd_path": str(usd_path),
                "robot_usd_sha256": usd_sha,
                "stages": {
                    "stage1": {
                        "status": "pass",
                        "exit_code": 0,
                        "pgid_reaped": True,
                        "cleanup_completed": True,
                        "wall_s": 12.3,
                    }
                },
                "artifacts": {
                    "stage1_receipt_path": str(rp),
                    "stage1_receipt_sha256": sha256_file(rp),
                    "stage1_worker_spec_path": str(spec_p),
                    "stage1_worker_spec_sha256": sha256_file(spec_p),
                    "stage1_worker_result_path": str(res_p),
                    "stage1_worker_result_sha256": sha256_file(res_p),
                    "certified_npz_sha256s": npz_hashes,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return owner_p


def _run_py(script: str, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, script, *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
    )


def test_hardware_profiles_and_render_validation_cpu() -> None:
    profiles = list_hardware_profiles()
    ids = {p.profile_id for p in profiles}
    assert {"cpu_dev_only", "canonical_n1", "canonical_n16_32g", "workstation_24g_candidate", "entry_12g_candidate"} <= ids
    qualified = [p.profile_id for p in profiles if p.qualification.status == "gpu_qualified"]
    assert qualified == ["canonical_n16_32g"]

    n1 = get_hardware_profile("canonical_n1")
    assert n1.qualification.status == "cpu_verified_only"
    assert "no two-stage n=1" in n1.qualification.evidence_summary.lower()

    r_256 = resolve_render_config(n1, renderer_variant="newton_optix", resolution_hw=(256, 256))
    assert not r_256.is_canonical_qualified()
    intr = r_256.scaled_camera_intrinsics()["overview"]["intrinsic_3x3"]
    intr_base = RenderConfig().scaled_camera_intrinsics()["overview"]["intrinsic_3x3"]
    assert abs(intr[0][0] / intr_base[0][0] - (256.0 / 480.0)) < 1e-6

    with pytest.raises(ValueError, match="wrist_optical_shift_m"):
        RenderConfig(wrist_optical_shift_m=float("nan")).validate()
    with pytest.raises(ValueError, match="Duplicate camera_keys"):
        RenderConfig(camera_keys=("overview", "overview")).validate()
    with pytest.raises(ValueError, match="Unknown camera_keys"):
        RenderConfig(camera_keys=("bogus_cam",)).validate()


def test_validate_factory_combination_blocks_overrides_and_blocked_generators() -> None:
    handover = get_task_spec("cube_handover_v1")
    cloth = get_task_spec("cloth_half_fold_v0")
    emb = canonical_so101_embodiment()
    n16 = get_hardware_profile("canonical_n16_32g")
    r_canon = resolve_render_config(n16)

    ok_gate = validate_factory_combination(handover, emb, n16, "ov_physx", r_canon)
    assert ok_gate["status"] == "qualified_for_live_gpu" and ok_gate["live_authorized"] is False

    # Override revokes canonical qualification even on canonical_n16_32g.
    ov_gate = validate_factory_combination(
        handover, emb, n16, "ov_physx", r_canon, scene_overrides={"workspace_mode": "parity_15mm_10deg"}
    )
    assert ov_gate["status"] == "HOLD" and ov_gate["live_gpu_qualified"] is False
    src_gate = validate_factory_combination(handover, emb, n16, "ov_physx", r_canon, source_parquet="local.parquet")
    assert src_gate["status"] == "HOLD" and src_gate["live_gpu_qualified"] is False

    # Blocked external generator hard-blocks even with --allow-unqualified.
    blk = validate_factory_combination(
        handover, emb, n16, "ov_physx", r_canon, generator_id="isaaclab_mimic_adapter", allow_unqualified=True
    )
    assert blk["status"] == "HOLD" and blk["hard_blockers"]

    # Cloth hard-blocks on rigid-only ov_physx even with allow_unqualified=True.
    cloth_blk = validate_factory_combination(cloth, emb, n16, "ov_physx", r_canon, allow_unqualified=True)
    assert cloth_blk["status"] == "HOLD"
    assert any("deformable_surface_cloth" in b for b in cloth_blk["hard_blockers"])
    assert any("blocked" in b.lower() for b in cloth_blk["hard_blockers"])

    # N=1 checklist must not claim inter-env MAE runs at N=1.
    assert "n >= 2" in " ".join(ok_gate["qualification_checklist"]).lower()


def test_seed_pool_conflicts_deny_by_default_across_all_pools() -> None:
    # Fresh generation MUST reject EVERY reserved/eval/dev/recovery/passive/train/holdout pool.
    reserved_samples = {
        "clean100_train": 940000,
        "reserved20_normal": 940120,
        "dev4_nominal_2": 962100,
        "dev4_random_2": 962000,
        "dev8_nominal_4": 961100,
        "dev8_random_4": 961000,
        "dev8_independent_exp1_nominal_4": 986100,
        "dev8_independent_exp1_random_4": 986000,
        "val_nominal_20": 5000,
        "val_random_20": 5100,
        "val_random_unused_30": 5120,
        "val_nominal_jitter_20": 5020,
        "train_curriculum_legacy": 1000,
        "final_unseen_holdout_nominal_100": 9000,
        "final_unseen_holdout_random_100": 9100,
        "shared_passive_fresh8_nominal_4": 996500,
        "shared_passive_fresh8_random_4": 996600,
        "future_dagger_precommit_24": 998300,
    }
    for pool_name, seed in reserved_samples.items():
        res = check_seed_pool_conflicts([seed], purpose="fresh_generation")
        assert not res["ok"], f"Expected fresh_generation conflict for {pool_name} seed={seed}"
        assert res["conflicts"][0]["pool"] == pool_name

    # Scoped purposes admit ONLY their declared pool, never holdout/locked40.
    assert check_seed_pool_conflicts([998300, 998301], purpose="recovery_precommit_dev")["ok"] is True
    assert check_seed_pool_conflicts([998300], purpose="clean100_repro")["ok"] is False
    assert check_seed_pool_conflicts([940000], purpose="clean100_repro")["ok"] is True
    with pytest.raises(ValueError, match="NOT permitted"):
        check_seed_pool_conflicts([5000], purpose="clean100_repro", allowed_pools=["val_nominal_20"])
    assert check_seed_pool_conflicts([985100, 985101], purpose="fresh_generation")["ok"] is True
    with pytest.raises(ValueError, match="strict non-negative ints"):
        check_seed_pool_conflicts([True])  # type: ignore[list-item]
    # Regression: smuggling allowed_pools outside purpose scope MUST raise ValueError.
    with pytest.raises(ValueError, match="NOT permitted"):
        check_seed_pool_conflicts([962100], purpose="fresh_generation", allowed_pools=["dev4_nominal_2"])


def test_stage1_cert_gate_positive_and_exhaustive_negative_probes(tmp_path: Path) -> None:
    # Synthetic schema-valid receipt WITHOUT real USD + owner provenance is HOLD (never physical cert!).
    rp, npz_path, good_doc = _make_valid_stage1_receipt(tmp_path)
    out = validate_stage1_cert_gate(rp)
    assert out["ok"] is True
    assert out["schema_and_artifact_checks_passed"] is True
    assert out["physical_certification_proven"] is False
    assert out["ready_for_stage2_render"] is False
    assert out["gate_status"] == "HOLD_SCHEMA_ONLY_UNPROVEN_PHYSICAL"
    assert out["certified_count"] == 1

    # Negative probes matrix
    cases: list[tuple[str, Any]] = [
        ("absent_ledger", lambda d: d.pop("ledger")),
        ("empty_ledger", lambda d: d.__setitem__("ledger", [])),
        ("nondict_ledger", lambda d: d.__setitem__("ledger", ["bad"])),
        ("string_false_accepted", lambda d: d["ledger"][0].__setitem__("accepted", "false")),
        ("int_one_strict", lambda d: d["ledger"][0].__setitem__("strict_passed", 1)),
        ("missing_guard_failure", lambda d: d["ledger"][0].pop("guard_failure")),
        ("nonnull_guard_failure", lambda d: d["ledger"][0].__setitem__("guard_failure", "torque_limit")),
        ("nonnull_strict_failure", lambda d: d["ledger"][0].__setitem__("strict_failure", "slip")),
        ("wrong_npz_sha", lambda d: (d["certified_records"][0].__setitem__("cert_npz_sha256", "ab" * 32), d["ledger"][0].__setitem__("cert_npz_sha256", "ab" * 32))),
        ("unknown_source", lambda d: d["provenance"].__setitem__("source", "mystery_source")),
        ("unknown_profile", lambda d: d["provenance"].__setitem__("profile_id", "fake_gpu_99")),
        ("missing_contact_evidence", lambda d: d["ledger"][0].__setitem__("max_contact_residual_n", None)),
        ("negative_contact_residual", lambda d: d["ledger"][0].__setitem__("max_contact_residual_n", -1.0)),
        ("huge_torque_residual_99999", lambda d: d["ledger"][0].__setitem__("max_computed_minus_applied_torque_nm", 99999.0)),
        ("torque_residual_above_1e6", lambda d: d["ledger"][0].__setitem__("max_computed_minus_applied_torque_nm", 2e-6)),
        ("row_guard_not_pass", lambda d: d["ledger"][0].__setitem__("row_guard_outcome", "fail")),
        ("contact_closure_false", lambda d: d["ledger"][0].__setitem__("contact_closure_verified", False)),
        ("insufficient_cc_substeps", lambda d: d["ledger"][0].__setitem__("contact_closure_substeps_checked", 10)),
        ("insufficient_tg_substeps", lambda d: d["ledger"][0].__setitem__("torque_guard_substeps_checked", 10)),
        ("empty_strict_flags", lambda d: d["ledger"][0].__setitem__("strict_flags", {})),
        ("missing_relaxed_flags", lambda d: d["ledger"][0].pop("relaxed_flags")),
        ("missing_evaluator_summary", lambda d: d["ledger"][0].pop("evaluator_summary")),
        ("wrong_terminal_phase_summary", lambda d: d["ledger"][0]["evaluator_summary"].__setitem__("terminal_phase", "handover")),
        ("wrong_elapsed_s", lambda d: d["ledger"][0]["evaluator_summary"].__setitem__("elapsed_s", 1.0)),
        ("short_lift_dwell", lambda d: d["ledger"][0]["evaluator_summary"].__setitem__("max_lift_dwell_s", 2.0)),
        ("short_retreat_ticks", lambda d: d["ledger"][0]["evaluator_summary"].__setitem__("max_retreat_dwell_ticks", 179)),
        ("bad_calibration_anything", lambda d: d["provenance"].__setitem__("calibration_id", "anything")),
        ("bad_motor_profile", lambda d: (d.__setitem__("motor_profile", "fake_motor"), d["provenance"].__setitem__("motor_profile", "fake_motor"))),
        ("mismatched_motor_profile", lambda d: d["provenance"].__setitem__("motor_profile", "m2_no_dry_friction")),
        ("duplicate_ledger_row", lambda d: (d["ledger"].append(dict(d["ledger"][0])), d.__setitem__("attempted_count", 2))),
        ("duplicate_cert_row", lambda d: (d["certified_records"].append(dict(d["certified_records"][0])), d.__setitem__("accepted_count", 2))),
    ]
    for label, mutate in cases:
        bad = json.loads(json.dumps(good_doc))
        mutate(bad)
        bp = tmp_path / f"bad_{label}.json"
        bp.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises((ValueError, FileNotFoundError)):
            validate_stage1_cert_gate(bp)

    # Non-finite max_contact_residual_n rejected (allow_nan JSON text); finite telemetry value 12.5 allowed as telemetry.
    for nf_val in ("NaN", "Infinity"):
        nf_p = tmp_path / f"nf_{nf_val}.json"
        nf_p.write_text(json.dumps(good_doc).replace("0.01", nf_val, 1), encoding="utf-8")
        with pytest.raises(ValueError, match="max_contact_residual_n"):
            validate_stage1_cert_gate(nf_p)
    tel_doc = json.loads(json.dumps(good_doc))
    tel_doc["ledger"][0]["max_contact_residual_n"] = 12.5
    tel_p = tmp_path / "finite_contact_telemetry.json"
    tel_p.write_text(json.dumps(tel_doc), encoding="utf-8")
    tel_out = validate_stage1_cert_gate(tel_p)
    assert tel_out["schema_and_artifact_checks_passed"] is True
    assert tel_out["ready_for_stage2_render"] is False  # no invented threshold, still HOLD without USD+owner

    # Dummy nonempty NPZ bytes
    dummy_dir = tmp_path / "dummy_case"
    dummy_dir.mkdir()
    dummy_npz = dummy_dir / "dummy.npz"
    dummy_npz.write_bytes(b"NOT_AN_NPZ_ARCHIVE_AT_ALL")
    d_sha = sha256_file(dummy_npz)
    bad_dummy = json.loads(json.dumps(good_doc))
    bad_dummy["certified_records"][0]["cert_npz_path"] = "dummy.npz"
    bad_dummy["certified_records"][0]["cert_npz_sha256"] = d_sha
    bad_dummy["ledger"][0]["cert_npz_path"] = "dummy.npz"
    bad_dummy["ledger"][0]["cert_npz_sha256"] = d_sha
    dp = dummy_dir / "receipt.json"
    dp.write_text(json.dumps(bad_dummy), encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid"):
        validate_stage1_cert_gate(dp)

    # Leaky 36D NPZ rejected
    leak_dir = tmp_path / "leak_case"
    leak_dir.mkdir()
    leak_rp, _, _ = _make_valid_stage1_receipt(leak_dir, leaky_36d=True)
    with pytest.raises(ValueError, match="causal 36D"):
        validate_stage1_cert_gate(leak_rp)

    # Regression: duplicate JSON key in Stage 1 receipt rejected.
    dup_key_p = tmp_path / "dup_key_receipt.json"
    dup_key_p.write_text(
        json.dumps(good_doc).replace('"accepted": true', '"accepted": false, "accepted": true', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        validate_stage1_cert_gate(dup_key_p)

    # CLI certify-gate MUST exit 4 with NO live command on BOTH invalid AND schema-only unproven receipts!
    for check_rp in (dp, rp):
        cli_fail = _run_py("scripts/so101_factory.py", "certify-gate", "--stage1-receipt", str(check_rp), "--json")
        assert cli_fail.returncode == 4
        assert "--execute" not in cli_fail.stdout.lower() and "--explicit-go" not in cli_fail.stdout.lower()
        assert "next_guarded_stage2_command" not in cli_fail.stdout
        assert "run_two_stage_factory.py" not in cli_fail.stdout
    assert npz_path.is_file()


def test_operational_provenance_terminal_physics_and_guards_cpu(tmp_path: Path) -> None:
    # 1. Exact reported negative: 6-step synthetic ledger with 99999 residual & torque diff -> REJECTED.
    six_dir = tmp_path / "six_step_99999"
    six_dir.mkdir()
    six_rp, _, six_doc = _make_valid_stage1_receipt(six_dir, steps=6, robot_usd_sha256="ab" * 32)
    six_doc["provenance"]["calibration_id"] = "anything"
    six_doc["ledger"][0]["max_contact_residual_n"] = 99999.0
    six_doc["ledger"][0]["max_computed_minus_applied_torque_nm"] = 99999.0
    six_rp.write_text(json.dumps(six_doc), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_stage1_cert_gate(six_rp, require_robot_usd_sha=True)

    # 2. Arbitrary nonzero USD SHA "ab"*32 rejected both WITHOUT and WITH actual fake USD file!
    ab_dir = tmp_path / "ab_usd"
    ab_dir.mkdir()
    ab_rp, _, _ = _make_valid_stage1_receipt(ab_dir, steps=190, robot_usd_sha256="ab" * 32)
    with pytest.raises(ValueError, match="unverified hash-shaped"):
        validate_stage1_cert_gate(ab_rp, require_robot_usd_sha=True)
    fake_usd = tmp_path / "noncanonical.usd"
    fake_usd.write_bytes(b"NOT_CANONICAL_ROBOT_USD_BYTES")
    with pytest.raises(ValueError, match="does not match actual USD file bytes"):
        validate_stage1_cert_gate(ab_rp, robot_usd_path=fake_usd, require_robot_usd_sha=True)

    # 3. Non-canonical USD bytes matching receipt SHA STILL rejected unless allow_noncanonical_robot_usd=True.
    nc_dir = tmp_path / "nc_usd"
    nc_dir.mkdir()
    fake_sha = sha256_file(fake_usd)
    nc_rp, _, nc_doc = _make_valid_stage1_receipt(nc_dir, steps=190, robot_usd_sha256=fake_sha)
    nc_owner = _make_synthetic_owner_bundle(nc_dir, nc_rp, nc_doc, fake_usd)
    with pytest.raises(ValueError, match="canonical asset_manifest USD SHA-256"):
        validate_stage1_cert_gate(
            nc_rp,
            robot_usd_path=fake_usd,
            owner_receipt_path=nc_owner,
            require_robot_usd_sha=True,
            require_owner_provenance=True,
        )
    # With explicit opt-in, allowed as NON-CANONICAL UNQUALIFIED ONLY (never claims physical cert!).
    nc_ok = validate_stage1_cert_gate(
        nc_rp,
        robot_usd_path=fake_usd,
        owner_receipt_path=nc_owner,
        require_robot_usd_sha=True,
        require_owner_provenance=True,
        allow_noncanonical_robot_usd=True,
    )
    assert nc_ok["ready_for_stage2_render"] is True
    assert nc_ok["physical_certification_proven"] is False
    assert nc_ok["canonical_robot_usd_verified"] is False
    assert nc_ok["gate_status"] == "PASS_NONCANONICAL_UNQUALIFIED"

    # 4. Tampered owner artifacts rejected.
    for tamper_label, mutate_owner in (
        ("status_hold", lambda o: o.__setitem__("status", "hold")),
        ("pgid_not_reaped", lambda o: o["stages"]["stage1"].__setitem__("pgid_reaped", False)),
        ("bad_s1_sha", lambda o: o["artifacts"].__setitem__("stage1_receipt_sha256", "cd" * 32)),
        ("bad_spec_sha", lambda o: o["artifacts"].__setitem__("stage1_worker_spec_sha256", "cd" * 32)),
        ("bad_res_sha", lambda o: o["artifacts"].__setitem__("stage1_worker_result_sha256", "cd" * 32)),
        ("bad_npz_map", lambda o: o["artifacts"].__setitem__("certified_npz_sha256s", {"cat1_normal:seed985100": "cd" * 32})),
    ):
        orig = json.loads(nc_owner.read_text(encoding="utf-8"))
        mutate_owner(orig)
        tp = nc_dir / f"owner_{tamper_label}.json"
        tp.write_text(json.dumps(orig), encoding="utf-8")
        with pytest.raises(ValueError):
            validate_stage1_cert_gate(
                nc_rp,
                robot_usd_path=fake_usd,
                owner_receipt_path=tp,
                require_robot_usd_sha=True,
                require_owner_provenance=True,
                allow_noncanonical_robot_usd=True,
            )

    # 5. Impossible terminal physics semantics in NPZ -> ALL REJECTED!
    base_arr = _make_synthetic_stage1_npz_arrays(steps=190)

    def _check_bad_npz(label: str, mutator: Any) -> None:
        arrs = {k: v.copy() for k, v in base_arr.items()}
        mutator(arrs)
        d = tmp_path / f"term_{label}"
        d.mkdir()
        p_bad, _, _ = _make_valid_stage1_receipt(d, steps=arrs["q_20hz"].shape[0], arrays_override=arrs)
        with pytest.raises(ValueError):
            validate_stage1_cert_gate(p_bad)

    _check_bad_npz("too_short_120", lambda a: {k: a.__setitem__(k, v[:120]) for k, v in list(a.items()) if v.shape[0] == 190})
    _check_bad_npz("wrong_terminal_phase", lambda a: a.__setitem__("phases", np.asarray(["lift"] * 60 + ["handover"] * 130)))
    _check_bad_npz("never_lifted", lambda a: a["cube_20hz_xyzw"].__setitem__((slice(0, 60), 2), 0.03))
    _check_bad_npz("never_handed_over", lambda a: a["cube_20hz_xyzw"].__setitem__((slice(60, 120), 2), 0.10))
    _check_bad_npz("cube_outside_basket_end", lambda a: a["cube_20hz_xyzw"].__setitem__((-1, 0), 0.0))
    _check_bad_npz("arms_not_retreated_end", lambda a: a["q_20hz"].__setitem__((-1, 0), 0.5) or a["states_12"].__setitem__((-1, 0), 0.5) or a["states_36"].__setitem__((-1, 0), 0.5))


def test_real_stage2_dispatch_enforces_cert_gate_on_cpu(tmp_path: Path) -> None:
    fake_usd = tmp_path / "fake.usd"
    fake_usd.write_bytes(b"placeholder_usd_bytes")
    fake_sha = sha256_file(fake_usd)
    rp, _, good_doc = _make_valid_stage1_receipt(tmp_path, steps=190, robot_usd_sha256=fake_sha)
    owner_p = _make_synthetic_owner_bundle(tmp_path, rp, good_doc, fake_usd)

    bad_doc = json.loads(json.dumps(good_doc))
    bad_doc["ledger"] = []
    bad_rp = tmp_path / "forged_stage1.json"
    bad_rp.write_text(json.dumps(bad_doc), encoding="utf-8")

    # 1. Direct Python Stage 2 runtime call rejects missing receipt, missing USD, missing owner, non-canonical USD, and swap BEFORE torch import.
    with pytest.raises(ValueError, match="stage1_receipt_path"):
        run_stage2_batched_render_and_export(good_doc["certified_records"], tmp_path / "out_s2_norec", seed_ledger=good_doc["ledger"])
    with pytest.raises(ValueError, match="robot_usd_path"):
        run_stage2_batched_render_and_export(
            good_doc["certified_records"], tmp_path / "out_s2_nousd", stage1_receipt_path=rp, owner_receipt_path=owner_p
        )
    with pytest.raises(ValueError, match="owner_receipt_path"):
        run_stage2_batched_render_and_export(
            good_doc["certified_records"], tmp_path / "out_s2_noown", stage1_receipt_path=rp, robot_usd_path=fake_usd
        )
    with pytest.raises(ValueError, match="canonical asset_manifest USD SHA-256"):
        run_stage2_batched_render_and_export(
            good_doc["certified_records"], tmp_path / "out_s2_nc", stage1_receipt_path=rp, robot_usd_path=fake_usd, owner_receipt_path=owner_p
        )
    with pytest.raises(ValueError, match="calibration_id"):
        run_stage2_batched_render_and_export(
            good_doc["certified_records"],
            tmp_path / "out_s2_badcal",
            stage1_receipt_path=rp,
            robot_usd_path=fake_usd,
            owner_receipt_path=owner_p,
            expected_calibration_id="other_calib",
            allow_noncanonical_robot_usd=True,
        )
    with pytest.raises(ValueError, match="ledger"):
        run_stage2_batched_render_and_export(
            good_doc["certified_records"],
            tmp_path / "out_s2_b",
            stage1_receipt_path=bad_rp,
            robot_usd_path=fake_usd,
            owner_receipt_path=owner_p,
            allow_noncanonical_robot_usd=True,
        )
    # Swap/forgery of certified_records alongside a valid owner-bound non-canonical receipt -> rejected.
    forged_recs = [dict(good_doc["certified_records"][0], seed=985199)]
    with pytest.raises(ValueError, match="do not match"):
        run_stage2_batched_render_and_export(
            forged_recs,
            tmp_path / "out_s2_mismatched",
            stage1_receipt_path=rp,
            robot_usd_path=fake_usd,
            owner_receipt_path=owner_p,
            allow_noncanonical_robot_usd=True,
        )

    # 2. run_two_stage_factory.py _run_stage_worker("stage2") rejects missing owner_receipt_path & non-canonical USD & forged receipt BEFORE Isaac Lab.
    spec_p = tmp_path / "s2_spec.json"
    res_p = tmp_path / "s2_res.json"
    base_spec = {
        "stage1_receipt": str(rp),
        "out_dir": str(tmp_path / "out_s2_worker"),
        "num_envs": 1,
        "render_warmup_frames": 1,
        "environment_profile": "m16_hybrid_legacy_overhead_v1",
        "device": "cuda:0",
        "max_total_vram_mib": 1000.0,
        "robot_usd_path": str(fake_usd),
    }
    check_code = (
        "import os, pathlib, sys; "
        "sys.path.insert(0, 'scripts'); "
        "import run_two_stage_factory as rtsf; "
        "os.environ['SO101_OWNER_PID'] = str(os.getppid()); "
        f"rtsf._run_stage_worker('stage2', pathlib.Path({str(spec_p)!r}), pathlib.Path({str(res_p)!r}))"
    )
    w_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT / "src"))

    spec_p.write_text(json.dumps(base_spec), encoding="utf-8")
    w_no_own = subprocess.run([sys.executable, "-c", check_code], cwd=str(REPO_ROOT), env=w_env, capture_output=True, text=True, timeout=15.0)
    assert w_no_own.returncode != 0 and "owner_receipt_path" in w_no_own.stderr.lower()

    spec_p.write_text(json.dumps({**base_spec, "owner_receipt_path": str(owner_p)}), encoding="utf-8")
    w_nc = subprocess.run([sys.executable, "-c", check_code], cwd=str(REPO_ROOT), env=w_env, capture_output=True, text=True, timeout=15.0)
    assert w_nc.returncode != 0 and "canonical asset_manifest" in w_nc.stderr.lower()

    spec_p.write_text(
        json.dumps({**base_spec, "stage1_receipt": str(bad_rp), "owner_receipt_path": str(owner_p), "allow_noncanonical_robot_usd": True}),
        encoding="utf-8",
    )
    w_empty_l = subprocess.run([sys.executable, "-c", check_code], cwd=str(REPO_ROOT), env=w_env, capture_output=True, text=True, timeout=15.0)
    assert w_empty_l.returncode != 0 and "ledger" in w_empty_l.stderr.lower()
    assert not res_p.exists()
