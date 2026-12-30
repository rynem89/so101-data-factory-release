"""End-to-end CPU integration contract tests for retained hard bimanual tasks.

Covers:
1. CLI pipeline ``validate-config --check-native-scene -> plan -> stage1-bridge`` for all
   2 retained rigid tasks (``multicolor_cube_sort_v1``, ``cooperative_stack_bimanual_v1``), verifying
   ``--allow-unqualified``, ``STAGE1_BRIDGEABLE_TASKS``, ``plan_job_manifest.json``,
   exact SHA pinning, and zero extra USD files under ``assets/``.
2. Fail-closed refusal of ``bimanual_cloth_fold_v1`` on ``stage1-bridge``, rigid
   ``task_scene_builders``, and ``run_two_stage_factory.py``, while allowing its
   CPU-only ``validate-config`` and hover-surrogate ``plan --allow-unqualified``.
3. Stage 1 receipt validator (``validate_stage1_cert_gate``) + fail-closed tamper checks +
   Stage 2 prompt/metadata export bridge (``extract_stage2_task_episode_export_bundle``)
   including synthetic internal causal 36D LeRobot v3 export with one shared same-color job prompt for
   ``multicolor_cube_sort_v1``, dual online replans, and
   fixture/depth/retention metadata.
4. ``run_two_stage_factory.py --mode stage1_only`` refusal of retained experimental tasks without
   ``--allow-unqualified-task``, plus intact preservation of all 6 baseline tasks and
   strict separation between ``bimanual_cube_sort_v1`` and ``multicolor_cube_sort_v1``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.data.batched_factory import (
    _parse_task_required_objects,
    extract_stage2_task_episode_export_bundle,
)
from bimanual_so101.data.clean100_manifest import audit_lerobot_dataset_causality
from bimanual_so101.data.lerobot_v3_exporter import (
    PROJECT1_CAMERA_KEYS,
    StreamingMP4Writer,
    write_unified_lerobot_v3_from_streamed_episodes,
)
from bimanual_so101.factory.contracts import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_PHYSICS_HZ,
    canonical_so101_embodiment,
)
from bimanual_so101.factory.profiles import (
    _TASK_STAGE1_SPECS,
    CANONICAL_CALIBRATION_ID,
    COMPUTED_VS_APPLIED_TOL_NM,
    EXPECTED_KD,
    EXPECTED_KP,
    STAGE1_SUPPORTED_TASKS,
    STRICT_EFFORT_LIMIT_NM,
    validate_stage1_cert_gate,
)
from bimanual_so101.factory.stage_bridge import (
    PLAN_JOB_MANIFEST_FILENAME,
    STAGE1_BRIDGEABLE_TASKS,
)
from bimanual_so101.factory.tasks import TASK_REGISTRY
from bimanual_so101.factory.tasks.cooperative_stack_bimanual import (
    COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
    MeasuredTowerSettleState,
    compute_phase2_tape_sha256,
)
from bimanual_so101.factory.tasks.multicolor_cube_sort import (
    BIN_NOMINAL_XY_USD,
    format_multicolor_sort_prompt,
    same_color_bin_rgb, TARGET_CUBE_COLORS_RGB, DEFAULT_TARGET_CUBES, SAME_COLOR_CONTRACT,
)
from bimanual_so101.sim.scene_bimanual_cloth import validate_bimanual_cloth_stage1_hold
from bimanual_so101.sim.task_scene_builders import build_task_native_scene_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]
FACTORY_CLI = REPO_ROOT / "scripts" / "so101_factory.py"
RUNNER_CLI = REPO_ROOT / "scripts" / "run_two_stage_factory.py"


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )
    return env


def _run_cli(script: Path, args: list[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_causal_arrays(
    q_20: np.ndarray,
    act_12: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct consistent float32 qd_20hz, states_12, states_36 (causal!), actions_delta_12, timestamps."""
    t_steps = int(q_20.shape[0])
    q_f32 = q_20.astype(np.float32)
    act_f32 = act_12.astype(np.float32)
    qd = np.zeros_like(q_f32)
    if t_steps > 1:
        qd[1:] = np.clip((q_f32[1:] - q_f32[:-1]) * 20.0, -0.5, 0.5)
    prev_cmd = np.zeros_like(act_f32)
    prev_cmd[0] = q_f32[0]
    if t_steps > 1:
        prev_cmd[1:] = act_f32[:-1]
    states_36 = np.concatenate([q_f32, qd, prev_cmd], axis=1).astype(np.float32)
    actions_delta = (act_f32 - q_f32).astype(np.float32)
    timestamps = (np.arange(t_steps, dtype=np.float32) / 20.0).astype(np.float32)
    return qd, q_f32.copy(), states_36, actions_delta, timestamps


def _base_stage1_receipt(
    *,
    task_id: str,
    certified_records: list[dict[str, Any]],
    seed_ledger: list[dict[str, Any]],
    extra_prov: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task = TASK_REGISTRY[task_id]
    emb = canonical_so101_embodiment()
    prov: dict[str, Any] = {
        "task_id": task_id,
        "scene_digest": task.scene_spec.spec_digest(),
        "embodiment_digest": emb.spec_digest(),
        "calibration_id": CANONICAL_CALIBRATION_ID,
        "motor_profile": "ov_physx_fallback",
        "physics_backend": "ov_physx",
        "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        "control_hz": M16_CONTROL_HZ,
        "physics_hz": M16_PHYSICS_HZ,
        "profile_id": "canonical_n1",
        "source": "plan_bundle_bridge",
        "owner": "two_stage_factory_owner_v1",
        "plan_bundle_manifest_sha256": hashlib.sha256(f"{task_id}_bundle_manifest".encode()).hexdigest(),
    }
    if extra_prov:
        prov.update(extra_prov)
    return {
        "stage": "stage1_batched_cert",
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "motor_profile": "ov_physx_fallback",
        "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        "num_envs": 1,
        "control_evidence": {
            "control_hz": M16_CONTROL_HZ,
            "physics_hz": M16_PHYSICS_HZ,
            "decimation": M16_DECIMATION,
            "strict_effort_limit_nm": float(STRICT_EFFORT_LIMIT_NM),
            "kp": float(EXPECTED_KP),
            "kd": float(EXPECTED_KD),
            "computed_minus_applied_tol_nm": float(COMPUTED_VS_APPLIED_TOL_NM),
        },
        "provenance": prov,
        "attempted_count": len(seed_ledger),
        "accepted_count": len(certified_records),
        "rejected_count": len(seed_ledger) - len(certified_records),
        "certified_records": certified_records,
        "ledger": seed_ledger,
    }


# ---------------------------------------------------------------------------
# 1. End-to-end validate-config -> plan -> stage1-bridge for both retained rigid tasks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task_id", "seed", "config_rel", "expected_gen_id"),
    [
        (
            "multicolor_cube_sort_v1",
            970100,
            "configs/factory/internal_diagnostics/multicolor_cube_sort_n1_hold.yaml",
            "multicolor_cross_arm_ik_v1",
        ),
        (
            "cooperative_stack_bimanual_v1",
            970400,
            "configs/factory/examples/cooperative_stack_bimanual_n1_hold.yaml",
            "cooperative_bimanual_replan_v1",
        ),
    ],
)
def test_both_retained_rigid_tasks_validate_plan_bridge_pipeline_cpu(
    tmp_path: Path,
    task_id: str,
    seed: int,
    config_rel: str,
    expected_gen_id: str,
) -> None:
    assert task_id in STAGE1_BRIDGEABLE_TASKS
    assert task_id in STAGE1_SUPPORTED_TASKS
    spec = TASK_REGISTRY[task_id]
    assert spec.qualification.status == "unqualified"
    assert spec.qualification.gpu_physics_qualified is False
    assert spec.qualification.gpu_render_qualified is False
    assert spec.default_generator_id == expected_gen_id

    cfg_path = REPO_ROOT / config_rel
    assert cfg_path.is_file()

    # Without --allow-unqualified, inspect must fail-closed with HOLD (exit 4).
    ins_hold = _run_cli(
        FACTORY_CLI,
        ["inspect", "--task", task_id, "--profile", "canonical_n1", "--json"],
    )
    assert ins_hold.returncode == 4, ins_hold.stdout + ins_hold.stderr
    ins_payload = json.loads(ins_hold.stdout)
    assert ins_payload["gate"]["status"] == "HOLD"
    assert ins_payload["gate"]["live_gpu_qualified"] is False

    # Step 1: validate-config --check-native-scene --allow-unqualified
    val_proc = _run_cli(
        FACTORY_CLI,
        ["validate-config", "--config", str(cfg_path), "--check-native-scene", "--allow-unqualified", "--json"],
    )
    assert val_proc.returncode == 0, val_proc.stdout + val_proc.stderr
    val_doc = json.loads(val_proc.stdout)
    assert val_doc["ok"] is True
    assert val_doc["config"]["task_id"] == task_id
    assert val_doc["config"]["seed_base"] == seed
    assert val_doc["native_scene_check"]["checked"] is True
    assert val_doc["native_scene_check"]["ok"] is True
    assert val_doc["gate"]["live_gpu_qualified"] is False

    # Step 2: plan --config ... --out-dir ... --allow-unqualified
    plan_dir = tmp_path / f"{task_id}_plans"
    plan_proc = _run_cli(
        FACTORY_CLI,
        [
            "plan",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(plan_dir),
            "--allow-unqualified",
            "--json",
        ],
    )
    assert plan_proc.returncode == 0, plan_proc.stdout + plan_proc.stderr
    plan_doc = json.loads(plan_proc.stdout)
    assert plan_doc["ok"] is True
    assert plan_doc["task_id"] == task_id
    assert plan_doc["planned_count"] == 1
    assert plan_doc["episodes"][0]["eligible"] is True
    assert plan_doc["gpu_touched"] is False

    manifest_path = plan_dir / PLAN_JOB_MANIFEST_FILENAME
    assert manifest_path.is_file()
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle_sha = str(manifest_doc["bundle_manifest_sha256"])
    assert len(bundle_sha) == 64
    assert len(str(manifest_doc["job_spec_digest"])) == 64
    assert len(manifest_doc["cases"]) == 1

    # Step 3: stage1-bridge with exact pinned --expected-bundle-manifest-sha256
    br_proc = _run_cli(
        FACTORY_CLI,
        [
            "stage1-bridge",
            "--bundle-dir",
            str(plan_dir),
            "--task",
            task_id,
            "--profile",
            "canonical_n1",
            "--expected-bundle-manifest-sha256",
            bundle_sha,
            "--json",
        ],
    )
    assert br_proc.returncode == 0, br_proc.stdout + br_proc.stderr
    br_doc = json.loads(br_proc.stdout)
    assert br_doc["ok"] is True
    assert br_doc["status"] == "BRIDGE_VERIFIED_CPU_ONLY"
    assert br_doc["gpu_touched"] is False
    assert br_doc["task_id"] == task_id
    assert br_doc["bundle_manifest_sha256"] == bundle_sha
    assert br_doc["seeds"] == [seed]
    assert "--allow-unqualified-task" in br_doc["next_guarded_stage1_command"]
    assert bundle_sha in br_doc["next_guarded_stage1_command"]

    # Tampered SHA pinning must fail closed (exit 4).
    bad_sha = ("0" if bundle_sha[0] != "0" else "1") + bundle_sha[1:]
    br_bad = _run_cli(
        FACTORY_CLI,
        [
            "stage1-bridge",
            "--bundle-dir",
            str(plan_dir),
            "--task",
            task_id,
            "--expected-bundle-manifest-sha256",
            bad_sha,
            "--json",
        ],
    )
    assert br_bad.returncode == 4
    assert json.loads(br_bad.stdout)["status"] == "BRIDGE_REFUSED"

    # Zero extra USD files materialized inside assets/
    usd_files = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "assets").rglob("*")
        if p.is_file() and p.suffix in (".usd", ".usda", ".usdc")
    )
    assert usd_files == ["assets/hex_prism.usda"]


# ---------------------------------------------------------------------------
# 2. Fail-closed bimanual_cloth_fold_v1 tests (deformable HOLD, rigid refused)
# ---------------------------------------------------------------------------


def test_bimanual_cloth_fold_v1_fail_closed_and_cpu_preview_only(tmp_path: Path) -> None:
    tid = "bimanual_cloth_fold_v1"
    assert tid not in STAGE1_BRIDGEABLE_TASKS
    assert tid not in STAGE1_SUPPORTED_TASKS
    assert TASK_REGISTRY[tid].qualification.status == "unqualified"

    # Rigid scene builder must fail closed.
    with pytest.raises(ValueError, match="deformable|hard-blocked|bimanual_cloth_fold_v1"):
        build_task_native_scene_cfg(tid, physics_backend="ov_physx")

    # Stage 1 HOLD validator must refuse both live and rigid dispatch.
    with pytest.raises(ValueError, match="HOLD"):
        validate_bimanual_cloth_stage1_hold(physics_backend="ov_physx", raise_on_hold=True)
    hold_rep = validate_bimanual_cloth_stage1_hold(physics_backend="mjwarp_vbd", raise_on_hold=False)
    assert hold_rep["status"] == "HOLD"
    assert hold_rep["stage1_dispatch_allowed"] is False
    assert hold_rep["stage2_dispatch_allowed"] is False
    assert hold_rep["live_authorized"] is False
    assert hold_rep["pinch_feasibility_hold"]["pinch_physically_possible"] is False
    assert hold_rep["ownership_and_license"]["public_release_excluded"] is False

    cfg_path = REPO_ROOT / "configs/factory/examples/bimanual_cloth_fold_n1_hold.yaml"
    assert cfg_path.is_file()

    # CPU-only validate-config --check-native-scene succeeds (deformable blueprint).
    val_proc = _run_cli(
        FACTORY_CLI,
        ["validate-config", "--config", str(cfg_path), "--check-native-scene", "--allow-unqualified", "--json"],
    )
    assert val_proc.returncode == 0, val_proc.stdout + val_proc.stderr
    val_doc = json.loads(val_proc.stdout)
    assert val_doc["ok"] is True
    assert val_doc["native_scene_check"]["checked"] is True
    assert val_doc["native_scene_check"]["ok"] is True
    assert val_doc["native_scene_check"]["builder"] == "build_bimanual_cloth_deformable_scene_blueprint"
    assert val_doc["native_scene_check"]["pinch_physically_possible"] is False
    assert val_doc["native_scene_check"]["public_release_excluded"] is False

    # CPU hover-surrogate plan --allow-unqualified succeeds (preview only, stage1_handoff_supported=False).
    cloth_plan_dir = tmp_path / "cloth_v1_plans"
    plan_proc = _run_cli(
        FACTORY_CLI,
        [
            "plan",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(cloth_plan_dir),
            "--allow-unqualified",
            "--json",
        ],
    )
    assert plan_proc.returncode == 0, plan_proc.stdout + plan_proc.stderr
    plan_doc = json.loads(plan_proc.stdout)
    assert plan_doc["ok"] is True
    assert plan_doc["planned_count"] == 1
    assert plan_doc["episodes"][0]["eligible"] is True
    assert plan_doc["stage1_handoff_supported"] is False
    assert plan_doc["gpu_touched"] is False

    # stage1-bridge MUST refuse the deformable bundle dir!
    br_proc = _run_cli(
        FACTORY_CLI,
        ["stage1-bridge", "--bundle-dir", str(cloth_plan_dir), "--json"],
    )
    assert br_proc.returncode == 4, br_proc.stdout + br_proc.stderr
    br_doc = json.loads(br_proc.stdout)
    assert br_doc["ok"] is False
    assert br_doc["status"] == "BRIDGE_REFUSED"

    # run_two_stage_factory.py MUST refuse bimanual_cloth_fold_v1 outright.
    run_proc = _run_cli(
        RUNNER_CLI,
        ["--mode", "stage1_only", "--task", tid, "--out-dir", str(tmp_path / "cloth_s1")],
    )
    assert run_proc.returncode != 0


# ---------------------------------------------------------------------------
# 3. Stage 1 receipt validator + Stage 2 export bridge (incl. causal 36D LeRobot v3)
# ---------------------------------------------------------------------------


def test_stage1_receipt_validators_and_stage2_export_bridge_both_retained_rigid_tasks_cpu(tmp_path: Path) -> None:
    home_12 = home_pose_q_2x6("folded_home_v1").reshape(12).astype(np.float64)

    # ------------------------------------------------------------------
    # (A) synthetic internal legacy evaluator/causal export fixture; same-color platform assignment shared within job, no live Stage2
    # ------------------------------------------------------------------
    mc_dir = tmp_path / "mc_stage1"
    mc_dir.mkdir()
    mc_objs = _parse_task_required_objects("multicolor_cube_sort_v1")
    assert mc_objs == ("RedCube", "BlueCube", "GreenCube", "Distractor0", "Distractor1", "Distractor2")

    mc_cases = [
        (
            970101,
            {"RedCube": "BinRight", "BlueCube": "BinLeft", "GreenCube": "BinCenter"},
            [{"cube": "RedCube", "direction": "L->R", "handover_tick": 24}],
        ),
        (
            970102,
            {"RedCube": "BinRight", "BlueCube": "BinLeft", "GreenCube": "BinCenter"},
            [{"cube": "BlueCube", "direction": "L->R", "handover_tick": 24}],
        ),
    ]
    mc_cert_recs: list[dict[str, Any]] = []
    mc_ledger: list[dict[str, Any]] = []
    mc_arrays_by_seed: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for seed, c2b, handovers in mc_cases:
        t_steps = 60
        q_20 = np.tile(home_12[None, :], (t_steps, 1))
        act_12 = q_20.copy()
        # Small non-zero motion in middle ticks while keeping t=0 and last 25 ticks at home
        for ti in range(5, 30):
            act_12[ti, 0] = home_12[0] + 0.08 * np.sin((ti - 5) * 0.25)
            q_20[ti, 0] = home_12[0] + 0.075 * np.sin((ti - 5) * 0.25)
        qd, s12, s36, ad12, ts = _make_causal_arrays(q_20, act_12)
        objs = np.zeros((t_steps, len(mc_objs), 13), dtype=np.float32)
        objs[:, :, 6] = 1.0  # unit quaternion xyzw=(0,0,0,1)
        # Distractors stay stationary on table
        dist_xy = [(-0.20, -0.10), (0.00, -0.12), (0.20, -0.10)]
        for di, dname in enumerate(("Distractor0", "Distractor1", "Distractor2")):
            oi = mc_objs.index(dname)
            objs[:, oi, 0] = dist_xy[di][0]
            objs[:, oi, 1] = dist_xy[di][1]
            objs[:, oi, 2] = 0.020
        # Target cubes end settled inside their prompt-assigned bins
        for cname, bname in c2b.items():
            oi = mc_objs.index(cname)
            bx, by = BIN_NOMINAL_XY_USD[bname]
            objs[:, oi, 0] = bx
            objs[:, oi, 1] = by
            objs[:, oi, 2] = 0.026
        phases = np.asarray(
            ["approach"] * 10
            + ["sorting_active"] * 10
            + ["post_handover_sorting"] * 10
            + ["all_cubes_sorted_settled"] * 10
            + ["multicolor_sort_home_settled"] * 20
        )
        npz_p = mc_dir / f"randomized_seed{seed}_cert.npz"
        np.savez(
            npz_p,
            q_20hz=q_20.astype(np.float32),
            qd_20hz=qd,
            objects_20hz_xyzw=objs,
            object_names=np.asarray(mc_objs),
            states_12=s12,
            states_36=s36,
            actions_12=act_12.astype(np.float32),
            actions_delta_12=ad12,
            phases=phases,
            timestamps=ts,
        )
        npz_sha = _sha256_file(npz_p)
        prompt = format_multicolor_sort_prompt(c2b)
        ev_sum = {
            "reset_verified": True,
            "terminal_phase": "multicolor_sort_home_settled",
            "elapsed_s": float(t_steps) / 20.0,
            "max_sorted_dwell_s": 0.55,
            "max_retreat_dwell_s": 1.0,
            "min_wrist_cam_clearance_m": 0.036,
            "camera_clearance_verified": True,
            "prompt": prompt,
            "color_to_bin": dict(c2b),
            "color_match_contract": SAME_COLOR_CONTRACT,
            "bin_colors_rgb": same_color_bin_rgb(c2b),
            "native_shader_color_proof": {k:[list(v)] for k,v in {**{c:TARGET_CUBE_COLORS_RGB[c] for c in DEFAULT_TARGET_CUBES},**same_color_bin_rgb(c2b)}.items()},  # CPU synthetic fixture only
            "bins_xy_usd": {k: list(v) for k, v in BIN_NOMINAL_XY_USD.items()},
            "target_cubes": ["RedCube", "BlueCube", "GreenCube"],
            "distractors": ["Distractor0", "Distractor1", "Distractor2"],
            "left_bilateral_grasp_verified": True,
            "right_bilateral_grasp_verified": True,
            "cross_arm_handover_verified": True,
            "cross_arm_handover_count": len(handovers),
            "verified_handovers": list(handovers),
            "wrong_bin_violations": 0,
            "distractor_contact_violations": 0,
            "collision_violations": 0,
            "distractor_max_disp_mm": 0.2,
            "distractor_max_ang_deg": 0.5,
            "per_cube_final_bin": dict(c2b),
        }
        rec = {
            "category": "randomized",
            "seed": seed,
            "steps_executed": t_steps,
            "planned_steps": t_steps,
            "cert_npz_path": str(npz_p),
            "cert_npz_sha256": npz_sha,
            "prompt": prompt,
            "color_to_bin": dict(c2b),
        }
        mc_flags = {fk: True for fk in _TASK_STAGE1_SPECS["multicolor_cube_sort_v1"]["strict_flags"]}
        row = {
            **rec,
            "accepted": True,
            "strict_passed": True,
            "relaxed_passed": True,
            "strict_failure": None,
            "relaxed_failure": None,
            "guard_failure": None,
            "row_guard_outcome": "pass",
            "max_contact_residual_n": 0.0,
            "max_computed_minus_applied_torque_nm": 0.0,
            "contact_closure_verified": True,
            "contact_closure_substeps_checked": t_steps * M16_DECIMATION,
            "torque_guard_substeps_checked": t_steps * M16_DECIMATION,
            "strict_flags": mc_flags,
            "relaxed_flags": dict(mc_flags),
            "evaluator_summary": ev_sum,
        }
        mc_cert_recs.append(rec)
        mc_ledger.append(row)
        mc_arrays_by_seed[seed] = (s12, s36, act_12.astype(np.float32), ad12)

    mc_receipt_p = mc_dir / "stage1_cert_receipt.json"
    mc_receipt = _base_stage1_receipt(
        task_id="multicolor_cube_sort_v1",
        certified_records=mc_cert_recs,
        seed_ledger=mc_ledger,
        extra_prov={"bins_xy_usd": {k: list(v) for k, v in BIN_NOMINAL_XY_USD.items()}},
    )
    mc_receipt_p.write_text(json.dumps(mc_receipt, indent=2), encoding="utf-8")

    mc_gate = validate_stage1_cert_gate(mc_receipt_p, expected_task_id="multicolor_cube_sort_v1")
    assert mc_gate["ok"] is True
    assert mc_gate["gate_status"] == "HOLD_SCHEMA_ONLY_UNPROVEN_PHYSICAL"
    assert mc_gate["certified_count"] == 2

    # Tampered multicolor prompt must fail closed!
    mc_bad = json.loads(mc_receipt_p.read_text(encoding="utf-8"))
    mc_bad["ledger"][0]["evaluator_summary"]["prompt"] = format_multicolor_sort_prompt(
        {"RedCube": "BinLeft", "BlueCube": "BinCenter", "GreenCube": "BinRight"}
    )
    mc_bad_p = mc_dir / "stage1_cert_receipt_tampered.json"
    mc_bad_p.write_text(json.dumps(mc_bad, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="Tampered prompt|color_to_bin"):
        validate_stage1_cert_gate(mc_bad_p, expected_task_id="multicolor_cube_sort_v1")

    # Synthetic internal metadata/format conversion only; the exposed actual native Stage2 driver is hard HOLD.
    ds_root = tmp_path / "mc_lerobot_v3"
    streamed_eps: list[dict[str, Any]] = []
    rgb_samples: dict[str, list[np.ndarray]] = {cam: [] for cam in PROJECT1_CAMERA_KEYS}
    extracted_prompts: list[str] = []
    for ep_i, (rec, row) in enumerate(zip(mc_cert_recs, mc_ledger, strict=True)):
        bundle = extract_stage2_task_episode_export_bundle(
            "multicolor_cube_sort_v1",
            rec,
            row,
            receipt_dir=mc_dir,
            scene_provenance=mc_receipt["provenance"],
        )
        assert bundle["task_prompt"] == rec["prompt"]
        assert len(bundle["task_metadata"]["prompt_sha256"]) == 64
        assert bundle["task_metadata"]["color_to_bin"] == rec["color_to_bin"]
        assert bundle["task_metadata"]["cross_arm_handover_count"] == 1
        extracted_prompts.append(bundle["task_prompt"])

        s12, s36, a12, ad12 = mc_arrays_by_seed[rec["seed"]]
        t_steps = int(s12.shape[0])
        for ci, cam in enumerate(PROJECT1_CAMERA_KEYS):
            vid_p = ds_root / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{ep_i:03d}.mp4"
            with StreamingMP4Writer(vid_p, width=64, height=64, fps=20) as wr:
                frame = np.full((64, 64, 3), fill_value=40 + 30 * ci + 10 * ep_i, dtype=np.uint8)
                for _ in range(t_steps):
                    wr.write_frame(frame)
            rgb_samples[cam].append(np.stack([frame, frame], axis=0))
        streamed_eps.append(
            {
                "episode_index": ep_i,
                "states_12": s12,
                "states_36": s36,
                "actions_12": a12,
                "actions_delta_12": ad12,
                "task_prompt": bundle["task_prompt"],
                "accepted": True,
            }
        )
    assert len(set(extracted_prompts)) == 1
    exp_summary = write_unified_lerobot_v3_from_streamed_episodes(
        ds_root,
        streamed_eps,
        image_hw=(64, 64),
        rgb_samples_per_cam=rgb_samples,
        category_tag="multicolor_cube_sort_v1",
    )
    assert exp_summary["tasks_parquet_present"] is True
    tasks_tbl = pq.read_table(ds_root / "meta" / "tasks.parquet")
    exported_tasks = [str(x) for x in tasks_tbl.column("task").to_pylist()]
    assert exported_tasks == list(dict.fromkeys(extracted_prompts))
    causality = audit_lerobot_dataset_causality(ds_root)
    assert causality["codebase_version"] == "v3.0"
    assert causality["state_36d_audit"]["causal_prev_action_verified"] is True

    # ------------------------------------------------------------------
    # (C) cooperative_stack_bimanual_v1: dual online measured replans + concurrent dual-arm ticks
    # ------------------------------------------------------------------
    cb_dir = tmp_path / "cb_stage1"
    cb_dir.mkdir()
    cb_objs = ("BlueBaseBlock", "RedCubeMid", "GreenCubeTop")
    t_steps = 90
    bt1 = 30
    bt2 = 60
    q_20 = np.tile(home_12[None, :], (t_steps, 1))
    # Inject genuine concurrent dual-arm motion (> 10 deg on BOTH arms) in [5:20] and [35:50],
    # plus keep left arm actively pre-staged at bt1 and right arm actively pre-staged at bt2.
    for ti in range(5, bt1 + 1):
        q_20[ti, 0] = home_12[0] + 0.25
        if ti < 20:
            q_20[ti, 6] = home_12[6] - 0.25
    for ti in range(35, bt2 + 1):
        q_20[ti, 6] = home_12[6] - 0.25
        if ti < 50:
            q_20[ti, 0] = home_12[0] + 0.25
    act_12 = q_20.astype(np.float32).astype(np.float64)
    p2_tape = act_12[bt1:bt2].astype(np.float64).copy()
    p3_tape = act_12[bt2:].astype(np.float64).copy()
    p2_sha = compute_phase2_tape_sha256(p2_tape)
    p3_sha = compute_phase2_tape_sha256(p3_tape)
    qd, s12, s36, ad12, ts = _make_causal_arrays(q_20, act_12)

    tx, ty = COOP_BIMANUAL_NOMINAL_TARGET_XY_USD
    objs = np.zeros((t_steps, 3, 13), dtype=np.float32)
    objs[:, :, 6] = 1.0
    # BlueBaseBlock resting at target throughout
    objs[:, 0, 0] = tx
    objs[:, 0, 1] = ty
    objs[:, 0, 2] = 0.020
    # RedCubeMid staged high in Stage 1, stacked on Blue at bt2..end
    objs[:bt2, 1, 0] = tx - 0.18
    objs[:bt2, 1, 1] = ty
    objs[:bt2, 1, 2] = 0.095
    objs[bt2:, 1, 0] = tx
    objs[bt2:, 1, 1] = ty
    objs[bt2:, 1, 2] = 0.060
    # GreenCubeTop staged high in Stage 2, stacked on Red in bt2+1..end
    objs[:bt2, 2, 0] = tx + 0.18
    objs[:bt2, 2, 1] = ty
    objs[:bt2, 2, 2] = 0.105
    objs[bt2:, 2, 0] = tx
    objs[bt2:, 2, 1] = ty
    objs[bt2:, 2, 2] = 0.100

    b1_state = MeasuredTowerSettleState(
        source="measured_physics_state",
        replan_stage=1,
        t_s=float(ts[bt1]),
        base_pose_xyzw=(tx, ty, 0.020, 0.0, 0.0, 0.0, 1.0),
        base_lin_vel_mps=(0.0, 0.0, 0.0),
        base_ang_vel_rad_s=(0.0, 0.0, 0.0),
        base_table_force_n=0.72,
        max_settled_pad_force_n=0.0,
        settle_dwell_s=0.55,
        min_concurrent_inter_arm_clearance_m=0.085,
        staging_arm="left",
        staging_arm_q_6d=tuple(float(v) for v in q_20[bt1, :6]),
        staging_arm_hold_force_n=0.35,
        staging_cube_z_m=0.095,
        retreating_arm_q_6d=tuple(float(v) for v in q_20[bt1, 6:]),
        requested_target_xy_usd=(tx, ty),
    )
    b2_state = MeasuredTowerSettleState(
        source="measured_physics_state",
        replan_stage=2,
        t_s=float(ts[bt2]),
        base_pose_xyzw=(tx, ty, 0.020, 0.0, 0.0, 0.0, 1.0),
        base_lin_vel_mps=(0.0, 0.0, 0.0),
        base_ang_vel_rad_s=(0.0, 0.0, 0.0),
        base_table_force_n=1.40,
        max_settled_pad_force_n=0.0,
        settle_dwell_s=0.55,
        min_concurrent_inter_arm_clearance_m=0.082,
        staging_arm="right",
        staging_arm_q_6d=tuple(float(v) for v in q_20[bt2, 6:]),
        staging_arm_hold_force_n=0.32,
        staging_cube_z_m=0.105,
        retreating_arm_q_6d=tuple(float(v) for v in q_20[bt2, :6]),
        requested_target_xy_usd=(tx, ty),
        mid_pose_xyzw=(tx, ty, 0.060, 0.0, 0.0, 0.0, 1.0),
        mid_lin_vel_mps=(0.0, 0.0, 0.0),
        mid_ang_vel_rad_s=(0.0, 0.0, 0.0),
        mid_base_force_n=0.70,
        mid_table_force_n=0.0,
    )
    phases = np.asarray(
        ["approach_stage1"] * 10
        + ["stage1_concurrent_active"] * 18
        + ["stage1_base_placed_settled"] * 1
        + ["boundary1_base_settled"] * 1
        + ["stage2_mid_stacked_settled"] * 28
        + ["boundary2_mid_settled"] * 2
        + ["tower3_stacked_settled"] * 10
        + ["tower3_home_settled"] * 20
    )
    cb_npz = cb_dir / "nominal_seed970401_cert.npz"
    np.savez(
        cb_npz,
        q_20hz=q_20.astype(np.float32),
        qd_20hz=qd,
        objects_20hz_xyzw=objs,
        object_names=np.asarray(cb_objs),
        states_12=s12,
        states_36=s36,
        actions_12=act_12.astype(np.float32),
        actions_delta_12=ad12,
        phases=phases,
        timestamps=ts,
        replan1_boundary_tick=np.asarray(bt1, dtype=np.int64),
        replan1_boundary_t_s=np.asarray(float(ts[bt1]), dtype=np.float64),
        replan1_boundary_base_state_xyzw=np.array([*b1_state.base_pose_xyzw, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        replan1_boundary_q_12=q_20[bt1].astype(np.float64),
        replan1_boundary_forces=np.array([0.72, 0.0, 0.35, 0.042], dtype=np.float64),
        phase2_replanned_actions_12_f64=p2_tape,
        replan2_boundary_tick=np.asarray(bt2, dtype=np.int64),
        replan2_boundary_t_s=np.asarray(float(ts[bt2]), dtype=np.float64),
        replan2_boundary_base_state_xyzw=np.array([*b2_state.base_pose_xyzw, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        replan2_boundary_mid_state_xyzw=np.array([*b2_state.mid_pose_xyzw, 0, 0, 0, 0, 0, 0], dtype=np.float64),  # type: ignore[misc]
        replan2_boundary_q_12=q_20[bt2].astype(np.float64),
        replan2_boundary_forces=np.array([1.40, 0.70, 0.0, 0.32, 0.042], dtype=np.float64),
        phase3_replanned_actions_12_f64=p3_tape,
    )
    cb_sha = _sha256_file(cb_npz)
    cb_flags = {
        "stage1_right_base_lifted": True,
        "stage1_base_placed_settled": True,
        "stage1_left_mid_prestaged": True,
        "stage1_concurrent_motion": True,
        "boundary1_base_settled": True,
        "stage2_mid_stacked_settled": True,
        "stage2_right_top_prestaged": True,
        "stage2_concurrent_motion": True,
        "boundary2_mid_settled": True,
        "tower3_stacked_settled": True,
        "tower3_home_settled": True,
    }
    cb_ev = {
        "reset_verified": True,
        "terminal_phase": "tower3_home_settled",
        "elapsed_s": float(t_steps) / 20.0,
        "camera_clearance_verified": True,
        "min_wrist_cam_clearance_m": 0.042,
        "collision_violations": 0,
        "min_concurrent_inter_arm_clearance_m": 0.082,
        "max_tower3_settle_dwell_s": 0.55,
        "max_tower3_retreat_dwell_s": 1.0,
        "green_spawn_side": "right",
        "cross_side_handover_detected": False,
        "measured_boundary1_state": b1_state.to_dict(),
        "measured_boundary2_state": b2_state.to_dict(),
        "replan1_boundary_revalidated": True,
        "replan2_boundary_revalidated": True,
        "replan1_boundary_tick": bt1,
        "replan2_boundary_tick": bt2,
        "phase2_replan": {
            "replan_stage": 1,
            "replan_triggered": True,
            "replan_from_measured_tower": True,
            "used_measured_pose": True,
            "replan_boundary_revalidated": True,
            "replan_boundary_tick": bt1,
            "phase_ticks": bt2 - bt1,
            "phase_tape_dtype": "float64",
            "phase_motion_sha256": p2_sha,
            "latch_to_replan_drift": {"xy_m": 0.0005, "z_m": 0.0002, "ang_deg": 0.1},
        },
        "phase3_replan": {
            "replan_stage": 2,
            "replan_triggered": True,
            "replan_from_measured_tower": True,
            "used_measured_pose": True,
            "replan_boundary_revalidated": True,
            "replan_boundary_tick": bt2,
            "phase_ticks": t_steps - bt2,
            "phase_tape_dtype": "float64",
            "phase_motion_sha256": p3_sha,
            "latch_to_replan_drift": {"xy_m": 0.0005, "z_m": 0.0002, "ang_deg": 0.1},
        },
    }
    cb_rec = {
        "category": "nominal",
        "seed": 970401,
        "steps_executed": t_steps,
        "planned_steps": t_steps,
        "cert_npz_path": str(cb_npz),
        "cert_npz_sha256": cb_sha,
        "replan1_boundary_tick": bt1,
        "phase2_ticks": bt2 - bt1,
        "phase2_motion_sha256": p2_sha,
        "replan2_boundary_tick": bt2,
        "phase3_ticks": t_steps - bt2,
        "phase3_motion_sha256": p3_sha,
    }
    cb_row = {
        **cb_rec,
        "accepted": True,
        "strict_passed": True,
        "relaxed_passed": True,
        "strict_failure": None,
        "relaxed_failure": None,
        "guard_failure": None,
        "row_guard_outcome": "pass",
        "max_contact_residual_n": 0.0,
        "max_computed_minus_applied_torque_nm": 0.0,
        "contact_closure_verified": True,
        "contact_closure_substeps_checked": t_steps * M16_DECIMATION,
        "torque_guard_substeps_checked": t_steps * M16_DECIMATION,
        "strict_flags": cb_flags,
        "relaxed_flags": dict(cb_flags),
        "evaluator_summary": cb_ev,
    }
    cb_receipt_p = cb_dir / "stage1_cert_receipt.json"
    cb_receipt = _base_stage1_receipt(
        task_id="cooperative_stack_bimanual_v1",
        certified_records=[cb_rec],
        seed_ledger=[cb_row],
    )
    cb_receipt_p.write_text(json.dumps(cb_receipt, indent=2), encoding="utf-8")

    cb_gate = validate_stage1_cert_gate(cb_receipt_p, expected_task_id="cooperative_stack_bimanual_v1")
    assert cb_gate["ok"] is True
    assert cb_gate["gate_status"] == "HOLD_SCHEMA_ONLY_UNPROVEN_PHYSICAL"

    cb_s2 = extract_stage2_task_episode_export_bundle(
        "cooperative_stack_bimanual_v1",
        cb_rec,
        cb_row,
        receipt_dir=cb_dir,
        scene_provenance=cb_receipt["provenance"],
    )
    assert cb_s2["task_metadata"]["replan1_boundary_tick"] == bt1
    assert cb_s2["task_metadata"]["replan2_boundary_tick"] == bt2
    assert cb_s2["task_metadata"]["phase2_motion_sha256"] == p2_sha
    assert cb_s2["task_metadata"]["phase3_motion_sha256"] == p3_sha
    assert cb_s2["task_metadata"]["stage1_concurrent_ticks"] >= 5
    assert cb_s2["task_metadata"]["stage2_concurrent_ticks"] >= 5

    # Tampered phase3_motion_sha256 must fail closed!
    cb_bad = json.loads(cb_receipt_p.read_text(encoding="utf-8"))
    bad_p3 = ("0" if p3_sha[0] != "0" else "1") + p3_sha[1:]
    cb_bad["certified_records"][0]["phase3_motion_sha256"] = bad_p3
    cb_bad["ledger"][0]["phase3_motion_sha256"] = bad_p3
    cb_bad["ledger"][0]["evaluator_summary"]["phase3_replan"]["phase_motion_sha256"] = bad_p3
    cb_bad_p = cb_dir / "stage1_cert_receipt_tampered.json"
    cb_bad_p.write_text(json.dumps(cb_bad, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="phase3_motion_sha256"):
        validate_stage1_cert_gate(cb_bad_p, expected_task_id="cooperative_stack_bimanual_v1")


# ---------------------------------------------------------------------------
# 4. Live runner refusal without --allow-unqualified-task + baseline preservation
# ---------------------------------------------------------------------------


def test_run_two_stage_factory_refuses_unqualified_tasks_and_preserves_baselines(tmp_path: Path) -> None:
    # Both retained rigid tasks MUST be refused by run_two_stage_factory.py --execute without --allow-unqualified-task.
    for idx, tid in enumerate(
        (
            "multicolor_cube_sort_v1",

            "cooperative_stack_bimanual_v1",

        )
    ):
        proc = _run_cli(
            RUNNER_CLI,
            [
                "--mode",
                "stage1_only",
                "--task",
                tid,
                "--seed-base",
                str(970150 + idx * 100),
                "--count-per-category",
                "1",
                "--categories",
                "cat1_normal",
                "--num-cert-envs",
                "1",
                "--num-render-envs",
                "1",
                "--out-dir",
                str(tmp_path / f"refuse_{tid}"),
                "--execute",
            ],
        )
        assert proc.returncode != 0, f"{tid} unexpectedly succeeded without --allow-unqualified-task!"
        expected_refusal = ("approved same-color sorting requires exact supported relay Stage1 or independently reviewed Stage2 source"
                            if tid == "multicolor_cube_sort_v1" else "--allow-unqualified-task")
        assert expected_refusal in (proc.stdout + proc.stderr)

    # bimanual_cloth_fold_v1 must be refused even with --allow-unqualified-task.
    cloth_proc = _run_cli(
        RUNNER_CLI,
        [
            "--mode",
            "stage1_only",
            "--task",
            "bimanual_cloth_fold_v1",
            "--allow-unqualified-task",
            "--execute",
            "--out-dir",
            str(tmp_path / "refuse_cloth"),
        ],
    )
    assert cloth_proc.returncode != 0

    # All 6 baseline tasks remain intact with exact expected qualification statuses!
    expected_baselines = {
        "cube_handover_v1": "gpu_qualified",
        "cube_stack_v1": "cpu_verified_only",
        "bimanual_cube_sort_v1": "cpu_verified_only",
        "cooperative_stack_native_v0": "unqualified",
        "cooperative_stack_cpu_v0": "unqualified",
        "cloth_half_fold_v0": "unqualified",
    }
    for btid, exp_status in expected_baselines.items():
        assert btid in TASK_REGISTRY, f"Baseline task {btid!r} missing from TASK_REGISTRY"
        assert TASK_REGISTRY[btid].qualification.status == exp_status

    # bimanual_cube_sort_v1 and multicolor_cube_sort_v1 must stay distinct!
    bs = TASK_REGISTRY["bimanual_cube_sort_v1"]
    ms = TASK_REGISTRY["multicolor_cube_sort_v1"]
    assert bs.task_id != ms.task_id
    assert bs.default_generator_id != ms.default_generator_id
    assert bs.scene_spec.spec_digest() != ms.scene_spec.spec_digest()
    assert bs.qualification.status == "cpu_verified_only"
    assert ms.qualification.status == "unqualified"
