"""CPU-only tests for native Isaac Lab 3.1 scenes, task evaluators, Stage 1 bridge, and E2E contracts.

All Stage 1 receipts created inside this test module are EXPLICIT synthetic
no-physics schema fixtures (``synthetic_no_physics_fixture``) and NEVER claim
physical certification or live GPU parity.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.core.paths import REPO_ROOT
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    M16_CAMERA_KEYS,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_PHYSICS_HZ,
    STRICT_EFFORT_LIMIT_NM,
)
from bimanual_so101.data.batched_factory import (
    run_stage1_task_batched_certification,
    run_stage2_task_batched_render_and_export,
)
from bimanual_so101.data.clean100_manifest import sha256_file
from bimanual_so101.data.lerobot_v3_exporter import (
    StreamingMP4Writer,
    write_unified_lerobot_v3_from_streamed_episodes,
)
from bimanual_so101.factory import (
    CANONICAL_CALIBRATION_ID,
    BimanualCubeSortTaskEvaluator,
    CubeStackTaskEvaluator,
    MultiObjectFrame,
    canonical_so101_embodiment,
    export_cosmos3_wam_manifest,
    export_groot_v21_dataset,
    export_pi05_rel_cs50_view,
    get_task_spec,
    load_and_verify_plan_bundles,
    plan_task_episodes,
    validate_act_dataset,
    validate_diffusion_dataset,
    validate_stage1_cert_gate,
    verify_cosmos3_wam_manifest,
    verify_groot_v21_dataset,
    verify_pi05_rel_cs50_view,
)
from bimanual_so101.sim.solver_guards import COMPUTED_VS_APPLIED_TOL_NM, EXPECTED_KD, EXPECTED_KP
from bimanual_so101.sim.task_scene_builders import (
    BIMANUAL_SORT_DYNAMIC_PRIMS,
    BIMANUAL_SORT_STATIC_PRIMS,
    CUBE_STACK_DYNAMIC_PRIMS,
    CUBE_STACK_STATIC_PRIMS,
    build_cloth_conditional_scene_blueprint,
    build_task_contact_bindings,
    build_task_native_scene_cfg,
    decode_task_forces,
)

CLI_FACTORY = REPO_ROOT / "scripts" / "so101_factory.py"
CLI_TWO_STAGE = REPO_ROOT / "scripts" / "run_two_stage_factory.py"
_ADJ = frozenset(
    frozenset(p)
    for p in (
        ("base", "shoulder"),
        ("shoulder", "upper_arm"),
        ("upper_arm", "lower_arm"),
        ("lower_arm", "wrist"),
        ("wrist", "gripper"),
        ("gripper", "jaw"),
    )
)
_ARM_IDX_10 = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]


def _cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def _make_frame(
    t_s: float,
    q_2x6: np.ndarray,
    objects_wxyz: dict[str, np.ndarray],
    object_pad_forces: dict[str, np.ndarray],
    pair_forces: dict[tuple[str, str], float],
    contacts: tuple[tuple[str, str, float], ...] = (),
    wrist_cam_clearance_m: tuple[float, float] | None = (0.18, 0.18),
) -> MultiObjectFrame:
    z = np.zeros((2, 6), dtype=np.float64)
    tcp = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 2, axis=0)
    tcp[0, :3, 3] = [-0.25, -0.10, 0.18]
    tcp[1, :3, 3] = [0.25, -0.10, 0.18]
    wrist = np.array([[-0.25, -0.12, 0.25], [0.25, -0.12, 0.25]], dtype=np.float64)
    clr = np.asarray(wrist_cam_clearance_m, dtype=np.float64) if wrist_cam_clearance_m is not None else None
    return MultiObjectFrame(
        t_s=float(t_s),
        objects={k: np.asarray(v, dtype=np.float64).copy() for k, v in objects_wxyz.items()},
        q=np.asarray(q_2x6, dtype=np.float64).copy(),
        qd=z.copy(),
        target=np.asarray(q_2x6, dtype=np.float64).copy(),
        effort=z.copy(),
        gravity=z.copy(),
        tcp=tcp,
        desired_tcp=tcp.copy(),
        wrist=wrist,
        object_pad_forces={k: np.asarray(v, dtype=np.float64).copy() for k, v in object_pad_forces.items()},
        pair_forces=dict(pair_forces),
        contacts=contacts,
        wrist_cam_clearance_m=clr,
    )


def _obj_wxyz(xyz: tuple[float, float, float]) -> np.ndarray:
    return np.array([xyz[0], xyz[1], xyz[2], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _build_synthetic_multi_object_fixture(
    out_dir: Path,
    *,
    task_id: str,
    seed: int = 985910,
    category: str = "nominal",
    plan_bundle_manifest_sha256: str = "a1b2c3d4" * 8,
    right_drift_rad: float = 0.0,
    omit_terminal_retreat: bool = False,
    target_pads_xy: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Explicit synthetic NO-PHYSICS fixture for pure-CPU gate/export contract testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    home_q = home_pose_q_2x6("folded_home_v1").reshape(12)
    t_steps = 60  # >= 40 min, includes 12 lift + 12 settle + 24 terminal retreat ticks
    q_arr = np.tile(home_q[None, :], (t_steps, 1)).astype(np.float64)
    if task_id == "cube_stack_v1":
        # Small left shoulder motion during approach/stack; right stays parked unless mutated.
        q_arr[4:30, 0] = home_q[0] + 0.15
        if right_drift_rad != 0.0:
            q_arr[20, 6] = home_q[6] + right_drift_rad
        req_objs = ("RedCube", "BlueBaseBlock")
        objs = np.zeros((t_steps, 2, 13), dtype=np.float64)
        objs[:, 0, :3] = [-0.34, -0.04, 0.020]
        objs[:, 1, :3] = [-0.19, -0.04, 0.020]
        objs[:, :, 6] = 1.0  # unit XYZW identity quat
        # Lift dwell: ticks 5..18 (14 ticks >= 10)
        objs[5:19, 0, 2] = 0.100
        # Stack dwell: ticks 20..59 (40 ticks >= 10); retreat+home ticks 36..59 (24 ticks >= 20)
        objs[20:, 0, :3] = [-0.19, -0.04, 0.060]
        phases = np.array(
            (["approach"] * 15)
            + (["left_pickup_lift"] * 15)
            + (["stacked_on_base"] * 6)
            + (["stack_home_settled"] * 24)
        )
        if omit_terminal_retreat:
            q_arr[-1, 0] = home_q[0] + 0.25
        strict_flags = {
            "left_pickup_lift": True,
            "stacked_on_base": True,
            "right_arm_parked": True,
            "retreat_home_settled": True,
        }
        ev_summary: dict[str, Any] = {
            "reset_verified": True,
            "terminal_phase": "stack_home_settled",
            "elapsed_s": float(t_steps) / float(M16_CONTROL_HZ),
            "max_lift_dwell_s": 0.6,
            "max_stack_dwell_s": 0.6,
            "max_retreat_dwell_s": 1.2,
            "max_right_drift_deg": 0.0,
            "max_base_drift_m": 0.0,
            "min_wrist_cam_clearance_m": 0.18,
            "camera_clearance_verified": True,
            "collision_violations": 0,
        }
    else:
        pads = target_pads_xy or {"LeftTargetPad": [-0.17, -0.02], "RightTargetPad": [0.17, -0.02]}
        q_arr[4:30, 0] = home_q[0] + 0.15
        q_arr[4:30, 6] = home_q[6] - 0.15
        req_objs = ("RedCubeLeft", "BlueCubeRight")
        objs = np.zeros((t_steps, 2, 13), dtype=np.float64)
        objs[:, 0, :3] = [-0.34, -0.04, 0.020]
        objs[:, 1, :3] = [0.34, -0.04, 0.020]
        objs[:, :, 6] = 1.0
        objs[5:19, 0, 2] = 0.095
        objs[5:19, 1, 2] = 0.095
        objs[20:, 0, :3] = [pads["LeftTargetPad"][0], pads["LeftTargetPad"][1], 0.026]
        objs[20:, 1, :3] = [pads["RightTargetPad"][0], pads["RightTargetPad"][1], 0.026]
        phases = np.array(
            (["approach"] * 15)
            + (["lifting"] * 15)
            + (["sorted_settled"] * 6)
            + (["sort_home_settled"] * 24)
        )
        if omit_terminal_retreat:
            q_arr[-1, 6] = home_q[6] + 0.25
        strict_flags = {
            "left_lifted": True,
            "right_lifted": True,
            "both_sorted_settled": True,
            "both_arms_home_settled": True,
        }
        ev_summary = {
            "reset_verified": True,
            "terminal_phase": "sort_home_settled",
            "elapsed_s": float(t_steps) / float(M16_CONTROL_HZ),
            "max_left_lift_dwell_s": 0.6,
            "max_right_lift_dwell_s": 0.6,
            "max_sorted_dwell_s": 0.6,
            "max_retreat_dwell_s": 1.2,
            "min_wrist_cam_clearance_m": 0.18,
            "camera_clearance_verified": True,
            "collision_violations": 0,
            "target_pads_xy": pads,
        }

    qd_arr = np.zeros_like(q_arr)
    actions_12 = q_arr.copy()
    prev_cmd = np.vstack([q_arr[0:1], actions_12[:-1]])
    states_36 = np.concatenate([q_arr, qd_arr, prev_cmd], axis=1).astype(np.float32)
    actions_delta_12 = (actions_12 - prev_cmd).astype(np.float32)
    ts = (np.arange(t_steps, dtype=np.float64) / float(M16_CONTROL_HZ)).astype(np.float32)

    npz_p = out_dir / f"{category}_seed{seed}_cert.npz"
    np.savez_compressed(
        npz_p,
        q_20hz=q_arr.astype(np.float32),
        qd_20hz=qd_arr.astype(np.float32),
        objects_20hz_xyzw=objs.astype(np.float32),
        object_names=np.asarray(req_objs),
        states_12=q_arr.astype(np.float32),
        states_36=states_36,
        actions_12=actions_12.astype(np.float32),
        actions_delta_12=actions_delta_12,
        phases=phases,
        timestamps=ts,
    )
    npz_sha = sha256_file(npz_p)

    # Explicit non-canonical dummy USD bytes (never canonical SHA) for pure-CPU fixture checks.
    usd_p = out_dir / "synthetic_dummy_robot_not_real.usd"
    usd_p.write_bytes(b"synthetic_no_physics_fixture_usd_bytes_only")
    usd_sha = sha256_file(usd_p)

    task_spec = get_task_spec(task_id)
    emb_spec = canonical_so101_embodiment()
    rec = {
        "category": category,
        "seed": seed,
        "cert_npz_path": str(npz_p),
        "cert_npz_sha256": npz_sha,
        "steps_executed": t_steps,
        "planned_steps": t_steps,
        "dart_applied_ticks": 0,
    }
    ledger_row = {
        "category": category,
        "seed": seed,
        "batch_idx": 0,
        "env_slot": 0,
        "accepted": True,
        "strict_passed": True,
        "relaxed_passed": True,
        "strict_failure": None,
        "relaxed_failure": None,
        "guard_failure": None,
        "guard_detail": None,
        "row_guard_outcome": "pass",
        "contact_closure_verified": True,
        "contact_closure_substeps_checked": t_steps * M16_DECIMATION,
        "torque_guard_substeps_checked": t_steps * M16_DECIMATION,
        "max_contact_residual_n": 0.0,
        "max_computed_minus_applied_torque_nm": 0.0,
        "steps_executed": t_steps,
        "planned_steps": t_steps,
        "dart_applied_ticks": 0,
        "cert_npz_path": str(npz_p),
        "cert_npz_sha256": npz_sha,
        "strict_flags": strict_flags,
        "relaxed_flags": dict(strict_flags),
        "evaluator_summary": ev_summary,
    }
    prov: dict[str, Any] = {
        "task_id": task_id,
        "scene_digest": task_spec.scene_spec.spec_digest(),
        "embodiment_digest": emb_spec.spec_digest(),
        "calibration_id": CANONICAL_CALIBRATION_ID,
        "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        "motor_profile": "ov_physx_fallback",
        "profile_id": "canonical_n1",
        "source": "plan_bundle_bridge",
        "owner": "synthetic_no_physics_fixture",
        "robot_usd_sha256": usd_sha,
        "plan_bundle_manifest_sha256": plan_bundle_manifest_sha256,
        "control_hz": M16_CONTROL_HZ,
        "physics_hz": M16_PHYSICS_HZ,
    }
    if target_pads_xy is not None:
        prov["target_pads_xy"] = target_pads_xy
    receipt = {
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "stage": "stage1_batched_cert",
        "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        "motor_profile": "ov_physx_fallback",
        "num_envs": 1,
        "provenance": prov,
        "control_evidence": {
            "control_hz": M16_CONTROL_HZ,
            "physics_hz": M16_PHYSICS_HZ,
            "decimation": M16_DECIMATION,
            "strict_effort_limit_nm": float(STRICT_EFFORT_LIMIT_NM),
            "kp": float(EXPECTED_KP),
            "kd": float(EXPECTED_KD),
            "computed_minus_applied_tol_nm": float(COMPUTED_VS_APPLIED_TOL_NM),
        },
        "attempted_count": 1,
        "accepted_count": 1,
        "rejected_count": 0,
        "certified_records": [rec],
        "ledger": [ledger_row],
    }
    receipt_p = out_dir / "stage1_cert_receipt.json"
    receipt_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    spec_p = out_dir / "stage1_worker_spec.json"
    spec_p.write_text(
        json.dumps(
            {
                "task_id": task_id,
                "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
                "profile_id": "canonical_n1",
                "robot_usd_path": str(usd_p),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    res_p = out_dir / "stage1_worker_result.json"
    res_p.write_text(
        json.dumps(
            {
                "attempted_count": 1,
                "accepted_count": 1,
                "rejected_count": 0,
                "certified_records": [rec],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    owner_p = out_dir / "owner_receipt.json"
    owner_p.write_text(
        json.dumps(
            {
                "schema_version": "stage1_owner_provenance_v1",
                "status": "pass",
                "robot_usd_path": str(usd_p),
                "robot_usd_sha256": usd_sha,
                "stages": {
                    "stage1": {
                        "status": "pass",
                        "exit_code": 0,
                        "pgid_reaped": True,
                        "cleanup_completed": True,
                        "wall_s": 1.0,
                    }
                },
                "artifacts": {
                    "stage1_receipt_path": str(receipt_p),
                    "stage1_receipt_sha256": sha256_file(receipt_p),
                    "stage1_worker_spec_path": str(spec_p),
                    "stage1_worker_spec_sha256": sha256_file(spec_p),
                    "stage1_worker_result_path": str(res_p),
                    "stage1_worker_result_sha256": sha256_file(res_p),
                    "certified_npz_sha256s": {f"{category}:seed{seed}": npz_sha},
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "receipt_p": receipt_p,
        "owner_p": owner_p,
        "usd_p": usd_p,
        "npz_p": npz_p,
        "rec": rec,
        "ledger": [ledger_row],
    }


def test_native_scene_builders_and_cloth_blueprint_cpu() -> None:
    # 1. Canonical cube_handover_v1 stays qualified; custom resolution revokes canonical flag.
    ho_canon = build_task_native_scene_cfg("cube_handover_v1", num_envs=1, enable_cameras=True, enable_contacts=True)
    assert ho_canon.canonical_qualified is True
    ho_custom = build_task_native_scene_cfg(
        "cube_handover_v1",
        num_envs=1,
        enable_cameras=True,
        enable_contacts=True,
        resolution_hw=(256, 256),
        overview_camera_preset="overhead_wide_v1" if False else None,
    )
    assert ho_custom.canonical_qualified is False
    assert ho_custom.scene.overview.height == 256 and ho_custom.scene.overview.width == 256

    # 2. cube_stack_v1 & bimanual_cube_sort_v1 construct real InteractiveSceneCfg with 16 sensors.
    st_ns = build_task_native_scene_cfg("cube_stack_v1", num_envs=1, enable_cameras=True, enable_contacts=True)
    assert st_ns.canonical_qualified is False
    assert st_ns.dynamic_prims == CUBE_STACK_DYNAMIC_PRIMS
    assert st_ns.static_prims == CUBE_STACK_STATIC_PRIMS
    assert len(st_ns.contact_bindings) == 16
    assert hasattr(st_ns.scene, "red_cube") and hasattr(st_ns.scene, "blue_base_block")

    so_ns = build_task_native_scene_cfg("bimanual_cube_sort_v1", num_envs=1, enable_cameras=True, enable_contacts=True)
    assert so_ns.dynamic_prims == BIMANUAL_SORT_DYNAMIC_PRIMS
    assert so_ns.static_prims == BIMANUAL_SORT_STATIC_PRIMS
    assert len(so_ns.contact_bindings) == 16
    assert hasattr(so_ns.scene, "left_target_pad") and hasattr(so_ns.scene, "right_target_pad")

    # 3. Rigid builder refuses cloth_half_fold_v0.
    with pytest.raises(ValueError, match="deformable"):
        build_task_native_scene_cfg("cloth_half_fold_v0")

    # 4. Legacy blueprint is unavailable for every backend. No rigid assertion above changed.
    for backend,renderer in (("newton_mjwarp","newton_warp"),("ov_physx","ovrtx_pathtraced"),("newton_steel","newton_warp"),("newton_mjwarp","newton_optix")):
        with pytest.raises(NotImplementedError,match="EXCLUDED"):
            build_cloth_conditional_scene_blueprint(physics_backend=backend,renderer_variant=renderer,enable_cameras=True)


def test_task_contact_graph_and_decoder_negatives_cpu() -> None:
    bindings = build_task_contact_bindings(CUBE_STACK_DYNAMIC_PRIMS, CUBE_STACK_STATIC_PRIMS)
    assert len(bindings) == 16
    matrices = {b.name: np.zeros((1, 1, len(b.partners), 3), dtype=np.float64) for b in bindings}
    nets = {b.name: np.zeros((1, 1, 3), dtype=np.float64) for b in bindings}
    # Inject valid 0.49 N RedCube <-> Table contact symmetrically.
    rc_b = next(b for b in bindings if b.source == "RedCube")
    tbl_idx = rc_b.partners.index("Table")
    matrices[rc_b.name][0, 0, tbl_idx, 2] = 0.49
    nets[rc_b.name][0, 0, 2] = 0.49
    pad_f, pair_f, _, residuals = decode_task_forces(
        bindings, matrices, nets, dynamic_prims=CUBE_STACK_DYNAMIC_PRIMS, static_prims=CUBE_STACK_STATIC_PRIMS
    )
    assert abs(pair_f[("RedCube", "Table")] - 0.49) < 1e-9
    assert residuals["RedCube"] < 1e-9
    assert pad_f["RedCube"].shape == (2, 2)

    # Residual mismatch must fail closed.
    bad_nets = {k: v.copy() for k, v in nets.items()}
    bad_nets[rc_b.name][0, 0, 2] = 2.0
    with pytest.raises(RuntimeError, match="residual"):
        decode_task_forces(
            bindings, matrices, bad_nets, dynamic_prims=CUBE_STACK_DYNAMIC_PRIMS, static_prims=CUBE_STACK_STATIC_PRIMS
        )


def test_multi_object_task_evaluators_positive_and_negatives_cpu() -> None:
    limits = np.asarray(canonical_so101_embodiment().joint_limits_rad, dtype=np.float64)
    home_q = home_pose_q_2x6("folded_home_v1")
    zpad = np.zeros((2, 2), dtype=np.float64)

    # CubeStackTaskEvaluator positive synthetic rollout.
    ev = CubeStackTaskEvaluator(limits, _ADJ)
    f0 = _make_frame(
        0.0,
        home_q,
        {"RedCube": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
        {"RedCube": zpad, "BlueBaseBlock": zpad},
        {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69},
    )
    ev.reset(f0, (-0.34, -0.04), (-0.19, -0.04))
    q_act = home_q.copy()
    q_act[0, 0] += 0.15
    left_hold = np.array([[0.3, 0.3], [0.0, 0.0]])
    for i in range(32):
        ev.update(
            _make_frame(
                (i + 1) / 60.0,
                q_act,
                {"RedCube": _obj_wxyz((-0.34, -0.04, 0.095)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
                {"RedCube": left_hold, "BlueBaseBlock": zpad},
                {("BlueBaseBlock", "Table"): 0.69},
                contacts=(("left/gripper", "RedCube", 0.3), ("left/jaw", "RedCube", 0.3)),
            )
        )
    assert ev.flags["left_pickup_lift"] is True and ev.failure is None
    for i in range(32):
        ev.update(
            _make_frame(
                (33 + i) / 60.0,
                q_act,
                {"RedCube": _obj_wxyz((-0.19, -0.04, 0.060)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
                {"RedCube": zpad, "BlueBaseBlock": zpad},
                {("RedCube", "BlueBaseBlock"): 0.49, ("BlueBaseBlock", "Table"): 1.18},
            )
        )
    assert ev.flags["stacked_on_base"] is True
    for i in range(62):
        ev.update(
            _make_frame(
                (65 + i) / 60.0,
                home_q,
                {"RedCube": _obj_wxyz((-0.19, -0.04, 0.060)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
                {"RedCube": zpad, "BlueBaseBlock": zpad},
                {("RedCube", "BlueBaseBlock"): 0.49, ("BlueBaseBlock", "Table"): 1.18},
            )
        )
    assert ev.success is True and ev.phase == "stack_home_settled"

    # Negative: unparked right arm fails cube_stack_v1 immediately.
    ev_bad_r = CubeStackTaskEvaluator(limits, _ADJ)
    ev_bad_r.reset(f0, (-0.34, -0.04), (-0.19, -0.04))
    q_r = home_q.copy()
    q_r[1, 0] += 0.20
    ev_bad_r.update(
        _make_frame(
            1.0 / 60.0,
            q_r,
            {"RedCube": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
            {"RedCube": zpad, "BlueBaseBlock": zpad},
            {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69},
        )
    )
    assert ev_bad_r.failure == "right_arm_unparked" and ev_bad_r.success is False

    # BimanualCubeSortTaskEvaluator positive + wrong-cube contact negative.
    sev = BimanualCubeSortTaskEvaluator(limits, _ADJ)
    sf0 = _make_frame(
        0.0,
        home_q,
        {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.020))},
        {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
        {("RedCubeLeft", "Table"): 0.49, ("BlueCubeRight", "Table"): 0.49},
    )
    sev.reset(sf0, (-0.34, -0.04), (0.34, -0.04), (-0.17, -0.02), (0.17, -0.02))
    right_hold = np.array([[0.0, 0.0], [0.3, 0.3]])
    for i in range(32):
        sev.update(
            _make_frame(
                (i + 1) / 60.0,
                q_act,
                {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.095)), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.095))},
                {"RedCubeLeft": left_hold, "BlueCubeRight": right_hold},
                {},
                contacts=(("left/gripper", "RedCubeLeft", 0.3), ("right/gripper", "BlueCubeRight", 0.3)),
            )
        )
    assert sev.flags["left_lifted"] is True and sev.flags["right_lifted"] is True
    for i in range(32):
        sev.update(
            _make_frame(
                (33 + i) / 60.0,
                q_act,
                {"RedCubeLeft": _obj_wxyz((-0.17, -0.02, 0.026)), "BlueCubeRight": _obj_wxyz((0.17, -0.02, 0.026))},
                {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
                {("RedCubeLeft", "LeftTargetPad"): 0.49, ("BlueCubeRight", "RightTargetPad"): 0.49},
            )
        )
    for i in range(62):
        sev.update(
            _make_frame(
                (65 + i) / 60.0,
                home_q,
                {"RedCubeLeft": _obj_wxyz((-0.17, -0.02, 0.026)), "BlueCubeRight": _obj_wxyz((0.17, -0.02, 0.026))},
                {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
                {("RedCubeLeft", "LeftTargetPad"): 0.49, ("BlueCubeRight", "RightTargetPad"): 0.49},
            )
        )
    assert sev.success is True and sev.phase == "sort_home_settled"

    sev_bad = BimanualCubeSortTaskEvaluator(limits, _ADJ)
    sev_bad.reset(sf0, (-0.34, -0.04), (0.34, -0.04), (-0.17, -0.02), (0.17, -0.02))
    sev_bad.update(
        _make_frame(
            1.0 / 60.0,
            q_act,
            {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.020))},
            {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
            {},
            contacts=(("left/gripper", "BlueCubeRight", 0.25),),
        )
    )
    assert sev_bad.failure == "forbidden_contact:left/gripper:BlueCubeRight"


def test_task_aware_gate_and_workers_fail_closed_cpu(tmp_path: Path) -> None:
    fx = _build_synthetic_multi_object_fixture(tmp_path / "good_stack", task_id="cube_stack_v1", seed=985910)
    gate_ok = validate_stage1_cert_gate(
        fx["receipt_p"],
        expected_task_id="cube_stack_v1",
        robot_usd_path=fx["usd_p"],
        owner_receipt_path=fx["owner_p"],
        require_robot_usd_sha=True,
        require_owner_provenance=True,
        allow_noncanonical_robot_usd=True,
    )
    assert gate_ok["ready_for_stage2_render"] is True
    assert gate_ok["physical_certification_proven"] is False
    assert gate_ok["gate_status"] == "PASS_NONCANONICAL_UNQUALIFIED"

    # Canonical flag MUST reject dummy USD bytes.
    with pytest.raises(ValueError, match="canonical asset_manifest"):
        validate_stage1_cert_gate(
            fx["receipt_p"],
            expected_task_id="cube_stack_v1",
            robot_usd_path=fx["usd_p"],
            owner_receipt_path=fx["owner_p"],
            require_robot_usd_sha=True,
            require_owner_provenance=True,
            allow_noncanonical_robot_usd=False,
        )

    # Right arm drift in NPZ fails closed.
    fx_drift = _build_synthetic_multi_object_fixture(tmp_path / "drift_stack", task_id="cube_stack_v1", seed=985911, right_drift_rad=0.25)
    with pytest.raises(ValueError, match="right arm drifted"):
        validate_stage1_cert_gate(
            fx_drift["receipt_p"],
            expected_task_id="cube_stack_v1",
            robot_usd_path=fx_drift["usd_p"],
            owner_receipt_path=fx_drift["owner_p"],
            require_robot_usd_sha=True,
            require_owner_provenance=True,
            allow_noncanonical_robot_usd=True,
        )

    # Missing terminal retreat fails closed.
    fx_ret = _build_synthetic_multi_object_fixture(tmp_path / "ret_stack", task_id="cube_stack_v1", seed=985912, omit_terminal_retreat=True)
    with pytest.raises(ValueError, match="retreat|home ticks"):
        validate_stage1_cert_gate(
            fx_ret["receipt_p"],
            expected_task_id="cube_stack_v1",
            robot_usd_path=fx_ret["usd_p"],
            owner_receipt_path=fx_ret["owner_p"],
            require_robot_usd_sha=True,
            require_owner_provenance=True,
            allow_noncanonical_robot_usd=True,
        )

    # Missing plan_bundle_manifest_sha256 rejected when source == plan_bundle_bridge.
    bad_rec = json.loads(fx["receipt_p"].read_text(encoding="utf-8"))
    del bad_rec["provenance"]["plan_bundle_manifest_sha256"]
    bad_p = tmp_path / "no_bundle_sha.json"
    bad_p.write_text(json.dumps(bad_rec), encoding="utf-8")
    with pytest.raises(ValueError, match="plan_bundle_manifest_sha256"):
        validate_stage1_cert_gate(bad_p, expected_task_id="cube_stack_v1")

    # Task runner refuses cloth & missing receipt/owner BEFORE importing torch.
    with pytest.raises(ValueError, match="supports only"):
        run_stage1_task_batched_certification([], task_id="cloth_half_fold_v0", cert_dir=tmp_path / "c1")
    with pytest.raises(ValueError, match="stage1_receipt_path"):
        run_stage2_task_batched_render_and_export([fx["rec"]], task_id="cube_stack_v1", out_dir=tmp_path / "s2")

    # Multi-object receipt with clipped wrist camera clearance or missing verification fails closed.
    bad_cam = json.loads(fx["receipt_p"].read_text(encoding="utf-8"))
    bad_cam["ledger"][0]["evaluator_summary"]["min_wrist_cam_clearance_m"] = 0.008
    bad_cam_p = tmp_path / "bad_cam_clearance.json"
    bad_cam_p.write_text(json.dumps(bad_cam), encoding="utf-8")
    with pytest.raises(ValueError, match="min_wrist_cam_clearance_m"):
        validate_stage1_cert_gate(bad_cam_p, expected_task_id="cube_stack_v1")

    # Evaluator rejects placeholder uncalibrated kinematics & wrist camera clip.
    limits = np.asarray(canonical_so101_embodiment().joint_limits_rad, dtype=np.float64)
    home_q = home_pose_q_2x6("folded_home_v1")
    zpad = np.zeros((2, 2), dtype=np.float64)
    f0 = _make_frame(
        0.0,
        home_q,
        {"RedCube": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
        {"RedCube": zpad, "BlueBaseBlock": zpad},
        {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69},
    )
    ev_cam = CubeStackTaskEvaluator(limits, _ADJ)
    ev_cam.reset(f0, (-0.34, -0.04), (-0.19, -0.04))
    ev_cam.update(
        _make_frame(
            1.0 / 60.0,
            home_q,
            {"RedCube": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
            {"RedCube": zpad, "BlueBaseBlock": zpad},
            {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69},
            wrist_cam_clearance_m=(0.010, 0.18),
        )
    )
    assert ev_cam.failure == "wrist_camera_clearance_clip"
    ev_miss = CubeStackTaskEvaluator(limits, _ADJ)
    ev_miss.reset(f0, (-0.34, -0.04), (-0.19, -0.04))
    ev_miss.update(
        _make_frame(
            1.0 / 60.0,
            home_q,
            {"RedCube": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
            {"RedCube": zpad, "BlueBaseBlock": zpad},
            {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69},
            wrist_cam_clearance_m=None,
        )
    )
    assert ev_miss.failure == "missing_wrist_camera_clearance"
    from bimanual_so101.factory.task_evaluators import make_multi_object_frame

    with pytest.raises(ValueError, match="placeholder_uncalibrated_kinematics"):
        make_multi_object_frame(
            t_s=0.0,
            objects_xyzw={"RedCube": np.array([-0.34, -0.04, 0.02, 0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0])},
            left_names=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
            right_names=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
            left={"q": np.zeros(6), "qd": np.zeros(6), "target": np.zeros(6), "effort": np.zeros(6), "gravity": np.zeros(6)},
            right={"q": np.zeros(6), "qd": np.zeros(6), "target": np.zeros(6), "effort": np.zeros(6), "gravity": np.zeros(6)},
            tcp=np.repeat(np.eye(4)[None, :, :], 2, axis=0),
            desired_tcp=np.repeat(np.eye(4)[None, :, :], 2, axis=0),
            wrist=np.zeros((2, 3)),
            object_pad_forces={"RedCube": np.zeros((2, 2))},
            pair_forces={},
            contacts=(),
            wrist_cam_clearance_m=(0.18, 0.18),
            require_measured_kinematics=True,
        )


@pytest.mark.parametrize("task_id,seed_base", [("cube_stack_v1", 985920), ("bimanual_cube_sort_v1", 985930)])
def test_end_to_end_cpu_contract_plan_bridge_export_adapters(tmp_path: Path, task_id: str, seed_base: int) -> None:
    # 1. Stage 0 CLI plan -> export bundle dir.
    bundle_dir = tmp_path / f"{task_id}_bundles"
    plan_proc = _cli(
        CLI_FACTORY,
        "plan",
        "--task",
        task_id,
        "--count",
        "1",
        "--seed-base",
        str(seed_base),
        "--resolution",
        "64x64",
        "--allow-unqualified",
        "--out-dir",
        str(bundle_dir),
        "--json",
    )
    assert plan_proc.returncode == 0, plan_proc.stdout + plan_proc.stderr
    plan_doc = json.loads(plan_proc.stdout)
    assert plan_doc["ok"] is True and plan_doc["stage1_handoff_supported"] is True
    assert (bundle_dir / "plan_job_manifest.json").is_file()

    # 2. Verify bridge & stage1-bridge CLI emit guarded command ONLY on pass.
    bridge = load_and_verify_plan_bundles(
        bundle_dir,
        expected_task_id=task_id,
        expected_bundle_manifest_sha256=plan_doc["bundle_manifest_sha256"],
    )
    assert bridge["ok"] is True and bridge["case_count"] == 1
    br_proc = _cli(
        CLI_FACTORY,
        "stage1-bridge",
        "--bundle-dir",
        str(bundle_dir),
        "--expected-bundle-manifest-sha256",
        str(bridge["bundle_manifest_sha256"]),
        "--task",
        task_id,
        "--json",
    )
    assert br_proc.returncode == 0, br_proc.stdout + br_proc.stderr
    br_doc = json.loads(br_proc.stdout)
    assert "--execute --explicit-go" in br_doc["next_guarded_stage1_command"]
    assert "--expected-bundle-manifest-sha256" in br_doc["next_guarded_stage1_command"]

    # Negative: tamper scene_digest inside bundle -> stage1-bridge fails closed without live command.
    tamper_dir = tmp_path / f"{task_id}_tamper"
    tamper_dir.mkdir()
    for p in bundle_dir.iterdir():
        (tamper_dir / p.name).write_bytes(p.read_bytes())
    jf = next(p for p in tamper_dir.glob("*.json") if p.name != "plan_job_manifest.json")
    jd = json.loads(jf.read_text(encoding="utf-8"))
    jd["scene_digest"] = "f" * 64
    jf.write_text(json.dumps(jd), encoding="utf-8")
    bad_br = _cli(CLI_FACTORY, "stage1-bridge", "--bundle-dir", str(tamper_dir), "--task", task_id, "--json")
    assert bad_br.returncode == 4
    assert "--explicit-go" not in bad_br.stdout

    # 3. run_two_stage_factory.py --mode plan_only validates native scene + bundle without GPU.
    p2 = _cli(
        CLI_TWO_STAGE,
        "--mode",
        "plan_only",
        "--task",
        task_id,
        "--plan-bundle-dir",
        str(bundle_dir),
        "--expected-bundle-manifest-sha256",
        str(bridge["bundle_manifest_sha256"]),
        "--resolution",
        "64x64",
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr
    p2_doc = json.loads(p2.stdout)
    assert p2_doc["native_scene_validated"]["validated"] is True
    assert p2_doc["target"]["bundle_manifest_sha256"] == bridge["bundle_manifest_sha256"]

    # 4. Explicit synthetic NO-PHYSICS Stage 1 receipt -> cert gate -> real MP4 LeRobot v3 -> all 5 adapters.
    fx = _build_synthetic_multi_object_fixture(
        tmp_path / f"{task_id}_fx",
        task_id=task_id,
        seed=seed_base,
        plan_bundle_manifest_sha256=bridge["bundle_manifest_sha256"],
    )
    gate = validate_stage1_cert_gate(
        fx["receipt_p"],
        expected_task_id=task_id,
        robot_usd_path=fx["usd_p"],
        owner_receipt_path=fx["owner_p"],
        require_robot_usd_sha=True,
        require_owner_provenance=True,
        allow_noncanonical_robot_usd=True,
    )
    assert gate["ready_for_stage2_render"] is True

    ds_root = tmp_path / f"{task_id}_lerobot_v3"
    h, w = 64, 64
    with np.load(fx["npz_p"], allow_pickle=False) as arc:
        s12 = np.asarray(arc["states_12"], dtype=np.float32)
        s36 = np.asarray(arc["states_36"], dtype=np.float32)
        a12 = np.asarray(arc["actions_12"], dtype=np.float32)
        ad12 = np.asarray(arc["actions_delta_12"], dtype=np.float32)
    t_len = int(s12.shape[0])
    rgb_samples: dict[str, list[np.ndarray]] = {}
    for cam_idx, cam in enumerate(M16_CAMERA_KEYS):
        mp4_p = ds_root / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
        with StreamingMP4Writer(mp4_p, width=w, height=h, fps=M16_CONTROL_HZ) as wr:
            for ti in range(t_len):
                frame = np.full((h, w, 3), (40 + cam_idx * 30 + ti) % 250, dtype=np.uint8)
                wr.write_frame(frame)
                if ti in (0, t_len // 2, t_len - 1):
                    rgb_samples.setdefault(cam, []).append(frame[None, ...])
    task_prompt = get_task_spec(task_id).language_intent
    write_unified_lerobot_v3_from_streamed_episodes(
        ds_root,
        [
            {
                "episode_index": 0,
                "accepted": True,
                "task_prompt": task_prompt,
                "states_12": s12,
                "states_36": s36,
                "actions_12": a12,
                "actions_delta_12": ad12,
            }
        ],
        fps=M16_CONTROL_HZ,
        task_prompt=task_prompt,
        camera_keys=M16_CAMERA_KEYS,
        image_hw=(h, w),
        rgb_samples_per_cam=rgb_samples,
        video_backends=("ffmpeg",),
        category_tag=f"{task_id}_synthetic_fixture",
        require_accepted=True,
    )
    assert validate_act_dataset(ds_root)["ok"] is True
    assert validate_diffusion_dataset(ds_root)["ok"] is True

    pi_out = tmp_path / f"{task_id}_pi05"
    assert export_pi05_rel_cs50_view(ds_root, pi_out, chunk_size=16, link_mode="copy")["ok"] is True
    assert verify_pi05_rel_cs50_view(pi_out, source_dir=ds_root)["ok"] is True

    gr_out = tmp_path / f"{task_id}_groot"
    assert export_groot_v21_dataset(ds_root, gr_out, video_mode="copy", rel_horizon=16)["ok"] is True
    assert verify_groot_v21_dataset(gr_out)["ok"] is True

    cs_out = tmp_path / f"{task_id}_cosmos"
    assert export_cosmos3_wam_manifest(ds_root, cs_out, view_size=(64, 64), chunk_size=16)["ok"] is True
    assert verify_cosmos3_wam_manifest(cs_out, source_dir=ds_root)["ok"] is True
