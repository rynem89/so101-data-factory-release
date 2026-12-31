"""Regression tests for the independent 9a630e3 archive review P0 findings and UX fixes (CPU-only)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.core.paths import REPO_ROOT
from bimanual_so101.core.task_contract import M16_CONTROL_HZ
from bimanual_so101.data.batched_factory import (
    _load_task_plan_case_trajectory,
    _resolve_stage2_task_scene_overrides,
)
from bimanual_so101.factory import (
    PLAN_JOB_MANIFEST_FILENAME,
    BimanualCubeSortTaskEvaluator,
    CubeStackTaskEvaluator,
    MultiObjectFrame,
    canonical_so101_embodiment,
    compute_bundle_manifest_sha256,
    get_generator,
    get_task_spec,
    load_and_verify_plan_bundles,
    load_factory_config,
    plan_task_episodes,
    validate_stage1_cert_gate,
)
from bimanual_so101.schedulegen.contracts import LEFT_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD
from bimanual_so101.sim.task_scene_builders import build_task_native_scene_cfg

CLI_FACTORY = REPO_ROOT / "scripts" / "so101_factory.py"
CLI_TWO_STAGE = REPO_ROOT / "scripts" / "run_two_stage_factory.py"
CLI_LEGACY_SG = REPO_ROOT / "scripts" / "generate_schedulegen_demos.py"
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


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )
    return env


def _cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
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
    *,
    contacts: tuple[tuple[str, str, float], ...] = (),
    tcp: np.ndarray | None = None,
    desired_tcp: np.ndarray | None = None,
    wrist: np.ndarray | None = None,
    wrist_cam_clearance_m: tuple[float, float] | None = (0.18, 0.18),
) -> MultiObjectFrame:
    z = np.zeros((2, 6), dtype=np.float64)
    if tcp is None:
        tcp = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 2, axis=0)
        tcp[0, :3, 3] = [-0.25, -0.10, 0.18]
        tcp[1, :3, 3] = [0.25, -0.10, 0.18]
    if desired_tcp is None:
        desired_tcp = tcp.copy()
    if wrist is None:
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
        tcp=np.asarray(tcp, dtype=np.float64).copy(),
        desired_tcp=np.asarray(desired_tcp, dtype=np.float64).copy(),
        wrist=np.asarray(wrist, dtype=np.float64).copy(),
        object_pad_forces={k: np.asarray(v, dtype=np.float64).copy() for k, v in object_pad_forces.items()},
        pair_forces=dict(pair_forces),
        contacts=contacts,
        wrist_cam_clearance_m=clr,
    )


def _obj_wxyz(xyz: tuple[float, float, float], quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    return np.array([*xyz, *quat_wxyz, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# P0-1: Canonical adaptive pickup, fixed-finger margin >= 1.0 mm, tabletop jaw 0.3480 rad
# ---------------------------------------------------------------------------


def test_p0_1_adaptive_pickup_margins_and_right_jaw_on_review_seeds() -> None:
    emb = canonical_so101_embodiment()
    groups = [
        ("cube_stack_v1", "scripted_ik_spline_v1", [1007210, 1007211, 1007212, 1007213], False),
        ("bimanual_cube_sort_v1", "bimanual_ik_spline_v1", [1007220, 1007221, 1007222, 1007223], True),
        ("cube_stack_v1", "mimic_se3_retarget_cpu_v1", [1007240, 1007241], False),
        ("bimanual_cube_sort_v1", "mimic_se3_retarget_cpu_v1", [1007240, 1007241], True),
    ]
    for tid, gid, seeds, has_right in groups:
        task = get_task_spec(tid)
        gen = get_generator(gid)
        for i, seed in enumerate(seeds):
            cat = "nominal" if i == 0 else "randomized"
            art = gen.plan_episode(task, emb, seed, category=cat)
            assert art.cpu_gates_passed is True and art.eligible is True
            cr = art.clearance_report
            assert cr["min_fixed_finger_descent_margin_mm"] >= 1.0
            assert cr["grasp_endpoint_fixed_finger_margin_mm"] >= 1.0
            assert cr["min_camera_cube_clearance_mm"] >= 12.5
            assert cr["left_grasp_jaw_rad"] == pytest.approx(LEFT_GRASP_CLOSED_RAD)
            if has_right:
                # Live OVPhysX p2c/p2d proved top-down tabletop pickups require 0.3480 rad on both arms;
                # 0.3710 rad remains strictly reserved for mid-air lateral H1 handover.
                assert cr["right_grasp_jaw_rad"] == pytest.approx(TABLETOP_CUBE_GRASP_CLOSED_RAD)
                gl_tick = int(art.phase_events["dual_grasp_locked"])
                assert float(art.joint_targets_12d[gl_tick, 11]) == pytest.approx(TABLETOP_CUBE_GRASP_CLOSED_RAD, abs=1e-4)
                assert float(art.joint_targets_12d[gl_tick, 5]) == pytest.approx(LEFT_GRASP_CLOSED_RAD, abs=1e-4)

    # Negative: unreachable / infeasible cube position MUST fail closed (never lower margin).
    from bimanual_so101.factory.tasks.cube_stack import solve_canonical_adaptive_pickup

    assert solve_canonical_adaptive_pickup("left", (-0.85, -0.50), 0.0, home_pose_preset="folded_home_v1") is None


# ---------------------------------------------------------------------------
# P0-2: Sort/stack evaluators reject tilt, repeated t=0, single-arm id TCP, cube-cube contact
# ---------------------------------------------------------------------------


def test_p0_2_sort_and_stack_evaluators_reject_review_negatives(tmp_path: Path) -> None:
    limits = np.asarray(canonical_so101_embodiment().joint_limits_rad, dtype=np.float64)
    home_q = home_pose_q_2x6("folded_home_v1")
    zpad = np.zeros((2, 2), dtype=np.float64)
    q90_wxyz = (float(np.sqrt(0.5)), 0.0, float(np.sqrt(0.5)), 0.0)  # 90 deg pitch tilt

    sf_ok = _make_frame(
        0.0,
        home_q,
        {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.020))},
        {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
        {("RedCubeLeft", "Table"): 0.49, ("BlueCubeRight", "Table"): 0.49},
    )

    # 1. 90-deg tilted cube at reset MUST fail reset.
    sf_tilt_reset = _make_frame(
        0.0,
        home_q,
        {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.020), q90_wxyz), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.020))},
        {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
        {("RedCubeLeft", "Table"): 0.49, ("BlueCubeRight", "Table"): 0.49},
    )
    sev_tr = BimanualCubeSortTaskEvaluator(limits, _ADJ)
    with pytest.raises(RuntimeError, match="reset check failed"):
        sev_tr.reset(sf_tilt_reset, (-0.34, -0.04), (0.34, -0.04), (-0.17, -0.02), (0.17, -0.02))

    # 2. 90-deg tilted cube resting on pad MUST NOT count as sorted/success.
    sev_tilt = BimanualCubeSortTaskEvaluator(limits, _ADJ)
    sev_tilt.reset(sf_ok, (-0.34, -0.04), (0.34, -0.04), (-0.17, -0.02), (0.17, -0.02))
    q_act = home_q.copy()
    q_act[0, 0] += 0.15
    left_hold = np.array([[0.3, 0.3], [0.0, 0.0]])
    right_hold = np.array([[0.0, 0.0], [0.3, 0.3]])
    for i in range(32):
        sev_tilt.update(
            _make_frame(
                (i + 1) / 60.0,
                q_act,
                {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.095)), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.095))},
                {"RedCubeLeft": left_hold, "BlueCubeRight": right_hold},
                {},
                contacts=(("left/gripper", "RedCubeLeft", 0.3), ("right/gripper", "BlueCubeRight", 0.3)),
            )
        )
    for i in range(40):
        sev_tilt.update(
            _make_frame(
                (33 + i) / 60.0,
                home_q,
                {"RedCubeLeft": _obj_wxyz((-0.17, -0.02, 0.026), q90_wxyz), "BlueCubeRight": _obj_wxyz((0.17, -0.02, 0.026))},
                {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
                {("RedCubeLeft", "LeftTargetPad"): 0.49, ("BlueCubeRight", "RightTargetPad"): 0.49},
            )
        )
    assert sev_tilt.flags["both_sorted_settled"] is False and sev_tilt.success is False

    # 3. Repeated t=0.0 timestamp MUST fail immediately.
    sev_ts = BimanualCubeSortTaskEvaluator(limits, _ADJ)
    sev_ts.reset(sf_ok, (-0.34, -0.04), (0.34, -0.04), (-0.17, -0.02), (0.17, -0.02))
    sev_ts.update(sf_ok)
    assert sev_ts.failure == "invalid_frame_timestamp" and sev_ts.success is False

    # 4. Single-arm identity TCP or single-arm zero wrist MUST be rejected.
    tcp_one_id = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 2, axis=0)
    tcp_one_id[1, :3, 3] = [0.25, -0.10, 0.18]
    with pytest.raises(ValueError, match="placeholder_uncalibrated_kinematics:tcp_identity"):
        _make_frame(
            0.0,
            home_q,
            {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.020))},
            {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
            {},
            tcp=tcp_one_id,
        ).validate(("RedCubeLeft", "BlueCubeRight"), require_measured_kinematics=True)

    wrist_one_zero = np.array([[0.0, 0.0, 0.0], [0.25, -0.12, 0.25]], dtype=np.float64)
    with pytest.raises(ValueError, match="placeholder_uncalibrated_kinematics:wrist_zeros"):
        _make_frame(
            0.0,
            home_q,
            {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.020))},
            {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
            {},
            wrist=wrist_one_zero,
        ).validate(("RedCubeLeft", "BlueCubeRight"), require_measured_kinematics=True)

    # 5. 0.8 N cube-cube contact MUST fail (via pair_forces AND via contacts).
    for use_contacts in (False, True):
        sev_cc = BimanualCubeSortTaskEvaluator(limits, _ADJ)
        sev_cc.reset(sf_ok, (-0.34, -0.04), (0.34, -0.04), (-0.17, -0.02), (0.17, -0.02))
        sev_cc.update(
            _make_frame(
                1.0 / 60.0,
                home_q,
                {"RedCubeLeft": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueCubeRight": _obj_wxyz((0.34, -0.04, 0.020))},
                {"RedCubeLeft": zpad, "BlueCubeRight": zpad},
                {("RedCubeLeft", "Table"): 0.49, ("BlueCubeRight", "Table"): 0.49}
                if use_contacts
                else {("RedCubeLeft", "Table"): 0.49, ("BlueCubeRight", "Table"): 0.49, ("RedCubeLeft", "BlueCubeRight"): 0.8},
                contacts=(("RedCubeLeft", "BlueCubeRight", 0.8),) if use_contacts else (),
            )
        )
        assert sev_cc.failure == "forbidden_contact:RedCubeLeft:BlueCubeRight"
        assert sev_cc.success is False

    # 6. CubeStackTaskEvaluator also rejects repeated t=0 timestamp & tilted top cube.
    ev_st = CubeStackTaskEvaluator(limits, _ADJ)
    f_st0 = _make_frame(
        0.0,
        home_q,
        {"RedCube": _obj_wxyz((-0.34, -0.04, 0.020)), "BlueBaseBlock": _obj_wxyz((-0.19, -0.04, 0.020))},
        {"RedCube": zpad, "BlueBaseBlock": zpad},
        {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69},
    )
    ev_st.reset(f_st0, (-0.34, -0.04), (-0.19, -0.04))
    ev_st.update(f_st0)
    assert ev_st.failure == "invalid_frame_timestamp"

    # 7. Stage 1 NPZ audit rejects 90-deg tilted sorted cube.
    from tests.test_native_scenes_and_bridge_cpu import _build_synthetic_multi_object_fixture

    fx = _build_synthetic_multi_object_fixture(tmp_path / "tilt_npz", task_id="bimanual_cube_sort_v1", seed=986100)
    with np.load(fx["npz_p"], allow_pickle=False) as arc:
        d = {k: arc[k].copy() for k in arc.files}
    # Tilt RedCubeLeft 90 deg in XYZW [0, sin(45), 0, cos(45)] during sorted dwell.
    d["objects_20hz_xyzw"][20:, 0, 3:7] = np.array([0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)], dtype=np.float32)
    np.savez_compressed(fx["npz_p"], **d)
    rec_doc = json.loads(fx["receipt_p"].read_text(encoding="utf-8"))
    new_sha = hashlib.sha256(fx["npz_p"].read_bytes()).hexdigest()
    rec_doc["certified_records"][0]["cert_npz_sha256"] = new_sha
    rec_doc["ledger"][0]["cert_npz_sha256"] = new_sha
    fx["receipt_p"].write_text(json.dumps(rec_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="sorted-and-resting ticks"):
        validate_stage1_cert_gate(fx["receipt_p"], expected_task_id="bimanual_cube_sort_v1")


# ---------------------------------------------------------------------------
# P0-3: Bundle NPZ tamper defense, pinned manifest hash, and child rehash
# ---------------------------------------------------------------------------


def test_p0_3_plan_bundle_npz_tamper_resign_and_child_rehash(tmp_path: Path) -> None:
    bdir = tmp_path / "stack_bundle"
    proc = _cli(
        CLI_FACTORY,
        "plan",
        "--task",
        "cube_stack_v1",
        "--count",
        "1",
        "--seed-base",
        "986200",
        "--profile",
        "canonical_n1",
        "--resolution",
        "480x480",
        "--allow-unqualified",
        "--out-dir",
        str(bdir),
        "--json",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pinned_sha = json.loads(proc.stdout)["bundle_manifest_sha256"]
    bridge_ok = load_and_verify_plan_bundles(bdir, expected_task_id="cube_stack_v1", expected_bundle_manifest_sha256=pinned_sha)
    case0 = bridge_ok["planned_cases"][0]

    # Case A: mutate NPZ to all-zero WITHOUT changing metadata.
    t_zero = tmp_path / "tamper_zero"
    shutil.copytree(bdir, t_zero)
    npz_z = next(t_zero.glob("*.npz"))
    with np.load(npz_z, allow_pickle=False) as arc:
        zeros = np.zeros_like(arc["joint_targets_12d"])
    np.savez_compressed(npz_z, joint_targets_12d=zeros)
    with pytest.raises(ValueError, match="tampered NPZ bytes"):
        load_and_verify_plan_bundles(t_zero, expected_task_id="cube_stack_v1")

    # Case B: mutate NPZ by +1e-6 rad WITHOUT changing metadata.
    t_eps = tmp_path / "tamper_eps"
    shutil.copytree(bdir, t_eps)
    npz_e = next(t_eps.glob("*.npz"))
    with np.load(npz_e, allow_pickle=False) as arc:
        mut = arc["joint_targets_12d"].copy() + np.float32(1e-6)
    np.savez_compressed(npz_e, joint_targets_12d=mut)
    with pytest.raises(ValueError, match="tampered NPZ bytes"):
        load_and_verify_plan_bundles(t_eps, expected_task_id="cube_stack_v1")

    # Case C: mutate NPZ AND re-sign JSON + plan_job_manifest.json -> blocked by pinned hash!
    jf_e = next(p for p in t_eps.glob("*.json") if p.name != PLAN_JOB_MANIFEST_FILENAME)
    meta_e = json.loads(jf_e.read_text(encoding="utf-8"))
    new_npz_sha = hashlib.sha256(npz_e.read_bytes()).hexdigest()
    new_jt_sha = hashlib.sha256(np.ascontiguousarray(mut, dtype=np.float32).tobytes()).hexdigest()
    meta_e["npz_sha256"] = new_npz_sha
    meta_e["joint_targets_sha256"] = new_jt_sha
    jf_e.write_text(json.dumps(meta_e, indent=2) + "\n", encoding="utf-8")
    man_p = t_eps / PLAN_JOB_MANIFEST_FILENAME
    man_e = json.loads(man_p.read_text(encoding="utf-8"))
    man_e["cases"][0]["json_sha256"] = hashlib.sha256(jf_e.read_bytes()).hexdigest()
    man_e["cases"][0]["npz_sha256"] = new_npz_sha
    man_e["cases"][0]["joint_targets_sha256"] = new_jt_sha
    man_e["bundle_manifest_sha256"] = compute_bundle_manifest_sha256(man_e)
    man_p.write_text(json.dumps(man_e, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Pinned bundle_manifest_sha256 mismatch"):
        load_and_verify_plan_bundles(t_eps, expected_task_id="cube_stack_v1", expected_bundle_manifest_sha256=pinned_sha)

    # Case D: direct _load_task_plan_case_trajectory rejects mutated bytes with old npz_sha256.
    mutated_case = {**case0, "npz_path": str(npz_e)}
    with pytest.raises(ValueError, match="NPZ hash mismatch"):
        _load_task_plan_case_trajectory(mutated_case, ("RedCube", "BlueBaseBlock"))

    # Case E: live --execute refuses missing --expected-bundle-manifest-sha256.
    live_no_pin = _cli(
        CLI_TWO_STAGE,
        "--mode",
        "stage1_only",
        "--task",
        "cube_stack_v1",
        "--plan-bundle-dir",
        str(bdir),
        "--allow-unqualified-task",
        "--execute",
        "--explicit-go",
    )
    assert live_no_pin.returncode != 0
    assert "expected-bundle-manifest-sha256" in live_no_pin.stderr


# ---------------------------------------------------------------------------
# P0-4: Stage 2 native scene builder binds exact scene_overrides / target_pads_xy
# ---------------------------------------------------------------------------


@pytest.mark.sim_deps
def test_p0_4_stage2_preserves_custom_sort_pads_without_50mm_shift() -> None:
    custom_ov = {"left_pad_xy_usd": [-0.22, 0.03], "right_pad_xy_usd": [0.22, 0.03]}
    prov = {
        "scene_overrides": custom_ov,
        "target_pads_xy": {"LeftTargetPad": [-0.22, 0.03], "RightTargetPad": [0.22, 0.03]},
    }
    resolved = _resolve_stage2_task_scene_overrides("bimanual_cube_sort_v1", prov)
    cfg = build_task_native_scene_cfg(
        "bimanual_cube_sort_v1",
        physics_backend="ov_physx",
        renderer_variant="ovrtx_pathtraced",
        motor_profile_name="ov_physx_fallback",
        num_envs=1,
        enable_cameras=True,
        enable_contacts=False,
        scene_overrides=resolved,
    )
    assert cfg.scene.left_target_pad.init_state.pos[:2] == pytest.approx((-0.22, 0.03), abs=1e-9)
    assert cfg.scene.right_target_pad.init_state.pos[:2] == pytest.approx((0.22, 0.03), abs=1e-9)

    # Also resolves solely from target_pads_xy if scene_overrides omitted.
    resolved_pads_only = _resolve_stage2_task_scene_overrides(
        "bimanual_cube_sort_v1",
        {"target_pads_xy": {"LeftTargetPad": [-0.22, 0.03], "RightTargetPad": [0.22, 0.03]}},
    )
    assert resolved_pads_only["left_pad_xy_usd"] == pytest.approx([-0.22, 0.03])

    # Conflict between explicit override and provenance MUST fail closed.
    with pytest.raises(ValueError, match="conflicts with Stage 1 provenance"):
        _resolve_stage2_task_scene_overrides(
            "bimanual_cube_sort_v1",
            prov,
            explicit_scene_overrides={"left_pad_xy_usd": [-0.17, -0.02]},
        )


# ---------------------------------------------------------------------------
# P0-5 & UX: JobSpec digest binds resolution/N, legacy seed 5000, cap 20, PyYAML
# ---------------------------------------------------------------------------


def test_p0_5_jobspec_resolution_env_count_and_ux_fixes(tmp_path: Path) -> None:
    d256 = tmp_path / "b256"
    d480 = tmp_path / "b480"
    r256 = _cli(
        CLI_FACTORY, "plan", "--task", "cube_stack_v1", "--count", "1", "--seed-base", "986300",
        "--profile", "canonical_n1", "--resolution", "256x256", "--allow-unqualified", "--out-dir", str(d256), "--json",
    )
    r480 = _cli(
        CLI_FACTORY, "plan", "--task", "cube_stack_v1", "--count", "1", "--seed-base", "986300",
        "--profile", "canonical_n1", "--resolution", "480x480", "--allow-unqualified", "--out-dir", str(d480), "--json",
    )
    assert r256.returncode == 0 and r480.returncode == 0
    j256 = json.loads(r256.stdout)
    j480 = json.loads(r480.stdout)
    assert j256["job_spec_digest"] != j480["job_spec_digest"]
    assert j256["bundle_manifest_sha256"] != j480["bundle_manifest_sha256"]
    assert (d256 / PLAN_JOB_MANIFEST_FILENAME).read_bytes() != (d480 / PLAN_JOB_MANIFEST_FILENAME).read_bytes()
    jf256 = next(p for p in d256.glob("*.json") if p.name != PLAN_JOB_MANIFEST_FILENAME)
    jf480 = next(p for p in d480.glob("*.json") if p.name != PLAN_JOB_MANIFEST_FILENAME)
    assert jf256.read_bytes() != jf480.read_bytes()

    # Bridge refuses N=16 profile over configured N=1 bundle.
    br_bad = _cli(CLI_FACTORY, "stage1-bridge", "--bundle-dir", str(d256), "--profile", "canonical_n16_32g", "--json")
    assert br_bad.returncode == 4
    assert "BRIDGE_REFUSED" in br_bad.stdout

    # run_two_stage_factory.py refuses explicit N=16 or 480x480 over N=1 / 256x256 bundle; accepts matching.
    ts_bad_n = _cli(
        CLI_TWO_STAGE, "--mode", "plan_only", "--task", "cube_stack_v1",
        "--plan-bundle-dir", str(d256), "--num-cert-envs", "16",
    )
    assert ts_bad_n.returncode != 0 and "num_cert_envs mismatch" in ts_bad_n.stderr
    ts_bad_res = _cli(
        CLI_TWO_STAGE, "--mode", "plan_only", "--task", "cube_stack_v1",
        "--plan-bundle-dir", str(d256), "--resolution", "480x480",
    )
    assert ts_bad_res.returncode != 0 and "resolution_hw mismatch" in ts_bad_res.stderr
    ts_ok = _cli(CLI_TWO_STAGE, "--mode", "plan_only", "--task", "cube_stack_v1", "--plan-bundle-dir", str(d256))
    assert ts_ok.returncode == 0, ts_ok.stderr
    ts_doc = json.loads(ts_ok.stdout)
    assert ts_doc["num_cert_envs"] == 1 and ts_doc["resolution_hw"] == [256, 256]

    # Guided config count cap matches CLI cap (20).
    bad_cfg = tmp_path / "count21.yaml"
    bad_cfg.write_text("schema_version: so101_factory_config_v1\ntask_id: cube_stack_v1\ncount: 21\n", encoding="utf-8")
    with pytest.raises(ValueError, match="out of bounds"):
        load_factory_config(bad_cfg)

    # Legacy generate_schedulegen_demos.py --dry-run rejects protected seed 5000.
    leg_bad = _cli(CLI_LEGACY_SG, "--categories", "cat1_normal", "--count-per-category", "1", "--seed-base", "5000", "--dry-run")
    assert leg_bad.returncode != 0
    assert "reserved/protected" in leg_bad.stderr
    ts_seed_bad = _cli(CLI_TWO_STAGE, "--mode", "plan_only", "--categories", "cat1_normal", "--seed-base", "5000")
    assert ts_seed_bad.returncode != 0
    assert "reserved/protected" in ts_seed_bad.stderr

    # PyYAML is declared directly in pyproject.toml dependencies.
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [d.lower() for d in pyproject["project"]["dependencies"]]
    assert any(d.startswith("pyyaml") for d in deps), deps
