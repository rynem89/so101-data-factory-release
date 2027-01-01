"""CPU-only verification for Lane 4: ``cooperative_stack_bimanual_v1`` (3-cube concurrent dual-replan).

Zero GPU, Kit, Torch, or live physics execution. Never claims live qualification.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.factory.config_loader import load_factory_config
from bimanual_so101.factory.contracts import canonical_so101_embodiment, check_seed_pool_conflicts
from bimanual_so101.factory.evaluators_cooperative_bimanual import (
    CooperativeBimanualStackTaskEvaluator,
)
from bimanual_so101.factory.task_evaluators import MultiObjectFrame
from bimanual_so101.factory.tasks.cooperative_stack_bimanual import (
    COOP_BIMANUAL_GENERATOR_ID,
    COOP_BIMANUAL_NOMINAL_BLUE_XY_USD,
    COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD,
    COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
    COOP_BIMANUAL_NOMINAL_RED_XY_USD,
    COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
    COOP_BIMANUAL_QUALIFICATION,
    COOP_BIMANUAL_TASK_ID,
    CooperativeBimanualStackGenerator,
    MeasuredTowerSettleState,
    build_cooperative_stack_bimanual_task_spec,
    replan_mid_stack_from_measured_base,
    replan_top_stack_from_measured_mid,
    validate_cooperative_bimanual_overrides,
)
from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256
from bimanual_so101.sim.scene_cooperative_bimanual import (
    COOP_BIMANUAL_DYNAMIC_PRIMS,
    COOP_BIMANUAL_STATIC_PRIMS,
    build_cooperative_bimanual_stack_native_scene_cfg,
    validate_cooperative_bimanual_stage1_record,
)
from bimanual_so101.sim.task_scene_builders import validate_task_contact_graph

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_YAML = REPO_ROOT / "configs" / "factory" / "examples" / "cooperative_stack_bimanual_n1_hold.yaml"

ADJ_PAIRS = frozenset(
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


def _measured_tcp_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = np.eye(4, dtype=np.float64)
    t0[:3, 3] = [0.15, 0.22, 0.18]
    t1 = np.eye(4, dtype=np.float64)
    t1[:3, 3] = [-0.15, -0.22, 0.18]
    tcp = np.stack([t0, t1], axis=0)
    wrist = np.array([[0.12, 0.20, 0.21], [-0.12, -0.20, 0.21]], dtype=np.float64)
    return tcp, tcp.copy(), wrist


def _make_frame(
    t_s: float,
    *,
    blue_xyz: tuple[float, float, float],
    red_xyz: tuple[float, float, float],
    green_xyz: tuple[float, float, float],
    q: np.ndarray,
    blue_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    red_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    green_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    blue_pads: np.ndarray | None = None,
    red_pads: np.ndarray | None = None,
    green_pads: np.ndarray | None = None,
    pair_forces: dict[tuple[str, str], float] | None = None,
    contacts: tuple[tuple[str, str, float], ...] = (),
    cam_clr: tuple[float, float] = (0.04, 0.04),
    effort: np.ndarray | None = None,
    identity_tcp: bool = False,
) -> MultiObjectFrame:
    def _obj(xyz: tuple[float, float, float], wxyz: tuple[float, float, float, float]) -> np.ndarray:
        arr = np.zeros(13, dtype=np.float64)
        arr[:3] = xyz
        arr[3:7] = wxyz
        return arr

    if identity_tcp:
        tcp = np.stack([np.eye(4), np.eye(4)], axis=0)
        des_tcp = tcp.copy()
        wrist = np.zeros((2, 3), dtype=np.float64)
    else:
        tcp, des_tcp, wrist = _measured_tcp_pair()

    pf = (
        dict(pair_forces)
        if pair_forces is not None
        else {
            ("BlueBaseBlock", "Table"): 0.69,
            ("RedCubeMid", "Table"): 0.49,
            ("GreenCubeTop", "Table"): 0.49,
        }
    )
    return MultiObjectFrame(
        t_s=float(t_s),
        objects={
            "BlueBaseBlock": _obj(blue_xyz, blue_wxyz),
            "RedCubeMid": _obj(red_xyz, red_wxyz),
            "GreenCubeTop": _obj(green_xyz, green_wxyz),
        },
        q=np.asarray(q, dtype=np.float64).reshape(2, 6),
        qd=np.zeros((2, 6), dtype=np.float64),
        target=np.asarray(q, dtype=np.float64).reshape(2, 6),
        effort=np.zeros((2, 6), dtype=np.float64) if effort is None else np.asarray(effort, dtype=np.float64),
        gravity=np.zeros((2, 6), dtype=np.float64),
        tcp=tcp,
        desired_tcp=des_tcp,
        wrist=wrist,
        object_pad_forces={
            "BlueBaseBlock": np.zeros((2, 2), dtype=np.float64) if blue_pads is None else np.asarray(blue_pads, dtype=np.float64),
            "RedCubeMid": np.zeros((2, 2), dtype=np.float64) if red_pads is None else np.asarray(red_pads, dtype=np.float64),
            "GreenCubeTop": np.zeros((2, 2), dtype=np.float64) if green_pads is None else np.asarray(green_pads, dtype=np.float64),
        },
        pair_forces=pf,
        contacts=contacts,
        wrist_cam_clearance_m=np.asarray(cam_clr, dtype=np.float64),
    )


def _safe_active_q(side: str) -> np.ndarray:
    """Return calibrated non-home pose (unfold_via, 50.4 deg from home, 170+ mm clear)."""
    emb = canonical_so101_embodiment()
    home = home_pose_q_2x6("folded_home_v1").copy()
    via = np.asarray(emb.unfold_via_rad[:5], dtype=np.float64)
    if side in ("left", "both"):
        home[0, :5] = via
        home[0, 5] = 0.348
    if side in ("right", "both"):
        home[1, :5] = via
        home[1, 5] = 0.371
    return home


def _valid_stage1_tower_state(
    *,
    base_xy: tuple[float, float] = (-0.04, -0.23),
    base_z: float = 0.020,
    base_yaw_deg: float = 0.0,
    base_tilt_deg: float = 0.0,
    source: str = "measured_physics_state",
    green_spawn_side: str = "right",
    left_parked: bool = False,
) -> MeasuredTowerSettleState:
    emb = canonical_so101_embodiment()
    rot = Rotation.from_euler("zx", [base_yaw_deg, base_tilt_deg], degrees=True)
    qx, qy, qz, qw = rot.as_quat().tolist()
    q_l = tuple(float(v) for v in (emb.q_home_left_rad if left_parked else (*emb.unfold_via_rad[:5], 0.348)))
    q_r = tuple(float(v) for v in emb.q_home_right_rad)
    return MeasuredTowerSettleState(
        source=source,
        replan_stage=1,
        t_s=20.0,
        base_pose_xyzw=(base_xy[0], base_xy[1], base_z, qx, qy, qz, qw),
        base_lin_vel_mps=(0.0, 0.0, 0.0),
        base_ang_vel_rad_s=(0.0, 0.0, 0.0),
        base_table_force_n=0.69,
        max_settled_pad_force_n=0.0,
        settle_dwell_s=0.60,
        min_concurrent_inter_arm_clearance_m=0.14,
        staging_arm="left",
        staging_arm_q_6d=q_l,
        staging_arm_hold_force_n=0.35,
        staging_cube_z_m=0.120,
        retreating_arm_q_6d=q_r,
        requested_target_xy_usd=COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
        green_spawn_side=green_spawn_side,
    )


def _valid_stage2_tower_state(
    *,
    base_xy: tuple[float, float] = (-0.04, -0.23),
    mid_xy: tuple[float, float] = (-0.04, -0.23),
    mid_z: float = 0.060,
    mid_yaw_deg: float = 0.0,
    mid_tilt_deg: float = 0.0,
    green_spawn_side: str = "right",
    right_parked: bool = False,
) -> MeasuredTowerSettleState:
    emb = canonical_so101_embodiment()
    rot_m = Rotation.from_euler("zx", [mid_yaw_deg, mid_tilt_deg], degrees=True)
    mqx, mqy, mqz, mqw = rot_m.as_quat().tolist()
    q_r = tuple(float(v) for v in (emb.q_home_right_rad if right_parked else (*emb.unfold_via_rad[:5], 0.371)))
    q_l = tuple(float(v) for v in (*emb.unfold_via_rad[:5], 0.7854))
    return MeasuredTowerSettleState(
        source="measured_physics_state",
        replan_stage=2,
        t_s=38.0,
        base_pose_xyzw=(base_xy[0], base_xy[1], 0.020, 0.0, 0.0, 0.0, 1.0),
        base_lin_vel_mps=(0.0, 0.0, 0.0),
        base_ang_vel_rad_s=(0.0, 0.0, 0.0),
        base_table_force_n=1.18,
        mid_pose_xyzw=(mid_xy[0], mid_xy[1], mid_z, mqx, mqy, mqz, mqw),
        mid_lin_vel_mps=(0.0, 0.0, 0.0),
        mid_ang_vel_rad_s=(0.0, 0.0, 0.0),
        mid_base_force_n=0.49,
        mid_table_force_n=0.0,
        max_settled_pad_force_n=0.0,
        settle_dwell_s=0.60,
        min_concurrent_inter_arm_clearance_m=0.14,
        staging_arm="right",
        staging_arm_q_6d=q_r,
        staging_arm_hold_force_n=0.35,
        staging_cube_z_m=0.145,
        retreating_arm_q_6d=q_l,
        requested_target_xy_usd=COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
        green_spawn_side=green_spawn_side,
    )


def _run_synthetic_concurrent_3stage_episode(
    ev: CooperativeBimanualStackTaskEvaluator,
    *,
    b1_drift_xy: tuple[float, float] = (0.0006, 0.0),
    b2_drift_xy: tuple[float, float] = (0.0005, 0.0),
    b2_drift_z: float = 0.0,
    b2_drift_ang_deg: float = 0.0,
    fail_stage1_park_left: bool = False,
    fail_stage2_park_right: bool = False,
    fail_missing_top_support: bool = False,
    fail_tilt_top_deg: float = 0.0,
    fail_misalign_top_xy_m: float = 0.0,
) -> dict[str, Any]:
    home = home_pose_q_2x6("folded_home_v1")
    q_both = _safe_active_q("both")
    q_left_only = _safe_active_q("left")
    q_right_only = _safe_active_q("right")

    blue_init = (*COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.020)
    red_init = (*COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.020)
    green_init = (*COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD, 0.020)
    base_placed = (-0.038, -0.231, 0.020)
    mid_stacked = (-0.037, -0.231, 0.060)
    top_stacked = (-0.037 + fail_misalign_top_xy_m, -0.231, 0.100)

    r_grip = np.array([[0.0, 0.0], [0.4, 0.4]], dtype=np.float64)
    l_grip = np.array([[0.4, 0.4], [0.0, 0.0]], dtype=np.float64)
    dt = 1.0 / 60.0
    t = 0.0

    ev.reset(
        _make_frame(t, blue_xyz=blue_init, red_xyz=red_init, green_xyz=green_init, q=home),
        COOP_BIMANUAL_NOMINAL_BLUE_XY_USD,
        COOP_BIMANUAL_NOMINAL_RED_XY_USD,
        COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
        COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
    )

    def _tick(**kw: Any) -> MultiObjectFrame:
        nonlocal t
        t += dt
        fr = _make_frame(t, **kw)
        ev.update(fr)
        return fr

    # Stage 1: Right lifts BlueBaseBlock while Left concurrently lifts & pre-stages RedCubeMid!
    for _ in range(34):
        if fail_stage1_park_left:
            _tick(
                blue_xyz=(0.34, -0.10, 0.090),
                red_xyz=red_init,
                green_xyz=green_init,
                q=q_right_only,
                blue_pads=r_grip,
                pair_forces={("RedCubeMid", "Table"): 0.49, ("GreenCubeTop", "Table"): 0.49},
            )
        else:
            _tick(
                blue_xyz=(0.34, -0.10, 0.090),
                red_xyz=(-0.34, -0.10, 0.115),
                green_xyz=green_init,
                q=q_both,
                blue_pads=r_grip,
                red_pads=l_grip,
                pair_forces={("GreenCubeTop", "Table"): 0.49},
            )

    # Right places BlueBaseBlock and settles, then returns home while Left holds RedCubeMid pre-staged.
    s1_settle_ticks = 66 if fail_stage1_park_left else 34
    for _ in range(s1_settle_ticks):
        if fail_stage1_park_left:
            _tick(blue_xyz=base_placed, red_xyz=red_init, green_xyz=green_init, q=home)
        else:
            _tick(
                blue_xyz=base_placed,
                red_xyz=(-0.34, -0.10, 0.115),
                green_xyz=green_init,
                q=q_left_only,
                red_pads=l_grip,
                pair_forces={("BlueBaseBlock", "Table"): 0.69, ("GreenCubeTop", "Table"): 0.49},
            )
    if fail_stage1_park_left:
        return {"t": t}

    assert ev.flags["boundary1_base_settled"] is True
    # Boundary 1 revalidation with controlled drift
    b1_xy_fresh = (base_placed[0] + b1_drift_xy[0], base_placed[1] + b1_drift_xy[1], base_placed[2])
    b1_frame = _make_frame(
        t,
        blue_xyz=b1_xy_fresh,
        red_xyz=(-0.34, -0.10, 0.115),
        green_xyz=green_init,
        q=q_left_only,
        red_pads=l_grip,
        pair_forces={("BlueBaseBlock", "Table"): 0.69, ("GreenCubeTop", "Table"): 0.49},
    )
    mb1 = ev.revalidate_boundary1_at_replan(b1_frame, boundary_tick=25)

    # Stage 2: Left stacks RedCubeMid onto BlueBaseBlock while Right concurrently grasps & lifts GreenCubeTop!
    s2_settle_ticks = 66 if fail_stage2_park_right else 34
    for _ in range(s2_settle_ticks):
        if fail_stage2_park_right:
            _tick(
                blue_xyz=b1_xy_fresh,
                red_xyz=mid_stacked,
                green_xyz=green_init,
                q=home,
                pair_forces={
                    ("BlueBaseBlock", "Table"): 1.18,
                    ("RedCubeMid", "BlueBaseBlock"): 0.49,
                    ("GreenCubeTop", "Table"): 0.49,
                },
            )
        else:
            _tick(
                blue_xyz=b1_xy_fresh,
                red_xyz=mid_stacked,
                green_xyz=(0.26, -0.04, 0.145),
                q=q_both,
                green_pads=r_grip,
                pair_forces={("BlueBaseBlock", "Table"): 1.18, ("RedCubeMid", "BlueBaseBlock"): 0.49},
            )
    if fail_stage2_park_right:
        return {"t": t, "mb1": mb1}

    assert ev.flags["boundary2_mid_settled"] is True
    # Boundary 2 revalidation with controlled drift
    m2_rot = Rotation.from_euler("x", b2_drift_ang_deg, degrees=True).as_quat()
    m2_wxyz = (float(m2_rot[3]), float(m2_rot[0]), float(m2_rot[1]), float(m2_rot[2]))
    m2_fresh = (mid_stacked[0] + b2_drift_xy[0], mid_stacked[1] + b2_drift_xy[1], mid_stacked[2] + b2_drift_z)
    b2_frame = _make_frame(
        t,
        blue_xyz=b1_xy_fresh,
        red_xyz=m2_fresh,
        green_xyz=(0.26, -0.04, 0.145),
        red_wxyz=m2_wxyz,
        q=q_both,
        green_pads=r_grip,
        pair_forces={("BlueBaseBlock", "Table"): 1.18, ("RedCubeMid", "BlueBaseBlock"): 0.49},
    )
    mb2 = ev.revalidate_boundary2_at_replan(b2_frame, boundary_tick=50)

    # Stage 3: Right stacks GreenCubeTop onto RedCubeMid, dual-arm retreat & 3-cube settle dwell!
    top_rot = Rotation.from_euler("x", fail_tilt_top_deg, degrees=True).as_quat()
    top_wxyz = (float(top_rot[3]), float(top_rot[0]), float(top_rot[1]), float(top_rot[2]))
    pf_tower3 = {
        ("BlueBaseBlock", "Table"): 1.67,
        ("RedCubeMid", "BlueBaseBlock"): 0.98,
        ("GreenCubeTop", "RedCubeMid"): 0.0 if fail_missing_top_support else 0.49,
    }
    for _ in range(34):
        _tick(
            blue_xyz=b1_xy_fresh,
            red_xyz=m2_fresh,
            green_xyz=top_stacked,
            green_wxyz=top_wxyz,
            q=q_both,
            pair_forces=pf_tower3,
        )
    for _ in range(64):
        _tick(
            blue_xyz=b1_xy_fresh,
            red_xyz=m2_fresh,
            green_xyz=top_stacked,
            green_wxyz=top_wxyz,
            q=home,
            pair_forces=pf_tower3,
        )
    return {"t": t, "mb1": mb1, "mb2": mb2}


def _build_valid_stage1_record(tmp_path: Path, *, seed: int = 970400) -> tuple[dict[str, Any], dict[str, Any], dict[str, bool], Path]:
    emb = canonical_so101_embodiment()
    home12 = np.asarray(np.r_[emb.q_home_left_rad, emb.q_home_right_rad], dtype=np.float64)
    via_l = np.r_[emb.unfold_via_rad[:5], 0.348]
    via_r = np.r_[emb.unfold_via_rad[:5], 0.371]
    via_l_open = np.r_[emb.unfold_via_rad[:5], 0.7854]

    bt1, bt2, t_steps = 30, 60, 100
    q20 = np.tile(home12[None, :], (t_steps, 1))
    # Stage 1 [0:30]: concurrent active arms, then Right home + Left pre-staged at bt1
    q20[5:22, :6] = via_l
    q20[5:22, 6:] = via_r
    q20[22 : bt1 + 1, :6] = via_l
    q20[22 : bt1 + 1, 6:] = home12[6:]
    # Stage 2 [30:60]: concurrent active arms, ending Left standby + Right pre-staged at bt2
    q20[bt1 + 1 : bt2 + 1, :6] = via_l_open
    q20[bt1 + 1 : bt2 + 1, 6:] = via_r
    # Stage 3 [60:100]: Right places, dual retreat, terminal >= 25 ticks at folded home
    q20[bt2 + 1 : 72, :6] = via_l_open
    q20[bt2 + 1 : 72, 6:] = via_r
    q20[72:, :] = home12

    a12 = q20.astype(np.float32)
    p2_f64 = np.ascontiguousarray(q20[bt1:bt2], dtype=np.float64)
    p3_f64 = np.ascontiguousarray(q20[bt2:], dtype=np.float64)
    p2_sha = compute_phase2_tape_sha256(p2_f64)
    p3_sha = compute_phase2_tape_sha256(p3_f64)

    objs = np.zeros((t_steps, 3, 13), dtype=np.float64)
    # BlueBaseBlock
    objs[:, 0, :3] = (-0.038, -0.231, 0.020)
    objs[:, 0, 6] = 1.0
    # RedCubeMid
    objs[:bt1 + 1, 1, :3] = (-0.34, -0.10, 0.115)
    objs[bt1 + 1 :, 1, :3] = (-0.037, -0.231, 0.060)
    objs[:, 1, 6] = 1.0
    # GreenCubeTop
    objs[:bt2 + 1, 2, :3] = (0.26, -0.04, 0.145)
    objs[bt2 + 1 :, 2, :3] = (-0.037, -0.231, 0.100)
    objs[:, 2, 6] = 1.0

    ts = np.arange(t_steps, dtype=np.float64) / 20.0
    phases = np.array(["stage1_concurrent_active"] * t_steps, dtype=object)
    phases[bt1:bt2] = "stage2_mid_stacked_settled"
    phases[bt2:72] = "tower3_stacked_settled"
    phases[72:] = "tower3_home_settled"

    mb1 = MeasuredTowerSettleState(
        source="measured_physics_state",
        replan_stage=1,
        t_s=float(ts[bt1]),
        base_pose_xyzw=tuple(float(v) for v in objs[bt1, 0, :7]),
        base_lin_vel_mps=(0.0, 0.0, 0.0),
        base_ang_vel_rad_s=(0.0, 0.0, 0.0),
        base_table_force_n=0.69,
        max_settled_pad_force_n=0.0,
        settle_dwell_s=0.60,
        min_concurrent_inter_arm_clearance_m=0.14,
        staging_arm="left",
        staging_arm_q_6d=tuple(float(v) for v in q20[bt1, :6]),
        staging_arm_hold_force_n=0.35,
        staging_cube_z_m=0.115,
        retreating_arm_q_6d=tuple(float(v) for v in q20[bt1, 6:]),
        requested_target_xy_usd=COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
        green_spawn_side="right",
    )
    mb2 = MeasuredTowerSettleState(
        source="measured_physics_state",
        replan_stage=2,
        t_s=float(ts[bt2]),
        base_pose_xyzw=tuple(float(v) for v in objs[bt2, 0, :7]),
        base_lin_vel_mps=(0.0, 0.0, 0.0),
        base_ang_vel_rad_s=(0.0, 0.0, 0.0),
        base_table_force_n=1.18,
        mid_pose_xyzw=tuple(float(v) for v in objs[bt2, 1, :7]),
        mid_lin_vel_mps=(0.0, 0.0, 0.0),
        mid_ang_vel_rad_s=(0.0, 0.0, 0.0),
        mid_base_force_n=0.49,
        mid_table_force_n=0.0,
        max_settled_pad_force_n=0.0,
        settle_dwell_s=0.60,
        min_concurrent_inter_arm_clearance_m=0.14,
        staging_arm="right",
        staging_arm_q_6d=tuple(float(v) for v in q20[bt2, 6:]),
        staging_arm_hold_force_n=0.35,
        staging_cube_z_m=0.145,
        retreating_arm_q_6d=tuple(float(v) for v in q20[bt2, :6]),
        requested_target_xy_usd=COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
        green_spawn_side="right",
    )

    npz_p = tmp_path / f"coop_bimanual_seed{seed}_cert.npz"
    np.savez_compressed(
        npz_p,
        q_20hz=q20.astype(np.float32),
        qd_20hz=np.zeros((t_steps, 12), dtype=np.float32),
        objects_20hz_xyzw=objs.astype(np.float32),
        object_names=np.asarray(list(COOP_BIMANUAL_DYNAMIC_PRIMS)),
        actions_12=a12,
        phases=phases.astype(str),
        timestamps=ts.astype(np.float32),
        replan1_boundary_tick=np.asarray(bt1, dtype=np.int64),
        replan1_boundary_t_s=np.asarray(float(ts[bt1]), dtype=np.float64),
        replan1_boundary_base_state_xyzw=np.asarray(objs[bt1, 0], dtype=np.float64),
        replan1_boundary_q_12=np.asarray(q20[bt1], dtype=np.float64),
        replan1_boundary_forces=np.array([0.69, 0.0, 0.35, 0.04], dtype=np.float64),
        phase2_replanned_actions_12_f64=p2_f64,
        replan2_boundary_tick=np.asarray(bt2, dtype=np.int64),
        replan2_boundary_t_s=np.asarray(float(ts[bt2]), dtype=np.float64),
        replan2_boundary_base_state_xyzw=np.asarray(objs[bt2, 0], dtype=np.float64),
        replan2_boundary_mid_state_xyzw=np.asarray(objs[bt2, 1], dtype=np.float64),
        replan2_boundary_q_12=np.asarray(q20[bt2], dtype=np.float64),
        replan2_boundary_forces=np.array([1.18, 0.49, 0.0, 0.35, 0.04], dtype=np.float64),
        phase3_replanned_actions_12_f64=p3_f64,
    )
    npz_sha = hashlib.sha256(npz_p.read_bytes()).hexdigest()

    record = {
        "category": "randomized",
        "seed": seed,
        "cert_npz_path": str(npz_p),
        "cert_npz_sha256": npz_sha,
        "steps_executed": t_steps,
        "replan1_boundary_tick": bt1,
        "phase2_ticks": bt2 - bt1,
        "phase2_motion_sha256": p2_sha,
        "replan2_boundary_tick": bt2,
        "phase3_ticks": t_steps - bt2,
        "phase3_motion_sha256": p3_sha,
    }
    summary = {
        "reset_verified": True,
        "terminal_phase": "tower3_home_settled",
        "camera_clearance_verified": True,
        "collision_violations": 0,
        "min_concurrent_inter_arm_clearance_m": 0.14,
        "measured_boundary1_state": mb1.to_dict(),
        "replan1_boundary_tick": bt1,
        "replan1_boundary_revalidated": True,
        "phase2_replan": {
            "replan_stage": 1,
            "replan_triggered": True,
            "replan_from_measured_tower": True,
            "used_measured_pose": True,
            "replan_boundary_tick": bt1,
            "replan_boundary_revalidated": True,
            "phase_motion_sha256": p2_sha,
            "phase_ticks": bt2 - bt1,
            "phase_tape_dtype": "float64",
            "latch_to_replan_drift": {"xy_m": 0.0005, "z_m": 0.0002, "ang_deg": 0.3},
        },
        "measured_boundary2_state": mb2.to_dict(),
        "replan2_boundary_tick": bt2,
        "replan2_boundary_revalidated": True,
        "phase3_replan": {
            "replan_stage": 2,
            "replan_triggered": True,
            "replan_from_measured_tower": True,
            "used_measured_pose": True,
            "replan_boundary_tick": bt2,
            "replan_boundary_revalidated": True,
            "phase_motion_sha256": p3_sha,
            "phase_ticks": t_steps - bt2,
            "phase_tape_dtype": "float64",
            "latch_to_replan_drift": {"xy_m": 0.0004, "z_m": 0.0001, "ang_deg": 0.2},
        },
    }
    flags = {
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
    return record, summary, flags, npz_p


# ---------------------------------------------------------------------------
# Positive Tests
# ---------------------------------------------------------------------------


def test_task_spec_qualification_yaml_and_fresh_seed_pool() -> None:
    spec = build_cooperative_stack_bimanual_task_spec()
    assert spec.task_id == COOP_BIMANUAL_TASK_ID
    assert spec.default_generator_id == COOP_BIMANUAL_GENERATOR_ID
    assert COOP_BIMANUAL_QUALIFICATION.status == "unqualified"
    assert COOP_BIMANUAL_QUALIFICATION.gpu_physics_qualified is False
    assert COOP_BIMANUAL_QUALIFICATION.gpu_render_qualified is False
    assert COOP_BIMANUAL_QUALIFICATION.sim2real_qualified is False
    assert spec.qualification == COOP_BIMANUAL_QUALIFICATION

    cfg = load_factory_config(EXAMPLE_YAML)
    assert cfg.task_id == COOP_BIMANUAL_TASK_ID
    assert cfg.generator_id == COOP_BIMANUAL_GENERATOR_ID
    assert cfg.allow_unqualified is True
    assert 970400 <= cfg.seed_base <= 970499

    # Fresh disjoint pool 970400..970499 must have zero conflicts; reserved seeds must be rejected.
    assert check_seed_pool_conflicts(list(range(970400, 970500)), purpose="fresh_generation")["ok"] is True
    assert check_seed_pool_conflicts([5000], purpose="fresh_generation")["ok"] is False
    assert check_seed_pool_conflicts([940000], purpose="fresh_generation")["ok"] is False


def test_generator_multi_seed_concurrent_both_modes_970400_to_970404() -> None:
    task = build_cooperative_stack_bimanual_task_spec()
    emb = canonical_so101_embodiment()
    gen = CooperativeBimanualStackGenerator()

    seen_sides: set[str] = set()
    for seed in range(970400, 970405):
        cat = "nominal" if seed == 970400 else "randomized"
        art = gen.plan_episode(task, emb, seed, category=cat)
        assert art.eligible is True
        assert art.cpu_gates_passed is True
        assert art.qualification_status == "unqualified"
        assert art.stage1_handoff_supported is True
        assert art.joint_targets_12d.shape[1] == 12
        assert 0 < art.joint_targets_12d.shape[0] <= task.max_plan_steps

        rep = art.clearance_report
        assert rep["concurrent_stage1_ticks"] >= 20
        assert rep["concurrent_stage2_ticks"] >= 20
        assert rep["min_concurrent_inter_arm_mm"] >= 25.0
        assert rep["min_inter_arm_mm"] >= 14.0
        assert rep["min_gripper_table_mm"] >= 9.1
        assert rep["min_camera_table_mm"] >= 15.0
        assert rep["blue_pickup_full_audit"]["min_full_approach_margin_mm"] >= 1.0
        assert rep["red_pickup_full_audit"]["min_full_approach_margin_mm"] >= 1.0
        assert rep["green_pickup_full_audit"]["min_full_approach_margin_mm"] >= 1.0
        assert rep["mid_stack_xy_error_mm"] <= 4.0
        assert rep["top_stack_xy_error_mm"] <= 4.0
        seen_sides.add(art.scene_params["green_spawn_side"])

    # Verify BOTH right-side direct pickup AND left-side cross-side handover occurred!
    assert seen_sides == {"right", "left"}


def test_both_online_replans_perturbed_measured_poses_and_sha_parity() -> None:
    emb = canonical_so101_embodiment()

    # Boundary 1 online replan: nominal vs perturbed (+4 mm XY, +5 deg yaw on BlueBaseBlock)
    b1_nom = _valid_stage1_tower_state(base_xy=(-0.040, -0.230), base_yaw_deg=0.0)
    b1_pert = _valid_stage1_tower_state(base_xy=(-0.036, -0.226), base_yaw_deg=5.0)

    r1_nom = replan_mid_stack_from_measured_base(
        measured_tower=b1_nom,
        red_cube_xy_usd=COOP_BIMANUAL_NOMINAL_RED_XY_USD,
        red_cube_yaw_deg=0.0,
        green_cube_xy_usd=COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
        green_cube_yaw_deg=0.0,
        embodiment=emb,
        seed=970400,
        stage1_steps_executed=580,
    )
    r1_pert = replan_mid_stack_from_measured_base(
        measured_tower=b1_pert,
        red_cube_xy_usd=COOP_BIMANUAL_NOMINAL_RED_XY_USD,
        red_cube_yaw_deg=0.0,
        green_cube_xy_usd=COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
        green_cube_yaw_deg=0.0,
        embodiment=emb,
        seed=970400,
        stage1_steps_executed=580,
    )
    assert r1_pert.used_measured_pose is True
    assert r1_pert.replan_from_measured_tower is True
    assert r1_pert.phase_tape_12d.dtype == np.float64
    assert r1_pert.phase_motion_sha256 == compute_phase2_tape_sha256(r1_pert.phase_tape_12d)
    assert r1_pert.phase_motion_sha256 != r1_nom.phase_motion_sha256
    assert r1_pert.min_concurrent_inter_arm_mm >= 25.0
    assert r1_pert.concurrent_dual_arm_ticks >= 20
    assert r1_pert.clearance_report["stack_xy_error_mm"] <= 4.0

    # Boundary 2 online replan: nominal vs perturbed (+3 mm XY, -4 deg yaw on RedCubeMid over shifted base)
    b2_nom = _valid_stage2_tower_state(base_xy=(-0.040, -0.230), mid_xy=(-0.040, -0.230), mid_yaw_deg=0.0)
    b2_pert = _valid_stage2_tower_state(base_xy=(-0.036, -0.226), mid_xy=(-0.033, -0.224), mid_yaw_deg=-4.0)

    r2_nom = replan_top_stack_from_measured_mid(
        measured_tower=b2_nom,
        green_cube_xy_usd=COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
        green_cube_yaw_deg=0.0,
        embodiment=emb,
        seed=970400,
        prior_steps_executed=930,
    )
    r2_pert = replan_top_stack_from_measured_mid(
        measured_tower=b2_pert,
        green_cube_xy_usd=COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
        green_cube_yaw_deg=0.0,
        embodiment=emb,
        seed=970400,
        prior_steps_executed=930,
    )
    assert r2_pert.used_measured_pose is True
    assert r2_pert.replan_from_measured_tower is True
    assert r2_pert.phase_tape_12d.dtype == np.float64
    assert r2_pert.phase_motion_sha256 == compute_phase2_tape_sha256(r2_pert.phase_tape_12d)
    assert r2_pert.phase_motion_sha256 != r2_nom.phase_motion_sha256
    assert r2_pert.min_concurrent_inter_arm_mm >= 25.0
    assert r2_pert.clearance_report["stack_xy_error_mm"] <= 4.0

    # Cross-side handover perturbed Boundary 2 replan!
    b2_ho = _valid_stage2_tower_state(
        base_xy=(-0.037, -0.228), mid_xy=(-0.034, -0.226), mid_yaw_deg=3.0, green_spawn_side="left"
    )
    r2_ho = replan_top_stack_from_measured_mid(
        measured_tower=b2_ho,
        green_cube_xy_usd=COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD,
        green_cube_yaw_deg=0.0,
        green_spawn_side="left",
        embodiment=emb,
        seed=970401,
        prior_steps_executed=1300,
    )
    assert r2_ho.cross_side_handover_used is True
    assert r2_ho.min_concurrent_inter_arm_mm >= 25.0
    assert r2_ho.clearance_report["stack_xy_error_mm"] <= 4.0


@pytest.mark.sim_deps
def test_native_scene_builder_and_stage1_record_validator_positive(tmp_path: Path) -> None:
    ns_r = build_cooperative_bimanual_stack_native_scene_cfg(
        physics_backend="ov_physx",
        renderer_variant="ovrtx_pathtraced",
        num_envs=1,
        enable_cameras=True,
        enable_contacts=True,
        scene_overrides={
            "blue_cube_xy_usd": [0.344, -0.096],
            "red_cube_xy_usd": [-0.336, -0.104],
            "green_cube_xy_usd": [0.264, -0.036],
            "stack_target_xy_usd": [-0.038, -0.228],
        },
    )
    assert type(ns_r.scene).__name__ == "CooperativeBimanualStackSceneCfg"
    assert ns_r.canonical_qualified is False
    assert ns_r.dynamic_prims == COOP_BIMANUAL_DYNAMIC_PRIMS
    assert ns_r.static_prims == COOP_BIMANUAL_STATIC_PRIMS
    assert len(ns_r.contact_bindings) == 17  # 14 robot links + 3 dynamic cubes
    assert validate_task_contact_graph(ns_r.contact_bindings, COOP_BIMANUAL_DYNAMIC_PRIMS, COOP_BIMANUAL_STATIC_PRIMS) == 153
    assert ns_r.scene.blue_base_block.init_state.pos == pytest.approx((0.344, -0.096, 0.020))
    assert ns_r.scene.red_cube_mid.init_state.pos == pytest.approx((-0.336, -0.104, 0.020))
    assert ns_r.scene.green_cube_top.init_state.pos == pytest.approx((0.264, -0.036, 0.020))

    ns_l = build_cooperative_bimanual_stack_native_scene_cfg(
        physics_backend="ov_physx",
        enable_cameras=False,
        scene_overrides={"green_spawn_side": "left"},
    )
    assert ns_l.green_spawn_side == "left"
    assert ns_l.scene.green_cube_top.init_state.pos == pytest.approx((*COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD, 0.020))

    rec, summ, flags, _ = _build_valid_stage1_record(tmp_path, seed=970400)
    out = validate_cooperative_bimanual_stage1_record(rec, summ, strict_flags=flags)
    assert out["ok"] is True
    assert out["replan1_boundary_tick"] == 30
    assert out["replan2_boundary_tick"] == 60
    assert out["stage1_concurrent_ticks"] >= 5
    assert out["stage2_concurrent_ticks"] >= 5


def test_evaluator_positive_concurrent_dual_replan_episode() -> None:
    emb = canonical_so101_embodiment()
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)
    ev = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    res = _run_synthetic_concurrent_3stage_episode(ev, b1_drift_xy=(0.0008, 0.0), b2_drift_xy=(0.0005, 0.0))
    assert ev.success is True, f"Unexpected failure: {ev.failure}, flags={ev.flags}"
    assert ev.failure is None
    assert all(ev.flags.values())
    summ = ev.summary()
    assert summ["terminal_phase"] == "tower3_home_settled"
    assert summ["camera_clearance_verified"] is True
    assert summ["replan1_boundary_revalidated"] is True
    assert summ["replan2_boundary_revalidated"] is True
    assert summ["min_concurrent_inter_arm_clearance_m"] >= 0.025
    assert res["mb1"].base_pose_xyzw[0] == pytest.approx(-0.0372)
    assert res["mb2"].mid_pose_xyzw[0] == pytest.approx(-0.0365)


# ---------------------------------------------------------------------------
# Negative Tests (Fail-Closed Guards)
# ---------------------------------------------------------------------------


def test_negative_stale_measured_pose_drift_rejected_at_both_boundaries() -> None:
    emb = canonical_so101_embodiment()
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)

    # Boundary 1 stale XY drift (> 2.0 mm: 3.5 mm!) rejected
    ev1 = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    with pytest.raises(ValueError, match="stale_measured_base_drifted_before_replan1"):
        _run_synthetic_concurrent_3stage_episode(ev1, b1_drift_xy=(0.0035, 0.0))

    # Boundary 2 stale XY drift (> 2.0 mm: 3.0 mm!) rejected
    ev2 = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    with pytest.raises(ValueError, match="stale_measured_mid_tower_drifted_before_replan2"):
        _run_synthetic_concurrent_3stage_episode(ev2, b2_drift_xy=(0.0030, 0.0))

    # Boundary 2 stale Z drift (> 1.0 mm: 1.5 mm!) rejected
    ev3 = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    with pytest.raises(ValueError, match="stale_measured_mid_tower_drifted_before_replan2"):
        _run_synthetic_concurrent_3stage_episode(ev3, b2_drift_z=0.0015)

    # Boundary 2 stale angular drift (> 2.0 deg: 3.5 deg!) rejected
    ev4 = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    with pytest.raises(ValueError, match="stale_measured_mid_tower_drifted_before_replan2"):
        _run_synthetic_concurrent_3stage_episode(ev4, b2_drift_ang_deg=3.5)


def test_negative_non_concurrent_single_arm_parked_rejected(tmp_path: Path) -> None:
    emb = canonical_so101_embodiment()
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)

    # 1. Evaluator rejects Stage 1 when Left arm stays parked at home
    ev1 = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    _run_synthetic_concurrent_3stage_episode(ev1, fail_stage1_park_left=True)
    assert ev1.success is False
    assert ev1.failure == "non_concurrent_stage1_left_parked"

    # 2. Evaluator rejects Stage 2 when Right arm stays parked at home
    ev2 = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    _run_synthetic_concurrent_3stage_episode(ev2, fail_stage2_park_right=True)
    assert ev2.success is False
    assert ev2.failure == "non_concurrent_stage2_right_parked"

    # 3. MeasuredTowerSettleState rejects parked staging arm at BOTH stages
    with pytest.raises(ValueError, match="Non-concurrent staging arm"):
        _valid_stage1_tower_state(left_parked=True).validate()
    with pytest.raises(ValueError, match="Non-concurrent staging arm"):
        _valid_stage2_tower_state(right_parked=True).validate()

    # 4. Stage 1 validator rejects NPZ where Stage 1 left arm stayed parked
    rec, summ, flags, npz_p = _build_valid_stage1_record(tmp_path, seed=970405)
    with np.load(npz_p, allow_pickle=False) as d:
        arrs = {k: d[k].copy() for k in d.files}
    arrs["q_20hz"][:30, :6] = np.asarray(emb.q_home_left_rad, dtype=np.float32)
    np.savez_compressed(npz_p, **arrs)
    rec["cert_npz_sha256"] = hashlib.sha256(npz_p.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Non-concurrent Stage 1"):
        validate_cooperative_bimanual_stage1_record(rec, summ, strict_flags=flags)


def test_negative_mutated_boundary_phase_sha_and_suffix_mismatch_rejected(tmp_path: Path) -> None:
    # 1. Mutated phase2_motion_sha256 rejected
    d1 = tmp_path / "sha_mut"
    d1.mkdir()
    rec1, summ1, flags1, _ = _build_valid_stage1_record(d1, seed=970406)
    bad_sha = hashlib.sha256(b"tampered-tape").hexdigest()
    rec1["phase2_motion_sha256"] = bad_sha
    summ1["phase2_replan"]["phase_motion_sha256"] = bad_sha
    with pytest.raises(ValueError, match="phase2_motion_sha256 mismatch"):
        validate_cooperative_bimanual_stage1_record(rec1, summ1, strict_flags=flags1)

    # 2. Mutated phase3 float64 tape + recomputed SHA while actions_12 suffix unchanged -> rejected!
    d2 = tmp_path / "suffix_mut"
    d2.mkdir()
    rec2, summ2, flags2, npz2 = _build_valid_stage1_record(d2, seed=970407)
    with np.load(npz2, allow_pickle=False) as d:
        arrs2 = {k: d[k].copy() for k in d.files}
    arrs2["phase3_replanned_actions_12_f64"][5, 6] += 0.05
    new_p3_sha = compute_phase2_tape_sha256(arrs2["phase3_replanned_actions_12_f64"])
    np.savez_compressed(npz2, **arrs2)
    rec2["cert_npz_sha256"] = hashlib.sha256(npz2.read_bytes()).hexdigest()
    rec2["phase3_motion_sha256"] = new_p3_sha
    summ2["phase3_replan"]["phase_motion_sha256"] = new_p3_sha
    with pytest.raises(ValueError, match="actions_12"):
        validate_cooperative_bimanual_stage1_record(rec2, summ2, strict_flags=flags2)

    # 3. Mutated Boundary 2 mid state snapshot mismatched vs objects_20hz_xyzw -> rejected!
    d3 = tmp_path / "boundary_mut"
    d3.mkdir()
    rec3, summ3, flags3, npz3 = _build_valid_stage1_record(d3, seed=970408)
    with np.load(npz3, allow_pickle=False) as d:
        arrs3 = {k: d[k].copy() for k in d.files}
    arrs3["replan2_boundary_mid_state_xyzw"][0] += 0.005
    np.savez_compressed(npz3, **arrs3)
    rec3["cert_npz_sha256"] = hashlib.sha256(npz3.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="replan2_boundary_mid_state_xyzw"):
        validate_cooperative_bimanual_stage1_record(rec3, summ3, strict_flags=flags3)

    # 4. Mutated Boundary 1 tick rejected!
    d4 = tmp_path / "tick_mut"
    d4.mkdir()
    rec4, summ4, flags4, _ = _build_valid_stage1_record(d4, seed=970409)
    rec4["replan1_boundary_tick"] = 31
    with pytest.raises(ValueError, match="replan1_boundary_tick"):
        validate_cooperative_bimanual_stage1_record(rec4, summ4, strict_flags=flags4)


def test_negative_collapsed_tilted_misaligned_and_missing_support_force_rejected() -> None:
    emb = canonical_so101_embodiment()
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)

    # 1. Missing support force on GreenCubeTop <-> RedCubeMid rejected
    ev_sup = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    _run_synthetic_concurrent_3stage_episode(ev_sup, fail_missing_top_support=True)
    assert ev_sup.success is False
    assert ev_sup.failure == "missing_support_force:tower3"

    # 2. Tilted top cube (22 deg > 15 deg) rejected
    ev_tilt = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    _run_synthetic_concurrent_3stage_episode(ev_tilt, fail_tilt_top_deg=22.0)
    assert ev_tilt.success is False
    assert ev_tilt.flags["tower3_stacked_settled"] is False

    # 3. Misaligned top cube (25 mm > 18 mm) rejected
    ev_mis = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    _run_synthetic_concurrent_3stage_episode(ev_mis, fail_misalign_top_xy_m=0.025)
    assert ev_mis.success is False
    assert ev_mis.flags["tower3_stacked_settled"] is False

    # 4. Collapsed mid cube in Stage 3 (falls off base to z=0.020) rejected immediately
    ev_col = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    _run_synthetic_concurrent_3stage_episode(ev_col)
    # Also verify direct mid collapse during Stage 3
    ev_col2 = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
    home = home_pose_q_2x6("folded_home_v1")
    q_both = _safe_active_q("both")
    q_left = _safe_active_q("left")
    r_grip = np.array([[0.0, 0.0], [0.4, 0.4]], dtype=np.float64)
    l_grip = np.array([[0.4, 0.4], [0.0, 0.0]], dtype=np.float64)
    dt = 1.0 / 60.0
    t = 0.0
    ev_col2.reset(
        _make_frame(t, blue_xyz=(*COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.020), red_xyz=(*COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.020), green_xyz=(*COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD, 0.020), q=home),
        COOP_BIMANUAL_NOMINAL_BLUE_XY_USD,
        COOP_BIMANUAL_NOMINAL_RED_XY_USD,
        COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
        COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
    )
    for _ in range(34):
        t += dt
        ev_col2.update(_make_frame(t, blue_xyz=(0.34, -0.10, 0.090), red_xyz=(-0.34, -0.10, 0.115), green_xyz=(0.26, -0.04, 0.020), q=q_both, blue_pads=r_grip, red_pads=l_grip, pair_forces={("GreenCubeTop", "Table"): 0.49}))
    for _ in range(34):
        t += dt
        ev_col2.update(_make_frame(t, blue_xyz=(-0.038, -0.231, 0.020), red_xyz=(-0.34, -0.10, 0.115), green_xyz=(0.26, -0.04, 0.020), q=q_left, red_pads=l_grip, pair_forces={("BlueBaseBlock", "Table"): 0.69, ("GreenCubeTop", "Table"): 0.49}))
    for _ in range(34):
        t += dt
        ev_col2.update(_make_frame(t, blue_xyz=(-0.038, -0.231, 0.020), red_xyz=(-0.037, -0.231, 0.060), green_xyz=(0.26, -0.04, 0.145), q=q_both, green_pads=r_grip, pair_forces={("BlueBaseBlock", "Table"): 1.18, ("RedCubeMid", "BlueBaseBlock"): 0.49}))
    assert ev_col2.flags["boundary2_mid_settled"] is True
    t += dt
    ev_col2.update(_make_frame(t, blue_xyz=(-0.038, -0.231, 0.020), red_xyz=(-0.037, -0.231, 0.020), green_xyz=(0.26, -0.04, 0.145), q=q_both, green_pads=r_grip, pair_forces={("BlueBaseBlock", "Table"): 0.69, ("RedCubeMid", "Table"): 0.49}))
    assert ev_col2.failure == "tower_mid_collapsed_stage3"


def test_negative_inter_arm_collision_reserved_seed_and_safety_guards(tmp_path: Path) -> None:
    emb = canonical_so101_embodiment()
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)
    home = home_pose_q_2x6("folded_home_v1")
    dt = 1.0 / 60.0

    def _fresh_ev() -> CooperativeBimanualStackTaskEvaluator:
        ev = CooperativeBimanualStackTaskEvaluator(limits, ADJ_PAIRS)
        ev.reset(
            _make_frame(0.0, blue_xyz=(*COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.020), red_xyz=(*COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.020), green_xyz=(*COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD, 0.020), q=home),
            COOP_BIMANUAL_NOMINAL_BLUE_XY_USD,
            COOP_BIMANUAL_NOMINAL_RED_XY_USD,
            COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
            COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
        )
        return ev

    # 1. Inter-arm collision (both arms reaching inward to the exact same centerline point -> < 14 mm!)
    ev_col = _fresh_ev()
    q_collide = np.array(
        [
            [1.54, -0.58, 1.03, -0.40, 0.0, 0.35],
            [-1.54, -0.58, 1.03, -0.40, 0.0, 0.35],
        ],
        dtype=np.float64,
    )
    ev_col.update(_make_frame(dt, blue_xyz=(*COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.020), red_xyz=(*COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.020), green_xyz=(*COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD, 0.020), q=q_collide))
    assert ev_col.failure in ("inter_arm_collision", "concurrent_inter_arm_clearance_violation")

    # 2. Identity TCP / uncalibrated kinematics rejected
    ev_id = _fresh_ev()
    ev_id.update(_make_frame(dt, blue_xyz=(*COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.020), red_xyz=(*COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.020), green_xyz=(*COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD, 0.020), q=home, identity_tcp=True))
    assert ev_id.failure is not None and "placeholder_uncalibrated_kinematics" in ev_id.failure

    # 3. Camera clearance clip (< 15 mm) rejected
    ev_cam = _fresh_ev()
    ev_cam.update(_make_frame(dt, blue_xyz=(*COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.020), red_xyz=(*COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.020), green_xyz=(*COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD, 0.020), q=home, cam_clr=(0.011, 0.04)))
    assert ev_cam.failure == "wrist_camera_clearance_clip"

    # 4. Torque guard violation (> 3.35 Nm) rejected
    ev_tq = _fresh_ev()
    bad_eff = np.zeros((2, 6), dtype=np.float64)
    bad_eff[0, 1] = 4.0
    ev_tq.update(_make_frame(dt, blue_xyz=(*COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.020), red_xyz=(*COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.020), green_xyz=(*COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD, 0.020), q=home, effort=bad_eff))
    assert ev_tq.failure == "actuator_limit"

    # 5. Forbidden inter-arm contact rejected
    ev_fc = _fresh_ev()
    ev_fc.update(_make_frame(dt, blue_xyz=(*COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.020), red_xyz=(*COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.020), green_xyz=(*COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD, 0.020), q=home, contacts=(("left/gripper", "right/gripper", 0.5),)))
    assert ev_fc.failure == "forbidden_contact:left/gripper:right/gripper"

    # 6. Reserved seed rejected in Stage 1 validator
    rec_res, summ_res, flags_res, _ = _build_valid_stage1_record(tmp_path, seed=5000)
    with pytest.raises(ValueError, match="violates 'fresh_generation' policy"):
        validate_cooperative_bimanual_stage1_record(rec_res, summ_res, strict_flags=flags_res)

    # 7. Predicted FK source and invalid overrides rejected
    with pytest.raises(ValueError, match="measured_physics_state"):
        _valid_stage1_tower_state(source="predicted_fk").validate()
    with pytest.raises(ValueError):
        validate_cooperative_bimanual_overrides({"unknown_key": 1})
    with pytest.raises(ValueError):
        validate_cooperative_bimanual_overrides({"stack_target_xy_usd": [0.5, 0.5]})
