"""Second starter task template: single-arm cube stacking (CPU-verified, GPU-unqualified).

Demonstrates authoring a distinct task and replaceable scripted trajectory generator
(RoboTwin-style scripted IK + collision-checked connecting spline synthesis) on the
existing dual SO-101 calibrated embodiment without touching the handover planner or
requiring any MILP handover synchronization events.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.core.geometry import CUBE_EDGE_M, CUBE_MASS_KG, TABLE_POS_M, TABLE_SIZE_M
from bimanual_so101.core.task_contract import M16_CONTROL_HZ
from bimanual_so101.schedulegen.arm_layouts import DEFAULT_ARM_LAYOUT_PRESET
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import sg_xy_to_usd_xy, usd_xy_to_sg_xy
from bimanual_so101.schedulegen.contracts import (
    CAMERA_CUBE_MIN_CLEARANCE_M,
    GRIPPER_HOME_CLOSED_RAD,
    GRIPPER_OPEN_RAD,
    GRIPPER_TABLE_MIN_Z_M,
    LEFT_BASE_XYZ,
    LEFT_GRASP_CLOSED_RAD,
    TABLETOP_CUBE_GRASP_CLOSED_RAD,
    SINGLE_ARM_SOFT_MAX_RAD,
    SINGLE_ARM_SOFT_MIN_RAD,
    WRIST_CAMERA_TABLE_MIN_Z_M,
    SceneConfig,
    make_se3_z,
)
from bimanual_so101.schedulegen.home_poses import HOME_POSE_PRESET_ZERO, validate_home_pose_preset
from bimanual_so101.schedulegen.kinematics import (
    camera_table_clearance,
    camera_to_cube_clearance,
    fixed_finger_cube_top_margin_m,
    forward_kinematics,
    get_active_arm_layout,
    get_arm_base_tf,
    get_arm_base_xyz,
    gripper_table_clearance,
    inter_arm_clearance,
    solve_ik_5dof,
    use_arm_layout,
)
from bimanual_so101.schedulegen.motion_planner import _decimate_dense_path, plan_connecting_segment
from bimanual_so101.schedulegen.skill_extractor import (
    _make_pitched_topdown_tcp,
    adapt_skills_to_scene,
    extract_skill_library,
    fold_cube_yaw_symmetry,
)

from ..contracts import (
    CANONICAL_ARM_LAYOUT,
    CANONICAL_HOME_POSE,
    EmbodimentSpec,
    ExpertPlanArtifact,
    PredicateSpec,
    QualificationRecord,
    SceneObjectSpec,
    SceneSpec,
    SkillStepSpec,
    SyncRuleSpec,
    TaskSpec,
    canonical_so101_embodiment,
    compute_effective_scene_digest,
)

CUBE_STACK_TASK_ID: str = "cube_stack_v1"
CUBE_STACK_GENERATOR_ID: str = "scripted_ik_spline_v1"
ALLOWED_CUBE_STACK_OVERRIDES: frozenset[str] = frozenset(
    {"cube_xy_usd", "base_block_xy_usd", "cube_yaw_deg", "lift_height_m"}
)

NOMINAL_TOP_CUBE_XY_USD: tuple[float, float] = (-0.34, -0.04)
NOMINAL_BASE_BLOCK_XY_USD: tuple[float, float] = (-0.19, -0.04)
STACK_CLEARANCE_TOL_MM = {"gripper_table": 8.5, "camera_table": 15.0, "inter_arm": 14.0}
FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M: float = 0.0010
_PD_SAFE_ARM_RATE = 0.028
_PD_SAFE_JAW_RATE = 0.032

CUBE_STACK_QUALIFICATION = QualificationRecord(
    status="cpu_verified_only",
    cpu_verified=True,
    gpu_physics_qualified=False,
    gpu_render_qualified=False,
    sim2real_qualified=False,
    evidence_summary=(
        "CPU-verified task template and calibrated SO-101 IK + spline planner (0.0-1.5 mm IK "
        "residual, gripper/camera/inter-arm clearance checks, step-delta bounds). Zero live GPU "
        "physics certification or RTX camera render runs have been executed."
    ),
    blockers=(
        "Requires live N=1 OVPhysX certification (stack release stability & right-arm parked check) before Stage 2 rendering.",
        "No live GPU rendering, policy training, or sim-to-real qualification exists.",
    ),
)

_CACHED_R_DOWN: dict[tuple[str, str], np.ndarray] = {}


def validate_cube_stack_overrides(scene_overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate ``cube_stack_v1`` scene overrides before gating or planning."""
    raw = dict(scene_overrides or {})
    unknown = sorted(set(raw) - ALLOWED_CUBE_STACK_OVERRIDES)
    if unknown:
        raise ValueError(f"Unknown scene_overrides for {CUBE_STACK_GENERATOR_ID}: {unknown}")
    out: dict[str, Any] = {}
    for xy_key, x_bounds, y_bounds in (
        ("cube_xy_usd", (-0.50, -0.10), (-0.25, 0.25)),
        ("base_block_xy_usd", (-0.45, -0.05), (-0.25, 0.25)),
    ):
        if xy_key in raw:
            val = raw[xy_key]
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                raise ValueError(f"Override {xy_key!r} must be a 2-element [x, y] list/tuple, got {val!r}")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in val):
                raise ValueError(f"Override {xy_key!r} entries must be finite numbers, got {val!r}")
            fx, fy = float(val[0]), float(val[1])
            if not (x_bounds[0] <= fx <= x_bounds[1] and y_bounds[0] <= fy <= y_bounds[1]):
                raise ValueError(f"Override {xy_key!r}={[fx, fy]} out of workspace bounds")
            out[xy_key] = [fx, fy]
    if "cube_yaw_deg" in raw:
        yv = raw["cube_yaw_deg"]
        if isinstance(yv, bool) or not isinstance(yv, (int, float)) or not math.isfinite(float(yv)):
            raise ValueError(f"Override 'cube_yaw_deg' must be a finite number, got {yv!r}")
        if not (-45.0 <= float(yv) <= 45.0):
            raise ValueError(f"Override 'cube_yaw_deg'={yv} out of [-45, 45]")
        out["cube_yaw_deg"] = float(yv)
    if "lift_height_m" in raw:
        lz = raw["lift_height_m"]
        if isinstance(lz, bool) or not isinstance(lz, (int, float)) or not math.isfinite(float(lz)):
            raise ValueError(f"Override 'lift_height_m' must be a finite number, got {lz!r}")
        if not (0.08 <= float(lz) <= 0.22):
            raise ValueError(f"Override 'lift_height_m'={lz} out of [0.08, 0.22]")
        out["lift_height_m"] = float(lz)
    return out


def _get_nominal_top_down_rot(home_pose_preset: str = CANONICAL_HOME_POSE) -> np.ndarray:
    layout = get_active_arm_layout()
    cache_key = (layout, home_pose_preset)
    if cache_key not in _CACHED_R_DOWN:
        lib = extract_skill_library()
        ad = adapt_skills_to_scene(lib, SceneConfig(), home_pose_preset=home_pose_preset)
        q_pick = ad["left_pickup_cube"].q_waypoints[-2]
        _CACHED_R_DOWN[cache_key] = forward_kinematics(q_pick, "left").T_tcp[:3, :3].copy()
    return _CACHED_R_DOWN[cache_key].copy()


def solve_multi_pitch_ik(
    arm: str,
    xy_usd: tuple[float, float],
    z_m: float,
    *,
    yaw_rad: float = 0.0,
    q_seed: np.ndarray | None = None,
    min_tcp_z: float = 0.005,
    mirror_right: bool = False,
    home_pose_preset: str = CANONICAL_HOME_POSE,
    pitches_deg: Sequence[float] = (0.0, -10.0, -20.0, -30.0, 10.0),
) -> tuple[np.ndarray, float, float, float]:
    """Solve calibrated SO-101 5-DoF IK searching radial wrist pitches for joint margin."""
    xs, ys = usd_xy_to_sg_xy(float(xy_usd[0]), float(xy_usd[1]))
    base = get_arm_base_xyz(arm)  # type: ignore[arg-type]
    radial_yaw = float(np.arctan2(ys - base[1], xs - base[0]))
    r_down = _get_nominal_top_down_rot(home_pose_preset=home_pose_preset)
    if mirror_right:
        r_down[:, 1] *= -1.0
        r_down[1, :] *= -1.0

    best: tuple[tuple[float, float], np.ndarray, float, float, float] | None = None
    for pitch_deg in pitches_deg:
        rz = Rotation.from_euler("z", radial_yaw + float(yaw_rad)).as_matrix()
        rp = Rotation.from_euler("y", math.radians(float(pitch_deg))).as_matrix()
        t_goal = np.eye(4, dtype=np.float64)
        t_goal[:3, :3] = rz @ rp @ r_down
        t_goal[:3, 3] = [xs, ys, float(z_m)]
        seed = (
            np.array([radial_yaw if arm == "left" else -radial_yaw, 0.2, 0.1, 1.0, 0.0], dtype=np.float64)
            if q_seed is None
            else np.asarray(q_seed, dtype=np.float64)
        )
        q = solve_ik_5dof(t_goal, seed, arm=arm, min_tcp_z=min_tcp_z)  # type: ignore[arg-type]
        fk = forward_kinematics(q, arm)  # type: ignore[arg-type]
        err_m = float(np.linalg.norm(fk.T_tcp[:3, 3] - t_goal[:3, 3]))
        g_clr_m = float(gripper_table_clearance(fk, LEFT_GRASP_CLOSED_RAD))
        c_clr_m = float(camera_table_clearance(fk))
        score = (err_m, -min(g_clr_m, c_clr_m))
        if best is None or score < best[0]:
            best = (score, q, err_m * 1000.0, g_clr_m * 1000.0, c_clr_m * 1000.0)
    assert best is not None
    return best[1], best[2], best[3], best[4]


def solve_canonical_adaptive_pickup(
    arm: Literal["left", "right"],
    cube_xy_usd: tuple[float, float],
    cube_yaw_deg: float,
    *,
    lift_z_m: float = 0.120,
    grasp_jaw_rad: float | None = None,
    home_pose_preset: str = CANONICAL_HOME_POSE,
) -> dict[str, Any] | None:
    """Solve canonical pitched open-side-centered pickup preserving >= 1.0 mm fixed-finger margin.

    Mirrors ``schedulegen.skill_extractor._adapt_left_pickup_symmetric`` for both left
    and right arms using ``TABLETOP_CUBE_GRASP_CLOSED_RAD`` (``0.3480 rad``), checking
    both grasp endpoint and 31 linear descent samples from ``pre_pick`` to ``grasp``.
    Never lowers safety margins; returns ``None`` when no feasible solution exists.
    """
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
    g_closed = (
        float(grasp_jaw_rad)
        if grasp_jaw_rad is not None
        else TABLETOP_CUBE_GRASP_CLOSED_RAD
    )
    min_grip_tbl_m = (
        0.0091 if validate_home_pose_preset(home_pose_preset) != HOME_POSE_PRESET_ZERO else GRIPPER_TABLE_MIN_Z_M
    )
    cx, cy = usd_xy_to_sg_xy(float(cube_xy_usd[0]), float(cube_xy_usd[1]))
    yaw_rad = math.radians(float(cube_yaw_deg))
    yaw_folded = fold_cube_yaw_symmetry(yaw_rad)
    T_cube = make_se3_z((cx, cy, 0.020), yaw_rad)

    active_layout = get_active_arm_layout()
    t_arm = get_arm_base_tf(arm)
    bx, by = float(t_arm[0, 3]), float(t_arm[1, 3])
    r_vec = np.array([cx - bx, cy - by], dtype=np.float64)
    r_norm = float(np.linalg.norm(r_vec))
    if r_norm < 1e-6:
        raise ValueError(f"Cube XY {cube_xy_usd} coincides with {arm} arm base")
    r_dir = r_vec / r_norm
    if active_layout == DEFAULT_ARM_LAYOUT_PRESET:
        pan_seed = float(np.clip(-np.arctan2(cy - by, cx - bx), -1.85, 1.85))
    else:
        t_nom = get_arm_base_tf(arm, arm_layout_preset=DEFAULT_ARM_LAYOUT_PRESET)
        p_equiv = t_nom @ (np.linalg.inv(t_arm) @ np.array([cx, cy, 0.025, 1.0], dtype=np.float64))
        nom_by = float(LEFT_BASE_XYZ[1]) if arm == "left" else float(-LEFT_BASE_XYZ[1])
        pan_seed = float(np.clip(-np.arctan2(float(p_equiv[1]) - nom_by, float(p_equiv[0])), -1.85, 1.85))

    grasp_profiles = (
        ((0.068, 0.06), (0.0250, 0.015)),
        ((0.068, 0.12), (0.0250, 0.08)),
        ((0.068, 0.18), (0.0255, 0.12)),
        ((0.068, 0.24), (0.0265, 0.16)),
    )
    lift_pitches = (0.14, 0.24, 0.35, 0.45)
    roll_inits = (0.0, -0.55, 0.55, -1.10, 1.10, -1.65, 1.65)
    alphas = np.linspace(0.0, 1.0, 31)

    best: tuple[float, dict[str, Any]] | None = None
    for prof_idx, (pre_spec, grasp_spec) in enumerate(grasp_profiles):
        for m in (2, 1, -1, 0):
            jaw_yaw = yaw_folded + m * (0.5 * np.pi)
            c_jaw, s_jaw = math.cos(jaw_yaw), math.sin(jaw_yaw)
            for roll_init in roll_inits:
                q_wps: dict[int, np.ndarray] = {}
                valid = True
                max_xy_err = 0.0
                g_margin_grasp = -float("inf")
                base_seed = np.array([pan_seed, 0.46, -0.30, 1.28, roll_init], dtype=np.float64)

                for k, (z_t, pitch_t) in ((1, grasp_spec), (0, pre_spec)):
                    tx = cx + 0.00140 * c_jaw
                    ty = cy + 0.00140 * s_jaw
                    T_tgt = _make_pitched_topdown_tcp((tx, ty, z_t), jaw_yaw, r_dir, pitch_t)
                    seed_k = base_seed if k == 1 else q_wps[1]
                    qk = solve_ik_5dof(T_tgt, seed_k, arm=arm, min_tcp_z=0.0090, max_iters=80)
                    fkk = forward_kinematics(qk, arm)
                    pos_err = float(np.linalg.norm(fkk.T_tcp[:3, 3] - np.array([tx, ty, z_t])))
                    xy_err = float(np.linalg.norm(fkk.T_tcp[:2, 3] - np.array([cx, cy])))
                    g_check = g_closed if k == 1 else GRIPPER_OPEN_RAD
                    if (
                        pos_err > 0.0022
                        or xy_err > 0.0022
                        or gripper_table_clearance(fkk, g_check) < min_grip_tbl_m
                        or camera_table_clearance(fkk) < WRIST_CAMERA_TABLE_MIN_Z_M
                        or camera_to_cube_clearance(fkk, T_cube) < CAMERA_CUBE_MIN_CLEARANCE_M
                        or np.any(qk < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                        or np.any(qk > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
                    ):
                        valid = False
                        break
                    if k == 1:
                        g_margin_grasp = fixed_finger_cube_top_margin_m(fkk, (cx, cy), yaw_rad)
                        if g_margin_grasp < FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M:
                            valid = False
                            break
                    max_xy_err = max(max_xy_err, xy_err)
                    q_wps[k] = qk
                if not valid:
                    continue

                min_desc_margin = float("inf")
                min_desc_grip = float("inf")
                min_desc_cam = float("inf")
                min_desc_cam_cube = float("inf")
                for alpha in alphas:
                    qa = q_wps[0] + float(alpha) * (q_wps[1] - q_wps[0])
                    fka = forward_kinematics(qa, arm)
                    min_desc_grip = min(min_desc_grip, gripper_table_clearance(fka, GRIPPER_OPEN_RAD))
                    min_desc_cam = min(min_desc_cam, camera_table_clearance(fka))
                    min_desc_cam_cube = min(min_desc_cam_cube, camera_to_cube_clearance(fka, T_cube))
                    min_desc_margin = min(min_desc_margin, fixed_finger_cube_top_margin_m(fka, (cx, cy), yaw_rad))
                if (
                    min_desc_margin < FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M
                    or min_desc_grip < GRIPPER_TABLE_MIN_Z_M
                    or min_desc_cam < WRIST_CAMERA_TABLE_MIN_Z_M
                    or min_desc_cam_cube < CAMERA_CUBE_MIN_CLEARANCE_M
                ):
                    continue

                q_lift_ok: np.ndarray | None = None
                lift_err_mm = 0.0
                for lift_pitch in lift_pitches:
                    T_lift = _make_pitched_topdown_tcp((cx, cy, float(lift_z_m)), jaw_yaw, r_dir, lift_pitch)
                    q3 = solve_ik_5dof(T_lift, q_wps[1], arm=arm, min_tcp_z=0.0090, max_iters=80)
                    fk3 = forward_kinematics(q3, arm)
                    pos_err3 = float(np.linalg.norm(fk3.T_tcp[:3, 3] - np.array([cx, cy, float(lift_z_m)])))
                    xy_err3 = float(np.linalg.norm(fk3.T_tcp[:2, 3] - np.array([cx, cy])))
                    if (
                        pos_err3 <= 0.0040
                        and xy_err3 <= 0.0040
                        and gripper_table_clearance(fk3, g_closed) >= min_grip_tbl_m
                        and camera_table_clearance(fk3) >= WRIST_CAMERA_TABLE_MIN_Z_M
                        and camera_to_cube_clearance(fk3, T_cube) >= CAMERA_CUBE_MIN_CLEARANCE_M
                        and np.all(q3 >= SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                        and np.all(q3 <= SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
                    ):
                        q_lift_ok = q3
                        lift_err_mm = pos_err3 * 1000.0
                        break
                if q_lift_ok is None:
                    continue

                max_roll = float(max(abs(q_wps[0][4]), abs(q_wps[1][4]), abs(q_lift_ok[4])))
                finger_pen = 0.10 if min_desc_margin < 0.0015 else 0.0
                finger_bonus = -0.15 * min(min_desc_margin, 0.006)
                cost = max_roll + 2.0 * max_xy_err + 0.05 * prof_idx + finger_pen + finger_bonus
                if best is None or cost < best[0]:
                    best = (
                        cost,
                        {
                            "q_pre_pick": q_wps[0].copy(),
                            "q_grasp": q_wps[1].copy(),
                            "q_lift": q_lift_ok.copy(),
                            "jaw_yaw_rad": float(jaw_yaw),
                            "grasp_jaw_rad": float(g_closed),
                            "max_xy_err_mm": float(max(max_xy_err * 1000.0, lift_err_mm)),
                            "grasp_fixed_finger_margin_mm": float(g_margin_grasp * 1000.0),
                            "min_descent_fixed_finger_margin_mm": float(min_desc_margin * 1000.0),
                            "min_descent_camera_cube_clr_mm": float(min_desc_cam_cube * 1000.0),
                        },
                    )
    return None if best is None else best[1]


def audit_pickup_approach_fixed_finger(
    traj_arm_5d: np.ndarray,
    arm: Literal["left", "right"],
    cube_xy_usd: tuple[float, float],
    cube_yaw_deg: float,
    *,
    pre_pick_tick: int,
    grasp_locked_tick: int,
) -> dict[str, float]:
    """Audit fixed-finger cube-top margin and wrist-camera-to-cube clearance across pickup."""
    arr = np.asarray(traj_arm_5d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 5 or arr.shape[0] == 0:
        raise ValueError(f"Expected (T, 5) arm trajectory, got {arr.shape}")
    pp = int(pre_pick_tick)
    gl = int(grasp_locked_tick)
    if not (0 <= pp <= gl < arr.shape[0]):
        raise ValueError(f"Invalid pickup ticks pre_pick={pp}, grasp_locked={gl} for T={arr.shape[0]}")

    cx, cy = usd_xy_to_sg_xy(float(cube_xy_usd[0]), float(cube_xy_usd[1]))
    yaw_rad = math.radians(float(cube_yaw_deg))
    T_cube = make_se3_z((cx, cy, 0.020), yaw_rad)

    min_full = float("inf")
    min_desc = float("inf")
    min_cam_cube = float("inf")
    end_margin = float("inf")
    for k in range(gl + 1):
        fk = forward_kinematics(arr[k], arm)
        m_mm = float(fixed_finger_cube_top_margin_m(fk, (cx, cy), yaw_rad)) * 1000.0
        c_mm = float(camera_to_cube_clearance(fk, T_cube)) * 1000.0
        min_full = min(min_full, m_mm)
        min_cam_cube = min(min_cam_cube, c_mm)
        if k >= pp:
            min_desc = min(min_desc, m_mm)
        if k == gl:
            end_margin = m_mm
    return {
        "min_full_approach_margin_mm": min_full,
        "min_descent_margin_mm": min_desc,
        "grasp_endpoint_margin_mm": end_margin,
        "min_camera_cube_clr_mm": min_cam_cube,
    }


def _pace_segment(
    q_pts: np.ndarray,
    g_pts: np.ndarray,
    *,
    arm_rate: float = _PD_SAFE_ARM_RATE,
    jaw_rate: float = _PD_SAFE_JAW_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    out_q: list[np.ndarray] = [np.asarray(q_pts[0], dtype=np.float64)]
    out_g: list[float] = [float(g_pts[0])]
    for i in range(len(q_pts) - 1):
        qa, qb = np.asarray(q_pts[i], dtype=np.float64), np.asarray(q_pts[i + 1], dtype=np.float64)
        ga, gb = float(g_pts[i]), float(g_pts[i + 1])
        dq = float(np.max(np.abs(qb - qa)))
        dg = abs(gb - ga)
        n_sub = max(1, int(math.ceil(max(dq / arm_rate, dg / jaw_rate))))
        for k in range(1, n_sub + 1):
            a = float(k) / float(n_sub)
            out_q.append(qa + a * (qb - qa))
            out_g.append(ga + a * (gb - ga))
    return np.asarray(out_q, dtype=np.float64), np.asarray(out_g, dtype=np.float64)


def _dwell(q: np.ndarray, g: float, ticks: int) -> tuple[np.ndarray, np.ndarray]:
    return np.tile(np.asarray(q, dtype=np.float64)[None, :], (int(ticks), 1)), np.full(int(ticks), float(g), dtype=np.float64)


def _append_chunk(
    q_buf: list[np.ndarray],
    g_buf: list[np.ndarray],
    q_seg: np.ndarray,
    g_seg: np.ndarray,
) -> None:
    if q_buf:
        q_buf.append(q_seg[1:])
        g_buf.append(g_seg[1:])
    else:
        q_buf.append(q_seg)
        g_buf.append(g_seg)


def evaluate_cube_stack_predicate(
    top_cube_xyz: Sequence[float],
    base_block_xyz: Sequence[float],
    *,
    cube_edge_m: float = CUBE_EDGE_M,
    xy_tol_m: float = 0.012,
    z_tol_m: float = 0.008,
) -> dict[str, Any]:
    """Pure-CPU geometric goal predicate checking ``RedCube`` stacked atop ``BlueBaseBlock``."""
    top = np.asarray(top_cube_xyz, dtype=np.float64)
    base = np.asarray(base_block_xyz, dtype=np.float64)
    if top.shape != (3,) or base.shape != (3,) or not (np.isfinite(top).all() and np.isfinite(base).all()):
        raise ValueError("top_cube_xyz and base_block_xyz must be finite 3D vectors")
    xy_err = float(np.linalg.norm(top[:2] - base[:2]))
    expected_z = float(base[2] + cube_edge_m)
    z_err = abs(float(top[2]) - expected_z)
    passed = bool(xy_err <= float(xy_tol_m) and z_err <= float(z_tol_m))
    return {
        "passed": passed,
        "xy_error_mm": round(xy_err * 1000.0, 3),
        "z_error_mm": round(z_err * 1000.0, 3),
        "expected_top_z_m": round(expected_z, 5),
        "xy_tol_mm": round(float(xy_tol_m) * 1000.0, 3),
        "z_tol_mm": round(float(z_tol_m) * 1000.0, 3),
        "cpu_metric_oracle_only_not_gpu_certified": True,
    }


def build_cube_stack_task_spec() -> TaskSpec:
    """Return the ``cube_stack_v1`` single-arm stacking TaskSpec."""
    scene = SceneSpec(
        scene_id="so101_single_arm_cube_stack_v1",
        frame_convention="usd_env_local_si_m_xyzw",
        objects=(
            SceneObjectSpec(
                name="Table",
                body_type="static_fixture",
                role="workspace_surface",
                nominal_pose_xyz_m=TABLE_POS_M,
                dimensions_m={"x": TABLE_SIZE_M[0], "y": TABLE_SIZE_M[1], "z": TABLE_SIZE_M[2]},
                color_rgb=(0.35, 0.35, 0.35),
            ),
            SceneObjectSpec(
                name="RedCube",
                body_type="rigid",
                role="top_cube",
                nominal_pose_xyz_m=(NOMINAL_TOP_CUBE_XY_USD[0], NOMINAL_TOP_CUBE_XY_USD[1], 0.020),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=(0.80, 0.10, 0.10),
            ),
            SceneObjectSpec(
                name="BlueBaseBlock",
                body_type="rigid",
                role="base_block",
                nominal_pose_xyz_m=(NOMINAL_BASE_BLOCK_XY_USD[0], NOMINAL_BASE_BLOCK_XY_USD[1], 0.020),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=0.070,
                color_rgb=(0.14, 0.36, 0.86),
            ),
        ),
        required_physics_capabilities=("rigid_body",),
        randomization_axes={
            "cube_xy_usd": "+-15 mm around (-0.34, -0.04)",
            "base_block_xy_usd": "+-12 mm around (-0.19, -0.04)",
            "cube_yaw_deg": "+-10 deg",
        },
        workspace_bounds_m={
            "top_cube_x": (-0.355, -0.325),
            "base_block_x": (-0.205, -0.175),
        },
        notes="Second distinct template proving single-arm tasks need zero MILP handover events.",
    )
    spec = TaskSpec(
        task_id=CUBE_STACK_TASK_ID,
        display_name="Single-Arm Red Cube onto Blue Block Stacking",
        language_intent="Pick up the red cube with the left arm, stack it neatly on top of the blue block, release, and return to home.",
        arm_mode="single_arm",
        active_arms=("left",),
        default_generator_id=CUBE_STACK_GENERATOR_ID,
        scene_spec=scene,
        skill_steps=(
            SkillStepSpec("left_approach_cube", ("left",), "Unfold via overhead waypoint and descend above RedCube."),
            SkillStepSpec("left_grasp_lift", ("left",), "Close jaw to 0.348 rad and lift clear above base block.", ("left_gripper:RedCube", "left_jaw:RedCube")),
            SkillStepSpec("left_transit_stack", ("left",), "Carry RedCube to pre-stack pose directly above BlueBaseBlock."),
            SkillStepSpec("left_place_release", ("left",), "Descend to stacked height, release jaw, dwell, and lift vertically."),
            SkillStepSpec("left_retreat_home", ("left",), "Return left arm to folded_home_v1 while right arm stays parked."),
        ),
        sync_rules=(
            SyncRuleSpec("right_arm_parked", "parked_arm", "Right arm remains motionless at folded_home_v1 throughout the task.", {"parked_arm": "right"}),
        ),
        predicates=(
            PredicateSpec("stacked_alignment", "milestone", "Top cube XY within 12 mm of base block and Z within 8 mm of base_z + 40 mm.", {"xy_tol_m": 0.012, "z_tol_m": 0.008}),
            PredicateSpec("embodiment_clearance_guards", "safety_guard", "Torque <= 3.35 Nm, gripper-table >= 8.5 mm, cam-table >= 15.0 mm, inter-arm >= 14.0 mm.", STACK_CLEARANCE_TOL_MM),
        ),
        max_plan_steps=750,
        qualification=CUBE_STACK_QUALIFICATION,
        recommended_physics_backends=("ov_physx", "newton_mjwarp"),
        categories=("nominal", "randomized"),
    )
    spec.validate()
    return spec


class ScriptedIKStackGenerator:
    """RoboTwin-style scripted IK + collision-checked spline generator for ``cube_stack_v1``."""

    generator_id: str = CUBE_STACK_GENERATOR_ID
    generator_family: str = "scripted_ik_spline"
    supported_tasks: tuple[str, ...] = (CUBE_STACK_TASK_ID,)
    qualification: QualificationRecord = CUBE_STACK_QUALIFICATION

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "nominal",
        scene_overrides: Mapping[str, Any] | None = None,
    ) -> ExpertPlanArtifact:
        if task.task_id not in self.supported_tasks:
            raise ValueError(f"{self.generator_id} supports {self.supported_tasks}, got {task.task_id!r}")
        eff_cat = task.categories[0] if category == "default" else str(category)
        if eff_cat not in task.categories:
            raise ValueError(f"Invalid category {eff_cat!r} for {task.task_id}; expected one of {task.categories}")
        overrides = validate_cube_stack_overrides(scene_overrides)

        rng = np.random.default_rng(int(seed))
        if eff_cat == "nominal":
            cube_xy = tuple(overrides["cube_xy_usd"]) if "cube_xy_usd" in overrides else NOMINAL_TOP_CUBE_XY_USD
            base_xy = tuple(overrides["base_block_xy_usd"]) if "base_block_xy_usd" in overrides else NOMINAL_BASE_BLOCK_XY_USD
            cube_yaw_deg = float(overrides["cube_yaw_deg"]) if "cube_yaw_deg" in overrides else 0.0
        else:
            rand_cube = (
                NOMINAL_TOP_CUBE_XY_USD[0] + float(rng.uniform(-0.015, 0.015)),
                NOMINAL_TOP_CUBE_XY_USD[1] + float(rng.uniform(-0.015, 0.015)),
            )
            rand_base = (
                NOMINAL_BASE_BLOCK_XY_USD[0] + float(rng.uniform(-0.012, 0.012)),
                NOMINAL_BASE_BLOCK_XY_USD[1] + float(rng.uniform(-0.012, 0.012)),
            )
            rand_yaw = float(rng.uniform(-10.0, 10.0))
            cube_xy = tuple(overrides["cube_xy_usd"]) if "cube_xy_usd" in overrides else rand_cube
            base_xy = tuple(overrides["base_block_xy_usd"]) if "base_block_xy_usd" in overrides else rand_base
            cube_yaw_deg = float(overrides["cube_yaw_deg"]) if "cube_yaw_deg" in overrides else rand_yaw

        lift_z = float(overrides.get("lift_height_m", 0.120))
        cube_yaw_rad = math.radians(cube_yaw_deg)
        q_home_l = np.asarray(embodiment.q_home_left_rad[:5], dtype=np.float64)
        g_home_l = float(embodiment.q_home_left_rad[5])
        g_return = float(embodiment.return_jaw_rad)
        q_home_r = np.asarray(embodiment.q_home_right_rad, dtype=np.float64)
        q_via = (
            np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64)
            if embodiment.unfold_via_rad is not None
            else q_home_l.copy()
        )
        arm_rate_cap = min(_PD_SAFE_ARM_RATE, float(embodiment.arm_step_delta_max_rad) * 0.9)
        jaw_rate_cap = min(_PD_SAFE_JAW_RATE, float(embodiment.jaw_step_delta_max_rad) * 0.9)

        with use_arm_layout(embodiment.arm_layout_preset):
            # Solve canonical adaptive pitched pickup (preserves >= 1.0 mm fixed-finger margin).
            pickup = solve_canonical_adaptive_pickup(
                "left",
                cube_xy,
                cube_yaw_deg,
                lift_z_m=lift_z,
                grasp_jaw_rad=LEFT_GRASP_CLOSED_RAD,
                home_pose_preset=embodiment.home_pose_preset,
            )
            if pickup is None:
                raise RuntimeError(
                    f"Canonical adaptive pickup failed fixed-finger/clearance gates (>= {FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M * 1000.0:.1f} mm; "
                    f"margins never lowered) for cube_xy={cube_xy}, yaw={cube_yaw_deg:.2f} deg"
                )
            q_pre_pick = pickup["q_pre_pick"]
            q_grasp = pickup["q_grasp"]
            q_lift = pickup["q_lift"]
            err_pick = float(pickup["max_xy_err_mm"])
            q_pre_stack, err_ps, _, _ = solve_multi_pitch_ik(
                "left", base_xy, lift_z, yaw_rad=0.0, q_seed=q_lift, home_pose_preset=embodiment.home_pose_preset
            )
            q_stack_drop, err_sd, _, _ = solve_multi_pitch_ik(
                "left", base_xy, 0.066, yaw_rad=0.0, q_seed=q_pre_stack, home_pose_preset=embodiment.home_pose_preset
            )
            q_post_stack, err_po, _, _ = solve_multi_pitch_ik(
                "left", base_xy, lift_z, yaw_rad=0.0, q_seed=q_stack_drop, home_pose_preset=embodiment.home_pose_preset
            )
            max_ik_err_mm = max(err_pick, err_ps, err_sd, err_po)
            if max_ik_err_mm > 4.0:
                raise RuntimeError(f"Cube stack IK residual too high: {max_ik_err_mm:.2f} mm > 4.0 mm")

            def _connect_and_pace(qa: np.ndarray, ga: float, qb: np.ndarray, gb: float, *, carrying: bool, seg_seed: int) -> tuple[np.ndarray, np.ndarray]:
                qp_dense, gp_dense = plan_connecting_segment(
                    qa, ga, qb, gb, "left", carrying_cube=carrying, seed=int(seg_seed)
                )
                qp_macro, gp_macro = _decimate_dense_path(qp_dense, gp_dense)
                return _pace_segment(qp_macro, gp_macro, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap)

            q_buf: list[np.ndarray] = []
            g_buf: list[np.ndarray] = []
            events: dict[str, int] = {}

            def _len() -> int:
                return sum(len(x) for x in q_buf)

            # 1. Start dwell & unfold to pre-pick.
            _append_chunk(q_buf, g_buf, *_dwell(q_home_l, g_home_l, 4))
            _append_chunk(q_buf, g_buf, *_connect_and_pace(q_home_l, g_home_l, q_via, GRIPPER_OPEN_RAD, carrying=False, seg_seed=int(seed)))
            _append_chunk(q_buf, g_buf, *_connect_and_pace(q_via, GRIPPER_OPEN_RAD, q_pre_pick, GRIPPER_OPEN_RAD, carrying=False, seg_seed=int(seed) + 1))
            events["pre_pick"] = _len() - 1

            # 2. Descend, close jaw, lock, lift.
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_pre_pick, q_grasp]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_grasp, q_grasp]), np.array([GRIPPER_OPEN_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap)))
            _append_chunk(q_buf, g_buf, *_dwell(q_grasp, LEFT_GRASP_CLOSED_RAD, 8))
            events["grasp_locked"] = _len() - 1
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_grasp, q_lift]), np.array([LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _append_chunk(q_buf, g_buf, *_dwell(q_lift, LEFT_GRASP_CLOSED_RAD, 12))
            events["lifted"] = _len() - 1

            # 3. Transit to pre-stack and descend onto base block.
            _append_chunk(q_buf, g_buf, *_connect_and_pace(q_lift, LEFT_GRASP_CLOSED_RAD, q_pre_stack, LEFT_GRASP_CLOSED_RAD, carrying=True, seg_seed=int(seed) + 2))
            events["pre_stack"] = _len() - 1
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_pre_stack, q_stack_drop]), np.array([LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=min(0.018, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _append_chunk(q_buf, g_buf, *_dwell(q_stack_drop, LEFT_GRASP_CLOSED_RAD, 6))
            events["stack_contact"] = _len() - 1

            # 4. Release jaw, settle dwell, lift vertically, retreat to home dwell.
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_stack_drop, q_stack_drop]), np.array([LEFT_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD]), arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap)))
            _append_chunk(q_buf, g_buf, *_dwell(q_stack_drop, GRIPPER_OPEN_RAD, 12))
            events["released"] = _len() - 1
            _append_chunk(q_buf, g_buf, *_pace_segment(np.vstack([q_stack_drop, q_post_stack]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=min(0.022, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _append_chunk(q_buf, g_buf, *_connect_and_pace(q_post_stack, GRIPPER_OPEN_RAD, q_via, GRIPPER_OPEN_RAD, carrying=False, seg_seed=int(seed) + 3))
            _append_chunk(q_buf, g_buf, *_connect_and_pace(q_via, GRIPPER_OPEN_RAD, q_home_l, g_return, carrying=False, seg_seed=int(seed) + 4))
            _append_chunk(q_buf, g_buf, *_dwell(q_home_l, g_return, 24))
            events["home_settled"] = _len() - 1

            q_left_seq = np.concatenate(q_buf, axis=0)
            g_left_seq = np.concatenate(g_buf, axis=0)
            t_len = int(len(q_left_seq))
            right_seq = np.tile(q_home_r[None, :], (t_len, 1))
            traj = np.concatenate([q_left_seq, g_left_seq[:, None], right_seq], axis=1).astype(np.float32)

            # Evaluate clearances on every tick in the active arm layout.
            min_grip_mm = float("inf")
            min_cam_mm = float("inf")
            min_inter_mm = float("inf")
            for k in range(t_len):
                fk_l = forward_kinematics(traj[k, :5], "left")
                fk_r = forward_kinematics(traj[k, 6:11], "right")
                g_l = float(traj[k, 5])
                g_r = float(traj[k, 11])
                min_grip_mm = min(min_grip_mm, gripper_table_clearance(fk_l, g_l) * 1000.0, gripper_table_clearance(fk_r, g_r) * 1000.0)
                min_cam_mm = min(min_cam_mm, camera_table_clearance(fk_l) * 1000.0, camera_table_clearance(fk_r) * 1000.0)
                l_carry = events["grasp_locked"] <= k < events["released"]
                min_inter_mm = min(
                    min_inter_mm,
                    inter_arm_clearance(fk_l, fk_r, left_carrying=l_carry, right_carrying=False, left_gripper_q=g_l, right_gripper_q=g_r) * 1000.0,
                )

            # Audit fixed-finger footprint proxy and wrist-camera-to-cube clearance across full approach + descent.
            ff_audit = audit_pickup_approach_fixed_finger(
                traj[:, :5],
                "left",
                cube_xy,
                cube_yaw_deg,
                pre_pick_tick=events["pre_pick"],
                grasp_locked_tick=events["grasp_locked"],
            )

            # Compute FK-derived drop pose in USD frame (never mixing SG delta with USD coords).
            fk_drop = forward_kinematics(q_stack_drop, "left").T_tcp[:3, 3]
            drop_x_usd, drop_y_usd = sg_xy_to_usd_xy(float(fk_drop[0]), float(fk_drop[1]))
            fk_oracle = evaluate_cube_stack_predicate(
                (drop_x_usd, drop_y_usd, float(fk_drop[2]) - 0.006),
                (float(base_xy[0]), float(base_xy[1]), 0.020),
            )

        bounds = validate_raw_recovery_action_bounds(traj)
        diffs = np.abs(np.diff(traj, axis=0)) if len(traj) > 1 else np.zeros((1, 12), dtype=np.float32)
        max_arm_step = float(np.max(diffs[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]]))
        max_jaw_step = float(np.max(diffs[:, [5, 11]]))
        within_horizon = 0 < t_len <= int(task.max_plan_steps)
        ff_min_mm = FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M * 1000.0
        cam_cube_min_mm = CAMERA_CUBE_MIN_CLEARANCE_M * 1000.0
        cpu_ok = bool(
            bounds["valid"]
            and within_horizon
            and max_arm_step <= float(embodiment.arm_step_delta_max_rad) + 1e-6
            and max_jaw_step <= float(embodiment.jaw_step_delta_max_rad) + 1e-6
            and min_grip_mm >= STACK_CLEARANCE_TOL_MM["gripper_table"]
            and min_cam_mm >= STACK_CLEARANCE_TOL_MM["camera_table"]
            and min_inter_mm >= STACK_CLEARANCE_TOL_MM["inter_arm"]
            and ff_audit["min_full_approach_margin_mm"] >= ff_min_mm
            and ff_audit["min_descent_margin_mm"] >= ff_min_mm
            and ff_audit["grasp_endpoint_margin_mm"] >= ff_min_mm
            and ff_audit["min_camera_cube_clr_mm"] >= cam_cube_min_mm
            and bool(fk_oracle["passed"])
        )
        emb_digest = embodiment.spec_digest()
        is_non_canonical = (
            bool(overrides)
            or emb_digest != canonical_so101_embodiment().spec_digest()
            or embodiment.arm_layout_preset != CANONICAL_ARM_LAYOUT
        )
        qual_status = "unqualified" if is_non_canonical else "cpu_verified_only"
        template_digest = task.scene_spec.spec_digest()
        half_yaw = 0.5 * cube_yaw_rad
        scene_params = {
            "cube_xy_usd": [round(float(cube_xy[0]), 5), round(float(cube_xy[1]), 5)],
            "base_block_xy_usd": [round(float(base_xy[0]), 5), round(float(base_xy[1]), 5)],
            "cube_yaw_deg": round(float(cube_yaw_deg), 3),
            "lift_height_m": round(lift_z, 4),
            "objects_init_xyzw": {
                "RedCube": [float(cube_xy[0]), float(cube_xy[1]), 0.020, 0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw)],
                "BlueBaseBlock": [float(base_xy[0]), float(base_xy[1]), 0.020, 0.0, 0.0, 0.0, 1.0],
            },
            "arm_layout_preset": embodiment.arm_layout_preset,
            "home_pose_preset": embodiment.home_pose_preset,
            "max_ik_err_mm": round(max_ik_err_mm, 3),
            "fk_drop_predicate_oracle": fk_oracle,
            "custom_override": is_non_canonical,
        }
        eff_digest = compute_effective_scene_digest(
            template_digest,
            embodiment_digest=emb_digest,
            seed=int(seed),
            category=eff_cat,
            scene_params=scene_params,
            applied_overrides=overrides,
        )
        return ExpertPlanArtifact(
            task_id=task.task_id,
            generator_id=self.generator_id,
            category=eff_cat,
            seed=int(seed),
            scene_digest=eff_digest,
            template_scene_digest=template_digest,
            embodiment_digest=emb_digest,
            applied_overrides=overrides,
            joint_targets_12d=traj,
            control_hz=int(embodiment.control_hz),
            max_plan_steps=int(task.max_plan_steps),
            eligible=cpu_ok,
            stage1_handoff_supported=True,
            phase_events=events,
            scene_params=scene_params,
            clearance_report={
                "min_gripper_table_clearance_mm": round(min_grip_mm, 3),
                "min_camera_table_clearance_mm": round(min_cam_mm, 3),
                "min_inter_arm_clearance_mm": round(min_inter_mm, 3),
                "min_fixed_finger_approach_margin_mm": round(ff_audit["min_full_approach_margin_mm"], 3) if math.isfinite(ff_audit["min_full_approach_margin_mm"]) else None,
                "min_fixed_finger_descent_margin_mm": round(ff_audit["min_descent_margin_mm"], 3) if math.isfinite(ff_audit["min_descent_margin_mm"]) else None,
                "grasp_endpoint_fixed_finger_margin_mm": round(ff_audit["grasp_endpoint_margin_mm"], 3) if math.isfinite(ff_audit["grasp_endpoint_margin_mm"]) else None,
                "min_camera_cube_clearance_mm": round(ff_audit["min_camera_cube_clr_mm"], 3) if math.isfinite(ff_audit["min_camera_cube_clr_mm"]) else None,
                "left_grasp_jaw_rad": float(LEFT_GRASP_CLOSED_RAD),
                "pickup_method": "canonical_adaptive_pickup_v1",
                "bounds_valid": bool(bounds["valid"]),
                "within_max_plan_steps": within_horizon,
                "max_arm_step_rad": round(max_arm_step, 6),
                "max_jaw_step_rad": round(max_jaw_step, 6),
            },
            cpu_gates_passed=cpu_ok,
            qualification_status=qual_status,
            warnings=(
                "CPU plan only (NOT physically certified): hand off via scripts/so101_factory.py stage1-bridge then owner-gated scripts/run_two_stage_factory.py --task cube_stack_v1 for live OVPhysX Stage 1 certification.",
            ),
        )


__all__ = [
    "ALLOWED_CUBE_STACK_OVERRIDES",
    "CUBE_STACK_GENERATOR_ID",
    "CUBE_STACK_QUALIFICATION",
    "CUBE_STACK_TASK_ID",
    "FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M",
    "ScriptedIKStackGenerator",
    "audit_pickup_approach_fixed_finger",
    "build_cube_stack_task_spec",
    "evaluate_cube_stack_predicate",
    "solve_canonical_adaptive_pickup",
    "solve_multi_pitch_ik",
    "validate_cube_stack_overrides",
]
