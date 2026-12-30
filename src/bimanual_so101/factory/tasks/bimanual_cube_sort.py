"""Third rigid task template: simultaneous bimanual two-cube sorting (CPU-verified, GPU-unqualified).

Left arm picks ``RedCubeLeft`` and places it onto ``LeftTargetPad`` while the right
arm simultaneously picks ``BlueCubeRight`` and places it onto ``RightTargetPad`` on
a synchronized shared clock, then both arms return to ``folded_home_v1``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from bimanual_so101.core.geometry import CUBE_EDGE_M, CUBE_MASS_KG, TABLE_POS_M, TABLE_SIZE_M
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import sg_xy_to_usd_xy
from bimanual_so101.schedulegen.contracts import (
    CAMERA_CUBE_MIN_CLEARANCE_M,
    GRIPPER_OPEN_RAD,
    LEFT_GRASP_CLOSED_RAD,
    TABLETOP_CUBE_GRASP_CLOSED_RAD,
)
from bimanual_so101.schedulegen.kinematics import (
    camera_table_clearance,
    forward_kinematics,
    gripper_table_clearance,
    inter_arm_clearance,
    use_arm_layout,
)
from bimanual_so101.schedulegen.motion_planner import _decimate_dense_path, plan_connecting_segment

from ..contracts import (
    CANONICAL_ARM_LAYOUT,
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
from .cube_stack import (
    FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M,
    _pace_segment,
    audit_pickup_approach_fixed_finger,
    solve_canonical_adaptive_pickup,
    solve_multi_pitch_ik,
)

BIMANUAL_SORT_TASK_ID: str = "bimanual_cube_sort_v1"
BIMANUAL_SORT_GENERATOR_ID: str = "bimanual_ik_spline_v1"
BIMANUAL_SORT_MAX_PLAN_STEPS: int = 650
LEFT_CUBE_NOMINAL_XY: tuple[float, float] = (-0.34, -0.04)
RIGHT_CUBE_NOMINAL_XY: tuple[float, float] = (0.34, -0.04)
LEFT_PAD_NOMINAL_XY: tuple[float, float] = (-0.17, -0.02)
RIGHT_PAD_NOMINAL_XY: tuple[float, float] = (0.17, -0.02)
PAD_SIZE_XYZ_M: tuple[float, float, float] = (0.12, 0.12, 0.006)
SORT_CLEARANCE_TOL_MM = {"gripper_table": 8.5, "camera_table": 15.0, "inter_arm": 14.0}
ALLOWED_SORT_OVERRIDES: frozenset[str] = frozenset(
    {
        "left_cube_xy_usd",
        "right_cube_xy_usd",
        "left_cube_yaw_deg",
        "right_cube_yaw_deg",
        "left_pad_xy_usd",
        "right_pad_xy_usd",
        "lift_z_m",
    }
)
_PD_SAFE_ARM_RATE = 0.028
_PD_SAFE_JAW_RATE = 0.032

BIMANUAL_SORT_QUALIFICATION = QualificationRecord(
    status="cpu_verified_only",
    cpu_verified=True,
    gpu_physics_qualified=False,
    gpu_render_qualified=False,
    sim2real_qualified=False,
    evidence_summary=(
        "CPU-verified simultaneous bimanual two-cube sorting template with calibrated "
        "left/right 5-DoF IK, synchronized shared clock, collision-checked unfold/refold, "
        "inter-arm/table/camera clearance audits, native scene config builder, Stage 1 "
        "evaluator, and Stage 0->1 bridge. Zero live GPU physics or render runs executed."
    ),
    blockers=(
        "Requires live N=1 OVPhysX certification (simultaneous dual-grasp & pad release stability) before Stage 2 rendering.",
        "No live GPU rendering, policy training, or sim-to-real qualification exists.",
    ),
)


def _validate_xy(key: str, val: Any, x_bounds: tuple[float, float], y_bounds: tuple[float, float]) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"Override {key!r} must be [x, y], got {val!r}")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in val):
        raise ValueError(f"Override {key!r} entries must be finite numbers, got {val!r}")
    x, y = float(val[0]), float(val[1])
    if not (x_bounds[0] <= x <= x_bounds[1] and y_bounds[0] <= y <= y_bounds[1]):
        raise ValueError(f"Override {key!r}={[x, y]} out of bounds x={x_bounds}, y={y_bounds}")
    return [x, y]


def validate_bimanual_sort_overrides(scene_overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate ``bimanual_cube_sort_v1`` scene overrides before gating or planning."""
    raw = dict(scene_overrides or {})
    unknown = sorted(set(raw) - ALLOWED_SORT_OVERRIDES)
    if unknown:
        raise ValueError(f"Unknown scene_overrides for {BIMANUAL_SORT_GENERATOR_ID}: {unknown}")
    out: dict[str, Any] = {}
    if "left_cube_xy_usd" in raw:
        out["left_cube_xy_usd"] = _validate_xy("left_cube_xy_usd", raw["left_cube_xy_usd"], (-0.46, -0.22), (-0.18, 0.14))
    if "right_cube_xy_usd" in raw:
        out["right_cube_xy_usd"] = _validate_xy("right_cube_xy_usd", raw["right_cube_xy_usd"], (0.22, 0.46), (-0.18, 0.14))
    if "left_pad_xy_usd" in raw:
        out["left_pad_xy_usd"] = _validate_xy("left_pad_xy_usd", raw["left_pad_xy_usd"], (-0.28, -0.10), (-0.16, 0.14))
    if "right_pad_xy_usd" in raw:
        out["right_pad_xy_usd"] = _validate_xy("right_pad_xy_usd", raw["right_pad_xy_usd"], (0.10, 0.28), (-0.16, 0.14))
    for yk in ("left_cube_yaw_deg", "right_cube_yaw_deg"):
        if yk in raw:
            yv = raw[yk]
            if isinstance(yv, bool) or not isinstance(yv, (int, float)) or not math.isfinite(float(yv)):
                raise ValueError(f"Override {yk!r} must be finite number, got {yv!r}")
            if not (-35.0 <= float(yv) <= 35.0):
                raise ValueError(f"Override {yk!r}={yv} out of [-35, 35]")
            out[yk] = float(yv)
    if "lift_z_m" in raw:
        lz = raw["lift_z_m"]
        if isinstance(lz, bool) or not isinstance(lz, (int, float)) or not math.isfinite(float(lz)):
            raise ValueError(f"Override 'lift_z_m' must be finite number, got {lz!r}")
        if not (0.08 <= float(lz) <= 0.18):
            raise ValueError(f"Override 'lift_z_m'={lz} out of [0.08, 0.18]")
        out["lift_z_m"] = float(lz)

    # Check non-collision spacing between objects and target pads.
    l_c = out.get("left_cube_xy_usd", LEFT_CUBE_NOMINAL_XY)
    r_c = out.get("right_cube_xy_usd", RIGHT_CUBE_NOMINAL_XY)
    l_p = out.get("left_pad_xy_usd", LEFT_PAD_NOMINAL_XY)
    r_p = out.get("right_pad_xy_usd", RIGHT_PAD_NOMINAL_XY)
    for label, a, b in (
        ("left_cube vs left_pad", l_c, l_p),
        ("right_cube vs right_pad", r_c, r_p),
        ("left_pad vs right_pad", l_p, r_p),
        ("left_cube vs right_cube", l_c, r_c),
    ):
        dist = math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))
        if dist < 0.09:
            raise ValueError(f"Insufficient separation for {label}: {dist:.3f} m < 0.090 m")
    return out


def _yaw_deg_to_xyzw(yaw_deg: float) -> list[float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def evaluate_bimanual_sort_predicate(
    left_cube_xyz: Sequence[float],
    right_cube_xyz: Sequence[float],
    left_pad_xy: Sequence[float],
    right_pad_xy: Sequence[float],
    *,
    pad_half_xy_m: float = 0.050,
    z_min_m: float = 0.020,
    z_max_m: float = 0.036,
) -> dict[str, Any]:
    """Pure-CPU geometric oracle checking both cubes rest inside their matching target pads."""
    lc = np.asarray(left_cube_xyz, dtype=np.float64)
    rc = np.asarray(right_cube_xyz, dtype=np.float64)
    lp = np.asarray(left_pad_xy, dtype=np.float64)
    rp = np.asarray(right_pad_xy, dtype=np.float64)
    l_xy_err = float(np.linalg.norm(lc[:2] - lp))
    r_xy_err = float(np.linalg.norm(rc[:2] - rp))
    l_in = bool(np.all(np.abs(lc[:2] - lp) <= pad_half_xy_m) and z_min_m <= lc[2] <= z_max_m)
    r_in = bool(np.all(np.abs(rc[:2] - rp) <= pad_half_xy_m) and z_min_m <= rc[2] <= z_max_m)
    return {
        "passed": bool(l_in and r_in),
        "left_in_pad": l_in,
        "right_in_pad": r_in,
        "left_xy_err_mm": round(l_xy_err * 1000.0, 3),
        "right_xy_err_mm": round(r_xy_err * 1000.0, 3),
        "cpu_metric_oracle_only_not_gpu_certified": True,
    }


def _sync_polylines(
    ql_pts: np.ndarray,
    gl_pts: np.ndarray,
    qr_pts: np.ndarray,
    gr_pts: np.ndarray,
    *,
    arm_rate: float,
    jaw_rate: float,
) -> np.ndarray:
    ql_s, gl_s = _pace_segment(ql_pts, gl_pts, arm_rate=arm_rate, jaw_rate=jaw_rate)
    qr_s, gr_s = _pace_segment(qr_pts, gr_pts, arm_rate=arm_rate, jaw_rate=jaw_rate)
    n_max = max(len(ql_s), len(qr_s))
    if len(ql_s) < n_max:
        idx = np.linspace(0, len(ql_s) - 1, n_max)
        ql_s = np.column_stack([np.interp(idx, np.arange(len(ql_s)), ql_s[:, j]) for j in range(5)])
        gl_s = np.interp(idx, np.arange(len(gl_s)), gl_s)
    if len(qr_s) < n_max:
        idx = np.linspace(0, len(qr_s) - 1, n_max)
        qr_s = np.column_stack([np.interp(idx, np.arange(len(qr_s)), qr_s[:, j]) for j in range(5)])
        gr_s = np.interp(idx, np.arange(len(gr_s)), gr_s)
    return np.concatenate([ql_s, gl_s[:, None], qr_s, gr_s[:, None]], axis=1)


def _sync_pair(
    la: np.ndarray,
    lb: np.ndarray,
    ga_l: float,
    gb_l: float,
    ra: np.ndarray,
    rb: np.ndarray,
    ga_r: float,
    gb_r: float,
    *,
    arm_rate: float,
    jaw_rate: float,
) -> np.ndarray:
    return _sync_polylines(
        np.vstack([la, lb]),
        np.array([ga_l, gb_l]),
        np.vstack([ra, rb]),
        np.array([ga_r, gb_r]),
        arm_rate=arm_rate,
        jaw_rate=jaw_rate,
    )


def _sync_dwell(ql: np.ndarray, gl: float, qr: np.ndarray, gr: float, ticks: int) -> np.ndarray:
    row = np.concatenate([ql, [gl], qr, [gr]])
    return np.tile(row[None, :], (int(ticks), 1))


def build_bimanual_cube_sort_task_spec() -> TaskSpec:
    """Return the ``bimanual_cube_sort_v1`` simultaneous dual-arm sorting TaskSpec."""
    pad_hz = 0.5 * PAD_SIZE_XYZ_M[2]
    scene = SceneSpec(
        scene_id="so101_bimanual_two_cube_sort_v1",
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
                name="LeftTargetPad",
                body_type="static_fixture",
                role="left_goal_pad",
                nominal_pose_xyz_m=(LEFT_PAD_NOMINAL_XY[0], LEFT_PAD_NOMINAL_XY[1], pad_hz),
                dimensions_m={"x": PAD_SIZE_XYZ_M[0], "y": PAD_SIZE_XYZ_M[1], "z": PAD_SIZE_XYZ_M[2]},
                color_rgb=(0.65, 0.22, 0.22),
            ),
            SceneObjectSpec(
                name="RightTargetPad",
                body_type="static_fixture",
                role="right_goal_pad",
                nominal_pose_xyz_m=(RIGHT_PAD_NOMINAL_XY[0], RIGHT_PAD_NOMINAL_XY[1], pad_hz),
                dimensions_m={"x": PAD_SIZE_XYZ_M[0], "y": PAD_SIZE_XYZ_M[1], "z": PAD_SIZE_XYZ_M[2]},
                color_rgb=(0.20, 0.38, 0.68),
            ),
            SceneObjectSpec(
                name="RedCubeLeft",
                body_type="rigid",
                role="left_target_cube",
                nominal_pose_xyz_m=(LEFT_CUBE_NOMINAL_XY[0], LEFT_CUBE_NOMINAL_XY[1], 0.020),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=(0.80, 0.10, 0.10),
            ),
            SceneObjectSpec(
                name="BlueCubeRight",
                body_type="rigid",
                role="right_target_cube",
                nominal_pose_xyz_m=(RIGHT_CUBE_NOMINAL_XY[0], RIGHT_CUBE_NOMINAL_XY[1], 0.020),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=(0.14, 0.36, 0.86),
            ),
        ),
        required_physics_capabilities=("rigid_body",),
        randomization_axes={
            "left_cube_xy_usd": "+-15 mm around (-0.34, -0.04)",
            "right_cube_xy_usd": "+-15 mm around (+0.34, -0.04)",
            "cube_yaws_deg": "+-15 deg independent left/right yaw",
        },
        workspace_bounds_m={
            "left_pad_x": (-0.22, -0.12),
            "right_pad_x": (0.12, 0.22),
        },
        notes="Simultaneous dual-arm pick/place sorting task exercising multi-object contact graphs and shared-clock coordination.",
    )
    spec = TaskSpec(
        task_id=BIMANUAL_SORT_TASK_ID,
        display_name="Simultaneous Bimanual Two-Cube Sorting",
        language_intent=(
            "Simultaneously pick up the red cube on the left with the left arm and place it on the "
            "left target pad, while picking up the blue cube on the right with the right arm and "
            "placing it on the right target pad, then return both arms to home."
        ),
        arm_mode="bimanual_coupled",
        active_arms=("left", "right"),
        default_generator_id=BIMANUAL_SORT_GENERATOR_ID,
        scene_spec=scene,
        skill_steps=(
            SkillStepSpec("dual_approach", ("left", "right"), "Unfold both arms synchronously above their cubes."),
            SkillStepSpec(
                "dual_grasp_lift",
                ("left", "right"),
                "Grasp both cubes simultaneously and lift >= 0.06 m with 0.5 s dwell.",
                ("left_gripper:RedCubeLeft", "left_jaw:RedCubeLeft", "right_gripper:BlueCubeRight", "right_jaw:BlueCubeRight"),
            ),
            SkillStepSpec("dual_transit_to_pads", ("left", "right"), "Carry both cubes inward to their matching pads."),
            SkillStepSpec("dual_release_settle", ("left", "right"), "Place both cubes onto pads, release jaws, settle >= 0.5 s."),
            SkillStepSpec("dual_retreat_home", ("left", "right"), "Retreat both arms to folded_home_v1 and hold >= 1.0 s."),
        ),
        sync_rules=(
            SyncRuleSpec("shared_clock_sync", "coupled_geodesic", "Left and right pick/lift/transit/place/retreat advance on one shared clock."),
        ),
        predicates=(
            PredicateSpec("dual_pad_containment", "milestone", "Both cubes resting inside matching pad interiors (+-50 mm) with zero cross-arm contact.", {"pad_half_xy_m": 0.050}),
            PredicateSpec("embodiment_clearance_guards", "safety_guard", "Torque <= 3.35 Nm, gripper-table >= 8.5 mm, cam-table >= 15.0 mm, inter-arm >= 14.0 mm.", SORT_CLEARANCE_TOL_MM),
        ),
        max_plan_steps=BIMANUAL_SORT_MAX_PLAN_STEPS,
        qualification=BIMANUAL_SORT_QUALIFICATION,
        recommended_physics_backends=("ov_physx", "newton_mjwarp"),
        categories=("nominal", "randomized"),
    )
    spec.validate()
    return spec


class BimanualIKSortGenerator:
    """Synchronized dual-arm IK + spline generator for ``bimanual_cube_sort_v1``."""

    generator_id: str = BIMANUAL_SORT_GENERATOR_ID
    generator_family: str = "scripted_ik_spline"
    supported_tasks: tuple[str, ...] = (BIMANUAL_SORT_TASK_ID,)
    qualification: QualificationRecord = BIMANUAL_SORT_QUALIFICATION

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
        overrides = validate_bimanual_sort_overrides(scene_overrides)

        rng = np.random.default_rng(int(seed))
        if eff_cat == "nominal":
            l_cube_xy = tuple(overrides.get("left_cube_xy_usd", LEFT_CUBE_NOMINAL_XY))
            r_cube_xy = tuple(overrides.get("right_cube_xy_usd", RIGHT_CUBE_NOMINAL_XY))
            l_yaw_deg = float(overrides.get("left_cube_yaw_deg", 0.0))
            r_yaw_deg = float(overrides.get("right_cube_yaw_deg", 0.0))
        else:
            rand_l = (LEFT_CUBE_NOMINAL_XY[0] + float(rng.uniform(-0.015, 0.015)), LEFT_CUBE_NOMINAL_XY[1] + float(rng.uniform(-0.015, 0.015)))
            rand_r = (RIGHT_CUBE_NOMINAL_XY[0] + float(rng.uniform(-0.015, 0.015)), RIGHT_CUBE_NOMINAL_XY[1] + float(rng.uniform(-0.015, 0.015)))
            l_cube_xy = tuple(overrides.get("left_cube_xy_usd", rand_l))
            r_cube_xy = tuple(overrides.get("right_cube_xy_usd", rand_r))
            l_yaw_deg = float(overrides.get("left_cube_yaw_deg", float(rng.uniform(-15.0, 15.0))))
            r_yaw_deg = float(overrides.get("right_cube_yaw_deg", float(rng.uniform(-15.0, 15.0))))

        l_pad_xy = tuple(overrides.get("left_pad_xy_usd", LEFT_PAD_NOMINAL_XY))
        r_pad_xy = tuple(overrides.get("right_pad_xy_usd", RIGHT_PAD_NOMINAL_XY))
        lift_z = float(overrides.get("lift_z_m", 0.115))
        release_z = 0.032

        q_home_l = np.asarray(embodiment.q_home_left_rad[:5], dtype=np.float64)
        g_home_l = float(embodiment.q_home_left_rad[5])
        q_home_r = np.asarray(embodiment.q_home_right_rad[:5], dtype=np.float64)
        g_home_r = float(embodiment.q_home_right_rad[5])
        g_return = float(embodiment.return_jaw_rad)
        q_via_l = np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64) if embodiment.unfold_via_rad is not None else q_home_l.copy()
        q_via_r = np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64) if embodiment.unfold_via_rad is not None else q_home_r.copy()
        arm_rate_cap = min(_PD_SAFE_ARM_RATE, float(embodiment.arm_step_delta_max_rad) * 0.9)
        jaw_rate_cap = min(_PD_SAFE_JAW_RATE, float(embodiment.jaw_step_delta_max_rad) * 0.9)

        max_ik_err_mm = 0.0
        with use_arm_layout(embodiment.arm_layout_preset):
            def _ik(arm: str, xy: tuple[float, float], z: float, yaw_deg: float = 0.0, q_seed: np.ndarray | None = None) -> np.ndarray:
                nonlocal max_ik_err_mm
                q, err_mm, _, _ = solve_multi_pitch_ik(
                    arm,
                    (float(xy[0]), float(xy[1])),
                    float(z),
                    yaw_rad=math.radians(float(yaw_deg)),
                    q_seed=q_seed,
                    mirror_right=(arm == "right"),
                    home_pose_preset=embodiment.home_pose_preset,
                )
                max_ik_err_mm = max(max_ik_err_mm, err_mm)
                return q

            l_pick = solve_canonical_adaptive_pickup(
                "left",
                (float(l_cube_xy[0]), float(l_cube_xy[1])),
                l_yaw_deg,
                lift_z_m=lift_z,
                grasp_jaw_rad=LEFT_GRASP_CLOSED_RAD,
                home_pose_preset=embodiment.home_pose_preset,
            )
            r_pick = solve_canonical_adaptive_pickup(
                "right",
                (float(r_cube_xy[0]), float(r_cube_xy[1])),
                r_yaw_deg,
                lift_z_m=lift_z,
                grasp_jaw_rad=TABLETOP_CUBE_GRASP_CLOSED_RAD,
                home_pose_preset=embodiment.home_pose_preset,
            )
            if l_pick is None or r_pick is None:
                raise RuntimeError(
                    "Bimanual sort canonical adaptive pickup failed fixed-finger/clearance gates "
                    f"(left_ok={l_pick is not None}, right_ok={r_pick is not None}; margins never lowered)"
                )
            ql_pre, ql_grasp, ql_lift = l_pick["q_pre_pick"], l_pick["q_grasp"], l_pick["q_lift"]
            qr_pre, qr_grasp, qr_lift = r_pick["q_pre_pick"], r_pick["q_grasp"], r_pick["q_lift"]
            max_ik_err_mm = max(float(l_pick["max_xy_err_mm"]), float(r_pick["max_xy_err_mm"]))
            ql_over = _ik("left", l_pad_xy, lift_z, 0.0, ql_lift)
            qr_over = _ik("right", r_pad_xy, lift_z, 0.0, qr_lift)
            ql_drop = _ik("left", l_pad_xy, release_z, 0.0, ql_over)
            qr_drop = _ik("right", r_pad_xy, release_z, 0.0, qr_over)
            ql_post = _ik("left", l_pad_xy, lift_z, 0.0, ql_drop)
            qr_post = _ik("right", r_pad_xy, lift_z, 0.0, qr_drop)

            if max_ik_err_mm > 4.0:
                raise RuntimeError(f"Bimanual sort IK residual too high: {max_ik_err_mm:.2f} mm > 4.0 mm")

            chunks: list[np.ndarray] = []
            events: dict[str, int] = {}

            def _push(seg: np.ndarray) -> None:
                chunks.append(seg[1:] if chunks else seg)

            def _len() -> int:
                return sum(len(x) for x in chunks)

            _push(_sync_dwell(q_home_l, g_home_l, q_home_r, g_home_r, 4))
            pl_u, gl_u = _decimate_dense_path(*plan_connecting_segment(q_home_l, g_home_l, q_via_l, GRIPPER_OPEN_RAD, "left", seed=int(seed)))
            pr_u, gr_u = _decimate_dense_path(*plan_connecting_segment(q_home_r, g_home_r, q_via_r, GRIPPER_OPEN_RAD, "right", seed=int(seed) + 1))
            _push(_sync_polylines(pl_u, gl_u, pr_u, gr_u, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            pl_a, gl_a = _decimate_dense_path(*plan_connecting_segment(q_via_l, GRIPPER_OPEN_RAD, ql_pre, GRIPPER_OPEN_RAD, "left", seed=int(seed) + 2))
            pr_a, gr_a = _decimate_dense_path(*plan_connecting_segment(q_via_r, GRIPPER_OPEN_RAD, qr_pre, GRIPPER_OPEN_RAD, "right", seed=int(seed) + 3))
            _push(_sync_polylines(pl_a, gl_a, pr_a, gr_a, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            events["pre_pick"] = _len() - 1

            _push(_sync_pair(ql_pre, ql_grasp, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, qr_pre, qr_grasp, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _push(_sync_pair(ql_grasp, ql_grasp, GRIPPER_OPEN_RAD, LEFT_GRASP_CLOSED_RAD, qr_grasp, qr_grasp, GRIPPER_OPEN_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD, arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap)))
            _push(_sync_dwell(ql_grasp, LEFT_GRASP_CLOSED_RAD, qr_grasp, TABLETOP_CUBE_GRASP_CLOSED_RAD, 8))
            events["dual_grasp_locked"] = _len() - 1

            _push(_sync_pair(ql_grasp, ql_lift, LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD, qr_grasp, qr_lift, TABLETOP_CUBE_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD, arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _push(_sync_dwell(ql_lift, LEFT_GRASP_CLOSED_RAD, qr_lift, TABLETOP_CUBE_GRASP_CLOSED_RAD, 12))
            events["dual_lifted"] = _len() - 1

            pl_t, gl_t = _decimate_dense_path(*plan_connecting_segment(ql_lift, LEFT_GRASP_CLOSED_RAD, ql_over, LEFT_GRASP_CLOSED_RAD, "left", carrying_cube=True, seed=int(seed) + 4))
            pr_t, gr_t = _decimate_dense_path(*plan_connecting_segment(qr_lift, TABLETOP_CUBE_GRASP_CLOSED_RAD, qr_over, TABLETOP_CUBE_GRASP_CLOSED_RAD, "right", carrying_cube=True, seed=int(seed) + 5))
            _push(_sync_polylines(pl_t, gl_t, pr_t, gr_t, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            events["dual_over_pads"] = _len() - 1

            _push(_sync_pair(ql_over, ql_drop, LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD, qr_over, qr_drop, TABLETOP_CUBE_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD, arm_rate=min(0.018, arm_rate_cap), jaw_rate=jaw_rate_cap))
            _push(_sync_pair(ql_drop, ql_drop, LEFT_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD, qr_drop, qr_drop, TABLETOP_CUBE_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD, arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap)))
            _push(_sync_dwell(ql_drop, GRIPPER_OPEN_RAD, qr_drop, GRIPPER_OPEN_RAD, 12))
            events["dual_released"] = _len() - 1

            _push(_sync_pair(ql_drop, ql_post, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, qr_drop, qr_post, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, arm_rate=min(0.022, arm_rate_cap), jaw_rate=jaw_rate_cap))
            pl_v, gl_v = _decimate_dense_path(*plan_connecting_segment(ql_post, GRIPPER_OPEN_RAD, q_via_l, GRIPPER_OPEN_RAD, "left", seed=int(seed) + 6))
            pr_v, gr_v = _decimate_dense_path(*plan_connecting_segment(qr_post, GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD, "right", seed=int(seed) + 7))
            _push(_sync_polylines(pl_v, gl_v, pr_v, gr_v, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            pl_h, gl_h = _decimate_dense_path(*plan_connecting_segment(q_via_l, GRIPPER_OPEN_RAD, q_home_l, g_return, "left", seed=int(seed) + 8))
            pr_h, gr_h = _decimate_dense_path(*plan_connecting_segment(q_via_r, GRIPPER_OPEN_RAD, q_home_r, g_return, "right", seed=int(seed) + 9))
            _push(_sync_polylines(pl_h, gl_h, pr_h, gr_h, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap))
            _push(_sync_dwell(q_home_l, g_return, q_home_r, g_return, 24))
            events["home_settled"] = _len() - 1

            traj = np.concatenate(chunks, axis=0).astype(np.float32)
            t_len = int(len(traj))
            min_grip_mm = float("inf")
            min_cam_mm = float("inf")
            min_inter_mm = float("inf")
            for k in range(t_len):
                fk_l = forward_kinematics(traj[k, :5], "left")
                fk_r = forward_kinematics(traj[k, 6:11], "right")
                g_l, g_r = float(traj[k, 5]), float(traj[k, 11])
                min_grip_mm = min(min_grip_mm, gripper_table_clearance(fk_l, g_l) * 1000.0, gripper_table_clearance(fk_r, g_r) * 1000.0)
                min_cam_mm = min(min_cam_mm, camera_table_clearance(fk_l) * 1000.0, camera_table_clearance(fk_r) * 1000.0)
                carrying = events["dual_grasp_locked"] <= k < events["dual_released"]
                min_inter_mm = min(
                    min_inter_mm,
                    inter_arm_clearance(
                        fk_l, fk_r, left_carrying=carrying, right_carrying=carrying, left_gripper_q=g_l, right_gripper_q=g_r
                    ) * 1000.0,
                )

            ff_left = audit_pickup_approach_fixed_finger(
                traj[:, :5],
                "left",
                (float(l_cube_xy[0]), float(l_cube_xy[1])),
                l_yaw_deg,
                pre_pick_tick=events["pre_pick"],
                grasp_locked_tick=events["dual_grasp_locked"],
            )
            ff_right = audit_pickup_approach_fixed_finger(
                traj[:, 6:11],
                "right",
                (float(r_cube_xy[0]), float(r_cube_xy[1])),
                r_yaw_deg,
                pre_pick_tick=events["pre_pick"],
                grasp_locked_tick=events["dual_grasp_locked"],
            )

            fk_ld = forward_kinematics(ql_drop, "left").T_tcp[:3, 3]
            fk_rd = forward_kinematics(qr_drop, "right").T_tcp[:3, 3]
            ld_x, ld_y = sg_xy_to_usd_xy(float(fk_ld[0]), float(fk_ld[1]))
            rd_x, rd_y = sg_xy_to_usd_xy(float(fk_rd[0]), float(fk_rd[1]))
            fk_oracle = evaluate_bimanual_sort_predicate(
                (ld_x, ld_y, float(fk_ld[2]) - 0.006),
                (rd_x, rd_y, float(fk_rd[2]) - 0.006),
                l_pad_xy,
                r_pad_xy,
            )

        bounds = validate_raw_recovery_action_bounds(traj)
        diffs = np.abs(np.diff(traj, axis=0)) if t_len > 1 else np.zeros((1, 12), dtype=np.float32)
        max_arm_step = float(np.max(diffs[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]]))
        max_jaw_step = float(np.max(diffs[:, [5, 11]]))
        within_horizon = 0 < t_len <= int(task.max_plan_steps)
        ff_min_mm = FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M * 1000.0
        cam_cube_min_mm = CAMERA_CUBE_MIN_CLEARANCE_M * 1000.0
        ff_ok = all(
            d["min_full_approach_margin_mm"] >= ff_min_mm
            and d["min_descent_margin_mm"] >= ff_min_mm
            and d["grasp_endpoint_margin_mm"] >= ff_min_mm
            and d["min_camera_cube_clr_mm"] >= cam_cube_min_mm
            for d in (ff_left, ff_right)
        )
        cpu_ok = bool(
            bounds["valid"]
            and within_horizon
            and max_arm_step <= float(embodiment.arm_step_delta_max_rad) + 1e-6
            and max_jaw_step <= float(embodiment.jaw_step_delta_max_rad) + 1e-6
            and min_grip_mm >= SORT_CLEARANCE_TOL_MM["gripper_table"]
            and min_cam_mm >= SORT_CLEARANCE_TOL_MM["camera_table"]
            and min_inter_mm >= SORT_CLEARANCE_TOL_MM["inter_arm"]
            and ff_ok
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
        scene_params = {
            "left_cube_xy_usd": [round(float(l_cube_xy[0]), 5), round(float(l_cube_xy[1]), 5)],
            "right_cube_xy_usd": [round(float(r_cube_xy[0]), 5), round(float(r_cube_xy[1]), 5)],
            "left_cube_yaw_deg": round(l_yaw_deg, 3),
            "right_cube_yaw_deg": round(r_yaw_deg, 3),
            "left_pad_xy_usd": [round(float(l_pad_xy[0]), 5), round(float(l_pad_xy[1]), 5)],
            "right_pad_xy_usd": [round(float(r_pad_xy[0]), 5), round(float(r_pad_xy[1]), 5)],
            "lift_z_m": round(lift_z, 4),
            "objects_init_xyzw": {
                "RedCubeLeft": [float(l_cube_xy[0]), float(l_cube_xy[1]), 0.020, *_yaw_deg_to_xyzw(l_yaw_deg)],
                "BlueCubeRight": [float(r_cube_xy[0]), float(r_cube_xy[1]), 0.020, *_yaw_deg_to_xyzw(r_yaw_deg)],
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
                "left_min_fixed_finger_approach_margin_mm": round(ff_left["min_full_approach_margin_mm"], 3) if math.isfinite(ff_left["min_full_approach_margin_mm"]) else None,
                "left_min_fixed_finger_descent_margin_mm": round(ff_left["min_descent_margin_mm"], 3) if math.isfinite(ff_left["min_descent_margin_mm"]) else None,
                "left_grasp_endpoint_fixed_finger_margin_mm": round(ff_left["grasp_endpoint_margin_mm"], 3) if math.isfinite(ff_left["grasp_endpoint_margin_mm"]) else None,
                "left_min_camera_cube_clearance_mm": round(ff_left["min_camera_cube_clr_mm"], 3) if math.isfinite(ff_left["min_camera_cube_clr_mm"]) else None,
                "right_min_fixed_finger_approach_margin_mm": round(ff_right["min_full_approach_margin_mm"], 3) if math.isfinite(ff_right["min_full_approach_margin_mm"]) else None,
                "right_min_fixed_finger_descent_margin_mm": round(ff_right["min_descent_margin_mm"], 3) if math.isfinite(ff_right["min_descent_margin_mm"]) else None,
                "right_grasp_endpoint_fixed_finger_margin_mm": round(ff_right["grasp_endpoint_margin_mm"], 3) if math.isfinite(ff_right["grasp_endpoint_margin_mm"]) else None,
                "right_min_camera_cube_clearance_mm": round(ff_right["min_camera_cube_clr_mm"], 3) if math.isfinite(ff_right["min_camera_cube_clr_mm"]) else None,
                "min_fixed_finger_descent_margin_mm": round(min(ff_left["min_descent_margin_mm"], ff_right["min_descent_margin_mm"]), 3) if math.isfinite(min(ff_left["min_descent_margin_mm"], ff_right["min_descent_margin_mm"])) else None,
                "grasp_endpoint_fixed_finger_margin_mm": round(min(ff_left["grasp_endpoint_margin_mm"], ff_right["grasp_endpoint_margin_mm"]), 3) if math.isfinite(min(ff_left["grasp_endpoint_margin_mm"], ff_right["grasp_endpoint_margin_mm"])) else None,
                "min_camera_cube_clearance_mm": round(min(ff_left["min_camera_cube_clr_mm"], ff_right["min_camera_cube_clr_mm"]), 3) if math.isfinite(min(ff_left["min_camera_cube_clr_mm"], ff_right["min_camera_cube_clr_mm"])) else None,
                "left_grasp_jaw_rad": float(LEFT_GRASP_CLOSED_RAD),
                "right_grasp_jaw_rad": float(TABLETOP_CUBE_GRASP_CLOSED_RAD),
                "pickup_method": "canonical_adaptive_pickup_v1",
                "bounds_valid": bool(bounds["valid"]),
                "within_max_plan_steps": within_horizon,
                "max_arm_step_rad": round(max_arm_step, 6),
                "max_jaw_step_rad": round(max_jaw_step, 6),
            },
            cpu_gates_passed=cpu_ok,
            qualification_status=qual_status,
            warnings=(
                "CPU plan only (NOT physically certified): run scripts/so101_factory.py stage1-bridge then owner-gated scripts/run_two_stage_factory.py --task bimanual_cube_sort_v1 for live OVPhysX Stage 1 certification.",
            ),
        )


__all__ = [
    "ALLOWED_SORT_OVERRIDES",
    "BIMANUAL_SORT_GENERATOR_ID",
    "BIMANUAL_SORT_MAX_PLAN_STEPS",
    "BIMANUAL_SORT_QUALIFICATION",
    "BIMANUAL_SORT_TASK_ID",
    "LEFT_CUBE_NOMINAL_XY",
    "LEFT_PAD_NOMINAL_XY",
    "PAD_SIZE_XYZ_M",
    "RIGHT_CUBE_NOMINAL_XY",
    "RIGHT_PAD_NOMINAL_XY",
    "BimanualIKSortGenerator",
    "build_bimanual_cube_sort_task_spec",
    "evaluate_bimanual_sort_predicate",
    "validate_bimanual_sort_overrides",
]
