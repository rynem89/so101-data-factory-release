"""Concurrent bimanual 3-cube cooperative stacking with dual online measured-settle replans.

User-facing task key: ``stack`` (``cooperative_stack_bimanual_v1``). Uses online physically
measured settle poses between tower stages so minor placement drift never compounds silently,
while enforcing >= 25 mm inter-arm clearance and 3.35 Nm torque guards throughout both stages.

Extends the measured-settle replan architecture in ``cooperative_stack_native.py``
(left untouched) into a genuinely concurrent dual-arm 3-cube tower task
(``BlueBaseBlock`` -> ``RedCubeMid`` -> ``GreenCubeTop``):

- Stage 1 (concurrent): Right arm picks & places ``BlueBaseBlock`` at the target while
  Left arm concurrently unfolds, grasps ``RedCubeMid``, and pre-stages safely
  (inter-arm clearance >= 25 mm, never parked at home).
- Online Replan Boundary 1: Physically measured settled ``BlueBaseBlock``
  (``MeasuredTowerSettleState`` stage 1, fresh <= 2 mm XY / <= 1 mm Z / <= 2 deg)
  drives ``replan_mid_stack_from_measured_base()`` to produce a digest-bound float64
  Stage-2 tape.
- Stage 2 (concurrent): Left arm stacks ``RedCubeMid`` onto the measured
  ``BlueBaseBlock`` and retreats to clear standby while Right arm concurrently grasps
  ``GreenCubeTop`` (supporting calibrated cross-side mid-air handover when
  ``GreenCubeTop`` spawns on the left side) and pre-stages safely.
- Online Replan Boundary 2: Physically measured 2-cube tower (``BlueBaseBlock`` +
  ``RedCubeMid``, ``MeasuredTowerSettleState`` stage 2) drives
  ``replan_top_stack_from_measured_mid()`` to stack ``GreenCubeTop`` onto
  ``RedCubeMid``, followed by simultaneous dual-arm retreat and 3-cube settle dwell.

Explicitly ``unqualified`` (live GPU ``HOLD``) until guarded ``N=1`` OVPhysX
certification and Stage 2 rendering receipts exist.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.core.geometry import CUBE_EDGE_M, CUBE_MASS_KG, TABLE_POS_M, TABLE_SIZE_M
from bimanual_so101.core.task_contract import STRICT_HOME_TOL_DEG
from bimanual_so101.factory.contracts import (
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
from bimanual_so101.factory.tasks.cooperative_stack_cpu import (
    cube_transform as _cube_transform_sg,
    tilt as _matrix_tilt_deg,
    verts as _cube_verts,
)
from bimanual_so101.factory.tasks.cooperative_stack_native import (
    MEASURED_BASE_MAX_ANG_VEL_RAD_S,
    MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG,
    MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M,
    MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M,
    MEASURED_BASE_MAX_LIN_VEL_MPS,
    MEASURED_BASE_MAX_PAD_FORCE_N,
    MEASURED_BASE_MAX_TILT_DEG,
    MEASURED_BASE_MAX_XY_DRIFT_M,
    MEASURED_BASE_MIN_SETTLE_DWELL_S,
    MEASURED_BASE_TABLE_FORCE_MAX_N,
    MEASURED_BASE_TABLE_FORCE_MIN_N,
    MEASURED_BASE_WORKSPACE_XY_HALF_M,
    MEASURED_BASE_Z_MAX_M,
    MEASURED_BASE_Z_MIN_M,
    MeasuredBaseSettleState,
    _measured_base_transform_sg,
    _quat_xyzw_tilt_deg,
    _quat_xyzw_yaw_deg,
    compute_phase2_tape_sha256,
)
from bimanual_so101.factory.tasks.cube_stack import (
    FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M,
    _append_chunk,
    _dwell,
    _pace_segment,
    audit_pickup_approach_fixed_finger,
    solve_canonical_adaptive_pickup,
    solve_multi_pitch_ik,
)
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import sg_xy_to_usd_xy, usd_xy_to_sg_xy
from bimanual_so101.schedulegen.contracts import (
    CAMERA_CUBE_MIN_CLEARANCE_M,
    GRIPPER_OPEN_RAD,
    LEFT_GRASP_CLOSED_RAD,
    RIGHT_GRASP_TIGHT_RAD,
    TABLETOP_CUBE_GRASP_CLOSED_RAD,
    SINGLE_ARM_SOFT_MAX_RAD,
    SINGLE_ARM_SOFT_MIN_RAD,
    WRIST_CAMERA_TABLE_MIN_Z_M,
    make_se3_z,
)
from bimanual_so101.schedulegen.kinematics import (
    camera_table_clearance,
    camera_to_cube_clearance,
    fixed_finger_cube_top_margin_m,
    forward_kinematics,
    get_arm_base_xyz,
    gripper_table_clearance,
    inter_arm_clearance,
    solve_ik_5dof,
    use_arm_layout,
)
from bimanual_so101.schedulegen.motion_planner import _decimate_dense_path, plan_connecting_segment
from bimanual_so101.schedulegen.skill_extractor import (
    _Q_H1_L_BACK,
    _Q_H1_L_DOWN,
    _Q_H1_L_HO,
    _Q_H1_L_MID,
    _Q_H1_R_GRASP,
    _Q_H1_R_PRE,
    _Q_H1_R_VIA,
    _make_pitched_topdown_tcp,
    fold_cube_yaw_symmetry,
)

COOP_BIMANUAL_TASK_ID = "cooperative_stack_bimanual_v1"
COOP_BIMANUAL_GENERATOR_ID = "cooperative_bimanual_replan_v1"
COOP_BIMANUAL_MAX_PLAN_STEPS = 1800

COOP_BIMANUAL_NOMINAL_BLUE_XY_USD: tuple[float, float] = (0.34, -0.10)
COOP_BIMANUAL_NOMINAL_RED_XY_USD: tuple[float, float] = (-0.34, -0.10)
COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD: tuple[float, float] = (0.26, -0.04)
COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD: tuple[float, float] = (-0.26, -0.04)
COOP_BIMANUAL_NOMINAL_TARGET_XY_USD: tuple[float, float] = (-0.04, -0.23)

COOP_BIMANUAL_GRIPPER_TABLE_MIN_M = 0.0091
COOP_BIMANUAL_CAMERA_TABLE_MIN_M = 0.0150
COOP_BIMANUAL_INTER_ARM_MIN_M = 0.0140
COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M = 0.0250
COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG = 10.0
COOP_BIMANUAL_STACK_XY_TOL_M = 0.018
COOP_BIMANUAL_STACK_DZ_MIN_M = 0.036
COOP_BIMANUAL_STACK_DZ_MAX_M = 0.045
COOP_BIMANUAL_STAGE2_BASE_TABLE_MIN_N = 0.80
COOP_BIMANUAL_STAGE2_BASE_TABLE_MAX_N = 1.60
COOP_BIMANUAL_MID_BASE_FORCE_MIN_N = 0.30
COOP_BIMANUAL_MID_BASE_FORCE_MAX_N = 0.75
COOP_BIMANUAL_MIN_CUBE_SEPARATION_M = 0.075

COOP_BIMANUAL_QUALIFICATION = QualificationRecord(
    status="unqualified",
    cpu_verified=False,
    gpu_physics_qualified=False,
    gpu_render_qualified=False,
    sim2real_qualified=False,
    evidence_summary=(
        "Concurrent 3-cube bimanual cooperative stacking task, dual measured-settle "
        "online replan interfaces (Stage 1->2 and Stage 2->3), native scene config "
        "builder, 60 Hz evaluator, and Stage 1 receipt validator verified on CPU only. "
        "Zero live GPU physics or render runs."
    ),
    blockers=(
        "No live GPU Stage 1/2 execution yet; requires guarded N=1 OVPhysX certification "
        "with both physically measured tower settle boundaries and online replans.",
        "Requires --allow-unqualified / --allow-unqualified-task and explicit dual-asset contract.",
    ),
)

ALLOWED_COOP_BIMANUAL_OVERRIDES: frozenset[str] = frozenset(
    {
        "blue_cube_xy_usd",
        "red_cube_xy_usd",
        "green_cube_xy_usd",
        "stack_target_xy_usd",
        "blue_cube_yaw_deg",
        "red_cube_yaw_deg",
        "green_cube_yaw_deg",
        "green_spawn_side",
    }
)

MEASURED_TOWER_DICT_KEYS: frozenset[str] = frozenset(
    {
        "source",
        "used_measured_pose",
        "replan_stage",
        "t_s",
        "base_xy_usd",
        "base_z_m",
        "base_yaw_deg",
        "base_tilt_deg",
        "base_pose_xyzw",
        "base_lin_vel_mps",
        "base_ang_vel_rad_s",
        "base_target_xy_drift_m",
        "base_lin_speed_mps",
        "base_ang_speed_rad_s",
        "base_table_force_n",
        "mid_xy_usd",
        "mid_z_m",
        "mid_yaw_deg",
        "mid_tilt_deg",
        "mid_pose_xyzw",
        "mid_lin_vel_mps",
        "mid_ang_vel_rad_s",
        "mid_lin_speed_mps",
        "mid_ang_speed_rad_s",
        "mid_base_xy_err_m",
        "mid_base_dz_m",
        "mid_base_force_n",
        "mid_table_force_n",
        "max_settled_pad_force_n",
        "settle_dwell_s",
        "min_concurrent_inter_arm_clearance_m",
        "staging_arm",
        "staging_arm_q_6d",
        "staging_arm_home_err_deg",
        "staging_arm_hold_force_n",
        "staging_cube_z_m",
        "retreating_arm_q_6d",
        "requested_target_xy_usd",
        "green_spawn_side",
    }
)

_PD_SAFE_ARM_RATE = 0.028
_PD_SAFE_JAW_RATE = 0.032

__all__ = [
    "ALLOWED_COOP_BIMANUAL_OVERRIDES",
    "COOP_BIMANUAL_CAMERA_TABLE_MIN_M",
    "COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M",
    "COOP_BIMANUAL_GENERATOR_ID",
    "COOP_BIMANUAL_GRIPPER_TABLE_MIN_M",
    "COOP_BIMANUAL_INTER_ARM_MIN_M",
    "COOP_BIMANUAL_MAX_PLAN_STEPS",
    "COOP_BIMANUAL_NOMINAL_BLUE_XY_USD",
    "COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD",
    "COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD",
    "COOP_BIMANUAL_NOMINAL_RED_XY_USD",
    "COOP_BIMANUAL_NOMINAL_TARGET_XY_USD",
    "COOP_BIMANUAL_QUALIFICATION",
    "COOP_BIMANUAL_TASK_ID",
    "CooperativeBimanualStackGenerator",
    "MEASURED_TOWER_DICT_KEYS",
    "MeasuredBaseSettleState",
    "MeasuredTowerSettleState",
    "ReplannedBimanualPhaseResult",
    "build_cooperative_stack_bimanual_task_spec",
    "check_tower_settle_freshness",
    "compute_phase2_tape_sha256",
    "replan_mid_stack_from_measured_base",
    "replan_top_stack_from_measured_mid",
    "validate_cooperative_bimanual_overrides",
]


def _is_finite_real(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _wrapped_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    return abs(((float(a_deg) - float(b_deg) + 180.0) % 360.0) - 180.0)


def _quat_xyzw_ang_diff_deg(q_a_xyzw: Sequence[float], q_b_xyzw: Sequence[float]) -> float:
    r_a = Rotation.from_quat(np.asarray(q_a_xyzw, dtype=np.float64)).as_matrix()
    r_b = Rotation.from_quat(np.asarray(q_b_xyzw, dtype=np.float64)).as_matrix()
    return float(np.degrees(Rotation.from_matrix(r_b.T @ r_a).magnitude()))


def _yaw_deg_to_xyzw(yaw_deg: float) -> list[float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def _obj_pose_xyzw(xy: Sequence[float], z_m: float, yaw_deg: float) -> list[float]:
    return [float(xy[0]), float(xy[1]), float(z_m), *_yaw_deg_to_xyzw(yaw_deg)]


def _validate_xy_bounded(name: str, val: Any, center: tuple[float, float], tol: float) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"Override {name!r} must be [x, y], got {val!r}")
    if not all(_is_finite_real(x) for x in val):
        raise ValueError(f"Override {name!r} entries must be finite non-bool reals, got {val!r}")
    fx, fy = float(val[0]), float(val[1])
    if abs(fx - center[0]) > tol + 1e-10 or abs(fy - center[1]) > tol + 1e-10:
        raise ValueError(
            f"Override {name!r}={[fx, fy]} outside bounded +/-{tol * 1000.0:.1f} mm workspace around {list(center)}"
        )
    return [fx, fy]


def validate_cooperative_bimanual_overrides(scene_overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate ``cooperative_stack_bimanual_v1`` scene overrides fail-closed."""
    if scene_overrides is None:
        return {}
    if not isinstance(scene_overrides, Mapping):
        raise ValueError(f"scene_overrides must be a mapping, got {type(scene_overrides).__name__}")
    raw = dict(scene_overrides)
    unknown = sorted(set(raw) - ALLOWED_COOP_BIMANUAL_OVERRIDES)
    if unknown:
        raise ValueError(f"Unknown scene_overrides for {COOP_BIMANUAL_GENERATOR_ID}: {unknown}")

    out: dict[str, Any] = {}
    if "green_spawn_side" in raw:
        side = raw["green_spawn_side"]
        if not isinstance(side, str) or side not in ("right", "left"):
            raise ValueError(f"Override 'green_spawn_side' must be 'right' or 'left', got {side!r}")
        out["green_spawn_side"] = side

    if "blue_cube_xy_usd" in raw:
        out["blue_cube_xy_usd"] = _validate_xy_bounded(
            "blue_cube_xy_usd", raw["blue_cube_xy_usd"], COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, 0.008
        )
    if "red_cube_xy_usd" in raw:
        out["red_cube_xy_usd"] = _validate_xy_bounded(
            "red_cube_xy_usd", raw["red_cube_xy_usd"], COOP_BIMANUAL_NOMINAL_RED_XY_USD, 0.008
        )
    if "stack_target_xy_usd" in raw:
        out["stack_target_xy_usd"] = _validate_xy_bounded(
            "stack_target_xy_usd", raw["stack_target_xy_usd"], COOP_BIMANUAL_NOMINAL_TARGET_XY_USD, 0.006
        )

    if "green_cube_xy_usd" in raw:
        gv = raw["green_cube_xy_usd"]
        if not isinstance(gv, (list, tuple)) or len(gv) != 2 or not all(_is_finite_real(x) for x in gv):
            raise ValueError(f"Override 'green_cube_xy_usd' must be finite [x, y], got {gv!r}")
        gx, gy = float(gv[0]), float(gv[1])
        inferred_side = "left" if gx < 0.0 else "right"
        if "green_spawn_side" in out and out["green_spawn_side"] != inferred_side:
            raise ValueError(
                f"Override green_cube_xy_usd={[gx, gy]} conflicts with green_spawn_side={out['green_spawn_side']!r}"
            )
        center = (
            COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD
            if inferred_side == "left"
            else COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD
        )
        out["green_cube_xy_usd"] = _validate_xy_bounded("green_cube_xy_usd", [gx, gy], center, 0.008)
        out["green_spawn_side"] = inferred_side

    for yk in ("blue_cube_yaw_deg", "red_cube_yaw_deg", "green_cube_yaw_deg"):
        if yk in raw:
            yv = raw[yk]
            if not _is_finite_real(yv) or abs(float(yv)) > 5.0:
                raise ValueError(f"Override {yk!r}={yv!r} must be finite within [-5.0, +5.0] deg")
            out[yk] = float(yv)

    # Verify pairwise spawn separation among the 3 initial cubes.
    side_eff = out.get("green_spawn_side", "right")
    blue_xy = out.get("blue_cube_xy_usd", COOP_BIMANUAL_NOMINAL_BLUE_XY_USD)
    red_xy = out.get("red_cube_xy_usd", COOP_BIMANUAL_NOMINAL_RED_XY_USD)
    green_default = (
        COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD if side_eff == "left" else COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD
    )
    green_xy = out.get("green_cube_xy_usd", green_default)
    for lbl, a, b in (
        ("BlueBaseBlock vs RedCubeMid", blue_xy, red_xy),
        ("BlueBaseBlock vs GreenCubeTop", blue_xy, green_xy),
        ("RedCubeMid vs GreenCubeTop", red_xy, green_xy),
    ):
        dist = math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))
        if dist < COOP_BIMANUAL_MIN_CUBE_SEPARATION_M:
            raise ValueError(f"Insufficient initial cube separation for {lbl}: {dist:.4f} m < {COOP_BIMANUAL_MIN_CUBE_SEPARATION_M} m")
    return out


@dataclass(frozen=True)
class MeasuredTowerSettleState:
    """Immutable physically measured tower settle state at Boundary 1 or Boundary 2."""

    source: str
    replan_stage: int  # 1 = BlueBaseBlock settled (left pre-staged); 2 = Blue+Red settled (right pre-staged)
    t_s: float
    base_pose_xyzw: tuple[float, ...]
    base_lin_vel_mps: tuple[float, float, float]
    base_ang_vel_rad_s: tuple[float, float, float]
    base_table_force_n: float
    max_settled_pad_force_n: float
    settle_dwell_s: float
    min_concurrent_inter_arm_clearance_m: float
    staging_arm: str
    staging_arm_q_6d: tuple[float, ...]
    staging_arm_hold_force_n: float
    staging_cube_z_m: float
    retreating_arm_q_6d: tuple[float, ...]
    requested_target_xy_usd: tuple[float, float]
    mid_pose_xyzw: tuple[float, ...] | None = None
    mid_lin_vel_mps: tuple[float, float, float] | None = None
    mid_ang_vel_rad_s: tuple[float, float, float] | None = None
    mid_base_force_n: float | None = None
    mid_table_force_n: float = 0.0
    green_spawn_side: str = "right"

    def validate(self, embodiment: EmbodimentSpec | None = None) -> dict[str, Any]:
        """Fail-closed validation of physical provenance, settled tower geometry, forces, and concurrency."""
        if self.source != "measured_physics_state":
            raise ValueError(
                f"MeasuredTowerSettleState.source must be 'measured_physics_state', got {self.source!r}"
            )
        if type(self.replan_stage) is not int or self.replan_stage not in (1, 2):
            raise ValueError(f"MeasuredTowerSettleState.replan_stage must be 1 or 2, got {self.replan_stage!r}")
        if not _is_finite_real(self.t_s) or float(self.t_s) <= 0.0:
            raise ValueError(f"MeasuredTowerSettleState.t_s must be finite > 0.0, got {self.t_s!r}")
        if self.green_spawn_side not in ("right", "left"):
            raise ValueError(f"green_spawn_side must be 'right' or 'left', got {self.green_spawn_side!r}")

        expected_staging = "left" if self.replan_stage == 1 else "right"
        if self.staging_arm != expected_staging:
            raise ValueError(
                f"replan_stage={self.replan_stage} requires staging_arm={expected_staging!r}, got {self.staging_arm!r}"
            )

        pose = np.asarray(self.base_pose_xyzw, dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f"base_pose_xyzw must be 7 finite floats, got shape {pose.shape}")
        if abs(float(np.linalg.norm(pose[3:7])) - 1.0) > 1e-3:
            raise ValueError("base_pose_xyzw quaternion must be unit length")

        req_xy = np.asarray(self.requested_target_xy_usd, dtype=np.float64)
        if req_xy.shape != (2,) or not np.isfinite(req_xy).all():
            raise ValueError("requested_target_xy_usd must be 2 finite floats")

        lin_v = np.asarray(self.base_lin_vel_mps, dtype=np.float64)
        ang_v = np.asarray(self.base_ang_vel_rad_s, dtype=np.float64)
        if lin_v.shape != (3,) or ang_v.shape != (3,) or not np.isfinite(lin_v).all() or not np.isfinite(ang_v).all():
            raise ValueError("base velocities must be finite (3,) vectors")

        base_tilt_deg = _quat_xyzw_tilt_deg(pose[3:7])
        if base_tilt_deg > MEASURED_BASE_MAX_TILT_DEG:
            raise ValueError(f"Measured base tilt {base_tilt_deg:.3f} deg > {MEASURED_BASE_MAX_TILT_DEG} deg")
        if not (MEASURED_BASE_Z_MIN_M <= float(pose[2]) <= MEASURED_BASE_Z_MAX_M):
            raise ValueError(
                f"Measured base z={float(pose[2]):.5f} m outside [{MEASURED_BASE_Z_MIN_M}, {MEASURED_BASE_Z_MAX_M}] m"
            )
        target_xy_drift_m = float(np.linalg.norm(pose[:2] - req_xy))
        if target_xy_drift_m > MEASURED_BASE_MAX_XY_DRIFT_M:
            raise ValueError(
                f"Measured base drifted {target_xy_drift_m * 1000.0:.2f} mm > {MEASURED_BASE_MAX_XY_DRIFT_M * 1000.0:.1f} mm"
            )
        nom_xy = np.asarray(COOP_BIMANUAL_NOMINAL_TARGET_XY_USD, dtype=np.float64)
        if (
            abs(float(pose[0]) - float(nom_xy[0])) > MEASURED_BASE_WORKSPACE_XY_HALF_M + 1e-9
            or abs(float(pose[1]) - float(nom_xy[1])) > MEASURED_BASE_WORKSPACE_XY_HALF_M + 1e-9
        ):
            raise ValueError(
                f"Measured base XY {pose[:2].tolist()} outside +/-{MEASURED_BASE_WORKSPACE_XY_HALF_M * 1000.0:.1f} mm workspace"
            )

        base_lin_speed = float(np.linalg.norm(lin_v))
        base_ang_speed = float(np.linalg.norm(ang_v))
        if base_lin_speed >= MEASURED_BASE_MAX_LIN_VEL_MPS or base_ang_speed >= MEASURED_BASE_MAX_ANG_VEL_RAD_S:
            raise ValueError(
                f"Measured base not at rest: lin={base_lin_speed:.5f} m/s, ang={base_ang_speed:.5f} rad/s"
            )

        if self.replan_stage == 1:
            if not _is_finite_real(self.base_table_force_n) or not (
                MEASURED_BASE_TABLE_FORCE_MIN_N <= float(self.base_table_force_n) <= MEASURED_BASE_TABLE_FORCE_MAX_N
            ):
                raise ValueError(
                    f"Stage-1 base_table_force_n={self.base_table_force_n!r} outside "
                    f"[{MEASURED_BASE_TABLE_FORCE_MIN_N}, {MEASURED_BASE_TABLE_FORCE_MAX_N}] N"
                )
            if self.mid_pose_xyzw is not None or self.mid_base_force_n is not None:
                raise ValueError("Stage-1 MeasuredTowerSettleState must not populate mid_pose_xyzw/mid_base_force_n")
            mid_dict: dict[str, Any] = {
                "mid_xy_usd": None,
                "mid_z_m": None,
                "mid_yaw_deg": None,
                "mid_tilt_deg": None,
                "mid_pose_xyzw": None,
                "mid_lin_vel_mps": None,
                "mid_ang_vel_rad_s": None,
                "mid_lin_speed_mps": None,
                "mid_ang_speed_rad_s": None,
                "mid_base_xy_err_m": None,
                "mid_base_dz_m": None,
                "mid_base_force_n": None,
                "mid_table_force_n": float(self.mid_table_force_n),
            }
        else:
            if not _is_finite_real(self.base_table_force_n) or not (
                COOP_BIMANUAL_STAGE2_BASE_TABLE_MIN_N <= float(self.base_table_force_n) <= COOP_BIMANUAL_STAGE2_BASE_TABLE_MAX_N
            ):
                raise ValueError(
                    f"Stage-2 base_table_force_n={self.base_table_force_n!r} outside "
                    f"[{COOP_BIMANUAL_STAGE2_BASE_TABLE_MIN_N}, {COOP_BIMANUAL_STAGE2_BASE_TABLE_MAX_N}] N"
                )
            if self.mid_pose_xyzw is None or self.mid_lin_vel_mps is None or self.mid_ang_vel_rad_s is None:
                raise ValueError("Stage-2 MeasuredTowerSettleState requires mid_pose_xyzw and mid velocities")
            mpose = np.asarray(self.mid_pose_xyzw, dtype=np.float64)
            if mpose.shape != (7,) or not np.isfinite(mpose).all():
                raise ValueError(f"mid_pose_xyzw must be 7 finite floats, got shape {mpose.shape}")
            if abs(float(np.linalg.norm(mpose[3:7])) - 1.0) > 1e-3:
                raise ValueError("mid_pose_xyzw quaternion must be unit length")
            mlv = np.asarray(self.mid_lin_vel_mps, dtype=np.float64)
            mav = np.asarray(self.mid_ang_vel_rad_s, dtype=np.float64)
            if mlv.shape != (3,) or mav.shape != (3,) or not np.isfinite(mlv).all() or not np.isfinite(mav).all():
                raise ValueError("mid velocities must be finite (3,) vectors")
            mid_tilt_deg = _quat_xyzw_tilt_deg(mpose[3:7])
            if mid_tilt_deg > MEASURED_BASE_MAX_TILT_DEG:
                raise ValueError(f"Measured RedCubeMid tilt {mid_tilt_deg:.3f} deg > {MEASURED_BASE_MAX_TILT_DEG} deg")
            mid_xy_err = float(np.linalg.norm(mpose[:2] - pose[:2]))
            mid_dz = float(mpose[2] - pose[2])
            if mid_xy_err > COOP_BIMANUAL_STACK_XY_TOL_M:
                raise ValueError(
                    f"Measured RedCubeMid XY offset {mid_xy_err * 1000.0:.2f} mm > {COOP_BIMANUAL_STACK_XY_TOL_M * 1000.0:.1f} mm"
                )
            if not (COOP_BIMANUAL_STACK_DZ_MIN_M <= mid_dz <= COOP_BIMANUAL_STACK_DZ_MAX_M):
                raise ValueError(
                    f"Measured RedCubeMid dZ={mid_dz * 1000.0:.2f} mm outside "
                    f"[{COOP_BIMANUAL_STACK_DZ_MIN_M * 1000.0:.1f}, {COOP_BIMANUAL_STACK_DZ_MAX_M * 1000.0:.1f}] mm"
                )
            mid_lin_speed = float(np.linalg.norm(mlv))
            mid_ang_speed = float(np.linalg.norm(mav))
            if mid_lin_speed >= MEASURED_BASE_MAX_LIN_VEL_MPS or mid_ang_speed >= MEASURED_BASE_MAX_ANG_VEL_RAD_S:
                raise ValueError(
                    f"Measured RedCubeMid not at rest: lin={mid_lin_speed:.5f} m/s, ang={mid_ang_speed:.5f} rad/s"
                )
            if not _is_finite_real(self.mid_base_force_n) or not (
                COOP_BIMANUAL_MID_BASE_FORCE_MIN_N <= float(self.mid_base_force_n) <= COOP_BIMANUAL_MID_BASE_FORCE_MAX_N
            ):
                raise ValueError(
                    f"Stage-2 mid_base_force_n={self.mid_base_force_n!r} outside "
                    f"[{COOP_BIMANUAL_MID_BASE_FORCE_MIN_N}, {COOP_BIMANUAL_MID_BASE_FORCE_MAX_N}] N"
                )
            if not _is_finite_real(self.mid_table_force_n) or float(self.mid_table_force_n) >= MEASURED_BASE_MAX_PAD_FORCE_N:
                raise ValueError(
                    f"Stage-2 RedCubeMid touching table: mid_table_force_n={self.mid_table_force_n!r} N >= {MEASURED_BASE_MAX_PAD_FORCE_N} N"
                )
            mid_dict = {
                "mid_xy_usd": [float(mpose[0]), float(mpose[1])],
                "mid_z_m": float(mpose[2]),
                "mid_yaw_deg": _quat_xyzw_yaw_deg(mpose[3:7]),
                "mid_tilt_deg": mid_tilt_deg,
                "mid_pose_xyzw": [float(x) for x in mpose],
                "mid_lin_vel_mps": [float(x) for x in mlv],
                "mid_ang_vel_rad_s": [float(x) for x in mav],
                "mid_lin_speed_mps": mid_lin_speed,
                "mid_ang_speed_rad_s": mid_ang_speed,
                "mid_base_xy_err_m": mid_xy_err,
                "mid_base_dz_m": mid_dz,
                "mid_base_force_n": float(self.mid_base_force_n),
                "mid_table_force_n": float(self.mid_table_force_n),
            }

        if not _is_finite_real(self.max_settled_pad_force_n) or float(self.max_settled_pad_force_n) >= MEASURED_BASE_MAX_PAD_FORCE_N:
            raise ValueError(
                f"Settled tower cube still contacted by gripper pad: {self.max_settled_pad_force_n!r} N >= {MEASURED_BASE_MAX_PAD_FORCE_N} N"
            )
        if not _is_finite_real(self.settle_dwell_s) or float(self.settle_dwell_s) < MEASURED_BASE_MIN_SETTLE_DWELL_S - 1e-9:
            raise ValueError(
                f"Measured tower settle_dwell_s={self.settle_dwell_s!r} < {MEASURED_BASE_MIN_SETTLE_DWELL_S} s"
            )
        if (
            not _is_finite_real(self.min_concurrent_inter_arm_clearance_m)
            or float(self.min_concurrent_inter_arm_clearance_m) < COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M - 1e-9
        ):
            raise ValueError(
                f"min_concurrent_inter_arm_clearance_m={self.min_concurrent_inter_arm_clearance_m!r} < "
                f"{COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M} m (25 mm concurrent clearance required)"
            )

        q_stage = np.asarray(self.staging_arm_q_6d, dtype=np.float64)
        q_ret = np.asarray(self.retreating_arm_q_6d, dtype=np.float64)
        if q_stage.shape != (6,) or q_ret.shape != (6,) or not np.isfinite(q_stage).all() or not np.isfinite(q_ret).all():
            raise ValueError("staging_arm_q_6d and retreating_arm_q_6d must be finite (6,) vectors")

        emb = embodiment if embodiment is not None else canonical_so101_embodiment()
        q_home_stage = np.asarray(
            emb.q_home_left_rad if self.staging_arm == "left" else emb.q_home_right_rad,
            dtype=np.float64,
        )
        staging_home_err_deg = float(np.degrees(np.max(np.abs(q_stage[:5] - q_home_stage[:5]))))
        if staging_home_err_deg < COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG:
            raise ValueError(
                f"Non-concurrent staging arm ({self.staging_arm}) appears parked at home: "
                f"home_err={staging_home_err_deg:.2f} deg < {COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG} deg"
            )
        if not _is_finite_real(self.staging_arm_hold_force_n) or float(self.staging_arm_hold_force_n) < MEASURED_BASE_MAX_PAD_FORCE_N:
            raise ValueError(
                f"Staging arm ({self.staging_arm}) not holding pre-staged cube: "
                f"hold_force={self.staging_arm_hold_force_n!r} N < {MEASURED_BASE_MAX_PAD_FORCE_N} N"
            )
        if not _is_finite_real(self.staging_cube_z_m) or float(self.staging_cube_z_m) < 0.060:
            raise ValueError(
                f"Pre-staged cube not lifted off table: staging_cube_z_m={self.staging_cube_z_m!r} < 0.060 m"
            )

        return {
            "source": self.source,
            "used_measured_pose": True,
            "replan_stage": int(self.replan_stage),
            "t_s": float(self.t_s),
            "base_xy_usd": [float(pose[0]), float(pose[1])],
            "base_z_m": float(pose[2]),
            "base_yaw_deg": _quat_xyzw_yaw_deg(pose[3:7]),
            "base_tilt_deg": base_tilt_deg,
            "base_pose_xyzw": [float(x) for x in pose],
            "base_lin_vel_mps": [float(x) for x in lin_v],
            "base_ang_vel_rad_s": [float(x) for x in ang_v],
            "base_target_xy_drift_m": target_xy_drift_m,
            "base_lin_speed_mps": base_lin_speed,
            "base_ang_speed_rad_s": base_ang_speed,
            "base_table_force_n": float(self.base_table_force_n),
            **mid_dict,
            "max_settled_pad_force_n": float(self.max_settled_pad_force_n),
            "settle_dwell_s": float(self.settle_dwell_s),
            "min_concurrent_inter_arm_clearance_m": float(self.min_concurrent_inter_arm_clearance_m),
            "staging_arm": self.staging_arm,
            "staging_arm_q_6d": [float(x) for x in q_stage],
            "staging_arm_home_err_deg": staging_home_err_deg,
            "staging_arm_hold_force_n": float(self.staging_arm_hold_force_n),
            "staging_cube_z_m": float(self.staging_cube_z_m),
            "retreating_arm_q_6d": [float(x) for x in q_ret],
            "requested_target_xy_usd": [float(req_xy[0]), float(req_xy[1])],
            "green_spawn_side": self.green_spawn_side,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.validate()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MeasuredTowerSettleState:
        """Strictly parse and validate a serialized ``MeasuredTowerSettleState`` mapping."""
        if not isinstance(raw, Mapping):
            raise ValueError(f"measured_tower_state must be a mapping, got {type(raw).__name__}")
        raw_keys = set(raw.keys())
        if raw_keys != MEASURED_TOWER_DICT_KEYS:
            missing = sorted(MEASURED_TOWER_DICT_KEYS - raw_keys)
            extra = sorted(raw_keys - MEASURED_TOWER_DICT_KEYS)
            raise ValueError(f"measured_tower_state keys mismatch (missing={missing}, extra={extra})")
        if raw.get("used_measured_pose") is not True:
            raise ValueError("measured_tower_state.used_measured_pose must be strict bool True")
        if not isinstance(raw.get("source"), str):
            raise ValueError("measured_tower_state.source must be a string")
        stage = raw.get("replan_stage")
        if type(stage) is not int or stage not in (1, 2):
            raise ValueError(f"measured_tower_state.replan_stage must be strict int 1 or 2, got {stage!r}")

        def _req_real(key: str) -> float:
            val = raw.get(key)
            if not _is_finite_real(val):
                raise ValueError(f"measured_tower_state.{key} must be finite non-bool real, got {val!r}")
            return float(val)

        def _req_vec(key: str, n: int) -> tuple[float, ...]:
            val = raw.get(key)
            if not isinstance(val, (list, tuple)) or len(val) != n:
                raise ValueError(f"measured_tower_state.{key} must be a sequence of length {n}")
            out: list[float] = []
            for idx, item in enumerate(val):
                if not _is_finite_real(item):
                    raise ValueError(f"measured_tower_state.{key}[{idx}] must be finite non-bool real, got {item!r}")
                out.append(float(item))
            return tuple(out)

        base_pose = _req_vec("base_pose_xyzw", 7)
        base_lv = _req_vec("base_lin_vel_mps", 3)
        base_av = _req_vec("base_ang_vel_rad_s", 3)
        req_xy = _req_vec("requested_target_xy_usd", 2)
        base_xy = _req_vec("base_xy_usd", 2)
        stage_q = _req_vec("staging_arm_q_6d", 6)
        ret_q = _req_vec("retreating_arm_q_6d", 6)

        if stage == 1:
            mid_pose = None
            mid_lv = None
            mid_av = None
            mid_base_f = None
        else:
            mid_pose = _req_vec("mid_pose_xyzw", 7)
            mid_lv = _req_vec("mid_lin_vel_mps", 3)
            mid_av = _req_vec("mid_ang_vel_rad_s", 3)
            mid_base_f = _req_real("mid_base_force_n")

        inst = cls(
            source=str(raw["source"]),
            replan_stage=stage,
            t_s=_req_real("t_s"),
            base_pose_xyzw=base_pose,
            base_lin_vel_mps=(base_lv[0], base_lv[1], base_lv[2]),
            base_ang_vel_rad_s=(base_av[0], base_av[1], base_av[2]),
            base_table_force_n=_req_real("base_table_force_n"),
            mid_pose_xyzw=mid_pose,
            mid_lin_vel_mps=(mid_lv[0], mid_lv[1], mid_lv[2]) if mid_lv is not None else None,
            mid_ang_vel_rad_s=(mid_av[0], mid_av[1], mid_av[2]) if mid_av is not None else None,
            mid_base_force_n=mid_base_f,
            mid_table_force_n=_req_real("mid_table_force_n"),
            max_settled_pad_force_n=_req_real("max_settled_pad_force_n"),
            settle_dwell_s=_req_real("settle_dwell_s"),
            min_concurrent_inter_arm_clearance_m=_req_real("min_concurrent_inter_arm_clearance_m"),
            staging_arm=str(raw.get("staging_arm", "")),
            staging_arm_q_6d=stage_q,
            staging_arm_hold_force_n=_req_real("staging_arm_hold_force_n"),
            staging_cube_z_m=_req_real("staging_cube_z_m"),
            retreating_arm_q_6d=ret_q,
            requested_target_xy_usd=(req_xy[0], req_xy[1]),
            green_spawn_side=str(raw.get("green_spawn_side", "")),
        )
        canon = inst.validate()

        if max(abs(base_xy[0] - canon["base_xy_usd"][0]), abs(base_xy[1] - canon["base_xy_usd"][1])) > 1e-6:
            raise ValueError("measured_tower_state.base_xy_usd mismatches base_pose_xyzw[:2]")
        if abs(_req_real("base_z_m") - canon["base_z_m"]) > 1e-6:
            raise ValueError("measured_tower_state.base_z_m mismatches base_pose_xyzw[2]")
        if _wrapped_angle_diff_deg(_req_real("base_yaw_deg"), canon["base_yaw_deg"]) > 1e-4:
            raise ValueError("measured_tower_state.base_yaw_deg mismatches base_pose_xyzw quaternion")
        if abs(_req_real("base_tilt_deg") - canon["base_tilt_deg"]) > 1e-4:
            raise ValueError("measured_tower_state.base_tilt_deg mismatches base_pose_xyzw quaternion")
        if abs(_req_real("base_target_xy_drift_m") - canon["base_target_xy_drift_m"]) > 1e-6:
            raise ValueError("measured_tower_state.base_target_xy_drift_m mismatches pose/target")
        if abs(_req_real("base_lin_speed_mps") - canon["base_lin_speed_mps"]) > 1e-6:
            raise ValueError("measured_tower_state.base_lin_speed_mps mismatches base_lin_vel_mps")
        if abs(_req_real("base_ang_speed_rad_s") - canon["base_ang_speed_rad_s"]) > 1e-6:
            raise ValueError("measured_tower_state.base_ang_speed_rad_s mismatches base_ang_vel_rad_s")
        if abs(_req_real("staging_arm_home_err_deg") - canon["staging_arm_home_err_deg"]) > 1e-4:
            raise ValueError("measured_tower_state.staging_arm_home_err_deg mismatches staging_arm_q_6d")

        if stage == 2:
            mid_xy = _req_vec("mid_xy_usd", 2)
            if max(abs(mid_xy[0] - canon["mid_xy_usd"][0]), abs(mid_xy[1] - canon["mid_xy_usd"][1])) > 1e-6:
                raise ValueError("measured_tower_state.mid_xy_usd mismatches mid_pose_xyzw[:2]")
            if abs(_req_real("mid_z_m") - canon["mid_z_m"]) > 1e-6:
                raise ValueError("measured_tower_state.mid_z_m mismatches mid_pose_xyzw[2]")
            if _wrapped_angle_diff_deg(_req_real("mid_yaw_deg"), canon["mid_yaw_deg"]) > 1e-4:
                raise ValueError("measured_tower_state.mid_yaw_deg mismatches mid_pose_xyzw quaternion")
            if abs(_req_real("mid_tilt_deg") - canon["mid_tilt_deg"]) > 1e-4:
                raise ValueError("measured_tower_state.mid_tilt_deg mismatches mid_pose_xyzw quaternion")
            if abs(_req_real("mid_base_xy_err_m") - canon["mid_base_xy_err_m"]) > 1e-6:
                raise ValueError("measured_tower_state.mid_base_xy_err_m mismatches base/mid poses")
            if abs(_req_real("mid_base_dz_m") - canon["mid_base_dz_m"]) > 1e-6:
                raise ValueError("measured_tower_state.mid_base_dz_m mismatches base/mid z")
            if abs(_req_real("mid_lin_speed_mps") - canon["mid_lin_speed_mps"]) > 1e-6:
                raise ValueError("measured_tower_state.mid_lin_speed_mps mismatches mid_lin_vel_mps")
            if abs(_req_real("mid_ang_speed_rad_s") - canon["mid_ang_speed_rad_s"]) > 1e-6:
                raise ValueError("measured_tower_state.mid_ang_speed_rad_s mismatches mid_ang_vel_rad_s")
        else:
            for k in (
                "mid_xy_usd",
                "mid_z_m",
                "mid_yaw_deg",
                "mid_tilt_deg",
                "mid_pose_xyzw",
                "mid_lin_vel_mps",
                "mid_ang_vel_rad_s",
                "mid_lin_speed_mps",
                "mid_ang_speed_rad_s",
                "mid_base_xy_err_m",
                "mid_base_dz_m",
                "mid_base_force_n",
            ):
                if raw.get(k) is not None:
                    raise ValueError(f"Stage-1 measured_tower_state.{k} must be None")
        return inst


def check_tower_settle_freshness(
    latched: MeasuredTowerSettleState,
    fresh: MeasuredTowerSettleState,
) -> dict[str, float]:
    """Enforce <= 2.0 mm XY, <= 1.0 mm Z, and <= 2.0 deg angular latch-to-replan freshness."""
    latched.validate()
    fresh.validate()
    if latched.replan_stage != fresh.replan_stage:
        raise ValueError(
            f"Cannot compare freshness across stages {latched.replan_stage} vs {fresh.replan_stage}"
        )
    if float(fresh.t_s) < float(latched.t_s) - 1e-6:
        raise ValueError(f"stale_timestamp_regression: fresh t_s={fresh.t_s} < latched {latched.t_s}")

    base_xy_drift = float(
        np.linalg.norm(
            np.asarray(fresh.base_pose_xyzw[:2], dtype=np.float64)
            - np.asarray(latched.base_pose_xyzw[:2], dtype=np.float64)
        )
    )
    base_z_drift = abs(float(fresh.base_pose_xyzw[2]) - float(latched.base_pose_xyzw[2]))
    base_ang_drift = _quat_xyzw_ang_diff_deg(fresh.base_pose_xyzw[3:7], latched.base_pose_xyzw[3:7])

    xy_max = base_xy_drift
    z_max = base_z_drift
    ang_max = base_ang_drift
    out: dict[str, float] = {
        "base_xy_m": base_xy_drift,
        "base_z_m": base_z_drift,
        "base_ang_deg": base_ang_drift,
    }
    if latched.replan_stage == 2:
        assert latched.mid_pose_xyzw is not None and fresh.mid_pose_xyzw is not None
        mid_xy_drift = float(
            np.linalg.norm(
                np.asarray(fresh.mid_pose_xyzw[:2], dtype=np.float64)
                - np.asarray(latched.mid_pose_xyzw[:2], dtype=np.float64)
            )
        )
        mid_z_drift = abs(float(fresh.mid_pose_xyzw[2]) - float(latched.mid_pose_xyzw[2]))
        mid_ang_drift = _quat_xyzw_ang_diff_deg(fresh.mid_pose_xyzw[3:7], latched.mid_pose_xyzw[3:7])
        xy_max = max(xy_max, mid_xy_drift)
        z_max = max(z_max, mid_z_drift)
        ang_max = max(ang_max, mid_ang_drift)
        out.update(
            {
                "mid_xy_m": mid_xy_drift,
                "mid_z_m": mid_z_drift,
                "mid_ang_deg": mid_ang_drift,
            }
        )

    out["xy_m"] = xy_max
    out["z_m"] = z_max
    out["ang_deg"] = ang_max
    if (
        xy_max > MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M
        or z_max > MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M
        or ang_max > MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG
    ):
        label = (
            "stale_measured_base_drifted_before_replan1"
            if latched.replan_stage == 1
            else "stale_measured_mid_tower_drifted_before_replan2"
        )
        raise ValueError(
            f"{label}: xy={xy_max * 1000.0:.3f}mm (max {MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M * 1000.0:.1f}mm), "
            f"z={z_max * 1000.0:.3f}mm (max {MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M * 1000.0:.1f}mm), "
            f"ang={ang_max:.3f}deg (max {MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG:.1f}deg)"
        )
    return out


@dataclass(frozen=True)
class ReplannedBimanualPhaseResult:
    """Validated online-replanned Stage-2 or Stage-3 float64 phase tape and audit report."""

    replan_stage: int
    phase_tape_12d: np.ndarray
    phase_events: dict[str, int]
    measured_tower_summary: dict[str, Any]
    clearance_report: dict[str, Any]
    phase_motion_sha256: str
    used_measured_pose: bool = True
    replan_from_measured_tower: bool = True
    concurrent_dual_arm_ticks: int = 0
    min_concurrent_inter_arm_mm: float = 0.0
    cross_side_handover_used: bool = False


# ---------------------------------------------------------------------------
# Internal calibrated pickup, drop, and concurrent synchronization helpers
# ---------------------------------------------------------------------------


def _solve_pitched_top_pickup(
    arm: Literal["left", "right"],
    cube_xy_usd: tuple[float, float],
    cube_yaw_deg: float,
    *,
    lift_z_m: float = 0.145,
) -> dict[str, Any]:
    """Solve calibrated 20-30 deg pitched pickup for high-reach Layer-3 stacking.

    Preserves all calibrated SO-101 guards across grasp endpoint AND 31 descent samples:
    fixed-finger margin >= 1.0 mm, gripper-table >= 9.1 mm, camera-table >= 15.0 mm,
    and camera-to-cube >= 12.5 mm.
    """
    g_closed = TABLETOP_CUBE_GRASP_CLOSED_RAD
    cx, cy = usd_xy_to_sg_xy(float(cube_xy_usd[0]), float(cube_xy_usd[1]))
    yaw_sg_rad = math.radians(float(cube_yaw_deg) - 90.0)
    yaw_folded = fold_cube_yaw_symmetry(yaw_sg_rad)
    T_cube = make_se3_z((cx, cy, 0.020), yaw_sg_rad)
    base = get_arm_base_xyz(arm)
    r_vec = np.array([cx - base[0], cy - base[1]], dtype=np.float64)
    r_dir = r_vec / float(np.linalg.norm(r_vec))
    pan_seed = float(np.clip(-math.atan2(cy - base[1], cx - base[0]), -1.85, 1.85))
    alphas = np.linspace(0.0, 1.0, 31)

    best: tuple[float, dict[str, Any]] | None = None
    for pitch_t in (0.42, 0.50, 0.35):
        for z_t in (0.025, 0.0265):
            for m in (2, 1, -1, 0):
                jaw_yaw = yaw_folded + m * (0.5 * math.pi)
                c_jaw, s_jaw = math.cos(jaw_yaw), math.sin(jaw_yaw)
                tx = cx + 0.00140 * c_jaw
                ty = cy + 0.00140 * s_jaw
                for roll_init in (-1.45, -0.55, 0.0, 0.55, 1.45):
                    T_gr = _make_pitched_topdown_tcp((tx, ty, z_t), jaw_yaw, r_dir, pitch_t)
                    T_pre = _make_pitched_topdown_tcp((tx, ty, 0.072), jaw_yaw, r_dir, pitch_t + 0.05)
                    seed = np.array([pan_seed, 0.0, 0.5, 0.7, roll_init], dtype=np.float64)
                    q_gr = solve_ik_5dof(T_gr, seed, arm=arm, min_tcp_z=0.0090, max_iters=80)
                    fk_gr = forward_kinematics(q_gr, arm)
                    pos_err = float(np.linalg.norm(fk_gr.T_tcp[:3, 3] - np.array([tx, ty, z_t])))
                    if (
                        pos_err > 0.0022
                        or gripper_table_clearance(fk_gr, g_closed) < COOP_BIMANUAL_GRIPPER_TABLE_MIN_M
                        or gripper_table_clearance(fk_gr, GRIPPER_OPEN_RAD) < COOP_BIMANUAL_GRIPPER_TABLE_MIN_M
                        or camera_table_clearance(fk_gr) < WRIST_CAMERA_TABLE_MIN_Z_M
                        or camera_to_cube_clearance(fk_gr, T_cube) < CAMERA_CUBE_MIN_CLEARANCE_M
                        or np.any(q_gr < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                        or np.any(q_gr > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
                    ):
                        continue
                    ff_gr = fixed_finger_cube_top_margin_m(fk_gr, (cx, cy), yaw_sg_rad)
                    if ff_gr < FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M:
                        continue

                    q_pre = solve_ik_5dof(T_pre, q_gr, arm=arm, min_tcp_z=0.0090, max_iters=80)
                    fk_pre = forward_kinematics(q_pre, arm)
                    if (
                        float(np.linalg.norm(fk_pre.T_tcp[:3, 3] - np.array([tx, ty, 0.072]))) > 0.0025
                        or gripper_table_clearance(fk_pre, GRIPPER_OPEN_RAD) < COOP_BIMANUAL_GRIPPER_TABLE_MIN_M
                        or camera_table_clearance(fk_pre) < WRIST_CAMERA_TABLE_MIN_Z_M
                        or camera_to_cube_clearance(fk_pre, T_cube) < CAMERA_CUBE_MIN_CLEARANCE_M
                        or np.any(q_pre < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                        or np.any(q_pre > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
                    ):
                        continue

                    ok_desc = True
                    min_ff = float("inf")
                    min_cc = float("inf")
                    for a in alphas:
                        qa = q_pre + float(a) * (q_gr - q_pre)
                        fka = forward_kinematics(qa, arm)
                        ff = fixed_finger_cube_top_margin_m(fka, (cx, cy), yaw_sg_rad)
                        cc = camera_to_cube_clearance(fka, T_cube)
                        if (
                            ff < FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M
                            or cc < CAMERA_CUBE_MIN_CLEARANCE_M
                            or gripper_table_clearance(fka, GRIPPER_OPEN_RAD) < COOP_BIMANUAL_GRIPPER_TABLE_MIN_M
                            or camera_table_clearance(fka) < WRIST_CAMERA_TABLE_MIN_Z_M
                        ):
                            ok_desc = False
                            break
                        min_ff = min(min_ff, ff)
                        min_cc = min(min_cc, cc)
                    if not ok_desc:
                        continue

                    T_lift = _make_pitched_topdown_tcp((cx, cy, float(lift_z_m)), jaw_yaw, r_dir, pitch_t)
                    q_lift = solve_ik_5dof(T_lift, q_gr, arm=arm, min_tcp_z=0.0090, max_iters=80)
                    fk_lift = forward_kinematics(q_lift, arm)
                    if (
                        float(np.linalg.norm(fk_lift.T_tcp[:3, 3] - np.array([cx, cy, float(lift_z_m)]))) > 0.0040
                        or gripper_table_clearance(fk_lift, g_closed) < COOP_BIMANUAL_GRIPPER_TABLE_MIN_M
                        or camera_table_clearance(fk_lift) < WRIST_CAMERA_TABLE_MIN_Z_M
                        or np.any(q_lift < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                        or np.any(q_lift > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
                    ):
                        continue

                    cost = abs(float(q_gr[4])) - 10.0 * min(min_ff, 0.005)
                    rel = np.linalg.inv(fk_gr.T_tcp) @ _cube_transform_sg(
                        cube_xy_usd, 0.020, math.radians(float(cube_yaw_deg))
                    )
                    cand = {
                        "q_pre_pick": q_pre.copy(),
                        "q_grasp": q_gr.copy(),
                        "q_lift": q_lift.copy(),
                        "rel_tcp_to_cube": rel,
                        "pitch_rad": float(pitch_t),
                        "min_descent_ff_mm": float(min_ff * 1000.0),
                        "min_descent_cc_mm": float(min_cc * 1000.0),
                    }
                    if best is None or cost < best[0]:
                        best = (cost, cand)
            if best is not None and best[1]["min_descent_ff_mm"] >= 2.0:
                return best[1]
    if best is None:
        raise ValueError(
            f"Calibrated pitched pickup failed fixed-finger/clearance gates for {arm} at {cube_xy_usd}"
        )
    return best[1]


def _solve_canonical_pickup_with_rel(
    arm: Literal["left", "right"],
    cube_xy_usd: tuple[float, float],
    cube_yaw_deg: float,
    *,
    lift_z_m: float = 0.120,
    home_pose_preset: str = "folded_home_v1",
) -> dict[str, Any]:
    g_closed = TABLETOP_CUBE_GRASP_CLOSED_RAD
    pk = solve_canonical_adaptive_pickup(
        arm,
        (float(cube_xy_usd[0]), float(cube_xy_usd[1])),
        float(cube_yaw_deg) - 90.0,
        lift_z_m=float(lift_z_m),
        grasp_jaw_rad=g_closed,
        home_pose_preset=home_pose_preset,
    )
    if pk is None:
        raise ValueError(f"Canonical adaptive pickup failed for {arm} at {cube_xy_usd} yaw={cube_yaw_deg:.2f} deg")
    fk_gr = forward_kinematics(pk["q_grasp"], arm)
    rel = np.linalg.inv(fk_gr.T_tcp) @ _cube_transform_sg(
        cube_xy_usd, 0.020, math.radians(float(cube_yaw_deg))
    )
    out = dict(pk)
    out["rel_tcp_to_cube"] = rel
    return out


def _h1_right_side_rel_tcp_to_cube() -> np.ndarray:
    """Return calibrated H1 handover right-arm side-grasp ``inv(T_tcp) @ T_cube`` (cube +Z upright)."""
    fk_r_ho = forward_kinematics(_Q_H1_R_GRASP, "right")
    t_cube = np.eye(4, dtype=np.float64)
    t_cube[:3, 3] = fk_r_ho.cube_center
    return np.linalg.inv(fk_r_ho.T_tcp) @ t_cube


def _solve_grasp_relative_drop(
    arm: Literal["left", "right"],
    rel_tcp_to_cube: np.ndarray,
    target_xy_usd: Sequence[float],
    target_z_m: float,
    *,
    q_seed_hint: np.ndarray | None = None,
    side_grasp_mode: bool = False,
    preferred_q_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve calibrated 5-DoF IK placing cube upright at ``(target_xy_usd, target_z_m)``."""
    closed = RIGHT_GRASP_TIGHT_RAD if (arm == "right" and side_grasp_mode) else TABLETOP_CUBE_GRASP_CLOSED_RAD
    tgt_xy = (float(target_xy_usd[0]), float(target_xy_usd[1]))
    target_sg = np.array(usd_xy_to_sg_xy(*tgt_xy), dtype=np.float64)
    base = get_arm_base_xyz(arm)
    radial_ang = math.atan2(float(target_sg[1] - base[1]), float(target_sg[0] - base[0]))
    pan = float(np.clip(-radial_ang, -1.85, 1.85))
    inv_rel = np.linalg.inv(np.asarray(rel_tcp_to_cube, dtype=np.float64))

    inits: list[np.ndarray] = []
    if side_grasp_mode:
        inits.extend(
            [
                np.array([pan, 0.25, 0.95, -1.25, -1.55], dtype=np.float64),
                np.array([pan, -0.30, 1.15, -0.85, -1.55], dtype=np.float64),
                np.array([pan, 0.10, 1.25, -1.35, 1.55], dtype=np.float64),
                _Q_H1_R_GRASP.copy(),
            ]
        )
        yaw_grid = [
            radial_ang + k * (0.5 * math.pi) + math.radians(ddeg)
            for ddeg in (0.0, -3.0, 3.0, -6.0, 6.0)
            for k in (0, 1, 2, 3)
        ]
    else:
        seed_q, _, _, _ = solve_multi_pitch_ik(
            arm,
            tgt_xy,
            float(target_z_m) + 0.006,
            mirror_right=(arm == "right"),
            pitches_deg=(10.0, 0.0, -10.0, -20.0, -30.0),
        )
        inits.append(seed_q)
        if q_seed_hint is not None:
            qh = np.asarray(q_seed_hint, dtype=np.float64)
            inits.append(np.r_[seed_q[0], qh[1:]])
            inits.append(np.array([pan, 0.0, 0.5, 0.7, float(qh[4])], dtype=np.float64))
            inits.append(np.array([pan, 0.2, 0.6, 0.4, float(qh[4])], dtype=np.float64))
        else:
            inits.append(np.array([pan, 0.0, 0.5, 0.7, 0.0], dtype=np.float64))
        yaw_grid = [radial_ang + math.radians(float(deg)) for deg in range(0, 360, 15)]

    best: tuple[float, np.ndarray, np.ndarray, dict[str, Any]] | None = None
    for yaw_sg in yaw_grid:
        Tgoal = np.eye(4, dtype=np.float64)
        Tgoal[:3, 3] = [float(target_sg[0]), float(target_sg[1]), float(target_z_m)]
        Tgoal[:3, :3] = Rotation.from_euler("z", float(yaw_sg)).as_matrix()
        want = Tgoal @ inv_rel
        for init in inits:
            q = solve_ik_5dof(want, init, arm=arm, min_tcp_z=0.0090, max_iters=90)
            fk = forward_kinematics(q, arm)
            release = fk.T_tcp @ rel_tcp_to_cube
            xyerr = float(np.linalg.norm(release[:2, 3] - target_sg))
            zerr = abs(float(release[2, 3]) - float(target_z_m))
            poserr = float(np.linalg.norm(fk.T_tcp[:3, 3] - want[:3, 3]))
            tlt = _matrix_tilt_deg(release)
            gt = min(gripper_table_clearance(fk, closed), gripper_table_clearance(fk, GRIPPER_OPEN_RAD))
            ct = camera_table_clearance(fk)
            if (
                xyerr > 0.0040
                or zerr > 0.0030
                or tlt > 4.0
                or poserr > 0.0030
                or gt < COOP_BIMANUAL_GRIPPER_TABLE_MIN_M
                or ct < COOP_BIMANUAL_CAMERA_TABLE_MIN_M
            ):
                continue
            score = xyerr + zerr + tlt * 1e-4
            if preferred_q_hint is not None:
                score = float(np.linalg.norm(q-np.asarray(preferred_q_hint,dtype=np.float64))) + score
            if best is None or score < best[0]:
                meta = {
                    "drop_xy_error_mm": xyerr * 1000.0,
                    "drop_z_error_mm": zerr * 1000.0,
                    "drop_pos_error_mm": poserr * 1000.0,
                    "drop_tilt_deg": tlt,
                    "drop_gripper_table_mm": gt * 1000.0,
                    "drop_camera_table_mm": ct * 1000.0,
                    "release_center_sg": release[:3, 3].tolist(),
                }
                best = (score, q.copy(), release.copy(), meta)
        if preferred_q_hint is None and best is not None and best[0] < 0.0006:
            break
    if best is None:
        raise ValueError(
            f"{arm}: no calibrated grasp-relative drop at target={tgt_xy}, z={target_z_m:.3f} (side={side_grasp_mode})"
        )
    return best[1], best[2], best[3]


def _solve_elevated_above_drop(
    arm: Literal["left", "right"],
    q_drop: np.ndarray,
    rel_tcp_to_cube: np.ndarray,
    target_xy_usd: Sequence[float],
    elevated_z_m: float,
    *,
    side_grasp_mode: bool = False,
) -> np.ndarray:
    """Solve collision-free elevated pre-/post-place pose directly above ``q_drop``."""
    closed = RIGHT_GRASP_TIGHT_RAD if (arm == "right" and side_grasp_mode) else TABLETOP_CUBE_GRASP_CLOSED_RAD
    fk_drop = forward_kinematics(q_drop, arm)
    T_above = fk_drop.T_tcp.copy()
    dz_up = float(elevated_z_m) - float((fk_drop.T_tcp @ rel_tcp_to_cube)[2, 3])
    T_above[2, 3] = float(fk_drop.T_tcp[2, 3]) + max(0.045, dz_up)
    if side_grasp_mode:
        # Pull slightly back radially as well so fingers slide cleanly clear of the cube side faces.
        base = get_arm_base_xyz(arm)
        rad = fk_drop.T_tcp[:2, 3] - base[:2]
        rn = float(np.linalg.norm(rad))
        if rn > 1e-6:
            T_above[:2, 3] = fk_drop.T_tcp[:2, 3] - 0.025 * (rad / rn)
    q_up = solve_ik_5dof(T_above, q_drop, arm=arm, min_tcp_z=0.0090, max_iters=90)
    fk_up = forward_kinematics(q_up, arm)
    if (
        float(np.linalg.norm(fk_up.T_tcp[:3, 3] - T_above[:3, 3])) <= 0.015
        and gripper_table_clearance(fk_up, closed) >= COOP_BIMANUAL_GRIPPER_TABLE_MIN_M
        and gripper_table_clearance(fk_up, GRIPPER_OPEN_RAD) >= COOP_BIMANUAL_GRIPPER_TABLE_MIN_M
        and camera_table_clearance(fk_up) >= COOP_BIMANUAL_CAMERA_TABLE_MIN_M
    ):
        return q_up
    q_mp, err_mm, _, _ = solve_multi_pitch_ik(
        arm,
        (float(target_xy_usd[0]), float(target_xy_usd[1])),
        float(elevated_z_m),
        q_seed=q_drop,
        mirror_right=(arm == "right"),
        pitches_deg=(15.0, 5.0, -5.0, -15.0, -25.0, -35.0),
    )
    if err_mm > 6.0:
        raise ValueError(f"{arm}: elevated pre-place IK residual {err_mm:.2f} mm > 6.0 mm")
    return q_mp


def _connect_arm(
    qa: np.ndarray,
    ga: float,
    qb: np.ndarray,
    gb: float,
    arm: Literal["left", "right"],
    *,
    carrying: bool = False,
    seed: int = 0,
    arm_rate: float = _PD_SAFE_ARM_RATE,
    jaw_rate: float = _PD_SAFE_JAW_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    qd, gd = plan_connecting_segment(qa, ga, qb, gb, arm, carrying_cube=carrying, seed=int(seed))
    qm, gm = _decimate_dense_path(qd, gd)
    return _pace_segment(qm, gm, arm_rate=arm_rate, jaw_rate=jaw_rate)


def _merge_concurrent_arm_tapes(
    left_6d: np.ndarray,
    right_6d: np.ndarray,
    *,
    left_start_tick: int = 0,
    right_start_tick: int = 0,
) -> np.ndarray:
    """Combine independent `(T_l, 6)` and `(T_r, 6)` arm tapes onto a shared clock with hold padding."""
    l_arr = np.asarray(left_6d, dtype=np.float64)
    r_arr = np.asarray(right_6d, dtype=np.float64)
    t_total = max(int(left_start_tick) + len(l_arr), int(right_start_tick) + len(r_arr))
    out_l = np.empty((t_total, 6), dtype=np.float64)
    out_r = np.empty((t_total, 6), dtype=np.float64)
    if left_start_tick > 0:
        out_l[:left_start_tick] = l_arr[0]
    out_l[left_start_tick : left_start_tick + len(l_arr)] = l_arr
    if left_start_tick + len(l_arr) < t_total:
        out_l[left_start_tick + len(l_arr) :] = l_arr[-1]
    if right_start_tick > 0:
        out_r[:right_start_tick] = r_arr[0]
    out_r[right_start_tick : right_start_tick + len(r_arr)] = r_arr
    if right_start_tick + len(r_arr) < t_total:
        out_r[right_start_tick + len(r_arr) :] = r_arr[-1]
    return np.ascontiguousarray(np.column_stack([out_l, out_r]), dtype=np.float64)


def _build_arm_pick_to_prestage(
    arm: Literal["left", "right"],
    q_start_6d: np.ndarray,
    pk: Mapping[str, Any],
    q_via_5d: np.ndarray,
    *,
    seed: int,
    initial_dwell: int = 4,
) -> tuple[np.ndarray, dict[str, int]]:
    closed = TABLETOP_CUBE_GRASP_CLOSED_RAD
    q0, g0 = np.asarray(q_start_6d[:5], dtype=np.float64), float(q_start_6d[5])
    pp = np.asarray(pk["q_pre_pick"], dtype=np.float64)
    gr = np.asarray(pk["q_grasp"], dtype=np.float64)
    lf = np.asarray(pk["q_lift"], dtype=np.float64)
    qb: list[np.ndarray] = []
    gb: list[np.ndarray] = []
    ev: dict[str, int] = {}

    def _add(q: np.ndarray, g: np.ndarray) -> None:
        _append_chunk(qb, gb, q, g)

    def _cnt() -> int:
        return sum(len(x) for x in qb)

    _add(*_dwell(q0, g0, max(1, int(initial_dwell))))
    _add(*_connect_arm(q0, g0, q_via_5d, GRIPPER_OPEN_RAD, arm, carrying=False, seed=seed))
    _add(*_connect_arm(q_via_5d, GRIPPER_OPEN_RAD, pp, GRIPPER_OPEN_RAD, arm, carrying=False, seed=seed + 1))
    ev["pre_pick"] = _cnt() - 1
    _add(*_pace_segment(np.vstack([pp, gr]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.018, jaw_rate=0.028))
    _add(*_dwell(gr, GRIPPER_OPEN_RAD, 6))
    _add(*_pace_segment(np.vstack([gr, gr]), np.array([GRIPPER_OPEN_RAD, closed]), arm_rate=0.018, jaw_rate=0.028))
    _add(*_dwell(gr, closed, 10))
    ev["grasp_locked"] = _cnt() - 1
    _add(*_pace_segment(np.vstack([gr, lf]), np.array([closed, closed]), arm_rate=0.020, jaw_rate=0.028))
    _add(*_dwell(lf, closed, 12))
    ev["prestage_ready"] = _cnt() - 1
    seq = np.column_stack([np.concatenate(qb), np.concatenate(gb)])
    return seq, ev


def _audit_bimanual_tape(
    tape_12d: np.ndarray,
    emb: EmbodimentSpec,
    *,
    left_carry_intervals: Sequence[tuple[int, int]] = (),
    right_carry_intervals: Sequence[tuple[int, int]] = (),
    cograsp_interval: tuple[int, int] | None = None,
    left_rels: Sequence[np.ndarray | None] = (),
    right_rels: Sequence[np.ndarray | None] = (),
    static_obstacle_verts: Sequence[np.ndarray] = (),
) -> dict[str, Any]:
    """Audit bounds, rates, clearances, payload AABB, and concurrent non-parked dual-arm ticks."""
    arr = np.ascontiguousarray(tape_12d, dtype=np.float64)
    ranges = validate_raw_recovery_action_bounds(arr)
    delta = np.abs(np.diff(arr, axis=0)) if len(arr) > 1 else np.zeros((1, 12), dtype=np.float64)
    max_arm_rate = float(delta[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].max())
    max_jaw_rate = float(delta[:, [5, 11]].max())

    h_l = np.asarray(emb.q_home_left_rad[:5], dtype=np.float64)
    h_r = np.asarray(emb.q_home_right_rad[:5], dtype=np.float64)

    grip_min = 1000.0
    cam_min = 1000.0
    inter_min_all = 1000.0
    inter_min_non_cograsp = 1000.0
    payload_bottom = 1000.0
    payload_intrusion = 0.0
    tilt_max = 0.0
    concurrent_ticks = 0

    for k, q in enumerate(arr):
        f_l = forward_kinematics(q[:5], "left")
        f_r = forward_kinematics(q[6:11], "right")
        g_l, g_r = float(q[5]), float(q[11])
        active_l_rel: np.ndarray | None = None
        car_l = False
        for idx, (s0, s1) in enumerate(left_carry_intervals):
            if s0 <= k < s1:
                car_l = True
                if idx < len(left_rels):
                    active_l_rel = left_rels[idx]
                break
        active_r_rel: np.ndarray | None = None
        car_r = False
        for idx, (s0, s1) in enumerate(right_carry_intervals):
            if s0 <= k < s1:
                car_r = True
                if idx < len(right_rels):
                    active_r_rel = right_rels[idx]
                break
        in_cg = cograsp_interval is not None and cograsp_interval[0] <= k <= cograsp_interval[1]

        grip_min = min(grip_min, gripper_table_clearance(f_l, g_l), gripper_table_clearance(f_r, g_r))
        cam_min = min(cam_min, camera_table_clearance(f_l), camera_table_clearance(f_r))
        ia = inter_arm_clearance(
            f_l,
            f_r,
            left_carrying=car_l,
            right_carrying=car_r,
            cograsp_mode=in_cg,
            left_gripper_q=g_l,
            right_gripper_q=g_r,
        )
        inter_min_all = min(inter_min_all, ia)
        if not in_cg:
            inter_min_non_cograsp = min(inter_min_non_cograsp, ia)

        l_deg = float(np.degrees(np.max(np.abs(q[:5] - h_l))))
        r_deg = float(np.degrees(np.max(np.abs(q[6:11] - h_r))))
        if l_deg >= COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG and r_deg >= COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG:
            concurrent_ticks += 1

        for car, fk, rel in ((car_l, f_l, active_l_rel), (car_r, f_r, active_r_rel)):
            if car and rel is not None:
                t_pay = fk.T_tcp @ rel
                v_pay = _cube_verts(t_pay)
                payload_bottom = min(payload_bottom, float(v_pay[:, 2].min()))
                tilt_max = max(tilt_max, _matrix_tilt_deg(t_pay))
                for obs_v in static_obstacle_verts:
                    ilo = np.maximum(v_pay.min(0), obs_v.min(0))
                    ihi = np.minimum(v_pay.max(0), obs_v.max(0))
                    if np.all(ihi > ilo):
                        payload_intrusion = max(payload_intrusion, float(ihi[2] - ilo[2]))

    return {
        "raw_bounds": bool(ranges["valid"]),
        "max_arm_rate": max_arm_rate,
        "max_jaw_rate": max_jaw_rate,
        "min_gripper_table_mm": grip_min * 1000.0,
        "min_camera_table_mm": cam_min * 1000.0,
        "min_inter_arm_mm": inter_min_all * 1000.0,
        "min_concurrent_inter_arm_mm": inter_min_non_cograsp * 1000.0,
        "min_payload_bottom_mm": payload_bottom * 1000.0 if payload_bottom < 999.0 else 0.0,
        "max_payload_obstacle_overlap_z_mm": payload_intrusion * 1000.0,
        "max_payload_tilt_deg": tilt_max,
        "concurrent_dual_arm_ticks": int(concurrent_ticks),
    }


def _plan_stage1_concurrent(
    *,
    blue_xy_usd: Sequence[float],
    blue_yaw_deg: float,
    red_xy_usd: Sequence[float],
    red_yaw_deg: float,
    target_xy_usd: Sequence[float],
    emb: EmbodimentSpec,
    seed: int,
) -> dict[str, Any]:
    """Plan Stage 1: Right places BlueBaseBlock while Left concurrently picks & pre-stages RedCubeMid."""
    h_l = np.asarray(emb.q_home_left_rad, dtype=np.float64)
    h_r = np.asarray(emb.q_home_right_rad, dtype=np.float64)
    q_via = np.asarray(emb.unfold_via_rad[:5], dtype=np.float64)
    g_ret = float(emb.return_jaw_rad)

    blue_xy = (float(blue_xy_usd[0]), float(blue_xy_usd[1]))
    red_xy = (float(red_xy_usd[0]), float(red_xy_usd[1]))
    tgt_xy = (float(target_xy_usd[0]), float(target_xy_usd[1]))

    pk_r = _solve_canonical_pickup_with_rel("right", blue_xy, float(blue_yaw_deg), lift_z_m=0.120, home_pose_preset=emb.home_pose_preset)
    pk_l = _solve_canonical_pickup_with_rel("left", red_xy, float(red_yaw_deg), lift_z_m=0.120, home_pose_preset=emb.home_pose_preset)

    q_drop_r, p_rel_r, m_drop_r = _solve_grasp_relative_drop(
        "right", pk_r["rel_tcp_to_cube"], tgt_xy, 0.020, q_seed_hint=pk_r["q_grasp"]
    )
    q_pre_r = _solve_elevated_above_drop("right", q_drop_r, pk_r["rel_tcp_to_cube"], tgt_xy, 0.120)

    # Right arm: pick BlueBaseBlock -> place at target -> release -> retreat home + settle dwell
    qb_r: list[np.ndarray] = []
    gb_r: list[np.ndarray] = []
    ev_r: dict[str, int] = {}

    def _add_r(q: np.ndarray, g: np.ndarray) -> None:
        _append_chunk(qb_r, gb_r, q, g)

    def _cnt_r() -> int:
        return sum(len(x) for x in qb_r)

    _add_r(*_dwell(h_r[:5], float(h_r[5]), 4))
    _add_r(*_connect_arm(h_r[:5], float(h_r[5]), q_via, GRIPPER_OPEN_RAD, "right", carrying=False, seed=seed))
    _add_r(*_connect_arm(q_via, GRIPPER_OPEN_RAD, pk_r["q_pre_pick"], GRIPPER_OPEN_RAD, "right", carrying=False, seed=seed + 1))
    ev_r["right_pre_pick"] = _cnt_r() - 1
    _add_r(*_pace_segment(np.vstack([pk_r["q_pre_pick"], pk_r["q_grasp"]]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.018, jaw_rate=0.028))
    _add_r(*_dwell(pk_r["q_grasp"], GRIPPER_OPEN_RAD, 6))
    _add_r(*_pace_segment(np.vstack([pk_r["q_grasp"], pk_r["q_grasp"]]), np.array([GRIPPER_OPEN_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD]), arm_rate=0.018, jaw_rate=0.028))
    _add_r(*_dwell(pk_r["q_grasp"], TABLETOP_CUBE_GRASP_CLOSED_RAD, 10))
    ev_r["right_grasp_locked"] = _cnt_r() - 1
    _add_r(*_pace_segment(np.vstack([pk_r["q_grasp"], pk_r["q_lift"]]), np.array([TABLETOP_CUBE_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD]), arm_rate=0.020, jaw_rate=0.028))
    ev_r["right_lifted"] = _cnt_r() - 1
    _add_r(*_connect_arm(pk_r["q_lift"], TABLETOP_CUBE_GRASP_CLOSED_RAD, q_pre_r, TABLETOP_CUBE_GRASP_CLOSED_RAD, "right", carrying=True, seed=seed + 2))
    ev_r["right_pre_place"] = _cnt_r() - 1
    _add_r(*_pace_segment(np.vstack([q_pre_r, q_drop_r]), np.array([TABLETOP_CUBE_GRASP_CLOSED_RAD, TABLETOP_CUBE_GRASP_CLOSED_RAD]), arm_rate=0.018, jaw_rate=0.028))
    _add_r(*_dwell(q_drop_r, TABLETOP_CUBE_GRASP_CLOSED_RAD, 6))
    _add_r(*_pace_segment(np.vstack([q_drop_r, q_drop_r]), np.array([TABLETOP_CUBE_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.018, jaw_rate=0.028))
    _add_r(*_dwell(q_drop_r, GRIPPER_OPEN_RAD, 12))
    ev_r["right_released"] = _cnt_r() - 1
    _add_r(*_pace_segment(np.vstack([q_drop_r, q_pre_r]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.022, jaw_rate=0.028))
    _add_r(*_connect_arm(q_pre_r, GRIPPER_OPEN_RAD, q_via, GRIPPER_OPEN_RAD, "right", carrying=False, seed=seed + 3))
    _add_r(*_connect_arm(q_via, GRIPPER_OPEN_RAD, h_r[:5], g_ret, "right", carrying=False, seed=seed + 4))
    _add_r(*_dwell(h_r[:5], g_ret, 24))
    ev_r["boundary1_ready"] = _cnt_r() - 1
    r_seq = np.column_stack([np.concatenate(qb_r), np.concatenate(gb_r)])

    # Left arm CONCURRENTLY unfolds, grasps RedCubeMid, and pre-stages safely!
    l_seq, ev_l_raw = _build_arm_pick_to_prestage("left", h_l, pk_l, q_via, seed=seed + 100, initial_dwell=4)
    ev_l = {f"left_{k}": int(v) for k, v in ev_l_raw.items()}

    stage1_tape = _merge_concurrent_arm_tapes(l_seq, r_seq, left_start_tick=0, right_start_tick=0)
    audit = _audit_bimanual_tape(
        stage1_tape,
        emb,
        left_carry_intervals=((ev_l["left_grasp_locked"], len(stage1_tape)),),
        right_carry_intervals=((ev_r["right_grasp_locked"], ev_r["right_released"]),),
        left_rels=(pk_l["rel_tcp_to_cube"],),
        right_rels=(pk_r["rel_tcp_to_cube"],),
    )
    ff_r = audit_pickup_approach_fixed_finger(
        stage1_tape[:, 6:11],
        "right",
        blue_xy,
        float(blue_yaw_deg) - 90.0,
        pre_pick_tick=ev_r["right_pre_pick"],
        grasp_locked_tick=ev_r["right_grasp_locked"],
    )
    ff_l = audit_pickup_approach_fixed_finger(
        stage1_tape[:, :5],
        "left",
        red_xy,
        float(red_yaw_deg) - 90.0,
        pre_pick_tick=ev_l["left_pre_pick"],
        grasp_locked_tick=ev_l["left_grasp_locked"],
    )
    checks = {
        "raw_bounds": audit["raw_bounds"],
        "rates": audit["max_arm_rate"] <= 0.035 + 1e-6 and audit["max_jaw_rate"] <= 0.040 + 1e-6,
        "gripper_table": audit["min_gripper_table_mm"] >= COOP_BIMANUAL_GRIPPER_TABLE_MIN_M * 1000.0,
        "camera_table": audit["min_camera_table_mm"] >= COOP_BIMANUAL_CAMERA_TABLE_MIN_M * 1000.0,
        "concurrent_inter_arm": audit["min_concurrent_inter_arm_mm"] >= COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M * 1000.0,
        "concurrent_motion": audit["concurrent_dual_arm_ticks"] >= 20,
        "fixed_finger_blue": ff_r["min_full_approach_margin_mm"] >= 1.0 and ff_r["min_camera_cube_clr_mm"] >= 12.5,
        "fixed_finger_red": ff_l["min_full_approach_margin_mm"] >= 1.0 and ff_l["min_camera_cube_clr_mm"] >= 12.5,
        "payload_table": audit["min_payload_bottom_mm"] >= -3.0,
    }
    if not all(checks.values()):
        raise ValueError(f"Stage 1 concurrent plan failed safety/clearance checks: {checks} (audit={audit})")

    return {
        "tape_12d": stage1_tape,
        "events": {**ev_r, **ev_l},
        "blue_release_sg": p_rel_r,
        "blue_drop_meta": m_drop_r,
        "left_rel_tcp_to_cube": pk_l["rel_tcp_to_cube"],
        "left_prestage_q_6d": stage1_tape[-1, :6].copy(),
        "right_end_q_6d": stage1_tape[-1, 6:].copy(),
        "audit": audit,
        "checks": checks,
        "ff_blue": ff_r,
        "ff_red": ff_l,
    }


def _open_gripper_cube_vertex_margin_mm(q, jaw, arm, cube_pose):
    """Calibrated existing fixed/moving jaw support vertices vs settled cube frame."""
    from bimanual_so101.schedulegen import kinematics as k
    f=k.forward_kinematics(q,arm);g=f.T_gripper;j=g@k._J_JAW_ORIGIN@k._rotz(float(jaw))
    points=np.vstack([k._GRIPPER_SUPPORT_VERTS_M@g[:3,:3].T+g[:3,3],
                     k._JAW_SUPPORT_VERTS_M@j[:3,:3].T+j[:3,3]])
    local=(points-cube_pose[:3,3])@cube_pose[:3,:3]
    return float(np.min(np.max(np.abs(local)-.020,axis=1))*1000.)

def _measured_post_release_escape(q_drop,q_pre,settled_cube_pose):
    """Open-jaw vertical TCP retreat with fixed wrist roll before high-pose rotation.
    This avoids the low rolling finger sweep observed in actual failure; all dense
    points are checked using calibrated fixed/moving support vertices.
    """
    from scipy.optimize import least_squares
    from bimanual_so101.schedulegen.contracts import SINGLE_ARM_SOFT_MIN_RAD,SINGLE_ARM_SOFT_MAX_RAD
    q=np.asarray(q_drop,dtype=np.float64).copy();pts=[q.copy()]
    start=forward_kinematics(q,"left").T_tcp[:3,3]
    for dz in np.arange(.005,.061,.005):
        tgt=start+np.array([0.,0.,dz]);prev=q.copy()
        def residual(x):
            q2=np.r_[x,q_drop[4]]
            err=(forward_kinematics(q2,"left").T_tcp[:3,3]-tgt)*1000.
            margin=_open_gripper_cube_vertex_margin_mm(q2,GRIPPER_OPEN_RAD,"left",settled_cube_pose)
            return np.r_[err,(x-prev[:4])*.5,max(0.,3.-margin)*5.]
        r=least_squares(residual,prev[:4],bounds=(SINGLE_ARM_SOFT_MIN_RAD[:4],SINGLE_ARM_SOFT_MAX_RAD[:4]),max_nfev=100)
        q=np.r_[r.x,q_drop[4]]
        err=float(np.linalg.norm(forward_kinematics(q,"left").T_tcp[:3,3]-tgt))
        if not r.success or err>.001:
            raise ValueError("Measured post-release escape 5DoF position failure")
        pts.append(q.copy())
    pts.append(np.asarray(q_pre,dtype=np.float64).copy())
    qs,gs=_pace_segment(np.asarray(pts),np.full(len(pts),GRIPPER_OPEN_RAD),arm_rate=.018,jaw_rate=.028)
    margins=[_open_gripper_cube_vertex_margin_mm(qj,gj,"left",settled_cube_pose) for qj,gj in zip(qs,gs)]
    if min(margins)<1.0:
        raise ValueError(f"Measured post-release open gripper/cube vertex margin unsafe: {min(margins):.3f} mm")
    return qs,gs,{"min_post_release_vertex_margin_mm":min(margins),"retreat_ticks":len(qs),
                  "fixed_wrist_roll_lift_m":.060,"min_margin_after_first5_mm":min(margins[5:])}

def replan_mid_stack_from_measured_base(
    *,
    measured_tower: MeasuredTowerSettleState,
    red_cube_xy_usd: Sequence[float],
    red_cube_yaw_deg: float,
    green_cube_xy_usd: Sequence[float],
    green_cube_yaw_deg: float,
    green_spawn_side: str | None = None,
    left_rel_tcp_to_cube: np.ndarray | None = None,
    measured_grasp_retreat: bool = False,
    embodiment: EmbodimentSpec | None = None,
    seed: int = 970400,
    stage1_steps_executed: int = 0,
    max_total_steps: int = COOP_BIMANUAL_MAX_PLAN_STEPS,
) -> ReplannedBimanualPhaseResult:
    """Replan Stage-2 (Left stacks RedCubeMid; Right concurrently grasps GreenCubeTop) from measured BlueBaseBlock."""
    emb = embodiment if embodiment is not None else canonical_so101_embodiment()
    if emb.spec_digest() != canonical_so101_embodiment().spec_digest():
        raise ValueError("replan_mid_stack_from_measured_base requires canonical parallel folded-home embodiment")
    tower_summary = measured_tower.validate(emb)
    if measured_tower.replan_stage != 1:
        raise ValueError(f"replan_mid_stack_from_measured_base requires replan_stage=1, got {measured_tower.replan_stage}")
    if type(stage1_steps_executed) is not int or stage1_steps_executed < 0:
        raise ValueError(f"stage1_steps_executed must be non-negative int, got {stage1_steps_executed!r}")
    if type(max_total_steps) is not int or max_total_steps <= 0:
        raise ValueError(f"max_total_steps must be positive int, got {max_total_steps!r}")

    side = str(green_spawn_side if green_spawn_side is not None else measured_tower.green_spawn_side)
    if side not in ("right", "left"):
        raise ValueError(f"green_spawn_side must be 'right' or 'left', got {side!r}")

    red_xy = (float(red_cube_xy_usd[0]), float(red_cube_xy_usd[1]))
    green_xy = (float(green_cube_xy_usd[0]), float(green_cube_xy_usd[1]))
    if not all(math.isfinite(v) for v in (*red_xy, *green_xy)) or not (
        _is_finite_real(red_cube_yaw_deg) and _is_finite_real(green_cube_yaw_deg)
    ):
        raise ValueError("red/green cube coordinates and yaws must be finite")

    base_xy_usd = (float(tower_summary["base_xy_usd"][0]), float(tower_summary["base_xy_usd"][1]))
    base_z_m = float(tower_summary["base_z_m"])
    target_mid_z_m = base_z_m + float(CUBE_EDGE_M)
    t_base_sg = _measured_base_transform_sg(tower_summary["base_pose_xyzw"])
    base_verts = _cube_verts(t_base_sg)

    q_via = np.asarray(emb.unfold_via_rad[:5], dtype=np.float64)
    q_left_start = np.asarray(measured_tower.staging_arm_q_6d, dtype=np.float64)
    q_right_start = np.asarray(measured_tower.retreating_arm_q_6d, dtype=np.float64)

    with use_arm_layout(emb.arm_layout_preset):
        if left_rel_tcp_to_cube is None:
            pk_red = _solve_canonical_pickup_with_rel(
                "left", red_xy, float(red_cube_yaw_deg), lift_z_m=0.120, home_pose_preset=emb.home_pose_preset
            )
            rel_l = pk_red["rel_tcp_to_cube"]
        else:
            rel_l = np.asarray(left_rel_tcp_to_cube, dtype=np.float64)
            if rel_l.shape != (4, 4) or not np.isfinite(rel_l).all():
                raise ValueError("left_rel_tcp_to_cube must be finite (4, 4)")

        preferred_drop=None
        if measured_grasp_retreat:
            if left_rel_tcp_to_cube is None:
                raise ValueError("Measured grasp retreat requires explicit actual relation")
            # Preserve the existing nominal, previously physical branch preference
            # while solving the ACTUAL grasp-relative destination with the same gates.
            nominal_pickup=_solve_canonical_pickup_with_rel(
                "left",red_xy,float(red_cube_yaw_deg),lift_z_m=.120,home_pose_preset=emb.home_pose_preset)
            preferred_drop,_,_=_solve_grasp_relative_drop(
                "left",nominal_pickup["rel_tcp_to_cube"],base_xy_usd,target_mid_z_m,q_seed_hint=q_left_start[:5])
        q_drop_l, p_rel_l, m_drop_l = _solve_grasp_relative_drop(
            "left", rel_l, base_xy_usd, target_mid_z_m, q_seed_hint=q_left_start[:5],preferred_q_hint=preferred_drop
        )
        q_pre_l = _solve_elevated_above_drop("left", q_drop_l, rel_l, base_xy_usd, target_mid_z_m + 0.065)

        # Left arm stacks RedCubeMid onto measured BlueBaseBlock from pre-stage!
        qb_l: list[np.ndarray] = []
        gb_l: list[np.ndarray] = []
        ev: dict[str, int] = {}

        def _add_l(q: np.ndarray, g: np.ndarray) -> None:
            _append_chunk(qb_l, gb_l, q, g)

        def _cnt_l() -> int:
            return sum(len(x) for x in qb_l)

        _add_l(*_dwell(q_left_start[:5], float(q_left_start[5]), 2))
        _add_l(*_connect_arm(q_left_start[:5], float(q_left_start[5]), q_pre_l, LEFT_GRASP_CLOSED_RAD, "left", carrying=True, seed=int(seed) + 201))
        ev["left_pre_place"] = _cnt_l() - 1
        _add_l(*_pace_segment(np.vstack([q_pre_l, q_drop_l]), np.array([LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=0.018, jaw_rate=0.028))
        _add_l(*_dwell(q_drop_l, LEFT_GRASP_CLOSED_RAD, 6))
        _add_l(*_pace_segment(np.vstack([q_drop_l, q_drop_l]), np.array([LEFT_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.018, jaw_rate=0.028))
        _add_l(*_dwell(q_drop_l, GRIPPER_OPEN_RAD, 12))
        ev["left_released"] = _cnt_l() - 1
        _escape_report=None
        if measured_grasp_retreat:
            qe,ge,_escape_report=_measured_post_release_escape(q_drop_l,q_pre_l,p_rel_l)
            _add_l(qe,ge)
        else:
            _add_l(*_pace_segment(np.vstack([q_drop_l, q_pre_l]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.022, jaw_rate=0.028))
        ev["left_post_place"] = _cnt_l() - 1

        cograsp_interval: tuple[int, int] | None = None
        cross_side_used = False

        if side == "right":
            # Left retreats to clear standby (q_via) while Right CONCURRENTLY picks & pre-stages GreenCubeTop!
            _add_l(*_connect_arm(q_pre_l, GRIPPER_OPEN_RAD, q_via, GRIPPER_OPEN_RAD, "left", carrying=False, seed=int(seed) + 202))
            _add_l(*_dwell(q_via, GRIPPER_OPEN_RAD, 20))
            ev["left_standby_ready"] = _cnt_l() - 1
            l_seq = np.column_stack([np.concatenate(qb_l), np.concatenate(gb_l)])

            pk_g = _solve_pitched_top_pickup("right", green_xy, float(green_cube_yaw_deg), lift_z_m=0.145)
            r_seq, ev_r_raw = _build_arm_pick_to_prestage("right", q_right_start, pk_g, q_via, seed=int(seed) + 300, initial_dwell=2)
            # Launch Right arm concurrently while Left arm approaches & retreats from RedCubeMid!
            r_start = max(2, ev["left_pre_place"] // 2)
            stage2_tape = _merge_concurrent_arm_tapes(l_seq, r_seq, left_start_tick=0, right_start_tick=r_start)
            ev["right_pre_pick"] = r_start + int(ev_r_raw["pre_pick"])
            ev["right_grasp_locked"] = r_start + int(ev_r_raw["grasp_locked"])
            ev["right_prestage_ready"] = r_start + int(ev_r_raw["prestage_ready"])
            ev["boundary2_ready"] = len(stage2_tape) - 1

            ff_g = audit_pickup_approach_fixed_finger(
                stage2_tape[:, 6:11],
                "right",
                green_xy,
                float(green_cube_yaw_deg) - 90.0,
                pre_pick_tick=ev["right_pre_pick"],
                grasp_locked_tick=ev["right_grasp_locked"],
            )
            rel_right_green = pk_g["rel_tcp_to_cube"]
            audit = _audit_bimanual_tape(
                stage2_tape,
                emb,
                left_carry_intervals=((0, ev["left_released"]),),
                right_carry_intervals=((ev["right_grasp_locked"], len(stage2_tape)),),
                left_rels=(rel_l,),
                right_rels=(rel_right_green,),
                static_obstacle_verts=(base_verts,),
            )
        else:
            # Cross-side handover mode: GreenCubeTop spawns on the LEFT side!
            # Left picks GreenCubeTop -> calibrated H1 handover pose while Right concurrently unfolds to _Q_H1_R_VIA ->
            # calibrated H1 bilateral co-grasp -> Left peels down/back to clear standby while Right pre-stages!
            cross_side_used = True
            pk_g_l = _solve_canonical_pickup_with_rel(
                "left", green_xy, float(green_cube_yaw_deg), lift_z_m=0.120, home_pose_preset=emb.home_pose_preset
            )
            _add_l(*_connect_arm(q_pre_l, GRIPPER_OPEN_RAD, q_via, GRIPPER_OPEN_RAD, "left", carrying=False, seed=int(seed) + 202))
            _add_l(*_connect_arm(q_via, GRIPPER_OPEN_RAD, pk_g_l["q_pre_pick"], GRIPPER_OPEN_RAD, "left", carrying=False, seed=int(seed) + 203))
            ev["left_green_pre_pick"] = _cnt_l() - 1
            _add_l(*_pace_segment(np.vstack([pk_g_l["q_pre_pick"], pk_g_l["q_grasp"]]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.018, jaw_rate=0.028))
            _add_l(*_dwell(pk_g_l["q_grasp"], GRIPPER_OPEN_RAD, 6))
            _add_l(*_pace_segment(np.vstack([pk_g_l["q_grasp"], pk_g_l["q_grasp"]]), np.array([GRIPPER_OPEN_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=0.018, jaw_rate=0.028))
            _add_l(*_dwell(pk_g_l["q_grasp"], LEFT_GRASP_CLOSED_RAD, 10))
            ev["left_green_grasp_locked"] = _cnt_l() - 1
            _add_l(*_pace_segment(np.vstack([pk_g_l["q_grasp"], pk_g_l["q_lift"]]), np.array([LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD]), arm_rate=0.020, jaw_rate=0.028))
            _add_l(*_connect_arm(pk_g_l["q_lift"], LEFT_GRASP_CLOSED_RAD, _Q_H1_L_MID, LEFT_GRASP_CLOSED_RAD, "left", carrying=True, seed=int(seed) + 204))
            _add_l(*_connect_arm(_Q_H1_L_MID, LEFT_GRASP_CLOSED_RAD, _Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, "left", carrying=True, seed=int(seed) + 205))
            _add_l(*_dwell(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, 6))
            l_ho_arr_tick = _cnt_l() - 1
            ev["handover_left_arrived"] = l_ho_arr_tick

            # Right concurrently unfolds from home to _Q_H1_R_VIA (44.7 mm clearance to _Q_H1_L_HO!)
            qb_r: list[np.ndarray] = []
            gb_r: list[np.ndarray] = []

            def _add_r2(q: np.ndarray, g: np.ndarray) -> None:
                _append_chunk(qb_r, gb_r, q, g)

            def _cnt_r2() -> int:
                return sum(len(x) for x in qb_r)

            _add_r2(*_dwell(q_right_start[:5], float(q_right_start[5]), 2))
            _add_r2(*_connect_arm(q_right_start[:5], float(q_right_start[5]), q_via, GRIPPER_OPEN_RAD, "right", carrying=False, seed=int(seed) + 301))
            _add_r2(*_connect_arm(q_via, GRIPPER_OPEN_RAD, _Q_H1_R_VIA, GRIPPER_OPEN_RAD, "right", carrying=False, seed=int(seed) + 302))
            r_via_len = _cnt_r2()

            # Launch Right arm concurrently while Left picks & lifts GreenCubeTop so Right arrives at _Q_H1_R_VIA in time.
            r_start = max(ev["left_post_place"], l_ho_arr_tick - r_via_len)
            r_arr_via_tick = r_start + r_via_len - 1
            sync_transfer_start = max(l_ho_arr_tick, r_arr_via_tick) + 2

            # Pad both arms to sync_transfer_start.
            if sync_transfer_start > l_ho_arr_tick:
                _add_l(*_dwell(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, sync_transfer_start - l_ho_arr_tick + 1))
            if sync_transfer_start > r_arr_via_tick:
                _add_r2(*_dwell(_Q_H1_R_VIA, GRIPPER_OPEN_RAD, sync_transfer_start - r_arr_via_tick + 1))

            # Handover transfer (calibrated H1 co-grasp): Right _Q_H1_R_VIA -> _Q_H1_R_PRE -> _Q_H1_R_GRASP -> close jaw -> dual hold!
            cg_start = sync_transfer_start
            _add_r2(*_pace_segment(np.vstack([_Q_H1_R_VIA, _Q_H1_R_PRE]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.020, jaw_rate=0.028))
            _add_r2(*_pace_segment(np.vstack([_Q_H1_R_PRE, _Q_H1_R_GRASP]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.018, jaw_rate=0.028))
            _add_r2(*_dwell(_Q_H1_R_GRASP, GRIPPER_OPEN_RAD, 4))
            _add_r2(*_pace_segment(np.vstack([_Q_H1_R_GRASP, _Q_H1_R_GRASP]), np.array([GRIPPER_OPEN_RAD, RIGHT_GRASP_TIGHT_RAD]), arm_rate=0.018, jaw_rate=0.028))
            _add_r2(*_dwell(_Q_H1_R_GRASP, RIGHT_GRASP_TIGHT_RAD, 14))
            r_locked_tick = r_start + _cnt_r2() - 1
            ev["right_grasp_locked"] = r_locked_tick
            ev["handover_dual_locked"] = r_locked_tick

            # Hold Left at _Q_H1_L_HO through bilateral overlap, then open jaw and peel down/back to q_via!
            if r_locked_tick > _cnt_l() - 1:
                _add_l(*_dwell(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, r_locked_tick - (_cnt_l() - 1) + 1))
            _add_l(*_pace_segment(np.vstack([_Q_H1_L_HO, _Q_H1_L_HO]), np.array([LEFT_GRASP_CLOSED_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.018, jaw_rate=0.028))
            _add_l(*_dwell(_Q_H1_L_HO, GRIPPER_OPEN_RAD, 6))
            ev["handover_left_released"] = _cnt_l() - 1
            _add_l(*_pace_segment(np.vstack([_Q_H1_L_HO, _Q_H1_L_DOWN]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.020, jaw_rate=0.028))
            _add_l(*_pace_segment(np.vstack([_Q_H1_L_DOWN, _Q_H1_L_BACK]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.022, jaw_rate=0.028))
            cg_end = _cnt_l() - 1
            _add_l(*_connect_arm(_Q_H1_L_BACK, GRIPPER_OPEN_RAD, q_via, GRIPPER_OPEN_RAD, "left", carrying=False, seed=int(seed) + 206))
            _add_l(*_dwell(q_via, GRIPPER_OPEN_RAD, 16))
            ev["left_standby_ready"] = _cnt_l() - 1

            # Right holds pre-staged _Q_H1_R_GRASP (223 mm clear of q_via!) through Boundary 2.
            _add_r2(*_dwell(_Q_H1_R_GRASP, RIGHT_GRASP_TIGHT_RAD, 16))
            l_seq = np.column_stack([np.concatenate(qb_l), np.concatenate(gb_l)])
            r_seq = np.column_stack([np.concatenate(qb_r), np.concatenate(gb_r)])
            stage2_tape = _merge_concurrent_arm_tapes(l_seq, r_seq, left_start_tick=0, right_start_tick=r_start)
            ev["right_prestage_ready"] = len(stage2_tape) - 1
            ev["boundary2_ready"] = len(stage2_tape) - 1
            cograsp_interval = (cg_start, cg_end)

            ff_g = audit_pickup_approach_fixed_finger(
                stage2_tape[:, :5],
                "left",
                green_xy,
                float(green_cube_yaw_deg) - 90.0,
                pre_pick_tick=ev["left_green_pre_pick"],
                grasp_locked_tick=ev["left_green_grasp_locked"],
            )
            rel_right_green = _h1_right_side_rel_tcp_to_cube()
            audit = _audit_bimanual_tape(
                stage2_tape,
                emb,
                left_carry_intervals=(
                    (0, ev["left_released"]),
                    (ev["left_green_grasp_locked"], ev["handover_left_released"]),
                ),
                right_carry_intervals=((ev["right_grasp_locked"], len(stage2_tape)),),
                cograsp_interval=cograsp_interval,
                left_rels=(rel_l, pk_g_l["rel_tcp_to_cube"]),
                right_rels=(rel_right_green,),
                static_obstacle_verts=(base_verts,),
            )

    if stage1_steps_executed + len(stage2_tape) > max_total_steps:
        raise ValueError(
            f"Replanned Stage 2 exceeds max_total_steps ({stage1_steps_executed} + {len(stage2_tape)} > {max_total_steps})"
        )

    base_xy_sg = t_base_sg[:2, 3]
    stack_xy_err_m = float(np.linalg.norm(p_rel_l[:2, 3] - base_xy_sg))
    stack_z_err_m = abs(float(p_rel_l[2, 3] - base_z_m - float(CUBE_EDGE_M)))
    checks = {
        "raw_bounds": audit["raw_bounds"],
        "rates": audit["max_arm_rate"] <= 0.035 + 1e-6 and audit["max_jaw_rate"] <= 0.040 + 1e-6,
        "gripper_table": audit["min_gripper_table_mm"] >= COOP_BIMANUAL_GRIPPER_TABLE_MIN_M * 1000.0,
        "camera_table": audit["min_camera_table_mm"] >= COOP_BIMANUAL_CAMERA_TABLE_MIN_M * 1000.0,
        "inter_arm": audit["min_inter_arm_mm"] >= COOP_BIMANUAL_INTER_ARM_MIN_M * 1000.0,
        "concurrent_inter_arm": audit["min_concurrent_inter_arm_mm"] >= COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M * 1000.0,
        "concurrent_motion": audit["concurrent_dual_arm_ticks"] >= 20,
        "fixed_finger_green": ff_g["min_full_approach_margin_mm"] >= 1.0 and ff_g["min_camera_cube_clr_mm"] >= 12.5,
        "payload_table": audit["min_payload_bottom_mm"] >= -3.0,
        "payload_base_AABB": audit["max_payload_obstacle_overlap_z_mm"] <= 3.0,
        "stack_alignment": stack_xy_err_m <= 0.012 and stack_z_err_m <= 0.008,
        "horizon": stage1_steps_executed + len(stage2_tape) <= max_total_steps,
    }
    if measured_grasp_retreat:
        margins=[_open_gripper_cube_vertex_margin_mm(row[:5],row[5],"left",p_rel_l)
                 for row in stage2_tape[ev["left_released"]:]]
        _escape_report["min_full_post_release_vertex_margin_mm"]=min(margins)
        checks["measured_post_release_open_gripper_cube_margin"]=min(margins)>=1.0
    if not all(checks.values()):
        raise ValueError(f"Replanned Stage 2 failed safety/clearance checks: {checks} (audit={audit})")

    motion_sha = compute_phase2_tape_sha256(stage2_tape)
    clearance_report = {
        "checks": checks,
        "audit": audit,
        "mid_drop": m_drop_l,
        "measured_post_release_escape": _escape_report,
        "green_pickup_full_audit": ff_g,
        "phase_ticks": int(len(stage2_tape)),
        "total_planned_ticks": int(stage1_steps_executed + len(stage2_tape)),
        "min_gripper_table_mm": audit["min_gripper_table_mm"],
        "min_camera_table_mm": audit["min_camera_table_mm"],
        "min_inter_arm_mm": audit["min_inter_arm_mm"],
        "min_concurrent_inter_arm_mm": audit["min_concurrent_inter_arm_mm"],
        "concurrent_dual_arm_ticks": audit["concurrent_dual_arm_ticks"],
        "stack_xy_error_mm": stack_xy_err_m * 1000.0,
        "stack_z_error_mm": stack_z_err_m * 1000.0,
        "mid_release_center_sg": p_rel_l[:3, 3].tolist(),
        "right_rel_tcp_to_cube": rel_right_green.tolist(),
        "right_prestage_q_6d": stage2_tape[-1, 6:].tolist(),
        "left_standby_q_6d": stage2_tape[-1, :6].tolist(),
        "cross_side_handover_used": cross_side_used,
        "used_measured_pose": True,
        "replan_from_measured_tower": True,
    }
    return ReplannedBimanualPhaseResult(
        replan_stage=1,
        phase_tape_12d=stage2_tape,
        phase_events={k: int(v) for k, v in ev.items()},
        measured_tower_summary=tower_summary,
        clearance_report=clearance_report,
        phase_motion_sha256=motion_sha,
        used_measured_pose=True,
        replan_from_measured_tower=True,
        concurrent_dual_arm_ticks=audit["concurrent_dual_arm_ticks"],
        min_concurrent_inter_arm_mm=audit["min_concurrent_inter_arm_mm"],
        cross_side_handover_used=cross_side_used,
    )


def replan_top_stack_from_measured_mid(
    *,
    measured_tower: MeasuredTowerSettleState,
    green_cube_xy_usd: Sequence[float],
    green_cube_yaw_deg: float,
    green_spawn_side: str | None = None,
    right_rel_tcp_to_cube: np.ndarray | None = None,
    embodiment: EmbodimentSpec | None = None,
    seed: int = 970400,
    prior_steps_executed: int = 0,
    max_total_steps: int = COOP_BIMANUAL_MAX_PLAN_STEPS,
) -> ReplannedBimanualPhaseResult:
    """Replan Stage-3 (Right stacks GreenCubeTop onto measured RedCubeMid + simultaneous dual-arm retreat)."""
    emb = embodiment if embodiment is not None else canonical_so101_embodiment()
    if emb.spec_digest() != canonical_so101_embodiment().spec_digest():
        raise ValueError("replan_top_stack_from_measured_mid requires canonical parallel folded-home embodiment")
    tower_summary = measured_tower.validate(emb)
    if measured_tower.replan_stage != 2:
        raise ValueError(f"replan_top_stack_from_measured_mid requires replan_stage=2, got {measured_tower.replan_stage}")
    if type(prior_steps_executed) is not int or prior_steps_executed < 0:
        raise ValueError(f"prior_steps_executed must be non-negative int, got {prior_steps_executed!r}")
    if type(max_total_steps) is not int or max_total_steps <= 0:
        raise ValueError(f"max_total_steps must be positive int, got {max_total_steps!r}")

    side = str(green_spawn_side if green_spawn_side is not None else measured_tower.green_spawn_side)
    if side not in ("right", "left"):
        raise ValueError(f"green_spawn_side must be 'right' or 'left', got {side!r}")

    green_xy = (float(green_cube_xy_usd[0]), float(green_cube_xy_usd[1]))
    if not all(math.isfinite(v) for v in green_xy) or not _is_finite_real(green_cube_yaw_deg):
        raise ValueError("green_cube_xy_usd and green_cube_yaw_deg must be finite")

    mid_xy_usd = (float(tower_summary["mid_xy_usd"][0]), float(tower_summary["mid_xy_usd"][1]))
    mid_z_m = float(tower_summary["mid_z_m"])
    target_top_z_m = mid_z_m + float(CUBE_EDGE_M)
    t_base_sg = _measured_base_transform_sg(tower_summary["base_pose_xyzw"])
    t_mid_sg = _measured_base_transform_sg(tower_summary["mid_pose_xyzw"])
    base_verts = _cube_verts(t_base_sg)
    mid_verts = _cube_verts(t_mid_sg)

    h_l = np.asarray(emb.q_home_left_rad, dtype=np.float64)
    h_r = np.asarray(emb.q_home_right_rad, dtype=np.float64)
    q_via = np.asarray(emb.unfold_via_rad[:5], dtype=np.float64)
    g_ret = float(emb.return_jaw_rad)
    q_right_start = np.asarray(measured_tower.staging_arm_q_6d, dtype=np.float64)
    q_left_start = np.asarray(measured_tower.retreating_arm_q_6d, dtype=np.float64)

    with use_arm_layout(emb.arm_layout_preset):
        side_mode = side == "left"
        if right_rel_tcp_to_cube is None:
            if side_mode:
                rel_r = _h1_right_side_rel_tcp_to_cube()
            else:
                rel_r = _solve_pitched_top_pickup("right", green_xy, float(green_cube_yaw_deg), lift_z_m=0.145)[
                    "rel_tcp_to_cube"
                ]
        else:
            rel_r = np.asarray(right_rel_tcp_to_cube, dtype=np.float64)
            if rel_r.shape != (4, 4) or not np.isfinite(rel_r).all():
                raise ValueError("right_rel_tcp_to_cube must be finite (4, 4)")

        q_drop_r, p_rel_r, m_drop_r = _solve_grasp_relative_drop(
            "right",
            rel_r,
            mid_xy_usd,
            target_top_z_m,
            q_seed_hint=q_right_start[:5],
            side_grasp_mode=side_mode,
        )
        q_pre_r = _solve_elevated_above_drop(
            "right",
            q_drop_r,
            rel_r,
            mid_xy_usd,
            target_top_z_m + 0.055,
            side_grasp_mode=side_mode,
        )

        qb_r: list[np.ndarray] = []
        gb_r: list[np.ndarray] = []
        ev: dict[str, int] = {}

        def _add_r(q: np.ndarray, g: np.ndarray) -> None:
            _append_chunk(qb_r, gb_r, q, g)

        def _cnt_r() -> int:
            return sum(len(x) for x in qb_r)

        r_closed = RIGHT_GRASP_TIGHT_RAD if side_mode else TABLETOP_CUBE_GRASP_CLOSED_RAD
        _add_r(*_dwell(q_right_start[:5], float(q_right_start[5]), 2))
        _add_r(*_connect_arm(q_right_start[:5], float(q_right_start[5]), q_pre_r, r_closed, "right", carrying=True, seed=int(seed) + 401))
        ev["right_pre_place"] = _cnt_r() - 1
        _add_r(*_pace_segment(np.vstack([q_pre_r, q_drop_r]), np.array([r_closed, r_closed]), arm_rate=0.018, jaw_rate=0.028))
        _add_r(*_dwell(q_drop_r, r_closed, 6))
        _add_r(*_pace_segment(np.vstack([q_drop_r, q_drop_r]), np.array([r_closed, GRIPPER_OPEN_RAD]), arm_rate=0.018, jaw_rate=0.028))
        _add_r(*_dwell(q_drop_r, GRIPPER_OPEN_RAD, 12))
        ev["right_released"] = _cnt_r() - 1
        _add_r(*_pace_segment(np.vstack([q_drop_r, q_pre_r]), np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]), arm_rate=0.022, jaw_rate=0.028))
        ev["dual_retreat_start"] = _cnt_r() - 1
        _add_r(*_connect_arm(q_pre_r, GRIPPER_OPEN_RAD, q_via, GRIPPER_OPEN_RAD, "right", carrying=False, seed=int(seed) + 402))
        _add_r(*_connect_arm(q_via, GRIPPER_OPEN_RAD, h_r[:5], g_ret, "right", carrying=False, seed=int(seed) + 403))
        _add_r(*_dwell(h_r[:5], g_ret, 30))
        ev["home_settled"] = _cnt_r() - 1
        r_seq = np.column_stack([np.concatenate(qb_r), np.concatenate(gb_r)])

        # Simultaneous dual-arm retreat: Left holds clear standby while Right stacks, then retreats home WITH Right!
        qb_l: list[np.ndarray] = []
        gb_l: list[np.ndarray] = []

        def _add_l(q: np.ndarray, g: np.ndarray) -> None:
            _append_chunk(qb_l, gb_l, q, g)

        if float(np.max(np.abs(q_left_start[:5] - h_l[:5]))) > 1e-4 or abs(float(q_left_start[5]) - g_ret) > 1e-4:
            _add_l(*_dwell(q_left_start[:5], float(q_left_start[5]), 2))
            _add_l(*_connect_arm(q_left_start[:5], float(q_left_start[5]), h_l[:5], g_ret, "left", carrying=False, seed=int(seed) + 501))
            _add_l(*_dwell(h_l[:5], g_ret, 30))
            l_ret = np.column_stack([np.concatenate(qb_l), np.concatenate(gb_l)])
            l_start = ev["dual_retreat_start"]
            stage3_tape = _merge_concurrent_arm_tapes(l_ret, r_seq, left_start_tick=l_start, right_start_tick=0)
            # Ensure at least 30 terminal home ticks for both arms.
            home12 = np.concatenate([h_l[:5], [g_ret], h_r[:5], [g_ret]])
            tail_ok = 0
            for k in range(len(stage3_tape) - 1, -1, -1):
                if np.allclose(stage3_tape[k], home12, atol=1e-6):
                    tail_ok += 1
                else:
                    break
            if tail_ok < 30:
                pad = np.tile(home12[None, :], (30 - tail_ok, 1))
                stage3_tape = np.ascontiguousarray(np.vstack([stage3_tape, pad]), dtype=np.float64)
        else:
            stage3_tape = np.ascontiguousarray(
                np.column_stack([np.tile(np.r_[h_l[:5], g_ret], (len(r_seq), 1)), r_seq]),
                dtype=np.float64,
            )
        ev["home_settled"] = len(stage3_tape) - 1

        audit = _audit_bimanual_tape(
            stage3_tape,
            emb,
            left_carry_intervals=(),
            right_carry_intervals=((0, ev["right_released"]),),
            right_rels=(rel_r,),
            static_obstacle_verts=(base_verts, mid_verts),
        )

    if prior_steps_executed + len(stage3_tape) > max_total_steps:
        raise ValueError(
            f"Replanned Stage 3 exceeds max_total_steps ({prior_steps_executed} + {len(stage3_tape)} > {max_total_steps})"
        )
    home12_end = np.concatenate([h_l[:5], [g_ret], h_r[:5], [g_ret]])
    if not np.allclose(stage3_tape[-30:], home12_end, atol=1e-6):
        raise ValueError("Replanned Stage 3 must end with >= 30-tick folded-home dwell for both arms")

    mid_xy_sg = t_mid_sg[:2, 3]
    stack_xy_err_m = float(np.linalg.norm(p_rel_r[:2, 3] - mid_xy_sg))
    stack_z_err_m = abs(float(p_rel_r[2, 3] - mid_z_m - float(CUBE_EDGE_M)))
    checks = {
        "raw_bounds": audit["raw_bounds"],
        "rates": audit["max_arm_rate"] <= 0.035 + 1e-6 and audit["max_jaw_rate"] <= 0.040 + 1e-6,
        "gripper_table": audit["min_gripper_table_mm"] >= COOP_BIMANUAL_GRIPPER_TABLE_MIN_M * 1000.0,
        "camera_table": audit["min_camera_table_mm"] >= COOP_BIMANUAL_CAMERA_TABLE_MIN_M * 1000.0,
        "concurrent_inter_arm": audit["min_concurrent_inter_arm_mm"] >= COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M * 1000.0,
        "payload_table": audit["min_payload_bottom_mm"] >= -3.0,
        "payload_tower_AABB": audit["max_payload_obstacle_overlap_z_mm"] <= 3.0,
        "stack_alignment": stack_xy_err_m <= 0.012 and stack_z_err_m <= 0.008,
        "horizon": prior_steps_executed + len(stage3_tape) <= max_total_steps,
    }
    if not all(checks.values()):
        raise ValueError(f"Replanned Stage 3 failed safety/clearance checks: {checks} (audit={audit})")

    motion_sha = compute_phase2_tape_sha256(stage3_tape)
    clearance_report = {
        "checks": checks,
        "audit": audit,
        "top_drop": m_drop_r,
        "phase_ticks": int(len(stage3_tape)),
        "total_planned_ticks": int(prior_steps_executed + len(stage3_tape)),
        "min_gripper_table_mm": audit["min_gripper_table_mm"],
        "min_camera_table_mm": audit["min_camera_table_mm"],
        "min_inter_arm_mm": audit["min_inter_arm_mm"],
        "min_concurrent_inter_arm_mm": audit["min_concurrent_inter_arm_mm"],
        "concurrent_dual_arm_ticks": audit["concurrent_dual_arm_ticks"],
        "stack_xy_error_mm": stack_xy_err_m * 1000.0,
        "stack_z_error_mm": stack_z_err_m * 1000.0,
        "top_release_center_sg": p_rel_r[:3, 3].tolist(),
        "cross_side_handover_used": side_mode,
        "used_measured_pose": True,
        "replan_from_measured_tower": True,
    }
    return ReplannedBimanualPhaseResult(
        replan_stage=2,
        phase_tape_12d=stage3_tape,
        phase_events={k: int(v) for k, v in ev.items()},
        measured_tower_summary=tower_summary,
        clearance_report=clearance_report,
        phase_motion_sha256=motion_sha,
        used_measured_pose=True,
        replan_from_measured_tower=True,
        concurrent_dual_arm_ticks=audit["concurrent_dual_arm_ticks"],
        min_concurrent_inter_arm_mm=audit["min_concurrent_inter_arm_mm"],
        cross_side_handover_used=side_mode,
    )


def build_cooperative_stack_bimanual_task_spec() -> TaskSpec:
    """Build native-ready (unqualified / live HOLD) 3-cube concurrent cooperative stacking ``TaskSpec``."""
    scene = SceneSpec(
        scene_id="so101_cooperative_stack_bimanual_v1",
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
                name="BlueBaseBlock",
                body_type="rigid",
                role="tower_layer1_base",
                nominal_pose_xyz_m=(
                    COOP_BIMANUAL_NOMINAL_BLUE_XY_USD[0],
                    COOP_BIMANUAL_NOMINAL_BLUE_XY_USD[1],
                    0.020,
                ),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=0.070,
                color_rgb=(0.14, 0.36, 0.86),
            ),
            SceneObjectSpec(
                name="RedCubeMid",
                body_type="rigid",
                role="tower_layer2_mid",
                nominal_pose_xyz_m=(
                    COOP_BIMANUAL_NOMINAL_RED_XY_USD[0],
                    COOP_BIMANUAL_NOMINAL_RED_XY_USD[1],
                    0.020,
                ),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=(0.80, 0.10, 0.10),
            ),
            SceneObjectSpec(
                name="GreenCubeTop",
                body_type="rigid",
                role="tower_layer3_top",
                nominal_pose_xyz_m=(
                    COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD[0],
                    COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD[1],
                    0.020,
                ),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=(0.12, 0.68, 0.22),
            ),
        ),
        required_physics_capabilities=("rigid_body",),
        randomization_axes={
            "source_xy": "+/-6 mm around nominal spawns",
            "stack_target_xy": "+/-4 mm around (-0.04, -0.23)",
            "cube_yaw": "+/-3 deg",
            "green_spawn_side": "'right' (direct pitched pick) or 'left' (calibrated cross-side handover)",
        },
        notes="3-cube concurrent bimanual cooperative stacking scene; unqualified (live GPU HOLD).",
    )
    task = TaskSpec(
        task_id=COOP_BIMANUAL_TASK_ID,
        display_name="Cooperative Concurrent Bimanual 3-Cube Stack (Dual Online Replan, Live HOLD)",
        language_intent=(
            "Concurrently place the blue base cube with the right arm while the left arm "
            "grasps and pre-stages the red cube, stack the red cube onto the measured blue base "
            "while the right arm concurrently acquires the green cube (via direct pick or cross-side "
            "handover), then stack the green cube onto the measured 2-cube tower and retreat both arms home."
        ),
        arm_mode="bimanual_coupled",
        active_arms=("right", "left"),
        default_generator_id=COOP_BIMANUAL_GENERATOR_ID,
        scene_spec=scene,
        skill_steps=(
            SkillStepSpec(
                "stage1_concurrent_base_and_mid_prestage",
                ("right", "left"),
                "Right picks/places BlueBaseBlock at target while Left concurrently grasps and pre-stages RedCubeMid (>= 25 mm clearance).",
            ),
            SkillStepSpec(
                "replan_boundary1_measured_base",
                ("left", "right"),
                "Measure settled BlueBaseBlock (<= 2 mm XY / <= 1 mm Z / <= 2 deg drift) and replan Stage 2 online.",
            ),
            SkillStepSpec(
                "stage2_concurrent_mid_stack_and_top_acquire",
                ("left", "right"),
                "Left stacks RedCubeMid onto measured BlueBaseBlock and retreats while Right concurrently acquires GreenCubeTop (or receives cross-side handover).",
            ),
            SkillStepSpec(
                "replan_boundary2_measured_two_cube_tower",
                ("right", "left"),
                "Measure settled 2-cube tower (BlueBaseBlock + RedCubeMid) and replan Stage 3 online.",
            ),
            SkillStepSpec(
                "stage3_top_stack_and_dual_retreat",
                ("right", "left"),
                "Right stacks GreenCubeTop onto measured RedCubeMid, followed by simultaneous dual-arm folded-home retreat & 3-cube settle dwell.",
            ),
        ),
        sync_rules=(
            SyncRuleSpec(
                "concurrent_dual_arm_staging",
                "overlap",
                "Both arms execute concurrently in Stage 1 and Stage 2 with >= 25 mm non-cograsp inter-arm clearance (>= 14 mm during H1 handover).",
                {"min_concurrent_inter_arm_mm": 25.0, "min_cograsp_inter_arm_mm": 14.0},
            ),
            SyncRuleSpec(
                "dual_measured_settle_replans",
                "precedence",
                "Stage 2 and Stage 3 execute digest-bound float64 tapes replanned strictly from fresh physically measured settled tower poses.",
            ),
        ),
        predicates=(
            PredicateSpec(
                "boundary1_base_settled_concurrent",
                "milestone",
                "BlueBaseBlock settled upright on Table >= 0.5 s while Left holds lifted RedCubeMid (>= 25 mm clearance).",
            ),
            PredicateSpec(
                "boundary2_two_cube_settled_concurrent",
                "milestone",
                "RedCubeMid stacked & settled on BlueBaseBlock >= 0.5 s while Right holds lifted GreenCubeTop.",
            ),
            PredicateSpec(
                "tower3_stacked_home_settled",
                "milestone",
                "3-cube vertical tower (BlueBaseBlock<->Table, RedCubeMid<->BlueBaseBlock, GreenCubeTop<->RedCubeMid) aligned, upright, resting >= 0.5 s, both arms home >= 1.0 s.",
            ),
            PredicateSpec(
                "native_safety_guards",
                "safety_guard",
                "Torque <= 3.35 Nm, speed <= 10.0 rad/s, gripper-table >= 8.5 mm, camera-table >= 15 mm, inter-arm >= 14 mm (>= 25 mm concurrent), zero forbidden contacts.",
            ),
        ),
        max_plan_steps=COOP_BIMANUAL_MAX_PLAN_STEPS,
        qualification=COOP_BIMANUAL_QUALIFICATION,
        recommended_physics_backends=("ov_physx",),
        categories=("nominal", "randomized", "cross_side_handover"),
    )
    task.validate()
    return task


class CooperativeBimanualStackGenerator:
    """Stage 0 preview generator for ``cooperative_stack_bimanual_v1`` (dual measured replan)."""

    generator_id = COOP_BIMANUAL_GENERATOR_ID
    generator_family = "scripted_ik_spline"
    supported_tasks = (COOP_BIMANUAL_TASK_ID,)
    qualification = COOP_BIMANUAL_QUALIFICATION

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "nominal",
        scene_overrides: Mapping[str, Any] | None = None,
    ) -> ExpertPlanArtifact:
        if task.task_id != COOP_BIMANUAL_TASK_ID or category not in task.categories:
            raise ValueError(f"Unsupported task/category: {task.task_id!r} / {category!r}")
        if embodiment.spec_digest() != canonical_so101_embodiment().spec_digest():
            raise ValueError("CooperativeBimanualStackGenerator requires exact canonical parallel folded-home embodiment")
        clean_ov = validate_cooperative_bimanual_overrides(scene_overrides)

        rng = np.random.default_rng(int(seed))
        rnd = category in ("randomized", "cross_side_handover")
        src_jit = 0.005 if rnd else 0.0
        tgt_jit = 0.003 if rnd else 0.0
        yaw_jit = 3.0 if rnd else 0.0

        if "green_spawn_side" in clean_ov:
            green_side = str(clean_ov["green_spawn_side"])
        elif category == "cross_side_handover":
            green_side = "left"
        elif category == "randomized":
            green_side = "left" if (int(seed) % 2 == 1) else "right"
        else:
            green_side = "right"

        blue_xy = np.asarray(COOP_BIMANUAL_NOMINAL_BLUE_XY_USD, dtype=np.float64) + rng.uniform(-src_jit, src_jit, 2)
        red_xy = np.asarray(COOP_BIMANUAL_NOMINAL_RED_XY_USD, dtype=np.float64) + rng.uniform(-src_jit, src_jit, 2)
        g_nom = COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD if green_side == "left" else COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD
        green_xy = np.asarray(g_nom, dtype=np.float64) + rng.uniform(-src_jit, src_jit, 2)
        target_xy = np.asarray(COOP_BIMANUAL_NOMINAL_TARGET_XY_USD, dtype=np.float64) + rng.uniform(-tgt_jit, tgt_jit, 2)

        blue_yaw = float(rng.uniform(-yaw_jit, yaw_jit)) if rnd else 0.0
        red_yaw = float(rng.uniform(-yaw_jit, yaw_jit)) if rnd else 0.0
        green_yaw = float(rng.uniform(-yaw_jit, yaw_jit)) if rnd else 0.0

        if "blue_cube_xy_usd" in clean_ov:
            blue_xy = np.asarray(clean_ov["blue_cube_xy_usd"], dtype=np.float64)
        if "red_cube_xy_usd" in clean_ov:
            red_xy = np.asarray(clean_ov["red_cube_xy_usd"], dtype=np.float64)
        if "green_cube_xy_usd" in clean_ov:
            green_xy = np.asarray(clean_ov["green_cube_xy_usd"], dtype=np.float64)
        if "stack_target_xy_usd" in clean_ov:
            target_xy = np.asarray(clean_ov["stack_target_xy_usd"], dtype=np.float64)
        if "blue_cube_yaw_deg" in clean_ov:
            blue_yaw = float(clean_ov["blue_cube_yaw_deg"])
        if "red_cube_yaw_deg" in clean_ov:
            red_yaw = float(clean_ov["red_cube_yaw_deg"])
        if "green_cube_yaw_deg" in clean_ov:
            green_yaw = float(clean_ov["green_cube_yaw_deg"])

        with use_arm_layout(embodiment.arm_layout_preset):
            s1 = _plan_stage1_concurrent(
                blue_xy_usd=blue_xy,
                blue_yaw_deg=blue_yaw,
                red_xy_usd=red_xy,
                red_yaw_deg=red_yaw,
                target_xy_usd=target_xy,
                emb=embodiment,
                seed=int(seed),
            )
            b_rel = s1["blue_release_sg"]
            b_usd_x, b_usd_y = sg_xy_to_usd_xy(float(b_rel[0, 3]), float(b_rel[1, 3]))
            preview_b1 = MeasuredTowerSettleState(
                source="measured_physics_state",
                replan_stage=1,
                t_s=float(len(s1["tape_12d"])) / 20.0,
                base_pose_xyzw=tuple(_obj_pose_xyzw((b_usd_x, b_usd_y), 0.020, 0.0)),
                base_lin_vel_mps=(0.0, 0.0, 0.0),
                base_ang_vel_rad_s=(0.0, 0.0, 0.0),
                base_table_force_n=0.69,
                max_settled_pad_force_n=0.0,
                settle_dwell_s=0.6,
                min_concurrent_inter_arm_clearance_m=float(s1["audit"]["min_concurrent_inter_arm_mm"]) / 1000.0,
                staging_arm="left",
                staging_arm_q_6d=tuple(float(v) for v in s1["left_prestage_q_6d"]),
                staging_arm_hold_force_n=0.35,
                staging_cube_z_m=0.115,
                retreating_arm_q_6d=tuple(float(v) for v in s1["right_end_q_6d"]),
                requested_target_xy_usd=(float(target_xy[0]), float(target_xy[1])),
                green_spawn_side=green_side,
            )

        s2 = replan_mid_stack_from_measured_base(
            measured_tower=preview_b1,
            red_cube_xy_usd=red_xy,
            red_cube_yaw_deg=red_yaw,
            green_cube_xy_usd=green_xy,
            green_cube_yaw_deg=green_yaw,
            green_spawn_side=green_side,
            left_rel_tcp_to_cube=s1["left_rel_tcp_to_cube"],
            embodiment=embodiment,
            seed=int(seed),
            stage1_steps_executed=int(len(s1["tape_12d"])),
            max_total_steps=int(task.max_plan_steps),
        )

        m_rel_sg = s2.clearance_report["mid_release_center_sg"]
        m_usd_x, m_usd_y = sg_xy_to_usd_xy(float(m_rel_sg[0]), float(m_rel_sg[1]))
        preview_b2 = MeasuredTowerSettleState(
            source="measured_physics_state",
            replan_stage=2,
            t_s=float(len(s1["tape_12d"]) + len(s2.phase_tape_12d)) / 20.0,
            base_pose_xyzw=preview_b1.base_pose_xyzw,
            base_lin_vel_mps=(0.0, 0.0, 0.0),
            base_ang_vel_rad_s=(0.0, 0.0, 0.0),
            base_table_force_n=1.18,
            mid_pose_xyzw=tuple(_obj_pose_xyzw((m_usd_x, m_usd_y), 0.060, 0.0)),
            mid_lin_vel_mps=(0.0, 0.0, 0.0),
            mid_ang_vel_rad_s=(0.0, 0.0, 0.0),
            mid_base_force_n=0.49,
            mid_table_force_n=0.0,
            max_settled_pad_force_n=0.0,
            settle_dwell_s=0.6,
            min_concurrent_inter_arm_clearance_m=float(s2.min_concurrent_inter_arm_mm) / 1000.0,
            staging_arm="right",
            staging_arm_q_6d=tuple(float(v) for v in s2.clearance_report["right_prestage_q_6d"]),
            staging_arm_hold_force_n=0.35,
            staging_cube_z_m=0.145,
            retreating_arm_q_6d=tuple(float(v) for v in s2.clearance_report["left_standby_q_6d"]),
            requested_target_xy_usd=(float(target_xy[0]), float(target_xy[1])),
            green_spawn_side=green_side,
        )

        s3 = replan_top_stack_from_measured_mid(
            measured_tower=preview_b2,
            green_cube_xy_usd=green_xy,
            green_cube_yaw_deg=green_yaw,
            green_spawn_side=green_side,
            right_rel_tcp_to_cube=np.asarray(s2.clearance_report["right_rel_tcp_to_cube"], dtype=np.float64),
            embodiment=embodiment,
            seed=int(seed),
            prior_steps_executed=int(len(s1["tape_12d"]) + len(s2.phase_tape_12d)),
            max_total_steps=int(task.max_plan_steps),
        )

        bt1 = int(len(s1["tape_12d"]))
        bt2 = bt1 + int(len(s2.phase_tape_12d))
        full_tape_f64 = np.ascontiguousarray(
            np.vstack([s1["tape_12d"], s2.phase_tape_12d, s3.phase_tape_12d]),
            dtype=np.float64,
        )
        full_tape_f32 = full_tape_f64.astype(np.float32)

        delta = np.abs(np.diff(full_tape_f64, axis=0))
        max_arm_step = float(delta[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].max())
        max_jaw_step = float(delta[:, [5, 11]].max())
        bounds = validate_raw_recovery_action_bounds(full_tape_f64)
        within_horizon = 0 < len(full_tape_f64) <= int(task.max_plan_steps)
        if not (bounds["valid"] and within_horizon and max_arm_step <= 0.035 + 1e-6 and max_jaw_step <= 0.040 + 1e-6):
            raise ValueError(
                f"Stitched 3-stage trajectory violated bounds/rates/horizon: "
                f"len={len(full_tape_f64)}, arm={max_arm_step:.5f}, jaw={max_jaw_step:.5f}"
            )

        events = {
            **{f"stage1_{k}": int(v) for k, v in s1["events"].items()},
            "replan1_boundary_tick": bt1,
            **{f"stage2_{k}": bt1 + int(v) for k, v in s2.phase_events.items()},
            "replan2_boundary_tick": bt2,
            **{f"stage3_{k}": bt2 + int(v) for k, v in s3.phase_events.items()},
        }
        scene_params = {
            "objects_init_xyzw": {
                "BlueBaseBlock": _obj_pose_xyzw(blue_xy, 0.020, blue_yaw),
                "RedCubeMid": _obj_pose_xyzw(red_xy, 0.020, red_yaw),
                "GreenCubeTop": _obj_pose_xyzw(green_xy, 0.020, green_yaw),
            },
            "stack_target_xy_usd": [float(target_xy[0]), float(target_xy[1])],
            "blue_source_xy_usd": [float(blue_xy[0]), float(blue_xy[1])],
            "blue_source_yaw_deg": float(blue_yaw),
            "red_source_xy_usd": [float(red_xy[0]), float(red_xy[1])],
            "red_source_yaw_deg": float(red_yaw),
            "green_source_xy_usd": [float(green_xy[0]), float(green_xy[1])],
            "green_source_yaw_deg": float(green_yaw),
            "green_spawn_side": green_side,
            "cross_side_handover_required": bool(green_side == "left"),
            "stage1_ticks": bt1,
            "stage2_preview_ticks": int(len(s2.phase_tape_12d)),
            "stage3_preview_ticks": int(len(s3.phase_tape_12d)),
            "requires_dual_measured_replan": True,
            "phase2_preview_nominal_only": True,
            "phase3_preview_nominal_only": True,
            "phase2_preview_sha256": s2.phase_motion_sha256,
            "phase3_preview_sha256": s3.phase_motion_sha256,
        }
        min_grip_mm = min(
            float(s1["audit"]["min_gripper_table_mm"]),
            float(s2.clearance_report["min_gripper_table_mm"]),
            float(s3.clearance_report["min_gripper_table_mm"]),
        )
        min_cam_mm = min(
            float(s1["audit"]["min_camera_table_mm"]),
            float(s2.clearance_report["min_camera_table_mm"]),
            float(s3.clearance_report["min_camera_table_mm"]),
        )
        min_ia_all_mm = min(
            float(s1["audit"]["min_inter_arm_mm"]),
            float(s2.clearance_report["min_inter_arm_mm"]),
            float(s3.clearance_report["min_inter_arm_mm"]),
        )
        min_ia_conc_mm = min(
            float(s1["audit"]["min_concurrent_inter_arm_mm"]),
            float(s2.min_concurrent_inter_arm_mm),
            float(s3.min_concurrent_inter_arm_mm),
        )
        clearance_report = {
            "stage1_checks": s1["checks"],
            "stage2_checks": s2.clearance_report["checks"],
            "stage3_checks": s3.clearance_report["checks"],
            "stage1_ticks": bt1,
            "stage2_ticks": int(len(s2.phase_tape_12d)),
            "stage3_ticks": int(len(s3.phase_tape_12d)),
            "total_ticks": int(len(full_tape_f64)),
            "nominal_duration_s": float(len(full_tape_f64)) / 20.0,
            "concurrent_stage1_ticks": int(s1["audit"]["concurrent_dual_arm_ticks"]),
            "concurrent_stage2_ticks": int(s2.concurrent_dual_arm_ticks),
            "concurrent_stage3_ticks": int(s3.concurrent_dual_arm_ticks),
            "concurrent_total_ticks": int(
                s1["audit"]["concurrent_dual_arm_ticks"]
                + s2.concurrent_dual_arm_ticks
                + s3.concurrent_dual_arm_ticks
            ),
            "min_gripper_table_mm": min_grip_mm,
            "min_camera_table_mm": min_cam_mm,
            "min_inter_arm_mm": min_ia_all_mm,
            "min_concurrent_inter_arm_mm": min_ia_conc_mm,
            "max_arm_rate": max_arm_step,
            "max_jaw_rate": max_jaw_step,
            "cross_side_handover_used": bool(s2.cross_side_handover_used),
            "blue_pickup_full_audit": s1["ff_blue"],
            "red_pickup_full_audit": s1["ff_red"],
            "green_pickup_full_audit": s2.clearance_report["green_pickup_full_audit"],
            "mid_stack_xy_error_mm": float(s2.clearance_report["stack_xy_error_mm"]),
            "mid_stack_z_error_mm": float(s2.clearance_report["stack_z_error_mm"]),
            "top_stack_xy_error_mm": float(s3.clearance_report["stack_xy_error_mm"]),
            "top_stack_z_error_mm": float(s3.clearance_report["stack_z_error_mm"]),
            "motion_sha256": hashlib.sha256(full_tape_f32.tobytes()).hexdigest(),
        }

        emb_digest = embodiment.spec_digest()
        tpl_digest = task.scene_spec.spec_digest()
        scene_digest = compute_effective_scene_digest(
            tpl_digest,
            embodiment_digest=emb_digest,
            seed=int(seed),
            category=category,
            scene_params=scene_params,
            applied_overrides=clean_ov,
        )
        return ExpertPlanArtifact(
            task_id=COOP_BIMANUAL_TASK_ID,
            generator_id=COOP_BIMANUAL_GENERATOR_ID,
            category=category,
            seed=int(seed),
            scene_digest=scene_digest,
            joint_targets_12d=full_tape_f32,
            control_hz=20,
            phase_events=events,
            scene_params=scene_params,
            clearance_report=clearance_report,
            cpu_gates_passed=True,
            qualification_status="unqualified",
            embodiment_digest=emb_digest,
            template_scene_digest=tpl_digest,
            max_plan_steps=int(task.max_plan_steps),
            eligible=True,
            stage1_handoff_supported=True,
            applied_overrides=clean_ov,
            warnings=(
                "Native-ready Stage 0 plan bundle (UNQUALIFIED / LIVE HOLD). "
                "Stage 1 MUST execute concurrent Stage 1 and replan BOTH Stage 2 (from measured "
                "BlueBaseBlock) and Stage 3 (from measured 2-cube Blue+Red tower) online. "
                "Not a physically certified demonstration.",
            ),
        )
