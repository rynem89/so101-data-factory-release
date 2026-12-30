"""Native-ready cooperative two-object stacking task, measured settle handoff, and Phase-2 replan.

Reuses the CPU V4 geometry prototype in ``cooperative_stack_cpu.py`` without duplicating
kinematics or clearance math. Phase 1 moves ``BlueBaseBlock`` with the right arm while the
left arm stays folded home; after verified physical settle and ``right_home_handoff``,
``replan_left_stack_from_measured_base()`` plans Phase 2 strictly from the physically
measured ``BlueBaseBlock`` pose (never a predicted FK release pose).

Explicitly ``unqualified`` (live GPU ``HOLD``) until guarded ``N=1`` OVPhysX certification
and Stage 2 rendering receipts exist.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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
    ALLOWED_COOPERATIVE_OVERRIDES,
    arm_plan,
    evaluate as evaluate_cooperative_cpu_nominal,
    tilt as _matrix_tilt_deg,
    validate_cooperative_overrides,
    verts as _cube_verts,
)
from bimanual_so101.factory.tasks.cube_stack import audit_pickup_approach_fixed_finger
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import usd_xy_to_sg_xy
from bimanual_so101.schedulegen.kinematics import (
    camera_table_clearance,
    forward_kinematics,
    gripper_table_clearance,
    inter_arm_clearance,
    use_arm_layout,
)

COOPERATIVE_STACK_NATIVE_TASK_ID = "cooperative_stack_native_v0"
COOPERATIVE_STACK_NATIVE_GENERATOR_ID = "cooperative_two_phase_ik_native_v0"
COOPERATIVE_STACK_NOMINAL_RIGHT_CUBE_XY_USD: tuple[float, float] = (0.34, -0.10)
COOPERATIVE_STACK_NOMINAL_LEFT_CUBE_XY_USD: tuple[float, float] = (-0.34, -0.10)
COOPERATIVE_STACK_NOMINAL_TARGET_XY_USD: tuple[float, float] = (-0.04, -0.23)

MEASURED_BASE_MAX_XY_DRIFT_M = 0.025
MEASURED_BASE_WORKSPACE_XY_HALF_M = 0.025
MEASURED_BASE_Z_MIN_M = 0.017
MEASURED_BASE_Z_MAX_M = 0.023
MEASURED_BASE_MAX_TILT_DEG = 15.0
MEASURED_BASE_MAX_LIN_VEL_MPS = 0.015
MEASURED_BASE_MAX_ANG_VEL_RAD_S = 0.15
MEASURED_BASE_TABLE_FORCE_MIN_N = 0.45
MEASURED_BASE_TABLE_FORCE_MAX_N = 0.95
MEASURED_BASE_MAX_PAD_FORCE_N = 0.05
MEASURED_BASE_MIN_SETTLE_DWELL_S = 0.5
MEASURED_BASE_MIN_RIGHT_HOME_DWELL_S = 1.0
MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M = 0.002
MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M = 0.001
MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG = 2.0
MEASURED_BASE_DICT_KEYS: frozenset[str] = frozenset(
    {
        "source",
        "used_measured_pose",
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
        "max_gripper_pad_force_n",
        "settle_dwell_s",
        "right_home_dwell_s",
        "right_home_max_err_deg",
        "left_parked_max_drift_deg",
        "requested_target_xy_usd",
    }
)

COOPERATIVE_STACK_NATIVE_QUALIFICATION = QualificationRecord(
    status="unqualified",
    cpu_verified=False,
    gpu_physics_qualified=False,
    gpu_render_qualified=False,
    evidence_summary=(
        "Native-ready two-phase cooperative stack scene, guarded 60 Hz evaluator, "
        "and measured-settle online Phase-2 replan interface verified on CPU only. "
        "Zero live GPU physics or render runs."
    ),
    blockers=(
        "No live GPU Stage 1/2 execution yet; requires guarded N=1 OVPhysX certification with physically measured BlueBaseBlock settle and online Phase-2 left-arm replan.",
        "Requires --allow-unqualified / --allow-unqualified-task and explicit dual-asset contract.",
    ),
)

__all__ = [
    "ALLOWED_COOPERATIVE_OVERRIDES",
    "COOPERATIVE_STACK_NATIVE_GENERATOR_ID",
    "COOPERATIVE_STACK_NATIVE_QUALIFICATION",
    "COOPERATIVE_STACK_NATIVE_TASK_ID",
    "COOPERATIVE_STACK_NOMINAL_LEFT_CUBE_XY_USD",
    "COOPERATIVE_STACK_NOMINAL_RIGHT_CUBE_XY_USD",
    "COOPERATIVE_STACK_NOMINAL_TARGET_XY_USD",
    "CooperativeStackNativeGenerator",
    "MEASURED_BASE_DICT_KEYS",
    "MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG",
    "MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M",
    "MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M",
    "MEASURED_BASE_MAX_TILT_DEG",
    "MEASURED_BASE_MAX_XY_DRIFT_M",
    "MEASURED_BASE_WORKSPACE_XY_HALF_M",
    "MEASURED_BASE_Z_MAX_M",
    "MEASURED_BASE_Z_MIN_M",
    "MeasuredBaseSettleState",
    "ReplannedPhase2Result",
    "build_cooperative_stack_native_task_spec",
    "compute_phase2_tape_sha256",
    "replan_left_stack_from_measured_base",
]


def _quat_xyzw_tilt_deg(q_xyzw: Sequence[float]) -> float:
    rot = Rotation.from_quat(np.asarray(q_xyzw, dtype=np.float64)).as_matrix()
    return float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))


def _quat_xyzw_yaw_deg(q_xyzw: Sequence[float]) -> float:
    rot = Rotation.from_quat(np.asarray(q_xyzw, dtype=np.float64)).as_matrix()
    return float(np.degrees(math.atan2(rot[1, 0], rot[0, 0])))


def _measured_base_transform_sg(base_pose_xyzw: Sequence[float]) -> np.ndarray:
    """Convert USD env-local measured base ``[x, y, z, qx, qy, qz, qw]`` into SG frame."""
    bx, by, bz = float(base_pose_xyzw[0]), float(base_pose_xyzw[1]), float(base_pose_xyzw[2])
    r_usd = Rotation.from_quat(np.asarray(base_pose_xyzw[3:7], dtype=np.float64)).as_matrix()
    r_sg_from_usd = Rotation.from_euler("z", -0.5 * math.pi).as_matrix()
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, 3] = [*usd_xy_to_sg_xy(bx, by), bz]
    t_mat[:3, :3] = r_sg_from_usd @ r_usd
    return t_mat


def _is_finite_real(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _wrapped_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    return abs(((float(a_deg) - float(b_deg) + 180.0) % 360.0) - 180.0)


def compute_phase2_tape_sha256(tape_12d: np.ndarray) -> str:
    """Compute canonical SHA-256 digest of a finite ``(>=2, 12)`` float64 Phase-2 tape."""
    arr = np.asarray(tape_12d)
    if arr.ndim != 2 or arr.shape[1] != 12 or arr.shape[0] < 2:
        raise ValueError(f"Phase-2 tape must have shape (>=2, 12), got {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Phase-2 tape must be numeric, got dtype {arr.dtype}")
    arr_f64 = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.isfinite(arr_f64).all():
        raise ValueError("Phase-2 tape contains non-finite values")
    return hashlib.sha256(arr_f64.tobytes()).hexdigest()


@dataclass(frozen=True)
class MeasuredBaseSettleState:
    """Immutable physically measured ``BlueBaseBlock`` settle state at ``right_home_handoff``."""

    source: str
    t_s: float
    base_pose_xyzw: tuple[float, ...]
    base_lin_vel_mps: tuple[float, float, float]
    base_ang_vel_rad_s: tuple[float, float, float]
    base_table_force_n: float
    max_gripper_pad_force_n: float
    settle_dwell_s: float
    right_home_dwell_s: float
    right_home_max_err_deg: float
    left_parked_max_drift_deg: float
    requested_target_xy_usd: tuple[float, float]

    def validate(self) -> dict[str, Any]:
        """Fail-closed validation of physical provenance, pose bounds, rest, and handoff dwells."""
        if self.source != "measured_physics_state":
            raise ValueError(
                f"MeasuredBaseSettleState.source must be 'measured_physics_state', got {self.source!r}"
            )
        if not _is_finite_real(self.t_s) or float(self.t_s) <= 0.0:
            raise ValueError(f"MeasuredBaseSettleState.t_s must be finite > 0.0, got {self.t_s!r}")

        pose = np.asarray(self.base_pose_xyzw, dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f"base_pose_xyzw must be 7 finite floats, got shape {pose.shape}")
        q_norm = float(np.linalg.norm(pose[3:7]))
        if abs(q_norm - 1.0) > 1e-3:
            raise ValueError(f"base_pose_xyzw quaternion must be unit length, got norm={q_norm:.6f}")

        req_xy = np.asarray(self.requested_target_xy_usd, dtype=np.float64)
        if req_xy.shape != (2,) or not np.isfinite(req_xy).all():
            raise ValueError("requested_target_xy_usd must be 2 finite floats")

        lin_v = np.asarray(self.base_lin_vel_mps, dtype=np.float64)
        ang_v = np.asarray(self.base_ang_vel_rad_s, dtype=np.float64)
        if lin_v.shape != (3,) or ang_v.shape != (3,) or not np.isfinite(lin_v).all() or not np.isfinite(ang_v).all():
            raise ValueError("base velocities must be finite (3,) vectors")

        tilt_deg = _quat_xyzw_tilt_deg(pose[3:7])
        if tilt_deg > MEASURED_BASE_MAX_TILT_DEG:
            raise ValueError(
                f"Measured base tilt {tilt_deg:.3f} deg > {MEASURED_BASE_MAX_TILT_DEG} deg"
            )
        if not (MEASURED_BASE_Z_MIN_M <= float(pose[2]) <= MEASURED_BASE_Z_MAX_M):
            raise ValueError(
                f"Measured base z={float(pose[2]):.5f} m outside [{MEASURED_BASE_Z_MIN_M}, {MEASURED_BASE_Z_MAX_M}] m"
            )

        target_xy_drift_m = float(np.linalg.norm(pose[:2] - req_xy))
        if target_xy_drift_m > MEASURED_BASE_MAX_XY_DRIFT_M:
            raise ValueError(
                f"Measured base drifted {target_xy_drift_m * 1000.0:.2f} mm from requested target "
                f"(max {MEASURED_BASE_MAX_XY_DRIFT_M * 1000.0:.1f} mm)"
            )
        nom_xy = np.asarray(COOPERATIVE_STACK_NOMINAL_TARGET_XY_USD, dtype=np.float64)
        if (
            abs(float(pose[0]) - float(nom_xy[0])) > MEASURED_BASE_WORKSPACE_XY_HALF_M + 1e-9
            or abs(float(pose[1]) - float(nom_xy[1])) > MEASURED_BASE_WORKSPACE_XY_HALF_M + 1e-9
        ):
            raise ValueError(
                f"Measured base XY {pose[:2].tolist()} outside +/-{MEASURED_BASE_WORKSPACE_XY_HALF_M * 1000.0:.1f} mm "
                f"workspace around nominal {nom_xy.tolist()}"
            )

        lin_speed = float(np.linalg.norm(lin_v))
        ang_speed = float(np.linalg.norm(ang_v))
        if lin_speed >= MEASURED_BASE_MAX_LIN_VEL_MPS or ang_speed >= MEASURED_BASE_MAX_ANG_VEL_RAD_S:
            raise ValueError(
                f"Measured base not at rest: lin={lin_speed:.5f} m/s (max <{MEASURED_BASE_MAX_LIN_VEL_MPS}), "
                f"ang={ang_speed:.5f} rad/s (max <{MEASURED_BASE_MAX_ANG_VEL_RAD_S})"
            )
        if not _is_finite_real(self.base_table_force_n) or not (
            MEASURED_BASE_TABLE_FORCE_MIN_N <= float(self.base_table_force_n) <= MEASURED_BASE_TABLE_FORCE_MAX_N
        ):
            raise ValueError(
                f"Measured base_table_force_n={self.base_table_force_n!r} outside "
                f"[{MEASURED_BASE_TABLE_FORCE_MIN_N}, {MEASURED_BASE_TABLE_FORCE_MAX_N}] N"
            )
        if not _is_finite_real(self.max_gripper_pad_force_n) or float(self.max_gripper_pad_force_n) >= MEASURED_BASE_MAX_PAD_FORCE_N:
            raise ValueError(
                f"Measured base still contacted by gripper pad: {self.max_gripper_pad_force_n!r} N >= {MEASURED_BASE_MAX_PAD_FORCE_N} N"
            )
        if not _is_finite_real(self.settle_dwell_s) or float(self.settle_dwell_s) < MEASURED_BASE_MIN_SETTLE_DWELL_S - 1e-9:
            raise ValueError(
                f"Measured base settle_dwell_s={self.settle_dwell_s!r} < {MEASURED_BASE_MIN_SETTLE_DWELL_S} s"
            )
        if (
            not _is_finite_real(self.right_home_dwell_s)
            or float(self.right_home_dwell_s) < MEASURED_BASE_MIN_RIGHT_HOME_DWELL_S - 1e-9
        ):
            raise ValueError(
                f"Measured right_home_dwell_s={self.right_home_dwell_s!r} < {MEASURED_BASE_MIN_RIGHT_HOME_DWELL_S} s"
            )
        if not _is_finite_real(self.right_home_max_err_deg) or float(self.right_home_max_err_deg) >= float(STRICT_HOME_TOL_DEG):
            raise ValueError(
                f"Right arm not home at handoff: max_err={self.right_home_max_err_deg!r} deg >= {STRICT_HOME_TOL_DEG} deg"
            )
        if (
            not _is_finite_real(self.left_parked_max_drift_deg)
            or float(self.left_parked_max_drift_deg) >= float(STRICT_HOME_TOL_DEG)
        ):
            raise ValueError(
                f"Left arm drifted during Phase 1: max_drift={self.left_parked_max_drift_deg!r} deg >= {STRICT_HOME_TOL_DEG} deg"
            )

        return {
            "source": self.source,
            "used_measured_pose": True,
            "t_s": float(self.t_s),
            "base_xy_usd": [float(pose[0]), float(pose[1])],
            "base_z_m": float(pose[2]),
            "base_yaw_deg": _quat_xyzw_yaw_deg(pose[3:7]),
            "base_tilt_deg": tilt_deg,
            "base_pose_xyzw": [float(x) for x in pose],
            "base_lin_vel_mps": [float(x) for x in lin_v],
            "base_ang_vel_rad_s": [float(x) for x in ang_v],
            "base_target_xy_drift_m": target_xy_drift_m,
            "base_lin_speed_mps": lin_speed,
            "base_ang_speed_rad_s": ang_speed,
            "base_table_force_n": float(self.base_table_force_n),
            "max_gripper_pad_force_n": float(self.max_gripper_pad_force_n),
            "settle_dwell_s": float(self.settle_dwell_s),
            "right_home_dwell_s": float(self.right_home_dwell_s),
            "right_home_max_err_deg": float(self.right_home_max_err_deg),
            "left_parked_max_drift_deg": float(self.left_parked_max_drift_deg),
            "requested_target_xy_usd": [float(req_xy[0]), float(req_xy[1])],
        }

    def to_dict(self) -> dict[str, Any]:
        return self.validate()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MeasuredBaseSettleState:
        """Strictly parse and validate a serialized ``MeasuredBaseSettleState`` mapping."""
        if not isinstance(raw, Mapping):
            raise ValueError(f"measured_base_handoff must be a mapping, got {type(raw).__name__}")
        raw_keys = set(raw.keys())
        if raw_keys != MEASURED_BASE_DICT_KEYS:
            missing = sorted(MEASURED_BASE_DICT_KEYS - raw_keys)
            extra = sorted(raw_keys - MEASURED_BASE_DICT_KEYS)
            raise ValueError(
                f"measured_base_handoff keys mismatch (missing={missing}, extra={extra})"
            )
        if raw.get("used_measured_pose") is not True:
            raise ValueError("measured_base_handoff.used_measured_pose must be strict bool True")
        if not isinstance(raw.get("source"), str):
            raise ValueError("measured_base_handoff.source must be a string")

        def _req_real(key: str) -> float:
            val = raw.get(key)
            if not _is_finite_real(val):
                raise ValueError(f"measured_base_handoff.{key} must be finite non-bool real, got {val!r}")
            return float(val)

        def _req_vec(key: str, n: int) -> tuple[float, ...]:
            val = raw.get(key)
            if not isinstance(val, (list, tuple)) or len(val) != n:
                raise ValueError(f"measured_base_handoff.{key} must be a sequence of length {n}")
            out: list[float] = []
            for idx, item in enumerate(val):
                if not _is_finite_real(item):
                    raise ValueError(
                        f"measured_base_handoff.{key}[{idx}] must be finite non-bool real, got {item!r}"
                    )
                out.append(float(item))
            return tuple(out)

        pose = _req_vec("base_pose_xyzw", 7)
        lin_v = _req_vec("base_lin_vel_mps", 3)
        ang_v = _req_vec("base_ang_vel_rad_s", 3)
        req_xy = _req_vec("requested_target_xy_usd", 2)
        base_xy = _req_vec("base_xy_usd", 2)

        inst = cls(
            source=str(raw["source"]),
            t_s=_req_real("t_s"),
            base_pose_xyzw=pose,
            base_lin_vel_mps=(lin_v[0], lin_v[1], lin_v[2]),
            base_ang_vel_rad_s=(ang_v[0], ang_v[1], ang_v[2]),
            base_table_force_n=_req_real("base_table_force_n"),
            max_gripper_pad_force_n=_req_real("max_gripper_pad_force_n"),
            settle_dwell_s=_req_real("settle_dwell_s"),
            right_home_dwell_s=_req_real("right_home_dwell_s"),
            right_home_max_err_deg=_req_real("right_home_max_err_deg"),
            left_parked_max_drift_deg=_req_real("left_parked_max_drift_deg"),
            requested_target_xy_usd=(req_xy[0], req_xy[1]),
        )
        canon = inst.validate()

        if max(abs(base_xy[0] - canon["base_xy_usd"][0]), abs(base_xy[1] - canon["base_xy_usd"][1])) > 1e-6:
            raise ValueError("measured_base_handoff.base_xy_usd mismatches base_pose_xyzw[:2]")
        if abs(_req_real("base_z_m") - canon["base_z_m"]) > 1e-6:
            raise ValueError("measured_base_handoff.base_z_m mismatches base_pose_xyzw[2]")
        if _wrapped_angle_diff_deg(_req_real("base_yaw_deg"), canon["base_yaw_deg"]) > 1e-4:
            raise ValueError("measured_base_handoff.base_yaw_deg mismatches base_pose_xyzw quaternion")
        if abs(_req_real("base_tilt_deg") - canon["base_tilt_deg"]) > 1e-4:
            raise ValueError("measured_base_handoff.base_tilt_deg mismatches base_pose_xyzw quaternion")
        if abs(_req_real("base_target_xy_drift_m") - canon["base_target_xy_drift_m"]) > 1e-6:
            raise ValueError("measured_base_handoff.base_target_xy_drift_m mismatches pose/target")
        if abs(_req_real("base_lin_speed_mps") - canon["base_lin_speed_mps"]) > 1e-6:
            raise ValueError("measured_base_handoff.base_lin_speed_mps mismatches base_lin_vel_mps")
        if abs(_req_real("base_ang_speed_rad_s") - canon["base_ang_speed_rad_s"]) > 1e-6:
            raise ValueError("measured_base_handoff.base_ang_speed_rad_s mismatches base_ang_vel_rad_s")
        return inst


@dataclass(frozen=True)
class ReplannedPhase2Result:
    """Validated Phase-2 left-arm trajectory replanned from a measured settled base pose."""

    phase2_tape_12d: np.ndarray
    phase2_events: dict[str, int]
    measured_base_summary: dict[str, Any]
    clearance_report: dict[str, Any]
    phase2_motion_sha256: str
    used_measured_pose: bool = True
    replan_from_measured_base: bool = True


def replan_left_stack_from_measured_base(
    *,
    measured_base: MeasuredBaseSettleState,
    left_cube_xy_usd: Sequence[float],
    left_cube_yaw_deg: float,
    embodiment: EmbodimentSpec | None = None,
    seed: int = 0,
    phase1_steps_executed: int = 0,
    max_total_steps: int = 1500,
) -> ReplannedPhase2Result:
    """Replan Phase-2 left-arm pick-and-stack strictly from measured settled ``BlueBaseBlock`` pose."""
    base_summary = measured_base.validate()
    emb = embodiment if embodiment is not None else canonical_so101_embodiment()
    if emb.spec_digest() != canonical_so101_embodiment().spec_digest():
        raise ValueError("replan_left_stack_from_measured_base requires canonical parallel folded-home embodiment")
    if type(phase1_steps_executed) is not int or phase1_steps_executed < 0:
        raise ValueError(f"phase1_steps_executed must be non-negative int, got {phase1_steps_executed!r}")
    if type(max_total_steps) is not int or max_total_steps <= 0:
        raise ValueError(f"max_total_steps must be positive int, got {max_total_steps!r}")

    left_xy = np.asarray(left_cube_xy_usd, dtype=np.float64)
    if left_xy.shape != (2,) or not np.isfinite(left_xy).all():
        raise ValueError("left_cube_xy_usd must be 2 finite floats")
    if not _is_finite_real(left_cube_yaw_deg):
        raise ValueError(f"left_cube_yaw_deg must be finite, got {left_cube_yaw_deg!r}")

    base_xy_usd = np.asarray(base_summary["base_xy_usd"], dtype=np.float64)
    base_z_m = float(base_summary["base_z_m"])
    target_top_z_m = base_z_m + float(CUBE_EDGE_M)
    t_base_measured_sg = _measured_base_transform_sg(base_summary["base_pose_xyzw"])
    other_verts = _cube_verts(t_base_measured_sg)

    h_l = np.asarray(emb.q_home_left_rad, dtype=np.float64)
    h_r = np.asarray(emb.q_home_right_rad, dtype=np.float64)
    home12 = np.concatenate([h_l, h_r])

    with use_arm_layout(emb.arm_layout_preset):
        l_q, el, rl, p_l, m_l = arm_plan(
            "left",
            left_xy,
            base_xy_usd,
            math.radians(float(left_cube_yaw_deg)),
            target_top_z_m,
            emb,
            int(seed) + 100,
        )
        phase2_tape = np.ascontiguousarray(
            np.column_stack([l_q, np.tile(h_r, (len(l_q), 1))]),
            dtype=np.float64,
        )

        if phase1_steps_executed + len(phase2_tape) > max_total_steps:
            raise ValueError(
                f"Replanned Phase 2 exceeds max_total_steps ({phase1_steps_executed} + {len(phase2_tape)} > {max_total_steps})"
            )
        ranges = validate_raw_recovery_action_bounds(phase2_tape)
        if not ranges["valid"]:
            raise ValueError(f"Replanned Phase 2 violates raw action bounds: {ranges}")
        delta = np.abs(np.diff(phase2_tape, axis=0))
        max_arm_rate = float(delta[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].max())
        max_jaw_rate = float(delta[:, [5, 11]].max())
        if max_arm_rate > 0.035 + 1e-6 or max_jaw_rate > 0.04 + 1e-6:
            raise ValueError(f"Replanned Phase 2 exceeds step rates (arm={max_arm_rate:.5f}, jaw={max_jaw_rate:.5f})")
        if not np.allclose(phase2_tape[0], home12, atol=1e-6) or not np.allclose(phase2_tape[-60:], home12, atol=1e-6):
            raise ValueError("Replanned Phase 2 must start and end with 60-tick folded-home dwell")
        if not np.all(phase2_tape[:, 6:] == h_r):
            raise ValueError("Replanned Phase 2 right arm must remain strictly parked at folded home")

        grip_min = 1000.0
        cam_min = 1000.0
        inter_min = 1000.0
        payload_bottom = 1000.0
        payload_intrusion = 0.0
        tilt_max = 0.0
        for k, q in enumerate(phase2_tape):
            f_l = forward_kinematics(q[:5], "left")
            f_r = forward_kinematics(q[6:11], "right")
            car_l = el["grasp_locked"] <= k < el["released"]
            grip_min = min(grip_min, gripper_table_clearance(f_l, float(q[5])), gripper_table_clearance(f_r, float(q[11])))
            cam_min = min(cam_min, camera_table_clearance(f_l), camera_table_clearance(f_r))
            inter_min = min(
                inter_min,
                inter_arm_clearance(
                    f_l,
                    f_r,
                    left_carrying=car_l,
                    right_carrying=False,
                    left_gripper_q=float(q[5]),
                    right_gripper_q=float(q[11]),
                ),
            )
            if car_l:
                t_pay = f_l.T_tcp @ rl
                v_pay = _cube_verts(t_pay)
                payload_bottom = min(payload_bottom, float(v_pay[:, 2].min()))
                tilt_max = max(tilt_max, _matrix_tilt_deg(t_pay))
                ilo = np.maximum(v_pay.min(0), other_verts.min(0))
                ihi = np.minimum(v_pay.max(0), other_verts.max(0))
                if np.all(ihi > ilo):
                    payload_intrusion = max(payload_intrusion, float(ihi[2] - ilo[2]))

        ar_l = audit_pickup_approach_fixed_finger(
            l_q[:, :5],
            "left",
            tuple(float(v) for v in left_xy),
            float(left_cube_yaw_deg) - 90.0,
            pre_pick_tick=el["pre_pick"],
            grasp_locked_tick=el["grasp_locked"],
        )

    base_xy_sg = t_base_measured_sg[:2, 3]
    stack_xy_err_m = float(np.linalg.norm(p_l[:2, 3] - base_xy_sg))
    stack_z_err_m = abs(float(p_l[2, 3] - base_z_m - float(CUBE_EDGE_M)))
    checks = {
        "raw_bounds": bool(ranges["valid"]),
        "rates": bool(max_arm_rate <= 0.035 + 1e-6 and max_jaw_rate <= 0.04 + 1e-6),
        "gripper_table": bool(grip_min >= 0.0091),
        "fixed_finger_approach": bool(ar_l["min_full_approach_margin_mm"] >= 1.0),
        "camera_cube": bool(ar_l["min_camera_cube_clr_mm"] >= 12.5),
        "camera_table": bool(cam_min >= 0.015),
        "inter_arm": bool(inter_min >= 0.014),
        "payload_table": bool(payload_bottom >= -0.003),
        "payload_other_cube_nominal_AABB": bool(payload_intrusion <= 0.003),
        "stack_alignment": bool(stack_xy_err_m <= 0.012 and stack_z_err_m <= 0.008),
        "right_parked": True,
        "horizon": bool(phase1_steps_executed + len(phase2_tape) <= max_total_steps),
    }
    if not all(checks.values()):
        raise ValueError(f"Replanned Phase 2 failed safety/clearance checks: {checks}")

    motion_sha = compute_phase2_tape_sha256(phase2_tape)
    clearance_report = {
        "checks": checks,
        "left": m_l,
        "left_pickup_full_audit": ar_l,
        "phase2_ticks": int(len(phase2_tape)),
        "total_planned_ticks": int(phase1_steps_executed + len(phase2_tape)),
        "min_gripper_table_mm": grip_min * 1000.0,
        "min_camera_table_mm": cam_min * 1000.0,
        "min_interarm_mm": inter_min * 1000.0,
        "max_arm_rate": max_arm_rate,
        "max_jaw_rate": max_jaw_rate,
        "min_payload_bottom_mm": payload_bottom * 1000.0,
        "max_nominal_payload_AABB_overlap_z_mm": payload_intrusion * 1000.0,
        "max_payload_tilt_deg": tilt_max,
        "stack_xy_error_mm": stack_xy_err_m * 1000.0,
        "stack_z_error_mm": stack_z_err_m * 1000.0,
        "used_measured_pose": True,
        "replan_from_measured_base": True,
    }
    return ReplannedPhase2Result(
        phase2_tape_12d=phase2_tape,
        phase2_events={k: int(v) for k, v in el.items()},
        measured_base_summary=base_summary,
        clearance_report=clearance_report,
        phase2_motion_sha256=motion_sha,
        used_measured_pose=True,
        replan_from_measured_base=True,
    )


def build_cooperative_stack_native_task_spec() -> TaskSpec:
    """Build native-ready (unqualified / live HOLD) cooperative two-arm stacking ``TaskSpec``."""
    scene = SceneSpec(
        scene_id="so101_cooperative_stack_native_v0",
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
                role="right_arm_moves_base",
                nominal_pose_xyz_m=(
                    COOPERATIVE_STACK_NOMINAL_RIGHT_CUBE_XY_USD[0],
                    COOPERATIVE_STACK_NOMINAL_RIGHT_CUBE_XY_USD[1],
                    0.020,
                ),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=0.070,
                color_rgb=(0.14, 0.36, 0.86),
            ),
            SceneObjectSpec(
                name="RedCube",
                body_type="rigid",
                role="left_arm_moves_top",
                nominal_pose_xyz_m=(
                    COOPERATIVE_STACK_NOMINAL_LEFT_CUBE_XY_USD[0],
                    COOPERATIVE_STACK_NOMINAL_LEFT_CUBE_XY_USD[1],
                    0.020,
                ),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=(0.80, 0.10, 0.10),
            ),
        ),
        required_physics_capabilities=("rigid_body",),
        randomization_axes={
            "source_xy": "+/-4 mm",
            "stack_marker_xy": "+/-2 mm around (-0.04, -0.23)",
            "cube_yaw": "+/-2 deg",
        },
        notes="Native-ready rigid scene without distractors; target marker is declarative. Unqualified until live N=1 OVPhysX certification.",
    )
    task = TaskSpec(
        task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
        display_name="Cooperative Two-Phase Two-Cube Stack (Native-Ready, Live HOLD)",
        language_intent=(
            "Right arm places the blue cube on the shared table marker and returns home. "
            "Left arm places the red cube on the blue cube and returns home."
        ),
        arm_mode="bimanual_coupled",
        active_arms=("right", "left"),
        default_generator_id=COOPERATIVE_STACK_NATIVE_GENERATOR_ID,
        scene_spec=scene,
        skill_steps=(
            SkillStepSpec(
                "right_pick_place_base",
                ("right",),
                "Pick BlueBaseBlock, place at shared marker, settle >= 0.5 s, return home >= 1.0 s.",
            ),
            SkillStepSpec(
                "measured_base_replan_handoff",
                ("left", "right"),
                "Capture physically measured settled BlueBaseBlock pose and replan Phase-2 left arm online.",
            ),
            SkillStepSpec(
                "left_pick_stack_red",
                ("left",),
                "After right_home_handoff, pick RedCube, stack onto measured BlueBaseBlock, settle >= 0.5 s, retreat home >= 1.0 s.",
            ),
        ),
        sync_rules=(
            SyncRuleSpec(
                "right_before_left_measured_handoff",
                "precedence",
                "Left stays strictly parked (< 3 deg) until right_home_handoff verifies settled BlueBaseBlock; right stays parked in Phase 2.",
            ),
        ),
        predicates=(
            PredicateSpec(
                "right_base_settled_handoff",
                "milestone",
                "BlueBaseBlock upright (<= 15 deg), near marker (<= 25 mm), resting >= 0.5 s, both arms home >= 1.0 s.",
            ),
            PredicateSpec(
                "cooperative_stacked_settled",
                "milestone",
                "RedCube on BlueBaseBlock (XY <= 18 mm, dZ in [36, 45] mm, tilt <= 15 deg, contact 0.30-0.75 N), resting >= 0.5 s.",
            ),
            PredicateSpec(
                "native_safety_guards",
                "safety_guard",
                "Torque <= 3.35 Nm, speed <= 10.0 rad/s, measured wrist-camera clearance >= 15 mm, zero forbidden contacts.",
            ),
        ),
        max_plan_steps=1500,
        qualification=COOPERATIVE_STACK_NATIVE_QUALIFICATION,
        recommended_physics_backends=("ov_physx",),
        categories=("nominal", "randomized"),
    )
    task.validate()
    return task


class CooperativeStackNativeGenerator:
    """Generates native-ready Stage 0 bundles for ``cooperative_stack_native_v0`` (preview Phase 2)."""

    generator_id = COOPERATIVE_STACK_NATIVE_GENERATOR_ID
    generator_family = "scripted_ik_spline"
    supported_tasks = (COOPERATIVE_STACK_NATIVE_TASK_ID,)
    qualification = COOPERATIVE_STACK_NATIVE_QUALIFICATION

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "nominal",
        scene_overrides: dict[str, Any] | None = None,
    ) -> ExpertPlanArtifact:
        if task.task_id != COOPERATIVE_STACK_NATIVE_TASK_ID or category not in task.categories:
            raise ValueError(f"Unsupported task/category: {task.task_id!r} / {category!r}")
        if embodiment.spec_digest() != canonical_so101_embodiment().spec_digest():
            raise ValueError("Cooperative native generator requires exact canonical parallel folded-home embodiment")
        clean_ov = validate_cooperative_overrides(scene_overrides)
        report, tape = evaluate_cooperative_cpu_nominal(int(seed), category, embodiment, clean_ov)
        if not bool(report["cpu_nominal_geometry_eligible"]):
            raise ValueError(f"Cooperative native nominal geometry failed: {report['checks']}")

        def _obj_xyzw(xy: Sequence[float], angle_deg: float) -> list[float]:
            half = 0.5 * math.radians(float(angle_deg))
            return [float(xy[0]), float(xy[1]), 0.020, 0.0, 0.0, math.sin(half), math.cos(half)]

        events = {
            **{f"right_{k}": int(v) for k, v in report["events_right"].items()},
            **{f"left_{k}": int(v) for k, v in report["events_left"].items()},
        }
        scene_params = {
            "objects_init_xyzw": {
                "BlueBaseBlock": _obj_xyzw(report["source_pick_right"], report["source_yaw_right_deg"]),
                "RedCube": _obj_xyzw(report["source_pick_left"], report["source_yaw_left_deg"]),
            },
            "stack_target_xy_usd": [float(v) for v in report["requested_target"]],
            "left_source_xy_usd": [float(v) for v in report["source_pick_left"]],
            "left_source_yaw_deg": float(report["source_yaw_left_deg"]),
            "right_source_xy_usd": [float(v) for v in report["source_pick_right"]],
            "right_source_yaw_deg": float(report["source_yaw_right_deg"]),
            "phase1_right_ticks": int(report["right_ticks"]),
            "requires_measured_base_replan": True,
            "phase2_preview_nominal_only": True,
            "right_before_left": True,
            "planned_base_release_center_sg": [float(v) for v in report["right"]["release_center_sg"]],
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
            task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
            generator_id=COOPERATIVE_STACK_NATIVE_GENERATOR_ID,
            category=category,
            seed=int(seed),
            scene_digest=scene_digest,
            joint_targets_12d=tape,
            control_hz=20,
            phase_events=events,
            scene_params=scene_params,
            clearance_report=report,
            cpu_gates_passed=True,
            qualification_status="unqualified",
            embodiment_digest=emb_digest,
            template_scene_digest=tpl_digest,
            max_plan_steps=1500,
            eligible=True,
            stage1_handoff_supported=True,
            applied_overrides=clean_ov,
            warnings=(
                "Native-ready Stage 0 plan bundle (UNQUALIFIED / LIVE HOLD). "
                "Stage 1 executes Phase 1 right-arm from this bundle and MUST replan Phase 2 "
                "left-arm online from physically measured settled BlueBaseBlock pose after "
                "right_home_handoff. Not a physically certified demonstration.",
            ),
        )
