"""Clean-room bimanual tensioned cloth half-fold task and IK planner (UNQUALIFIED / HOLD).

OWNERSHIP & LICENSE SEPARATION:
  - 100% original clean-room implementation authored specifically for ``bimanual_cloth_fold_v1``.
  - Completely independent from legacy ``cloth_half_fold_v0`` (``cloth_folding.py`` / internal
    prototype revision ``550056d`` which carries a separate public-release license exclusion).
  - ZERO source code copied from ``cloth_folding.py`` or any external repository.

EXPLICIT PHYSICAL & SOLVER HOLDS (LIVE GPU BLOCKED):
  1. SO-101 pinch-clearance HOLD (``pinch_physically_possible=False``): calibrated SO-101 USD
     convex-hull jaws leave 18.75 mm (native PhysX hulls) / 21.66 mm (Newton-ready USD) gap at
     ``jaw = 0.06 rad`` (and still 0.51 mm / 3.24 mm at the ``-10 deg`` hard stop), failing the
     bilateral pinch inequality ``hull_gap < 2 * (particle_radius + shape_margin)`` (4.0 mm at
     default ``particle_radius = 2 mm, shape_margin = 0 mm``). Additionally, a 4 mm tabletop
     pinch violates the calibrated 8.5 mm SO-101 gripper-table clearance gate. CPU plans use an
     explicit 28 mm hover-surrogate kinematic preview and are NOT physically executable.
  2. Newton 1.9 ``CouplerSolver`` parity HOLD: ``CouplerSolver.contact_sensors`` is ``False`` in
     Isaac Lab 3.1.0, ``VBDSolverCfg`` lacks ``particle_self_contact_gap`` and DAT
     (``rigid_soft_enable_dat``) while silently dropping ``rigid_contact_k_start``,
     ``NewtonOptixRenderer`` does not support deformable surfaces, and ``NewtonWarpRenderer``
     disables CUDA graphs when ``tri_count > 0``.
  3. Qualification is strictly ``status="unqualified"`` with ``gpu_physics_qualified=False``,
     ``gpu_render_qualified=False``, ``sim2real_qualified=False``, and
     ``stage1_handoff_supported=False``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bimanual_so101.core.geometry import TABLE_POS_M, TABLE_SIZE_M
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.contracts import GRIPPER_OPEN_RAD
from bimanual_so101.schedulegen.kinematics import (
    camera_table_clearance,
    forward_kinematics,
    gripper_table_clearance,
    inter_arm_clearance,
    use_arm_layout,
)
from bimanual_so101.schedulegen.motion_planner import _decimate_dense_path, plan_connecting_segment

from ..contracts import (
    EmbodimentSpec,
    ExpertPlanArtifact,
    PredicateSpec,
    QualificationRecord,
    SceneObjectSpec,
    SceneSpec,
    SkillStepSpec,
    SyncRuleSpec,
    TaskSpec,
    check_seed_pool_conflicts,
    compute_effective_scene_digest,
)
from .cube_stack import _pace_segment, solve_multi_pitch_ik

BIMANUAL_CLOTH_TASK_ID: str = "bimanual_cloth_fold_v1"
BIMANUAL_CLOTH_GENERATOR_ID: str = "bimanual_tensioned_cloth_ik_v1"
BIMANUAL_CLOTH_PRIM_NAME: str = "FoldCloth"

BIMANUAL_CLOTH_MIN_PINCH_SPAN_M: float = 0.10
BIMANUAL_CLOTH_PINCH_JAW_RAD: float = 0.06
BIMANUAL_CLOTH_HOVER_SURROGATE_Z_M: float = 0.028
BIMANUAL_CLOTH_LIFT_Z_M: float = 0.064
BIMANUAL_CLOTH_APPROACH_Z_M: float = 0.095
BIMANUAL_CLOTH_FOLD_INSET_M: float = 0.005
BIMANUAL_CLOTH_MAX_PLAN_STEPS: int = 950

BIMANUAL_CLOTH_DEFAULT_WIDTH_X_M: float = 0.22
BIMANUAL_CLOTH_DEFAULT_DEPTH_Y_M: float = 0.14
BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M: tuple[float, float] = (0.0, -0.115)
BIMANUAL_CLOTH_DEFAULT_PINCH_INSET_M: float = 0.015
BIMANUAL_CLOTH_DEFAULT_MAX_SLACK: float = 0.06
BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH: float = 0.05
BIMANUAL_CLOTH_DEFAULT_TARGET_TENSION_RATIO: float = 1.01

BIMANUAL_CLOTH_CLEARANCE_TOL_MM: dict[str, float] = {
    "gripper_table": 8.5,
    "camera_table": 15.0,
    "inter_arm": 14.0,
}

ALLOWED_BIMANUAL_CLOTH_OVERRIDES: frozenset[str] = frozenset(
    {
        "cloth_width_x_m",
        "cloth_depth_y_m",
        "cloth_center_xy_m",
        "cloth_yaw_deg",
        "pinch_edge_inset_m",
        "max_slack_ratio",
        "max_stretch_ratio",
        "target_tension_ratio",
        "fold_clearance_apex_m",
    }
)

# Calibrated SO-101 USD convex-hull jaw-gap measurements (no proprietary USD binaries bundled).
SO101_VERIFIED_JAW_GAP_TABLE_MM: dict[str, Any] = {
    "jaw_limits_rad": (-0.1745, 1.7453),
    "sample_angles_rad": (-0.1745, 0.0, 0.02, 0.06, 0.15),
    "native_physx_hull_gap_mm": (0.51, 14.35, 15.82, 18.75, 24.88),
    "newton_ready_usd_hull_gap_mm": (3.24, 17.25, 18.78, 21.66, 28.17),
    "rotary_jaw_mid_closure_dip_mm_at_0_15rad": -1.9,
    "camera_mount_pitch_deg_samples": (15.0, 30.0, 45.0, 60.0, 90.0),
    "camera_mount_min_z_mm_at_4mm_tip": (-63.18, -42.64, -20.93, 1.09, 44.20),
    "bilateral_pinch_inequality": "hull_gap < 2 * (particle_radius + shape_margin)",
    "gripper_table_clearance_gate_mm": 8.5,
    "camera_table_clearance_gate_mm": 15.0,
}

BIMANUAL_CLOTH_OWNERSHIP_METADATA: dict[str, Any] = {
    "task_id": BIMANUAL_CLOTH_TASK_ID,
    "generator_id": BIMANUAL_CLOTH_GENERATOR_ID,
    "clean_room_original": True,
    "public_release_excluded": False,
    "legacy_v0_license_hold_separate": True,
    "legacy_v0_task_id": "cloth_half_fold_v0",
    "note": (
        "bimanual_cloth_fold_v1 is 100% original clean-room code with zero copied legacy "
        "cloth_half_fold_v0 (rev 550056d) implementation; physical pinch-clearance and "
        "deformable solver HOLDs still block live GPU execution."
    ),
}


def build_pinch_feasibility_hold(
    *,
    jaw_pinch_rad: float = BIMANUAL_CLOTH_PINCH_JAW_RAD,
    particle_radius_m: float = 0.002,
    shape_margin_m: float = 0.0,
    approach_pitch_deg: float = 90.0,
    physical_tabletop_pinch_z_m: float = 0.004,
) -> dict[str, Any]:
    """Evaluate physical SO-101 cloth pinch feasibility from measured USD hull jaw gaps."""
    angles = np.asarray(SO101_VERIFIED_JAW_GAP_TABLE_MM["sample_angles_rad"], dtype=np.float64)
    native_mm = np.asarray(SO101_VERIFIED_JAW_GAP_TABLE_MM["native_physx_hull_gap_mm"], dtype=np.float64)
    newton_mm = np.asarray(SO101_VERIFIED_JAW_GAP_TABLE_MM["newton_ready_usd_hull_gap_mm"], dtype=np.float64)

    q_clamped = float(np.clip(float(jaw_pinch_rad), float(angles[0]), float(angles[-1])))
    native_gap_mm = float(np.interp(q_clamped, angles, native_mm))
    newton_gap_mm = float(np.interp(q_clamped, angles, newton_mm))
    bilateral_thickness_mm = 2.0 * (float(particle_radius_m) + float(shape_margin_m)) * 1000.0

    pitches = np.asarray(SO101_VERIFIED_JAW_GAP_TABLE_MM["camera_mount_pitch_deg_samples"], dtype=np.float64)
    cam_zs = np.asarray(SO101_VERIFIED_JAW_GAP_TABLE_MM["camera_mount_min_z_mm_at_4mm_tip"], dtype=np.float64)
    cam_min_z_mm = float(np.interp(float(np.clip(float(approach_pitch_deg), 15.0, 90.0)), pitches, cam_zs))

    native_hull_closes = bool(native_gap_mm < bilateral_thickness_mm)
    newton_hull_closes = bool(newton_gap_mm < bilateral_thickness_mm)
    camera_gate_ok = bool(cam_min_z_mm >= SO101_VERIFIED_JAW_GAP_TABLE_MM["camera_table_clearance_gate_mm"])
    table_gate_ok = bool(
        float(physical_tabletop_pinch_z_m) * 1000.0
        >= SO101_VERIFIED_JAW_GAP_TABLE_MM["gripper_table_clearance_gate_mm"]
    )
    pinch_possible = bool(native_hull_closes and newton_hull_closes and camera_gate_ok and table_gate_ok)

    reasons: list[str] = []
    if not native_hull_closes:
        reasons.append(
            f"native_physx_hull_gap ({native_gap_mm:.2f} mm) >= 2*(particle_radius+shape_margin) "
            f"({bilateral_thickness_mm:.2f} mm) at jaw={jaw_pinch_rad:.3f} rad"
        )
    if not newton_hull_closes:
        reasons.append(
            f"newton_ready_hull_gap ({newton_gap_mm:.2f} mm) >= 2*(particle_radius+shape_margin) "
            f"({bilateral_thickness_mm:.2f} mm) at jaw={jaw_pinch_rad:.3f} rad"
        )
    if not table_gate_ok:
        reasons.append(
            f"physical_tabletop_pinch_z ({physical_tabletop_pinch_z_m * 1000.0:.2f} mm) < "
            "8.50 mm calibrated SO-101 gripper-table clearance gate"
        )
    if not camera_gate_ok:
        reasons.append(
            f"camera_mount_min_z ({cam_min_z_mm:.2f} mm) < 15.00 mm wrist-camera clearance gate"
        )

    return {
        "hold_active": not pinch_possible,
        "pinch_physically_possible": pinch_possible,
        "jaw_pinch_rad": float(jaw_pinch_rad),
        "particle_radius_mm": round(float(particle_radius_m) * 1000.0, 3),
        "shape_margin_mm": round(float(shape_margin_m) * 1000.0, 3),
        "effective_bilateral_contact_thickness_mm": round(bilateral_thickness_mm, 3),
        "native_physx_hull_gap_mm": round(native_gap_mm, 3),
        "newton_ready_hull_gap_mm": round(newton_gap_mm, 3),
        "hard_stop_neg10deg_native_gap_mm": 0.51,
        "hard_stop_neg10deg_newton_gap_mm": 3.24,
        "rotary_jaw_mid_closure_dip_mm": -1.9,
        "camera_mount_min_z_mm_worst_roll": round(cam_min_z_mm, 3),
        "physical_tabletop_pinch_z_mm": round(float(physical_tabletop_pinch_z_m) * 1000.0, 3),
        "hover_surrogate_tcp_z_mm": round(BIMANUAL_CLOTH_HOVER_SURROGATE_Z_M * 1000.0, 3),
        "bilateral_pinch_inequality": SO101_VERIFIED_JAW_GAP_TABLE_MM["bilateral_pinch_inequality"],
        "native_hull_closes_sheet": native_hull_closes,
        "newton_hull_closes_sheet": newton_hull_closes,
        "table_clearance_gate_ok": table_gate_ok,
        "camera_clearance_gate_ok": camera_gate_ok,
        "blocking_reasons": tuple(reasons),
    }


def build_deformable_solver_hold() -> dict[str, Any]:
    """Return explicit Isaac Lab 3.1 / Newton 1.9 CouplerSolver parity HOLD metadata."""
    blockers = (
        "CouplerSolver.contact_sensors is False in isaaclab==3.1.0 (blocks ContactSensorCfg attachment).",
        "VBDSolverCfg lags Newton 1.9 SolverVBD: lacks particle_self_contact_gap and DAT (rigid_soft_enable_dat), and silently drops rigid_contact_k_start.",
        "NewtonOptixRenderer does not support deformable surfaces; NewtonWarpRenderer disables CUDA graphs when tri_count > 0.",
        "Rigid-only Stage 1/2 backends (ov_physx, newton_steel) lack deformable_surface_cloth physics and are hard-blocked.",
        "add_deformable_from_usd ignores OmniPhysicsDeformableBodyCfg.mass and requires bound newton:* physics material (areal density kg/m^2).",
    )
    return {
        "hold_active": True,
        "coupler_solver_parity_verified": False,
        "contact_sensors_supported": False,
        "rigid_backends_blocked": ("ov_physx", "newton_steel"),
        "target_deformable_backends": ("mjwarp_vbd", "newton_vbd_coupler", "newton_mjwarp"),
        "blocking_reasons": blockers,
    }


BIMANUAL_CLOTH_QUALIFICATION = QualificationRecord(
    status="unqualified",
    cpu_verified=True,
    gpu_physics_qualified=False,
    gpu_render_qualified=False,
    sim2real_qualified=False,
    evidence_summary=(
        "Clean-room bimanual tensioned cloth half-fold specification, hover-surrogate 5-DoF IK "
        "kinematic preview with active inter-pinch tension control, deformable mesh fold evaluator, "
        "and MJWarp+VBD CouplerProxyCfg blueprint verified on CPU only. Zero GPU deformable physics, "
        "rendering, or policy evidence exists."
    ),
    blockers=(
        "pinch_feasibility_hold: calibrated SO-101 USD jaws leave 18.75 mm (native) / 21.66 mm (Newton-ready) gap at 0.06 rad (fails 2*(particle_radius+shape_margin)=4.0 mm) and 4 mm tabletop pinch violates 8.5 mm gripper-table gate.",
        "deformable_solver_hold: Isaac Lab 3.1 CouplerSolver.contact_sensors=False and VBDSolverCfg lacks Newton 1.9 particle_self_contact_gap and DAT parity.",
        "Rigid-only factory backends (ov_physx, newton_steel) are hard-refused for deformable cloth.",
        "CPU trajectory is an explicit 28 mm hover-surrogate kinematic preview, NOT physical certification.",
        "No RTX/NewtonWarp render or policy training evidence exists.",
    ),
)


def _check_finite_number(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"Override {name!r} must be a finite number, got {val!r}")
    return float(val)


def validate_bimanual_cloth_overrides(scene_overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate ``bimanual_cloth_fold_v1`` scene overrides fail-closed."""
    raw = dict(scene_overrides or {})
    unknown = sorted(set(raw) - ALLOWED_BIMANUAL_CLOTH_OVERRIDES)
    if unknown:
        raise ValueError(f"Unknown scene_overrides for {BIMANUAL_CLOTH_GENERATOR_ID}: {unknown}")

    out: dict[str, Any] = {}
    if "cloth_width_x_m" in raw:
        wx = _check_finite_number("cloth_width_x_m", raw["cloth_width_x_m"])
        if not (0.14 <= wx <= 0.28):
            raise ValueError(f"Override 'cloth_width_x_m'={wx} out of [0.14, 0.28]")
        out["cloth_width_x_m"] = wx
    if "cloth_depth_y_m" in raw:
        dy = _check_finite_number("cloth_depth_y_m", raw["cloth_depth_y_m"])
        if not (0.10 <= dy <= 0.20):
            raise ValueError(f"Override 'cloth_depth_y_m'={dy} out of [0.10, 0.20]")
        out["cloth_depth_y_m"] = dy
    if "cloth_center_xy_m" in raw:
        val = raw["cloth_center_xy_m"]
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise ValueError(f"Override 'cloth_center_xy_m' must be [cx, cy], got {val!r}")
        cx = _check_finite_number("cloth_center_xy_m[0]", val[0])
        cy = _check_finite_number("cloth_center_xy_m[1]", val[1])
        if not (-0.04 <= cx <= 0.04 and -0.16 <= cy <= -0.07):
            raise ValueError(f"Override 'cloth_center_xy_m'={[cx, cy]} out of reachable bimanual bounds")
        out["cloth_center_xy_m"] = [cx, cy]
    if "cloth_yaw_deg" in raw:
        yaw = _check_finite_number("cloth_yaw_deg", raw["cloth_yaw_deg"])
        if not (-20.0 <= yaw <= 20.0):
            raise ValueError(f"Override 'cloth_yaw_deg'={yaw} out of [-20.0, 20.0]")
        out["cloth_yaw_deg"] = yaw
    if "pinch_edge_inset_m" in raw:
        inset = _check_finite_number("pinch_edge_inset_m", raw["pinch_edge_inset_m"])
        if not (0.005 <= inset <= 0.030):
            raise ValueError(f"Override 'pinch_edge_inset_m'={inset} out of [0.005, 0.030]")
        out["pinch_edge_inset_m"] = inset
    if "max_slack_ratio" in raw:
        ms = _check_finite_number("max_slack_ratio", raw["max_slack_ratio"])
        if not (0.02 <= ms <= 0.15):
            raise ValueError(f"Override 'max_slack_ratio'={ms} out of [0.02, 0.15]")
        out["max_slack_ratio"] = ms
    if "max_stretch_ratio" in raw:
        mt = _check_finite_number("max_stretch_ratio", raw["max_stretch_ratio"])
        if not (0.02 <= mt <= 0.12):
            raise ValueError(f"Override 'max_stretch_ratio'={mt} out of [0.02, 0.12]")
        out["max_stretch_ratio"] = mt
    if "target_tension_ratio" in raw:
        tr = _check_finite_number("target_tension_ratio", raw["target_tension_ratio"])
        if not (0.96 <= tr <= 1.04):
            raise ValueError(f"Override 'target_tension_ratio'={tr} out of [0.96, 1.04]")
        out["target_tension_ratio"] = tr
    if "fold_clearance_apex_m" in raw:
        az = _check_finite_number("fold_clearance_apex_m", raw["fold_clearance_apex_m"])
        if not (0.060 <= az <= 0.130):
            raise ValueError(f"Override 'fold_clearance_apex_m'={az} out of [0.060, 0.130]")
        out["fold_clearance_apex_m"] = az

    # Cross-field physical invariants: pinch span >= 0.10 m and target tension inside [1-slack, 1+stretch].
    eff_wx = float(out.get("cloth_width_x_m", BIMANUAL_CLOTH_DEFAULT_WIDTH_X_M))
    eff_inset = float(out.get("pinch_edge_inset_m", BIMANUAL_CLOTH_DEFAULT_PINCH_INSET_M))
    eff_rest_span = eff_wx - 2.0 * eff_inset
    if eff_rest_span < BIMANUAL_CLOTH_MIN_PINCH_SPAN_M:
        raise ValueError(
            f"Effective rest pinch span {eff_rest_span:.4f} m (width={eff_wx:.3f} - 2*inset={eff_inset:.3f}) "
            f"is below minimum separated pinch span {BIMANUAL_CLOTH_MIN_PINCH_SPAN_M:.3f} m"
        )
    eff_slack = float(out.get("max_slack_ratio", BIMANUAL_CLOTH_DEFAULT_MAX_SLACK))
    eff_stretch = float(out.get("max_stretch_ratio", BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH))
    eff_target = float(out.get("target_tension_ratio", BIMANUAL_CLOTH_DEFAULT_TARGET_TENSION_RATIO))
    if not ((1.0 - eff_slack + 0.005) <= eff_target <= (1.0 + eff_stretch - 0.005)):
        raise ValueError(
            f"Override target_tension_ratio={eff_target:.4f} must stay strictly within "
            f"[{1.0 - eff_slack + 0.005:.4f}, {1.0 + eff_stretch - 0.005:.4f}]"
        )
    return out


@dataclass(frozen=True)
class RectangularClothSpec:
    """Clean-room rectangular cloth pose and pinch-anchor geometry in USD env-local frame."""

    center_x_m: float = BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M[0]
    center_y_m: float = BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M[1]
    width_x_m: float = BIMANUAL_CLOTH_DEFAULT_WIDTH_X_M
    depth_y_m: float = BIMANUAL_CLOTH_DEFAULT_DEPTH_Y_M
    yaw_rad: float = 0.0
    pinch_edge_inset_m: float = BIMANUAL_CLOTH_DEFAULT_PINCH_INSET_M
    fold_thickness_inset_m: float = BIMANUAL_CLOTH_FOLD_INSET_M

    def axes_uv(self) -> tuple[np.ndarray, np.ndarray]:
        c = math.cos(float(self.yaw_rad))
        s = math.sin(float(self.yaw_rad))
        u_hat = np.array([c, s], dtype=np.float64)
        v_hat = np.array([-s, c], dtype=np.float64)
        return u_hat, v_hat

    def local_xy_to_world(self, local_xy: np.ndarray) -> np.ndarray:
        u_hat, v_hat = self.axes_uv()
        pts = np.asarray(local_xy, dtype=np.float64)
        center = np.array([self.center_x_m, self.center_y_m], dtype=np.float64)
        if pts.ndim == 1:
            return center + pts[0] * u_hat + pts[1] * v_hat
        return center[None, :] + pts[:, 0:1] * u_hat[None, :] + pts[:, 1:2] * v_hat[None, :]

    def world_xy_to_local(self, world_xy: np.ndarray) -> np.ndarray:
        u_hat, v_hat = self.axes_uv()
        pts = np.asarray(world_xy, dtype=np.float64)
        center = np.array([self.center_x_m, self.center_y_m], dtype=np.float64)
        rel = pts - center
        if rel.ndim == 1:
            return np.array([float(np.dot(rel, u_hat)), float(np.dot(rel, v_hat))], dtype=np.float64)
        return np.column_stack([rel @ u_hat, rel @ v_hat])

    def corner_positions_xy(self) -> dict[str, np.ndarray]:
        hx = 0.5 * float(self.width_x_m)
        hy = 0.5 * float(self.depth_y_m)
        local = np.array([[-hx, -hy], [hx, -hy], [-hx, hy], [hx, hy]], dtype=np.float64)
        world = self.local_xy_to_world(local)
        return {
            "near_left": world[0],
            "near_right": world[1],
            "far_left": world[2],
            "far_right": world[3],
        }

    def pinch_anchor_targets_xy(self) -> dict[str, Any]:
        hx = 0.5 * float(self.width_x_m)
        hy = 0.5 * float(self.depth_y_m)
        ix = float(self.pinch_edge_inset_m)
        iy = min(float(self.pinch_edge_inset_m), 0.25 * float(self.depth_y_m))
        f_ins = float(self.fold_thickness_inset_m)

        left_start = self.local_xy_to_world(np.array([-hx + ix, -hy + iy], dtype=np.float64))
        right_start = self.local_xy_to_world(np.array([hx - ix, -hy + iy], dtype=np.float64))
        left_goal = self.local_xy_to_world(np.array([-hx + ix, hy - iy - f_ins], dtype=np.float64))
        right_goal = self.local_xy_to_world(np.array([hx - ix, hy - iy - f_ins], dtype=np.float64))
        rest_span_m = float(np.linalg.norm(right_start - left_start))
        return {
            "left_start": left_start,
            "right_start": right_start,
            "left_goal": left_goal,
            "right_goal": right_goal,
            "rest_span_m": rest_span_m,
            "pinch_inset_x_m": ix,
            "pinch_inset_y_m": iy,
        }


@dataclass(frozen=True)
class ClothMeshTemplate:
    """Clean-room structured triangle mesh for rectangular cloth evaluation and preview."""

    num_cols: int
    num_rows: int
    spec: RectangularClothSpec
    rest_local_xy: np.ndarray  # (N, 2)
    rest_world_xyz: np.ndarray  # (N, 3)
    faces: np.ndarray  # (F, 3) int64
    corner_vertex_ids: dict[str, int]
    near_edge_vertex_ids: tuple[int, ...]
    far_edge_vertex_ids: tuple[int, ...]
    crease_vertex_ids: tuple[int, ...]
    left_pinch_vertex_ids: tuple[int, ...]
    right_pinch_vertex_ids: tuple[int, ...]
    lower_half_vertex_ids: tuple[int, ...]
    upper_half_vertex_ids: tuple[int, ...]


def build_rectangular_cloth_mesh(
    spec: RectangularClothSpec,
    *,
    cell_size_m: float = 0.0125,
    resting_z_m: float = 0.002,
    pinch_patch_radius_m: float = 0.022,
) -> ClothMeshTemplate:
    """Construct a mirror-symmetric odd-row cloth triangle mesh with disjoint pinch vertex sets."""
    if float(cell_size_m) <= 0.0:
        raise ValueError(f"cell_size_m must be positive, got {cell_size_m}")
    cols = max(7, int(round(float(spec.width_x_m) / float(cell_size_m))) + 1)
    rows = max(7, int(round(float(spec.depth_y_m) / float(cell_size_m))) + 1)
    if cols % 2 == 0:
        cols += 1
    if rows % 2 == 0:
        rows += 1

    xs = np.linspace(-0.5 * float(spec.width_x_m), 0.5 * float(spec.width_x_m), cols, dtype=np.float64)
    ys = np.linspace(-0.5 * float(spec.depth_y_m), 0.5 * float(spec.depth_y_m), rows, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    rest_local_xy = np.column_stack([xx.ravel(), yy.ravel()])
    rest_world_xy = spec.local_xy_to_world(rest_local_xy)
    rest_world_xyz = np.column_stack([rest_world_xy, np.full(len(rest_local_xy), float(resting_z_m), dtype=np.float64)])

    face_rows: list[tuple[int, int, int]] = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            b = a + 1
            d = (r + 1) * cols + c
            e = d + 1
            face_rows.append((a, b, e))
            face_rows.append((a, e, d))
    faces = np.asarray(face_rows, dtype=np.int64)

    mid_row = rows // 2
    near_edge = tuple(range(0, cols))
    far_edge = tuple(range((rows - 1) * cols, rows * cols))
    crease_ids = tuple(range(mid_row * cols, (mid_row + 1) * cols))
    lower_half = tuple(i for i in range(len(rest_local_xy)) if float(rest_local_xy[i, 1]) > 1e-9)
    upper_half = tuple(i for i in range(len(rest_local_xy)) if float(rest_local_xy[i, 1]) < -1e-9)

    anchors = spec.pinch_anchor_targets_xy()
    l_dists = np.linalg.norm(rest_world_xy - anchors["left_start"][None, :], axis=1)
    r_dists = np.linalg.norm(rest_world_xy - anchors["right_start"][None, :], axis=1)
    rad = float(pinch_patch_radius_m)
    left_ids = tuple(int(i) for i in np.where((l_dists <= rad) & (l_dists < r_dists))[0].tolist())
    right_ids = tuple(int(i) for i in np.where((r_dists <= rad) & (r_dists < l_dists))[0].tolist())
    if not left_ids:
        left_ids = (int(np.argmin(l_dists)),)
    if not right_ids:
        right_ids = (int(np.argmin(r_dists)),)

    corners = {
        "near_left": 0,
        "near_right": cols - 1,
        "far_left": (rows - 1) * cols,
        "far_right": rows * cols - 1,
    }
    return ClothMeshTemplate(
        num_cols=cols,
        num_rows=rows,
        spec=spec,
        rest_local_xy=rest_local_xy,
        rest_world_xyz=rest_world_xyz,
        faces=faces,
        corner_vertex_ids=corners,
        near_edge_vertex_ids=near_edge,
        far_edge_vertex_ids=far_edge,
        crease_vertex_ids=crease_ids,
        left_pinch_vertex_ids=left_ids,
        right_pinch_vertex_ids=right_ids,
        lower_half_vertex_ids=lower_half,
        upper_half_vertex_ids=upper_half,
    )


def compute_active_tension_telemetry(
    joint_targets_12d: np.ndarray,
    *,
    rest_span_m: float,
    active_start_tick: int,
    active_end_tick: int,
    max_slack_ratio: float = BIMANUAL_CLOTH_DEFAULT_MAX_SLACK,
    max_stretch_ratio: float = BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH,
    arm_layout_preset: str = "tabletop_parallel_v1",
) -> dict[str, Any]:
    """Compute per-tick FK inter-pinch span, tension ratio, slack margin, and stretch margin."""
    traj = np.asarray(joint_targets_12d, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] != 12 or len(traj) == 0:
        raise ValueError(f"Expected non-empty (T, 12) trajectory, got {traj.shape}")
    if float(rest_span_m) <= 0.0:
        raise ValueError(f"rest_span_m must be positive, got {rest_span_m}")

    n_ticks = len(traj)
    start_i = max(0, min(n_ticks - 1, int(active_start_tick)))
    end_i = max(start_i, min(n_ticks - 1, int(active_end_tick)))

    span_arr = np.empty(n_ticks, dtype=np.float64)
    with use_arm_layout(arm_layout_preset):
        for k in range(n_ticks):
            p_l = forward_kinematics(traj[k, :5], "left").T_tcp[:3, 3]
            p_r = forward_kinematics(traj[k, 6:11], "right").T_tcp[:3, 3]
            span_arr[k] = float(np.linalg.norm(p_r - p_l))

    ratio_arr = span_arr / float(rest_span_m)
    min_ratio_lim = 1.0 - float(max_slack_ratio)
    max_ratio_lim = 1.0 + float(max_stretch_ratio)
    slack_margin = ratio_arr - min_ratio_lim
    stretch_margin = max_ratio_lim - ratio_arr

    active_mask = np.zeros(n_ticks, dtype=bool)
    active_mask[start_i : end_i + 1] = True

    act_spans = span_arr[active_mask]
    act_ratios = ratio_arr[active_mask]
    act_slack = slack_margin[active_mask]
    act_stretch = stretch_margin[active_mask]

    all_within_bounds = bool(
        np.all(act_spans >= BIMANUAL_CLOTH_MIN_PINCH_SPAN_M - 1e-9)
        and np.all(act_slack >= -1e-9)
        and np.all(act_stretch >= -1e-9)
    )
    return {
        "rest_span_m": round(float(rest_span_m), 5),
        "active_window_ticks": [int(start_i), int(end_i)],
        "active_tick_count": int(np.sum(active_mask)),
        "max_slack_ratio": float(max_slack_ratio),
        "max_stretch_ratio": float(max_stretch_ratio),
        "min_allowed_tension_ratio": round(min_ratio_lim, 5),
        "max_allowed_tension_ratio": round(max_ratio_lim, 5),
        "min_pinch_span_m": round(float(np.min(act_spans)), 5),
        "max_pinch_span_m": round(float(np.max(act_spans)), 5),
        "min_tension_ratio": round(float(np.min(act_ratios)), 5),
        "max_tension_ratio": round(float(np.max(act_ratios)), 5),
        "min_slack_margin": round(float(np.min(act_slack)), 5),
        "min_stretch_margin": round(float(np.min(act_stretch)), 5),
        "min_span_ge_100mm": bool(float(np.min(act_spans)) >= BIMANUAL_CLOTH_MIN_PINCH_SPAN_M - 1e-9),
        "all_tension_bounds_satisfied": all_within_bounds,
        "arrays": {
            "pinch_span_m": span_arr.astype(np.float32),
            "tension_ratio": ratio_arr.astype(np.float32),
            "slack_margin": slack_margin.astype(np.float32),
            "stretch_margin": stretch_margin.astype(np.float32),
            "active_tension_mask": active_mask,
        },
    }


def build_bimanual_cloth_fold_task_spec() -> TaskSpec:
    """Build the clean-room ``bimanual_cloth_fold_v1`` TaskSpec (strictly UNQUALIFIED / HOLD)."""
    pinch_hold = build_pinch_feasibility_hold()
    solver_hold = build_deformable_solver_hold()
    scene = SceneSpec(
        scene_id="so101_bimanual_cloth_fold_v1",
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
                name=BIMANUAL_CLOTH_PRIM_NAME,
                body_type="deformable_surface",
                role="manipulated_deformable_cloth",
                nominal_pose_xyz_m=(
                    BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M[0],
                    BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M[1],
                    0.002,
                ),
                dimensions_m={
                    "x": BIMANUAL_CLOTH_DEFAULT_WIDTH_X_M,
                    "y": BIMANUAL_CLOTH_DEFAULT_DEPTH_Y_M,
                    "thickness": 0.002,
                },
                mass_kg=0.048,
                material_notes=(
                    "Clean-room odd-grid rectangular deformable surface cloth (areal density 0.22 kg/m^2); "
                    "requires coupled rigid+deformable VBD backend; hard-blocked on rigid-only backends."
                ),
            ),
        ),
        required_physics_capabilities=("rigid_body", "deformable_surface_cloth"),
        randomization_axes={
            "cloth_width_x_m": "in [0.19, 0.24] m (rest pinch span >= 0.16 m > 0.10 m minimum)",
            "cloth_depth_y_m": "in [0.12, 0.16] m",
            "cloth_center_xy_m": "x in [-0.018, 0.018] m, y in [-0.130, -0.100] m",
            "cloth_yaw_deg": "in [-10.0, 10.0] deg",
            "target_tension_ratio": "in [1.005, 1.018] (active inter-pinch tension band)",
        },
        workspace_bounds_m={
            "center_x": (-0.04, 0.04),
            "center_y": (-0.16, -0.07),
        },
        notes=(
            "UNQUALIFIED clean-room bimanual cloth half-fold task. "
            f"pinch_feasibility_hold={pinch_hold['hold_active']} "
            f"(pinch_physically_possible={pinch_hold['pinch_physically_possible']}, "
            f"native_gap={pinch_hold['native_physx_hull_gap_mm']}mm, "
            f"newton_gap={pinch_hold['newton_ready_hull_gap_mm']}mm vs "
            f"2*(r+margin)={pinch_hold['effective_bilateral_contact_thickness_mm']}mm); "
            f"deformable_solver_hold={solver_hold['hold_active']}."
        ),
    )

    spec = TaskSpec(
        task_id=BIMANUAL_CLOTH_TASK_ID,
        display_name="Bimanual Tensioned Cloth Half-Fold v1 (Clean-Room, UNQUALIFIED / HOLD)",
        language_intent=(
            "Simultaneously pinch the left and right near corners of the cloth with both arms "
            "separated by at least 10 cm, lift and fold the cloth cleanly in half onto the opposing "
            "far edge while maintaining continuous inter-pinch tension without slack collapse or "
            "tearing stretch, release cleanly, and return both arms to folded home."
        ),
        arm_mode="bimanual_coupled",
        active_arms=("left", "right"),
        default_generator_id=BIMANUAL_CLOTH_GENERATOR_ID,
        scene_spec=scene,
        skill_steps=(
            SkillStepSpec(
                "dual_separated_pinch",
                ("left", "right"),
                "Position left and right grippers symmetrically over distinct near-corner pinch patches (>= 0.10 m apart) and close synchronously.",
                contact_allowlist=(f"left/gripper:{BIMANUAL_CLOTH_PRIM_NAME}", f"left/jaw:{BIMANUAL_CLOTH_PRIM_NAME}", f"right/gripper:{BIMANUAL_CLOTH_PRIM_NAME}", f"right/jaw:{BIMANUAL_CLOTH_PRIM_NAME}"),
            ),
            SkillStepSpec(
                "tensioned_lift",
                ("left", "right"),
                "Lift both pinched corners together while ramping inter-pinch span to active target tension ratio inside [1 - max_slack, 1 + max_stretch].",
            ),
            SkillStepSpec(
                "synchronized_tensioned_fold_arc",
                ("left", "right"),
                "Sweep coupled circular fold arcs about the center crease line while continuously regulating inter-pinch span and tension margins.",
            ),
            SkillStepSpec(
                "aligned_place_and_release",
                ("left", "right"),
                "Lower folded near corners onto opposing far corners with fold-thickness inset, open both jaws synchronously, and settle.",
            ),
            SkillStepSpec(
                "dual_folded_home_retreat",
                ("left", "right"),
                "Retreat upward and return both arms synchronously to folded_home_v1 without disturbing the folded cloth.",
            ),
        ),
        sync_rules=(
            SyncRuleSpec(
                "separated_dual_pinch_span",
                "coupled_geodesic",
                "Left and right pinch anchors must remain separated by >= 0.10 m on distinct corner vertex sets throughout grasp and fold.",
                {"min_pinch_span_m": BIMANUAL_CLOTH_MIN_PINCH_SPAN_M},
            ),
            SyncRuleSpec(
                "active_inter_pinch_tension_envelope",
                "coupled_geodesic",
                "Active inter-pinch span L_pinch(t) must remain within [L_rest*(1-max_slack), L_rest*(1+max_stretch)] at every transport/fold tick.",
                {
                    "max_slack_ratio": BIMANUAL_CLOTH_DEFAULT_MAX_SLACK,
                    "max_stretch_ratio": BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH,
                    "target_tension_ratio": BIMANUAL_CLOTH_DEFAULT_TARGET_TENSION_RATIO,
                },
            ),
        ),
        predicates=(
            PredicateSpec(
                "bilateral_dual_corner_pinch",
                "milestone",
                "Both left and right arms achieve >= 0.05 N bilateral jaw contact on disjoint corner vertex sets separated >= 0.10 m.",
                {"min_contact_n": 0.05, "min_pinch_span_m": BIMANUAL_CLOTH_MIN_PINCH_SPAN_M},
            ),
            PredicateSpec(
                "continuous_inter_pinch_tension",
                "milestone",
                "Continuous tension ratio L_pinch(t)/L_rest in [1 - max_slack, 1 + max_stretch] across entire lift and fold arc.",
                {"max_slack_ratio": BIMANUAL_CLOTH_DEFAULT_MAX_SLACK, "max_stretch_ratio": BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH},
            ),
            PredicateSpec(
                "folded_shape_coverage_alignment_flatness",
                "continuous_shape",
                "Final settled fold meets folded IoU >= 0.80, target coverage >= 0.82, corner-pair alignment <= 16 mm mean / 24 mm max, edge symmetry <= 18 mm, and crease/layer flatness.",
                {
                    "min_folded_iou": 0.80,
                    "min_area_coverage": 0.82,
                    "max_corner_mean_error_mm": 16.0,
                    "max_corner_worst_error_mm": 24.0,
                    "max_edge_symmetry_error_mm": 18.0,
                    "max_crease_straightness_mm": 12.0,
                    "max_layer_z_std_mm": 6.0,
                },
            ),
            PredicateSpec(
                "pinch_and_solver_hold_guards",
                "safety_guard",
                "Fail-closed physical SO-101 pinch-clearance HOLD (pinch_physically_possible=False) and Newton 1.9 CouplerSolver parity HOLD.",
                {
                    "pinch_feasibility_hold": True,
                    "pinch_physically_possible": False,
                    "deformable_solver_hold": True,
                    "gripper_table_mm": 8.5,
                    "camera_table_mm": 15.0,
                    "inter_arm_mm": 14.0,
                },
            ),
        ),
        max_plan_steps=BIMANUAL_CLOTH_MAX_PLAN_STEPS,
        qualification=BIMANUAL_CLOTH_QUALIFICATION,
        extra_obs_keys=("observation.environment_state",),
        recommended_physics_backends=("newton_mjwarp",),
        categories=("nominal", "randomized"),
    )
    spec.validate()
    return spec


def _synchronize_dual_arm_polylines(
    ql_pts: np.ndarray,
    gl_pts: np.ndarray,
    qr_pts: np.ndarray,
    gr_pts: np.ndarray,
    *,
    arm_rate: float,
    jaw_rate: float,
) -> np.ndarray:
    """Rate-limit left and right joint polylines and align them onto one shared clock."""
    ql_paced, gl_paced = _pace_segment(ql_pts, gl_pts, arm_rate=arm_rate, jaw_rate=jaw_rate)
    qr_paced, gr_paced = _pace_segment(qr_pts, gr_pts, arm_rate=arm_rate, jaw_rate=jaw_rate)
    n_steps = max(len(ql_paced), len(qr_paced))
    if len(ql_paced) < n_steps:
        grid = np.linspace(0.0, float(len(ql_paced) - 1), n_steps)
        src = np.arange(len(ql_paced), dtype=np.float64)
        ql_paced = np.column_stack([np.interp(grid, src, ql_paced[:, j]) for j in range(5)])
        gl_paced = np.interp(grid, src, gl_paced)
    if len(qr_paced) < n_steps:
        grid = np.linspace(0.0, float(len(qr_paced) - 1), n_steps)
        src = np.arange(len(qr_paced), dtype=np.float64)
        qr_paced = np.column_stack([np.interp(grid, src, qr_paced[:, j]) for j in range(5)])
        gr_paced = np.interp(grid, src, gr_paced)
    return np.concatenate([ql_paced, gl_paced[:, None], qr_paced, gr_paced[:, None]], axis=1)


def _synchronize_dual_arm_step(
    la: np.ndarray,
    lb: np.ndarray,
    ga: float,
    gb: float,
    ra: np.ndarray,
    rb: np.ndarray,
    *,
    arm_rate: float,
    jaw_rate: float,
    ga_r: float | None = None,
    gb_r: float | None = None,
) -> np.ndarray:
    return _synchronize_dual_arm_polylines(
        np.vstack([la, lb]),
        np.array([ga, gb], dtype=np.float64),
        np.vstack([ra, rb]),
        np.array([ga if ga_r is None else ga_r, gb if gb_r is None else gb_r], dtype=np.float64),
        arm_rate=arm_rate,
        jaw_rate=jaw_rate,
    )


def _synchronize_dual_arm_dwell(ql: np.ndarray, qr: np.ndarray, gl: float, gr: float, ticks: int) -> np.ndarray:
    row = np.concatenate([ql, [float(gl)], qr, [float(gr)]])
    return np.tile(row[None, :], (int(ticks), 1))


class BimanualTensionedClothFoldGenerator:
    """Clean-room coupled bimanual cloth half-fold IK planner with active tension control.

    Outputs an explicit CPU hover-surrogate kinematic preview (``stage1_handoff_supported=False``,
    ``qualification_status="unqualified"``) carrying calibrated SO-101 pinch-clearance HOLD and
    Newton 1.9 CouplerSolver parity HOLD metadata.
    """

    generator_id: str = BIMANUAL_CLOTH_GENERATOR_ID
    generator_family: str = "bimanual_tensioned_cloth_ik"
    supported_tasks: tuple[str, ...] = (BIMANUAL_CLOTH_TASK_ID,)
    qualification: QualificationRecord = BIMANUAL_CLOTH_QUALIFICATION

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "nominal",
        scene_overrides: Mapping[str, Any] | None = None,
        enforce_fresh_seed: bool = True,
    ) -> ExpertPlanArtifact:
        if task.task_id not in self.supported_tasks:
            raise ValueError(f"{self.generator_id} supports {self.supported_tasks}, got {task.task_id!r}")
        if type(seed) is not int or seed < 0:
            raise ValueError(f"seed must be strict non-negative int, got {seed!r}")
        if enforce_fresh_seed:
            seed_check = check_seed_pool_conflicts([seed], purpose="fresh_generation")
            if not seed_check["ok"]:
                raise ValueError(
                    f"Seed {seed} conflicts with reserved/protected seed pool(s) in manifests/seed_splits.json: "
                    f"{seed_check['conflicts']}"
                )

        eff_cat = task.categories[0] if category == "default" else str(category)
        if eff_cat not in task.categories:
            raise ValueError(f"Invalid category {eff_cat!r} for {task.task_id}; expected one of {task.categories}")
        overrides = validate_bimanual_cloth_overrides(scene_overrides)

        rng = np.random.default_rng(seed)
        if eff_cat == "nominal":
            width_x = float(overrides.get("cloth_width_x_m", BIMANUAL_CLOTH_DEFAULT_WIDTH_X_M))
            depth_y = float(overrides.get("cloth_depth_y_m", BIMANUAL_CLOTH_DEFAULT_DEPTH_Y_M))
            center_xy = tuple(float(v) for v in overrides.get("cloth_center_xy_m", BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M))
            yaw_deg = float(overrides.get("cloth_yaw_deg", 0.0))
            target_tension = float(
                overrides.get("target_tension_ratio", BIMANUAL_CLOTH_DEFAULT_TARGET_TENSION_RATIO)
            )
        else:
            rand_wx = float(rng.uniform(0.19, 0.24))
            rand_dy = float(rng.uniform(0.12, 0.16))
            rand_cx = float(rng.uniform(-0.018, 0.018))
            rand_cy = float(rng.uniform(-0.130, -0.100))
            rand_yaw = float(rng.uniform(-10.0, 10.0))
            rand_tension = float(rng.uniform(1.005, 1.018))
            width_x = float(overrides.get("cloth_width_x_m", rand_wx))
            depth_y = float(overrides.get("cloth_depth_y_m", rand_dy))
            center_xy = tuple(float(v) for v in overrides.get("cloth_center_xy_m", (rand_cx, rand_cy)))
            yaw_deg = float(overrides.get("cloth_yaw_deg", rand_yaw))
            target_tension = float(overrides.get("target_tension_ratio", rand_tension))

        pinch_inset = float(overrides.get("pinch_edge_inset_m", BIMANUAL_CLOTH_DEFAULT_PINCH_INSET_M))
        max_slack = float(overrides.get("max_slack_ratio", BIMANUAL_CLOTH_DEFAULT_MAX_SLACK))
        max_stretch = float(overrides.get("max_stretch_ratio", BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH))
        target_tension = float(np.clip(target_tension, 1.0 - max_slack + 0.01, 1.0 + max_stretch - 0.01))

        cloth_spec = RectangularClothSpec(
            center_x_m=center_xy[0],
            center_y_m=center_xy[1],
            width_x_m=width_x,
            depth_y_m=depth_y,
            yaw_rad=math.radians(yaw_deg),
            pinch_edge_inset_m=pinch_inset,
            fold_thickness_inset_m=BIMANUAL_CLOTH_FOLD_INSET_M,
        )
        anchors = cloth_spec.pinch_anchor_targets_xy()
        rest_span_m = float(anchors["rest_span_m"])
        if rest_span_m < BIMANUAL_CLOTH_MIN_PINCH_SPAN_M:
            raise ValueError(
                f"Sampled cloth pinch span {rest_span_m:.4f} m < {BIMANUAL_CLOTH_MIN_PINCH_SPAN_M:.3f} m"
            )
        mesh_template = build_rectangular_cloth_mesh(cloth_spec)
        corners = cloth_spec.corner_positions_xy()

        u_hat, v_hat = cloth_spec.axes_uv()
        mid_start_xy = 0.5 * (anchors["left_start"] + anchors["right_start"])
        mid_goal_xy = 0.5 * (anchors["left_goal"] + anchors["right_goal"])
        crease_mid_xy = 0.5 * (mid_start_xy + mid_goal_xy)
        fold_vec = mid_goal_xy - mid_start_xy
        fold_radius = 0.5 * float(np.linalg.norm(fold_vec))
        fold_dir = fold_vec / max(1e-9, float(np.linalg.norm(fold_vec)))

        grasp_z = BIMANUAL_CLOTH_HOVER_SURROGATE_Z_M
        lift_z = BIMANUAL_CLOTH_LIFT_Z_M
        default_apex_z = max(lift_z + 0.020, grasp_z + fold_radius)
        apex_z = float(overrides.get("fold_clearance_apex_m", default_apex_z))
        arc_vertical_amp = max(0.025, apex_z - grasp_z)

        def _pair_xy(centroid_xy: np.ndarray, tension_ratio: float) -> tuple[np.ndarray, np.ndarray]:
            half_span = 0.5 * float(tension_ratio) * rest_span_m
            return centroid_xy - half_span * u_hat, centroid_xy + half_span * u_hat

        q_home_l = np.asarray(embodiment.q_home_left_rad[:5], dtype=np.float64)
        q_home_r = np.asarray(embodiment.q_home_right_rad[:5], dtype=np.float64)
        g_home_l = float(embodiment.q_home_left_rad[5])
        g_home_r = float(embodiment.q_home_right_rad[5])
        g_return = float(embodiment.return_jaw_rad)
        q_via_l = (
            np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64)
            if embodiment.unfold_via_rad is not None
            else q_home_l.copy()
        )
        q_via_r = (
            np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64)
            if embodiment.unfold_via_rad is not None
            else q_home_r.copy()
        )
        arm_rate_cap = min(0.025, float(embodiment.arm_step_delta_max_rad) * 0.88)
        jaw_rate_cap = min(0.030, float(embodiment.jaw_step_delta_max_rad) * 0.88)

        max_ik_err_mm = 0.0
        with use_arm_layout(embodiment.arm_layout_preset):
            def _solve(arm: str, xy: np.ndarray, z: float, q_seed: np.ndarray | None = None) -> np.ndarray:
                nonlocal max_ik_err_mm
                q_sol, err_mm, _, _ = solve_multi_pitch_ik(
                    arm,
                    (float(xy[0]), float(xy[1])),
                    float(z),
                    q_seed=q_seed,
                    mirror_right=(arm == "right"),
                    home_pose_preset=embodiment.home_pose_preset,
                )
                max_ik_err_mm = max(max_ik_err_mm, float(err_mm))
                return q_sol

            # 1. Pre-pinch & hover-surrogate pinch poses at exact rest span (tension_ratio = 1.00).
            l_start_xy, r_start_xy = _pair_xy(mid_start_xy, 1.0)
            ql_pre = _solve("left", l_start_xy, BIMANUAL_CLOTH_APPROACH_Z_M)
            qr_pre = _solve("right", r_start_xy, BIMANUAL_CLOTH_APPROACH_Z_M)
            ql_pinch = _solve("left", l_start_xy, grasp_z, ql_pre)
            qr_pinch = _solve("right", r_start_xy, grasp_z, qr_pre)

            # 2. Tensioned lift ramp (smoothly engages active target_tension_ratio).
            lift_substeps = 3
            ql_lift_seq: list[np.ndarray] = []
            qr_lift_seq: list[np.ndarray] = []
            prev_l, prev_r = ql_pinch, qr_pinch
            for k_idx in range(1, lift_substeps + 1):
                frac = float(k_idx) / float(lift_substeps)
                z_k = grasp_z + frac * (lift_z - grasp_z)
                tau_k = 1.0 + frac * (target_tension - 1.0)
                lx_k, rx_k = _pair_xy(mid_start_xy, tau_k)
                ql_k = _solve("left", lx_k, z_k, prev_l)
                qr_k = _solve("right", rx_k, z_k, prev_r)
                ql_lift_seq.append(ql_k)
                qr_lift_seq.append(qr_k)
                prev_l, prev_r = ql_k, qr_k

            # 3. Synchronized circular-arc fold with dense active inter-pinch tension waypoints.
            # Sweep alpha from near-lifted (~0.80*pi) over apex (0.50*pi) to far-approach (~0.14*pi).
            n_arc_pts = 10
            alphas = np.linspace(0.80 * math.pi, 0.14 * math.pi, n_arc_pts)
            ql_arc_seq: list[np.ndarray] = []
            qr_arc_seq: list[np.ndarray] = []
            for idx_a, alpha in enumerate(alphas):
                s_prog = float(idx_a) / float(max(1, n_arc_pts - 1))
                # Gentle bell-shaped tension profile staying near target_tension across the arc.
                tau_arc = 1.0 + (target_tension - 1.0) * (0.85 + 0.15 * math.sin(math.pi * s_prog))
                c_xy = crease_mid_xy + (fold_radius * math.cos(float(alpha))) * fold_dir
                z_arc = max(grasp_z + 0.014, grasp_z + arc_vertical_amp * math.sin(float(alpha)))
                lx_a, rx_a = _pair_xy(c_xy, tau_arc)
                ql_a = _solve("left", lx_a, z_arc, prev_l)
                qr_a = _solve("right", rx_a, z_arc, prev_r)
                ql_arc_seq.append(ql_a)
                qr_arc_seq.append(qr_a)
                prev_l, prev_r = ql_a, qr_a

            # 4. Controlled tensioned descent onto opposing far edge (relax gently back to 1.00).
            l_mid_desc_xy, r_mid_desc_xy = _pair_xy(mid_goal_xy, 0.5 * (1.0 + target_tension))
            ql_pre_place = _solve("left", l_mid_desc_xy, grasp_z + 0.016, prev_l)
            qr_pre_place = _solve("right", r_mid_desc_xy, grasp_z + 0.016, prev_r)

            l_goal_xy, r_goal_xy = _pair_xy(mid_goal_xy, 1.0)
            ql_place = _solve("left", l_goal_xy, grasp_z, ql_pre_place)
            qr_place = _solve("right", r_goal_xy, grasp_z, qr_pre_place)
            ql_ret = _solve("left", l_goal_xy, BIMANUAL_CLOTH_APPROACH_Z_M, ql_place)
            qr_ret = _solve("right", r_goal_xy, BIMANUAL_CLOTH_APPROACH_Z_M, qr_place)

            if max_ik_err_mm > 3.0:
                raise RuntimeError(
                    f"Bimanual cloth fold IK residual exceeded 3.0 mm: {max_ik_err_mm:.3f} mm"
                )

            chunks: list[np.ndarray] = []
            phase_events: dict[str, int] = {}

            def _append(seg: np.ndarray) -> None:
                chunks.append(seg[1:] if chunks else seg)

            def _tick_count() -> int:
                return sum(len(c) for c in chunks)

            _append(_synchronize_dual_arm_dwell(q_home_l, q_home_r, g_home_l, g_home_r, 4))

            # Collision-checked unfold from folded home to open via pose.
            pl_unfold, gl_unfold = _decimate_dense_path(
                *plan_connecting_segment(q_home_l, g_home_l, q_via_l, GRIPPER_OPEN_RAD, "left", seed=seed)
            )
            pr_unfold, gr_unfold = _decimate_dense_path(
                *plan_connecting_segment(q_home_r, g_home_r, q_via_r, GRIPPER_OPEN_RAD, "right", seed=seed + 1)
            )
            _append(
                _synchronize_dual_arm_polylines(
                    pl_unfold, gl_unfold, pr_unfold, gr_unfold, arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap
                )
            )
            _append(
                _synchronize_dual_arm_step(
                    q_via_l, ql_pre, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, q_via_r, qr_pre,
                    arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap,
                )
            )
            phase_events["pre_pinch_hover"] = _tick_count() - 1
            _append(
                _synchronize_dual_arm_step(
                    ql_pre, ql_pinch, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, qr_pre, qr_pinch,
                    arm_rate=min(0.020, arm_rate_cap), jaw_rate=jaw_rate_cap,
                )
            )
            phase_events["dual_pinch_contact"] = _tick_count() - 1
            _append(
                _synchronize_dual_arm_step(
                    ql_pinch, ql_pinch, GRIPPER_OPEN_RAD, BIMANUAL_CLOTH_PINCH_JAW_RAD, qr_pinch, qr_pinch,
                    arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap),
                )
            )
            _append(
                _synchronize_dual_arm_dwell(
                    ql_pinch, qr_pinch, BIMANUAL_CLOTH_PINCH_JAW_RAD, BIMANUAL_CLOTH_PINCH_JAW_RAD, 6
                )
            )
            phase_events["dual_pinch_locked"] = _tick_count() - 1

            # Tensioned lift sequence.
            prev_l, prev_r = ql_pinch, qr_pinch
            for ql_k, qr_k in zip(ql_lift_seq, qr_lift_seq, strict=True):
                _append(
                    _synchronize_dual_arm_step(
                        prev_l, ql_k, BIMANUAL_CLOTH_PINCH_JAW_RAD, BIMANUAL_CLOTH_PINCH_JAW_RAD,
                        prev_r, qr_k, arm_rate=min(0.018, arm_rate_cap), jaw_rate=jaw_rate_cap,
                    )
                )
                prev_l, prev_r = ql_k, qr_k
            phase_events["tensioned_lift_complete"] = _tick_count() - 1

            # Coupled circular fold arc.
            mid_arc_idx = len(ql_arc_seq) // 2
            for idx_a, (ql_a, qr_a) in enumerate(zip(ql_arc_seq, qr_arc_seq, strict=True)):
                _append(
                    _synchronize_dual_arm_step(
                        prev_l, ql_a, BIMANUAL_CLOTH_PINCH_JAW_RAD, BIMANUAL_CLOTH_PINCH_JAW_RAD,
                        prev_r, qr_a, arm_rate=min(0.019, arm_rate_cap), jaw_rate=jaw_rate_cap,
                    )
                )
                prev_l, prev_r = ql_a, qr_a
                if idx_a == mid_arc_idx:
                    phase_events["fold_arc_apex"] = _tick_count() - 1

            # Controlled placement onto opposing far edge.
            _append(
                _synchronize_dual_arm_step(
                    prev_l, ql_pre_place, BIMANUAL_CLOTH_PINCH_JAW_RAD, BIMANUAL_CLOTH_PINCH_JAW_RAD,
                    prev_r, qr_pre_place, arm_rate=min(0.018, arm_rate_cap), jaw_rate=jaw_rate_cap,
                )
            )
            _append(
                _synchronize_dual_arm_step(
                    ql_pre_place, ql_place, BIMANUAL_CLOTH_PINCH_JAW_RAD, BIMANUAL_CLOTH_PINCH_JAW_RAD,
                    qr_pre_place, qr_place, arm_rate=min(0.016, arm_rate_cap), jaw_rate=jaw_rate_cap,
                )
            )
            phase_events["fold_placed"] = _tick_count() - 1

            # Synchronized jaw release + settle dwell.
            _append(
                _synchronize_dual_arm_step(
                    ql_place, ql_place, BIMANUAL_CLOTH_PINCH_JAW_RAD, GRIPPER_OPEN_RAD, qr_place, qr_place,
                    arm_rate=arm_rate_cap, jaw_rate=min(0.028, jaw_rate_cap),
                )
            )
            _append(_synchronize_dual_arm_dwell(ql_place, qr_place, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, 8))
            phase_events["dual_released"] = _tick_count() - 1

            # Vertical retreat + return to folded home.
            _append(
                _synchronize_dual_arm_step(
                    ql_place, ql_ret, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, qr_place, qr_ret,
                    arm_rate=min(0.022, arm_rate_cap), jaw_rate=jaw_rate_cap,
                )
            )
            _append(
                _synchronize_dual_arm_step(
                    ql_ret, q_via_l, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, qr_ret, q_via_r,
                    arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap,
                )
            )
            _append(
                _synchronize_dual_arm_step(
                    q_via_l, q_home_l, GRIPPER_OPEN_RAD, g_return, q_via_r, q_home_r,
                    arm_rate=arm_rate_cap, jaw_rate=jaw_rate_cap,
                )
            )
            _append(_synchronize_dual_arm_dwell(q_home_l, q_home_r, g_return, g_return, 8))
            phase_events["retreat_home_settled"] = _tick_count() - 1

            traj = np.concatenate(chunks, axis=0).astype(np.float32)

            # Full calibrated clearance audit across every 20 Hz tick.
            min_grip_mm = float("inf")
            min_cam_mm = float("inf")
            min_inter_mm = float("inf")
            for k in range(len(traj)):
                fk_l = forward_kinematics(traj[k, :5], "left")
                fk_r = forward_kinematics(traj[k, 6:11], "right")
                gl, gr = float(traj[k, 5]), float(traj[k, 11])
                min_grip_mm = min(
                    min_grip_mm,
                    gripper_table_clearance(fk_l, gl) * 1000.0,
                    gripper_table_clearance(fk_r, gr) * 1000.0,
                )
                min_cam_mm = min(
                    min_cam_mm,
                    camera_table_clearance(fk_l) * 1000.0,
                    camera_table_clearance(fk_r) * 1000.0,
                )
                min_inter_mm = min(
                    min_inter_mm,
                    inter_arm_clearance(
                        fk_l,
                        fk_r,
                        left_carrying=False,
                        right_carrying=False,
                        left_gripper_q=gl,
                        right_gripper_q=gr,
                    )
                    * 1000.0,
                )

        tension_report = compute_active_tension_telemetry(
            traj,
            rest_span_m=rest_span_m,
            active_start_tick=phase_events["dual_pinch_contact"],
            active_end_tick=phase_events["fold_placed"],
            max_slack_ratio=max_slack,
            max_stretch_ratio=max_stretch,
            arm_layout_preset=embodiment.arm_layout_preset,
        )
        tension_arrays = tension_report.pop("arrays")

        bounds = validate_raw_recovery_action_bounds(traj)
        diffs = np.abs(np.diff(traj, axis=0)) if len(traj) > 1 else np.zeros((1, 12), dtype=np.float32)
        max_arm_step = float(np.max(diffs[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]]))
        max_jaw_step = float(np.max(diffs[:, [5, 11]]))
        within_horizon = 0 < len(traj) <= int(task.max_plan_steps)

        cpu_ok = bool(
            bounds["valid"]
            and within_horizon
            and max_arm_step <= float(embodiment.arm_step_delta_max_rad) + 1e-6
            and max_jaw_step <= float(embodiment.jaw_step_delta_max_rad) + 1e-6
            and min_grip_mm >= BIMANUAL_CLOTH_CLEARANCE_TOL_MM["gripper_table"]
            and min_cam_mm >= BIMANUAL_CLOTH_CLEARANCE_TOL_MM["camera_table"]
            and min_inter_mm >= BIMANUAL_CLOTH_CLEARANCE_TOL_MM["inter_arm"]
            and tension_report["all_tension_bounds_satisfied"]
            and tension_report["min_span_ge_100mm"]
        )

        pinch_hold = build_pinch_feasibility_hold(
            jaw_pinch_rad=BIMANUAL_CLOTH_PINCH_JAW_RAD,
            particle_radius_m=0.002,
            shape_margin_m=0.0,
            approach_pitch_deg=90.0,
        )
        solver_hold = build_deformable_solver_hold()

        template_digest = task.scene_spec.spec_digest()
        emb_digest = embodiment.spec_digest()
        scene_params: dict[str, Any] = {
            "plan_execution_mode": "cpu_hover_surrogate_kinematic_preview",
            "physical_certification": False,
            "cloth_spec": {
                "center_x_m": round(cloth_spec.center_x_m, 5),
                "center_y_m": round(cloth_spec.center_y_m, 5),
                "width_x_m": round(cloth_spec.width_x_m, 5),
                "depth_y_m": round(cloth_spec.depth_y_m, 5),
                "yaw_deg": round(math.degrees(cloth_spec.yaw_rad), 3),
                "pinch_edge_inset_m": round(cloth_spec.pinch_edge_inset_m, 5),
                "fold_thickness_inset_m": round(cloth_spec.fold_thickness_inset_m, 5),
                "rest_pinch_span_m": round(rest_span_m, 5),
                "mesh_cols_rows": [mesh_template.num_cols, mesh_template.num_rows],
            },
            "pinch_anchors_xy_usd": {
                "left_start": [round(float(v), 5) for v in anchors["left_start"]],
                "right_start": [round(float(v), 5) for v in anchors["right_start"]],
                "left_goal": [round(float(v), 5) for v in anchors["left_goal"]],
                "right_goal": [round(float(v), 5) for v in anchors["right_goal"]],
            },
            "arm_layout_preset": embodiment.arm_layout_preset,
            "home_pose_preset": embodiment.home_pose_preset,
            "grasp_hover_surrogate_z_m": grasp_z,
            "lift_z_m": lift_z,
            "fold_apex_z_m": round(apex_z, 5),
            "target_tension_ratio": round(target_tension, 5),
            "max_ik_err_mm": round(max_ik_err_mm, 3),
            "tension_control_summary": tension_report,
            "pinch_feasibility_hold": pinch_hold,
            "deformable_solver_hold": solver_hold,
            "ownership_and_license": dict(BIMANUAL_CLOTH_OWNERSHIP_METADATA),
        }
        eff_digest = compute_effective_scene_digest(
            template_digest,
            embodiment_digest=emb_digest,
            seed=seed,
            category=eff_cat,
            scene_params=scene_params,
            applied_overrides=overrides,
        )

        corners_env_12d = np.concatenate(
            [
                corners["near_left"],
                [0.002],
                corners["near_right"],
                [0.002],
                corners["far_left"],
                [0.002],
                corners["far_right"],
                [0.002],
            ]
        ).astype(np.float32)

        return ExpertPlanArtifact(
            task_id=task.task_id,
            generator_id=self.generator_id,
            category=eff_cat,
            seed=seed,
            scene_digest=eff_digest,
            template_scene_digest=template_digest,
            embodiment_digest=emb_digest,
            applied_overrides=overrides,
            joint_targets_12d=traj,
            control_hz=int(embodiment.control_hz),
            max_plan_steps=int(task.max_plan_steps),
            eligible=cpu_ok,
            stage1_handoff_supported=False,
            phase_events=phase_events,
            scene_params=scene_params,
            clearance_report={
                "min_gripper_table_clearance_mm": round(min_grip_mm, 3),
                "min_camera_table_clearance_mm": round(min_cam_mm, 3),
                "min_inter_arm_clearance_mm": round(min_inter_mm, 3),
                "bounds_valid": bool(bounds["valid"]),
                "within_max_plan_steps": within_horizon,
                "max_arm_step_rad": round(max_arm_step, 6),
                "max_jaw_step_rad": round(max_jaw_step, 6),
                "min_active_pinch_span_m": tension_report["min_pinch_span_m"],
                "max_active_pinch_span_m": tension_report["max_pinch_span_m"],
                "min_tension_ratio": tension_report["min_tension_ratio"],
                "max_tension_ratio": tension_report["max_tension_ratio"],
                "min_slack_margin": tension_report["min_slack_margin"],
                "min_stretch_margin": tension_report["min_stretch_margin"],
                "tension_bounds_satisfied": tension_report["all_tension_bounds_satisfied"],
            },
            cpu_gates_passed=cpu_ok,
            qualification_status="unqualified",
            certification_status="cpu_hover_surrogate_kinematic_preview_not_physically_certified",
            warnings=(
                "UNQUALIFIED bimanual_cloth_fold_v1: CPU hover-surrogate kinematic preview ONLY (28 mm TCP hover); NOT physically certified.",
                "pinch_feasibility_hold: pinch_physically_possible=False on current calibrated SO-101 USD jaws (18.75 mm native / 21.66 mm Newton-ready gap at 0.06 rad vs 4.0 mm bilateral contact thickness).",
                "deformable_solver_hold: Isaac Lab 3.1 CouplerSolver parity unresolved (contact_sensors=False, VBDSolverCfg lacks Newton 1.9 DAT/self-contact-gap).",
            ),
            extra_arrays={
                "observation.environment_state_t0": corners_env_12d,
                **tension_arrays,
            },
        )


__all__ = [
    "ALLOWED_BIMANUAL_CLOTH_OVERRIDES",
    "BIMANUAL_CLOTH_CLEARANCE_TOL_MM",
    "BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M",
    "BIMANUAL_CLOTH_DEFAULT_DEPTH_Y_M",
    "BIMANUAL_CLOTH_DEFAULT_MAX_SLACK",
    "BIMANUAL_CLOTH_DEFAULT_MAX_STRETCH",
    "BIMANUAL_CLOTH_DEFAULT_PINCH_INSET_M",
    "BIMANUAL_CLOTH_DEFAULT_TARGET_TENSION_RATIO",
    "BIMANUAL_CLOTH_DEFAULT_WIDTH_X_M",
    "BIMANUAL_CLOTH_GENERATOR_ID",
    "BIMANUAL_CLOTH_HOVER_SURROGATE_Z_M",
    "BIMANUAL_CLOTH_MAX_PLAN_STEPS",
    "BIMANUAL_CLOTH_MIN_PINCH_SPAN_M",
    "BIMANUAL_CLOTH_OWNERSHIP_METADATA",
    "BIMANUAL_CLOTH_PINCH_JAW_RAD",
    "BIMANUAL_CLOTH_PRIM_NAME",
    "BIMANUAL_CLOTH_QUALIFICATION",
    "BIMANUAL_CLOTH_TASK_ID",
    "SO101_VERIFIED_JAW_GAP_TABLE_MM",
    "BimanualTensionedClothFoldGenerator",
    "ClothMeshTemplate",
    "RectangularClothSpec",
    "build_bimanual_cloth_fold_task_spec",
    "build_deformable_solver_hold",
    "build_pinch_feasibility_hold",
    "build_rectangular_cloth_mesh",
    "compute_active_tension_telemetry",
    "validate_bimanual_cloth_overrides",
]
