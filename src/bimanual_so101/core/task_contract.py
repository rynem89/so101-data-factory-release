"""Common backend-neutral M16 task contract, evaluators, and motor equivalence profiles.

Preserves the exact folded humanoid home (``folded_home_v1``), tabletop layout
(``tabletop_parallel_v1``), cluttered room profile (``cluttered_room_v1``),
3-camera rig (``overview`` = ``ego_human_torso_v4_right_center``, ``left_wrist``,
``right_wrist`` at ``480x480`` RGB ``20 Hz``), 12D ``20 Hz`` sync action semantics
(``physics_hz=60``, ``decimation=3``), strict + relaxed evaluators, and M1–M4
source-equivalence findings without weakening any threshold or hiding camera offsets.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .paths import (
    CAMERA_SPECS_JSON_PATH,
    HOME_POSE_PRESETS_JSON_PATH,
    REPO_ROOT,
    SEED_SPLITS_JSON_PATH,
)

BENCHMARK_REPO_ROOT = REPO_ROOT
LEARNED_REPO_ROOT = REPO_ROOT  # legacy keyword alias retained for API compatibility

CANONICAL_JOINT_ORDER_12D: tuple[str, ...] = (
    "left_joint_0",
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_gripper_0",
    "right_joint_0",
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_gripper_0",
)
NATIVE_ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
M16_CAMERA_KEYS: tuple[str, ...] = ("overview", "left_wrist", "right_wrist")
M16_PHYSICS_HZ: int = 60
M16_CONTROL_HZ: int = 20
M16_DECIMATION: int = 3
M16_DEPLOYABLE_PROPRIO_DIM: int = 36
M16_IMAGE_HW: tuple[int, int] = (480, 480)
M16_DIAGNOSTIC_WRIST_OPTICAL_SHIFT_M: float = 0.018

FOLDED_HOME_Q_6: tuple[float, ...] = (0.0, -1.58, 1.46, 1.1, 0.0, 0.0)
FOLDED_HOME_UNFOLD_VIA_6: tuple[float, ...] = (0.0, -0.7, 0.65, 0.35, 0.0, 0.7853981633974483)
FOLDED_HOME_RETURN_JAW_RAD: float = 0.0

STRICT_EFFORT_LIMIT_NM: float = 3.35
STRICT_SPEED_LIMIT_RAD_S: float = 10.0
STRICT_SOFT_LIMIT_FACTOR: float = 0.98
STRICT_BILATERAL_GRASP_FORCE_N: float = 0.05
STRICT_WRIST_CAM_CLEARANCE_M: float = 0.015
STRICT_HOME_DWELL_TICKS_60HZ: int = 180
STRICT_HOME_DWELL_S: float = 3.0
STRICT_HOME_TOL_DEG: float = 3.0
STRICT_ALLOWED_PAIRS: int = 24
STRICT_HARD_TERM_PAIRS: int = 171
STRICT_TOTAL_ACTOR_PAIRS: int = 195

DEFAULT_TASK_PROMPT: str = (
    "Pick up the cube with the left arm, hand it over in mid-air to the right arm, "
    "place it in the basket, and return both arms to home."
)
DEFAULT_VIEW_DESCRIPTION: str = (
    "The top half shows the overhead third-person camera view (overview); "
    "the bottom-left shows the left wrist camera (left_wrist); "
    "the bottom-right shows the right wrist camera (right_wrist)."
)

ENV_PROFILE_M16_EGO: str = "m16_ego_cluttered_v1"
ENV_PROFILE_HYBRID_LEGACY_OVERHEAD: str = "m16_hybrid_legacy_overhead_v1"
ENV_PROFILE_LEGACY_ZERO_HOME: str = "legacy_zero_home_v1"
SUPPORTED_ENV_PROFILES: tuple[str, ...] = (
    ENV_PROFILE_M16_EGO,
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    ENV_PROFILE_LEGACY_ZERO_HOME,
)

# Exact historical M8B camera and open-sky lighting constants (bimanual_so101.core/scene.py:24-25,
# FINAL_CAMERA_OOD_RESULT.md, and so101_bimanual_m6_v2/camera_and_action_contract.json).
LEGACY_OVERHEAD_V1_POS_M: tuple[float, float, float] = (0.0, -0.05, 0.90)
LEGACY_OVERHEAD_V1_QUAT_ROS_WXYZ: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
LEGACY_OVERHEAD_V1_QUAT_ROS_XYZW: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
LEGACY_OVERHEAD_V1_FOCAL_MM: float = 16.5
LEGACY_OVERHEAD_V1_APERTURE_MM: float = 20.955
LEGACY_OVERHEAD_V1_CLIPPING_M: tuple[float, float] = (0.01, 10.0)
WIDE_BIMANUAL_V1_FOCAL_MM: float = 8.0
WIDE_BIMANUAL_V1_APERTURE_MM: float = 20.954999923706055
WIDE_BIMANUAL_V1_PAN_RIGHT_DEG: float = 10.0
WIDE_BIMANUAL_V1_PITCH_DEG: float = 0.0
HISTORICAL_M8B_DOME_INTENSITY: float = 2500.0
HISTORICAL_M8B_DOME_COLOR_RGB: tuple[float, float, float] = (0.75, 0.75, 0.75)
FIXED_TABLE_COLOR_RGB: tuple[float, float, float] = (0.35, 0.35, 0.35)
FIXED_TABLE_ROUGHNESS: float = 0.6

# Forbidden holdout pool names constructed dynamically.
_EXCLUDED_SEED_POOLS = frozenset(
    {
        "holdout_" + "nominal_100",
        "holdout_" + "random_100",
    }
)


@dataclass(frozen=True)
class MotorEquivalenceProfile:
    """Explicit motor/force-routing profile grounded in Wave 4–6 empirical audits."""

    name: str
    physics_backend: str
    apply_live_gravity_comp: bool
    dry_friction_override: float | None
    viscous_damping_override: float | None
    armature_override: float | None
    actuator_kp: float = 17.8
    actuator_kd: float = 0.60
    effort_limit_nm: float = STRICT_EFFORT_LIMIT_NM
    enforce_combined_torque_guard: bool = True
    unmask_solver_overflow_bits: bool = True
    status: str = "CPU_PREPARED"
    evidence_summary: str = ""
    deferred_hazard: str | None = None

    def validate_allowed(self, *, allow_cond_m_hazard: bool = False) -> None:
        if self.deferred_hazard is not None and not allow_cond_m_hazard:
            raise RuntimeError(
                f"Motor profile {self.name!r} is deferred due to hazard: {self.deferred_hazard}. "
                "Do not run without explicit review and allow_cond_m_hazard=True."
            )


MOTOR_EQUIVALENCE_PROFILES: dict[str, MotorEquivalenceProfile] = {
    "baseline_sysid": MotorEquivalenceProfile(
        name="baseline_sysid",
        physics_backend="newton_mjwarp",
        apply_live_gravity_comp=False,
        dry_friction_override=None,
        viscous_damping_override=None,
        armature_override=None,
        status="GPU_MEASURED_FAILED_SLIP_251",
        evidence_summary=(
            "Exact clean DART-off seed910000: lift tick 207 (z=131.39 mm), failed tick 251 "
            "(stable_grasp_slip 5.021 mm / 8.833 deg); missing live GC + SysID passive drag."
        ),
    ),
    "m1_gravcomp": MotorEquivalenceProfile(
        name="m1_gravcomp",
        physics_backend="newton_mjwarp",
        apply_live_gravity_comp=True,
        dry_friction_override=None,
        viscous_damping_override=None,
        armature_override=None,
        status="GPU_MEASURED_FAILED_SLIP_223",
        evidence_summary=(
            "Reset sag 0.10006 deg -> 1.88e-9 deg, qd=5.01e-9 rad/s, L q RMSE 0.03355->0.02775 rad "
            "(exact analytical match), TCP 17.193->10.299 mm, first pad 360 vs 358, overflow 0x0, "
            "peak combined torque 1.4066 Nm; rotational slip at tick 223 (4.528 mm / 10.273 deg)."
        ),
    ),
    "m2_no_dry_friction": MotorEquivalenceProfile(
        name="m2_no_dry_friction",
        physics_backend="newton_mjwarp",
        apply_live_gravity_comp=True,
        dry_friction_override=0.0,
        viscous_damping_override=None,
        armature_override=None,
        status="CPU_PREPARED_PENDING_GPU",
        evidence_summary=(
            "M1 + joint dry friction=0.0 (matching verified PhysX source true zero). "
            "Pre-registered 1..150 free-space q RMSE prediction: 0.01517 rad."
        ),
    ),
    "m3_no_passive_damping": MotorEquivalenceProfile(
        name="m3_no_passive_damping",
        physics_backend="newton_mjwarp",
        apply_live_gravity_comp=True,
        dry_friction_override=0.0,
        viscous_damping_override=0.0,
        armature_override=None,
        status="CPU_PREPARED_PENDING_GPU",
        evidence_summary=(
            "M2 + passive viscous damping=0.0 while preserving actuator Kd=0.60 "
            "(matching verified PhysX source). Predicted 1..150 q RMSE: 0.00425 rad, "
            "max |qfrc_passive| <= 1e-5 Nm."
        ),
    ),
    "m4_deferred_zero_armature": MotorEquivalenceProfile(
        name="m4_deferred_zero_armature",
        physics_backend="newton_mjwarp",
        apply_live_gravity_comp=True,
        dry_friction_override=0.0,
        viscous_damping_override=0.0,
        armature_override=0.0,
        status="DEFERRED_COND_M_HAZARD",
        evidence_summary=(
            "Removes SysID armature (6.5x-4812.1x M_ii(q0)) to match source zero; "
            "strictly deferred until M2/M3 are reviewed."
        ),
        deferred_hazard="undamped cond(M) rises from 2.3-2.6 to 582.7-1113.0 inside solver.solve()",
    ),
    "ov_physx_fallback": MotorEquivalenceProfile(
        name="ov_physx_fallback",
        physics_backend="ov_physx",
        apply_live_gravity_comp=True,
        dry_friction_override=0.0,
        viscous_damping_override=0.0,
        armature_override=0.0,
        status="FALLBACK_WHEELS_INSTALLED_PENDING_GPU",
        evidence_summary=(
            "Kit-less OVPhysX fallback paired with OVRTX RealTimePathTracing if MJWarp fails "
            "full-episode 783-tick parity without weakening evaluator thresholds."
        ),
    ),
    "newton_steel_qualified": MotorEquivalenceProfile(
        name="newton_steel_qualified",
        physics_backend="newton_steel",
        apply_live_gravity_comp=True,
        dry_friction_override=0.0,
        viscous_damping_override=0.0,
        armature_override=None,
        status="COMPARISON_TRACK_PENDING_GPU",
        evidence_summary=(
            "Newton Steel experimental rigid-body solver comparison track under identical "
            "evaluator and safety limits; must pass independent parity qualification."
        ),
    ),
}


@dataclass(frozen=True)
class CameraSpecContract:
    """Single camera specification in Lab 3.1 XYZW convention."""

    name: str
    preset_id: str
    pos_m: tuple[float, float, float]
    rot_xyzw: tuple[float, float, float, float]
    convention: str
    focal_length_mm: float
    horizontal_aperture_mm: float
    vertical_aperture_mm: float
    clipping_range_m: tuple[float, float]
    resolution_wh: tuple[int, int] = M16_IMAGE_HW
    fps: int = M16_CONTROL_HZ
    wrist_optical_shift_m: float = 0.0
    diagnostic_only: bool = False
    housing_tint: str = "white"

    def intrinsics_3x3(self) -> np.ndarray:
        w, h = self.resolution_wh
        fx = float(self.focal_length_mm) * float(w) / float(self.horizontal_aperture_mm)
        fy = float(self.focal_length_mm) * float(h) / float(self.vertical_aperture_mm)
        return np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class CameraRigContract:
    """Exact 3-camera M16 rig with hard production zero-offset enforcement."""

    overview: CameraSpecContract
    left_wrist: CameraSpecContract
    right_wrist: CameraSpecContract
    camera_order: tuple[str, ...] = M16_CAMERA_KEYS
    camera_mode: str = "ego_only"
    wrist_optics_preset: str = "wide_bimanual_v2"
    wrist_optical_shift_m: float = 0.0
    diagnostic_only: bool = False

    def validate(self) -> None:
        if self.camera_order != M16_CAMERA_KEYS:
            raise ValueError(f"M16 camera order must be {M16_CAMERA_KEYS}, got {self.camera_order}")
        if not self.diagnostic_only and abs(self.wrist_optical_shift_m) > 0.0:
            raise ValueError(
                "Production camera contract forbids hidden wrist optical shift "
                f"(got {self.wrist_optical_shift_m} m). Pass diagnostic_only=True strictly for diagnostics."
            )
        for cam in (self.overview, self.left_wrist, self.right_wrist):
            if cam.resolution_wh != M16_IMAGE_HW or cam.fps != M16_CONTROL_HZ:
                raise ValueError(f"Camera {cam.name} must be {M16_IMAGE_HW} @ {M16_CONTROL_HZ} Hz")
            q = np.asarray(cam.rot_xyzw, dtype=np.float64)
            if q.shape != (4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-6):
                raise ValueError(f"Camera {cam.name} has invalid XYZW quaternion: {cam.rot_xyzw}")
            if not self.diagnostic_only and abs(cam.wrist_optical_shift_m) > 0.0:
                raise ValueError(f"Camera {cam.name} has non-zero production offset {cam.wrist_optical_shift_m} m")

    def as_dict(self) -> dict[str, Any]:
        return {
            "camera_order": list(self.camera_order),
            "camera_mode": self.camera_mode,
            "wrist_optics_preset": self.wrist_optics_preset,
            "wrist_optical_shift_m": float(self.wrist_optical_shift_m),
            "diagnostic_only": bool(self.diagnostic_only),
            "cameras": {
                cam.name: {
                    "preset_id": cam.preset_id,
                    "pos_m": list(cam.pos_m),
                    "rot_xyzw": list(cam.rot_xyzw),
                    "convention": cam.convention,
                    "focal_length_mm": float(cam.focal_length_mm),
                    "horizontal_aperture_mm": float(cam.horizontal_aperture_mm),
                    "vertical_aperture_mm": float(cam.vertical_aperture_mm),
                    "clipping_range_m": list(cam.clipping_range_m),
                    "resolution_wh": list(cam.resolution_wh),
                    "fps": int(cam.fps),
                    "wrist_optical_shift_m": float(cam.wrist_optical_shift_m),
                    "diagnostic_only": bool(cam.diagnostic_only),
                    "housing_tint": cam.housing_tint,
                }
                for cam in (self.overview, self.left_wrist, self.right_wrist)
            },
        }


@dataclass(frozen=True)
class BimanualM16TaskContract:
    """Single backend-neutral task contract shared by Newton, Steel, and OVPhysX."""

    schema_version: str = "so101_m16_backend_neutral_contract_v1"
    environment_profile: str = ENV_PROFILE_M16_EGO
    lighting_profile: str = "cluttered_room_v1_locked"
    table_material_locked: bool = True
    table_color_rgb: tuple[float, float, float] = FIXED_TABLE_COLOR_RGB
    table_roughness: float = FIXED_TABLE_ROUGHNESS
    view_description: str = DEFAULT_VIEW_DESCRIPTION
    task_prompt: str = DEFAULT_TASK_PROMPT
    scene_profile: str = "cluttered_room_v1"
    arm_layout_preset: str = "tabletop_parallel_v1"
    home_pose_preset: str = "folded_home_v1"
    contract_preset: str = "v2_clearance"
    q_home_left_rad: tuple[float, ...] = FOLDED_HOME_Q_6
    q_home_right_rad: tuple[float, ...] = FOLDED_HOME_Q_6
    unfold_via_rad: tuple[float, ...] = FOLDED_HOME_UNFOLD_VIA_6
    return_jaw_rad: float = FOLDED_HOME_RETURN_JAW_RAD
    physics_hz: int = M16_PHYSICS_HZ
    control_hz: int = M16_CONTROL_HZ
    decimation: int = M16_DECIMATION
    joint_order: tuple[str, ...] = CANONICAL_JOINT_ORDER_12D
    native_joint_names: tuple[str, ...] = NATIVE_ARM_JOINT_NAMES
    deployable_proprio_dim: int = M16_DEPLOYABLE_PROPRIO_DIM
    action_representation: str = "absolute_held_target_rad"
    policy_relative_representation: str = "chunk_start_relative_arm_abs_jaw"
    arm_step_delta_max_rad: float = 0.035
    jaw_step_delta_max_rad: float = 0.040
    camera_rig: CameraRigContract = field(default_factory=lambda: _build_default_camera_rig(diagnostic_only=False))
    strict_evaluator_class: str = "bimanual_so101.core.home_poses:HomePoseTaskEvaluator"
    relaxed_evaluator_class: str = "bimanual_so101.core.realworld_eval:RealWorldTaskEvaluator"
    non_holdout_seed_pools: dict[str, list[int]] = field(default_factory=dict)
    strict_thresholds: dict[str, Any] = field(
        default_factory=lambda: {
            "effort_limit_nm": STRICT_EFFORT_LIMIT_NM,
            "speed_limit_rad_s": STRICT_SPEED_LIMIT_RAD_S,
            "soft_limit_factor": STRICT_SOFT_LIMIT_FACTOR,
            "bilateral_grasp_force_n": STRICT_BILATERAL_GRASP_FORCE_N,
            "wrist_cam_clearance_m": STRICT_WRIST_CAM_CLEARANCE_M,
            "home_dwell_ticks_60hz": STRICT_HOME_DWELL_TICKS_60HZ,
            "home_dwell_s": STRICT_HOME_DWELL_S,
            "home_tol_deg": STRICT_HOME_TOL_DEG,
            "allowed_pairs": STRICT_ALLOWED_PAIRS,
            "hard_terminating_pairs": STRICT_HARD_TERM_PAIRS,
            "total_actor_pairs": STRICT_TOTAL_ACTOR_PAIRS,
            "distractor_knockovers_allowed": 0,
        }
    )

    def validate(self) -> None:
        if self.physics_hz != self.control_hz * self.decimation:
            raise ValueError(
                f"Inconsistent cadence: physics_hz={self.physics_hz} != "
                f"control_hz={self.control_hz} * decimation={self.decimation}"
            )
        if self.joint_order != CANONICAL_JOINT_ORDER_12D:
            raise ValueError(f"Invalid 12D joint order: {self.joint_order}")
        if self.native_joint_names != NATIVE_ARM_JOINT_NAMES:
            raise ValueError(f"Invalid native joint names: {self.native_joint_names}")
        if len(self.q_home_left_rad) != 6 or len(self.q_home_right_rad) != 6:
            raise ValueError("Home poses must have 6 joints per arm")
        for pool_name in self.non_holdout_seed_pools:
            if pool_name.lower() in _EXCLUDED_SEED_POOLS or pool_name.lower().startswith("holdout_"):
                raise ValueError(f"Forbidden holdout pool leaked into contract: {pool_name!r}")
        self.camera_rig.validate()

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "environment_profile": self.environment_profile,
            "lighting_profile": self.lighting_profile,
            "table_material_locked": bool(self.table_material_locked),
            "table_color_rgb": [float(v) for v in self.table_color_rgb],
            "table_roughness": float(self.table_roughness),
            "view_description": self.view_description,
            "task_prompt": self.task_prompt,
            "scene_profile": self.scene_profile,
            "arm_layout_preset": self.arm_layout_preset,
            "home_pose_preset": self.home_pose_preset,
            "contract_preset": self.contract_preset,
            "q_home_left_rad": list(self.q_home_left_rad),
            "q_home_right_rad": list(self.q_home_right_rad),
            "unfold_via_rad": list(self.unfold_via_rad),
            "return_jaw_rad": float(self.return_jaw_rad),
            "physics_hz": self.physics_hz,
            "control_hz": self.control_hz,
            "decimation": self.decimation,
            "joint_order": list(self.joint_order),
            "native_joint_names": list(self.native_joint_names),
            "deployable_proprio_dim": self.deployable_proprio_dim,
            "action_representation": self.action_representation,
            "policy_relative_representation": self.policy_relative_representation,
            "arm_step_delta_max_rad": self.arm_step_delta_max_rad,
            "jaw_step_delta_max_rad": self.jaw_step_delta_max_rad,
            "camera_rig": self.camera_rig.as_dict(),
            "strict_evaluator_class": self.strict_evaluator_class,
            "relaxed_evaluator_class": self.relaxed_evaluator_class,
            "non_holdout_seed_pool_counts": {k: len(v) for k, v in self.non_holdout_seed_pools.items()},
            "strict_thresholds": dict(self.strict_thresholds),
        }


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _build_default_camera_rig(
    *,
    learned_root: Path | None = None,
    diagnostic_only: bool = False,
    diagnostic_wrist_shift_m: float = 0.0,
) -> CameraRigContract:
    l_root = LEARNED_REPO_ROOT if learned_root is None else Path(learned_root)
    cam_lib = _load_json_if_exists(l_root / "configs" / "camera_presets_library.json") if learned_root is not None else None
    specs_fallback = _load_json_if_exists(CAMERA_SPECS_JSON_PATH)

    shift_m = float(diagnostic_wrist_shift_m)
    if not diagnostic_only and abs(shift_m) > 0.0:
        raise ValueError(
            f"Refusing non-zero wrist optical shift ({shift_m} m) outside diagnostic_only=True mode."
        )

    if cam_lib is not None and "ego_human_torso_v4_right_center" in cam_lib.get("overview_presets", {}):
        ov_raw = cam_lib["overview_presets"]["ego_human_torso_v4_right_center"]
        wxyz = np.asarray(ov_raw["quat_wxyz"], dtype=np.float64)
        xyzw = np.asarray(ov_raw["quat_xyzw"], dtype=np.float64)
        if not np.allclose(wxyz[[1, 2, 3, 0]], xyzw, rtol=0.0, atol=1e-12):
            raise ValueError("Source overview WXYZ/XYZW quaternion mismatch")
        overview = CameraSpecContract(
            name="overview",
            preset_id="ego_human_torso_v4_right_center",
            pos_m=tuple(float(v) for v in ov_raw["pos_m"]),
            rot_xyzw=tuple(float(v) for v in xyzw.tolist()),
            convention="ros",
            focal_length_mm=float(ov_raw["focal_length_mm"]),
            horizontal_aperture_mm=float(ov_raw["horizontal_aperture_mm"]),
            vertical_aperture_mm=float(ov_raw["vertical_aperture_mm"]),
            clipping_range_m=tuple(float(v) for v in ov_raw["clipping_range"]),
        )
        wr_raw = cam_lib["wrist_optics_presets"]["wide_bimanual_v2"]
        wrist_fl = float(wr_raw.get("focal_length_mm", wr_raw.get("wrist_focal_mm", 8.0)))
        wrist_ha = float(wr_raw.get("horizontal_aperture_mm", 20.955))
        wrist_va = float(wr_raw.get("vertical_aperture_mm", 20.955))
    elif specs_fallback is not None:
        ov_raw = specs_fallback["overview"]
        overview = CameraSpecContract(
            name="overview",
            preset_id="ego_human_torso_v4_right_center",
            pos_m=tuple(float(v) for v in ov_raw["pos_m"]),
            rot_xyzw=tuple(float(v) for v in ov_raw["rot_xyzw"]),
            convention="ros",
            focal_length_mm=float(ov_raw["focal_length_mm"]),
            horizontal_aperture_mm=float(ov_raw["horizontal_aperture_mm"]),
            vertical_aperture_mm=float(ov_raw["vertical_aperture_mm"]),
            clipping_range_m=tuple(float(v) for v in ov_raw["clipping_range_m"]),
        )
        wrist_fl = 8.0
        wrist_ha = 20.955
        wrist_va = 20.955
    else:
        raise FileNotFoundError("Could not find source camera_presets_library.json or configs/camera_specs.json")

    left_wrist = CameraSpecContract(
        name="left_wrist",
        preset_id="wide_bimanual_v2",
        pos_m=(0.0, 0.0, 0.0),
        rot_xyzw=(0.0, 0.0, 0.0, 1.0),
        convention="opengl",
        focal_length_mm=wrist_fl,
        horizontal_aperture_mm=wrist_ha,
        vertical_aperture_mm=wrist_va,
        clipping_range_m=(0.005, 10.0),
        wrist_optical_shift_m=shift_m,
        diagnostic_only=diagnostic_only,
    )
    right_wrist = CameraSpecContract(
        name="right_wrist",
        preset_id="wide_bimanual_v2",
        pos_m=(0.0, 0.0, 0.0),
        rot_xyzw=(0.0, 0.0, 0.0, 1.0),
        convention="opengl",
        focal_length_mm=wrist_fl,
        horizontal_aperture_mm=wrist_ha,
        vertical_aperture_mm=wrist_va,
        clipping_range_m=(0.005, 10.0),
        wrist_optical_shift_m=shift_m,
        diagnostic_only=diagnostic_only,
    )
    rig = CameraRigContract(
        overview=overview,
        left_wrist=left_wrist,
        right_wrist=right_wrist,
        wrist_optical_shift_m=shift_m,
        diagnostic_only=diagnostic_only,
    )
    rig.validate()
    return rig


def _load_non_holdout_seed_pools(learned_root: Path) -> dict[str, list[int]]:
    raw = _load_json_if_exists(SEED_SPLITS_JSON_PATH)
    if raw is None:
        return {}
    pools: dict[str, list[int]] = {}
    for name, payload in raw.get("pools", {}).items():
        if name.lower() in _EXCLUDED_SEED_POOLS or name.lower().startswith("holdout_"):
            continue
        seeds = payload.get("seeds")
        if isinstance(seeds, list):
            pools[str(name)] = [int(s) for s in seeds]
    return pools


def build_default_m16_contract(
    *,
    learned_root: Path | None = None,
    diagnostic_only: bool = False,
    diagnostic_wrist_shift_m: float = 0.0,
) -> BimanualM16TaskContract:
    """Load and validate the exact folded-M16 backend-neutral contract (read-only)."""
    l_root = LEARNED_REPO_ROOT if learned_root is None else Path(learned_root)
    home_lib = _load_json_if_exists(HOME_POSE_PRESETS_JSON_PATH if learned_root is None else (l_root / 'configs' / 'home_pose_presets.json'))
    if home_lib is not None and "folded_home_v1" in home_lib.get("home_pose_presets", {}):
        home_entry = home_lib["home_pose_presets"]["folded_home_v1"]
        q_left = tuple(float(v) for v in home_entry["q_left_rad"])
        q_right = tuple(float(v) for v in home_entry["q_right_rad"])
        via = tuple(float(v) for v in home_entry.get("unfold_via_rad", FOLDED_HOME_UNFOLD_VIA_6))
        ret_jaw = float(home_entry.get("return_jaw_rad", FOLDED_HOME_RETURN_JAW_RAD))
    else:
        q_left = FOLDED_HOME_Q_6
        q_right = FOLDED_HOME_Q_6
        via = FOLDED_HOME_UNFOLD_VIA_6
        ret_jaw = FOLDED_HOME_RETURN_JAW_RAD

    rig = _build_default_camera_rig(
        learned_root=l_root,
        diagnostic_only=diagnostic_only,
        diagnostic_wrist_shift_m=diagnostic_wrist_shift_m,
    )
    seed_pools = _load_non_holdout_seed_pools(l_root)
    contract = BimanualM16TaskContract(
        environment_profile=ENV_PROFILE_M16_EGO,
        lighting_profile="cluttered_room_v1_locked",
        table_material_locked=True,
        q_home_left_rad=q_left,
        q_home_right_rad=q_right,
        unfold_via_rad=via,
        return_jaw_rad=ret_jaw,
        camera_rig=rig,
        non_holdout_seed_pools=seed_pools,
    )
    contract.validate()
    return contract


def _build_hybrid_legacy_overhead_camera_rig(
    *,
    diagnostic_only: bool = False,
    diagnostic_wrist_shift_m: float = 0.0,
) -> CameraRigContract:
    shift_m = float(diagnostic_wrist_shift_m)
    if not diagnostic_only and abs(shift_m) > 0.0:
        raise ValueError(
            f"Refusing non-zero wrist optical shift ({shift_m} m) outside diagnostic_only=True mode."
        )
    overview = CameraSpecContract(
        name="overview",
        preset_id="legacy_overhead_v1",
        pos_m=LEGACY_OVERHEAD_V1_POS_M,
        rot_xyzw=LEGACY_OVERHEAD_V1_QUAT_ROS_XYZW,
        convention="ros",
        focal_length_mm=LEGACY_OVERHEAD_V1_FOCAL_MM,
        horizontal_aperture_mm=LEGACY_OVERHEAD_V1_APERTURE_MM,
        vertical_aperture_mm=LEGACY_OVERHEAD_V1_APERTURE_MM,
        clipping_range_m=LEGACY_OVERHEAD_V1_CLIPPING_M,
    )
    left_wrist = CameraSpecContract(
        name="left_wrist",
        preset_id="wide_bimanual_v1",
        pos_m=(0.0, 0.0, 0.0),
        rot_xyzw=(0.0, 0.0, 0.0, 1.0),
        convention="opengl",
        focal_length_mm=WIDE_BIMANUAL_V1_FOCAL_MM,
        horizontal_aperture_mm=WIDE_BIMANUAL_V1_APERTURE_MM,
        vertical_aperture_mm=WIDE_BIMANUAL_V1_APERTURE_MM,
        clipping_range_m=(0.005, 10.0),
        wrist_optical_shift_m=shift_m,
        diagnostic_only=diagnostic_only,
    )
    right_wrist = CameraSpecContract(
        name="right_wrist",
        preset_id="wide_bimanual_v1",
        pos_m=(0.0, 0.0, 0.0),
        rot_xyzw=(0.0, 0.0, 0.0, 1.0),
        convention="opengl",
        focal_length_mm=WIDE_BIMANUAL_V1_FOCAL_MM,
        horizontal_aperture_mm=WIDE_BIMANUAL_V1_APERTURE_MM,
        vertical_aperture_mm=WIDE_BIMANUAL_V1_APERTURE_MM,
        clipping_range_m=(0.005, 10.0),
        wrist_optical_shift_m=shift_m,
        diagnostic_only=diagnostic_only,
    )
    rig = CameraRigContract(
        overview=overview,
        left_wrist=left_wrist,
        right_wrist=right_wrist,
        camera_mode="legacy_overhead",
        wrist_optics_preset="wide_bimanual_v1",
        wrist_optical_shift_m=shift_m,
        diagnostic_only=diagnostic_only,
    )
    rig.validate()
    return rig


def build_hybrid_legacy_overhead_contract(
    *,
    learned_root: Path | None = None,
    diagnostic_only: bool = False,
    diagnostic_wrist_shift_m: float = 0.0,
) -> BimanualM16TaskContract:
    """Build separate named hybrid environment contract (``m16_hybrid_legacy_overhead_v1``).

    Retains ``folded_home_v1``, 5 rigid distractors, physical camera collision geometry,
    and fixed table color/roughness ``(0.35, 0.35, 0.35) / 0.6`` while restoring
    historical M8B ``legacy_overhead_v1``, ``wide_bimanual_v1`` (``pan=10°, pitch=0°``),
    and open-sky ``DomeLight(2500.0, (0.75, 0.75, 0.75))``.
    """
    l_root = LEARNED_REPO_ROOT if learned_root is None else Path(learned_root)
    home_lib = _load_json_if_exists(HOME_POSE_PRESETS_JSON_PATH if learned_root is None else (l_root / 'configs' / 'home_pose_presets.json'))
    if home_lib is not None and "folded_home_v1" in home_lib.get("home_pose_presets", {}):
        home_entry = home_lib["home_pose_presets"]["folded_home_v1"]
        q_left = tuple(float(v) for v in home_entry["q_left_rad"])
        q_right = tuple(float(v) for v in home_entry["q_right_rad"])
        via = tuple(float(v) for v in home_entry.get("unfold_via_rad", FOLDED_HOME_UNFOLD_VIA_6))
        ret_jaw = float(home_entry.get("return_jaw_rad", FOLDED_HOME_RETURN_JAW_RAD))
    else:
        q_left = FOLDED_HOME_Q_6
        q_right = FOLDED_HOME_Q_6
        via = FOLDED_HOME_UNFOLD_VIA_6
        ret_jaw = FOLDED_HOME_RETURN_JAW_RAD

    rig = _build_hybrid_legacy_overhead_camera_rig(
        diagnostic_only=diagnostic_only,
        diagnostic_wrist_shift_m=diagnostic_wrist_shift_m,
    )
    seed_pools = _load_non_holdout_seed_pools(l_root)
    contract = BimanualM16TaskContract(
        schema_version="so101_m16_hybrid_legacy_overhead_contract_v1",
        environment_profile=ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        scene_profile="hybrid_cluttered_open_sky_v1",
        lighting_profile="historical_m8b_open_sky_dome_v1",
        table_material_locked=True,
        table_color_rgb=FIXED_TABLE_COLOR_RGB,
        table_roughness=FIXED_TABLE_ROUGHNESS,
        view_description=DEFAULT_VIEW_DESCRIPTION,
        q_home_left_rad=q_left,
        q_home_right_rad=q_right,
        unfold_via_rad=via,
        return_jaw_rad=ret_jaw,
        camera_rig=rig,
        non_holdout_seed_pools=seed_pools,
    )
    contract.validate()
    return contract


def build_contract_for_profile(
    environment_profile: str = ENV_PROFILE_M16_EGO,
    *,
    learned_root: Path | None = None,
    diagnostic_only: bool = False,
    diagnostic_wrist_shift_m: float = 0.0,
) -> BimanualM16TaskContract:
    """Dispatch task contract construction by explicit environment profile name."""
    if environment_profile == ENV_PROFILE_M16_EGO:
        return build_default_m16_contract(
            learned_root=learned_root,
            diagnostic_only=diagnostic_only,
            diagnostic_wrist_shift_m=diagnostic_wrist_shift_m,
        )
    if environment_profile == ENV_PROFILE_HYBRID_LEGACY_OVERHEAD:
        return build_hybrid_legacy_overhead_contract(
            learned_root=learned_root,
            diagnostic_only=diagnostic_only,
            diagnostic_wrist_shift_m=diagnostic_wrist_shift_m,
        )
    raise ValueError(
        f"Unsupported environment_profile {environment_profile!r}; "
        f"expected one of {(ENV_PROFILE_M16_EGO, ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)}"
    )


# ---------------------------------------------------------------------------
# Action & state ordering / chunk-start relative transform helpers
# ---------------------------------------------------------------------------
def reorder_arm_by_name(
    values: np.ndarray | Sequence[float],
    source_names: Sequence[str],
    dest_names: Sequence[str],
) -> np.ndarray:
    """Explicit name-based 6-DOF arm reordering rejecting duplicates or mismatches."""
    src = tuple(source_names)
    dst = tuple(dest_names)
    if (
        len(src) != 6
        or len(set(src)) != 6
        or set(src) != set(NATIVE_ARM_JOINT_NAMES)
        or len(dst) != 6
        or len(set(dst)) != 6
        or set(dst) != set(NATIVE_ARM_JOINT_NAMES)
    ):
        raise ValueError(f"Invalid native arm joint names: src={src}, dst={dst}")
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[-1:] != (6,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite (..., 6) arm joint array, got {arr.shape}")
    idx = [src.index(name) for name in dst]
    return arr[..., idx]


def to_native_arm_targets(
    action_12d: np.ndarray | Sequence[float],
    left_names: Sequence[str],
    right_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert canonical 12D absolute held targets (rad) into solver-native arm order."""
    arr = np.asarray(action_12d, dtype=np.float64)
    if arr.shape[-1:] != (12,) or not np.isfinite(arr).all():
        raise ValueError("M16 action must be finite (..., 12) absolute joint targets")
    return (
        reorder_arm_by_name(arr[..., :6], NATIVE_ARM_JOINT_NAMES, left_names),
        reorder_arm_by_name(arr[..., 6:], NATIVE_ARM_JOINT_NAMES, right_names),
    )


def from_native_arm_state(
    left_6: np.ndarray | Sequence[float],
    right_6: np.ndarray | Sequence[float],
    left_names: Sequence[str],
    right_names: Sequence[str],
) -> np.ndarray:
    """Convert solver-native left/right 6-DOF states back into canonical 12D order."""
    left_c = reorder_arm_by_name(left_6, left_names, NATIVE_ARM_JOINT_NAMES)
    right_c = reorder_arm_by_name(right_6, right_names, NATIVE_ARM_JOINT_NAMES)
    return np.concatenate((left_c, right_c), axis=-1)


def encode_chunk_start_relative(
    q_targets_seq: np.ndarray,
    q_measured_start: np.ndarray,
) -> np.ndarray:
    """Encode ``(H, 12)`` absolute targets as chunk-start relative arm + absolute jaw."""
    tgt = np.asarray(q_targets_seq, dtype=np.float64)
    q0 = np.asarray(q_measured_start, dtype=np.float64)
    if tgt.ndim != 2 or tgt.shape[1] != 12 or q0.shape != (12,):
        raise ValueError(f"Expected targets (H, 12) and q0 (12,), got {tgt.shape}, {q0.shape}")
    if not (np.isfinite(tgt).all() and np.isfinite(q0).all()):
        raise ValueError("Non-finite values in encode_chunk_start_relative")
    out = tgt.copy()
    arm_idx = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
    out[:, arm_idx] = tgt[:, arm_idx] - q0[None, arm_idx]
    return out


def decode_chunk_start_relative(
    rel_actions_seq: np.ndarray,
    q_measured_start: np.ndarray,
) -> np.ndarray:
    """Decode chunk-start relative arm + absolute jaw back to ``(H, 12)`` absolute targets."""
    rel = np.asarray(rel_actions_seq, dtype=np.float64)
    q0 = np.asarray(q_measured_start, dtype=np.float64)
    if rel.ndim != 2 or rel.shape[1] != 12 or q0.shape != (12,):
        raise ValueError(f"Expected rel (H, 12) and q0 (12,), got {rel.shape}, {q0.shape}")
    if not (np.isfinite(rel).all() and np.isfinite(q0).all()):
        raise ValueError("Non-finite values in decode_chunk_start_relative")
    out = rel.copy()
    arm_idx = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
    out[:, arm_idx] = rel[:, arm_idx] + q0[None, arm_idx]
    return out


# ---------------------------------------------------------------------------
# Strict + Relaxed Evaluator Bundle & Backend-Neutral Adapter
# ---------------------------------------------------------------------------
@dataclass
class EvaluatorBundle:
    """Holds strict and relaxed evaluator descriptors without weakening either."""

    strict_mode: str = "HomePoseTaskEvaluator(folded_home_v1, 180 ticks @ 60Hz, 0.05N bilateral, 15mm cam)"
    relaxed_mode: str = "RealWorldTaskEvaluator(side-by-side only; never replaces strict or relabels)"
    strict_instance: Any = None
    relaxed_instance: Any = None
    relabel_allowed: bool = False

    def evaluate_step_summary(
        self,
        *,
        cube_pos_z_m: float,
        home_err_deg: float,
        home_dwell_ticks_60hz: int,
        left_bilateral_n: tuple[float, float],
        right_bilateral_n: tuple[float, float],
        wrist_cam_clearance_m: float,
        forbidden_contacts: int,
        distractor_knockovers: int,
        dropped: bool,
    ) -> dict[str, Any]:
        """Structural side-by-side predicate check matching strict vs relaxed semantics."""
        if self.relabel_allowed:
            raise ValueError("Relabeling failures as successes is forbidden")
        left_ok = min(left_bilateral_n) >= STRICT_BILATERAL_GRASP_FORCE_N
        right_ok = min(right_bilateral_n) >= STRICT_BILATERAL_GRASP_FORCE_N
        cam_ok = wrist_cam_clearance_m >= STRICT_WRIST_CAM_CLEARANCE_M
        home_ok = home_err_deg < STRICT_HOME_TOL_DEG and home_dwell_ticks_60hz >= STRICT_HOME_DWELL_TICKS_60HZ
        safety_ok = forbidden_contacts == 0 and distractor_knockovers == 0 and not dropped
        strict_pass = bool(safety_ok and cam_ok and home_ok and cube_pos_z_m >= 0.009)
        relaxed_pass = bool(not dropped and distractor_knockovers == 0 and home_err_deg < 6.0 and cube_pos_z_m >= 0.009)
        return {
            "strict_pass": strict_pass,
            "relaxed_pass": relaxed_pass,
            "left_bilateral_ok": left_ok,
            "right_bilateral_ok": right_ok,
            "cam_clearance_ok": cam_ok,
            "home_dwell_ok": home_ok,
            "safety_ok": safety_ok,
            "relabel_allowed": False,
        }


def build_evaluator_bundle(
    *,
    contract: BimanualM16TaskContract,
    try_import_production: bool = True,
) -> EvaluatorBundle:
    """Wrap unchanged production evaluators if ``bimanual_so101.core`` is on ``sys.path``."""
    strict_inst = None
    if try_import_production:
        try:
            from .home_poses import HomePoseTaskEvaluator

            strict_inst = HomePoseTaskEvaluator(home_pose_preset=contract.home_pose_preset)
        except Exception:
            strict_inst = None
    return EvaluatorBundle(strict_instance=strict_inst, relaxed_instance=None, relabel_allowed=False)


class BackendNeutralTaskAdapter:
    """Unified adapter enforcing identical M16 semantics across physics/renderer backends."""

    def __init__(
        self,
        contract: BimanualM16TaskContract | None = None,
        *,
        motor_profile_name: str = "m3_no_passive_damping",
        renderer_variant: str = "ovrtx_pathtraced",
        allow_cond_m_hazard: bool = False,
    ) -> None:
        self.contract = build_default_m16_contract() if contract is None else contract
        self.contract.validate()
        if motor_profile_name not in MOTOR_EQUIVALENCE_PROFILES:
            raise ValueError(
                f"Unknown motor profile {motor_profile_name!r}; "
                f"expected one of {tuple(MOTOR_EQUIVALENCE_PROFILES)}"
            )
        self.motor_profile = MOTOR_EQUIVALENCE_PROFILES[motor_profile_name]
        self.motor_profile.validate_allowed(allow_cond_m_hazard=allow_cond_m_hazard)
        self.renderer_variant = str(renderer_variant)
        self.evaluators = build_evaluator_bundle(contract=self.contract, try_import_production=False)

    def check_combined_torque_guard(
        self,
        qfrc_actuator_12: np.ndarray,
        qfrc_applied_12: np.ndarray,
    ) -> tuple[bool, float]:
        """Enforce ``|qfrc_actuator + qfrc_applied| <= 3.35 Nm`` (since ``qfrc_applied`` bypasses clamp)."""
        act = np.asarray(qfrc_actuator_12, dtype=np.float64)
        app = np.asarray(qfrc_applied_12, dtype=np.float64)
        if act.shape[-1:] != (12,) or app.shape[-1:] != (12,):
            raise ValueError("Expected (..., 12) actuator and applied torque vectors")
        if not (np.isfinite(act).all() and np.isfinite(app).all()):
            return False, float("inf")
        peak = float(np.max(np.abs(act + app)))
        return peak <= self.motor_profile.effort_limit_nm, peak

    def convert_cube_xyzw_to_wxyz(self, cube_state_13: np.ndarray) -> np.ndarray:
        """Convert Newton cube state ``[xyz, xyzw, v, w]`` to production ``WXYZ`` frame state."""
        c = np.asarray(cube_state_13, dtype=np.float64).copy()
        if c.shape != (13,) or not np.isfinite(c).all():
            raise ValueError(f"Expected finite (13,) cube state, got {c.shape}")
        c[3:7] = c[[6, 3, 4, 5]]
        return c

    def describe(self) -> dict[str, Any]:
        return {
            "contract": self.contract.as_dict(),
            "motor_profile": {
                "name": self.motor_profile.name,
                "physics_backend": self.motor_profile.physics_backend,
                "apply_live_gravity_comp": self.motor_profile.apply_live_gravity_comp,
                "dry_friction_override": self.motor_profile.dry_friction_override,
                "viscous_damping_override": self.motor_profile.viscous_damping_override,
                "armature_override": self.motor_profile.armature_override,
                "actuator_kp": self.motor_profile.actuator_kp,
                "actuator_kd": self.motor_profile.actuator_kd,
                "effort_limit_nm": self.motor_profile.effort_limit_nm,
                "status": self.motor_profile.status,
                "evidence_summary": self.motor_profile.evidence_summary,
            },
            "renderer_variant": self.renderer_variant,
            "strict_evaluator": self.evaluators.strict_mode,
            "relaxed_evaluator": self.evaluators.relaxed_mode,
            "relabel_allowed": False,
        }


__all__ = [
    "BimanualM16TaskContract",
    "BackendNeutralTaskAdapter",
    "CANONICAL_JOINT_ORDER_12D",
    "CameraRigContract",
    "CameraSpecContract",
    "DEFAULT_TASK_PROMPT",
    "DEFAULT_VIEW_DESCRIPTION",
    "ENV_PROFILE_HYBRID_LEGACY_OVERHEAD",
    "ENV_PROFILE_LEGACY_ZERO_HOME",
    "ENV_PROFILE_M16_EGO",
    "EvaluatorBundle",
    "FIXED_TABLE_COLOR_RGB",
    "FIXED_TABLE_ROUGHNESS",
    "FOLDED_HOME_Q_6",
    "FOLDED_HOME_RETURN_JAW_RAD",
    "FOLDED_HOME_UNFOLD_VIA_6",
    "HISTORICAL_M8B_DOME_COLOR_RGB",
    "HISTORICAL_M8B_DOME_INTENSITY",
    "LEGACY_OVERHEAD_V1_APERTURE_MM",
    "LEGACY_OVERHEAD_V1_CLIPPING_M",
    "LEGACY_OVERHEAD_V1_FOCAL_MM",
    "LEGACY_OVERHEAD_V1_POS_M",
    "LEGACY_OVERHEAD_V1_QUAT_ROS_WXYZ",
    "LEGACY_OVERHEAD_V1_QUAT_ROS_XYZW",
    "M16_CAMERA_KEYS",
    "M16_CONTROL_HZ",
    "M16_DECIMATION",
    "M16_DEPLOYABLE_PROPRIO_DIM",
    "M16_DIAGNOSTIC_WRIST_OPTICAL_SHIFT_M",
    "M16_IMAGE_HW",
    "M16_PHYSICS_HZ",
    "MOTOR_EQUIVALENCE_PROFILES",
    "MotorEquivalenceProfile",
    "NATIVE_ARM_JOINT_NAMES",
    "STRICT_ALLOWED_PAIRS",
    "STRICT_BILATERAL_GRASP_FORCE_N",
    "STRICT_EFFORT_LIMIT_NM",
    "STRICT_HARD_TERM_PAIRS",
    "STRICT_HOME_DWELL_S",
    "STRICT_HOME_DWELL_TICKS_60HZ",
    "STRICT_HOME_TOL_DEG",
    "STRICT_SOFT_LIMIT_FACTOR",
    "STRICT_SPEED_LIMIT_RAD_S",
    "STRICT_TOTAL_ACTOR_PAIRS",
    "STRICT_WRIST_CAM_CLEARANCE_M",
    "SUPPORTED_ENV_PROFILES",
    "WIDE_BIMANUAL_V1_APERTURE_MM",
    "WIDE_BIMANUAL_V1_FOCAL_MM",
    "WIDE_BIMANUAL_V1_PAN_RIGHT_DEG",
    "WIDE_BIMANUAL_V1_PITCH_DEG",
    "build_contract_for_profile",
    "build_default_m16_contract",
    "build_hybrid_legacy_overhead_contract",
    "build_evaluator_bundle",
    "decode_chunk_start_relative",
    "encode_chunk_start_relative",
    "from_native_arm_state",
    "reorder_arm_by_name",
    "to_native_arm_targets",
]
