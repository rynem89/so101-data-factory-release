"""Composable, backend-neutral contracts for the SO-101 Data Factory.

Defines the explicit refactor boundaries separating:
  - ``EmbodimentSpec``: calibrated robot asset provenance, joint order, units,
    limits, servo contract, and camera mount rules (no proprietary assets bundled).
  - ``SceneSpec`` / ``SceneObjectSpec``: rigid, deformable-surface, or static
    objects, required physics capabilities, and randomization axes.
  - ``RenderConfig``: adjustable camera resolution and renderer backend selection
    with exact pinhole intrinsics scaling and fail-closed qualification gates.
  - ``HardwareProfile``: CPU workers, parallelism, VRAM/RAM/wall budgets, and
    explicit qualification evidence (no blanket unseen-GPU guarantees).
  - ``TaskSpec`` / ``ExpertPlanArtifact`` / ``TrajectoryGenerator``: task-level
    intent, skill sequence, synchronization rules, goal predicates, and a
    replaceable trajectory-generator protocol (ScheduleGen is the verified
    initial implementation, not the only permitted interface).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence

import numpy as np

from bimanual_so101.core.paths import (
    ASSET_MANIFEST_JSON_PATH,
    HOME_POSE_PRESETS_JSON_PATH,
    SEED_SPLITS_JSON_PATH,
)
from bimanual_so101.core.task_contract import (
    CANONICAL_JOINT_ORDER_12D,
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    FOLDED_HOME_Q_6,
    FOLDED_HOME_RETURN_JAW_RAD,
    FOLDED_HOME_UNFOLD_VIA_6,
    M16_CAMERA_KEYS,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_IMAGE_HW,
    M16_PHYSICS_HZ,
    NATIVE_ARM_JOINT_NAMES,
    STRICT_EFFORT_LIMIT_NM,
    STRICT_SOFT_LIMIT_FACTOR,
    STRICT_SPEED_LIMIT_RAD_S,
    build_contract_for_profile,
)
from bimanual_so101.data.clean100_manifest import expand_split_seeds, load_seed_splits
from bimanual_so101.schedulegen.contracts import (
    ARM_STEP_DELTA_MAX_RAD,
    GRIPPER_LIMITS_RAD,
    GRIPPER_STEP_DELTA_MAX_RAD,
    SINGLE_ARM_LIMITS_RAD,
)

QualificationStatus = Literal[
    "gpu_qualified",
    "cpu_verified_only",
    "experimental_cpu_contract_only",
    "unqualified",
    "blocked",
]
_VALID_QUALIFICATION_STATUSES: frozenset[str] = frozenset(
    {"gpu_qualified", "cpu_verified_only", "experimental_cpu_contract_only", "unqualified", "blocked"}
)
BodyType = Literal["rigid", "deformable_surface", "static_fixture"]
ArmMode = Literal["single_arm", "bimanual_async_milp", "bimanual_coupled"]

CANONICAL_TASK_ID: str = "cube_handover_v1"
CANONICAL_GENERATOR_ID: str = "schedulegen_milp_v1"
CANONICAL_ARM_LAYOUT: str = "tabletop_parallel_v1"
CANONICAL_HOME_POSE: str = "folded_home_v1"
CANONICAL_PHYSICS_BACKEND: str = "ov_physx"
CANONICAL_RENDERER_VARIANT: str = "ovrtx_pathtraced"
CANONICAL_RESOLUTION_HW: tuple[int, int] = M16_IMAGE_HW

SUPPORTED_RENDERER_VARIANTS: tuple[str, ...] = (
    "ovrtx_pathtraced",
    "ovrtx_minimal_full_mdl",
    "ovrtx_minimal_diffuse_mdl",
    "newton_optix",
    "newton_warp",
    "none",
)

# Explicit capability matrix for supported/experimental physics backends.
# OVPhysX is rigid-only in this factory checkout; deformable cloth tasks fail closed on it.
PHYSICS_BACKEND_CAPABILITIES: dict[str, frozenset[str]] = {
    "ov_physx": frozenset({"rigid_body"}),
    "newton_mjwarp": frozenset({"rigid_body", "deformable_surface_cloth"}),
    "isaacsim_physx": frozenset({"rigid_body", "deformable_surface_cloth"}),
    "newton_steel": frozenset({"rigid_body"}),
    "none": frozenset(),
}

# Seed pools that must NEVER be used for fresh generation, training, or DAgger.
ALWAYS_PROTECTED_SEED_POOLS: tuple[str, ...] = (
    "val_nominal_20",
    "val_random_20",
    "val_random_unused_30",
    "val_nominal_jitter_20",
    "final_unseen_holdout_nominal_100",
    "final_unseen_holdout_random_100",
)

# Explicit deny-by-default scope map for every pool in manifests/seed_splits.json.
SEED_PURPOSE_ALLOWED_POOLS: dict[str, frozenset[str]] = {
    "fresh_generation": frozenset(),
    "clean100_repro": frozenset({"clean100_train"}),
    "recovery_precommit_dev": frozenset({"future_dagger_precommit_24"}),
    "locked40_eval_readonly": frozenset({"val_nominal_20", "val_random_20"}),
    "dev_eval_readonly": frozenset(
        {
            "dev4_nominal_2",
            "dev4_random_2",
            "dev8_nominal_4",
            "dev8_random_4",
            "dev8_independent_exp1_nominal_4",
            "dev8_independent_exp1_random_4",
        }
    ),
    "passive_diagnostic_readonly": frozenset(
        {"shared_passive_fresh8_nominal_4", "shared_passive_fresh8_random_4"}
    ),
}
_WRITE_LIKE_PURPOSES: frozenset[str] = frozenset(
    {"fresh_generation", "clean100_repro", "recovery_precommit_dev"}
)


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_json(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _is_strict_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def compute_effective_scene_digest(
    base_scene_digest: str,
    *,
    embodiment_digest: str,
    seed: int,
    category: str,
    scene_params: Mapping[str, Any],
    applied_overrides: Mapping[str, Any] | None = None,
) -> str:
    """Compute SHA-256 digest binding actual episode geometry, overrides, seed, and embodiment."""
    payload = {
        "schema": "so101_effective_scene_digest_v1",
        "template_scene_digest": str(base_scene_digest),
        "embodiment_digest": str(embodiment_digest),
        "seed": int(seed),
        "category": str(category),
        "scene_params": dict(scene_params),
        "applied_overrides": dict(applied_overrides or {}),
    }
    return _sha256_json(payload)


@dataclass(frozen=True)
class QualificationRecord:
    """Explicit qualification status separating CPU checks, GPU physics/render, and sim-to-real."""

    status: QualificationStatus
    cpu_verified: bool
    gpu_physics_qualified: bool
    gpu_render_qualified: bool
    sim2real_qualified: bool = False
    evidence_summary: str = ""
    blockers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "cpu_verified": bool(self.cpu_verified),
            "gpu_physics_qualified": bool(self.gpu_physics_qualified),
            "gpu_render_qualified": bool(self.gpu_render_qualified),
            "sim2real_qualified": bool(self.sim2real_qualified),
            "evidence_summary": self.evidence_summary,
            "blockers": list(self.blockers),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QualificationRecord:
        status = str(data["status"])
        if status not in _VALID_QUALIFICATION_STATUSES:
            raise ValueError(
                f"Invalid QualificationRecord status {status!r}; expected one of {sorted(_VALID_QUALIFICATION_STATUSES)}"
            )
        for flag_key in ("cpu_verified", "gpu_physics_qualified", "gpu_render_qualified", "sim2real_qualified"):
            if flag_key in data and type(data[flag_key]) is not bool:
                raise ValueError(f"QualificationRecord.{flag_key} must be strict bool, got {data[flag_key]!r}")
        rec = cls(
            status=status,  # type: ignore[arg-type]
            cpu_verified=data.get("cpu_verified", False),
            gpu_physics_qualified=data.get("gpu_physics_qualified", False),
            gpu_render_qualified=data.get("gpu_render_qualified", False),
            sim2real_qualified=data.get("sim2real_qualified", False),
            evidence_summary=str(data.get("evidence_summary", "")),
            blockers=tuple(str(b) for b in data.get("blockers", ())),
        )
        if rec.status == "gpu_qualified" and not (rec.gpu_physics_qualified and rec.gpu_render_qualified):
            raise ValueError("QualificationRecord status='gpu_qualified' requires both gpu_physics_qualified and gpu_render_qualified=True")
        return rec


@dataclass(frozen=True)
class EmbodimentSpec:
    """Complete calibrated robot embodiment metadata serialized with every dataset/export."""

    embodiment_id: str
    arm_layout_preset: str
    home_pose_preset: str
    joint_order: tuple[str, ...]
    native_joint_names: tuple[str, ...]
    joint_units: str
    signed_zero_convention: str
    gripper_semantics: str
    joint_limits_rad: tuple[tuple[float, float], ...]
    q_home_left_rad: tuple[float, ...]
    q_home_right_rad: tuple[float, ...]
    unfold_via_rad: tuple[float, ...] | None
    return_jaw_rad: float
    physics_hz: int
    control_hz: int
    decimation: int
    servo_kp: float
    servo_kd: float
    effort_limit_nm: float
    speed_limit_rad_s: float
    soft_limit_factor: float
    arm_step_delta_max_rad: float
    jaw_step_delta_max_rad: float
    camera_keys: tuple[str, ...]
    wrist_optical_shift_m: float
    expected_robot_usd_sha256: str | None
    usd_redistributed: bool = False
    license_note: str = ""
    calibration_provenance: str = ""

    def validate(self) -> None:
        if self.physics_hz != self.control_hz * self.decimation:
            raise ValueError(
                f"Inconsistent cadence: physics_hz={self.physics_hz} != "
                f"control_hz={self.control_hz} * decimation={self.decimation}"
            )
        if len(self.joint_order) != len(self.joint_limits_rad):
            raise ValueError("joint_order and joint_limits_rad length mismatch")
        if len(self.q_home_left_rad) != 6 or len(self.q_home_right_rad) != 6:
            raise ValueError("SO-101 home poses must have 6 values per arm")
        for label, vec in (
            ("q_home_left_rad", self.q_home_left_rad),
            ("q_home_right_rad", self.q_home_right_rad),
        ):
            if not all(_is_strict_finite_number(v) for v in vec):
                raise ValueError(f"{label} must contain finite numbers, got {vec!r}")
        for scalar_name, val in (
            ("return_jaw_rad", self.return_jaw_rad),
            ("servo_kp", self.servo_kp),
            ("servo_kd", self.servo_kd),
            ("effort_limit_nm", self.effort_limit_nm),
            ("speed_limit_rad_s", self.speed_limit_rad_s),
            ("soft_limit_factor", self.soft_limit_factor),
            ("arm_step_delta_max_rad", self.arm_step_delta_max_rad),
            ("jaw_step_delta_max_rad", self.jaw_step_delta_max_rad),
            ("wrist_optical_shift_m", self.wrist_optical_shift_m),
        ):
            if not _is_strict_finite_number(val):
                raise ValueError(f"EmbodimentSpec.{scalar_name} must be finite, got {val!r}")
        if abs(float(self.wrist_optical_shift_m)) > 0.0:
            raise ValueError("Production EmbodimentSpec requires wrist_optical_shift_m == 0.0")
        if float(self.arm_step_delta_max_rad) <= 0.0 or float(self.jaw_step_delta_max_rad) <= 0.0:
            raise ValueError("Step delta limits must be positive")
        if self.usd_redistributed:
            raise ValueError("NVIDIA-derived robot USD binaries must never be marked redistributed")

    def spec_digest(self) -> str:
        return _sha256_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "embodiment_id": self.embodiment_id,
            "arm_layout_preset": self.arm_layout_preset,
            "home_pose_preset": self.home_pose_preset,
            "joint_order": list(self.joint_order),
            "native_joint_names": list(self.native_joint_names),
            "joint_units": self.joint_units,
            "signed_zero_convention": self.signed_zero_convention,
            "gripper_semantics": self.gripper_semantics,
            "joint_limits_rad": [list(pair) for pair in self.joint_limits_rad],
            "q_home_left_rad": list(self.q_home_left_rad),
            "q_home_right_rad": list(self.q_home_right_rad),
            "unfold_via_rad": None if self.unfold_via_rad is None else list(self.unfold_via_rad),
            "return_jaw_rad": float(self.return_jaw_rad),
            "physics_hz": int(self.physics_hz),
            "control_hz": int(self.control_hz),
            "decimation": int(self.decimation),
            "servo_kp": float(self.servo_kp),
            "servo_kd": float(self.servo_kd),
            "effort_limit_nm": float(self.effort_limit_nm),
            "speed_limit_rad_s": float(self.speed_limit_rad_s),
            "soft_limit_factor": float(self.soft_limit_factor),
            "arm_step_delta_max_rad": float(self.arm_step_delta_max_rad),
            "jaw_step_delta_max_rad": float(self.jaw_step_delta_max_rad),
            "camera_keys": list(self.camera_keys),
            "wrist_optical_shift_m": float(self.wrist_optical_shift_m),
            "expected_robot_usd_sha256": self.expected_robot_usd_sha256,
            "usd_redistributed": bool(self.usd_redistributed),
            "license_note": self.license_note,
            "calibration_provenance": self.calibration_provenance,
        }


def canonical_so101_embodiment(
    *,
    arm_layout_preset: str = CANONICAL_ARM_LAYOUT,
    home_pose_preset: str = CANONICAL_HOME_POSE,
) -> EmbodimentSpec:
    """Construct the canonical dual SO-101 embodiment spec from repo JSON configs."""
    home_doc = json.loads(HOME_POSE_PRESETS_JSON_PATH.read_text(encoding="utf-8"))
    presets = home_doc.get("home_pose_presets", {})
    if home_pose_preset not in presets:
        raise ValueError(
            f"Unknown home_pose_preset {home_pose_preset!r}; expected one of {sorted(presets)}"
        )
    hp = presets[home_pose_preset]
    asset_doc = json.loads(ASSET_MANIFEST_JSON_PATH.read_text(encoding="utf-8"))
    ext_assets = asset_doc.get("external_local_assets_not_redistributed") or []
    expected_sha = str(ext_assets[0]["expected_sha256"]) if ext_assets else None
    license_note = str(ext_assets[0]["license_note"]) if ext_assets else "External licensed USD required."

    single_limits = tuple((float(lo), float(hi)) for lo, hi in SINGLE_ARM_LIMITS_RAD.tolist())
    grip_limit = (float(GRIPPER_LIMITS_RAD[0]), float(GRIPPER_LIMITS_RAD[1]))
    limits_12 = single_limits + (grip_limit,) + single_limits + (grip_limit,)
    via_raw = hp.get("unfold_via_rad")
    spec = EmbodimentSpec(
        embodiment_id="so101_bimanual_robotstudio_v1",
        arm_layout_preset=str(arm_layout_preset),
        home_pose_preset=str(home_pose_preset),
        joint_order=CANONICAL_JOINT_ORDER_12D,
        native_joint_names=NATIVE_ARM_JOINT_NAMES,
        joint_units="rad",
        signed_zero_convention="robotstudio_so101_new_calib_usd_signed_radians",
        gripper_semantics="absolute_jaw_rad_0_closed_0.7854_open",
        joint_limits_rad=limits_12,
        q_home_left_rad=tuple(float(v) for v in hp.get("q_left_rad", FOLDED_HOME_Q_6)),
        q_home_right_rad=tuple(float(v) for v in hp.get("q_right_rad", FOLDED_HOME_Q_6)),
        unfold_via_rad=(
            tuple(float(v) for v in via_raw)
            if via_raw is not None
            else (FOLDED_HOME_UNFOLD_VIA_6 if home_pose_preset == CANONICAL_HOME_POSE else None)
        ),
        return_jaw_rad=float(hp.get("return_jaw_rad", FOLDED_HOME_RETURN_JAW_RAD)),
        physics_hz=M16_PHYSICS_HZ,
        control_hz=M16_CONTROL_HZ,
        decimation=M16_DECIMATION,
        servo_kp=17.8,
        servo_kd=0.60,
        effort_limit_nm=STRICT_EFFORT_LIMIT_NM,
        speed_limit_rad_s=STRICT_SPEED_LIMIT_RAD_S,
        soft_limit_factor=STRICT_SOFT_LIMIT_FACTOR,
        arm_step_delta_max_rad=ARM_STEP_DELTA_MAX_RAD,
        jaw_step_delta_max_rad=GRIPPER_STEP_DELTA_MAX_RAD,
        camera_keys=M16_CAMERA_KEYS,
        wrist_optical_shift_m=0.0,
        expected_robot_usd_sha256=expected_sha,
        usd_redistributed=False,
        license_note=license_note,
        calibration_provenance=(
            "so101_new_calib USD joints + calibrated gripper-to-TCP offset (+14.1, 0, -90.0 mm); "
            "external cross-embodiment unit conversions (deg / +-100 / jaw%) must be explicit."
        ),
    )
    spec.validate()
    return spec


@dataclass(frozen=True)
class SceneObjectSpec:
    """Declarative rigid, deformable-surface, or static fixture object in SI meters."""

    name: str
    body_type: BodyType
    role: str
    nominal_pose_xyz_m: tuple[float, float, float]
    dimensions_m: dict[str, float]
    mass_kg: float | None = None
    material_notes: str = ""
    color_rgb: tuple[float, float, float] | None = None

    def validate(self) -> None:
        if self.body_type not in ("rigid", "deformable_surface", "static_fixture"):
            raise ValueError(f"Unsupported body_type {self.body_type!r} for object {self.name!r}")
        if self.mass_kg is not None and (not _is_strict_finite_number(self.mass_kg) or float(self.mass_kg) <= 0.0):
            raise ValueError(f"Object {self.name!r} mass_kg must be finite and positive, got {self.mass_kg!r}")
        if any((not _is_strict_finite_number(v) or float(v) <= 0.0) for v in self.dimensions_m.values()):
            raise ValueError(f"Object {self.name!r} dimensions_m must all be finite and positive: {self.dimensions_m!r}")
        if not all(_is_strict_finite_number(v) for v in self.nominal_pose_xyz_m):
            raise ValueError(f"Object {self.name!r} nominal_pose_xyz_m must be finite: {self.nominal_pose_xyz_m!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "body_type": self.body_type,
            "role": self.role,
            "nominal_pose_xyz_m": [float(v) for v in self.nominal_pose_xyz_m],
            "dimensions_m": {k: float(v) for k, v in sorted(self.dimensions_m.items())},
            "mass_kg": None if self.mass_kg is None else float(self.mass_kg),
            "material_notes": self.material_notes,
            "color_rgb": None if self.color_rgb is None else [float(v) for v in self.color_rgb],
        }


@dataclass(frozen=True)
class RenderConfig:
    """Adjustable camera resolution and renderer backend configuration (fail-closed)."""

    renderer_variant: str = CANONICAL_RENDERER_VARIANT
    resolution_hw: tuple[int, int] = CANONICAL_RESOLUTION_HW
    fps: int = M16_CONTROL_HZ
    camera_keys: tuple[str, ...] = M16_CAMERA_KEYS
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
    wrist_optical_shift_m: float = 0.0
    async_rendering: bool = False
    enable_shadows: bool = True

    def validate(self) -> None:
        if self.renderer_variant not in SUPPORTED_RENDERER_VARIANTS:
            raise ValueError(
                f"Unsupported renderer_variant {self.renderer_variant!r}; "
                f"expected one of {SUPPORTED_RENDERER_VARIANTS}"
            )
        if len(self.resolution_hw) != 2:
            raise ValueError(f"resolution_hw must have 2 elements (H, W), got {self.resolution_hw!r}")
        h, w = self.resolution_hw
        if type(h) is not int or type(w) is not int:
            raise ValueError(f"resolution_hw entries must be strict ints, got {self.resolution_hw!r}")
        if not (32 <= h <= 1024 and 32 <= w <= 1024 and h % 2 == 0 and w % 2 == 0):
            raise ValueError(f"resolution_hw must be even integers in [32, 1024], got {self.resolution_hw!r}")
        if type(self.fps) is not int or not (1 <= self.fps <= 120):
            raise ValueError(f"fps must be int in [1, 120], got {self.fps!r}")
        if not self.camera_keys:
            raise ValueError("camera_keys must be non-empty")
        if len(set(self.camera_keys)) != len(self.camera_keys):
            raise ValueError(f"Duplicate camera_keys are forbidden: {self.camera_keys!r}")
        unknown_cams = sorted(set(self.camera_keys) - set(M16_CAMERA_KEYS))
        if unknown_cams:
            raise ValueError(f"Unknown camera_keys {unknown_cams}; expected subset of {M16_CAMERA_KEYS}")
        if not _is_strict_finite_number(self.wrist_optical_shift_m) or abs(float(self.wrist_optical_shift_m)) > 0.0:
            raise ValueError(
                f"Production RenderConfig forbids non-zero/non-finite wrist_optical_shift_m={self.wrist_optical_shift_m!r}"
            )
        build_contract_for_profile(self.environment_profile)

    def is_canonical_qualified(self) -> bool:
        return (
            self.renderer_variant == CANONICAL_RENDERER_VARIANT
            and tuple(self.resolution_hw) == CANONICAL_RESOLUTION_HW
            and self.fps == M16_CONTROL_HZ
            and tuple(self.camera_keys) == M16_CAMERA_KEYS
            and self.environment_profile == ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
            and abs(self.wrist_optical_shift_m) == 0.0
            and not self.async_rendering
            and self.enable_shadows
        )

    def scaled_camera_intrinsics(self) -> dict[str, dict[str, Any]]:
        """Compute pinhole 3x3 intrinsics scaled linearly from the canonical 480x480 rig (pure CPU)."""
        self.validate()
        contract = build_contract_for_profile(self.environment_profile)
        rig = contract.camera_rig
        h_out, w_out = self.resolution_hw
        out: dict[str, dict[str, Any]] = {}
        for cam in (rig.overview, rig.left_wrist, rig.right_wrist):
            if cam.name not in self.camera_keys:
                continue
            w_base, h_base = cam.resolution_wh
            sx = float(w_out) / float(w_base)
            sy = float(h_out) / float(h_base)
            k_base = cam.intrinsics_3x3()
            fx = float(k_base[0, 0]) * sx
            fy = float(k_base[1, 1]) * sy
            cx = float(k_base[0, 2]) * sx
            cy = float(k_base[1, 2]) * sy
            out[cam.name] = {
                "preset_id": cam.preset_id,
                "base_resolution_hw": [int(h_base), int(w_base)],
                "target_resolution_hw": [int(h_out), int(w_out)],
                "focal_length_mm": float(cam.focal_length_mm),
                "horizontal_aperture_mm": float(cam.horizontal_aperture_mm),
                "vertical_aperture_mm": float(cam.vertical_aperture_mm),
                "intrinsic_3x3": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                "scaling_note": (
                    "Canonical qualified optics."
                    if (h_out, w_out) == (h_base, w_base)
                    else "Linear pinhole scaling only; GPU render readback/image quality NOT qualified."
                ),
            }
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "renderer_variant": self.renderer_variant,
            "resolution_hw": [int(self.resolution_hw[0]), int(self.resolution_hw[1])],
            "fps": int(self.fps),
            "camera_keys": list(self.camera_keys),
            "environment_profile": self.environment_profile,
            "wrist_optical_shift_m": float(self.wrist_optical_shift_m),
            "async_rendering": bool(self.async_rendering),
            "enable_shadows": bool(self.enable_shadows),
            "canonical_qualified": self.is_canonical_qualified(),
        }


@dataclass(frozen=True)
class HardwareProfile:
    """Bounded CPU/GPU parallelism and memory-budget profile."""

    profile_id: str
    display_name: str
    target_hardware: str
    gpu_memory_gib: int | None
    cpu_workers: int
    num_cert_envs: int
    num_render_envs: int
    max_total_vram_mib: int
    max_idle_vram_mib: int
    min_admission_ram_gib: int
    hard_min_ram_gib: int
    wall_s: int
    default_physics_backend: str
    default_renderer_variant: str
    default_resolution_hw: tuple[int, int]
    qualification: QualificationRecord
    measured_reference: dict[str, Any] | None = None
    tier: str = "standard"
    render_fidelity_tier: str = "canonical_480"
    gpu_count: int = 1
    max_custom_envs: int | None = None

    def validate(self) -> None:
        valid_tiers = ("cpu", "entry", "midrange", "workstation", "high_end", "datacenter", "multi_gpu", "custom", "standard")
        valid_fidelity_tiers = ("none", "low_256", "canonical_480", "high_720", "ultra_1024")
        if self.cpu_workers < 1 or self.num_cert_envs < 1 or self.num_render_envs < 1:
            raise ValueError(f"Profile {self.profile_id!r} worker/env counts must be >= 1")
        if self.max_total_vram_mib < 1 or self.max_idle_vram_mib < 1:
            raise ValueError(f"Profile {self.profile_id!r} VRAM caps must be >= 1 MiB")
        if self.hard_min_ram_gib > self.min_admission_ram_gib:
            raise ValueError(f"Profile {self.profile_id!r} hard_min_ram_gib > min_admission_ram_gib")
        if self.wall_s < 1:
            raise ValueError(f"Profile {self.profile_id!r} wall_s must be >= 1")
        if self.tier not in valid_tiers:
            raise ValueError(f"Profile {self.profile_id!r} invalid tier {self.tier!r}; expected one of {valid_tiers}")
        if self.render_fidelity_tier not in valid_fidelity_tiers:
            raise ValueError(
                f"Profile {self.profile_id!r} invalid render_fidelity_tier {self.render_fidelity_tier!r}; "
                f"expected one of {valid_fidelity_tiers}"
            )
        if type(self.gpu_count) is not int or self.gpu_count < 1:
            raise ValueError(f"Profile {self.profile_id!r} gpu_count must be strict int >= 1, got {self.gpu_count!r}")
        if self.max_custom_envs is not None:
            min_custom = max(int(self.num_cert_envs), int(self.num_render_envs))
            if type(self.max_custom_envs) is not int or self.max_custom_envs < min_custom:
                raise ValueError(
                    f"Profile {self.profile_id!r} max_custom_envs must be strict int >= {min_custom}, "
                    f"got {self.max_custom_envs!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "target_hardware": self.target_hardware,
            "gpu_memory_gib": self.gpu_memory_gib,
            "cpu_workers": int(self.cpu_workers),
            "num_cert_envs": int(self.num_cert_envs),
            "num_render_envs": int(self.num_render_envs),
            "max_total_vram_mib": int(self.max_total_vram_mib),
            "max_idle_vram_mib": int(self.max_idle_vram_mib),
            "min_admission_ram_gib": int(self.min_admission_ram_gib),
            "hard_min_ram_gib": int(self.hard_min_ram_gib),
            "wall_s": int(self.wall_s),
            "default_physics_backend": self.default_physics_backend,
            "default_renderer_variant": self.default_renderer_variant,
            "default_resolution_hw": [int(self.default_resolution_hw[0]), int(self.default_resolution_hw[1])],
            "tier": self.tier,
            "render_fidelity_tier": self.render_fidelity_tier,
            "gpu_count": int(self.gpu_count),
            "max_custom_envs": self.max_custom_envs,
            "qualification": self.qualification.to_dict(),
            "measured_reference": None if self.measured_reference is None else dict(self.measured_reference),
        }


@dataclass(frozen=True)
class SceneSpec:
    """Declarative scene specification with semantic SHA-256 digest and solver requirements."""

    scene_id: str
    frame_convention: str
    objects: tuple[SceneObjectSpec, ...]
    required_physics_capabilities: tuple[str, ...]
    randomization_axes: dict[str, str]
    workspace_bounds_m: dict[str, tuple[float, float]] = field(default_factory=dict)
    lighting_profile: str = "historical_m8b_open_sky_dome_v1"
    notes: str = ""

    def validate(self) -> None:
        if not self.objects:
            raise ValueError(f"SceneSpec {self.scene_id!r} must declare at least one object")
        names = [obj.name for obj in self.objects]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate object names in SceneSpec {self.scene_id!r}: {names}")
        for obj in self.objects:
            obj.validate()

    def spec_digest(self) -> str:
        return _sha256_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "frame_convention": self.frame_convention,
            "objects": [o.to_dict() for o in self.objects],
            "required_physics_capabilities": list(self.required_physics_capabilities),
            "randomization_axes": dict(sorted(self.randomization_axes.items())),
            "workspace_bounds_m": {k: [float(v[0]), float(v[1])] for k, v in sorted(self.workspace_bounds_m.items())},
            "lighting_profile": self.lighting_profile,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class SkillStepSpec:
    """Declarative phase/skill step within a TaskSpec."""

    step_id: str
    arms: tuple[str, ...]
    intent: str
    contact_allowlist: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SyncRuleSpec:
    """Declarative multi-arm synchronization or precedence rule."""

    rule_id: str
    kind: Literal["precedence", "overlap", "coupled_geodesic", "parked_arm"]
    description: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "kind": self.kind,
            "description": self.description,
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class PredicateSpec:
    """Declarative physical certification predicate specification."""

    predicate_id: str
    kind: Literal["milestone", "safety_guard", "continuous_shape"]
    description: str
    thresholds: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate_id": self.predicate_id,
            "kind": self.kind,
            "description": self.description,
            "thresholds": dict(self.thresholds),
        }


@dataclass(frozen=True)
class TaskSpec:
    """Task-level specification composed independently from embodiment, hardware, and renderer."""

    task_id: str
    display_name: str
    language_intent: str
    arm_mode: ArmMode
    active_arms: tuple[str, ...]
    default_generator_id: str
    scene_spec: SceneSpec
    skill_steps: tuple[SkillStepSpec, ...]
    sync_rules: tuple[SyncRuleSpec, ...]
    predicates: tuple[PredicateSpec, ...]
    max_plan_steps: int
    qualification: QualificationRecord
    extra_obs_keys: tuple[str, ...] = ()
    recommended_physics_backends: tuple[str, ...] = (CANONICAL_PHYSICS_BACKEND,)
    categories: tuple[str, ...] = ("default",)

    def validate(self) -> None:
        self.scene_spec.validate()
        if not self.active_arms or any(a not in ("left", "right") for a in self.active_arms):
            raise ValueError(f"TaskSpec {self.task_id!r} invalid active_arms: {self.active_arms}")
        if self.max_plan_steps < 1:
            raise ValueError(f"TaskSpec {self.task_id!r} max_plan_steps must be >= 1")
        if not self.skill_steps or not self.predicates:
            raise ValueError(f"TaskSpec {self.task_id!r} requires non-empty skill_steps and predicates")

    def spec_digest(self) -> str:
        return _sha256_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "display_name": self.display_name,
            "language_intent": self.language_intent,
            "arm_mode": self.arm_mode,
            "active_arms": list(self.active_arms),
            "default_generator_id": self.default_generator_id,
            "scene_spec": self.scene_spec.to_dict(),
            "scene_digest": self.scene_spec.spec_digest(),
            "skill_steps": [s.to_dict() for s in self.skill_steps],
            "sync_rules": [r.to_dict() for r in self.sync_rules],
            "predicates": [p.to_dict() for p in self.predicates],
            "max_plan_steps": int(self.max_plan_steps),
            "extra_obs_keys": list(self.extra_obs_keys),
            "recommended_physics_backends": list(self.recommended_physics_backends),
            "categories": list(self.categories),
            "qualification": self.qualification.to_dict(),
        }


@dataclass(frozen=True)
class ExpertPlanArtifact:
    """Output of a CPU TrajectoryGenerator plan (NOT physically certified)."""

    task_id: str
    generator_id: str
    category: str
    seed: int
    scene_digest: str
    joint_targets_12d: np.ndarray
    control_hz: int
    phase_events: dict[str, int]
    scene_params: dict[str, Any]
    clearance_report: dict[str, Any]
    cpu_gates_passed: bool
    qualification_status: QualificationStatus
    certification_status: str = "cpu_plan_only_not_physically_certified"
    warnings: tuple[str, ...] = ()
    extra_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    embodiment_digest: str = ""
    template_scene_digest: str = ""
    max_plan_steps: int = 1050
    eligible: bool = True
    stage1_handoff_supported: bool = False
    applied_overrides: dict[str, Any] = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        arr = np.asarray(self.joint_targets_12d)
        return int(arr.shape[0]) if arr.ndim == 2 else 0

    def is_eligible(self) -> bool:
        arr = np.asarray(self.joint_targets_12d, dtype=np.float32)
        return bool(
            self.eligible
            and self.cpu_gates_passed
            and arr.ndim == 2
            and arr.shape[1] == 12
            and 0 < int(arr.shape[0]) <= int(self.max_plan_steps)
            and np.isfinite(arr).all()
        )

    def metadata_dict(self) -> dict[str, Any]:
        arr = np.asarray(self.joint_targets_12d, dtype=np.float32)
        n_steps = int(arr.shape[0]) if arr.ndim == 2 else 0
        within_horizon = 0 < n_steps <= int(self.max_plan_steps)
        elig = self.is_eligible()
        return {
            "schema_version": "so101_expert_plan_artifact_v2",
            "task_id": self.task_id,
            "generator_id": self.generator_id,
            "category": self.category,
            "seed": int(self.seed),
            "scene_digest": self.scene_digest,
            "template_scene_digest": self.template_scene_digest or self.scene_digest,
            "embodiment_digest": self.embodiment_digest,
            "applied_overrides": dict(self.applied_overrides),
            "num_steps": n_steps,
            "max_plan_steps": int(self.max_plan_steps),
            "within_max_plan_steps": within_horizon,
            "action_dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
            "control_hz": int(self.control_hz),
            "phase_events": {k: int(v) for k, v in self.phase_events.items()},
            "scene_params": dict(self.scene_params),
            "clearance_report": dict(self.clearance_report),
            "cpu_gates_passed": bool(self.cpu_gates_passed),
            "eligible": elig,
            "qualification_status": self.qualification_status,
            "certification_status": self.certification_status,
            "stage1_handoff_supported": bool(self.stage1_handoff_supported),
            "execution_scope": "cpu_planning_and_inspection_only",
            "physical_certification": False,
            "gpu_touched": False,
            "warnings": list(self.warnings),
            "extra_array_keys": sorted(self.extra_arrays.keys()),
        }

    def save_bundle(
        self,
        out_dir: Path,
        *,
        allow_ineligible: bool = False,
        job_spec: Mapping[str, Any] | None = None,
    ) -> tuple[Path, Path]:
        """Write exclusive no-overwrite ``.npz`` + ``.json`` plan bundle (refuses empty/ineligible)."""
        arr = np.asarray(self.joint_targets_12d, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 12 or arr.shape[0] <= 0 or not np.isfinite(arr).all():
            raise ValueError(f"Expected non-empty finite (T, 12) joint_targets_12d, got {arr.shape}")
        if not allow_ineligible and not self.is_eligible():
            raise ValueError(
                f"Refusing to save ineligible plan bundle for {self.task_id}/{self.category}/seed={self.seed}: "
                f"cpu_gates_passed={self.cpu_gates_passed}, eligible={self.eligible}, "
                f"steps={arr.shape[0]}, max_plan_steps={self.max_plan_steps}"
            )
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.task_id}_{self.category}_seed{self.seed}"
        npz_path = target_dir / f"{stem}.npz"
        json_path = target_dir / f"{stem}.json"
        if npz_path.exists() or json_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing plan artifact: {npz_path} / {json_path}")
        arrays_to_save: dict[str, np.ndarray] = {"joint_targets_12d": arr}
        for k, v in self.extra_arrays.items():
            arrays_to_save[k] = np.asarray(v)
        with npz_path.open("xb") as fh:
            np.savez_compressed(fh, **arrays_to_save)
        npz_sha256 = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        joint_targets_sha256 = hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()
        meta = self.metadata_dict()
        meta["npz_file"] = npz_path.name
        meta["npz_sha256"] = npz_sha256
        meta["joint_targets_sha256"] = joint_targets_sha256
        if job_spec is not None:
            meta["job_spec"] = dict(job_spec)
            meta["job_spec_digest"] = str(job_spec["job_spec_digest"])
        with json_path.open("x", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
            fh.write("\n")
        return npz_path, json_path


class TrajectoryGenerator(Protocol):
    """Replaceable CPU trajectory-generator interface across tasks and algorithms."""

    generator_id: str
    generator_family: str
    supported_tasks: tuple[str, ...]
    qualification: QualificationRecord

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "default",
        scene_overrides: Mapping[str, Any] | None = None,
    ) -> ExpertPlanArtifact:
        ...


def check_seed_pool_conflicts(
    seeds: Sequence[int],
    *,
    purpose: str = "fresh_generation",
    allowed_pools: Sequence[str] | None = None,
    allow_clean100_repro: bool = False,
    splits_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed deny-by-default seed check against ALL pools in ``manifests/seed_splits.json``."""
    if purpose not in SEED_PURPOSE_ALLOWED_POOLS:
        raise ValueError(
            f"Unknown seed purpose {purpose!r}; expected one of {sorted(SEED_PURPOSE_ALLOWED_POOLS)}"
        )
    doc = load_seed_splits(splits_path or SEED_SPLITS_JSON_PATH)
    pools = doc.get("pools")
    if not isinstance(pools, Mapping) or not pools:
        raise ValueError("manifests/seed_splits.json missing non-empty 'pools' mapping")

    seed_list: list[int] = []
    for s in seeds:
        if type(s) is not int or s < 0:
            raise ValueError(f"Seeds must be strict non-negative ints (no bools/strings), got {s!r}")
        seed_list.append(s)
    seed_set = set(seed_list)
    if not seed_set:
        return {"ok": True, "purpose": purpose, "allowed_pools": [], "conflicts": [], "checked_count": 0}

    purpose_allowed = SEED_PURPOSE_ALLOWED_POOLS[purpose]
    eff_allowed: set[str] = set(purpose_allowed)
    if allow_clean100_repro:
        if purpose not in ("fresh_generation", "clean100_repro"):
            raise ValueError(f"allow_clean100_repro=True is forbidden for seed purpose {purpose!r}")
        eff_allowed.add("clean100_train")
    if allowed_pools:
        for pn in allowed_pools:
            p_str = str(pn)
            if p_str not in pools:
                raise ValueError(f"Unknown allowed seed pool {p_str!r}")
            if p_str not in purpose_allowed:
                raise ValueError(
                    f"Seed pool {p_str!r} is NOT permitted for purpose {purpose!r} "
                    f"(allowed for purpose: {sorted(purpose_allowed)})"
                )
            eff_allowed.add(p_str)
    if purpose in _WRITE_LIKE_PURPOSES:
        eff_allowed -= set(ALWAYS_PROTECTED_SEED_POOLS)

    conflicts: list[dict[str, Any]] = []
    for pool_name in sorted(pools):
        pool_entry = pools[pool_name]
        pool_seeds = set(expand_split_seeds(pool_entry))
        overlap = sorted(seed_set & pool_seeds)
        if not overlap:
            continue
        if pool_name in eff_allowed:
            continue
        role = str(pool_entry.get("role", "unknown"))
        severity = "HARD_BLOCK" if pool_name in ALWAYS_PROTECTED_SEED_POOLS else "BLOCK_RESERVED_POOL"
        conflicts.append(
            {
                "pool": pool_name,
                "role": role,
                "severity": severity,
                "purpose": purpose,
                "overlap": overlap[:10],
                "count": len(overlap),
            }
        )
    return {
        "ok": len(conflicts) == 0,
        "purpose": purpose,
        "allowed_pools": sorted(eff_allowed),
        "checked_count": len(seed_set),
        "conflicts": conflicts,
    }


def normalize_custom_camera_poses(
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Pure-CPU validator and canonicalizer for ``custom_camera_poses`` (zero Torch/IsaacLab import)."""
    if custom_camera_poses is None:
        return {}
    if not isinstance(custom_camera_poses, Mapping):
        raise ValueError("custom_camera_poses must be a mapping")
    allowed_cams = ("overview", "left_wrist", "right_wrist")
    allowed_keys = frozenset(("pos_m", "rot_xyzw", "convention", "focal_length_mm"))
    allowed_conventions = frozenset(("ros", "opengl", "world"))
    clean: dict[str, dict[str, Any]] = {}
    for raw_cam in sorted(custom_camera_poses.keys(), key=str):
        cam_name = str(raw_cam)
        if cam_name not in allowed_cams:
            raise ValueError(f"Unknown custom camera {cam_name!r}; expected subset of {allowed_cams}")
        spec = custom_camera_poses[raw_cam]
        if not isinstance(spec, Mapping):
            raise ValueError(f"custom_camera_poses[{cam_name!r}] must be a mapping")
        if not spec:
            raise ValueError(f"custom_camera_poses[{cam_name!r}] cannot be empty")
        unknown = sorted(set(str(k) for k in spec.keys()) - allowed_keys)
        if unknown:
            raise ValueError(f"Unknown keys in custom_camera_poses[{cam_name!r}]: {unknown}")
        entry: dict[str, Any] = {}
        if "convention" in spec:
            conv = spec["convention"]
            if not isinstance(conv, str) or conv not in allowed_conventions:
                raise ValueError(f"custom_camera_poses[{cam_name!r}].convention invalid: {conv!r}")
            entry["convention"] = conv
        if "focal_length_mm" in spec:
            fl = spec["focal_length_mm"]
            if isinstance(fl, bool) or not isinstance(fl, (int, float)) or not math.isfinite(float(fl)) or float(fl) <= 0.0:
                raise ValueError(f"custom_camera_poses[{cam_name!r}].focal_length_mm must be positive finite")
            entry["focal_length_mm"] = float(fl)
        if "pos_m" in spec:
            pos = spec["pos_m"]
            if (
                not isinstance(pos, (list, tuple))
                or len(pos) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in pos)
            ):
                raise ValueError(f"custom_camera_poses[{cam_name!r}].pos_m must be 3 finite numbers")
            entry["pos_m"] = [float(v) for v in pos]
        if "rot_xyzw" in spec:
            rot = spec["rot_xyzw"]
            if (
                not isinstance(rot, (list, tuple))
                or len(rot) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in rot)
            ):
                raise ValueError(f"custom_camera_poses[{cam_name!r}].rot_xyzw must be 4 finite numbers")
            vals = [float(v) for v in rot]
            norm = math.sqrt(sum(v * v for v in vals))
            if not math.isclose(norm, 1.0, abs_tol=1e-3):
                raise ValueError(f"custom_camera_poses[{cam_name!r}].rot_xyzw must be unit norm, got {norm:.6f}")
            entry["rot_xyzw"] = [v / norm for v in vals]
        clean[cam_name] = {k: entry[k] for k in sorted(entry.keys())}
    return clean


def validate_factory_combination(
    task: TaskSpec,
    embodiment: EmbodimentSpec,
    hardware_profile: HardwareProfile,
    physics_backend: str,
    render_config: RenderConfig,
    *,
    generator_id: str | None = None,
    generator_spec: Any | None = None,
    scene_overrides: Mapping[str, Any] | None = None,
    source_parquet: str | Path | None = None,
    overview_camera_preset: str | None = None,
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
    num_cert_envs: int | None = None,
    num_render_envs: int | None = None,
    allow_unqualified: bool = False,
) -> dict[str, Any]:
    """Validate task x embodiment x generator x hardware x physics x renderer fail-closed."""
    task.validate()
    embodiment.validate()
    hardware_profile.validate()
    render_config.validate()

    eff_gen = generator_id or task.default_generator_id
    if physics_backend not in PHYSICS_BACKEND_CAPABILITIES:
        return {
            "status": "HOLD",
            "task_id": task.task_id,
            "generator_id": eff_gen,
            "profile_id": hardware_profile.profile_id,
            "physics_backend": physics_backend,
            "live_gpu_qualified": False,
            "live_authorized": False,
            "hard_blockers": [
                f"Unknown physics_backend {physics_backend!r}; expected one of {sorted(PHYSICS_BACKEND_CAPABILITIES)}"
            ],
            "unqualified_reasons": [],
            "qualification_checklist": [],
            "gpu_touched": False,
        }

    # Resolve generator_spec lazily if caller omitted it so blocked/unsupported generators hard-block.
    if generator_spec is None:
        from .generators import GENERATOR_REGISTRY

        generator_spec = GENERATOR_REGISTRY.get(eff_gen)
    hard_blockers: list[str] = []
    if generator_spec is None:
        hard_blockers.append(f"Unknown generator_id {eff_gen!r} (not in GENERATOR_REGISTRY).")
    else:
        if task.task_id not in tuple(generator_spec.supported_tasks):
            hard_blockers.append(
                f"Generator {eff_gen!r} does not support task {task.task_id!r} "
                f"(supported: {list(generator_spec.supported_tasks)})."
            )
        if generator_spec.qualification.status == "blocked":
            hard_blockers.append(
                f"Generator {eff_gen!r} is BLOCKED (placeholder only; not implemented or runnable): "
                f"{list(generator_spec.qualification.blockers)}"
            )

    if task.task_id == "cooperative_stack_cpu_v0" and (
        physics_backend != "none"
        or render_config.renderer_variant != "none"
        or hardware_profile.profile_id != "cpu_dev_only"
    ):
        hard_blockers.append(
            "Cooperative stack research is CPU-only: require cpu_dev_only, physics none, renderer none; no native Stage1/2 or live rendering."
        )
    available_caps = PHYSICS_BACKEND_CAPABILITIES[physics_backend]
    missing_caps = sorted(set(task.scene_spec.required_physics_capabilities) - available_caps)
    if missing_caps and physics_backend != "none":
        hard_blockers.append(
            f"Task {task.task_id!r} requires physics capabilities {missing_caps}, "
            f"which backend {physics_backend!r} does NOT provide "
            f"(available: {sorted(available_caps)})."
        )

    if hardware_profile.max_custom_envs is not None:
        max_e = int(hardware_profile.max_custom_envs)
        if num_cert_envs is not None and (type(num_cert_envs) is not int or not (1 <= num_cert_envs <= max_e)):
            hard_blockers.append(
                f"Profile {hardware_profile.profile_id!r} requires num_cert_envs as strict int in [1, {max_e}], got {num_cert_envs!r}."
            )
        if num_render_envs is not None and (type(num_render_envs) is not int or not (1 <= num_render_envs <= max_e)):
            hard_blockers.append(
                f"Profile {hardware_profile.profile_id!r} requires num_render_envs as strict int in [1, {max_e}], got {num_render_envs!r}."
            )
    else:
        if num_cert_envs is not None and (type(num_cert_envs) is not int or int(num_cert_envs) != int(hardware_profile.num_cert_envs)):
            hard_blockers.append(
                f"Fixed profile {hardware_profile.profile_id!r} defines num_cert_envs={hardware_profile.num_cert_envs}, "
                f"got num_cert_envs={num_cert_envs!r}. Use a matching profile or --profile custom_gpu_candidate / adaptive_high_end_custom_candidate --allow-unqualified."
            )
        if num_render_envs is not None and (type(num_render_envs) is not int or int(num_render_envs) != int(hardware_profile.num_render_envs)):
            hard_blockers.append(
                f"Fixed profile {hardware_profile.profile_id!r} defines num_render_envs={hardware_profile.num_render_envs}, "
                f"got num_render_envs={num_render_envs!r}. Use a matching profile or --profile custom_gpu_candidate / adaptive_high_end_custom_candidate --allow-unqualified."
            )

    clean_cams = normalize_custom_camera_poses(custom_camera_poses)

    if hard_blockers:
        return {
            "status": "HOLD",
            "task_id": task.task_id,
            "generator_id": eff_gen,
            "profile_id": hardware_profile.profile_id,
            "physics_backend": physics_backend,
            "live_gpu_qualified": False,
            "live_authorized": False,
            "hard_blockers": hard_blockers,
            "unqualified_reasons": [],
            "qualification_checklist": [
                "Resolve all hard blockers above before CPU planning or live GPU qualification."
            ],
            "gpu_touched": False,
        }

    from .generators import validate_task_scene_overrides

    overrides = validate_task_scene_overrides(task.task_id, scene_overrides)
    canonical_emb_digest = canonical_so101_embodiment().spec_digest()
    emb_digest = embodiment.spec_digest()
    from .tasks.cube_handover import build_cube_handover_task_spec

    canonical_scene_digest = build_cube_handover_task_spec().scene_spec.spec_digest()

    unqualified_reasons: list[str] = []
    if task.task_id != CANONICAL_TASK_ID or task.qualification.status != "gpu_qualified":
        unqualified_reasons.append(f"Task {task.task_id!r} is {task.qualification.status} (only {CANONICAL_TASK_ID!r} is GPU-qualified).")
    if task.scene_spec.spec_digest() != canonical_scene_digest:
        unqualified_reasons.append("SceneSpec digest differs from canonical cube_handover_v1 scene digest.")
    if eff_gen != CANONICAL_GENERATOR_ID:
        unqualified_reasons.append(f"Generator {eff_gen!r} is not the canonical GPU-qualified {CANONICAL_GENERATOR_ID!r}.")
    if embodiment.arm_layout_preset != CANONICAL_ARM_LAYOUT:
        unqualified_reasons.append(f"Arm layout {embodiment.arm_layout_preset!r} is not canonical {CANONICAL_ARM_LAYOUT!r}.")
    if embodiment.home_pose_preset != CANONICAL_HOME_POSE:
        unqualified_reasons.append(f"Home pose {embodiment.home_pose_preset!r} is not canonical {CANONICAL_HOME_POSE!r}.")
    if emb_digest != canonical_emb_digest:
        unqualified_reasons.append("EmbodimentSpec digest differs from canonical calibrated SO-101 embodiment.")
    if overrides:
        non_canon_ws = overrides.get("workspace_mode")
        if set(overrides) == {"workspace_mode"} and non_canon_ws == "coverage_20mm_15deg":
            pass
        else:
            unqualified_reasons.append(
                f"Scene/workspace override(s) supplied ({sorted(overrides)}); canonical qualification is revoked."
            )
    if source_parquet is not None:
        unqualified_reasons.append("Custom --source-parquet skill source supplied; canonical qualification is revoked.")
    if overview_camera_preset is not None:
        unqualified_reasons.append(
            f"Custom overview_camera_preset {overview_camera_preset!r} differs from canonical camera rig; native live GPU qualification is revoked (HOLD)."
        )
    if clean_cams:
        unqualified_reasons.append(
            f"Custom camera pose override(s) supplied ({sorted(clean_cams)}); native live GPU qualification is revoked (HOLD)."
        )
    if physics_backend != CANONICAL_PHYSICS_BACKEND:
        unqualified_reasons.append(f"Physics backend {physics_backend!r} is not canonical qualified {CANONICAL_PHYSICS_BACKEND!r}.")
    if not render_config.is_canonical_qualified():
        unqualified_reasons.append(
            f"RenderConfig ({render_config.renderer_variant}, {list(render_config.resolution_hw)}@{render_config.fps}Hz, "
            f"{render_config.environment_profile}) differs from canonical qualified "
            f"({CANONICAL_RENDERER_VARIANT}, {list(CANONICAL_RESOLUTION_HW)}@{M16_CONTROL_HZ}Hz, {ENV_PROFILE_HYBRID_LEGACY_OVERHEAD})."
        )
    if hardware_profile.qualification.status != "gpu_qualified":
        unqualified_reasons.append(
            f"Hardware profile {hardware_profile.profile_id!r} has status {hardware_profile.qualification.status!r}."
        )

    checklist = [
        "1. Verify CPU planning and zero seed overlap against all 18 pools in manifests/seed_splits.json.",
        "2. Verify local licensed robot USD SHA-256 via scripts/prepare_robot_assets.py --verify-only.",
        "3. Run live N=1 physics certification (Stage 1) and inspect guards/accept/reject ledger.",
        "4. Run live N=1 camera render readback (Stage 2) checking luma/std/ffprobe/PTS0 (inter-env MAE requires N >= 2).",
        "5. Scale parallelism incrementally (N=1 -> N=4 -> N=8 -> N=16) while recording peak VRAM/RAM and demos/min.",
    ]

    if not unqualified_reasons:
        return {
            "status": "qualified_for_live_gpu",
            "task_id": task.task_id,
            "generator_id": eff_gen,
            "profile_id": hardware_profile.profile_id,
            "physics_backend": physics_backend,
            "render_config": render_config.to_dict(),
            "scene_digest": task.scene_spec.spec_digest(),
            "embodiment_digest": emb_digest,
            "live_gpu_qualified": True,
            "live_authorized": False,  # Always requires separate owner --execute --explicit-go
            "hard_blockers": [],
            "unqualified_reasons": [],
            "qualification_checklist": checklist,
            "gpu_touched": False,
        }

    if not allow_unqualified:
        return {
            "status": "HOLD",
            "task_id": task.task_id,
            "generator_id": eff_gen,
            "profile_id": hardware_profile.profile_id,
            "physics_backend": physics_backend,
            "render_config": render_config.to_dict(),
            "scene_digest": task.scene_spec.spec_digest(),
            "embodiment_digest": emb_digest,
            "live_gpu_qualified": False,
            "live_authorized": False,
            "hard_blockers": [],
            "unqualified_reasons": unqualified_reasons,
            "qualification_checklist": checklist,
            "gpu_touched": False,
        }

    return {
        "status": "cpu_plan_candidate_only",
        "task_id": task.task_id,
        "generator_id": eff_gen,
        "profile_id": hardware_profile.profile_id,
        "physics_backend": physics_backend,
        "render_config": render_config.to_dict(),
        "scene_digest": task.scene_spec.spec_digest(),
        "embodiment_digest": emb_digest,
        "live_gpu_qualified": False,
        "live_authorized": False,
        "hard_blockers": [],
        "unqualified_reasons": unqualified_reasons,
        "qualification_checklist": checklist,
        "gpu_touched": False,
    }


def compute_factory_scene_identity(
    *,
    task_id: str,
    template_scene_digest: str,
    embodiment_digest: str,
    environment_profile: str,
    arm_layout_preset: str,
    home_pose_preset: str,
    applied_overrides: Mapping[str, Any] | None = None,
    target_pads_xy: Mapping[str, Sequence[float]] | None = None,
    renderer_variant: str = "none",
    resolution_hw: Sequence[int] | None = None,
    overview_camera_preset: str | None = None,
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Return deterministic SHA-256 binding full factory scene, layout, overrides, and camera config."""
    norm_res = [int(resolution_hw[0]), int(resolution_hw[1])] if resolution_hw is not None else None
    norm_pads = (
        {str(k): [float(v[0]), float(v[1])] for k, v in sorted(target_pads_xy.items())}
        if target_pads_xy is not None
        else None
    )
    norm_cams = normalize_custom_camera_poses(custom_camera_poses)
    payload = {
        "schema_version": "so101_factory_scene_identity_v1",
        "task_id": str(task_id),
        "template_scene_digest": str(template_scene_digest),
        "embodiment_digest": str(embodiment_digest),
        "environment_profile": str(environment_profile),
        "arm_layout_preset": str(arm_layout_preset),
        "home_pose_preset": str(home_pose_preset),
        "applied_overrides": dict(applied_overrides or {}),
        "target_pads_xy": norm_pads,
        "renderer_variant": str(renderer_variant),
        "resolution_hw": norm_res,
        "overview_camera_preset": str(overview_camera_preset) if overview_camera_preset is not None else None,
        "custom_camera_poses": norm_cams,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_factory_job_spec(
    *,
    task_id: str,
    generator_id: str,
    category: str,
    seeds: Sequence[int],
    profile_id: str = "cpu_dev_only",
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    physics_backend: str = "none",
    renderer_variant: str = "none",
    resolution_hw: Sequence[int] = CANONICAL_RESOLUTION_HW,
    arm_layout_preset: str = CANONICAL_ARM_LAYOUT,
    home_pose_preset: str = CANONICAL_HOME_POSE,
    overview_camera_preset: str | None = None,
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
    num_cert_envs: int = 1,
    num_render_envs: int = 1,
    cpu_workers: int = 1,
    quota_tight: bool = False,
    template_scene_digest: str,
    embodiment_digest: str,
    scene_overrides: Mapping[str, Any] | None = None,
    target_pads_xy: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Build a canonical immutable ``so101_factory_job_spec_v1`` dict with SHA-256 digest."""
    seed_list = [int(s) for s in seeds]
    if any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError(f"JobSpec seeds must be strict non-negative ints, got {seeds!r}")
    if len(resolution_hw) != 2 or any(type(v) is not int for v in resolution_hw):
        raise ValueError(f"JobSpec resolution_hw must be 2 strict ints, got {resolution_hw!r}")
    norm_res = [int(resolution_hw[0]), int(resolution_hw[1])]
    if type(num_cert_envs) is not int or num_cert_envs < 1:
        raise ValueError(f"JobSpec num_cert_envs must be strict int >= 1, got {num_cert_envs!r}")
    if type(num_render_envs) is not int or num_render_envs < 1:
        raise ValueError(f"JobSpec num_render_envs must be strict int >= 1, got {num_render_envs!r}")
    if type(cpu_workers) is not int or cpu_workers < 1:
        raise ValueError(f"JobSpec cpu_workers must be strict int >= 1, got {cpu_workers!r}")
    clean_cams = normalize_custom_camera_poses(custom_camera_poses)
    clean_ov = dict(scene_overrides or {})
    eff_scene_digest = compute_factory_scene_identity(
        task_id=task_id,
        template_scene_digest=template_scene_digest,
        embodiment_digest=embodiment_digest,
        environment_profile=environment_profile,
        arm_layout_preset=arm_layout_preset,
        home_pose_preset=home_pose_preset,
        applied_overrides=clean_ov,
        target_pads_xy=target_pads_xy,
        renderer_variant=renderer_variant,
        resolution_hw=norm_res,
        overview_camera_preset=overview_camera_preset,
        custom_camera_poses=clean_cams,
    )
    body: dict[str, Any] = {
        "schema_version": "so101_factory_job_spec_v1",
        "task_id": str(task_id),
        "generator_id": str(generator_id),
        "category": str(category),
        "count": len(seed_list),
        "seeds": seed_list,
        "profile_id": str(profile_id),
        "environment_profile": str(environment_profile),
        "physics_backend": str(physics_backend),
        "renderer_variant": str(renderer_variant),
        "resolution_hw": norm_res,
        "arm_layout_preset": str(arm_layout_preset),
        "home_pose_preset": str(home_pose_preset),
        "overview_camera_preset": str(overview_camera_preset) if overview_camera_preset is not None else None,
        "custom_camera_poses": clean_cams,
        "num_cert_envs": int(num_cert_envs),
        "num_render_envs": int(num_render_envs),
        "cpu_workers": int(cpu_workers),
        "quota_tight": bool(quota_tight),
        "template_scene_digest": str(template_scene_digest),
        "embodiment_digest": str(embodiment_digest),
        "scene_overrides": clean_ov,
        "effective_scene_digest": eff_scene_digest,
    }
    body["job_spec_digest"] = _sha256_json(body)
    return body


def compute_job_spec_digest(job_spec: Mapping[str, Any]) -> str:
    """Recompute canonical SHA-256 over a JobSpec dict excluding ``job_spec_digest``."""
    body = {k: v for k, v in job_spec.items() if k != "job_spec_digest"}
    return _sha256_json(body)


def compute_factory_job_identity(
    *,
    task_id: str,
    environment_profile: str,
    template_scene_digest: str,
    effective_scene_digest: str,
    embodiment_digest: str,
    arm_layout_preset: str,
    home_pose_preset: str,
    dual_asset_contract_digest: str | None = None,
    clean100_manifest: bool = False,
    plan_bundle_manifest_sha256: str | None = None,
    job_spec_digest: str | None = None,
) -> str:
    """Return deterministic SHA-256 over stage-invariant job identity (no mode/target/wall/VRAM)."""
    payload = {
        "schema_version": "so101_factory_job_identity_v1",
        "task_id": str(task_id),
        "environment_profile": str(environment_profile),
        "template_scene_digest": str(template_scene_digest),
        "effective_scene_digest": str(effective_scene_digest),
        "embodiment_digest": str(embodiment_digest),
        "arm_layout_preset": str(arm_layout_preset),
        "home_pose_preset": str(home_pose_preset),
        "dual_asset_contract_digest": (
            str(dual_asset_contract_digest) if dual_asset_contract_digest is not None else None
        ),
        "clean100_manifest": bool(clean100_manifest),
        "plan_bundle_manifest_sha256": (
            str(plan_bundle_manifest_sha256) if plan_bundle_manifest_sha256 is not None else None
        ),
        "job_spec_digest": str(job_spec_digest) if job_spec_digest is not None else None,
    }
    return _sha256_json(payload)


def compute_run_request_digest(request_payload: Mapping[str, Any]) -> str:
    """Return deterministic SHA-256 over a canonicalized factory run request dictionary."""
    if not isinstance(request_payload, Mapping):
        raise ValueError("request_payload must be a mapping")
    encoded = json.dumps(dict(request_payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "ALWAYS_PROTECTED_SEED_POOLS",
    "CANONICAL_ARM_LAYOUT",
    "CANONICAL_GENERATOR_ID",
    "CANONICAL_HOME_POSE",
    "CANONICAL_PHYSICS_BACKEND",
    "CANONICAL_RENDERER_VARIANT",
    "CANONICAL_RESOLUTION_HW",
    "CANONICAL_TASK_ID",
    "PHYSICS_BACKEND_CAPABILITIES",
    "SEED_PURPOSE_ALLOWED_POOLS",
    "SUPPORTED_RENDERER_VARIANTS",
    "ArmMode",
    "BodyType",
    "EmbodimentSpec",
    "ExpertPlanArtifact",
    "HardwareProfile",
    "PredicateSpec",
    "QualificationRecord",
    "QualificationStatus",
    "RenderConfig",
    "SceneObjectSpec",
    "SceneSpec",
    "SkillStepSpec",
    "SyncRuleSpec",
    "TaskSpec",
    "TrajectoryGenerator",
    "build_factory_job_spec",
    "canonical_so101_embodiment",
    "check_seed_pool_conflicts",
    "compute_effective_scene_digest",
    "compute_factory_job_identity",
    "compute_factory_scene_identity",
    "compute_job_spec_digest",
    "compute_run_request_digest",
    "normalize_custom_camera_poses",
    "validate_factory_combination",
]
