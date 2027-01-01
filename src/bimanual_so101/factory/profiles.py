"""Hardware profile loading, render config resolution, and strict Stage 1 cert gate checks."""

from __future__ import annotations

import json
import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.core.benchmark_core import CORNERS
from bimanual_so101.core.home_poses import home_pose_q_2x6, resolve_home_timing_profile
from bimanual_so101.core.paths import CONFIGS_DIR
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    M16_CAMERA_KEYS,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_PHYSICS_HZ,
    MOTOR_EQUIVALENCE_PROFILES,
    STRICT_EFFORT_LIMIT_NM,
    STRICT_HOME_TOL_DEG,
    STRICT_SPEED_LIMIT_RAD_S,
    STRICT_WRIST_CAM_CLEARANCE_M,
    SUPPORTED_ENV_PROFILES,
    build_contract_for_profile,
)
from bimanual_so101.data.clean100_manifest import check_state_36d_causality_arrays, sha256_file
from bimanual_so101.sim.solver_guards import (
    COMPUTED_VS_APPLIED_TOL_NM,
    EXPECTED_KD,
    EXPECTED_KP,
)

from .contracts import (
    HardwareProfile,
    QualificationRecord,
    RenderConfig,
    canonical_so101_embodiment,
    check_seed_pool_conflicts,
)

CANONICAL_CALIBRATION_ID: str = "so101_new_calib_v1_rad"
SUPPORTED_CALIBRATION_IDS: tuple[str, ...] = (CANONICAL_CALIBRATION_ID,)
CANONICAL_MOTOR_PROFILE: str = "ov_physx_fallback"
# 3 strictly sequential TaskSpec.hold_s = 3.0 s holds @ 20 Hz = 540 physics ticks.
MIN_STRICT_DWELL_STEPS_20HZ: int = 180
# Minimum consecutive 20 Hz pre-step snapshots covered by 180 consecutive 60 Hz ticks.
MIN_STAGE_HOLD_SNAPSHOTS_20HZ: int = 59
STRICT_REQUIRED_FLAGS: tuple[str, ...] = ("pickup", "lift", "handover", "placement")
RELAXED_REQUIRED_FLAGS: tuple[str, ...] = (
    "pickup",
    "lift",
    "handover",
    "basket_settled",
    "retreat_bonus",
)
VALID_STAGE1_PHASES: tuple[str, ...] = (
    "approach",
    "pickup",
    "lift",
    "handover",
    "basket_settled",
    "placement_home_settled",
)
TERMINAL_SUCCESS_PHASE: str = "placement_home_settled"
_PHASE_RANK: dict[str, int] = {name: i for i, name in enumerate(VALID_STAGE1_PHASES)}
_ARM_JOINT_INDICES_10: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
_BIN_XY_MIN = np.array([0.27, -0.11], dtype=np.float64)
_BIN_XY_MAX = np.array([0.41, 0.03], dtype=np.float64)


def _load_json_strict(path: Path) -> Any:
    """Parse JSON rejecting duplicate object keys (fail-closed against last-write-wins)."""
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
            obj[k] = v
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dups)

HARDWARE_PROFILES_JSON_PATH: Path = CONFIGS_DIR / "factory" / "hardware_profiles.json"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_ALLOWED_CERT_SOURCES: tuple[str, ...] = (
    "built_in_synthetic_templates",
    "explicit_local_parquet",
    "plan_bundle_bridge",
)
STAGE1_SUPPORTED_TASKS: tuple[str, ...] = (
    "cube_handover_v1",
    "cube_stack_v1",
    "cooperative_stack_native_v0",
    "bimanual_cube_sort_v1",
    "multicolor_cube_sort_v1",
    "cooperative_stack_bimanual_v1",
    "cooperative_stack_bimanual_supported_v0",
)
REQUIRED_STAGE1_NPZ_KEYS: tuple[str, ...] = (
    "q_20hz",
    "qd_20hz",
    "cube_20hz_xyzw",
    "distractors_20hz_xyzw",
    "distractor_slot_names",
    "states_12",
    "states_36",
    "actions_12",
    "actions_delta_12",
    "phases",
    "timestamps",
)
REQUIRED_STAGE1_NPZ_KEYS_MULTI_OBJECT: tuple[str, ...] = (
    "q_20hz",
    "qd_20hz",
    "objects_20hz_xyzw",
    "object_names",
    "states_12",
    "states_36",
    "actions_12",
    "actions_delta_12",
    "phases",
    "timestamps",
)
_DEFAULT_SORT_TARGET_PADS_XY: dict[str, tuple[float, float]] = {
    "LeftTargetPad": (-0.17, -0.02),
    "RightTargetPad": (0.17, -0.02),
}
# 0.5 s @ 20 Hz = 10 ticks, 1.0 s @ 20 Hz = 20 ticks (planned holds are 12 / 12 / 24 ticks).
_TASK_STAGE1_SPECS: dict[str, dict[str, Any]] = {
    "cube_stack_v1": {
        "strict_flags": ("left_pickup_lift", "stacked_on_base", "right_arm_parked", "retreat_home_settled"),
        "phases": ("approach", "left_pickup_lift", "stacked_on_base", "stack_home_settled"),
        "terminal_phase": "stack_home_settled",
        "min_steps_20hz": 40,
        "max_steps_20hz": 750,
        "required_objects": ("RedCube", "BlueBaseBlock"),
        "min_elapsed_s": 2.0,
        "min_dwell_s": {
            "max_lift_dwell_s": 0.5,
            "max_stack_dwell_s": 0.5,
            "max_retreat_dwell_s": 1.0,
        },
        "min_lift_ticks_20hz": 10,
        "min_settle_ticks_20hz": 10,
        "min_retreat_ticks_20hz": 20,
    },
    "cooperative_stack_native_v0": {
        "strict_flags": (
            "right_base_lifted",
            "right_base_placed_settled",
            "right_home_handoff",
            "left_top_lifted",
            "cooperative_stacked_settled",
            "cooperative_stack_home_settled",
            "phase_turn_taking_preserved",
        ),
        "phases": (
            "approach_right",
            "right_base_lifted",
            "right_base_placed_settled",
            "right_home_handoff",
            "left_top_lifted",
            "cooperative_stacked_settled",
            "cooperative_stack_home_settled",
        ),
        "terminal_phase": "cooperative_stack_home_settled",
        "min_steps_20hz": 80,
        "max_steps_20hz": 1500,
        "required_objects": ("RedCube", "BlueBaseBlock"),
        "min_elapsed_s": 4.0,
        "min_dwell_s": {
            "max_right_lift_dwell_s": 0.5,
            "max_right_place_dwell_s": 0.5,
            "max_right_home_handoff_dwell_s": 1.0,
            "max_left_lift_dwell_s": 0.5,
            "max_stack_dwell_s": 0.5,
            "max_retreat_dwell_s": 1.0,
        },
        "min_lift_ticks_20hz": 10,
        "min_settle_ticks_20hz": 10,
        "min_retreat_ticks_20hz": 20,
    },
    "bimanual_cube_sort_v1": {
        "strict_flags": ("left_lifted", "right_lifted", "both_sorted_settled", "both_arms_home_settled"),
        "phases": ("approach", "lifting", "sorted_settled", "sort_home_settled"),
        "terminal_phase": "sort_home_settled",
        "min_steps_20hz": 40,
        "max_steps_20hz": 650,
        "required_objects": ("RedCubeLeft", "BlueCubeRight"),
        "min_elapsed_s": 2.0,
        "min_dwell_s": {
            "max_left_lift_dwell_s": 0.5,
            "max_right_lift_dwell_s": 0.5,
            "max_sorted_dwell_s": 0.5,
            "max_retreat_dwell_s": 1.0,
        },
        "min_lift_ticks_20hz": 10,
        "min_settle_ticks_20hz": 10,
        "min_retreat_ticks_20hz": 20,
    },
    "multicolor_cube_sort_v1": {
        "strict_flags": (
            "left_bilateral_grasp_verified",
            "right_bilateral_grasp_verified",
            "cross_arm_handover_verified",
            "all_cubes_lifted",
            "all_cubes_sorted_settled",
            "both_arms_home_settled",
            "distractors_clean",
            "zero_wrong_bin",
        ),
        "phases": (
            "approach",
            "sorting_active",
            "post_handover_sorting",
            "all_cubes_sorted_settled",
            "multicolor_sort_home_settled",
        ),
        "terminal_phase": "multicolor_sort_home_settled",
        "min_steps_20hz": 60,
        "max_steps_20hz": 2200,
        "required_objects": ("RedCube", "BlueCube", "GreenCube", "Distractor0", "Distractor1", "Distractor2"),
        "min_elapsed_s": 2.0,
        "min_dwell_s": {
            "max_sorted_dwell_s": 0.5,
            "max_retreat_dwell_s": 1.0,
        },
        "min_lift_ticks_20hz": 6,
        "min_settle_ticks_20hz": 10,
        "min_retreat_ticks_20hz": 20,
    },
    "cooperative_stack_bimanual_v1": {
        "strict_flags": (
            "stage1_right_base_lifted",
            "stage1_base_placed_settled",
            "stage1_left_mid_prestaged",
            "stage1_concurrent_motion",
            "boundary1_base_settled",
            "stage2_mid_stacked_settled",
            "stage2_right_top_prestaged",
            "stage2_concurrent_motion",
            "boundary2_mid_settled",
            "tower3_stacked_settled",
            "tower3_home_settled",
        ),
        "phases": (
            "approach_stage1",
            "stage1_concurrent_active",
            "stage1_base_placed_settled",
            "boundary1_base_settled",
            "stage2_mid_stacked_settled",
            "boundary2_mid_settled",
            "tower3_stacked_settled",
            "tower3_home_settled",
        ),
        "terminal_phase": "tower3_home_settled",
        "min_steps_20hz": 60,
        "max_steps_20hz": 1800,
        "required_objects": ("BlueBaseBlock", "RedCubeMid", "GreenCubeTop"),
        "min_elapsed_s": 3.0,
        "min_dwell_s": {},
        "min_lift_ticks_20hz": 10,
        "min_settle_ticks_20hz": 10,
        "min_retreat_ticks_20hz": 20,
    },
}


_TASK_STAGE1_SPECS["cooperative_stack_bimanual_supported_v0"] = {**_TASK_STAGE1_SPECS["cooperative_stack_bimanual_v1"], "max_steps_20hz": 2100}


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_strict_nonneg_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0


def _is_strict_pos_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0.0


def _is_valid_sha256(val: Any) -> bool:
    if not isinstance(val, str) or not _HEX64_RE.fullmatch(val):
        return False
    return len(set(val)) > 1


def _find_first_true_run(mask: np.ndarray, min_len: int, start_idx: int = 0) -> tuple[int, int] | None:
    """Return ``(run_start, run_start + min_len)`` for the first contiguous True run >= ``min_len``."""
    cur_start: int | None = None
    cur_len = 0
    for idx in range(int(start_idx), int(mask.shape[0])):
        if bool(mask[idx]):
            if cur_start is None:
                cur_start = idx
                cur_len = 1
            else:
                cur_len += 1
            if cur_len >= int(min_len):
                return cur_start, cur_start + int(min_len)
        else:
            cur_start = None
            cur_len = 0
    return None


def _normalize_sort_target_pads_xy(raw_pads: Any) -> dict[str, tuple[float, float]]:
    if raw_pads is None:
        return dict(_DEFAULT_SORT_TARGET_PADS_XY)
    if not isinstance(raw_pads, Mapping) or set(raw_pads.keys()) != set(_DEFAULT_SORT_TARGET_PADS_XY.keys()):
        raise ValueError(
            f"target_pads_xy must map exact keys {sorted(_DEFAULT_SORT_TARGET_PADS_XY.keys())}, got {raw_pads!r}"
        )
    out: dict[str, tuple[float, float]] = {}
    for k, v in raw_pads.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"target_pads_xy[{k!r}] must be a 2-element [x, y] coordinate")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in v):
            raise ValueError(f"target_pads_xy[{k!r}] entries must be finite numbers")
        out[str(k)] = (float(v[0]), float(v[1]))
    return out


def _verify_stage1_cert_npz(
    npz_path: Path,
    *,
    expected_sha256: str,
    expected_steps: int,
    expected_control_hz: int = M16_CONTROL_HZ,
    task_id: str = "cube_handover_v1",
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    target_pads_xy: Mapping[str, Sequence[float]] | None = None,
    coop_expectation: Mapping[str, Any] | None = None,
    expected_objects: Sequence[str] | None = None,
    expected_phases: Sequence[str] | None = None,
    task_eval_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if task_id not in STAGE1_SUPPORTED_TASKS:
        raise ValueError(
            f"Task {task_id!r} is NOT supported by rigid Stage 1 NPZ verification "
            f"(supported: {list(STAGE1_SUPPORTED_TASKS)})"
        )
    if not npz_path.is_file() or npz_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Certified NPZ missing or empty: {npz_path}")
    actual_sha = sha256_file(npz_path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"Certified NPZ SHA-256 mismatch for {npz_path.name}: expected {expected_sha256}, got {actual_sha}"
        )
    if not zipfile.is_zipfile(npz_path):
        raise ValueError(f"Certified NPZ {npz_path.name} is not a valid NPZ archive (not a zip file)")
    if task_id == "cube_handover_v1":
        required_keys = REQUIRED_STAGE1_NPZ_KEYS
    elif task_id == "cooperative_stack_native_v0":
        required_keys = REQUIRED_STAGE1_NPZ_KEYS_MULTI_OBJECT + (
            "replan_boundary_tick",
            "replan_boundary_t_s",
            "replan_boundary_base_state_xyzw",
            "replan_boundary_red_state_xyzw",
            "replan_boundary_q_12",
            "replan_boundary_forces",
            "phase2_replanned_actions_12_f64",
        )
    elif task_id == "cooperative_stack_bimanual_supported_v0":
        required_keys = REQUIRED_STAGE1_NPZ_KEYS_MULTI_OBJECT + ("supported_certificate_schema","supported_support_boundary_tick","supported_support_boundary_q_12","supported_support_boundary_green_state_xyzw","supported_support_meta_json","supported_support_frames_json","supported_donor_actions_12_f64","supported_receiver_actions_12_f64","supported_top_actions_12_f64")
    elif task_id == "cooperative_stack_bimanual_v1":
        required_keys = REQUIRED_STAGE1_NPZ_KEYS_MULTI_OBJECT + (
            "replan1_boundary_tick",
            "replan1_boundary_t_s",
            "replan1_boundary_base_state_xyzw",
            "replan1_boundary_q_12",
            "replan1_boundary_forces",
            "phase2_replanned_actions_12_f64",
            "replan2_boundary_tick",
            "replan2_boundary_t_s",
            "replan2_boundary_base_state_xyzw",
            "replan2_boundary_mid_state_xyzw",
            "replan2_boundary_q_12",
            "replan2_boundary_forces",
            "phase3_replanned_actions_12_f64",
        )
    else:
        required_keys = REQUIRED_STAGE1_NPZ_KEYS_MULTI_OBJECT
    try:
        with np.load(npz_path, allow_pickle=False) as arc:
            arc_files = list(arc.files)
            if len(arc_files) != len(set(arc_files)):
                raise ValueError(f"Certified NPZ {npz_path.name} contains duplicate ZIP member names")
            files = set(arc_files)
            missing = sorted(set(required_keys) - files)
            if missing:
                raise ValueError(f"Certified NPZ {npz_path.name} missing required Stage 1 keys for {task_id}: {missing}")
            data = {k: arc[k] for k in required_keys}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Certified NPZ {npz_path.name} is not a valid uncompressed/compressed NPZ archive: {exc}") from exc

    t_steps = int(expected_steps)
    for k in ("q_20hz", "qd_20hz", "states_12", "actions_12", "actions_delta_12"):
        arr = np.asarray(data[k])
        if arr.ndim != 2 or arr.shape != (t_steps, 12):
            raise ValueError(f"Certified NPZ {npz_path.name}[{k}] shape {arr.shape} != ({t_steps}, 12)")
        if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
            raise ValueError(f"Certified NPZ {npz_path.name}[{k}] must be finite numeric")
    s36 = np.asarray(data["states_36"])
    if s36.ndim != 2 or s36.shape != (t_steps, 36) or not np.issubdtype(s36.dtype, np.number) or not np.isfinite(s36).all():
        raise ValueError(f"Certified NPZ {npz_path.name}[states_36] invalid shape/values: {s36.shape}")

    n_distractors = 0
    if task_id == "cube_handover_v1":
        cube = np.asarray(data["cube_20hz_xyzw"], dtype=np.float64)
        if cube.ndim != 2 or cube.shape != (t_steps, 13) or not np.isfinite(cube).all():
            raise ValueError(f"Certified NPZ {npz_path.name}[cube_20hz_xyzw] invalid shape/values: {cube.shape}")
        dist = np.asarray(data["distractors_20hz_xyzw"])
        slots = np.asarray(data["distractor_slot_names"])
        if dist.ndim != 3 or dist.shape[0] != t_steps or dist.shape[1] < 1 or dist.shape[2] != 7:
            raise ValueError(f"Certified NPZ {npz_path.name}[distractors_20hz_xyzw] invalid shape: {dist.shape}")
        if not np.issubdtype(dist.dtype, np.number) or not np.isfinite(dist).all():
            raise ValueError(f"Certified NPZ {npz_path.name}[distractors_20hz_xyzw] contains non-finite values")
        if slots.ndim != 1 or slots.shape[0] != dist.shape[1]:
            raise ValueError(f"Certified NPZ {npz_path.name}[distractor_slot_names] shape {slots.shape} != ({dist.shape[1]},)")
        slot_strs = [str(x).strip() for x in slots.tolist()]
        if any(not s for s in slot_strs) or len(set(slot_strs)) != len(slot_strs):
            raise ValueError(f"Certified NPZ {npz_path.name}[distractor_slot_names] must be unique non-empty strings")
        n_distractors = int(dist.shape[1])

    phases = np.asarray(data["phases"])
    if phases.ndim != 1 or phases.shape != (t_steps,):
        raise ValueError(f"Certified NPZ {npz_path.name}[phases] shape {phases.shape} != ({t_steps},)")
    phase_strs = [str(x).strip() for x in phases.tolist()]
    if any(not s for s in phase_strs):
        raise ValueError(f"Certified NPZ {npz_path.name}[phases] contains empty phase labels")
    ts = np.asarray(data["timestamps"], dtype=np.float64)
    if ts.ndim != 1 or ts.shape != (t_steps,) or not np.isfinite(ts).all():
        raise ValueError(f"Certified NPZ {npz_path.name}[timestamps] invalid shape/values: {ts.shape}")
    if abs(float(ts[0])) > 1e-5:
        raise ValueError(f"Certified NPZ {npz_path.name}[timestamps] must start at 0.0, got {ts[0]}")
    expected_ts = np.arange(t_steps, dtype=np.float64) / float(expected_control_hz)
    max_ts_err = float(np.max(np.abs(ts - expected_ts)))
    if max_ts_err > 1e-4:
        raise ValueError(f"Certified NPZ {npz_path.name}[timestamps] drift {max_ts_err:.6f}s > 1e-4s")

    q_arr = np.asarray(data["q_20hz"], dtype=np.float64)
    qd_arr = np.asarray(data["qd_20hz"], dtype=np.float64)
    q_match = float(np.max(np.abs(np.asarray(data["states_12"], dtype=np.float64) - q_arr)))
    if q_match > 1e-5:
        raise ValueError(f"Certified NPZ {npz_path.name} states_12 != q_20hz (max err {q_match:.3e})")
    max_abs_act = float(np.max(np.abs(np.asarray(data["actions_12"], dtype=np.float64))))
    if max_abs_act > 4.0:
        raise ValueError(f"Certified NPZ {npz_path.name} actions_12 magnitude {max_abs_act:.3f} exceeds radian safety cap 4.0")

    causality = check_state_36d_causality_arrays(
        states_12=data["states_12"],
        states_36=data["states_36"],
        actions_12=data["actions_12"],
    )
    if causality["same_tick_leak_detected"] or not causality["causal_prev_action_verified"]:
        raise ValueError(
            f"Certified NPZ {npz_path.name} failed causal 36D audit: {causality}"
        )

    if task_id == "cube_handover_v1":
        cube = np.asarray(data["cube_20hz_xyzw"], dtype=np.float64)
        home_pose_preset = build_contract_for_profile(environment_profile).home_pose_preset
        home_q_2x5 = home_pose_q_2x6(home_pose_preset)[:, :5]
        home_q_10 = home_q_2x5.reshape(10)
        strict_max_steps = int(resolve_home_timing_profile(home_pose_preset)["strict_max_steps"])
        if not (MIN_STRICT_DWELL_STEPS_20HZ <= t_steps <= strict_max_steps):
            raise ValueError(
                f"Certified NPZ {npz_path.name} step count {t_steps} outside physically possible "
                f"cube_handover_v1 dwell/horizon range [{MIN_STRICT_DWELL_STEPS_20HZ}, {strict_max_steps}]"
            )
        min_last_ts = float(MIN_STRICT_DWELL_STEPS_20HZ - 1) / float(expected_control_hz) - 1e-4
        if float(ts[-1]) < min_last_ts:
            raise ValueError(
                f"Certified NPZ {npz_path.name} terminal timestamp {ts[-1]:.4f}s < required {min_last_ts:.4f}s"
            )

        emb = canonical_so101_embodiment(home_pose_preset=home_pose_preset)
        limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)
        if np.any(q_arr < limits[:, 0] - 0.002) or np.any(q_arr > limits[:, 1] + 0.002):
            raise ValueError(f"Certified NPZ {npz_path.name}[q_20hz] violates calibrated SO-101 joint position limits")
        max_qd = float(np.max(np.abs(qd_arr)))
        if max_qd > float(STRICT_SPEED_LIMIT_RAD_S) + 0.05:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[qd_20hz] peak speed {max_qd:.4f} > {float(STRICT_SPEED_LIMIT_RAD_S) + 0.05:.4f} rad/s"
            )

        q_norms = np.linalg.norm(cube[:, 3:7], axis=1)
        if float(np.max(np.abs(q_norms - 1.0))) > 1e-3:
            raise ValueError(f"Certified NPZ {npz_path.name}[cube_20hz_xyzw] contains non-unit quaternion(s)")
        if float(np.min(cube[:, 2])) < -0.02:
            raise ValueError(f"Certified NPZ {npz_path.name}[cube_20hz_xyzw] shows cube fell off table (z < -0.02)")

        # t=0 reset bounds matching HomePoseTaskEvaluator.reset().
        arm_idx = list(_ARM_JOINT_INDICES_10)
        q_arm = q_arr[:, arm_idx]
        if float(np.max(np.abs(q_arm[0] - home_q_10))) > np.deg2rad(1.0) + 1e-4:
            raise ValueError(f"Certified NPZ {npz_path.name} t=0 arm pose exceeds 1.0 deg reset tolerance from {home_pose_preset}")
        if float(np.max(np.abs(qd_arr[0]))) > 0.025 + 1e-4:
            raise ValueError(f"Certified NPZ {npz_path.name} t=0 joint velocity exceeds 0.025 rad/s reset tolerance")
        if float(np.linalg.norm(cube[0, 7:10])) > 0.025 + 1e-4:
            raise ValueError(f"Certified NPZ {npz_path.name} t=0 cube linear velocity exceeds 0.025 m/s reset tolerance")
        if float(np.linalg.norm(cube[0, 10:13])) > 0.1 + 1e-4:
            raise ValueError(f"Certified NPZ {npz_path.name} t=0 cube angular velocity exceeds 0.1 rad/s reset tolerance")

        # Validate strictly monotonic known stage phase labels & terminal success phase.
        prev_rank = -1
        for i_ph, ph in enumerate(phase_strs):
            if ph not in _PHASE_RANK:
                raise ValueError(
                    f"Certified NPZ {npz_path.name}[phases][{i_ph}] invalid phase {ph!r}; expected one of {list(VALID_STAGE1_PHASES)}"
                )
            cur_rank = _PHASE_RANK[ph]
            if cur_rank < prev_rank:
                raise ValueError(
                    f"Certified NPZ {npz_path.name}[phases] regressed at tick {i_ph}: {phase_strs[i_ph - 1]!r} -> {ph!r}"
                )
            prev_rank = cur_rank
        if phase_strs[-1] != TERMINAL_SUCCESS_PHASE:
            raise ValueError(
                f"Certified NPZ {npz_path.name} terminal phase {phase_strs[-1]!r} != {TERMINAL_SUCCESS_PHASE!r}"
            )

        # Sequential physical dwell states (>= 59 consecutive 20 Hz ticks each): lift -> handover -> placement+retreat.
        lift_mask = cube[:, 2] >= 0.06
        lift_run = _find_first_true_run(lift_mask, MIN_STAGE_HOLD_SNAPSHOTS_20HZ, start_idx=0)
        if lift_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks physically possible lift dwell "
                f"(>= {MIN_STAGE_HOLD_SNAPSHOTS_20HZ} consecutive 20 Hz ticks with cube z >= 0.06 m)"
            )
        ho_mask = cube[:, 2] >= 0.15
        ho_run = _find_first_true_run(ho_mask, MIN_STAGE_HOLD_SNAPSHOTS_20HZ, start_idx=lift_run[1])
        if ho_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks physically possible handover dwell after lift "
                f"(>= {MIN_STAGE_HOLD_SNAPSHOTS_20HZ} consecutive 20 Hz ticks with cube z >= 0.15 m)"
            )

        rot_mats = Rotation.from_quat(cube[:, 3:7]).as_matrix()
        verts = np.einsum("cj,tkj->tck", CORNERS, rot_mats) + cube[:, None, :3]
        xy_ok = np.all(verts[:, :, :2].min(axis=1) >= _BIN_XY_MIN, axis=1) & np.all(
            verts[:, :, :2].max(axis=1) <= _BIN_XY_MAX, axis=1
        )
        z_ok = (verts[:, :, 2].min(axis=1) >= 0.009) & (verts[:, :, 2].max(axis=1) <= 0.085)
        vel_ok = (np.linalg.norm(cube[:, 7:10], axis=1) < 0.01) & (np.linalg.norm(cube[:, 10:13], axis=1) < 0.1)
        home_ok = np.max(np.abs(q_arm - home_q_10[None, :]), axis=1) < np.deg2rad(STRICT_HOME_TOL_DEG)
        place_retreat_mask = xy_ok & z_ok & vel_ok & home_ok
        place_run = _find_first_true_run(place_retreat_mask, MIN_STAGE_HOLD_SNAPSHOTS_20HZ, start_idx=ho_run[1])
        if place_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks physically possible basket containment + resting + home-retreat "
                f"dwell after handover (>= {MIN_STAGE_HOLD_SNAPSHOTS_20HZ} consecutive 20 Hz ticks)"
            )
        if not bool(place_retreat_mask[-1]):
            raise ValueError(
                f"Certified NPZ {npz_path.name} terminal tick does not satisfy basket containment, "
                f"resting velocity, and home retreat (< {STRICT_HOME_TOL_DEG} deg)"
            )
        return {"sha256": actual_sha, "steps": t_steps, "n_distractors": n_distractors}

    # Multi-object rigid task NPZ checks (cube_stack_v1 / bimanual_cube_sort_v1).
    tspec = _TASK_STAGE1_SPECS[task_id]
    min_steps = int(tspec["min_steps_20hz"])
    max_steps = int(tspec["max_steps_20hz"])
    if not (min_steps <= t_steps <= max_steps):
        raise ValueError(
            f"Certified NPZ {npz_path.name} step count {t_steps} outside {task_id} range [{min_steps}, {max_steps}]"
        )
    min_last_ts = float(min_steps - 1) / float(expected_control_hz) - 1e-4
    if float(ts[-1]) < min_last_ts:
        raise ValueError(
            f"Certified NPZ {npz_path.name} terminal timestamp {ts[-1]:.4f}s < required {min_last_ts:.4f}s"
        )

    objs = np.asarray(data["objects_20hz_xyzw"], dtype=np.float64)
    obj_names_arr = np.asarray(data["object_names"])
    req_objs = tuple(str(x) for x in expected_objects) if expected_objects is not None else tuple(tspec["required_objects"])
    if objs.ndim != 3 or objs.shape != (t_steps, len(req_objs), 13) or not np.isfinite(objs).all():
        raise ValueError(
            f"Certified NPZ {npz_path.name}[objects_20hz_xyzw] shape {objs.shape} != ({t_steps}, {len(req_objs)}, 13) or non-finite"
        )
    if obj_names_arr.ndim != 1 or obj_names_arr.shape[0] != len(req_objs):
        raise ValueError(f"Certified NPZ {npz_path.name}[object_names] shape {obj_names_arr.shape} != ({len(req_objs)},)")
    obj_names = tuple(str(x).strip() for x in obj_names_arr.tolist())
    if obj_names != req_objs:
        raise ValueError(
            f"Certified NPZ {npz_path.name}[object_names]={list(obj_names)} != required {list(req_objs)}"
        )

    home_pose_preset = build_contract_for_profile(environment_profile).home_pose_preset
    home_q_2x5 = home_pose_q_2x6(home_pose_preset)[:, :5]
    home_q_10 = home_q_2x5.reshape(10)
    emb = canonical_so101_embodiment(home_pose_preset=home_pose_preset)
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)
    if np.any(q_arr < limits[:, 0] - 0.002) or np.any(q_arr > limits[:, 1] + 0.002):
        raise ValueError(f"Certified NPZ {npz_path.name}[q_20hz] violates calibrated SO-101 joint position limits")
    max_qd = float(np.max(np.abs(qd_arr)))
    if max_qd > float(STRICT_SPEED_LIMIT_RAD_S) + 0.05:
        raise ValueError(
            f"Certified NPZ {npz_path.name}[qd_20hz] peak speed {max_qd:.4f} > {float(STRICT_SPEED_LIMIT_RAD_S) + 0.05:.4f} rad/s"
        )

    for oi, oname in enumerate(obj_names):
        q_norms = np.linalg.norm(objs[:, oi, 3:7], axis=1)
        if float(np.max(np.abs(q_norms - 1.0))) > 1e-3:
            raise ValueError(f"Certified NPZ {npz_path.name}[{oname}] contains non-unit quaternion(s)")
        if float(np.min(objs[:, oi, 2])) < -0.02:
            raise ValueError(f"Certified NPZ {npz_path.name}[{oname}] fell off table (z < -0.02)")
        if float(np.linalg.norm(objs[0, oi, 7:10])) > 0.025 + 1e-4:
            raise ValueError(f"Certified NPZ {npz_path.name} t=0 {oname} linear velocity exceeds 0.025 m/s")
        if float(np.linalg.norm(objs[0, oi, 10:13])) > 0.1 + 1e-4:
            raise ValueError(f"Certified NPZ {npz_path.name} t=0 {oname} angular velocity exceeds 0.1 rad/s")

    arm_idx = list(_ARM_JOINT_INDICES_10)
    q_arm = q_arr[:, arm_idx]
    if float(np.max(np.abs(q_arm[0] - home_q_10))) > np.deg2rad(1.0) + 1e-4:
        raise ValueError(f"Certified NPZ {npz_path.name} t=0 arm pose exceeds 1.0 deg reset tolerance from {home_pose_preset}")
    if float(np.max(np.abs(qd_arr[0]))) > 0.025 + 1e-4:
        raise ValueError(f"Certified NPZ {npz_path.name} t=0 joint velocity exceeds 0.025 rad/s reset tolerance")

    valid_phases = tuple(str(x) for x in expected_phases) if expected_phases is not None else tuple(tspec["phases"])
    phase_rank = {name: i for i, name in enumerate(valid_phases)}
    prev_rank = -1
    for i_ph, ph in enumerate(phase_strs):
        if ph not in phase_rank:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[phases][{i_ph}] invalid phase {ph!r} for {task_id}; "
                f"expected one of {list(valid_phases)}"
            )
        cur_rank = phase_rank[ph]
        if cur_rank < prev_rank:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[phases] regressed at tick {i_ph}: {phase_strs[i_ph - 1]!r} -> {ph!r}"
            )
        prev_rank = cur_rank
    term_phase = str(tspec["terminal_phase"])
    if phase_strs[-1] != term_phase:
        raise ValueError(f"Certified NPZ {npz_path.name} terminal phase {phase_strs[-1]!r} != {term_phase!r}")

    lift_ticks = int(tspec["min_lift_ticks_20hz"])
    settle_ticks = int(tspec["min_settle_ticks_20hz"])
    retreat_ticks = int(tspec["min_retreat_ticks_20hz"])
    home_ok = np.max(np.abs(q_arm - home_q_10[None, :]), axis=1) < np.deg2rad(STRICT_HOME_TOL_DEG)

    if task_id == "cube_stack_v1":
        red = objs[:, 0, :]
        base = objs[:, 1, :]
        right_drift_deg = float(np.degrees(np.max(np.abs(q_arm[:, 5:10] - home_q_10[None, 5:10]))))
        if right_drift_deg >= float(STRICT_HOME_TOL_DEG):
            raise ValueError(
                f"Certified NPZ {npz_path.name} right arm drifted {right_drift_deg:.3f} deg "
                f">= {STRICT_HOME_TOL_DEG} deg during left-only cube_stack_v1"
            )
        base_drift_m = float(np.max(np.linalg.norm(base[:, :2] - base[0:1, :2], axis=1)))
        if base_drift_m > 0.025:
            raise ValueError(
                f"Certified NPZ {npz_path.name} BlueBaseBlock drifted {base_drift_m:.4f} m > 0.025 m"
            )
        base_rots = Rotation.from_quat(base[:, 3:7]).as_matrix()
        base_tilt_deg = float(np.max(np.degrees(np.arccos(np.clip(base_rots[:, 2, 2], -1.0, 1.0)))))
        if base_tilt_deg > 15.0:
            raise ValueError(
                f"Certified NPZ {npz_path.name} BlueBaseBlock tilted {base_tilt_deg:.2f} deg > 15.0 deg"
            )
        lift_run = _find_first_true_run(red[:, 2] >= 0.060, lift_ticks, start_idx=0)
        if lift_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {lift_ticks} consecutive 20 Hz ticks with RedCube z >= 0.060 m"
            )
        xy_err = np.linalg.norm(red[:, :2] - base[:, :2], axis=1)
        dz = red[:, 2] - base[:, 2]
        vel_rest = (
            (np.linalg.norm(red[:, 7:10], axis=1) < 0.015)
            & (np.linalg.norm(red[:, 10:13], axis=1) < 0.15)
            & (np.linalg.norm(base[:, 7:10], axis=1) < 0.015)
            & (np.linalg.norm(base[:, 10:13], axis=1) < 0.15)
        )
        red_rots = Rotation.from_quat(red[:, 3:7]).as_matrix()
        red_tilt_deg = np.degrees(np.arccos(np.clip(red_rots[:, 2, 2], -1.0, 1.0)))
        stacked_mask = (xy_err <= 0.018) & (dz >= 0.036) & (dz <= 0.045) & (red_tilt_deg <= 15.0) & vel_rest
        stack_run = _find_first_true_run(stacked_mask, settle_ticks, start_idx=lift_run[1])
        if stack_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {settle_ticks} consecutive 20 Hz stacked-and-resting ticks after lift"
            )
        retreat_mask = stacked_mask & home_ok
        if retreat_mask.shape[0] < retreat_ticks or not bool(np.all(retreat_mask[-retreat_ticks:])):
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {retreat_ticks} consecutive terminal stacked+home ticks ending on tick -1"
            )
    elif task_id == "cooperative_stack_native_v0":
        red = objs[:, 0, :]
        base = objs[:, 1, :]
        try:
            handoff_idx = phase_strs.index("right_home_handoff")
        except ValueError as exc:
            raise ValueError(f"Certified NPZ {npz_path.name} missing 'right_home_handoff' phase") from exc
        if handoff_idx <= 0:
            raise ValueError(f"Certified NPZ {npz_path.name} invalid right_home_handoff index {handoff_idx}")
        last_handoff_idx = len(phase_strs) - 1 - phase_strs[::-1].index("right_home_handoff")
        left_p1_drift_deg = float(np.degrees(np.max(np.abs(q_arm[:handoff_idx, 0:5] - home_q_10[None, 0:5]))))
        if left_p1_drift_deg >= float(STRICT_HOME_TOL_DEG):
            raise ValueError(
                f"Certified NPZ {npz_path.name} left arm drifted {left_p1_drift_deg:.3f} deg >= {STRICT_HOME_TOL_DEG} deg during Phase 1"
            )
        right_p2_drift_deg = float(np.degrees(np.max(np.abs(q_arm[handoff_idx:, 5:10] - home_q_10[None, 5:10]))))
        if right_p2_drift_deg >= float(STRICT_HOME_TOL_DEG):
            raise ValueError(
                f"Certified NPZ {npz_path.name} right arm drifted {right_p2_drift_deg:.3f} deg >= {STRICT_HOME_TOL_DEG} deg during Phase 2"
            )
        base_rots = Rotation.from_quat(base[:, 3:7]).as_matrix()
        base_tilt_deg = np.degrees(np.arccos(np.clip(base_rots[:, 2, 2], -1.0, 1.0)))
        red_rots = Rotation.from_quat(red[:, 3:7]).as_matrix()
        red_tilt_deg = np.degrees(np.arccos(np.clip(red_rots[:, 2, 2], -1.0, 1.0)))
        base_rest = (np.linalg.norm(base[:, 7:10], axis=1) < 0.015) & (np.linalg.norm(base[:, 10:13], axis=1) < 0.15)
        r_lift_run = _find_first_true_run(base[:handoff_idx, 2] >= 0.060, lift_ticks, start_idx=0)
        if r_lift_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {lift_ticks} consecutive Phase-1 BlueBaseBlock lift ticks"
            )
        base_settled_all = (
            (base[:, 2] >= 0.017)
            & (base[:, 2] <= 0.023)
            & (base_tilt_deg <= 15.0)
            & base_rest
        )
        r_place_run = _find_first_true_run(base_settled_all[:handoff_idx + 1], settle_ticks, start_idx=r_lift_run[1])
        if r_place_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {settle_ticks} consecutive Phase-1 BlueBaseBlock settled ticks"
            )
        # Allow live 60 Hz pre-step sampling off-by-one while requiring home_ok at handoff_idx
        # and >= retreat_ticks consecutive settled+home ticks across right_home_handoff.
        if not bool(home_ok[handoff_idx]):
            raise ValueError(
                f"Certified NPZ {npz_path.name} arms are not home at right_home_handoff tick {handoff_idx}"
            )
        handoff_run = _find_first_true_run(
            (base_settled_all & home_ok)[:last_handoff_idx + 1], retreat_ticks, start_idx=r_place_run[1]
        )
        if handoff_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {retreat_ticks} consecutive settled+home ticks across right_home_handoff"
            )
        handoff_xy = base[handoff_idx : handoff_idx + 1, :2]
        base_p2_drift = float(np.max(np.linalg.norm(base[handoff_idx:, :2] - handoff_xy, axis=1)))
        if base_p2_drift > 0.025:
            raise ValueError(
                f"Certified NPZ {npz_path.name} BlueBaseBlock drifted {base_p2_drift:.4f} m > 0.025 m during Phase 2"
            )
        if float(np.max(base_tilt_deg[handoff_idx:])) > 15.0:
            raise ValueError(
                f"Certified NPZ {npz_path.name} BlueBaseBlock tilted > 15.0 deg during Phase 2"
            )
        l_lift_run = _find_first_true_run(red[:, 2] >= 0.060, lift_ticks, start_idx=handoff_idx)
        if l_lift_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {lift_ticks} consecutive Phase-2 RedCube lift ticks"
            )
        xy_err = np.linalg.norm(red[:, :2] - base[:, :2], axis=1)
        dz = red[:, 2] - base[:, 2]
        vel_rest = base_rest & (np.linalg.norm(red[:, 7:10], axis=1) < 0.015) & (np.linalg.norm(red[:, 10:13], axis=1) < 0.15)
        stacked_mask = (xy_err <= 0.018) & (dz >= 0.036) & (dz <= 0.045) & (red_tilt_deg <= 15.0) & vel_rest
        stack_run = _find_first_true_run(stacked_mask, settle_ticks, start_idx=l_lift_run[1])
        if stack_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {settle_ticks} consecutive Phase-2 stacked-and-resting ticks after lift"
            )
        retreat_mask = stacked_mask & home_ok
        if retreat_mask.shape[0] < retreat_ticks or not bool(np.all(retreat_mask[-retreat_ticks:])):
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {retreat_ticks} consecutive terminal stacked+home ticks ending on tick -1"
            )
        if coop_expectation is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} missing required cooperative replan expectation for parity audit"
            )
        from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256
        from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds

        mb_obj = coop_expectation["measured_base_state"]
        exp_bt = int(coop_expectation["replan_boundary_tick"])
        exp_p2_ticks = int(coop_expectation["phase2_ticks"])
        exp_p2_sha = str(coop_expectation["phase2_motion_sha256"])

        bt_arr = np.asarray(data["replan_boundary_tick"])
        if bt_arr.ndim != 0 or bt_arr.dtype != np.int64 or int(bt_arr.item()) != exp_bt:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_tick] mismatch: got {bt_arr!r} (dtype={bt_arr.dtype}), expected int64 {exp_bt}"
            )
        if not (handoff_idx <= exp_bt <= last_handoff_idx) or phase_strs[exp_bt] != "right_home_handoff":
            raise ValueError(
                f"Certified NPZ {npz_path.name} replan_boundary_tick={exp_bt} outside right_home_handoff window [{handoff_idx}, {last_handoff_idx}]"
            )
        if exp_bt + exp_p2_ticks != t_steps:
            raise ValueError(
                f"Certified NPZ {npz_path.name} replan_boundary_tick ({exp_bt}) + phase2_ticks ({exp_p2_ticks}) != steps ({t_steps})"
            )

        t_arr = np.asarray(data["replan_boundary_t_s"])
        if t_arr.ndim != 0 or t_arr.dtype != np.float64 or not math.isfinite(float(t_arr.item())):
            raise ValueError(f"Certified NPZ {npz_path.name}[replan_boundary_t_s] must be finite float64 scalar")
        bt_t_s = float(t_arr.item())
        if abs(bt_t_s - float(ts[exp_bt])) > 1e-4 or abs(bt_t_s - float(mb_obj.t_s)) > 1e-5:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_t_s]={bt_t_s} mismatches ts[{exp_bt}]={float(ts[exp_bt])} or handoff t_s={float(mb_obj.t_s)}"
            )

        b_arr = np.asarray(data["replan_boundary_base_state_xyzw"])
        if b_arr.ndim != 1 or b_arr.shape != (13,) or b_arr.dtype != np.float64 or not np.isfinite(b_arr).all():
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_base_state_xyzw] must be finite float64 shape (13,)"
            )
        exp_base_13 = np.array(
            [*mb_obj.base_pose_xyzw, *mb_obj.base_lin_vel_mps, *mb_obj.base_ang_vel_rad_s],
            dtype=np.float64,
        )
        if float(np.max(np.abs(b_arr - exp_base_13))) > 1e-6:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_base_state_xyzw] mismatches measured_base_handoff"
            )
        if float(np.max(np.abs(b_arr.astype(np.float32) - base[exp_bt].astype(np.float32)))) > 1e-5:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_base_state_xyzw] mismatches objects_20hz_xyzw[{exp_bt}, BlueBaseBlock]"
            )

        r_arr = np.asarray(data["replan_boundary_red_state_xyzw"])
        if r_arr.ndim != 1 or r_arr.shape != (13,) or r_arr.dtype != np.float64 or not np.isfinite(r_arr).all():
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_red_state_xyzw] must be finite float64 shape (13,)"
            )
        if float(np.max(np.abs(r_arr.astype(np.float32) - red[exp_bt].astype(np.float32)))) > 1e-5:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_red_state_xyzw] mismatches objects_20hz_xyzw[{exp_bt}, RedCube]"
            )
        if abs(float(np.linalg.norm(r_arr[3:7])) - 1.0) > 1e-3:
            raise ValueError(f"Certified NPZ {npz_path.name}[replan_boundary_red_state_xyzw] non-unit quaternion")
        r_b_tilt = float(np.degrees(np.arccos(np.clip(Rotation.from_quat(r_arr[3:7]).as_matrix()[2, 2], -1.0, 1.0))))
        if r_b_tilt > 15.0 or float(np.linalg.norm(r_arr[7:10])) >= 0.015 or float(np.linalg.norm(r_arr[10:13])) >= 0.15:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_red_state_xyzw] not resting/upright (tilt={r_b_tilt:.2f} deg)"
            )

        qb_arr = np.asarray(data["replan_boundary_q_12"])
        if qb_arr.ndim != 1 or qb_arr.shape != (12,) or qb_arr.dtype != np.float64 or not np.isfinite(qb_arr).all():
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_q_12] must be finite float64 shape (12,)"
            )
        if float(np.max(np.abs(qb_arr.astype(np.float32) - q_arr[exp_bt].astype(np.float32)))) > 1e-5:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_q_12] mismatches q_20hz[{exp_bt}]"
            )
        left_b_err_deg = float(np.degrees(np.max(np.abs(qb_arr[0:5] - home_q_10[0:5]))))
        right_b_err_deg = float(np.degrees(np.max(np.abs(qb_arr[6:11] - home_q_10[5:10]))))
        if left_b_err_deg >= float(STRICT_HOME_TOL_DEG) or right_b_err_deg >= float(STRICT_HOME_TOL_DEG):
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_q_12] arms not home (L={left_b_err_deg:.3f}, R={right_b_err_deg:.3f})"
            )
        if abs(right_b_err_deg - float(mb_obj.right_home_max_err_deg)) > 1e-3:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_q_12] right_err={right_b_err_deg:.5f} mismatches handoff {mb_obj.right_home_max_err_deg}"
            )
        if left_b_err_deg > float(mb_obj.left_parked_max_drift_deg) + 1e-3:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_q_12] left_err={left_b_err_deg:.5f} > handoff {mb_obj.left_parked_max_drift_deg}"
            )

        f_arr = np.asarray(data["replan_boundary_forces"])
        if f_arr.ndim != 1 or f_arr.shape != (4,) or f_arr.dtype != np.float64 or not np.isfinite(f_arr).all():
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_forces] must be finite float64 shape (4,)"
            )
        if abs(float(f_arr[0]) - float(mb_obj.base_table_force_n)) > 1e-6 or not (0.45 <= float(f_arr[0]) <= 0.95):
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_forces][0] base_table_n mismatch/out-of-range: {f_arr[0]}"
            )
        if abs(float(f_arr[1]) - float(mb_obj.max_gripper_pad_force_n)) > 1e-6 or float(f_arr[1]) >= 0.05:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_forces][1] base_pad_n mismatch/out-of-range: {f_arr[1]}"
            )
        if float(f_arr[2]) >= 0.05:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_forces][2] red_base_n={f_arr[2]} >= 0.05"
            )
        if float(f_arr[3]) < float(STRICT_WRIST_CAM_CLEARANCE_M):
            raise ValueError(
                f"Certified NPZ {npz_path.name}[replan_boundary_forces][3] cam_clr={f_arr[3]} < {STRICT_WRIST_CAM_CLEARANCE_M}"
            )

        p2_arr = np.asarray(data["phase2_replanned_actions_12_f64"])
        if p2_arr.ndim != 2 or p2_arr.shape != (exp_p2_ticks, 12) or p2_arr.dtype != np.float64 or not np.isfinite(p2_arr).all():
            raise ValueError(
                f"Certified NPZ {npz_path.name}[phase2_replanned_actions_12_f64] invalid dtype/shape/values: "
                f"{p2_arr.dtype} {p2_arr.shape} (expected float64 ({exp_p2_ticks}, 12))"
            )
        actual_p2_sha = compute_phase2_tape_sha256(p2_arr)
        if actual_p2_sha != exp_p2_sha:
            raise ValueError(
                f"Certified NPZ {npz_path.name} phase2_motion_sha256 mismatch: actual {actual_p2_sha} != expected {exp_p2_sha}"
            )
        act_suffix = np.asarray(data["actions_12"], dtype=np.float32)[exp_bt:]
        if act_suffix.shape != p2_arr.shape or not np.array_equal(act_suffix, p2_arr.astype(np.float32)):
            raise ValueError(
                f"Certified NPZ {npz_path.name} actions_12[{exp_bt}:] does not match phase2_replanned_actions_12_f64"
            )
        home_12_f64 = np.concatenate([emb.q_home_left_rad, emb.q_home_right_rad]).astype(np.float64)
        if not np.allclose(p2_arr[0], home_12_f64, atol=1e-3) or not np.allclose(p2_arr[-1], home_12_f64, atol=1e-3):
            raise ValueError(
                f"Certified NPZ {npz_path.name}[phase2_replanned_actions_12_f64] does not start/end at folded home"
            )
        if not np.allclose(p2_arr[:, 6:], home_12_f64[None, 6:], atol=1e-3):
            raise ValueError(
                f"Certified NPZ {npz_path.name}[phase2_replanned_actions_12_f64] right arm not parked at folded home"
            )
        if not validate_raw_recovery_action_bounds(p2_arr)["valid"]:
            raise ValueError(
                f"Certified NPZ {npz_path.name}[phase2_replanned_actions_12_f64] violates raw action bounds"
            )
    elif task_id == "bimanual_cube_sort_v1":
        lc = objs[:, 0, :]
        rc = objs[:, 1, :]
        pads = _normalize_sort_target_pads_xy(target_pads_xy)
        l_pad = np.asarray(pads["LeftTargetPad"], dtype=np.float64)
        r_pad = np.asarray(pads["RightTargetPad"], dtype=np.float64)
        l_lift_run = _find_first_true_run(lc[:, 2] >= 0.060, lift_ticks, start_idx=0)
        r_lift_run = _find_first_true_run(rc[:, 2] >= 0.060, lift_ticks, start_idx=0)
        if l_lift_run is None or r_lift_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {lift_ticks} consecutive 20 Hz lift ticks for both cubes"
            )
        after_lifts = max(l_lift_run[1], r_lift_run[1])
        lc_rots = Rotation.from_quat(lc[:, 3:7]).as_matrix()
        rc_rots = Rotation.from_quat(rc[:, 3:7]).as_matrix()
        lc_tilt_deg = np.degrees(np.arccos(np.clip(lc_rots[:, 2, 2], -1.0, 1.0)))
        rc_tilt_deg = np.degrees(np.arccos(np.clip(rc_rots[:, 2, 2], -1.0, 1.0)))
        l_in = (
            np.all(np.abs(lc[:, :2] - l_pad[None, :]) <= 0.050, axis=1)
            & (lc[:, 2] >= 0.022)
            & (lc[:, 2] <= 0.032)
            & (lc_tilt_deg <= 15.0)
        )
        r_in = (
            np.all(np.abs(rc[:, :2] - r_pad[None, :]) <= 0.050, axis=1)
            & (rc[:, 2] >= 0.022)
            & (rc[:, 2] <= 0.032)
            & (rc_tilt_deg <= 15.0)
        )
        vel_rest = (
            (np.linalg.norm(lc[:, 7:10], axis=1) < 0.015)
            & (np.linalg.norm(lc[:, 10:13], axis=1) < 0.15)
            & (np.linalg.norm(rc[:, 7:10], axis=1) < 0.015)
            & (np.linalg.norm(rc[:, 10:13], axis=1) < 0.15)
        )
        sorted_mask = l_in & r_in & vel_rest
        sort_run = _find_first_true_run(sorted_mask, settle_ticks, start_idx=after_lifts)
        if sort_run is None:
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {settle_ticks} consecutive 20 Hz sorted-and-resting ticks after lifts"
            )
        retreat_mask = sorted_mask & home_ok
        if retreat_mask.shape[0] < retreat_ticks or not bool(np.all(retreat_mask[-retreat_ticks:])):
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {retreat_ticks} consecutive terminal sorted+home ticks ending on tick -1"
            )
    elif task_id == "multicolor_cube_sort_v1":
        from .evaluators_multicolor_sort import MulticolorCubeSortEvalSpec, _cube_face_angles_deg

        max_face_tilt = MulticolorCubeSortEvalSpec().cube_max_tilt_deg
        if home_ok.shape[0] < retreat_ticks or not bool(np.all(home_ok[-retreat_ticks:])):
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {retreat_ticks} consecutive terminal folded-home ticks"
            )
        if isinstance(task_eval_summary, Mapping):
            c2b = task_eval_summary.get("color_to_bin")
            bins_xy = task_eval_summary.get("bins_xy_usd")
            if isinstance(c2b, Mapping) and isinstance(bins_xy, Mapping):
                obj_idx_map = {n: idx for idx, n in enumerate(obj_names)}
                for cname, bname in c2b.items():
                    if cname not in obj_idx_map or bname not in bins_xy:
                        raise ValueError(
                            f"Certified NPZ {npz_path.name} missing assigned cube/bin {cname!r}->{bname!r}"
                        )
                    c_end = objs[-1, obj_idx_map[cname], :]
                    b_xy = np.asarray(bins_xy[bname], dtype=np.float64)
                    face_tilt, _ = _cube_face_angles_deg(np.roll(c_end[3:7], 1))
                    if (
                        float(np.max(np.abs(c_end[:2] - b_xy))) > 0.050
                        or not (0.022 <= float(c_end[2]) <= 0.032)
                        or face_tilt > max_face_tilt
                        or float(np.linalg.norm(c_end[7:10])) >= 0.015
                        or float(np.linalg.norm(c_end[10:13])) >= 0.15
                    ):
                        raise ValueError(
                            f"Certified NPZ {npz_path.name} terminal {cname} not settled inside assigned {bname}"
                        )
                for dname in task_eval_summary.get("distractors") or ():
                    if dname in obj_idx_map:
                        d_traj = objs[:, obj_idx_map[dname], :]
                        max_d_disp = float(np.max(np.linalg.norm(d_traj[:, :3] - d_traj[0:1, :3], axis=1)))
                        if max_d_disp > 0.015:
                            raise ValueError(
                                f"Certified NPZ {npz_path.name} distractor {dname} displaced {max_d_disp * 1000.0:.2f} mm > 15.0 mm"
                            )
    elif task_id in ("cooperative_stack_bimanual_v1", "cooperative_stack_bimanual_supported_v0"):
        # Task-specific geometric, gravitational, replan-tape, and role audits are enforced by
        # the dedicated lane validators invoked in verify_stage2_certified_inputs(); verify
        # terminal folded-home dwell here as well.
        if home_ok.shape[0] < retreat_ticks or not bool(np.all(home_ok[-retreat_ticks:])):
            raise ValueError(
                f"Certified NPZ {npz_path.name} lacks >= {retreat_ticks} consecutive terminal folded-home ticks"
            )
    else:
        raise ValueError(f"Unsupported rigid Stage 1 NPZ verification task_id={task_id!r}")

    return {"sha256": actual_sha, "steps": t_steps, "n_distractors": 0, "object_names": list(obj_names)}


def verify_stage2_certified_inputs(
    certified_records: Sequence[Mapping[str, Any]],
    seed_ledger: Sequence[Mapping[str, Any]] | None,
    *,
    base_dir: Path | None = None,
    expected_control_hz: int = M16_CONTROL_HZ,
    allow_seed_pools: Sequence[str] | None = None,
    task_id: str = "cube_handover_v1",
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    target_pads_xy: Mapping[str, Sequence[float]] | None = None,
    scene_provenance: Mapping[str, Any] | None = None,
    supported_source_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed pure-CPU verification of Stage 1 certified records, ledger, and NPZ files.

    Used by BOTH :func:`validate_stage1_cert_gate` and direct Stage 2 runtime calls.
    Raw ``max_contact_residual_n`` is checked as non-negative finite telemetry only
    (no invented physical threshold in ``solver_guards``).
    """
    if task_id not in STAGE1_SUPPORTED_TASKS:
        raise ValueError(
            f"Stage 1 certification gate rejected unsupported task_id={task_id!r} "
            f"(supported: {list(STAGE1_SUPPORTED_TASKS)})"
        )
    if not isinstance(certified_records, Sequence) or isinstance(certified_records, (str, bytes)) or not certified_records:
        raise ValueError("Stage 1 certification gate rejected: certified_records must be a non-empty list")
    if seed_ledger is None or not isinstance(seed_ledger, Sequence) or isinstance(seed_ledger, (str, bytes)) or not seed_ledger:
        raise ValueError("Stage 1 certification gate rejected: ledger must be a non-empty list")

    if task_id == "cube_handover_v1":
        min_steps_allowed = MIN_STRICT_DWELL_STEPS_20HZ
        strict_max_steps = int(
            resolve_home_timing_profile(build_contract_for_profile(environment_profile).home_pose_preset)["strict_max_steps"]
        )
    else:
        tspec = _TASK_STAGE1_SPECS[task_id]
        min_steps_allowed = int(tspec["min_steps_20hz"])
        strict_max_steps = int(tspec["max_steps_20hz"])

    norm_pads_xy = _normalize_sort_target_pads_xy(target_pads_xy) if task_id == "bimanual_cube_sort_v1" else None

    ledger_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    accepted_ledger_keys: set[tuple[str, int]] = set()
    coop_expected_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    rejected_count = 0
    for idx, row in enumerate(seed_ledger):
        if not isinstance(row, Mapping):
            raise ValueError(f"ledger[{idx}] must be a JSON object, got {type(row).__name__}")
        cat = row.get("category")
        seed = row.get("seed")
        if not isinstance(cat, str) or not cat.strip():
            raise ValueError(f"ledger[{idx}] missing non-empty string 'category'")
        if not _is_strict_int(seed) or seed < 0:
            raise ValueError(f"ledger[{idx}] 'seed' must be strict non-negative int, got {seed!r}")
        key = (cat, int(seed))
        if key in ledger_by_key:
            raise ValueError(f"Duplicate ledger entry for {key} at ledger[{idx}]")
        for flag_k in ("accepted", "strict_passed", "relaxed_passed"):
            if flag_k not in row or type(row[flag_k]) is not bool:
                raise ValueError(f"ledger[{idx}] {key} '{flag_k}' must be strict bool, got {row.get(flag_k, '<missing>')!r}")
        for fail_k in ("guard_failure", "strict_failure", "relaxed_failure"):
            if fail_k not in row:
                raise ValueError(f"ledger[{idx}] {key} missing explicit '{fail_k}' key")

        if row["accepted"] is True:
            if row["strict_passed"] is not True or row["relaxed_passed"] is not True:
                raise ValueError(f"ledger[{idx}] {key} accepted=True requires strict_passed=True and relaxed_passed=True")
            if row["guard_failure"] is not None or row.get("guard_detail") is not None:
                raise ValueError(f"ledger[{idx}] {key} has non-null guard_failure/guard_detail")
            if row["strict_failure"] is not None or row["relaxed_failure"] is not None:
                raise ValueError(f"ledger[{idx}] {key} has non-null strict_failure/relaxed_failure")
            if row.get("row_guard_outcome") != "pass":
                raise ValueError(f"ledger[{idx}] {key} row_guard_outcome must be 'pass', got {row.get('row_guard_outcome')!r}")
            steps_exec = row.get("steps_executed")
            planned_steps = row.get("planned_steps")
            if not _is_strict_int(steps_exec) or steps_exec < 2:
                raise ValueError(f"ledger[{idx}] {key} invalid steps_executed={steps_exec!r}")
            if not (min_steps_allowed <= steps_exec <= strict_max_steps):
                raise ValueError(
                    f"ledger[{idx}] {key} steps_executed={steps_exec} outside physically possible "
                    f"[{min_steps_allowed}, {strict_max_steps}] for {task_id}"
                )
            if not _is_strict_int(planned_steps) or planned_steps < steps_exec:
                raise ValueError(f"ledger[{idx}] {key} invalid planned_steps={planned_steps!r} (< steps_executed={steps_exec})")

            # Raw max contact residual is finite non-negative telemetry only (no invented threshold).
            if not _is_strict_nonneg_finite(row.get("max_contact_residual_n")):
                raise ValueError(f"ledger[{idx}] {key} invalid max_contact_residual_n={row.get('max_contact_residual_n')!r}")
            # Native computed-vs-applied torque guard tolerance from solver_guards (1e-6 N*m).
            ca_diff = row.get("max_computed_minus_applied_torque_nm")
            if not _is_strict_nonneg_finite(ca_diff):
                raise ValueError(
                    f"ledger[{idx}] {key} invalid max_computed_minus_applied_torque_nm={ca_diff!r}"
                )
            if float(ca_diff) > float(COMPUTED_VS_APPLIED_TOL_NM):
                raise ValueError(
                    f"ledger[{idx}] {key} max_computed_minus_applied_torque_nm={float(ca_diff):.3e} "
                    f"exceeds native guard tolerance {float(COMPUTED_VS_APPLIED_TOL_NM):.3e} N*m"
                )

            if row.get("contact_closure_verified") is not True:
                raise ValueError(f"ledger[{idx}] {key} contact_closure_verified must be strict bool True")
            min_substeps = int(steps_exec) * int(M16_DECIMATION)
            cc_subs = row.get("contact_closure_substeps_checked")
            if not _is_strict_int(cc_subs) or cc_subs < min_substeps:
                raise ValueError(
                    f"ledger[{idx}] {key} contact_closure_substeps_checked={cc_subs!r} < required {min_substeps}"
                )
            tg_subs = row.get("torque_guard_substeps_checked")
            if not _is_strict_int(tg_subs) or tg_subs < min_substeps:
                raise ValueError(
                    f"ledger[{idx}] {key} torque_guard_substeps_checked={tg_subs!r} < required {min_substeps}"
                )

            if task_id == "cube_handover_v1":
                flags = row.get("strict_flags")
                if not isinstance(flags, Mapping) or set(flags.keys()) != set(STRICT_REQUIRED_FLAGS):
                    raise ValueError(
                        f"ledger[{idx}] {key} strict_flags must have exact keys {list(STRICT_REQUIRED_FLAGS)}, "
                        f"got {sorted(flags.keys()) if isinstance(flags, Mapping) else type(flags).__name__!r}"
                    )
                if not all(type(flags[fk]) is bool and flags[fk] is True for fk in STRICT_REQUIRED_FLAGS):
                    raise ValueError(f"ledger[{idx}] {key} all strict_flags entries must be strict bool True, got {dict(flags)!r}")

                r_flags = row.get("relaxed_flags")
                if not isinstance(r_flags, Mapping) or not all(
                    fk in r_flags and type(r_flags[fk]) is bool and r_flags[fk] is True for fk in RELAXED_REQUIRED_FLAGS
                ):
                    raise ValueError(
                        f"ledger[{idx}] {key} relaxed_flags must set all of {list(RELAXED_REQUIRED_FLAGS)} to strict bool True"
                    )

                ev_sum = row.get("evaluator_summary")
                if not isinstance(ev_sum, Mapping):
                    raise ValueError(f"ledger[{idx}] {key} missing required 'evaluator_summary' object")
                for b_key in ("strict_reset_verified", "relaxed_reset_verified", "final_contained_in_bin", "final_no_pad"):
                    if ev_sum.get(b_key) is not True:
                        raise ValueError(f"ledger[{idx}] {key} evaluator_summary.{b_key} must be strict bool True")
                if ev_sum.get("terminal_phase") != TERMINAL_SUCCESS_PHASE:
                    raise ValueError(
                        f"ledger[{idx}] {key} evaluator_summary.terminal_phase={ev_sum.get('terminal_phase')!r} "
                        f"!= {TERMINAL_SUCCESS_PHASE!r}"
                    )
                elapsed_s = ev_sum.get("elapsed_s")
                exp_elapsed_s = float(steps_exec) / float(expected_control_hz)
                if not _is_strict_pos_finite(elapsed_s) or float(elapsed_s) < 9.0 or abs(float(elapsed_s) - exp_elapsed_s) > 1e-3:
                    raise ValueError(
                        f"ledger[{idx}] {key} evaluator_summary.elapsed_s={elapsed_s!r} invalid (expected ~{exp_elapsed_s:.4f}s >= 9.0s)"
                    )
                for d_key in ("max_lift_dwell_s", "max_handover_dwell_s", "max_placement_dwell_s"):
                    dv = ev_sum.get(d_key)
                    if not _is_strict_pos_finite(dv) or float(dv) < 3.0 - 1e-6:
                        raise ValueError(f"ledger[{idx}] {key} evaluator_summary.{d_key}={dv!r} < required 3.0s dwell")
                b_ticks = ev_sum.get("max_basket_settle_ticks")
                if not _is_strict_int(b_ticks) or b_ticks < 30:
                    raise ValueError(f"ledger[{idx}] {key} evaluator_summary.max_basket_settle_ticks={b_ticks!r} < 30")
                r_ticks = ev_sum.get("max_retreat_dwell_ticks")
                if not _is_strict_int(r_ticks) or r_ticks < 180:
                    raise ValueError(f"ledger[{idx}] {key} evaluator_summary.max_retreat_dwell_ticks={r_ticks!r} < 180")
            else:
                tspec = _TASK_STAGE1_SPECS[task_id]
                ev_sum_chk = row.get("evaluator_summary")
                flags = row.get("strict_flags")
                supported_color = task_id == "multicolor_cube_sort_v1" and (
                    supported_source_context is not None
                    or (
                        isinstance(flags, Mapping)
                        and "supported_cross_arm_relay_verified" in flags
                        and isinstance(ev_sum_chk, Mapping)
                        and ev_sum_chk.get("route_contract") == "supported_table_relay_dynamic_retention_edge_v8"
                    )
                )
                req_flags = tuple(tspec["strict_flags"]) + (("supported_cross_arm_relay_verified",) if supported_color else ())
                expected_value = lambda fk: not (supported_color and fk == "cross_arm_handover_verified")
                if not isinstance(flags, Mapping) or set(flags.keys()) != set(req_flags):
                    raise ValueError(
                        f"ledger[{idx}] {key} strict_flags for {task_id} must have exact keys {list(req_flags)}, "
                        f"got {sorted(flags.keys()) if isinstance(flags, Mapping) else type(flags).__name__!r}"
                    )
                if not all(type(flags[fk]) is bool and flags[fk] is expected_value(fk) for fk in req_flags):
                    raise ValueError(
                        f"ledger[{idx}] {key} all strict_flags entries for {task_id} must be strict bool True, got {dict(flags)!r}"
                    )
                r_flags = row.get("relaxed_flags")
                if not isinstance(r_flags, Mapping) or set(r_flags.keys()) != set(req_flags):
                    raise ValueError(
                        f"ledger[{idx}] {key} relaxed_flags for {task_id} must have exact keys {list(req_flags)}"
                    )
                if not all(type(r_flags[fk]) is bool and r_flags[fk] is expected_value(fk) for fk in req_flags):
                    raise ValueError(
                        f"ledger[{idx}] {key} all relaxed_flags entries for {task_id} must be strict bool True"
                    )
                ev_sum = row.get("evaluator_summary")
                if not isinstance(ev_sum, Mapping):
                    raise ValueError(f"ledger[{idx}] {key} missing required 'evaluator_summary' object")
                if supported_color and ev_sum.get("supported_cross_arm_relay_verified") is not True:
                    raise ValueError(
                        f"ledger[{idx}] {key} evaluator_summary.supported_cross_arm_relay_verified must be strict bool True"
                    )
                if ev_sum.get("reset_verified") is not True:
                    raise ValueError(f"ledger[{idx}] {key} evaluator_summary.reset_verified must be strict bool True")
                if ev_sum.get("terminal_phase") != tspec["terminal_phase"]:
                    raise ValueError(
                        f"ledger[{idx}] {key} evaluator_summary.terminal_phase={ev_sum.get('terminal_phase')!r} "
                        f"!= {tspec['terminal_phase']!r}"
                    )
                coll_v = ev_sum.get("collision_violations")
                if not _is_strict_int(coll_v) or coll_v != 0:
                    raise ValueError(f"ledger[{idx}] {key} evaluator_summary.collision_violations must be strict int 0")
                elapsed_s = ev_sum.get("elapsed_s")
                exp_elapsed_s = float(steps_exec) / float(expected_control_hz)
                min_elapsed_s = float(tspec["min_elapsed_s"])
                if not _is_strict_pos_finite(elapsed_s) or float(elapsed_s) < min_elapsed_s or abs(float(elapsed_s) - exp_elapsed_s) > 0.05:
                    raise ValueError(
                        f"ledger[{idx}] {key} evaluator_summary.elapsed_s={elapsed_s!r} invalid "
                        f"(expected ~{exp_elapsed_s:.4f}s >= {min_elapsed_s:.1f}s)"
                    )
                for d_key, min_d in tspec["min_dwell_s"].items():
                    dv = ev_sum.get(d_key)
                    if not _is_strict_pos_finite(dv) or float(dv) < float(min_d) - 1e-6:
                        raise ValueError(f"ledger[{idx}] {key} evaluator_summary.{d_key}={dv!r} < required {min_d}s dwell")
                cam_clr = ev_sum.get("min_wrist_cam_clearance_m")
                if not _is_strict_nonneg_finite(cam_clr) or float(cam_clr) < float(STRICT_WRIST_CAM_CLEARANCE_M):
                    raise ValueError(
                        f"ledger[{idx}] {key} evaluator_summary.min_wrist_cam_clearance_m={cam_clr!r} "
                        f"< required {STRICT_WRIST_CAM_CLEARANCE_M} m"
                    )
                if ev_sum.get("camera_clearance_verified") is not True:
                    raise ValueError(
                        f"ledger[{idx}] {key} evaluator_summary.camera_clearance_verified must be strict bool True"
                    )
                if task_id == "cube_stack_v1":
                    r_drift = ev_sum.get("max_right_drift_deg")
                    if not _is_strict_nonneg_finite(r_drift) or float(r_drift) >= float(STRICT_HOME_TOL_DEG):
                        raise ValueError(
                            f"ledger[{idx}] {key} evaluator_summary.max_right_drift_deg={r_drift!r} >= {STRICT_HOME_TOL_DEG}"
                        )
                    b_drift = ev_sum.get("max_base_drift_m")
                    if not _is_strict_nonneg_finite(b_drift) or float(b_drift) > 0.025:
                        raise ValueError(
                            f"ledger[{idx}] {key} evaluator_summary.max_base_drift_m={b_drift!r} > 0.025"
                        )
                elif task_id == "cooperative_stack_native_v0":
                    l_p1 = ev_sum.get("max_left_phase1_drift_deg")
                    if not _is_strict_nonneg_finite(l_p1) or float(l_p1) >= float(STRICT_HOME_TOL_DEG):
                        raise ValueError(
                            f"ledger[{idx}] {key} evaluator_summary.max_left_phase1_drift_deg={l_p1!r} >= {STRICT_HOME_TOL_DEG}"
                        )
                    r_p2 = ev_sum.get("max_right_phase2_drift_deg")
                    if not _is_strict_nonneg_finite(r_p2) or float(r_p2) >= float(STRICT_HOME_TOL_DEG):
                        raise ValueError(
                            f"ledger[{idx}] {key} evaluator_summary.max_right_phase2_drift_deg={r_p2!r} >= {STRICT_HOME_TOL_DEG}"
                        )
                    b_p2 = ev_sum.get("max_base_phase2_drift_m")
                    if not _is_strict_nonneg_finite(b_p2) or float(b_p2) > 0.025:
                        raise ValueError(
                            f"ledger[{idx}] {key} evaluator_summary.max_base_phase2_drift_m={b_p2!r} > 0.025"
                        )
                    mb = ev_sum.get("measured_base_handoff")
                    from bimanual_so101.factory.tasks.cooperative_stack_native import (
                        MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG,
                        MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M,
                        MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M,
                        MeasuredBaseSettleState,
                    )

                    mb_obj = MeasuredBaseSettleState.from_dict(mb)
                    if ev_sum.get("replan_boundary_revalidated") is not True:
                        raise ValueError(
                            f"ledger[{idx}] {key} evaluator_summary.replan_boundary_revalidated must be strict bool True"
                        )
                    bt = ev_sum.get("replan_boundary_tick")
                    if not _is_strict_int(bt) or not (0 < int(bt) < int(steps_exec)):
                        raise ValueError(
                            f"ledger[{idx}] {key} evaluator_summary.replan_boundary_tick={bt!r} out of (0, {steps_exec})"
                        )
                    p2_rep = ev_sum.get("phase2_replan")
                    if not isinstance(p2_rep, Mapping):
                        raise ValueError(
                            f"ledger[{idx}] {key} evaluator_summary missing phase2_replan mapping"
                        )
                    if (
                        p2_rep.get("replan_triggered") is not True
                        or p2_rep.get("replan_from_measured_base") is not True
                        or p2_rep.get("used_measured_pose") is not True
                        or p2_rep.get("replan_boundary_revalidated") is not True
                    ):
                        raise ValueError(
                            f"ledger[{idx}] {key} phase2_replan must assert replan_triggered/replan_from_measured_base/used_measured_pose/replan_boundary_revalidated=True"
                        )
                    if not _is_strict_int(p2_rep.get("replan_boundary_tick")) or int(p2_rep["replan_boundary_tick"]) != int(bt):
                        raise ValueError(
                            f"ledger[{idx}] {key} phase2_replan.replan_boundary_tick={p2_rep.get('replan_boundary_tick')!r} != {bt}"
                        )
                    p2_ticks = p2_rep.get("phase2_ticks")
                    if not _is_strict_int(p2_ticks) or not (2 <= int(p2_ticks) < int(steps_exec)):
                        raise ValueError(
                            f"ledger[{idx}] {key} phase2_replan.phase2_ticks={p2_ticks!r} invalid (must be strict int in [2, {steps_exec - 1}])"
                        )
                    if int(bt) + int(p2_ticks) != int(steps_exec):
                        raise ValueError(
                            f"ledger[{idx}] {key} replan_boundary_tick ({bt}) + phase2_ticks ({p2_ticks}) != steps_executed ({steps_exec})"
                        )
                    if p2_rep.get("phase2_tape_dtype") != "float64":
                        raise ValueError(
                            f"ledger[{idx}] {key} phase2_replan.phase2_tape_dtype={p2_rep.get('phase2_tape_dtype')!r} != 'float64'"
                        )
                    if not _is_valid_sha256(p2_rep.get("phase2_motion_sha256")):
                        raise ValueError(
                            f"ledger[{idx}] {key} phase2_replan.phase2_motion_sha256 missing or invalid 64-hex SHA-256"
                        )
                    drift_info = p2_rep.get("latch_to_replan_drift")
                    if drift_info is not None:
                        if not isinstance(drift_info, Mapping):
                            raise ValueError(f"ledger[{idx}] {key} latch_to_replan_drift must be a mapping")
                        for dk, dmax in (
                            ("xy_m", MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M),
                            ("z_m", MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M),
                            ("ang_deg", MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG),
                        ):
                            dv = drift_info.get(dk)
                            if not _is_strict_nonneg_finite(dv) or float(dv) > dmax:
                                raise ValueError(
                                    f"ledger[{idx}] {key} latch_to_replan_drift.{dk}={dv!r} > {dmax}"
                                )
                    coop_expected_by_key[key] = {
                        "measured_base_state": mb_obj,
                        "replan_boundary_tick": int(bt),
                        "phase2_ticks": int(p2_ticks),
                        "phase2_motion_sha256": str(p2_rep["phase2_motion_sha256"]),
                    }

            if not isinstance(row.get("cert_npz_path"), str) or not str(row["cert_npz_path"]).strip():
                raise ValueError(f"ledger[{idx}] {key} missing cert_npz_path")
            if not _is_valid_sha256(row.get("cert_npz_sha256")):
                raise ValueError(f"ledger[{idx}] {key} missing or invalid 64-hex cert_npz_sha256")
            accepted_ledger_keys.add(key)
        else:
            rejected_count += 1
        ledger_by_key[key] = dict(row)

    seen_keys: set[tuple[str, int]] = set()
    seen_seeds: set[int] = set()
    seen_npz_paths: set[Path] = set()
    verified_hashes: dict[str, str] = {}
    coop_replan_verified: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(certified_records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"certified_records[{idx}] must be a JSON object")
        cat = rec.get("category")
        seed = rec.get("seed")
        if not isinstance(cat, str) or not cat.strip():
            raise ValueError(f"certified_records[{idx}] missing non-empty string 'category'")
        if not _is_strict_int(seed) or seed < 0:
            raise ValueError(f"certified_records[{idx}] 'seed' must be strict non-negative int, got {seed!r}")
        key = (cat, int(seed))
        if key in seen_keys:
            raise ValueError(f"Duplicate certified_records entry for {key}")
        if int(seed) in seen_seeds:
            raise ValueError(f"Duplicate seed {seed} across certified_records")
        seen_keys.add(key)
        seen_seeds.add(int(seed))

        row = ledger_by_key.get(key)
        if row is None or key not in accepted_ledger_keys:
            raise ValueError(f"certified_records[{idx}] {key} is missing or not accepted in Stage 1 ledger")

        rec_steps = rec.get("steps_executed")
        rec_planned = rec.get("planned_steps")
        if not _is_strict_int(rec_steps) or rec_steps != row["steps_executed"]:
            raise ValueError(f"certified_records[{idx}] {key} steps_executed mismatch vs ledger")
        if not _is_strict_int(rec_planned) or rec_planned != row["planned_steps"]:
            raise ValueError(f"certified_records[{idx}] {key} planned_steps mismatch vs ledger")

        rec_sha = rec.get("cert_npz_sha256")
        if not _is_valid_sha256(rec_sha) or rec_sha != row["cert_npz_sha256"]:
            raise ValueError(f"certified_records[{idx}] {key} cert_npz_sha256 missing/invalid or mismatches ledger")

        raw_rec_p = rec.get("cert_npz_path")
        if not isinstance(raw_rec_p, str) or not raw_rec_p.strip():
            raise ValueError(f"certified_records[{idx}] {key} missing cert_npz_path")
        rec_p = Path(raw_rec_p)
        led_p = Path(str(row["cert_npz_path"]))
        if base_dir is not None:
            rec_resolved = (rec_p if rec_p.is_absolute() else (base_dir / rec_p)).resolve()
            led_resolved = (led_p if led_p.is_absolute() else (base_dir / led_p)).resolve()
        else:
            rec_resolved = rec_p.resolve()
            led_resolved = led_p.resolve()
        if rec_resolved != led_resolved:
            raise ValueError(f"certified_records[{idx}] {key} cert_npz_path mismatches ledger")
        if rec_resolved in seen_npz_paths:
            raise ValueError(f"Duplicate cert_npz_path across certified_records: {rec_resolved.name}")
        seen_npz_paths.add(rec_resolved)

        ev_pads = None
        if task_id == "bimanual_cube_sort_v1":
            ev_row_pads = row.get("evaluator_summary", {}).get("target_pads_xy")
            if ev_row_pads is not None:
                norm_row_pads = _normalize_sort_target_pads_xy(ev_row_pads)
                if norm_pads_xy is not None and norm_row_pads != norm_pads_xy:
                    raise ValueError(
                        f"ledger[{idx}] {key} evaluator_summary.target_pads_xy {norm_row_pads} "
                        f"mismatches receipt provenance target_pads_xy {norm_pads_xy}"
                    )
                ev_pads = norm_row_pads
            else:
                ev_pads = norm_pads_xy
        coop_exp = None
        if task_id == "cooperative_stack_native_v0":
            coop_exp = coop_expected_by_key.get(key)
            if coop_exp is None:
                raise ValueError(f"certified_records[{idx}] {key} missing cooperative replan metadata from ledger")
            if not _is_strict_int(rec.get("replan_boundary_tick")) or int(rec["replan_boundary_tick"]) != coop_exp["replan_boundary_tick"]:
                raise ValueError(f"certified_records[{idx}] {key} replan_boundary_tick mismatch vs ledger")
            if not _is_strict_int(rec.get("phase2_ticks")) or int(rec["phase2_ticks"]) != coop_exp["phase2_ticks"]:
                raise ValueError(f"certified_records[{idx}] {key} phase2_ticks mismatch vs ledger")
            if rec.get("phase2_motion_sha256") != coop_exp["phase2_motion_sha256"]:
                raise ValueError(f"certified_records[{idx}] {key} phase2_motion_sha256 mismatch vs ledger")
        ev_sum_row = row.get("evaluator_summary") if isinstance(row.get("evaluator_summary"), Mapping) else {}
        dyn_expected_objs: tuple[str, ...] | None = None
        dyn_expected_phases: tuple[str, ...] | None = None
        if task_id == "multicolor_cube_sort_v1":
            tc = tuple(str(x) for x in (ev_sum_row.get("target_cubes") or ()))
            ds = tuple(str(x) for x in (ev_sum_row.get("distractors") or ()))
            if tc and ds:
                dyn_expected_objs = tc + ds
            if (
                supported_source_context is not None
                or ev_sum_row.get("route_contract") == "supported_table_relay_dynamic_retention_edge_v8"
            ):
                dyn_expected_phases = tuple("post_supported_relay_sorting" if x == "post_handover_sorting" else x for x in _TASK_STAGE1_SPECS[task_id]["phases"])
        npz_info = _verify_stage1_cert_npz(
            rec_resolved,
            expected_sha256=rec_sha,
            expected_steps=int(rec_steps),
            expected_control_hz=expected_control_hz,
            task_id=task_id,
            environment_profile=environment_profile,
            target_pads_xy=ev_pads,
            coop_expectation=coop_exp,
            expected_objects=dyn_expected_objs,
            expected_phases=dyn_expected_phases,
            task_eval_summary=ev_sum_row,
        )
        # Task-specific fail-closed Stage 1 validators for the 4 hard bimanual rigid tasks.
        hook_purpose = "clean100_repro" if (allow_seed_pools and "clean100_train" in allow_seed_pools) else "fresh_generation"
        if task_id == "multicolor_cube_sort_v1":
            from bimanual_so101.sim.scene_multicolor_sort import validate_multicolor_sort_stage1_record

            merged_rec = {**row, **rec, "task_id": task_id, "cert_npz_path": str(rec_resolved)}
            if supported_source_context is not None:
                from bimanual_so101.factory.tasks.multicolor_stage2_admission import verify_record
                verify_record(merged_rec,supported_source_context)
            else:
                validate_multicolor_sort_stage1_record(
                    merged_rec,
                    seed_purpose=hook_purpose,
                    allow_seed_pools=allow_seed_pools,
                    verify_npz_bytes=True,
                )
        elif task_id == "cooperative_stack_bimanual_supported_v0":
            from bimanual_so101.factory.tasks.supported_three.stage2_admission import verify_record
            verify_record({**row,**rec,"task_id":task_id,"cert_npz_path":str(rec_resolved)},ev_sum_row,supported_source_context)
        elif task_id == "cooperative_stack_bimanual_v1":
            from bimanual_so101.sim.scene_cooperative_bimanual import (
                validate_cooperative_bimanual_stage1_record,
            )

            merged_rec = {**row, **rec, "task_id": task_id, "cert_npz_path": str(rec_resolved)}
            validate_cooperative_bimanual_stage1_record(
                merged_rec,
                ev_sum_row,
                strict_flags=row.get("strict_flags"),
                expected_control_hz=expected_control_hz,
                seed_purpose=hook_purpose,
                allow_seed_pools=allow_seed_pools,
            )
        verified_hashes[f"{cat}:seed{seed}"] = npz_info["sha256"]
        if coop_exp is not None:
            coop_replan_verified[f"{cat}:seed{seed}"] = {
                "replan_boundary_tick": int(coop_exp["replan_boundary_tick"]),
                "phase2_ticks": int(coop_exp["phase2_ticks"]),
                "phase2_motion_sha256": str(coop_exp["phase2_motion_sha256"]),
            }

    if seen_keys != accepted_ledger_keys:
        raise ValueError(
            f"certified_records keys mismatch accepted ledger keys: "
            f"only_in_ledger={sorted(accepted_ledger_keys - seen_keys)}"
        )

    purpose = "clean100_repro" if (allow_seed_pools and "clean100_train" in allow_seed_pools) else "fresh_generation"
    seed_check = check_seed_pool_conflicts(sorted(seen_seeds), purpose=purpose, allowed_pools=allow_seed_pools)
    if not seed_check["ok"]:
        raise ValueError(f"Stage 1 certified_records violate seed pool policy: {seed_check['conflicts']}")

    out_verified: dict[str, Any] = {
        "certified_count": len(seen_keys),
        "verified_against_ledger": len(seen_keys),
        "ledger_total_attempts": len(seed_ledger),
        "ledger_rejected_count": rejected_count,
        "npz_hashes_verified": verified_hashes,
        "seed_check": seed_check,
    }
    if task_id == "cooperative_stack_native_v0":
        out_verified["coop_replan_verified"] = coop_replan_verified
    return out_verified


def verify_stage1_owner_provenance(
    owner_receipt_path: str | Path,
    *,
    stage1_receipt_path: str | Path,
    expected_robot_usd_sha256: str,
    expected_environment_profile: str,
    expected_profile_id: str | None = None,
    expected_task_id: str | None = None,
    expected_npz_hashes: Mapping[str, str] | None = None,
    expected_attempted_count: int | None = None,
    expected_accepted_count: int | None = None,
    expected_rejected_count: int | None = None,
    expected_effective_scene_digest: str | None = None,
    expected_job_identity_digest: str | None = None,
    expected_run_request_digest: str | None = None,
    expected_coop_replan_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rehash and validate owner-produced Stage 1 provenance receipt and worker artifacts."""
    op = Path(owner_receipt_path).expanduser().resolve()
    if not op.is_file() or op.stat().st_size <= 0:
        raise FileNotFoundError(f"Stage 1 owner provenance receipt not found: {op}")
    sp = Path(stage1_receipt_path).expanduser().resolve()
    if not sp.is_file() or sp.stat().st_size <= 0:
        raise FileNotFoundError(f"Stage 1 receipt not found: {sp}")

    owner_doc = _load_json_strict(op)
    if not isinstance(owner_doc, Mapping):
        raise ValueError(f"Owner provenance receipt must be a JSON object: {op}")
    if owner_doc.get("schema_version") not in ("two_stage_factory_owner_v1", "stage1_owner_provenance_v1"):
        raise ValueError(f"Unexpected owner receipt schema_version: {owner_doc.get('schema_version')!r}")
    if owner_doc.get("status") != "pass":
        raise ValueError(f"Owner provenance receipt status must be 'pass', got {owner_doc.get('status')!r}")

    if not _is_valid_sha256(expected_robot_usd_sha256):
        raise ValueError(f"Invalid expected_robot_usd_sha256 for owner check: {expected_robot_usd_sha256!r}")
    if owner_doc.get("robot_usd_sha256") != expected_robot_usd_sha256:
        raise ValueError(
            f"Owner receipt robot_usd_sha256 mismatch: {owner_doc.get('robot_usd_sha256')!r} != {expected_robot_usd_sha256!r}"
        )

    stages = owner_doc.get("stages")
    s1 = stages.get("stage1") if isinstance(stages, Mapping) else None
    if not isinstance(s1, Mapping):
        raise ValueError("Owner provenance receipt missing 'stages.stage1' record")
    if s1.get("status") != "pass":
        raise ValueError(f"Owner stages.stage1.status must be 'pass', got {s1.get('status')!r}")
    if not _is_strict_int(s1.get("exit_code")) or s1["exit_code"] != 0:
        raise ValueError(f"Owner stages.stage1.exit_code must be strict int 0, got {s1.get('exit_code')!r}")
    if s1.get("pgid_reaped") is not True:
        raise ValueError("Owner stages.stage1.pgid_reaped must be strict bool True")
    if s1.get("cleanup_completed") is not True:
        raise ValueError("Owner stages.stage1.cleanup_completed must be strict bool True")
    if not _is_strict_pos_finite(s1.get("wall_s")):
        raise ValueError(f"Owner stages.stage1.wall_s must be positive finite, got {s1.get('wall_s')!r}")

    artifacts = owner_doc.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError("Owner provenance receipt missing required 'artifacts' hash object")

    def _resolve_art(raw_path: Any, label: str) -> Path:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"Owner artifacts.{label} must be a non-empty path string")
        p = Path(raw_path)
        resolved = (p if p.is_absolute() else (op.parent / p)).resolve()
        if not resolved.is_file() or resolved.stat().st_size <= 0:
            raise FileNotFoundError(f"Owner artifacts.{label} missing or empty on disk: {resolved}")
        return resolved

    actual_s1_sha = sha256_file(sp)
    if artifacts.get("stage1_receipt_sha256") != actual_s1_sha:
        raise ValueError(
            f"Owner artifacts.stage1_receipt_sha256 mismatch: {artifacts.get('stage1_receipt_sha256')!r} != {actual_s1_sha}"
        )
    if "stage1_receipt_path" in artifacts and artifacts["stage1_receipt_path"] is not None:
        rec_art_p = _resolve_art(artifacts["stage1_receipt_path"], "stage1_receipt_path")
        if rec_art_p != sp:
            raise ValueError(f"Owner artifacts.stage1_receipt_path {rec_art_p} != supplied {sp}")

    spec_p = _resolve_art(artifacts.get("stage1_worker_spec_path"), "stage1_worker_spec_path")
    actual_spec_sha = sha256_file(spec_p)
    if artifacts.get("stage1_worker_spec_sha256") != actual_spec_sha:
        raise ValueError(
            f"Owner artifacts.stage1_worker_spec_sha256 mismatch: "
            f"{artifacts.get('stage1_worker_spec_sha256')!r} != {actual_spec_sha}"
        )
    spec_doc = _load_json_strict(spec_p)
    if not isinstance(spec_doc, Mapping):
        raise ValueError(f"Stage 1 worker spec must be a JSON object: {spec_p}")
    if spec_doc.get("environment_profile") != expected_environment_profile:
        raise ValueError(
            f"Stage 1 worker spec environment_profile {spec_doc.get('environment_profile')!r} != {expected_environment_profile!r}"
        )
    if expected_profile_id is not None and spec_doc.get("profile_id") != expected_profile_id:
        raise ValueError(
            f"Stage 1 worker spec profile_id {spec_doc.get('profile_id')!r} != {expected_profile_id!r}"
        )
    if expected_task_id is not None:
        if "task_id" in spec_doc:
            spec_tid = spec_doc["task_id"]
        elif expected_task_id == "cube_handover_v1":
            spec_tid = "cube_handover_v1"
        else:
            raise ValueError(
                f"Stage 1 worker spec missing explicit 'task_id' required for {expected_task_id!r}"
            )
        if spec_tid != expected_task_id:
            raise ValueError(
                f"Stage 1 worker spec task_id {spec_tid!r} != expected {expected_task_id!r}"
            )
    if not isinstance(spec_doc.get("robot_usd_path"), str) or not str(spec_doc["robot_usd_path"]).strip():
        raise ValueError("Stage 1 worker spec missing non-empty robot_usd_path")
    if expected_effective_scene_digest is not None:
        if owner_doc.get("effective_scene_digest") is not None and owner_doc.get("effective_scene_digest") != expected_effective_scene_digest:
            raise ValueError("Owner receipt effective_scene_digest mismatch")
        if spec_doc.get("effective_scene_digest") is not None and spec_doc.get("effective_scene_digest") != expected_effective_scene_digest:
            raise ValueError("Stage 1 worker spec effective_scene_digest mismatch")
    if expected_job_identity_digest is not None:
        if not _is_valid_sha256(expected_job_identity_digest):
            raise ValueError(f"Invalid expected_job_identity_digest for owner check: {expected_job_identity_digest!r}")
        if owner_doc.get("job_identity_digest") is not None and owner_doc.get("job_identity_digest") != expected_job_identity_digest:
            raise ValueError("Owner receipt job_identity_digest mismatch")
        if spec_doc.get("job_identity_digest") is not None and spec_doc.get("job_identity_digest") != expected_job_identity_digest:
            raise ValueError("Stage 1 worker spec job_identity_digest mismatch")
    if expected_run_request_digest is not None:
        if owner_doc.get("run_request_digest") is not None and owner_doc.get("run_request_digest") != expected_run_request_digest:
            raise ValueError("Owner receipt run_request_digest mismatch")
        if spec_doc.get("run_request_digest") is not None and spec_doc.get("run_request_digest") != expected_run_request_digest:
            raise ValueError("Stage 1 worker spec run_request_digest mismatch")

    res_p = _resolve_art(artifacts.get("stage1_worker_result_path"), "stage1_worker_result_path")
    actual_res_sha = sha256_file(res_p)
    if artifacts.get("stage1_worker_result_sha256") != actual_res_sha:
        raise ValueError(
            f"Owner artifacts.stage1_worker_result_sha256 mismatch: "
            f"{artifacts.get('stage1_worker_result_sha256')!r} != {actual_res_sha}"
        )
    res_doc = _load_json_strict(res_p)
    if not isinstance(res_doc, Mapping):
        raise ValueError(f"Stage 1 worker result must be a JSON object: {res_p}")
    for ck, expected_c in (
        ("attempted_count", expected_attempted_count),
        ("accepted_count", expected_accepted_count),
        ("rejected_count", expected_rejected_count),
    ):
        if expected_c is not None and (not _is_strict_int(res_doc.get(ck)) or res_doc[ck] != expected_c):
            raise ValueError(f"Stage 1 worker result {ck}={res_doc.get(ck)!r} != receipt {expected_c!r}")
    res_recs = res_doc.get("certified_records")
    if not isinstance(res_recs, list) or not res_recs:
        raise ValueError("Stage 1 worker result missing non-empty certified_records")
    res_npz_hashes = {
        f"{r.get('category')}:seed{r.get('seed')}": r.get("cert_npz_sha256")
        for r in res_recs
        if isinstance(r, Mapping)
    }
    if expected_npz_hashes is not None:
        if res_npz_hashes != dict(expected_npz_hashes):
            raise ValueError("Stage 1 worker result certified NPZ hashes mismatch receipt NPZ hashes")
        art_npz = artifacts.get("certified_npz_sha256s")
        if not isinstance(art_npz, Mapping) or dict(art_npz) != dict(expected_npz_hashes):
            raise ValueError("Owner artifacts.certified_npz_sha256s mismatch verified NPZ hashes")
    if expected_task_id == "cooperative_stack_native_v0" and expected_coop_replan_meta is not None:
        res_coop_meta: dict[str, dict[str, Any]] = {}
        for r in res_recs:
            if not isinstance(r, Mapping):
                raise ValueError("Stage 1 worker result certified_records entries must be objects")
            rk = f"{r.get('category')}:seed{r.get('seed')}"
            r_bt = r.get("replan_boundary_tick")
            r_p2t = r.get("phase2_ticks")
            r_sha = r.get("phase2_motion_sha256")
            if not _is_strict_int(r_bt) or not _is_strict_int(r_p2t) or not _is_valid_sha256(r_sha):
                raise ValueError(
                    f"Stage 1 worker result {rk} missing/invalid cooperative replan metadata"
                )
            res_coop_meta[rk] = {
                "replan_boundary_tick": int(r_bt),
                "phase2_ticks": int(r_p2t),
                "phase2_motion_sha256": str(r_sha),
            }
        exp_coop_dict = {k: dict(v) for k, v in expected_coop_replan_meta.items()}
        if res_coop_meta != exp_coop_dict:
            raise ValueError("Stage 1 worker result cooperative replan metadata mismatches receipt")
        art_coop = artifacts.get("cooperative_replan_meta")
        if not isinstance(art_coop, Mapping) or set(art_coop.keys()) != set(exp_coop_dict.keys()):
            raise ValueError("Owner artifacts.cooperative_replan_meta missing or keys mismatch receipt")
        for ck, exp_v in exp_coop_dict.items():
            got_v = art_coop.get(ck)
            if not isinstance(got_v, Mapping):
                raise ValueError(f"Owner artifacts.cooperative_replan_meta[{ck!r}] must be a mapping")
            if (
                set(got_v.keys()) != {"replan_boundary_tick", "phase2_ticks", "phase2_motion_sha256"}
                or not _is_strict_int(got_v.get("replan_boundary_tick"))
                or not _is_strict_int(got_v.get("phase2_ticks"))
                or got_v.get("phase2_motion_sha256") != exp_v["phase2_motion_sha256"]
                or int(got_v["replan_boundary_tick"]) != int(exp_v["replan_boundary_tick"])
                or int(got_v["phase2_ticks"]) != int(exp_v["phase2_ticks"])
            ):
                raise ValueError(f"Owner artifacts.cooperative_replan_meta[{ck!r}] mismatches verified receipt")

    return {
        "owner_receipt_path": str(op),
        "owner_receipt_sha256": sha256_file(op),
        "stage1_receipt_sha256": actual_s1_sha,
        "stage1_worker_spec_sha256": actual_spec_sha,
        "stage1_worker_result_sha256": actual_res_sha,
    }


VALID_PROFILE_PREFERENCES: tuple[str, ...] = (
    "balanced",
    "max_throughput",
    "max_fidelity",
    "canonical_qualified_only",
)


def load_hardware_profiles(path: Path | None = None) -> dict[str, HardwareProfile]:
    """Load and validate all hardware profiles from ``configs/factory/hardware_profiles.json``."""
    target = HARDWARE_PROFILES_JSON_PATH if path is None else Path(path)
    raw = json.loads(target.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "so101_hardware_profiles_v1":
        raise ValueError(f"Unexpected hardware profiles schema_version: {raw.get('schema_version')!r}")
    out: dict[str, HardwareProfile] = {}
    for pid, entry in raw.get("profiles", {}).items():
        res_hw = entry["default_resolution_hw"]
        raw_gpu_count = entry.get("gpu_count", 1)
        if not _is_strict_int(raw_gpu_count):
            raise ValueError(f"Profile {pid!r} gpu_count must be strict int, got {raw_gpu_count!r}")
        raw_max_custom = entry.get("max_custom_envs")
        if raw_max_custom is not None and not _is_strict_int(raw_max_custom):
            raise ValueError(f"Profile {pid!r} max_custom_envs must be strict int or null, got {raw_max_custom!r}")
        profile = HardwareProfile(
            profile_id=str(entry["profile_id"]),
            display_name=str(entry["display_name"]),
            target_hardware=str(entry["target_hardware"]),
            gpu_memory_gib=None if entry.get("gpu_memory_gib") is None else int(entry["gpu_memory_gib"]),
            cpu_workers=int(entry["cpu_workers"]),
            num_cert_envs=int(entry["num_cert_envs"]),
            num_render_envs=int(entry["num_render_envs"]),
            max_total_vram_mib=int(entry["max_total_vram_mib"]),
            max_idle_vram_mib=int(entry["max_idle_vram_mib"]),
            min_admission_ram_gib=int(entry["min_admission_ram_gib"]),
            hard_min_ram_gib=int(entry["hard_min_ram_gib"]),
            wall_s=int(entry["wall_s"]),
            default_physics_backend=str(entry["default_physics_backend"]),
            default_renderer_variant=str(entry["default_renderer_variant"]),
            default_resolution_hw=(int(res_hw[0]), int(res_hw[1])),
            qualification=QualificationRecord.from_dict(entry["qualification"]),
            measured_reference=entry.get("measured_reference"),
            tier=str(entry.get("tier", "standard")),
            render_fidelity_tier=str(entry.get("render_fidelity_tier", "canonical_480")),
            gpu_count=raw_gpu_count,
            max_custom_envs=raw_max_custom,
        )
        profile.validate()
        if profile.profile_id != str(pid):
            raise ValueError(f"Profile key {pid!r} mismatches profile_id {profile.profile_id!r}")
        out[profile.profile_id] = profile
    return out


def plan_multi_gpu_seed_shards(
    *,
    seed_base: int,
    total_episodes: int,
    gpu_count: int,
    seed_purpose: str = "fresh_generation",
) -> dict[str, Any]:
    """Partition episodes across independent per-GPU owners with disjoint, pool-checked seeds."""
    import hashlib

    if not _is_strict_int(seed_base) or seed_base < 0:
        raise ValueError(f"seed_base must be strict int >= 0, got {seed_base!r}")
    if not _is_strict_int(gpu_count) or gpu_count < 1:
        raise ValueError(f"gpu_count must be strict int >= 1, got {gpu_count!r}")
    if not _is_strict_int(total_episodes) or total_episodes < gpu_count:
        raise ValueError(
            f"total_episodes ({total_episodes!r}) must be strict int >= gpu_count ({gpu_count!r})"
        )
    if seed_purpose not in ("fresh_generation", "clean100_repro", "recovery_precommit_dev"):
        raise ValueError(
            f"Invalid seed_purpose {seed_purpose!r}; expected one of ('fresh_generation', 'clean100_repro', 'recovery_precommit_dev')"
        )
    all_seeds = list(range(int(seed_base), int(seed_base) + int(total_episodes)))
    chk = check_seed_pool_conflicts(all_seeds, purpose=seed_purpose)
    if not chk["ok"]:
        raise ValueError(f"Multi-GPU shard seeds conflict with reserved pools ({seed_purpose}): {chk['conflicts']}")

    base_q, rem = divmod(int(total_episodes), int(gpu_count))
    shards: list[dict[str, Any]] = []
    cursor = int(seed_base)
    union_seen: list[int] = []
    for gpu_idx in range(int(gpu_count)):
        cnt = base_q + (1 if gpu_idx < rem else 0)
        shard_seeds = list(range(cursor, cursor + cnt))
        union_seen.extend(shard_seeds)
        sha = hashlib.sha256(json.dumps(shard_seeds, separators=(",", ":")).encode("utf-8")).hexdigest()
        shards.append(
            {
                "gpu_index": gpu_idx,
                "cuda_visible_devices": str(gpu_idx),
                "seed_base": cursor,
                "count": cnt,
                "seed_range": [shard_seeds[0], shard_seeds[-1]],
                "seed_list_sha256": sha,
                "requires_independent_receipts": True,
                "cross_gpu_physx_claimed": False,
            }
        )
        cursor += cnt
    if len(set(union_seen)) != len(all_seeds) or union_seen != all_seeds:
        raise RuntimeError("Internal sharding invariant failed: shards are not a disjoint exact union")
    return {
        "schema_version": "so101_multi_gpu_seed_shards_v1",
        "seed_purpose": seed_purpose,
        "seed_base": int(seed_base),
        "total_episodes": int(total_episodes),
        "gpu_count": int(gpu_count),
        "disjoint_verified": True,
        "requires_independent_receipts": True,
        "cross_gpu_physx_claimed": False,
        "shards": shards,
    }


def select_hardware_profile(
    *,
    profile_id: str | None = None,
    host_hardware: Mapping[str, Any] | None = None,
    target_gpu_vram_gib: float | None = None,
    target_gpu_count: int | None = None,
    target_gpu_name: str | None = None,
    preference: str = "balanced",
    prefer_qualified: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    """Select an appropriate hardware profile manually or automatically without forced downgrades.

    Never invokes ``nvidia-smi`` internally; callers supply ``host_hardware`` or explicit
    target GPU specifications.
    """
    if preference not in VALID_PROFILE_PREFERENCES:
        raise ValueError(f"Invalid preference {preference!r}; expected one of {VALID_PROFILE_PREFERENCES}")
    if type(prefer_qualified) is not bool:
        raise ValueError(f"prefer_qualified must be strict bool, got {prefer_qualified!r}")
    if target_gpu_vram_gib is not None and not _is_strict_pos_finite(target_gpu_vram_gib):
        raise ValueError(f"target_gpu_vram_gib must be finite > 0 or None, got {target_gpu_vram_gib!r}")
    if target_gpu_count is not None and (not _is_strict_int(target_gpu_count) or target_gpu_count < 1):
        raise ValueError(f"target_gpu_count must be strict int >= 1 or None, got {target_gpu_count!r}")
    if target_gpu_name is not None and type(target_gpu_name) is not str:
        raise ValueError(f"target_gpu_name must be str or None, got {target_gpu_name!r}")

    profiles = load_hardware_profiles(path)
    recommended_resolution_override: list[int] | None = None
    ceiling_exploration_candidates: list[str] = []

    if profile_id is not None and profile_id != "auto":
        if profile_id not in profiles:
            raise KeyError(f"Unknown hardware profile {profile_id!r}; expected 'auto' or one of {sorted(profiles)}")
        chosen = profiles[profile_id]
        selection_mode = "manual"
        eff_vram_gib = float(chosen.gpu_memory_gib) if chosen.gpu_memory_gib is not None else (
            float(target_gpu_vram_gib) if target_gpu_vram_gib is not None else None
        )
        eff_count = int(target_gpu_count) if target_gpu_count is not None else int(chosen.gpu_count)
        eff_name = target_gpu_name
        rationale = f"Manual selection of {chosen.profile_id!r} preserved with zero forced downgrade."
    else:
        if target_gpu_vram_gib is not None:
            selection_mode = "auto_from_target_spec"
            eff_vram_gib = float(target_gpu_vram_gib)
            eff_count = int(target_gpu_count) if target_gpu_count is not None else 1
            eff_name = target_gpu_name or ""
        else:
            selection_mode = "auto_from_host"
            raw_gpus = host_hardware.get("gpus") if isinstance(host_hardware, Mapping) else None
            if raw_gpus is None:
                eff_vram_gib = 0.0
                eff_count = 0
                eff_name = ""
            else:
                if type(raw_gpus) is not list:
                    raise ValueError(f"host_hardware.gpus must be a list, got {type(raw_gpus).__name__}")
                if len(raw_gpus) == 0:
                    eff_vram_gib = 0.0
                    eff_count = 0
                    eff_name = ""
                else:
                    mem_gibs: list[float] = []
                    names: list[str] = []
                    for idx, g in enumerate(raw_gpus):
                        if not isinstance(g, Mapping) or not _is_strict_pos_finite(g.get("memory_total_mib")):
                            raise ValueError(f"host_hardware.gpus[{idx}] must be a mapping with positive finite memory_total_mib")
                        mem_gibs.append(float(g["memory_total_mib"]) / 1024.0)
                        names.append(str(g.get("name", "")))
                    # Use the smallest GPU's VRAM across heterogeneous nodes for safe per-GPU limits.
                    eff_vram_gib = min(mem_gibs)
                    eff_count = int(target_gpu_count) if target_gpu_count is not None else len(mem_gibs)
                    eff_name = target_gpu_name if target_gpu_name is not None else names[mem_gibs.index(eff_vram_gib)]

        lname = (eff_name or "").lower()
        if eff_count == 0 or eff_vram_gib <= 0.0:
            chosen = profiles["cpu_dev_only"]
            rationale = "No GPU detected/specified; selected cpu_dev_only for planning, contracts, and CPU verification."
        elif preference == "canonical_qualified_only":
            chosen = profiles["canonical_n16_32g"]
            rationale = (
                "Selected canonical_n16_32g because preference='canonical_qualified_only'. "
                "Unseen GPUs still require live N=1 -> N=4 -> N=8 -> N=16 requalification."
            )
            ceiling_exploration_candidates = [
                "rtx5090_32g_high_throughput_candidate",
                "rtx5090_32g_high_fidelity_720_candidate",
            ]
        elif prefer_qualified and eff_vram_gib >= 28.0 and eff_count == 1:
            chosen = profiles["canonical_n16_32g"]
            rationale = (
                f"prefer_qualified=True on {eff_vram_gib:.1f} GiB single GPU selected canonical_n16_32g "
                "(sole gpu_qualified reference; unseen GPUs still require live requalification)."
            )
            ceiling_exploration_candidates = (
                ["datacenter_80g_high_throughput_candidate", "datacenter_80g_high_fidelity_1024_candidate", "adaptive_high_end_custom_candidate"]
                if eff_vram_gib >= 68.0
                else (["pro_48g_high_throughput_candidate"] if eff_vram_gib >= 42.0 else ["rtx5090_32g_high_throughput_candidate", "rtx5090_32g_high_fidelity_720_candidate"])
            )
        elif eff_count >= 2 and eff_vram_gib >= 24.0:
            chosen = profiles["multi_gpu_sharded_candidate"]
            rationale = (
                f"Detected/specified {eff_count}x GPUs (>= {eff_vram_gib:.1f} GiB min per GPU); "
                "selected multi_gpu_sharded_candidate with disjoint per-GPU seed-sharded owners (no cross-GPU PhysX claim)."
            )
            ceiling_exploration_candidates = [
                "datacenter_80g_high_throughput_candidate",
                "datacenter_80g_high_fidelity_1024_candidate",
                "adaptive_high_end_custom_candidate",
            ]
        elif eff_vram_gib < 10.0:
            chosen = profiles["budget_8g_256_candidate"]
            rationale = (
                f"{eff_vram_gib:.1f} GiB GPU class (< 10 GiB); selected budget_8g_256_candidate "
                "(separately labeled 256x256 candidate; canonical 480x480 does not fit inside 8 GiB)."
            )
        elif eff_vram_gib < 14.0:
            chosen = profiles["entry_12g_candidate"]
            rationale = f"{eff_vram_gib:.1f} GiB GPU class [10, 14) GiB; selected entry_12g_candidate."
        elif eff_vram_gib < 20.0:
            chosen = profiles["midrange_16g_candidate"]
            rationale = f"{eff_vram_gib:.1f} GiB GPU class [14, 20) GiB; selected midrange_16g_candidate."
        elif eff_vram_gib < 28.0:
            if "l4" in lname and "l40" not in lname:
                chosen = profiles["cloud_l4_24g_candidate"]
                rationale = f"{eff_vram_gib:.1f} GiB L4-class GPU detected; selected cloud_l4_24g_candidate."
            else:
                chosen = profiles["workstation_24g_candidate"]
                rationale = f"{eff_vram_gib:.1f} GiB GPU class [20, 28) GiB; selected workstation_24g_candidate."
        elif eff_vram_gib < 42.0:
            if preference == "max_fidelity":
                chosen = profiles["rtx5090_32g_high_fidelity_720_candidate"]
                rationale = (
                    f"{eff_vram_gib:.1f} GiB GPU class with preference='max_fidelity'; selected "
                    "rtx5090_32g_high_fidelity_720_candidate (720x720 OVRTX RTPT, separately labeled)."
                )
            elif preference == "max_throughput":
                chosen = profiles["rtx5090_32g_high_throughput_candidate"]
                rationale = (
                    f"{eff_vram_gib:.1f} GiB GPU class with preference='max_throughput'; selected "
                    "rtx5090_32g_high_throughput_candidate (Cert N=32, Render N=16, canonical 480x480)."
                )
            else:
                chosen = profiles["canonical_n16_32g"]
                rationale = (
                    f"{eff_vram_gib:.1f} GiB GPU class with preference='balanced'; selected canonical_n16_32g "
                    "(measured RTX 5090 reference; explore higher throughput/720x720 candidates separately)."
                )
                ceiling_exploration_candidates = [
                    "rtx5090_32g_high_throughput_candidate",
                    "rtx5090_32g_high_fidelity_720_candidate",
                ]
        elif eff_vram_gib < 68.0:
            chosen = profiles["pro_48g_high_throughput_candidate"]
            if preference == "max_fidelity":
                recommended_resolution_override = [720, 720]
                rationale = (
                    f"{eff_vram_gib:.1f} GiB Pro GPU class with preference='max_fidelity'; selected "
                    "pro_48g_high_throughput_candidate (43,008 MiB cap — NOT clamped to 32 GiB) "
                    "with separately labeled 720x720 fidelity override."
                )
            else:
                rationale = (
                    f"{eff_vram_gib:.1f} GiB Pro GPU class [42, 68) GiB; selected "
                    "pro_48g_high_throughput_candidate (43,008 MiB cap — NOT clamped to 32 GiB)."
                )
            ceiling_exploration_candidates = ["adaptive_high_end_custom_candidate"]
        else:
            if preference == "max_fidelity":
                chosen = profiles["datacenter_80g_high_fidelity_1024_candidate"]
                rationale = (
                    f"{eff_vram_gib:.1f} GiB datacenter GPU class with preference='max_fidelity'; selected "
                    "datacenter_80g_high_fidelity_1024_candidate (1024x1024 OVRTX RTPT, separately labeled)."
                )
            else:
                chosen = profiles["datacenter_80g_high_throughput_candidate"]
                rationale = (
                    f"{eff_vram_gib:.1f} GiB datacenter GPU class (>= 68 GiB); selected "
                    "datacenter_80g_high_throughput_candidate (Cert N=64, Render N=32, 73,728 MiB cap)."
                )
            ceiling_exploration_candidates = ["adaptive_high_end_custom_candidate"]

        if eff_count >= 2 and eff_vram_gib < 24.0 and eff_vram_gib > 0.0:
            rationale += (
                f" Note: {eff_count} GPUs reported, but min per-GPU VRAM ({eff_vram_gib:.1f} GiB) is below the 24 GiB "
                "multi-GPU sharded threshold; returning a conservative single-device profile for the smallest GPU."
            )

    return {
        "schema_version": "so101_profile_selection_v1",
        "selection_mode": selection_mode,
        "preference": preference,
        "prefer_qualified": prefer_qualified,
        "selected_profile_id": chosen.profile_id,
        "profile": chosen.to_dict(),
        "effective_gpu_vram_gib": eff_vram_gib,
        "effective_gpu_count": eff_count,
        "effective_gpu_name": eff_name or None,
        "recommended_resolution_override": recommended_resolution_override,
        "ceiling_exploration_candidates": ceiling_exploration_candidates,
        "forced_downgrade": False,
        "simulator_stack": "isaac_lab_3.1_newton_ovphysx_ovrtx",
        "same_task_semantics_and_certification": True,
        "qualification_status": chosen.qualification.status,
        "requires_live_qualification": chosen.qualification.status != "gpu_qualified",
        "rationale": rationale,
    }


def list_hardware_profiles(path: Path | None = None) -> list[HardwareProfile]:
    """Return hardware profiles in deterministic key order."""
    profiles = load_hardware_profiles(path)
    return [profiles[k] for k in sorted(profiles)]


def get_hardware_profile(profile_id: str, path: Path | None = None) -> HardwareProfile:
    """Fetch a single validated :class:`HardwareProfile` by ID."""
    profiles = load_hardware_profiles(path)
    if profile_id not in profiles:
        raise KeyError(f"Unknown hardware profile {profile_id!r}; expected one of {sorted(profiles)}")
    return profiles[profile_id]


def resolve_render_config(
    profile: HardwareProfile,
    *,
    renderer_variant: str | None = None,
    resolution_hw: tuple[int, int] | None = None,
    fps: int = M16_CONTROL_HZ,
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    camera_keys: tuple[str, ...] = M16_CAMERA_KEYS,
) -> RenderConfig:
    """Build and validate a :class:`RenderConfig` inheriting defaults from ``profile``."""
    cfg = RenderConfig(
        renderer_variant=profile.default_renderer_variant if renderer_variant is None else str(renderer_variant),
        resolution_hw=profile.default_resolution_hw if resolution_hw is None else (int(resolution_hw[0]), int(resolution_hw[1])),
        fps=int(fps),
        camera_keys=tuple(camera_keys),
        environment_profile=str(environment_profile),
    )
    cfg.validate()
    return cfg


def validate_stage1_cert_gate(
    receipt_path: str | Path,
    *,
    expected_task_id: str | None = None,
    expected_scene_digest: str | None = None,
    expected_embodiment_digest: str | None = None,
    expected_calibration_id: str | None = None,
    expected_motor_profile: str | None = None,
    expected_profile_id: str | None = None,
    expected_environment_profile: str | None = None,
    robot_usd_path: str | Path | None = None,
    expected_robot_usd_sha256: str | None = None,
    owner_receipt_path: str | Path | None = None,
    analytical_usd_path: str | Path | None = None,
    analytical_manifest_path: str | Path | None = None,
    analytical_manifest_sha256: str | None = None,
    require_dual_asset_evidence: bool = False,
    expected_effective_scene_digest: str | None = None,
    expected_job_identity_digest: str | None = None,
    expected_run_request_digest: str | None = None,
    expected_job_spec_digest: str | None = None,
    expected_receipt_sha256: str | None = None,
    supported_source_proof: Mapping[str, Any] | None = None,
    allowed_sources: Sequence[str] = DEFAULT_ALLOWED_CERT_SOURCES,
    allow_seed_pools: Sequence[str] | None = None,
    require_robot_usd_sha: bool = False,
    require_owner_provenance: bool = False,
    allow_noncanonical_robot_usd: bool = False,
) -> dict[str, Any]:
    """Enforce strict physical certification provenance before Stage 2 rendering (fail-closed).

    Never treats hash-shaped strings or self-reported JSON receipts as physical evidence.
    ``ready_for_stage2_render`` and ``physical_certification_proven`` become ``True`` only
    when BOTH the actual resolved robot USD bytes on disk AND owner-produced Stage 1
    provenance artifacts are rehashed and match.
    """
    rp = Path(receipt_path).expanduser().resolve()
    if not rp.is_file():
        raise FileNotFoundError(f"Stage 1 certification receipt not found: {rp}")
    actual_receipt_sha256 = sha256_file(rp)
    if expected_receipt_sha256 is not None:
        if not _is_valid_sha256(expected_receipt_sha256):
            raise ValueError(f"Invalid expected_receipt_sha256: {expected_receipt_sha256!r}")
        if actual_receipt_sha256 != expected_receipt_sha256:
            raise ValueError(
                f"Stage 1 receipt SHA-256 mismatch: {actual_receipt_sha256} != {expected_receipt_sha256}"
            )
    data = _load_json_strict(rp)
    if not isinstance(data, Mapping):
        raise ValueError(f"Stage 1 receipt must be a JSON object: {rp}")
    if data.get("stage") != "stage1_batched_cert":
        raise ValueError(f"Expected stage='stage1_batched_cert', got {data.get('stage')!r}")
    if data.get("receipt_schema_version") != "stage1_cert_receipt_v2":
        raise ValueError(
            f"Expected receipt_schema_version='stage1_cert_receipt_v2', got {data.get('receipt_schema_version')!r}"
        )

    prov = data.get("provenance")
    if not isinstance(prov, Mapping):
        raise ValueError("Stage 1 receipt missing required 'provenance' object")

    from .tasks import TASK_REGISTRY

    task_id = prov.get("task_id")
    supported_source_context = None
    if task_id == "cooperative_stack_bimanual_supported_v0":
        from bimanual_so101.factory.tasks.supported_three.stage2_admission import verify_source
        supported_source_context = verify_source(rp,owner_receipt_path,expected_receipt_sha256,supported_source_proof)
    if task_id == "multicolor_cube_sort_v1" and supported_source_proof is not None:
        from bimanual_so101.factory.tasks.multicolor_stage2_admission import verify_source
        supported_source_context = verify_source(rp,owner_receipt_path,expected_receipt_sha256,supported_source_proof)
    if not isinstance(task_id, str) or task_id not in TASK_REGISTRY:
        raise ValueError(f"Stage 1 provenance task_id invalid/unregistered: {task_id!r}")
    if task_id not in STAGE1_SUPPORTED_TASKS:
        raise ValueError(
            f"Stage 1 provenance task_id {task_id!r} is NOT supported by rigid Stage 1 gate "
            f"(supported: {list(STAGE1_SUPPORTED_TASKS)})"
        )
    if expected_task_id is not None and task_id != expected_task_id:
        raise ValueError(f"Stage 1 provenance task_id {task_id!r} != expected {expected_task_id!r}")

    canon_emb = canonical_so101_embodiment()
    req_scene = expected_scene_digest if expected_scene_digest is not None else TASK_REGISTRY[task_id].scene_spec.spec_digest()
    req_emb = expected_embodiment_digest if expected_embodiment_digest is not None else canon_emb.spec_digest()
    for digest_key, expected_val in (
        ("scene_digest", req_scene),
        ("embodiment_digest", req_emb),
    ):
        dv = prov.get(digest_key)
        if not _is_valid_sha256(dv):
            raise ValueError(f"Stage 1 provenance {digest_key} missing or invalid 64-hex SHA-256")
        if dv != expected_val:
            raise ValueError(f"Stage 1 provenance {digest_key} mismatch: {dv} != {expected_val}")

    req_calib = expected_calibration_id if expected_calibration_id is not None else CANONICAL_CALIBRATION_ID
    calib_id = prov.get("calibration_id")
    if not isinstance(calib_id, str) or calib_id not in SUPPORTED_CALIBRATION_IDS:
        raise ValueError(
            f"Stage 1 provenance calibration_id invalid/unsupported: {calib_id!r} "
            f"(supported: {list(SUPPORTED_CALIBRATION_IDS)})"
        )
    if calib_id != req_calib:
        raise ValueError(f"Stage 1 provenance calibration_id {calib_id!r} != expected {req_calib!r}")

    top_motor = data.get("motor_profile")
    prov_motor = prov.get("motor_profile")
    if not isinstance(prov_motor, str) or not prov_motor.strip() or prov_motor != top_motor:
        raise ValueError(
            f"Stage 1 provenance motor_profile {prov_motor!r} mismatches top-level {top_motor!r}"
        )
    if prov_motor not in MOTOR_EQUIVALENCE_PROFILES:
        raise ValueError(f"Stage 1 provenance motor_profile unknown: {prov_motor!r}")
    if MOTOR_EQUIVALENCE_PROFILES[prov_motor].deferred_hazard is not None:
        raise ValueError(f"Stage 1 provenance motor_profile {prov_motor!r} is deferred due to hazard")
    if expected_motor_profile is not None and prov_motor != expected_motor_profile:
        raise ValueError(
            f"Stage 1 provenance motor_profile {prov_motor!r} != expected {expected_motor_profile!r}"
        )

    profiles = load_hardware_profiles()
    profile_id = prov.get("profile_id")
    if not isinstance(profile_id, str) or profile_id not in profiles:
        raise ValueError(f"Stage 1 provenance profile_id invalid/unregistered: {profile_id!r}")
    if expected_profile_id is not None and profile_id != expected_profile_id:
        raise ValueError(f"Stage 1 provenance profile_id {profile_id!r} != expected {expected_profile_id!r}")
    if not _is_strict_int(data.get("num_envs")) or data["num_envs"] < 1:
        raise ValueError(f"Stage 1 receipt num_envs must be strict int >= 1, got {data.get('num_envs')!r}")

    source = prov.get("source")
    if not isinstance(source, str) or source not in set(allowed_sources):
        raise ValueError(f"Stage 1 provenance source {source!r} not in allowed_sources {sorted(allowed_sources)}")
    if source == "plan_bundle_bridge" and not _is_valid_sha256(prov.get("plan_bundle_manifest_sha256")):
        raise ValueError(
            "Stage 1 provenance source='plan_bundle_bridge' requires valid 64-hex "
            "provenance.plan_bundle_manifest_sha256"
        )

    owner = prov.get("owner")
    if not isinstance(owner, str) or not owner.strip() or owner.strip().lower() == "unknown":
        raise ValueError(f"Stage 1 provenance owner invalid: {owner!r}")

    env_profile = prov.get("environment_profile")
    top_env_profile = data.get("environment_profile")
    if not isinstance(env_profile, str) or not env_profile.strip() or env_profile != top_env_profile:
        raise ValueError(
            f"Stage 1 provenance environment_profile {env_profile!r} mismatches top-level {top_env_profile!r}"
        )
    if env_profile not in SUPPORTED_ENV_PROFILES:
        raise ValueError(f"Stage 1 provenance environment_profile unsupported: {env_profile!r}")
    if expected_environment_profile is not None and env_profile != expected_environment_profile:
        raise ValueError(
            f"Stage 1 provenance environment_profile {env_profile!r} != expected {expected_environment_profile!r}"
        )

    # Exact robot USD byte binding (never accept arbitrary hash-shaped strings alone!).
    canonical_usd_sha = canon_emb.expected_robot_usd_sha256
    usd_sha = prov.get("robot_usd_sha256")
    actual_usd_sha: str | None = None
    resolved_usd: Path | None = None
    if usd_sha is not None and not _is_valid_sha256(usd_sha):
        raise ValueError(f"Stage 1 provenance robot_usd_sha256 invalid: {usd_sha!r}")
    if robot_usd_path is not None:
        resolved_usd = Path(robot_usd_path).expanduser().resolve()
        if not resolved_usd.is_file() or resolved_usd.stat().st_size <= 0:
            raise FileNotFoundError(f"Robot USD file missing or empty: {resolved_usd}")
        actual_usd_sha = sha256_file(resolved_usd)
        if not _is_valid_sha256(usd_sha):
            raise ValueError("Stage 1 provenance robot_usd_sha256 is required when verifying robot_usd_path")
        if usd_sha != actual_usd_sha:
            raise ValueError(
                f"Stage 1 provenance robot_usd_sha256 ({usd_sha}) does not match actual USD file bytes "
                f"{resolved_usd.name} ({actual_usd_sha})"
            )
    if expected_robot_usd_sha256 is not None:
        if not _is_valid_sha256(expected_robot_usd_sha256):
            raise ValueError(f"Invalid expected_robot_usd_sha256: {expected_robot_usd_sha256!r}")
        if usd_sha != expected_robot_usd_sha256:
            raise ValueError(
                f"Stage 1 provenance robot_usd_sha256 ({usd_sha!r}) != expected ({expected_robot_usd_sha256})"
            )
        if actual_usd_sha is not None and actual_usd_sha != expected_robot_usd_sha256:
            raise ValueError(
                f"Actual robot USD file bytes ({actual_usd_sha}) != expected ({expected_robot_usd_sha256})"
            )
    if require_robot_usd_sha:
        if robot_usd_path is None and expected_robot_usd_sha256 is None:
            raise ValueError(
                "require_robot_usd_sha=True requires an actual robot_usd_path file or expected_robot_usd_sha256 "
                "(unverified hash-shaped strings are refused)"
            )
        if not _is_valid_sha256(usd_sha):
            raise ValueError("Stage 1 provenance robot_usd_sha256 is required for live dispatch")
        if not allow_noncanonical_robot_usd and usd_sha != canonical_usd_sha:
            raise ValueError(
                f"Stage 1 provenance robot_usd_sha256 ({usd_sha}) != canonical asset_manifest USD SHA-256 "
                f"({canonical_usd_sha})"
            )
        if not allow_noncanonical_robot_usd and actual_usd_sha is not None and actual_usd_sha != canonical_usd_sha:
            raise ValueError(
                f"Actual robot USD bytes ({actual_usd_sha}) != canonical asset_manifest USD SHA-256 "
                f"({canonical_usd_sha})"
            )

    if not _is_strict_int(prov.get("control_hz")) or prov["control_hz"] != M16_CONTROL_HZ:
        raise ValueError(f"Stage 1 provenance control_hz must be {M16_CONTROL_HZ}, got {prov.get('control_hz')!r}")
    if not _is_strict_int(prov.get("physics_hz")) or prov["physics_hz"] != M16_PHYSICS_HZ:
        raise ValueError(f"Stage 1 provenance physics_hz must be {M16_PHYSICS_HZ}, got {prov.get('physics_hz')!r}")

    ctrl = data.get("control_evidence")
    if not isinstance(ctrl, Mapping):
        raise ValueError("Stage 1 receipt missing required 'control_evidence' object")
    if not _is_strict_int(ctrl.get("control_hz")) or ctrl["control_hz"] != M16_CONTROL_HZ:
        raise ValueError(f"control_evidence.control_hz must be {M16_CONTROL_HZ}")
    if not _is_strict_int(ctrl.get("physics_hz")) or ctrl["physics_hz"] != M16_PHYSICS_HZ:
        raise ValueError(f"control_evidence.physics_hz must be {M16_PHYSICS_HZ}")
    if not _is_strict_int(ctrl.get("decimation")) or ctrl["decimation"] != M16_DECIMATION:
        raise ValueError(f"control_evidence.decimation must be {M16_DECIMATION}")
    for ck, expected_num, tol in (
        ("strict_effort_limit_nm", float(STRICT_EFFORT_LIMIT_NM), 1e-6),
        ("kp", float(EXPECTED_KP), 1e-6),
        ("kd", float(EXPECTED_KD), 1e-6),
        ("computed_minus_applied_tol_nm", float(COMPUTED_VS_APPLIED_TOL_NM), 1e-12),
    ):
        val = ctrl.get(ck)
        if not _is_strict_pos_finite(val):
            raise ValueError(f"control_evidence.{ck} must be positive finite number, got {val!r}")
        if abs(float(val) - expected_num) > tol:
            raise ValueError(f"control_evidence.{ck}={val} != canonical {expected_num}")

    certified = data.get("certified_records")
    ledger = data.get("ledger")
    if not isinstance(certified, list) or not certified:
        raise ValueError("Stage 1 receipt 'certified_records' must be a non-empty list")
    if not isinstance(ledger, list) or not ledger:
        raise ValueError("Stage 1 receipt 'ledger' must be a non-empty list")

    attempted_cnt = data.get("attempted_count")
    accepted_cnt = data.get("accepted_count")
    rejected_cnt = data.get("rejected_count")
    if not (_is_strict_int(attempted_cnt) and attempted_cnt == len(ledger)):
        raise ValueError(f"attempted_count={attempted_cnt!r} != len(ledger)={len(ledger)}")
    if not (_is_strict_int(accepted_cnt) and accepted_cnt == len(certified)):
        raise ValueError(f"accepted_count={accepted_cnt!r} != len(certified_records)={len(certified)}")
    if not (_is_strict_int(rejected_cnt) and rejected_cnt == len(ledger) - len(certified)):
        raise ValueError(f"rejected_count={rejected_cnt!r} != {len(ledger) - len(certified)}")

    verified = verify_stage2_certified_inputs(
        certified,
        ledger,
        base_dir=rp.parent,
        expected_control_hz=M16_CONTROL_HZ,
        allow_seed_pools=allow_seed_pools,
        task_id=task_id,
        environment_profile=env_profile,
        target_pads_xy=prov.get("target_pads_xy"),
        scene_provenance=prov,
        supported_source_context=supported_source_context,
    )

    if expected_effective_scene_digest is not None:
        if not _is_valid_sha256(expected_effective_scene_digest):
            raise ValueError(f"Invalid expected_effective_scene_digest: {expected_effective_scene_digest!r}")
        if prov.get("effective_scene_digest") != expected_effective_scene_digest:
            raise ValueError(
                f"Stage 1 provenance effective_scene_digest mismatch: "
                f"{prov.get('effective_scene_digest')!r} != {expected_effective_scene_digest}"
            )
    if expected_job_identity_digest is not None:
        if not _is_valid_sha256(expected_job_identity_digest):
            raise ValueError(f"Invalid expected_job_identity_digest: {expected_job_identity_digest!r}")
        if prov.get("job_identity_digest") != expected_job_identity_digest:
            raise ValueError(
                f"Stage 1 provenance job_identity_digest mismatch: "
                f"{prov.get('job_identity_digest')!r} != {expected_job_identity_digest}"
            )
    if expected_run_request_digest is not None:
        if not _is_valid_sha256(expected_run_request_digest):
            raise ValueError(f"Invalid expected_run_request_digest: {expected_run_request_digest!r}")
        if prov.get("run_request_digest") != expected_run_request_digest:
            raise ValueError(
                f"Stage 1 provenance run_request_digest mismatch: "
                f"{prov.get('run_request_digest')!r} != {expected_run_request_digest}"
            )
    if prov.get("job_spec") is not None:
        from .contracts import compute_job_spec_digest

        js_doc = prov["job_spec"]
        if not isinstance(js_doc, Mapping) or js_doc.get("schema_version") != "so101_factory_job_spec_v1":
            raise ValueError("Stage 1 provenance job_spec must be a valid so101_factory_job_spec_v1 object")
        recomp_js = compute_job_spec_digest(js_doc)
        if js_doc.get("job_spec_digest") != recomp_js or prov.get("job_spec_digest") != recomp_js:
            raise ValueError("Stage 1 provenance job_spec digest mismatch")
    if expected_job_spec_digest is not None:
        if not _is_valid_sha256(expected_job_spec_digest):
            raise ValueError(f"Invalid expected_job_spec_digest: {expected_job_spec_digest!r}")
        if prov.get("job_spec_digest") != expected_job_spec_digest:
            raise ValueError(
                f"Stage 1 provenance job_spec_digest mismatch: "
                f"{prov.get('job_spec_digest')!r} != {expected_job_spec_digest}"
            )
    if task_id == "bimanual_cube_sort_v1" and isinstance(prov.get("scene_overrides"), Mapping) and prov.get("target_pads_xy") is not None:
        pads_norm = _normalize_sort_target_pads_xy(prov.get("target_pads_xy"))
        sc_ov = prov["scene_overrides"]
        for ov_k, pad_k in (("left_pad_xy_usd", "LeftTargetPad"), ("right_pad_xy_usd", "RightTargetPad")):
            if ov_k in sc_ov:
                ov_xy = [float(sc_ov[ov_k][0]), float(sc_ov[ov_k][1])]
                if max(abs(ov_xy[0] - pads_norm[pad_k][0]), abs(ov_xy[1] - pads_norm[pad_k][1])) > 1e-6:
                    raise ValueError(
                        f"Stage 1 provenance scene_overrides[{ov_k!r}]={ov_xy} conflicts with target_pads_xy[{pad_k!r}]={pads_norm[pad_k]}"
                    )

    if require_owner_provenance and owner_receipt_path is None:
        raise ValueError("owner_receipt_path is required when require_owner_provenance=True")
    owner_prov: dict[str, Any] | None = None
    if owner_receipt_path is not None:
        if not _is_valid_sha256(usd_sha):
            raise ValueError("Stage 1 provenance robot_usd_sha256 is required to verify owner provenance")
        owner_prov = verify_stage1_owner_provenance(
            owner_receipt_path,
            stage1_receipt_path=rp,
            expected_robot_usd_sha256=usd_sha,
            expected_environment_profile=env_profile,
            expected_profile_id=expected_profile_id if expected_profile_id is not None else profile_id,
            expected_task_id=task_id,
            expected_npz_hashes=verified["npz_hashes_verified"],
            expected_attempted_count=int(attempted_cnt),
            expected_accepted_count=int(accepted_cnt),
            expected_rejected_count=int(rejected_cnt),
            expected_effective_scene_digest=expected_effective_scene_digest,
            expected_job_identity_digest=expected_job_identity_digest,
            expected_run_request_digest=expected_run_request_digest,
            expected_coop_replan_meta=verified.get("coop_replan_verified"),
        )

    dual_args_supplied = [
        analytical_usd_path is not None and bool(str(analytical_usd_path).strip()),
        analytical_manifest_path is not None and bool(str(analytical_manifest_path).strip()),
        analytical_manifest_sha256 is not None and bool(str(analytical_manifest_sha256).strip()),
    ]
    dual_asset_evidence_verified = False
    dual_digest: str | None = None
    if any(dual_args_supplied) or require_dual_asset_evidence:
        if not all(dual_args_supplied):
            raise ValueError(
                "Dual-asset evidence verification requires all three: "
                "analytical_usd_path, analytical_manifest_path, analytical_manifest_sha256"
            )
        if resolved_usd is None or owner_receipt_path is None:
            raise ValueError(
                "Dual-asset evidence verification requires actual robot_usd_path and owner_receipt_path"
            )
        from bimanual_so101.core.dual_assets import (
            build_asset_contract,
            check_stage1_dual_evidence,
            dual_asset_contract_digest,
        )

        dual_c = build_asset_contract(
            resolved_usd,
            analytical_usd_path,
            analytical_manifest_path,
            analytical_manifest_sha256,
        )
        check_stage1_dual_evidence(rp, owner_receipt_path, dual_c, resolved_usd)
        dual_asset_evidence_verified = True
        dual_digest = dual_asset_contract_digest(dual_c)

    robot_usd_file_verified = bool(resolved_usd is not None and actual_usd_sha == usd_sha)
    canonical_robot_usd_verified = bool(robot_usd_file_verified and actual_usd_sha == canonical_usd_sha)
    owner_provenance_verified = bool(owner_prov is not None)
    physical_certification_proven = bool(
        owner_provenance_verified and robot_usd_file_verified and canonical_robot_usd_verified
    )
    ready_for_stage2_render = bool(
        owner_provenance_verified
        and robot_usd_file_verified
        and (canonical_robot_usd_verified or allow_noncanonical_robot_usd)
    )
    ready_for_live_dual_asset_stage2 = bool(ready_for_stage2_render and dual_asset_evidence_verified)
    if physical_certification_proven:
        gate_status = "PASS_PROVEN_PHYSICAL_CERT"
    elif ready_for_stage2_render:
        gate_status = "PASS_NONCANONICAL_UNQUALIFIED"
    else:
        gate_status = "HOLD_SCHEMA_ONLY_UNPROVEN_PHYSICAL"

    return {
        "ok": True,
        "gate_status": gate_status,
        "schema_and_artifact_checks_passed": True,
        "robot_usd_file_verified": robot_usd_file_verified,
        "canonical_robot_usd_verified": canonical_robot_usd_verified,
        "robot_usd_sha256": usd_sha,
        "dual_asset_evidence_verified": dual_asset_evidence_verified,
        "dual_asset_contract_digest": dual_digest,
        "owner_provenance_verified": owner_provenance_verified,
        "owner_provenance": owner_prov,
        "physical_certification_proven": physical_certification_proven,
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "receipt_path": str(rp),
        "receipt_sha256": actual_receipt_sha256,
        "provenance": dict(prov),
        "control_evidence": dict(ctrl),
        "certified_records": [dict(r) for r in certified],
        "ledger": [dict(r) for r in ledger],
        "certified_count": verified["certified_count"],
        "verified_against_ledger": verified["verified_against_ledger"],
        "ledger_present": True,
        "ledger_total_attempts": verified["ledger_total_attempts"],
        "ledger_rejected_count": verified["ledger_rejected_count"],
        "npz_hashes_verified": verified["npz_hashes_verified"],
        "seed_check": verified["seed_check"],
        "ready_for_stage2_render": ready_for_stage2_render,
        "ready_for_live_dual_asset_stage2": ready_for_live_dual_asset_stage2,
        "gpu_touched": False,
    }


__all__ = [
    "CANONICAL_CALIBRATION_ID",
    "CANONICAL_MOTOR_PROFILE",
    "DEFAULT_ALLOWED_CERT_SOURCES",
    "HARDWARE_PROFILES_JSON_PATH",
    "MIN_STAGE_HOLD_SNAPSHOTS_20HZ",
    "MIN_STRICT_DWELL_STEPS_20HZ",
    "RELAXED_REQUIRED_FLAGS",
    "REQUIRED_STAGE1_NPZ_KEYS",
    "REQUIRED_STAGE1_NPZ_KEYS_MULTI_OBJECT",
    "STAGE1_SUPPORTED_TASKS",
    "STRICT_REQUIRED_FLAGS",
    "SUPPORTED_CALIBRATION_IDS",
    "TERMINAL_SUCCESS_PHASE",
    "VALID_STAGE1_PHASES",
    "get_hardware_profile",
    "list_hardware_profiles",
    "load_hardware_profiles",
    "resolve_render_config",
    "validate_stage1_cert_gate",
    "verify_stage1_owner_provenance",
    "verify_stage2_certified_inputs",
]
