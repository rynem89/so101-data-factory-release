"""Native Isaac Lab 3.1 scene builder and Stage-1 record validator for ``cooperative_stack_bimanual_v1``.

Constructs the 3-cube rigid tabletop scene (``BlueBaseBlock``, ``RedCubeMid``,
``GreenCubeTop``, ``Table``) with complete contact sensor bindings via
``build_task_contact_bindings`` without modifying shared ``task_scene_builders.py``.

Also provides ``validate_cooperative_bimanual_stage1_record()`` enforcing BOTH
measured online replan boundaries, ``MeasuredTowerSettleState`` invariants,
latch-to-replan freshness, exact float64 SHA-256 phase tapes, commanded suffix
parity, concurrent dual-arm motion, and 3-cube tower stability.

Never launches Kit, allocates CUDA memory, or steps physics.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.core.geometry import CUBE_EDGE_M, CUBE_MASS_KG, TABLE_BOX
from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_IMAGE_HW,
    M16_PHYSICS_HZ,
    MOTOR_EQUIVALENCE_PROFILES,
    STRICT_HOME_TOL_DEG,
    STRICT_WRIST_CAM_CLEARANCE_M,
    build_contract_for_profile,
)
from bimanual_so101.factory.contracts import canonical_so101_embodiment, check_seed_pool_conflicts
from bimanual_so101.factory.tasks.cooperative_stack_bimanual import (
    COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M,
    COOP_BIMANUAL_NOMINAL_BLUE_XY_USD,
    COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD,
    COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD,
    COOP_BIMANUAL_NOMINAL_RED_XY_USD,
    COOP_BIMANUAL_NOMINAL_TARGET_XY_USD,
    COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG,
    COOP_BIMANUAL_TASK_ID,
    MeasuredTowerSettleState,
    validate_cooperative_bimanual_overrides,
)
from bimanual_so101.factory.tasks.cooperative_stack_native import (
    MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG,
    MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M,
    MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M,
    compute_phase2_tape_sha256,
)
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.sim.task_scene_builders import (
    _apply_camera_cfgs,
    _attach_contact_sensors,
    _attach_lighting_and_layout,
    _build_task_arm_cfg,
    _make_dynamic_cube_cfg,
    _make_kinematic_cuboid_cfg,
    _yaw_deg_to_xyzw,
    build_task_contact_bindings,
    validate_camera_customization,
)

COOP_BIMANUAL_DYNAMIC_PRIMS: tuple[str, ...] = ("BlueBaseBlock", "RedCubeMid", "GreenCubeTop")
COOP_BIMANUAL_STATIC_PRIMS: tuple[str, ...] = ("Table",)
COOP_BIMANUAL_OBJECT_ATTR_MAP: dict[str, str] = {
    "BlueBaseBlock": "blue_base_block",
    "RedCubeMid": "red_cube_mid",
    "GreenCubeTop": "green_cube_top",
}

__all__ = [
    "COOP_BIMANUAL_DYNAMIC_PRIMS",
    "COOP_BIMANUAL_OBJECT_ATTR_MAP",
    "COOP_BIMANUAL_STATIC_PRIMS",
    "build_cooperative_bimanual_stack_native_scene_cfg",
    "validate_cooperative_bimanual_stage1_record",
]


def build_cooperative_bimanual_stack_native_scene_cfg(
    *,
    physics_backend: str = "ov_physx",
    renderer_variant: str = "ovrtx_pathtraced",
    motor_profile_name: str = "ov_physx_fallback",
    num_envs: int = 1,
    enable_cameras: bool = True,
    enable_contacts: bool = True,
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    arm_layout_preset: str = "tabletop_parallel_v1",
    home_pose_preset: str = "folded_home_v1",
    resolution_hw: tuple[int, int] = M16_IMAGE_HW,
    overview_camera_preset: str | None = None,
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
    scene_overrides: Mapping[str, Any] | None = None,
    robot_usd_path: str | Path | None = None,
    enable_shadows: bool = True,
    async_rendering: bool = False,
    allow_cond_m_hazard: bool = False,
    contact_capacity: int | None = None,
    constraint_capacity: int | None = None,
) -> SimpleNamespace:
    """Build CPU-safe Isaac Lab 3.1 ``SimulationCfg`` + ``InteractiveSceneCfg`` for 3-cube bimanual stacking."""
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    res_hw, ov_preset_spec, clean_poses = validate_camera_customization(
        resolution_hw=resolution_hw,
        overview_camera_preset=overview_camera_preset,
        custom_camera_poses=custom_camera_poses,
    )
    if motor_profile_name not in MOTOR_EQUIVALENCE_PROFILES:
        raise ValueError(f"Unknown motor_profile_name {motor_profile_name!r}")
    profile = MOTOR_EQUIVALENCE_PROFILES[motor_profile_name]
    profile.validate_allowed(allow_cond_m_hazard=allow_cond_m_hazard)
    if profile.physics_backend != physics_backend:
        raise ValueError(
            f"motor_profile_name={motor_profile_name!r} targets backend {profile.physics_backend!r}, "
            f"got physics_backend={physics_backend!r}"
        )

    clean_ov = validate_cooperative_bimanual_overrides(scene_overrides)
    green_side = str(clean_ov.get("green_spawn_side", "right"))
    blue_xy = tuple(clean_ov.get("blue_cube_xy_usd", COOP_BIMANUAL_NOMINAL_BLUE_XY_USD))
    red_xy = tuple(clean_ov.get("red_cube_xy_usd", COOP_BIMANUAL_NOMINAL_RED_XY_USD))
    green_default = (
        COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD if green_side == "left" else COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD
    )
    green_xy = tuple(clean_ov.get("green_cube_xy_usd", green_default))
    target_xy = tuple(clean_ov.get("stack_target_xy_usd", COOP_BIMANUAL_NOMINAL_TARGET_XY_USD))
    blue_yaw = float(clean_ov.get("blue_cube_yaw_deg", 0.0))
    red_yaw = float(clean_ov.get("red_cube_yaw_deg", 0.0))
    green_yaw = float(clean_ov.get("green_cube_yaw_deg", 0.0))

    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.utils import configclass
    from bimanual_so101.sim.presets import build_physics_cfg
    from bimanual_so101.sim.solver_guards import DEFAULT_CONSTRAINT_CAPACITY, DEFAULT_CONTACT_CAPACITY

    contract = build_contract_for_profile(environment_profile)
    fields: dict[str, Any] = {
        "__annotations__": {},
        "left_arm": _build_task_arm_cfg(
            "left",
            motor_profile_name=motor_profile_name,
            arm_layout_preset=arm_layout_preset,
            home_pose_preset=home_pose_preset,
            robot_usd_path=robot_usd_path,
            allow_cond_m_hazard=allow_cond_m_hazard,
        ),
        "right_arm": _build_task_arm_cfg(
            "right",
            motor_profile_name=motor_profile_name,
            arm_layout_preset=arm_layout_preset,
            home_pose_preset=home_pose_preset,
            robot_usd_path=robot_usd_path,
            allow_cond_m_hazard=allow_cond_m_hazard,
        ),
        "table": _make_kinematic_cuboid_cfg(
            "{ENV_REGEX_NS}/Table",
            TABLE_BOX.size,
            TABLE_BOX.position,
            TABLE_BOX.color_rgb,
            roughness=0.6,
        ),
        "blue_base_block": _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/BlueBaseBlock",
            CUBE_EDGE_M,
            0.070,
            (float(blue_xy[0]), float(blue_xy[1]), 0.020),
            (0.14, 0.36, 0.86),
            rot_xyzw=_yaw_deg_to_xyzw(blue_yaw),
        ),
        "red_cube_mid": _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/RedCubeMid",
            CUBE_EDGE_M,
            CUBE_MASS_KG,
            (float(red_xy[0]), float(red_xy[1]), 0.020),
            (0.80, 0.10, 0.10),
            rot_xyzw=_yaw_deg_to_xyzw(red_yaw),
        ),
        "green_cube_top": _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/GreenCubeTop",
            CUBE_EDGE_M,
            CUBE_MASS_KG,
            (float(green_xy[0]), float(green_xy[1]), 0.020),
            (0.12, 0.68, 0.22),
            rot_xyzw=_yaw_deg_to_xyzw(green_yaw),
        ),
    }
    _attach_lighting_and_layout(fields, environment_profile=environment_profile, arm_layout_preset=arm_layout_preset)
    _apply_camera_cfgs(
        fields,
        contract=contract,
        renderer_variant=renderer_variant,
        resolution_hw=res_hw,
        ov_preset_spec=ov_preset_spec,
        clean_poses=clean_poses,
        enable_cameras=enable_cameras,
        enable_shadows=enable_shadows,
        async_rendering=async_rendering,
    )

    bindings = build_task_contact_bindings(COOP_BIMANUAL_DYNAMIC_PRIMS, COOP_BIMANUAL_STATIC_PRIMS)
    if enable_contacts:
        _attach_contact_sensors(fields, bindings)

    fields["__annotations__"] = {
        k: (type(v) if v is not None else Any) for k, v in fields.items() if k != "__annotations__"
    }
    scene_cls = configclass(type("CooperativeBimanualStackSceneCfg", (InteractiveSceneCfg,), fields))
    scene_cfg = scene_cls(num_envs=int(num_envs), env_spacing=4.0)
    physics_cfg = build_physics_cfg(physics_backend)
    if physics_backend == "newton_mjwarp":
        physics_cfg.solver_cfg.nconmax = int(contact_capacity or DEFAULT_CONTACT_CAPACITY)
        physics_cfg.solver_cfg.njmax = int(constraint_capacity or DEFAULT_CONSTRAINT_CAPACITY)
        physics_cfg.debug_mode = True
    sim_cfg = SimulationCfg(
        dt=1.0 / float(M16_PHYSICS_HZ),
        render_interval=M16_DECIMATION if enable_cameras else 1,
        physics=physics_cfg,
    )
    return SimpleNamespace(
        sim=sim_cfg,
        scene=scene_cfg,
        contract=contract,
        motor_profile=profile,
        physics_backend=physics_backend,
        renderer_variant=renderer_variant,
        environment_profile=environment_profile,
        task_id=COOP_BIMANUAL_TASK_ID,
        canonical_qualified=False,
        arm_layout_preset=arm_layout_preset,
        home_pose_preset=home_pose_preset,
        resolution_hw=res_hw,
        overview_camera_preset=overview_camera_preset,
        applied_overrides=clean_ov,
        stack_target_xy_usd=(float(target_xy[0]), float(target_xy[1])),
        green_spawn_side=green_side,
        dynamic_prims=COOP_BIMANUAL_DYNAMIC_PRIMS,
        static_prims=COOP_BIMANUAL_STATIC_PRIMS,
        contact_bindings=bindings,
        object_attr_map=dict(COOP_BIMANUAL_OBJECT_ATTR_MAP),
    )


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_strict_nonneg_finite(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val)) and float(val) >= 0.0


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _find_first_true_run(mask: np.ndarray, min_len: int, *, start_idx: int = 0) -> tuple[int, int] | None:
    run = 0
    for idx in range(int(start_idx), len(mask)):
        if bool(mask[idx]):
            run += 1
            if run >= int(min_len):
                return (idx - run + 1, idx + 1)
        else:
            run = 0
    return None


def _validate_drift_dict(drift: Any, label: str) -> None:
    if drift is None:
        return
    if not isinstance(drift, Mapping):
        raise ValueError(f"{label} latch_to_replan_drift must be a mapping")
    for dk, dmax in (
        ("xy_m", MEASURED_BASE_MAX_LATCH_TO_REPLAN_XY_DRIFT_M),
        ("z_m", MEASURED_BASE_MAX_LATCH_TO_REPLAN_Z_DRIFT_M),
        ("ang_deg", MEASURED_BASE_MAX_LATCH_TO_REPLAN_ANG_DRIFT_DEG),
    ):
        dv = drift.get(dk)
        if not _is_strict_nonneg_finite(dv) or float(dv) > dmax:
            raise ValueError(f"{label} latch_to_replan_drift.{dk}={dv!r} > {dmax}")


def validate_cooperative_bimanual_stage1_record(
    record: Mapping[str, Any],
    evaluator_summary: Mapping[str, Any],
    *,
    strict_flags: Mapping[str, Any] | None = None,
    expected_control_hz: int = M16_CONTROL_HZ,
    seed_purpose: str = "fresh_generation",
    allow_seed_pools: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed Stage 1 certified record & NPZ validator for ``cooperative_stack_bimanual_v1``.

    Verifies:
    - Disjoint seed pool compliance (rejects reserved/protected seeds).
    - Strict flags (all required concurrency, dual-boundary, and 3-cube stack flags True).
    - BOTH ``MeasuredTowerSettleState`` objects (stage 1 and stage 2) and latch-to-replan drift.
    - BOTH online replan summaries (``phase2_replan``, ``phase3_replan``), boundary ticks,
      and exact float64 SHA-256 digests via ``compute_phase2_tape_sha256``.
    - NPZ byte SHA-256, object trajectories, BOTH boundary snapshots matched to NPZ
      recordings, exact commanded suffix parity (``actions_12[bt1:bt2]`` vs
      ``phase2_replanned_actions_12_f64`` and ``actions_12[bt2:]`` vs
      ``phase3_replanned_actions_12_f64``), concurrent non-parked motion in Stage 1 & 2,
      3-cube vertical stack alignment/tilt/rest, and terminal folded-home dwell.
    """
    if not isinstance(record, Mapping) or not isinstance(evaluator_summary, Mapping):
        raise ValueError("record and evaluator_summary must be mappings")

    seed = record.get("seed")
    if not _is_strict_int(seed) or seed < 0:
        raise ValueError(f"record.seed must be strict non-negative int, got {seed!r}")
    seed_check = check_seed_pool_conflicts([int(seed)], purpose=seed_purpose, allowed_pools=allow_seed_pools)
    if not seed_check["ok"]:
        raise ValueError(f"Stage 1 record seed {seed} violates {seed_purpose!r} policy: {seed_check['conflicts']}")

    if strict_flags is not None:
        required_flags = (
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
        )
        for fk in required_flags:
            if strict_flags.get(fk) is not True:
                raise ValueError(f"strict_flags.{fk} must be strict bool True, got {strict_flags.get(fk)!r}")

    if evaluator_summary.get("reset_verified") is not True:
        raise ValueError("evaluator_summary.reset_verified must be strict bool True")
    if evaluator_summary.get("terminal_phase") != "tower3_home_settled":
        raise ValueError(f"evaluator_summary.terminal_phase={evaluator_summary.get('terminal_phase')!r} != 'tower3_home_settled'")
    if evaluator_summary.get("camera_clearance_verified") is not True:
        raise ValueError("evaluator_summary.camera_clearance_verified must be strict bool True")
    if evaluator_summary.get("collision_violations") != 0:
        raise ValueError(f"evaluator_summary.collision_violations={evaluator_summary.get('collision_violations')!r} != 0")

    min_conc_ia = evaluator_summary.get("min_concurrent_inter_arm_clearance_m")
    if not _is_strict_nonneg_finite(min_conc_ia) or float(min_conc_ia) < COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M - 1e-9:
        raise ValueError(
            f"evaluator_summary.min_concurrent_inter_arm_clearance_m={min_conc_ia!r} < {COOP_BIMANUAL_CONCURRENT_INTER_ARM_MIN_M}"
        )

    # Strictly parse and validate BOTH MeasuredTowerSettleState handoffs!
    b1_obj = MeasuredTowerSettleState.from_dict(evaluator_summary.get("measured_boundary1_state"))  # type: ignore[arg-type]
    b2_obj = MeasuredTowerSettleState.from_dict(evaluator_summary.get("measured_boundary2_state"))  # type: ignore[arg-type]
    if b1_obj.replan_stage != 1:
        raise ValueError(f"measured_boundary1_state.replan_stage must be 1, got {b1_obj.replan_stage}")
    if b2_obj.replan_stage != 2:
        raise ValueError(f"measured_boundary2_state.replan_stage must be 2, got {b2_obj.replan_stage}")
    if float(b2_obj.t_s) <= float(b1_obj.t_s):
        raise ValueError(f"Boundary 2 timestamp {b2_obj.t_s} must exceed Boundary 1 timestamp {b1_obj.t_s}")

    steps_exec = record.get("steps_executed")
    if not _is_strict_int(steps_exec) or steps_exec < 30:
        raise ValueError(f"record.steps_executed={steps_exec!r} invalid")

    if evaluator_summary.get("replan1_boundary_revalidated") is not True:
        raise ValueError("evaluator_summary.replan1_boundary_revalidated must be strict bool True")
    if evaluator_summary.get("replan2_boundary_revalidated") is not True:
        raise ValueError("evaluator_summary.replan2_boundary_revalidated must be strict bool True")

    bt1 = evaluator_summary.get("replan1_boundary_tick")
    bt2 = evaluator_summary.get("replan2_boundary_tick")
    if not _is_strict_int(bt1) or not _is_strict_int(bt2) or not (0 < int(bt1) < int(bt2) < int(steps_exec)):
        raise ValueError(f"Invalid boundary ticks bt1={bt1!r}, bt2={bt2!r} for steps_executed={steps_exec}")

    p2_rep = evaluator_summary.get("phase2_replan")
    p3_rep = evaluator_summary.get("phase3_replan")
    if not isinstance(p2_rep, Mapping) or not isinstance(p3_rep, Mapping):
        raise ValueError("evaluator_summary missing phase2_replan or phase3_replan mapping")

    for stage_idx, rep, exp_bt, lbl in (
        (1, p2_rep, int(bt1), "phase2_replan"),
        (2, p3_rep, int(bt2), "phase3_replan"),
    ):
        if (
            rep.get("replan_stage") != stage_idx
            or rep.get("replan_triggered") is not True
            or rep.get("replan_from_measured_tower") is not True
            or rep.get("used_measured_pose") is not True
            or rep.get("replan_boundary_revalidated") is not True
        ):
            raise ValueError(f"{lbl} failed mandatory measured-replan provenance flags")
        if not _is_strict_int(rep.get("replan_boundary_tick")) or int(rep["replan_boundary_tick"]) != exp_bt:
            raise ValueError(f"{lbl}.replan_boundary_tick={rep.get('replan_boundary_tick')!r} != {exp_bt}")
        if rep.get("phase_tape_dtype") != "float64":
            raise ValueError(f"{lbl}.phase_tape_dtype={rep.get('phase_tape_dtype')!r} != 'float64'")
        if not _is_valid_sha256(rep.get("phase_motion_sha256")):
            raise ValueError(f"{lbl}.phase_motion_sha256 invalid")
        _validate_drift_dict(rep.get("latch_to_replan_drift"), lbl)

    p2_ticks = p2_rep.get("phase_ticks")
    p3_ticks = p3_rep.get("phase_ticks")
    if not _is_strict_int(p2_ticks) or not _is_strict_int(p3_ticks) or int(p2_ticks) < 2 or int(p3_ticks) < 2:
        raise ValueError(f"Invalid replan phase_ticks: p2={p2_ticks!r}, p3={p3_ticks!r}")
    if int(bt1) + int(p2_ticks) != int(bt2):
        raise ValueError(f"bt1 ({bt1}) + phase2_ticks ({p2_ticks}) != bt2 ({bt2})")
    if int(bt2) + int(p3_ticks) != int(steps_exec):
        raise ValueError(f"bt2 ({bt2}) + phase3_ticks ({p3_ticks}) != steps_executed ({steps_exec})")

    # Cross-check record metadata vs evaluator_summary
    for k, exp_v in (
        ("replan1_boundary_tick", int(bt1)),
        ("phase2_ticks", int(p2_ticks)),
        ("phase2_motion_sha256", str(p2_rep["phase_motion_sha256"])),
        ("replan2_boundary_tick", int(bt2)),
        ("phase3_ticks", int(p3_ticks)),
        ("phase3_motion_sha256", str(p3_rep["phase_motion_sha256"])),
    ):
        if record.get(k) != exp_v:
            raise ValueError(f"record.{k}={record.get(k)!r} mismatches evaluator_summary ({exp_v!r})")

    npz_path = Path(str(record.get("cert_npz_path", "")))
    if not npz_path.is_file() or npz_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Certified NPZ not found or empty: {npz_path}")
    actual_npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    rec_npz_sha = record.get("cert_npz_sha256")
    if not _is_valid_sha256(rec_npz_sha) or rec_npz_sha != actual_npz_sha:
        raise ValueError(f"cert_npz_sha256 mismatch: record={rec_npz_sha!r} != actual={actual_npz_sha}")

    from bimanual_so101.factory.hard3_grasp_correction import verify_hard3_boundary_corrections
    verify_hard3_boundary_corrections(npz_path,actual_npz_sha,record)
    with np.load(npz_path, allow_pickle=False) as data:
        required_keys = (
            "q_20hz",
            "qd_20hz",
            "objects_20hz_xyzw",
            "object_names",
            "actions_12",
            "phases",
            "timestamps",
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
        missing_k = [k for k in required_keys if k not in data.files]
        if missing_k:
            raise ValueError(f"Certified NPZ {npz_path.name} missing required keys: {missing_k}")

        q_arr = np.asarray(data["q_20hz"], dtype=np.float64)
        act_arr = np.asarray(data["actions_12"], dtype=np.float32)
        objs = np.asarray(data["objects_20hz_xyzw"], dtype=np.float64)
        obj_names = [str(x) for x in data["object_names"].tolist()]
        ts = np.asarray(data["timestamps"], dtype=np.float64)

        if obj_names != list(COOP_BIMANUAL_DYNAMIC_PRIMS):
            raise ValueError(f"NPZ object_names={obj_names!r} != {list(COOP_BIMANUAL_DYNAMIC_PRIMS)!r}")
        t_steps = int(steps_exec)
        if q_arr.shape != (t_steps, 12) or act_arr.shape != (t_steps, 12) or objs.shape != (t_steps, 3, 13) or ts.shape != (t_steps,):
            raise ValueError(f"NPZ array shape mismatch for t_steps={t_steps}")
        if not (np.isfinite(q_arr).all() and np.isfinite(act_arr).all() and np.isfinite(objs).all() and np.isfinite(ts).all()):
            raise ValueError("NPZ contains non-finite values")

        # Verify scalar boundary ticks & timestamps
        for arr_key, exp_bt, t_key, b_obj in (
            ("replan1_boundary_tick", int(bt1), "replan1_boundary_t_s", b1_obj),
            ("replan2_boundary_tick", int(bt2), "replan2_boundary_t_s", b2_obj),
        ):
            bt_a = np.asarray(data[arr_key])
            if bt_a.ndim != 0 or bt_a.dtype != np.int64 or int(bt_a.item()) != exp_bt:
                raise ValueError(f"NPZ[{arr_key}] mismatch: {bt_a!r} (dtype={bt_a.dtype}) != int64 {exp_bt}")
            t_a = np.asarray(data[t_key])
            if t_a.ndim != 0 or t_a.dtype != np.float64 or not math.isfinite(float(t_a.item())):
                raise ValueError(f"NPZ[{t_key}] must be finite float64 scalar")
            if abs(float(t_a.item()) - float(ts[exp_bt])) > 1e-4 or abs(float(t_a.item()) - float(b_obj.t_s)) > 1e-5:
                raise ValueError(f"NPZ[{t_key}] mismatches timestamps[{exp_bt}] or MeasuredTowerSettleState.t_s")

        blue = objs[:, 0, :]
        red = objs[:, 1, :]
        green = objs[:, 2, :]

        # Verify Boundary 1 snapshot parity
        b1_arr = np.asarray(data["replan1_boundary_base_state_xyzw"])
        if b1_arr.shape != (13,) or b1_arr.dtype != np.float64 or not np.isfinite(b1_arr).all():
            raise ValueError("NPZ[replan1_boundary_base_state_xyzw] invalid dtype/shape")
        exp_b1_13 = np.array([*b1_obj.base_pose_xyzw, *b1_obj.base_lin_vel_mps, *b1_obj.base_ang_vel_rad_s], dtype=np.float64)
        if float(np.max(np.abs(b1_arr - exp_b1_13))) > 1e-6:
            raise ValueError("NPZ[replan1_boundary_base_state_xyzw] mismatches measured_boundary1_state")
        if float(np.max(np.abs(b1_arr.astype(np.float32) - blue[int(bt1)].astype(np.float32)))) > 1e-5:
            raise ValueError("NPZ[replan1_boundary_base_state_xyzw] mismatches objects_20hz_xyzw[bt1, BlueBaseBlock]")

        q1_arr = np.asarray(data["replan1_boundary_q_12"])
        if q1_arr.shape != (12,) or q1_arr.dtype != np.float64 or not np.isfinite(q1_arr).all():
            raise ValueError("NPZ[replan1_boundary_q_12] invalid dtype/shape")
        if float(np.max(np.abs(q1_arr.astype(np.float32) - q_arr[int(bt1)].astype(np.float32)))) > 1e-5:
            raise ValueError("NPZ[replan1_boundary_q_12] mismatches q_20hz[bt1]")
        f1_arr = np.asarray(data["replan1_boundary_forces"])
        if f1_arr.shape != (4,) or f1_arr.dtype != np.float64 or not np.isfinite(f1_arr).all():
            raise ValueError("NPZ[replan1_boundary_forces] must be float64 (4,)")
        if abs(float(f1_arr[0]) - float(b1_obj.base_table_force_n)) > 1e-6 or float(f1_arr[1]) >= 0.05 or float(f1_arr[2]) < 0.05 or float(f1_arr[3]) < STRICT_WRIST_CAM_CLEARANCE_M:
            raise ValueError(f"NPZ[replan1_boundary_forces] invalid or mismatched: {f1_arr.tolist()}")

        # Verify Boundary 2 snapshot parity (BOTH BlueBaseBlock and RedCubeMid!)
        b2_base_arr = np.asarray(data["replan2_boundary_base_state_xyzw"])
        b2_mid_arr = np.asarray(data["replan2_boundary_mid_state_xyzw"])
        if b2_base_arr.shape != (13,) or b2_base_arr.dtype != np.float64 or b2_mid_arr.shape != (13,) or b2_mid_arr.dtype != np.float64:
            raise ValueError("NPZ Boundary 2 state arrays must be float64 (13,)")
        exp_b2_base = np.array([*b2_obj.base_pose_xyzw, *b2_obj.base_lin_vel_mps, *b2_obj.base_ang_vel_rad_s], dtype=np.float64)
        assert b2_obj.mid_pose_xyzw is not None and b2_obj.mid_lin_vel_mps is not None and b2_obj.mid_ang_vel_rad_s is not None
        exp_b2_mid = np.array([*b2_obj.mid_pose_xyzw, *b2_obj.mid_lin_vel_mps, *b2_obj.mid_ang_vel_rad_s], dtype=np.float64)
        if float(np.max(np.abs(b2_base_arr - exp_b2_base))) > 1e-6:
            raise ValueError("NPZ[replan2_boundary_base_state_xyzw] mismatches measured_boundary2_state")
        if float(np.max(np.abs(b2_base_arr.astype(np.float32) - blue[int(bt2)].astype(np.float32)))) > 1e-5:
            raise ValueError("NPZ[replan2_boundary_base_state_xyzw] mismatches objects_20hz_xyzw[bt2, BlueBaseBlock]")
        if float(np.max(np.abs(b2_mid_arr - exp_b2_mid))) > 1e-6:
            raise ValueError("NPZ[replan2_boundary_mid_state_xyzw] mismatches measured_boundary2_state")
        if float(np.max(np.abs(b2_mid_arr.astype(np.float32) - red[int(bt2)].astype(np.float32)))) > 1e-5:
            raise ValueError("NPZ[replan2_boundary_mid_state_xyzw] mismatches objects_20hz_xyzw[bt2, RedCubeMid]")

        q2_arr = np.asarray(data["replan2_boundary_q_12"])
        if q2_arr.shape != (12,) or q2_arr.dtype != np.float64 or not np.isfinite(q2_arr).all():
            raise ValueError("NPZ[replan2_boundary_q_12] invalid dtype/shape")
        if float(np.max(np.abs(q2_arr.astype(np.float32) - q_arr[int(bt2)].astype(np.float32)))) > 1e-5:
            raise ValueError("NPZ[replan2_boundary_q_12] mismatches q_20hz[bt2]")
        f2_arr = np.asarray(data["replan2_boundary_forces"])
        if f2_arr.shape != (5,) or f2_arr.dtype != np.float64 or not np.isfinite(f2_arr).all():
            raise ValueError("NPZ[replan2_boundary_forces] must be float64 (5,)")
        if (
            abs(float(f2_arr[0]) - float(b2_obj.base_table_force_n)) > 1e-6
            or abs(float(f2_arr[1]) - float(b2_obj.mid_base_force_n)) > 1e-6  # type: ignore[arg-type]
            or float(f2_arr[2]) >= 0.05
            or float(f2_arr[3]) < 0.05
            or float(f2_arr[4]) < STRICT_WRIST_CAM_CLEARANCE_M
        ):
            raise ValueError(f"NPZ[replan2_boundary_forces] invalid or mismatched: {f2_arr.tolist()}")

        # Verify BOTH float64 replanned phase tapes, exact SHA-256 digests, and exact commanded suffix parity!
        p2_arr = np.asarray(data["phase2_replanned_actions_12_f64"])
        p3_arr = np.asarray(data["phase3_replanned_actions_12_f64"])
        if p2_arr.shape != (int(p2_ticks), 12) or p2_arr.dtype != np.float64 or not np.isfinite(p2_arr).all():
            raise ValueError(f"NPZ[phase2_replanned_actions_12_f64] invalid dtype/shape: {p2_arr.dtype} {p2_arr.shape}")
        if p3_arr.shape != (int(p3_ticks), 12) or p3_arr.dtype != np.float64 or not np.isfinite(p3_arr).all():
            raise ValueError(f"NPZ[phase3_replanned_actions_12_f64] invalid dtype/shape: {p3_arr.dtype} {p3_arr.shape}")

        actual_p2_sha = compute_phase2_tape_sha256(p2_arr)
        actual_p3_sha = compute_phase2_tape_sha256(p3_arr)
        if actual_p2_sha != str(p2_rep["phase_motion_sha256"]):
            raise ValueError(f"phase2_motion_sha256 mismatch: actual {actual_p2_sha} != {p2_rep['phase_motion_sha256']}")
        if actual_p3_sha != str(p3_rep["phase_motion_sha256"]):
            raise ValueError(f"phase3_motion_sha256 mismatch: actual {actual_p3_sha} != {p3_rep['phase_motion_sha256']}")

        if not np.array_equal(act_arr[int(bt1) : int(bt2)], p2_arr.astype(np.float32)):
            raise ValueError("actions_12[bt1:bt2] does not match phase2_replanned_actions_12_f64")
        if not np.array_equal(act_arr[int(bt2) :], p3_arr.astype(np.float32)):
            raise ValueError("actions_12[bt2:] does not match phase3_replanned_actions_12_f64")
        if not validate_raw_recovery_action_bounds(p2_arr)["valid"]:
            raise ValueError("phase2_replanned_actions_12_f64 violates raw action bounds")
        if not validate_raw_recovery_action_bounds(p3_arr)["valid"]:
            raise ValueError("phase3_replanned_actions_12_f64 violates raw action bounds")

        # Verify genuine concurrent dual-arm motion in BOTH Stage 1 [0:bt1] and Stage 2 [bt1:bt2]!
        emb = canonical_so101_embodiment()
        home_2x5 = home_pose_q_2x6(emb.home_pose_preset)[:, :5]
        left_err_deg = np.degrees(np.max(np.abs(q_arr[:, :5] - home_2x5[0][None, :]), axis=1))
        right_err_deg = np.degrees(np.max(np.abs(q_arr[:, 6:11] - home_2x5[1][None, :]), axis=1))

        s1_conc_ticks = int(
            np.sum(
                (left_err_deg[: int(bt1)] >= COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG)
                & (right_err_deg[: int(bt1)] >= COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG)
            )
        )
        s2_conc_ticks = int(
            np.sum(
                (left_err_deg[int(bt1) : int(bt2)] >= COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG)
                & (right_err_deg[int(bt1) : int(bt2)] >= COOP_BIMANUAL_STAGING_ACTIVE_MIN_DEG)
            )
        )
        if s1_conc_ticks < 5:
            raise ValueError(f"Non-concurrent Stage 1 in NPZ: only {s1_conc_ticks} concurrent ticks (< 5)")
        if s2_conc_ticks < 5:
            raise ValueError(f"Non-concurrent Stage 2 in NPZ: only {s2_conc_ticks} concurrent ticks (< 5)")

        # Verify 3-cube vertical stack alignment, upright tilt, rest, and terminal folded-home dwell.
        b_tilt = np.degrees(np.arccos(np.clip(Rotation.from_quat(blue[:, 3:7]).as_matrix()[:, 2, 2], -1.0, 1.0)))
        r_tilt = np.degrees(np.arccos(np.clip(Rotation.from_quat(red[:, 3:7]).as_matrix()[:, 2, 2], -1.0, 1.0)))
        g_tilt = np.degrees(np.arccos(np.clip(Rotation.from_quat(green[:, 3:7]).as_matrix()[:, 2, 2], -1.0, 1.0)))
        rest3 = (
            (np.linalg.norm(blue[:, 7:10], axis=1) < 0.015)
            & (np.linalg.norm(blue[:, 10:13], axis=1) < 0.15)
            & (np.linalg.norm(red[:, 7:10], axis=1) < 0.015)
            & (np.linalg.norm(red[:, 10:13], axis=1) < 0.15)
            & (np.linalg.norm(green[:, 7:10], axis=1) < 0.015)
            & (np.linalg.norm(green[:, 10:13], axis=1) < 0.15)
        )
        tower3_mask = (
            (blue[:, 2] >= 0.017)
            & (blue[:, 2] <= 0.023)
            & (np.linalg.norm(red[:, :2] - blue[:, :2], axis=1) <= 0.018)
            & ((red[:, 2] - blue[:, 2]) >= 0.036)
            & ((red[:, 2] - blue[:, 2]) <= 0.045)
            & (np.linalg.norm(green[:, :2] - red[:, :2], axis=1) <= 0.018)
            & ((green[:, 2] - red[:, 2]) >= 0.036)
            & ((green[:, 2] - red[:, 2]) <= 0.045)
            & (b_tilt <= 15.0)
            & (r_tilt <= 15.0)
            & (g_tilt <= 15.0)
            & rest3
        )
        settle_ticks = max(1, int(round(0.5 * expected_control_hz)))
        retreat_ticks = max(1, int(round(1.0 * expected_control_hz)))
        if _find_first_true_run(tower3_mask, settle_ticks, start_idx=int(bt2)) is None:
            raise ValueError(f"Certified NPZ lacks >= {settle_ticks} consecutive 3-cube stacked & resting ticks after bt2")
        home_ok = (left_err_deg < float(STRICT_HOME_TOL_DEG)) & (right_err_deg < float(STRICT_HOME_TOL_DEG))
        retreat_mask = tower3_mask & home_ok
        if retreat_mask.shape[0] < retreat_ticks or not bool(np.all(retreat_mask[-retreat_ticks:])):
            raise ValueError(f"Certified NPZ lacks >= {retreat_ticks} consecutive terminal 3-cube stacked+home ticks")

    return {
        "ok": True,
        "task_id": COOP_BIMANUAL_TASK_ID,
        "seed": int(seed),
        "cert_npz_sha256": actual_npz_sha,
        "replan1_boundary_tick": int(bt1),
        "replan2_boundary_tick": int(bt2),
        "phase2_ticks": int(p2_ticks),
        "phase3_ticks": int(p3_ticks),
        "phase2_motion_sha256": actual_p2_sha,
        "phase3_motion_sha256": actual_p3_sha,
        "stage1_concurrent_ticks": s1_conc_ticks,
        "stage2_concurrent_ticks": s2_conc_ticks,
        "seed_check": seed_check,
    }
