"""End-to-end ScheduleGen 4-phase bimanual demonstration generation pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
from pathlib import Path
from typing import Any, Literal

import numpy as np

from bimanual_so101.schedulegen.arm_layouts import (
    DEFAULT_ARM_LAYOUT_PRESET,
    arm_layout_handover_pos_sg,
    arm_layout_pedestal_obbs_sg,
    validate_arm_layout_preset,
)
from bimanual_so101.schedulegen.cluttered_room_dr import (
    SCENE_PROFILE_CLUTTERED,
    distractor_obbs_from_dr,
    sample_cluttered_room_dr,
    usd_xy_to_sg_xy,
)
from bimanual_so101.schedulegen.contracts import (
    DEFAULT_DEMO_CATEGORY,
    DEFAULT_MAX_STEPS,
    DEFAULT_RIGHT_PRESTAGE_MODE,
    DEFAULT_SPATIAL_MIX_PRESET,
    DEFAULT_SPAWN_MODE,
    GRIPPER_OPEN_RAD,
    NOMINAL_BASKET_XY,
    NOMINAL_CUBE_XY,
    NOMINAL_CUBE_YAW,
    NOMINAL_HANDOVER_POS,
    NOMINAL_HANDOVER_YAW,
    DemoCategory,
    DistractorOBB,
    RightPrestageMode,
    SceneConfig,
    ScheduledDemonstration,
    SpatialMixPreset,
    SpawnMode,
)
from bimanual_so101.schedulegen.home_poses import (
    DEFAULT_HOME_POSE_PRESET,
    validate_home_pose_preset,
)
from bimanual_so101.schedulegen.kinematics import use_arm_layout
from bimanual_so101.schedulegen.milp_scheduler import schedule_bimanual_arms
from bimanual_so101.schedulegen.motion_planner import build_arm_composite_paths
from bimanual_so101.schedulegen.skill_extractor import (
    adapt_skills_to_scene,
    load_multi_source_skill_libraries,
)
from bimanual_so101.schedulegen.workspace_sampler import (
    DEFAULT_EVAL_SEEDS_LOCK_JSON,
    DEFAULT_VAL_EDGE_MANIFEST_JSON,
    DEFAULT_WORKSPACE_ENVELOPE_JSON,
    compass_sector_8,
    sample_workspace_envelope_poses,
)

# Nominal red-cube coordinates in Isaac Lab USD env-local frame (matches eval_seeds_lock.json)
_USD_NOMINAL_CUBE_XYZ: tuple[float, float, float] = (-0.34, -0.04, 0.025)

# Module-level worker state for ProcessPoolExecutor (avoids re-parsing parquets per task)
_WORKER_LIBRARIES: list[dict[str, Any]] | None = None


def _init_worker(libraries: list[dict[str, Any]]) -> None:
    global _WORKER_LIBRARIES
    _WORKER_LIBRARIES = libraries


def _merge_layout_pedestal_obbs(
    distractors: Sequence[DistractorOBB],
    arm_layout_preset: str,
) -> tuple[DistractorOBB, ...]:
    peds = arm_layout_pedestal_obbs_sg(arm_layout_preset)
    if not peds:
        return tuple(distractors)
    existing = {d.name for d in distractors}
    extra = tuple(p for p in peds if p.name not in existing)
    return tuple(distractors) + extra


def _sample_cluttered_room_dr_for_layout(
    seed: int,
    cube_xy_usd: tuple[float, float],
    *,
    scene_profile: str,
    arm_layout_preset: str,
) -> dict[str, Any]:
    return sample_cluttered_room_dr(
        seed,
        cube_xy_usd,
        scene_profile=scene_profile,
        arm_layout_preset=arm_layout_preset,
    )


def _worker_generate_one(
    payload: tuple[Any, ...],
) -> ScheduledDemonstration | tuple[ScheduledDemonstration | None, str | None]:
    if len(payload) == 13:
        (
            scene,
            objective,
            planner_seed,
            max_steps,
            template_idx,
            right_prestage_mode,
            trim_q_via_wait,
            trim_safe_handover_only,
            unmask_prefix,
            max_grasp_abs_j4_rad,
            return_errors,
            arm_layout_preset,
            home_pose_preset,
        ) = payload
    elif len(payload) == 12:
        (
            scene,
            objective,
            planner_seed,
            max_steps,
            template_idx,
            right_prestage_mode,
            trim_q_via_wait,
            trim_safe_handover_only,
            unmask_prefix,
            max_grasp_abs_j4_rad,
            return_errors,
            arm_layout_preset,
        ) = payload
        home_pose_preset = DEFAULT_HOME_POSE_PRESET
    else:
        (
            scene,
            objective,
            planner_seed,
            max_steps,
            template_idx,
            right_prestage_mode,
            trim_q_via_wait,
            trim_safe_handover_only,
            unmask_prefix,
            max_grasp_abs_j4_rad,
            return_errors,
        ) = payload
        arm_layout_preset = DEFAULT_ARM_LAYOUT_PRESET
        home_pose_preset = DEFAULT_HOME_POSE_PRESET
    layout_name = validate_arm_layout_preset(arm_layout_preset)
    active_home_pose = validate_home_pose_preset(home_pose_preset)
    assert _WORKER_LIBRARIES is not None
    entry = _WORKER_LIBRARIES[int(template_idx) % len(_WORKER_LIBRARIES)]
    library = entry["library"]
    eff_distractors = _merge_layout_pedestal_obbs(scene.distractors, layout_name)
    eff_style = scene.template_style if (scene.template_style != "nominal" or entry["style"] == "nominal") else str(entry["style"])
    eff_scene = (
        scene
        if eff_style == scene.template_style and len(eff_distractors) == len(scene.distractors)
        else SceneConfig(
            cube_xy=scene.cube_xy,
            cube_yaw=scene.cube_yaw,
            handover_pos=scene.handover_pos,
            handover_yaw=scene.handover_yaw,
            basket_xy=scene.basket_xy,
            distractors=eff_distractors,
            lift_target_z_m=scene.lift_target_z_m,
            template_style=eff_style,
            demo_category=scene.demo_category,
            correction_seed=scene.correction_seed,
        )
    )
    try:
        with use_arm_layout(layout_name):
            adapted = adapt_skills_to_scene(
                library,
                eff_scene,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
                max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
                home_pose_preset=active_home_pose,
            )
            left_path, right_path = build_arm_composite_paths(
                adapted,
                seed=planner_seed,
                distractors=eff_scene.distractors,
                lift_target_z_m=eff_scene.lift_target_z_m,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
                unmask_prefix=unmask_prefix,
                max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
                home_pose_preset=active_home_pose,
            )
            demo = schedule_bimanual_arms(
                left_path,
                right_path,
                scene=eff_scene,
                objective=objective,
                max_steps=max_steps,
                right_prestage_mode=right_prestage_mode,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
            )
        return (demo, None) if return_errors else demo
    except Exception as exc:
        if return_errors:
            return (None, f"{type(exc).__name__}: {exc}")
        raise


def compute_episode_recovery_metadata(
    demo: ScheduledDemonstration,
    *,
    max_grasp_abs_j4_rad: float | None = None,
    trim_safe_handover_only: bool = False,
) -> dict[str, Any]:
    """Compute canonical per-episode category, recovery frame, and grasp-j4 metadata."""
    sync = demo.sync_events
    traj = np.asarray(demo.joint_targets_12d, dtype=np.float64)
    n_ticks = int(len(traj))
    category = str(demo.metrics.demo_category)

    pickup_miss: int | None = None
    pickup_retract_start: int | None = None
    if "left_pickup_miss" in sync:
        pickup_miss = int(sync["left_pickup_miss"])
        t_arr = np.asarray(demo.t_left_arr, dtype=np.float64)
        t_dep = np.asarray(demo.t_left_dep, dtype=np.float64)
        if len(t_arr) > 0 and len(t_dep) == len(t_arr):
            i_m = int(np.argmin(np.abs(t_arr - float(pickup_miss))))
            pickup_retract_start = int(np.clip(int(np.round(t_dep[i_m])), pickup_miss, max(0, n_ticks - 1)))
        else:
            pickup_retract_start = pickup_miss

    handover_offset: int | None = (
        int(sync["right_handover_miss"]) if "right_handover_miss" in sync else None
    )

    grasp_close_frame = int(sync.get("left_grasp_locked", 0))
    grasp_close_frame = int(np.clip(grasp_close_frame, 0, max(0, n_ticks - 1)))

    # Locate exact jaw-close onset frame (last fully-open frame immediately preceding jaw closure)
    grasp_close_start = grasp_close_frame
    for tk in range(grasp_close_frame, -1, -1):
        if float(traj[tk, 5]) >= GRIPPER_OPEN_RAD - 5e-4:
            grasp_close_start = tk
            break

    grasp_j4_rad = round(float(traj[grasp_close_frame, 4]), 6) if n_ticks > 0 else 0.0
    return {
        "episode_category": category,
        "pickup_corr_miss_frame": pickup_miss,
        "pickup_corr_retract_start_frame": pickup_retract_start,
        "handover_corr_offset_frame": handover_offset,
        "grasp_close_frame": int(grasp_close_frame),
        "grasp_close_start_frame": int(grasp_close_start),
        "grasp_j4_rad": float(grasp_j4_rad),
        "max_grasp_abs_j4_rad": None if max_grasp_abs_j4_rad is None else float(max_grasp_abs_j4_rad),
        "trim_safe_handover_only": bool(trim_safe_handover_only),
    }


def build_case_from_workspace_pose(
    wp: dict[str, Any],
    *,
    case_index: int,
    demo_category: DemoCategory,
    lift_target_z_m: float | None,
    spatial_mix: SpatialMixPreset,
    arm_layout_preset: str = DEFAULT_ARM_LAYOUT_PRESET,
) -> dict[str, Any]:
    """Convert one ``workspace_sampler`` pose dict into a ScheduleGen training case dict."""
    layout_name = validate_arm_layout_preset(arm_layout_preset)
    handover_pos_sg = (
        NOMINAL_HANDOVER_POS
        if layout_name == DEFAULT_ARM_LAYOUT_PRESET
        else arm_layout_handover_pos_sg(layout_name)
    )
    seed = int(wp["seed"])
    tier = str(wp["tier"])
    sector = str(wp["compass_sector"])
    cube_x_usd = float(wp["x_m"])
    cube_y_usd = float(wp["y_m"])
    yaw_rad = float(wp["yaw_rad"])
    yaw_deg = float(wp["yaw_deg"])
    sg_x, sg_y = usd_xy_to_sg_xy(cube_x_usd, cube_y_usd)
    sg_scene = {
        "arm_layout_preset": layout_name,
        "cube_xy": [float(sg_x), float(sg_y)],
        "cube_yaw": float(NOMINAL_CUBE_YAW + yaw_rad),
        "handover_pos": [float(v) for v in handover_pos_sg],
        "handover_yaw": float(NOMINAL_HANDOVER_YAW),
        "basket_xy": [float(v) for v in NOMINAL_BASKET_XY],
        "lift_target_z_m": None if lift_target_z_m is None else float(lift_target_z_m),
    }
    dr_spec = wp["dr_spec"]
    obbs = _merge_layout_pedestal_obbs(distractor_obbs_from_dr(dr_spec), layout_name)
    scene = SceneConfig(
        cube_xy=(sg_scene["cube_xy"][0], sg_scene["cube_xy"][1]),
        cube_yaw=sg_scene["cube_yaw"],
        handover_pos=handover_pos_sg,
        handover_yaw=NOMINAL_HANDOVER_YAW,
        basket_xy=NOMINAL_BASKET_XY,
        distractors=obbs,
        lift_target_z_m=lift_target_z_m,
        demo_category=demo_category,
        correction_seed=int(seed),
    )
    return {
        "case_index": int(case_index),
        "case_id": f"{demo_category}_{tier[:4]}_{sector}_{seed}",
        "seed": int(seed),
        "arm_layout_preset": layout_name,
        "spawn_mode": "workspace_envelope",
        "spatial_mix": str(wp.get("spatial_mix", spatial_mix)),
        "regime": tier,
        "tier": tier,
        "compass_sector": sector,
        "octant": sector,
        "x_mm": float(wp["x_mm"]),
        "y_mm": float(wp["y_mm"]),
        "yaw_deg": float(yaw_deg),
        "dist_from_nominal_mm": float(wp["dist_from_nominal_mm"]),
        "demo_category": str(demo_category),
        "pose_spec": {
            "seed": int(seed),
            "dx_m": float(wp["dx_m"]),
            "dy_m": float(wp["dy_m"]),
            "yaw_deg": float(yaw_deg),
            "yaw_rad": float(yaw_rad),
            "cube_pose_local_xyzw": list(wp["cube_pose_local_xyzw"]),
        },
        "sg_scene": sg_scene,
        "dr_spec": dr_spec,
        "scene": scene,
    }


def sample_randomized_scenes(
    num_scenes: int = 20,
    xy_range_m: float = 0.04,
    yaw_range_deg: float = 30.0,
    seed: int = 42,
) -> list[SceneConfig]:
    """Sample randomized `(cube_xy, cube_yaw)` scenes around the nominal cube pose."""
    if num_scenes < 0:
        raise ValueError(f"num_scenes must be non-negative, got {num_scenes}")
    if num_scenes == 0:
        return []

    rng = np.random.default_rng(seed)
    dx = rng.uniform(-float(xy_range_m), float(xy_range_m), size=num_scenes)
    dy = rng.uniform(-float(xy_range_m), float(xy_range_m), size=num_scenes)
    yaw_range_rad = float(np.deg2rad(yaw_range_deg))
    dyaw = rng.uniform(-yaw_range_rad, yaw_range_rad, size=num_scenes)

    scenes: list[SceneConfig] = []
    for i in range(num_scenes):
        scenes.append(
            SceneConfig(
                cube_xy=(
                    float(NOMINAL_CUBE_XY[0] + dx[i]),
                    float(NOMINAL_CUBE_XY[1] + dy[i]),
                ),
                cube_yaw=float(NOMINAL_CUBE_YAW + dyaw[i]),
            )
        )
    return scenes


def _sign_octant(dx_m: float, dy_m: float, yaw_deg: float, regime: str) -> str:
    if regime == "nominal":
        return "nominal"
    sx = "+" if dx_m >= 0.0 else "-"
    sy = "+" if dy_m >= 0.0 else "-"
    syaw = "+" if yaw_deg >= 0.0 else "-"
    return f"{sx}{sy}{syaw}"


def sample_stratified_training_cases(
    num_episodes: int,
    *,
    seed_start: int = 42000,
    xy_jitter_m: float = 0.04,
    yaw_jitter_deg: float = 30.0,
    nominal_fraction: float = 0.15,
    include_extreme_corners: bool = True,
    scene_profile: str = SCENE_PROFILE_CLUTTERED,
    lift_target_z_m: float | None = 0.115,
    reserved_seeds: set[int] | None = None,
    demo_category: DemoCategory = DEFAULT_DEMO_CATEGORY,
    demo_categories: Sequence[DemoCategory] | None = None,
    spawn_mode: SpawnMode = DEFAULT_SPAWN_MODE,
    spatial_mix: SpatialMixPreset = DEFAULT_SPATIAL_MIX_PRESET,
    forb_xy_mm: float | None = None,
    exclude_nominal_pose: bool | None = None,
    workspace_envelope_path: Path | None = None,
    val_edge_manifest_path: Path | None = None,
    lock_manifest_path: Path | None = None,
    arm_layout_preset: str = DEFAULT_ARM_LAYOUT_PRESET,
) -> list[dict[str, Any]]:
    """Sample stratified training cases using either ``workspace_envelope`` (full hull) or ``box_jitter``."""
    layout_name = validate_arm_layout_preset(arm_layout_preset)
    handover_pos_sg = (
        NOMINAL_HANDOVER_POS
        if layout_name == DEFAULT_ARM_LAYOUT_PRESET
        else arm_layout_handover_pos_sg(layout_name)
    )
    n_eps = int(num_episodes)
    if n_eps <= 0:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")

    if spawn_mode == "workspace_envelope":
        ws_poses = sample_workspace_envelope_poses(
            n_eps,
            seed_start=int(seed_start),
            envelope_path=workspace_envelope_path or DEFAULT_WORKSPACE_ENVELOPE_JSON,
            lock_path=lock_manifest_path or DEFAULT_EVAL_SEEDS_LOCK_JSON,
            val_edge_path=val_edge_manifest_path or DEFAULT_VAL_EDGE_MANIFEST_JSON,
            scene_profile=scene_profile,
            core_fraction=float(nominal_fraction),
            mid_fraction=0.40,
            reserved_seeds=reserved_seeds,
            spatial_mix=spatial_mix,
            forb_xy_mm=forb_xy_mm,
            exclude_nominal_pose=exclude_nominal_pose,
            arm_layout_preset=layout_name,
        )
        cases_ws: list[dict[str, Any]] = []
        for idx, wp in enumerate(ws_poses):
            cat_i: DemoCategory = (
                demo_categories[idx] if demo_categories is not None else demo_category
            )
            cases_ws.append(
                build_case_from_workspace_pose(
                    wp,
                    case_index=idx,
                    demo_category=cat_i,
                    lift_target_z_m=lift_target_z_m,
                    spatial_mix=spatial_mix,
                    arm_layout_preset=layout_name,
                )
            )
        return cases_ws

    if spawn_mode != "box_jitter":
        raise ValueError(f"Unsupported spawn_mode: {spawn_mode!r}")

    reserved = set() if reserved_seeds is None else {int(s) for s in reserved_seeds}
    seeds: list[int] = []
    cand_seed = int(seed_start)
    while len(seeds) < n_eps:
        if cand_seed not in reserved:
            seeds.append(cand_seed)
        cand_seed += 1

    xy = float(xy_jitter_m)
    yaw_d = float(yaw_jitter_deg)
    n_nom = int(round(n_eps * float(nominal_fraction))) if float(nominal_fraction) > 0.0 else 0
    if float(nominal_fraction) > 0.0 and n_nom == 0:
        n_nom = 1
    n_nom = min(n_nom, n_eps)

    corner_specs: list[tuple[float, float, float]] = []
    if include_extreme_corners and (n_eps - n_nom) >= 4:
        # 8 extreme (±xy, ±xy, ±yaw) corners; first 4 cover all 4 XY corners and both yaw signs
        all_corners = [
            (+xy, +xy, +yaw_d),
            (-xy, +xy, -yaw_d),
            (-xy, -xy, +yaw_d),
            (+xy, -xy, -yaw_d),
            (+xy, +xy, -yaw_d),
            (-xy, +xy, +yaw_d),
            (-xy, -xy, -yaw_d),
            (+xy, -xy, +yaw_d),
        ]
        n_corners = 8 if (n_eps - n_nom) >= 12 else 4
        corner_specs = all_corners[:n_corners]

    n_rand = n_eps - n_nom - len(corner_specs)
    octants_8 = (
        (1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, 1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (-1.0, -1.0, -1.0),
    )

    cases: list[dict[str, Any]] = []
    for idx, seed in enumerate(seeds):
        if idx < n_nom:
            regime = "nominal"
            dx_usd = 0.0
            dy_usd = 0.0
            yaw_deg = 0.0
        elif idx < n_nom + len(corner_specs):
            regime = "extreme_corner"
            dx_usd, dy_usd, yaw_deg = corner_specs[idx - n_nom]
        else:
            r_idx = idx - n_nom - len(corner_specs)
            regime = "randomized"
            rng = np.random.default_rng(seed)
            sx, sy, syaw = octants_8[r_idx % len(octants_8)]
            if n_rand >= 8:
                dx_usd = float(sx * rng.uniform(0.0, xy))
                dy_usd = float(sy * rng.uniform(0.0, xy))
                yaw_deg = float(syaw * rng.uniform(0.0, yaw_d))
            else:
                dx_usd = float(rng.uniform(-xy, xy))
                dy_usd = float(rng.uniform(-xy, xy))
                yaw_deg = float(rng.uniform(-yaw_d, yaw_d))

        yaw_rad = math.radians(yaw_deg)
        cube_x_usd = _USD_NOMINAL_CUBE_XYZ[0] + dx_usd
        cube_y_usd = _USD_NOMINAL_CUBE_XYZ[1] + dy_usd
        cube_z_usd = _USD_NOMINAL_CUBE_XYZ[2]
        cube_pose_local_xyzw = [
            float(cube_x_usd),
            float(cube_y_usd),
            float(cube_z_usd),
            0.0,
            0.0,
            math.sin(0.5 * yaw_rad),
            math.cos(0.5 * yaw_rad),
        ]
        # Exact verified USD -> ScheduleGen mapping: RotZ(-pi/2) around nominal cube
        sg_x, sg_y = usd_xy_to_sg_xy(cube_x_usd, cube_y_usd)
        sg_scene = {
            "arm_layout_preset": layout_name,
            "cube_xy": [float(sg_x), float(sg_y)],
            "cube_yaw": float(NOMINAL_CUBE_YAW + yaw_rad),
            "handover_pos": [float(v) for v in handover_pos_sg],
            "handover_yaw": float(NOMINAL_HANDOVER_YAW),
            "basket_xy": [float(v) for v in NOMINAL_BASKET_XY],
            "lift_target_z_m": None if lift_target_z_m is None else float(lift_target_z_m),
        }
        dr_spec = _sample_cluttered_room_dr_for_layout(
            seed, (cube_x_usd, cube_y_usd), scene_profile=scene_profile, arm_layout_preset=layout_name
        )
        obbs = _merge_layout_pedestal_obbs(distractor_obbs_from_dr(dr_spec), layout_name)

        cat_i: DemoCategory = (
            demo_categories[idx] if demo_categories is not None else demo_category
        )
        scene = SceneConfig(
            cube_xy=(sg_scene["cube_xy"][0], sg_scene["cube_xy"][1]),
            cube_yaw=sg_scene["cube_yaw"],
            handover_pos=handover_pos_sg,
            handover_yaw=NOMINAL_HANDOVER_YAW,
            basket_xy=NOMINAL_BASKET_XY,
            distractors=obbs,
            lift_target_z_m=lift_target_z_m,
            demo_category=cat_i,
            correction_seed=int(seed),
        )
        octant = _sign_octant(dx_usd, dy_usd, yaw_deg, regime)
        sector_box = compass_sector_8(dx_usd, dy_usd)
        cases.append(
            {
                "case_index": idx,
                "case_id": f"{cat_i}_{regime[:4]}_{seed}",
                "seed": int(seed),
                "arm_layout_preset": layout_name,
                "spawn_mode": "box_jitter",
                "spatial_mix": "box_jitter",
                "regime": regime,
                "tier": regime,
                "compass_sector": sector_box,
                "octant": octant,
                "x_mm": round(cube_x_usd * 1000.0, 2),
                "y_mm": round(cube_y_usd * 1000.0, 2),
                "yaw_deg": float(yaw_deg),
                "dist_from_nominal_mm": round(math.hypot(dx_usd, dy_usd) * 1000.0, 2),
                "demo_category": str(cat_i),
                "pose_spec": {
                    "seed": int(seed),
                    "dx_m": float(dx_usd),
                    "dy_m": float(dy_usd),
                    "yaw_deg": float(yaw_deg),
                    "yaw_rad": float(yaw_rad),
                    "cube_pose_local_xyzw": cube_pose_local_xyzw,
                },
                "sg_scene": sg_scene,
                "dr_spec": dr_spec,
                "scene": scene,
            }
        )
    return cases


class ScheduleGenPipeline:
    """Four-phase ScheduleGen generator: extract -> adapt -> plan -> MILP schedule."""

    def __init__(
        self,
        seed_parquet: str | Path | None = None,
        max_seed_episodes: int = 2,
        source_parquets: Sequence[str | Path] | None = None,
        arm_layout_preset: str = DEFAULT_ARM_LAYOUT_PRESET,
        home_pose_preset: str = DEFAULT_HOME_POSE_PRESET,
    ) -> None:
        self.seed_parquet = seed_parquet
        self.max_seed_episodes = max_seed_episodes
        self.arm_layout_preset = validate_arm_layout_preset(arm_layout_preset)
        self.home_pose_preset = validate_home_pose_preset(home_pose_preset)
        with use_arm_layout(DEFAULT_ARM_LAYOUT_PRESET):
            if source_parquets is not None:
                self.source_libraries = load_multi_source_skill_libraries(
                    source_parquets, max_episodes_per_source=max(2, int(max_seed_episodes))
                )
            elif seed_parquet is not None:
                self.source_libraries = load_multi_source_skill_libraries(
                    [seed_parquet], max_episodes_per_source=max(2, int(max_seed_episodes))
                )
            else:
                self.source_libraries = load_multi_source_skill_libraries(
                    None, max_episodes_per_source=max(2, int(max_seed_episodes))
                )
        self.skill_library = self.source_libraries[0]["library"]

    def generate_demo(
        self,
        scene: SceneConfig,
        objective: Literal["makespan", "minimum_wait", "early_retreat"] = "makespan",
        planner_seed: int = 42,
        max_steps: int = DEFAULT_MAX_STEPS,
        template_idx: int = 0,
        right_prestage_mode: RightPrestageMode = DEFAULT_RIGHT_PRESTAGE_MODE,
        *,
        trim_q_via_wait: bool = False,
        trim_safe_handover_only: bool = False,
        unmask_prefix: bool = False,
        max_grasp_abs_j4_rad: float | None = None,
        arm_layout_preset: str | None = None,
        home_pose_preset: str | None = None,
    ) -> ScheduledDemonstration:
        """Adapt skills, plan conflict-checked arm paths, and solve the ScheduleGen MILP."""
        if trim_q_via_wait and trim_safe_handover_only:
            raise ValueError("Cannot combine trim_q_via_wait=True and trim_safe_handover_only=True")
        if trim_safe_handover_only and unmask_prefix:
            raise ValueError("Cannot combine trim_safe_handover_only=True with unmask_prefix=True")
        layout_name = validate_arm_layout_preset(
            self.arm_layout_preset if arm_layout_preset is None else arm_layout_preset
        )
        active_home_pose = validate_home_pose_preset(
            self.home_pose_preset if home_pose_preset is None else home_pose_preset
        )
        entry = self.source_libraries[int(template_idx) % len(self.source_libraries)]
        eff_distractors = _merge_layout_pedestal_obbs(scene.distractors, layout_name)
        eff_style = scene.template_style if (scene.template_style != "nominal" or entry["style"] == "nominal") else str(entry["style"])
        eff_scene = (
            scene
            if eff_style == scene.template_style and len(eff_distractors) == len(scene.distractors)
            else SceneConfig(
                cube_xy=scene.cube_xy,
                cube_yaw=scene.cube_yaw,
                handover_pos=scene.handover_pos,
                handover_yaw=scene.handover_yaw,
                basket_xy=scene.basket_xy,
                distractors=eff_distractors,
                lift_target_z_m=scene.lift_target_z_m,
                template_style=eff_style,
                demo_category=scene.demo_category,
                correction_seed=scene.correction_seed,
            )
        )
        with use_arm_layout(layout_name):
            adapted = adapt_skills_to_scene(
                entry["library"],
                eff_scene,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
                max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
                home_pose_preset=active_home_pose,
            )
            left_path, right_path = build_arm_composite_paths(
                adapted,
                seed=planner_seed,
                distractors=eff_scene.distractors,
                lift_target_z_m=eff_scene.lift_target_z_m,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
                unmask_prefix=unmask_prefix,
                max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
                home_pose_preset=active_home_pose,
            )
            return schedule_bimanual_arms(
                left_path,
                right_path,
                scene=eff_scene,
                objective=objective,
                max_steps=max_steps,
                right_prestage_mode=right_prestage_mode,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
            )

    def generate_batch(
        self,
        scenes: list[SceneConfig],
        objective: Literal["makespan", "minimum_wait", "early_retreat"] = "makespan",
        base_seed: int = 42,
        max_steps: int = DEFAULT_MAX_STEPS,
        right_prestage_mode: RightPrestageMode = DEFAULT_RIGHT_PRESTAGE_MODE,
        *,
        trim_q_via_wait: bool = False,
        trim_safe_handover_only: bool = False,
        unmask_prefix: bool = False,
        max_grasp_abs_j4_rad: float | None = None,
        arm_layout_preset: str | None = None,
        home_pose_preset: str | None = None,
    ) -> list[ScheduledDemonstration]:
        """Generate scheduled demonstrations sequentially for a batch of scenes."""
        return [
            self.generate_demo(
                scene,
                objective=objective,
                planner_seed=base_seed + idx,
                max_steps=max_steps,
                template_idx=idx,
                right_prestage_mode=right_prestage_mode,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
                unmask_prefix=unmask_prefix,
                max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
                arm_layout_preset=arm_layout_preset,
                home_pose_preset=home_pose_preset,
            )
            for idx, scene in enumerate(scenes)
        ]

    def generate_batch_parallel(
        self,
        scenes: list[SceneConfig],
        *,
        objective: Literal["makespan", "minimum_wait", "early_retreat"] = "makespan",
        base_seed: int = 42,
        cpu_workers: int = 16,
        max_steps: int = DEFAULT_MAX_STEPS,
        planner_seeds: Sequence[int] | None = None,
        template_indices: Sequence[int] | None = None,
        right_prestage_mode: RightPrestageMode = DEFAULT_RIGHT_PRESTAGE_MODE,
        trim_q_via_wait: bool = False,
        trim_safe_handover_only: bool = False,
        unmask_prefix: bool = False,
        max_grasp_abs_j4_rad: float | None = None,
        return_errors: bool = False,
        arm_layout_preset: str | None = None,
        home_pose_preset: str | None = None,
    ) -> list[Any]:
        """Generate scheduled demonstrations across up to `cpu_workers` CPU processes."""
        if trim_q_via_wait and trim_safe_handover_only:
            raise ValueError("Cannot combine trim_q_via_wait=True and trim_safe_handover_only=True")
        if trim_safe_handover_only and unmask_prefix:
            raise ValueError("Cannot combine trim_safe_handover_only=True with unmask_prefix=True")
        layout_name = validate_arm_layout_preset(
            self.arm_layout_preset if arm_layout_preset is None else arm_layout_preset
        )
        active_home_pose = validate_home_pose_preset(
            self.home_pose_preset if home_pose_preset is None else home_pose_preset
        )
        if not scenes:
            return []
        seeds = list(planner_seeds) if planner_seeds is not None else [base_seed + i for i in range(len(scenes))]
        t_idxs = list(template_indices) if template_indices is not None else list(range(len(scenes)))
        if len(seeds) != len(scenes) or len(t_idxs) != len(scenes):
            raise ValueError("planner_seeds and template_indices must match len(scenes)")

        n_workers = max(1, min(int(cpu_workers), len(scenes)))
        if n_workers == 1:
            results: list[Any] = []
            for scene, s, ti in zip(scenes, seeds, t_idxs):
                try:
                    demo = self.generate_demo(
                        scene,
                        objective=objective,
                        planner_seed=int(s),
                        max_steps=max_steps,
                        template_idx=int(ti),
                        right_prestage_mode=right_prestage_mode,
                        trim_q_via_wait=trim_q_via_wait,
                        trim_safe_handover_only=trim_safe_handover_only,
                        unmask_prefix=unmask_prefix,
                        max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
                        arm_layout_preset=layout_name,
                        home_pose_preset=active_home_pose,
                    )
                    results.append((demo, None) if return_errors else demo)
                except Exception as exc:
                    if return_errors:
                        results.append((None, f"{type(exc).__name__}: {exc}"))
                    else:
                        raise
            return results

        tasks = [
            (
                scene,
                objective,
                int(s),
                int(max_steps),
                int(ti),
                right_prestage_mode,
                bool(trim_q_via_wait),
                bool(trim_safe_handover_only),
                bool(unmask_prefix),
                None if max_grasp_abs_j4_rad is None else float(max_grasp_abs_j4_rad),
                bool(return_errors),
                layout_name,
                active_home_pose,
            )
            for scene, s, ti in zip(scenes, seeds, t_idxs)
        ]
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(self.source_libraries,),
        ) as ex:
            return list(ex.map(_worker_generate_one, tasks))
