"""Canonical GPU-qualified bimanual red-cube handover task template and ScheduleGen adapter.

Flagship ``handover`` task (``cube_handover_v1``): Left arm picks the 4 cm red cube, transfers
it mid-air to the Right arm with a 42-tick bilateral overlap, Right places it in the basket,
and both arms retreat to ``folded_home_v1`` for a 3.0 s simultaneous rest/dwell gate.
Supports clean normal demonstrations (default) and optional handover-only corrective cohorts.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from bimanual_so101.core.geometry import (
    BASKET_CENTER_XY_M,
    CUBE_EDGE_M,
    CUBE_MASS_KG,
    CUBE_START_M,
    HANDOVER_CENTER_M,
    TABLE_POS_M,
    TABLE_SIZE_M,
)
from bimanual_so101.core.task_contract import DEFAULT_TASK_PROMPT, M16_CONTROL_HZ
from bimanual_so101.data.batched_factory import WORKSPACE_MODES, plan_schedulegen_cases_parallel
from bimanual_so101.schedulegen.arm_layouts import arm_layout_handover_pos_sg
from bimanual_so101.schedulegen.bridge import SCHEDULEGEN_CATEGORIES, validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import (
    distractor_obbs_from_dr,
    sample_cluttered_room_dr,
    usd_xy_to_sg_xy,
)
from bimanual_so101.schedulegen.contracts import (
    NOMINAL_BASKET_XY,
    NOMINAL_CUBE_YAW,
    NOMINAL_HANDOVER_YAW,
    SceneConfig,
)
from bimanual_so101.schedulegen.exporter import evaluate_episode_gates
from bimanual_so101.schedulegen.pipeline import ScheduleGenPipeline

from ..contracts import (
    CANONICAL_GENERATOR_ID,
    CANONICAL_TASK_ID,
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

ALLOWED_HANDOVER_OVERRIDES: frozenset[str] = frozenset(
    {"cube_xy_usd", "cube_yaw_deg", "basket_xy_usd", "lift_target_z_m", "workspace_mode"}
)


def _validate_xy_pair(name: str, val: Any) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"Override {name!r} must be a 2-element [x, y] list/tuple, got {val!r}")
    x, y = val[0], val[1]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in (x, y)):
        raise ValueError(f"Override {name!r} entries must be finite numbers, got {val!r}")
    return (float(x), float(y))


def _validate_finite_float(name: str, val: Any, *, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"Override {name!r} must be a finite number, got {val!r}")
    f = float(val)
    if not (lo <= f <= hi):
        raise ValueError(f"Override {name!r}={f} out of allowed bounds [{lo}, {hi}]")
    return f


def validate_cube_handover_overrides(scene_overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate ``cube_handover_v1`` scene overrides before gating or planning."""
    raw = dict(scene_overrides or {})
    unknown = sorted(set(raw) - ALLOWED_HANDOVER_OVERRIDES)
    if unknown:
        raise ValueError(f"Unknown scene_overrides for {CANONICAL_GENERATOR_ID}: {unknown}")
    out: dict[str, Any] = {}
    if "workspace_mode" in raw:
        ws = raw["workspace_mode"]
        if not isinstance(ws, str) or ws not in WORKSPACE_MODES:
            raise ValueError(f"Unsupported workspace_mode {ws!r}; expected one of {sorted(WORKSPACE_MODES)}")
        out["workspace_mode"] = ws
    if "cube_xy_usd" in raw:
        x, y = _validate_xy_pair("cube_xy_usd", raw["cube_xy_usd"])
        if not (-0.50 <= x <= -0.10 and -0.25 <= y <= 0.25):
            raise ValueError(f"Override 'cube_xy_usd'={raw['cube_xy_usd']!r} out of workspace bounds")
        out["cube_xy_usd"] = [x, y]
    if "basket_xy_usd" in raw:
        x, y = _validate_xy_pair("basket_xy_usd", raw["basket_xy_usd"])
        if not (0.10 <= x <= 0.55 and -0.30 <= y <= 0.30):
            raise ValueError(f"Override 'basket_xy_usd'={raw['basket_xy_usd']!r} out of workspace bounds")
        out["basket_xy_usd"] = [x, y]
    if "cube_yaw_deg" in raw:
        out["cube_yaw_deg"] = _validate_finite_float("cube_yaw_deg", raw["cube_yaw_deg"], lo=-45.0, hi=45.0)
    if "lift_target_z_m" in raw:
        out["lift_target_z_m"] = _validate_finite_float("lift_target_z_m", raw["lift_target_z_m"], lo=0.06, hi=0.25)
    return out

HANDOVER_QUALIFICATION = QualificationRecord(
    status="gpu_qualified",
    cpu_verified=True,
    gpu_physics_qualified=True,
    gpu_render_qualified=True,
    sim2real_qualified=False,
    evidence_summary=(
        "Historical OVPhysX Stage 1 physical certification: 218/220 attempts accepted "
        "(128/128 normal subset); OVRTX RTPT 3x480x480 mixed100 run: 100 episodes / 85,348 frames "
        "on RTX 5090 32 GiB; native performance telemetry withheld. "
        "Matched scripted locked40 score is not run."
    ),
    blockers=(
        "External user-supplied licensed SO-101 robot USD required for live GPU simulation.",
        "No sim-to-real physical hardware qualification claimed.",
        "No two-stage N=1 live qualification receipt or N=1 peak VRAM measurement exists yet (even on the reference RTX 5090).",
    ),
)


def build_cube_handover_task_spec() -> TaskSpec:
    """Return the canonical ``cube_handover_v1`` TaskSpec."""
    scene = SceneSpec(
        scene_id="bimanual_red_cube_handover_cluttered_v1",
        frame_convention="usd_env_local_si_m_xyzw",
        objects=(
            SceneObjectSpec(
                name="Table",
                body_type="static_fixture",
                role="workspace_surface",
                nominal_pose_xyz_m=TABLE_POS_M,
                dimensions_m={"x": TABLE_SIZE_M[0], "y": TABLE_SIZE_M[1], "z": TABLE_SIZE_M[2]},
                color_rgb=(0.35, 0.35, 0.35),
                material_notes="Locked table color (0.35, 0.35, 0.35), roughness 0.6.",
            ),
            SceneObjectSpec(
                name="Cube",
                body_type="rigid",
                role="manipulated_target",
                nominal_pose_xyz_m=CUBE_START_M,
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=(0.80, 0.10, 0.10),
                material_notes="40 mm red cube, friction 0.9/0.9.",
            ),
            SceneObjectSpec(
                name="BlueBasket",
                body_type="static_fixture",
                role="goal_receptacle",
                nominal_pose_xyz_m=(BASKET_CENTER_XY_M[0], BASKET_CENTER_XY_M[1], 0.010),
                dimensions_m={"inner_x": 0.14, "inner_y": 0.14, "wall_height": 0.085},
                color_rgb=(0.12, 0.45, 0.65),
                material_notes="BinFloor top z=0.010 m; walls top z=0.085 m.",
            ),
            SceneObjectSpec(
                name="DistractorSet5",
                body_type="rigid",
                role="clutter_obstacles",
                nominal_pose_xyz_m=(0.0, 0.16, 0.025),
                dimensions_m={"slot_count": 5.0, "active_per_seed": 4.0},
                material_notes="5 non-red rigid distractors (green/blue cubes, yellow cylinder, purple hex prism, teal tall block).",
            ),
        ),
        required_physics_capabilities=("rigid_body",),
        randomization_axes={
            "cube_xy_m": "coverage_20mm_15deg (+-20 mm) or parity_15mm_10deg (+-15 mm)",
            "cube_yaw_deg": "+-15 deg (coverage) or +-10 deg (parity)",
            "clutter_layout": "4 active non-red distractors sampled deterministically per seed; 1 parked",
            "correction_category": "cat1_normal | cat2_pickup_corr | cat3_handover_corr | cat4_dual_corr",
        },
        workspace_bounds_m={
            "handover_center_usd": (HANDOVER_CENTER_M[0], HANDOVER_CENTER_M[1]),
            "handover_z_min": (0.15, 0.22),
            "basket_inner_x": (0.27, 0.41),
            "basket_inner_y": (-0.11, 0.03),
        },
        lighting_profile="historical_m8b_open_sky_dome_v1",
    )
    spec = TaskSpec(
        task_id=CANONICAL_TASK_ID,
        display_name="Bimanual Red Cube Mid-Air Handover",
        language_intent=DEFAULT_TASK_PROMPT,
        arm_mode="bimanual_async_milp",
        active_arms=("left", "right"),
        default_generator_id=CANONICAL_GENERATOR_ID,
        scene_spec=scene,
        skill_steps=(
            SkillStepSpec("left_pickup_cube", ("left",), "Unfold, descend, bilateral grasp, lift >= 0.06 m with 3 s dwell.", ("left_gripper:Cube", "left_jaw:Cube")),
            SkillStepSpec("left_lift_to_handover", ("left",), "Transit cube to mid-air handover (z >= 0.15 m).", ("left_gripper:Cube", "left_jaw:Cube")),
            SkillStepSpec("right_handover_grasp", ("right",), "Open jaw, unfold, approach and close receiver jaw; 42-tick dual overlap.", ("right_gripper:Cube", "right_jaw:Cube")),
            SkillStepSpec("left_release_retreat", ("left",), "Open donor jaw, peel down/back, retreat to folded_home_v1 (MILP-overlapped)."),
            SkillStepSpec("right_place_in_basket", ("right",), "Carry cube over basket interior and release.", ("right_gripper:Cube", "right_jaw:Cube")),
            SkillStepSpec("right_retreat_home", ("right",), "Retreat to folded_home_v1 and hold 3 s dwell within 3.0 deg."),
        ),
        sync_rules=(
            SyncRuleSpec("right_after_left_pickup", "precedence", "Right waits at home until left completes grasp closure and lift start."),
            SyncRuleSpec("handover_dual_overlap", "overlap", "42-tick (2.1 s) bilateral dual support before donor releases.", {"min_dual_hold_ticks": 42}),
            SyncRuleSpec("milp_conflict_disjunction", "precedence", "HiGHS MILP prevents inter-arm collisions (10.5 mm co-grasp / 14.0 mm non-co-grasp)."),
        ),
        predicates=(
            PredicateSpec("strict1050", "milestone", "HomePoseTaskEvaluator strict completion within 1050 ticks (3.0 s holds/settle/retreat)."),
            PredicateSpec("rw1650_retreat", "milestone", "RealWorldTaskEvaluator headline completion within 1650 ticks with 0.5 s settle + 3.0 s retreat."),
            PredicateSpec("hardware_safety_guards", "safety_guard", "3.35 Nm torque guard, contact closure/retention, 0 forbidden pairs, wrist cam >= 15 mm.", {"effort_limit_nm": 3.35, "wrist_cam_clearance_m": 0.015}),
        ),
        max_plan_steps=1050,
        qualification=HANDOVER_QUALIFICATION,
        recommended_physics_backends=("ov_physx",),
        categories=SCHEDULEGEN_CATEGORIES,
    )
    spec.validate()
    return spec


class ScheduleGenHandoverGenerator:
    """Canonical ScheduleGen MILP adapter wrapping the existing verified planner."""

    generator_id: str = CANONICAL_GENERATOR_ID
    generator_family: str = "schedulegen_milp"
    supported_tasks: tuple[str, ...] = (CANONICAL_TASK_ID,)
    qualification: QualificationRecord = HANDOVER_QUALIFICATION

    def __init__(self, *, workspace_mode: str = "coverage_20mm_15deg", source_parquet: str | None = None) -> None:
        if workspace_mode not in WORKSPACE_MODES:
            raise ValueError(f"Unsupported workspace_mode {workspace_mode!r}; expected one of {sorted(WORKSPACE_MODES)}")
        self.workspace_mode = workspace_mode
        self.source_parquet = source_parquet

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "cat1_normal",
        scene_overrides: Mapping[str, Any] | None = None,
    ) -> ExpertPlanArtifact:
        if task.task_id not in self.supported_tasks:
            raise ValueError(f"{self.generator_id} supports {self.supported_tasks}, got {task.task_id!r}")
        eff_cat = "cat1_normal" if category == "default" else str(category)
        if eff_cat not in SCHEDULEGEN_CATEGORIES:
            raise ValueError(f"Invalid ScheduleGen category {eff_cat!r}; expected one of {SCHEDULEGEN_CATEGORIES}")

        raw_overrides = validate_cube_handover_overrides(scene_overrides)
        ws_mode = str(raw_overrides.get("workspace_mode", self.workspace_mode))
        overrides = {k: v for k, v in raw_overrides.items() if k != "workspace_mode"}
        emb_digest = embodiment.spec_digest()
        canonical_emb_digest = canonical_so101_embodiment().spec_digest()
        template_scene_digest = task.scene_spec.spec_digest()

        is_custom_override = (
            bool(overrides)
            or ws_mode != "coverage_20mm_15deg"
            or self.source_parquet is not None
            or emb_digest != canonical_emb_digest
            or template_scene_digest != build_cube_handover_task_spec().scene_spec.spec_digest()
        )
        if not is_custom_override:
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory(prefix="so101_sg_plan_") as td:
                res = plan_schedulegen_cases_parallel(
                    {eff_cat: [int(seed)]},
                    workspace_mode=ws_mode,
                    max_plan_steps=int(task.max_plan_steps),
                    max_workers=1,
                    save_dir=Path(td),
                    source_parquet=self.source_parquet,
                )
                if not res.get("ok") or not res.get("planned_cases"):
                    raise RuntimeError(f"ScheduleGen CPU plan failed for {eff_cat} seed={seed}: {res.get('failed_cases')}")
                case = res["planned_cases"][0]
                q_traj = np.asarray(np.load(Path(case["npz_path"]))["joint_targets_12d"], dtype=np.float32)
            within_horizon = 0 < int(q_traj.shape[0]) <= int(task.max_plan_steps)
            cpu_ok = bool(case["cpu_gates_passed"] and within_horizon)
            scene_params = {
                "workspace_mode": ws_mode,
                "cube_dx_m": float(case["cube_dx_m"]),
                "cube_dy_m": float(case["cube_dy_m"]),
                "cube_yaw_deg": float(case["cube_yaw_deg"]),
                "cube_pose_xyz_xyzw": list(case["cube_pose_xyz_xyzw"]),
                "distractor_placements": list(case.get("distractor_placements") or []),
                "arm_layout_preset": embodiment.arm_layout_preset,
                "home_pose_preset": embodiment.home_pose_preset,
                "skill_source": str(res["skill_source"]),
                "custom_override": False,
            }
            eff_digest = compute_effective_scene_digest(
                template_scene_digest,
                embodiment_digest=emb_digest,
                seed=int(seed),
                category=eff_cat,
                scene_params=scene_params,
                applied_overrides=raw_overrides,
            )
            return ExpertPlanArtifact(
                task_id=task.task_id,
                generator_id=self.generator_id,
                category=eff_cat,
                seed=int(seed),
                scene_digest=eff_digest,
                template_scene_digest=template_scene_digest,
                embodiment_digest=emb_digest,
                applied_overrides=raw_overrides,
                joint_targets_12d=q_traj,
                control_hz=M16_CONTROL_HZ,
                max_plan_steps=int(task.max_plan_steps),
                eligible=cpu_ok,
                stage1_handoff_supported=False,
                phase_events={
                    "right_arm_launch_step": int(case["right_arm_launch_step"]),
                    "right_motion_start_step": int(case["right_motion_start_step"]),
                },
                scene_params=scene_params,
                clearance_report={
                    "min_camera_table_clearance_mm": float(case["min_camera_table_clearance_mm"]),
                    "min_inter_arm_clearance_mm": float(case["min_inter_arm_clearance_mm"]),
                    "within_max_plan_steps": within_horizon,
                },
                cpu_gates_passed=cpu_ok,
                qualification_status="gpu_qualified",
                warnings=(
                    "CPU planning & inspection only (not directly bridged to Stage 1): "
                    "use scripts/run_two_stage_factory.py for canonical live OVPhysX certification before Stage 2 rendering.",
                ),
            )

        # Explicit non-canonical override / workspace / source / embodiment path (ALWAYS downgraded to unqualified).
        xy_half_m, yaw_half_deg = WORKSPACE_MODES[ws_mode]
        rng = np.random.default_rng(int(seed))
        dx_rand = float(rng.uniform(-xy_half_m, xy_half_m))
        dy_rand = float(rng.uniform(-xy_half_m, xy_half_m))
        yaw_rand = float(rng.uniform(-yaw_half_deg, yaw_half_deg))
        if "cube_xy_usd" in overrides:
            cube_xy_usd = (float(overrides["cube_xy_usd"][0]), float(overrides["cube_xy_usd"][1]))
        else:
            cube_xy_usd = (float(CUBE_START_M[0] + dx_rand), float(CUBE_START_M[1] + dy_rand))
        if "cube_yaw_deg" in overrides:
            cube_yaw_deg = float(overrides["cube_yaw_deg"])
        else:
            cube_yaw_deg = float(yaw_rand)
        basket_xy_usd = (
            (float(overrides["basket_xy_usd"][0]), float(overrides["basket_xy_usd"][1]))
            if "basket_xy_usd" in overrides
            else (float(BASKET_CENTER_XY_M[0]), float(BASKET_CENTER_XY_M[1]))
        )
        lift_z = float(overrides.get("lift_target_z_m", 0.115))
        sg_cube_x, sg_cube_y = usd_xy_to_sg_xy(cube_xy_usd[0], cube_xy_usd[1])
        sg_basket_x, sg_basket_y = (
            NOMINAL_BASKET_XY
            if "basket_xy_usd" not in overrides
            else usd_xy_to_sg_xy(basket_xy_usd[0], basket_xy_usd[1])
        )
        dr = sample_cluttered_room_dr(
            int(seed),
            cube_xy_usd,
            scene_profile="cluttered_room_v1",
            arm_layout_preset=embodiment.arm_layout_preset,
        )
        dist_obbs = distractor_obbs_from_dr(dr)
        handover_pos = arm_layout_handover_pos_sg(embodiment.arm_layout_preset)
        sc = SceneConfig(
            cube_xy=(float(sg_cube_x), float(sg_cube_y)),
            cube_yaw=float(NOMINAL_CUBE_YAW + math.radians(cube_yaw_deg)),
            handover_pos=handover_pos,
            handover_yaw=NOMINAL_HANDOVER_YAW,
            basket_xy=(float(sg_basket_x), float(sg_basket_y)),
            distractors=dist_obbs,
            lift_target_z_m=lift_z,
            demo_category=eff_cat,  # type: ignore[arg-type]
            correction_seed=int(seed),
        )
        pipe = ScheduleGenPipeline(
            seed_parquet=self.source_parquet,
            arm_layout_preset=embodiment.arm_layout_preset,
            home_pose_preset=embodiment.home_pose_preset,
        )
        demo = pipe.generate_demo(
            sc,
            planner_seed=int(seed),
            max_steps=task.max_plan_steps,
            max_grasp_abs_j4_rad=0.85,
            arm_layout_preset=embodiment.arm_layout_preset,
            home_pose_preset=embodiment.home_pose_preset,
        )
        gates = evaluate_episode_gates(demo)
        q_traj = np.asarray(demo.joint_targets_12d, dtype=np.float32)
        bounds = validate_raw_recovery_action_bounds(q_traj)
        within_horizon = 0 < int(q_traj.shape[0]) <= int(task.max_plan_steps)
        cpu_ok = bool(gates["task_evaluator_passed"] and bounds["valid"] and within_horizon)
        scene_params = {
            "workspace_mode": ws_mode,
            "cube_xy_usd": [cube_xy_usd[0], cube_xy_usd[1]],
            "cube_yaw_deg": cube_yaw_deg,
            "basket_xy_usd": [basket_xy_usd[0], basket_xy_usd[1]],
            "handover_pos_sg": [float(v) for v in handover_pos],
            "lift_target_z_m": lift_z,
            "arm_layout_preset": embodiment.arm_layout_preset,
            "home_pose_preset": embodiment.home_pose_preset,
            "skill_source": "explicit_local_parquet" if self.source_parquet is not None else "built_in_synthetic_templates",
            "distractor_placements": [
                {
                    "slot_name": str(pl["slot_name"]),
                    "pos_local_xyz_m": [float(v) for v in pl["pos_local_xyz_m"]],
                    "quat_xyzw": [float(v) for v in pl["quat_xyzw"]],
                    "active": bool(pl.get("active", True)),
                }
                for pl in (dr.get("distractor_layout") or {}).get("placements", [])
            ],
            "custom_override": True,
        }
        eff_digest = compute_effective_scene_digest(
            template_scene_digest,
            embodiment_digest=emb_digest,
            seed=int(seed),
            category=eff_cat,
            scene_params=scene_params,
            applied_overrides=raw_overrides,
        )
        return ExpertPlanArtifact(
            task_id=task.task_id,
            generator_id=self.generator_id,
            category=eff_cat,
            seed=int(seed),
            scene_digest=eff_digest,
            template_scene_digest=template_scene_digest,
            embodiment_digest=emb_digest,
            applied_overrides=raw_overrides,
            joint_targets_12d=q_traj,
            control_hz=M16_CONTROL_HZ,
            max_plan_steps=int(task.max_plan_steps),
            eligible=cpu_ok,
            stage1_handoff_supported=False,
            phase_events={k: int(v) for k, v in demo.sync_events.items()},
            scene_params=scene_params,
            clearance_report={
                "min_camera_table_clearance_mm": float(demo.metrics.min_camera_table_clearance_mm),
                "min_inter_arm_clearance_mm": float(demo.metrics.min_inter_arm_clearance_mm),
                "gates": gates,
                "bounds_valid": bool(bounds["valid"]),
                "within_max_plan_steps": within_horizon,
            },
            cpu_gates_passed=cpu_ok,
            qualification_status="unqualified",
            warnings=(
                "Non-canonical scene/workspace/source/embodiment override applied: artifact is downgraded to 'unqualified' and requires fresh live N=1 certification.",
                "CPU planning & inspection only (not directly bridged to Stage 1).",
            ),
        )


__all__ = [
    "ALLOWED_HANDOVER_OVERRIDES",
    "HANDOVER_QUALIFICATION",
    "ScheduleGenHandoverGenerator",
    "build_cube_handover_task_spec",
    "validate_cube_handover_overrides",
]
