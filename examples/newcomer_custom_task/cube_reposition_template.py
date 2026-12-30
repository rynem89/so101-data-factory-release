"""Standalone newcomer example: author and run a custom rigid task without editing core code.

Defines ``left_cube_reposition_example_v0`` using ONLY the public SO-101 Data Factory
contracts, kinematics/clearance checks, seed-pool guards, and adaptive pickup helper.
Exports an explicitly ``unqualified`` CPU-only ``so101_expert_plan_artifact_v2`` bundle
(``stage1_handoff_supported=False``) — never a physical demonstration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bimanual_so101.core.geometry import CUBE_EDGE_M, CUBE_MASS_KG, TABLE_POS_M, TABLE_SIZE_M
from bimanual_so101.factory.contracts import (
    EmbodimentSpec,
    ExpertPlanArtifact,
    PredicateSpec,
    QualificationRecord,
    SceneObjectSpec,
    SceneSpec,
    SkillStepSpec,
    TaskSpec,
    canonical_so101_embodiment,
    check_seed_pool_conflicts,
    compute_effective_scene_digest,
)
from bimanual_so101.factory.tasks.cooperative_stack_cpu import (
    arm_plan,
    cube_transform,
    tilt as _matrix_tilt_deg,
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

NEWCOMER_TASK_ID = "left_cube_reposition_example_v0"
NEWCOMER_GENERATOR_ID = "newcomer_left_reposition_ik_v0"
DEFAULT_SOURCE_XY_USD: tuple[float, float] = (-0.34, -0.10)
DEFAULT_TARGET_XY_USD: tuple[float, float] = (-0.04, -0.23)

_ALLOWED_CFG_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "task_id",
        "category",
        "seed_base",
        "count",
        "source_cube_xy_usd",
        "target_xy_usd",
        "cube_yaw_deg",
        "notes",
    }
)
_NEWCOMER_QUALIFICATION = QualificationRecord(
    status="unqualified",
    cpu_verified=False,
    gpu_physics_qualified=False,
    gpu_render_qualified=False,
    evidence_summary="Standalone newcomer custom-task CPU example only; no native scene, Stage 1/2, or GPU evidence.",
    blockers=(
        "Example only (not registered in built-in TASK_REGISTRY).",
        "Requires native scene builder, task evaluator, Stage 1 OVPhysX certification, and Stage 2 rendering before use.",
    ),
)


def _load_strict_config(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Config file missing or empty: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            obj: dict[str, Any] = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError(f"Duplicate JSON key {k!r}")
                obj[k] = v
            return obj

        raw = json.loads(text, object_pairs_hook=_no_dups)
    elif path.suffix.lower() in (".yaml", ".yml"):
        class _StrictSafeLoader(yaml.SafeLoader):
            pass

        def _construct_map(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
            out: dict[Any, Any] = {}
            for k_node, v_node in node.value:
                key = loader.construct_object(k_node, deep=deep)
                if key in out:
                    raise ValueError(f"Duplicate YAML key {key!r}")
                out[key] = loader.construct_object(v_node, deep=deep)
            return out

        _StrictSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_map)
        raw = yaml.load(text, Loader=_StrictSafeLoader)
    else:
        raise ValueError(f"Unsupported config extension {path.suffix!r}; expected .yaml, .yml, or .json")
    if not isinstance(raw, Mapping):
        raise ValueError("Config root must be a mapping")
    unknown = sorted(set(raw.keys()) - _ALLOWED_CFG_KEYS)
    if unknown:
        raise ValueError(f"Unknown config key(s): {unknown}")
    if raw.get("schema_version") != "so101_newcomer_task_example_v1":
        raise ValueError(f"Unexpected schema_version: {raw.get('schema_version')!r}")
    if raw.get("task_id") != NEWCOMER_TASK_ID:
        raise ValueError(f"Expected task_id={NEWCOMER_TASK_ID!r}, got {raw.get('task_id')!r}")
    return dict(raw)


def _validate_xy(val: Any, name: str, center: tuple[float, float], tol_m: float) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"{name} must be a 2-element [x, y] list")
    out: list[float] = []
    for coord, ref in zip(val, center, strict=True):
        if type(coord) not in (int, float) or not math.isfinite(float(coord)):
            raise ValueError(f"{name} entries must be finite numbers")
        if abs(float(coord) - float(ref)) > tol_m + 1e-10:
            raise ValueError(
                f"{name}={val} outside bounded CPU example workspace (+/-{tol_m * 1000.0:.1f} mm around {list(center)})"
            )
        out.append(float(coord))
    return out


def build_newcomer_task_spec() -> TaskSpec:
    scene = SceneSpec(
        scene_id="so101_left_cube_reposition_example_v0",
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
                name="RedCube",
                body_type="rigid",
                role="left_arm_reposition_object",
                nominal_pose_xyz_m=(DEFAULT_SOURCE_XY_USD[0], DEFAULT_SOURCE_XY_USD[1], 0.020),
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=(0.80, 0.10, 0.10),
            ),
        ),
        required_physics_capabilities=("rigid_body",),
        randomization_axes={"source_xy": "+/-4 mm", "target_xy": "+/-10 mm around (-0.04, -0.23)", "yaw_deg": "+/-2 deg"},
        notes="Standalone newcomer template only; right arm stays parked at folded home.",
    )
    task = TaskSpec(
        task_id=NEWCOMER_TASK_ID,
        display_name="Newcomer Example: Single-Arm Left Cube Reposition (CPU Only)",
        language_intent="Left arm picks the red cube, places it at the target table marker, and returns home while the right arm stays parked.",
        arm_mode="bimanual_coupled",
        active_arms=("left",),
        default_generator_id=NEWCOMER_GENERATOR_ID,
        scene_spec=scene,
        skill_steps=(
            SkillStepSpec(
                "left_pick_place_marker",
                ("left",),
                "Pick RedCube with canonical adaptive grasp, place at target_xy_usd, release, retreat home.",
            ),
        ),
        sync_rules=(),
        predicates=(
            PredicateSpec(
                "cpu_geometry_and_clearance",
                "safety_guard",
                "Fixed-finger >= 1.0 mm, camera-cube >= 12.5 mm, gripper-table >= 9.1 mm, camera-table >= 15.0 mm, inter-arm >= 14.0 mm.",
            ),
        ),
        max_plan_steps=900,
        qualification=_NEWCOMER_QUALIFICATION,
        recommended_physics_backends=("ov_physx",),
        categories=("nominal", "randomized"),
    )
    task.validate()
    return task


class NewcomerCubeRepositionGenerator:
    """Custom CPU-only ``TrajectoryGenerator`` authored outside ``src/bimanual_so101/``."""

    generator_id = NEWCOMER_GENERATOR_ID
    generator_family = "scripted_ik_spline"
    supported_tasks = (NEWCOMER_TASK_ID,)
    qualification = _NEWCOMER_QUALIFICATION

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "nominal",
        scene_overrides: Mapping[str, Any] | None = None,
    ) -> ExpertPlanArtifact:
        if task.task_id != NEWCOMER_TASK_ID or category not in task.categories:
            raise ValueError(f"Unsupported task/category: {task.task_id!r} / {category!r}")
        if embodiment.spec_digest() != canonical_so101_embodiment().spec_digest():
            raise ValueError("Newcomer example requires canonical parallel folded-home embodiment")
        ov = dict(scene_overrides or {})
        rng = np.random.default_rng(int(seed))
        rnd = category == "randomized"
        src_xy = _validate_xy(
            ov.get("source_cube_xy_usd", (np.asarray(DEFAULT_SOURCE_XY_USD) + (rng.uniform(-0.004, 0.004, 2) if rnd else 0.0)).tolist()),
            "source_cube_xy_usd",
            DEFAULT_SOURCE_XY_USD,
            0.008,
        )
        tgt_xy = _validate_xy(
            ov.get("target_xy_usd", (np.asarray(DEFAULT_TARGET_XY_USD) + (rng.uniform(-0.002, 0.002, 2) if rnd else 0.0)).tolist()),
            "target_xy_usd",
            DEFAULT_TARGET_XY_USD,
            0.010,
        )
        yaw_deg = float(ov["cube_yaw_deg"]) if "cube_yaw_deg" in ov else (float(rng.uniform(-2.0, 2.0)) if rnd else 0.0)
        if not math.isfinite(yaw_deg) or abs(yaw_deg) > 2.0:
            raise ValueError(f"cube_yaw_deg must be finite within +/-2.0 deg, got {yaw_deg!r}")

        h_r = np.asarray(embodiment.q_home_right_rad, dtype=np.float32)
        h_l = np.asarray(embodiment.q_home_left_rad, dtype=np.float32)
        home12 = np.concatenate([h_l, h_r])
        with use_arm_layout(embodiment.arm_layout_preset):
            l_q, ev_l, rel, release_t, m_l = arm_plan(
                "left",
                np.asarray(src_xy, dtype=np.float64),
                np.asarray(tgt_xy, dtype=np.float64),
                math.radians(yaw_deg),
                0.020,
                embodiment,
                int(seed),
            )
            tape = np.column_stack([l_q, np.tile(h_r, (len(l_q), 1))]).astype(np.float32)
            ranges = validate_raw_recovery_action_bounds(tape)
            delta = np.abs(np.diff(tape, axis=0))
            max_arm_rate = float(delta[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].max())
            max_jaw_rate = float(delta[:, [5, 11]].max())
            grip_min = 1000.0
            cam_min = 1000.0
            inter_min = 1000.0
            payload_bottom = 1000.0
            tilt_max = 0.0
            for k, q in enumerate(tape):
                f_l = forward_kinematics(q[:5], "left")
                f_r = forward_kinematics(q[6:11], "right")
                car_l = ev_l["grasp_locked"] <= k < ev_l["released"]
                grip_min = min(grip_min, gripper_table_clearance(f_l, float(q[5])), gripper_table_clearance(f_r, float(q[11])))
                cam_min = min(cam_min, camera_table_clearance(f_l), camera_table_clearance(f_r))
                inter_min = min(
                    inter_min,
                    inter_arm_clearance(f_l, f_r, left_carrying=car_l, right_carrying=False, left_gripper_q=float(q[5]), right_gripper_q=float(q[11])),
                )
                if car_l:
                    t_pay = f_l.T_tcp @ rel
                    payload_bottom = min(payload_bottom, float(_cube_verts(t_pay)[:, 2].min()))
                    tilt_max = max(tilt_max, _matrix_tilt_deg(t_pay))
            ar_l = audit_pickup_approach_fixed_finger(
                l_q[:, :5],
                "left",
                (src_xy[0], src_xy[1]),
                yaw_deg - 90.0,
                pre_pick_tick=ev_l["pre_pick"],
                grasp_locked_tick=ev_l["grasp_locked"],
            )

        tgt_sg = np.asarray(usd_xy_to_sg_xy(*tgt_xy), dtype=np.float64)
        rel_xy_err_m = float(np.linalg.norm(release_t[:2, 3] - tgt_sg))
        rel_z_err_m = abs(float(release_t[2, 3] - 0.020))
        checks = {
            "raw_bounds": bool(ranges["valid"]),
            "rates": bool(max_arm_rate <= 0.035 + 1e-6 and max_jaw_rate <= 0.04 + 1e-6),
            "gripper_table": bool(grip_min >= 0.0091),
            "fixed_finger_approach": bool(ar_l["min_full_approach_margin_mm"] >= 1.0),
            "camera_cube": bool(ar_l["min_camera_cube_clr_mm"] >= 12.5),
            "camera_table": bool(cam_min >= 0.015),
            "inter_arm": bool(inter_min >= 0.014),
            "payload_table": bool(payload_bottom >= -0.003),
            "release_alignment": bool(rel_xy_err_m <= 0.012 and rel_z_err_m <= 0.008),
            "right_parked": bool(np.all(tape[:, 6:] == h_r)),
            "home_boundaries": bool(np.allclose(tape[0], home12) and np.allclose(tape[-60:], home12)),
            "horizon": bool(len(tape) <= task.max_plan_steps),
        }
        if not all(checks.values()):
            raise ValueError(f"Newcomer example CPU clearance check failed: {checks}")

        half = 0.5 * math.radians(yaw_deg)
        scene_params = {
            "objects_init_xyzw": {"RedCube": [src_xy[0], src_xy[1], 0.020, 0.0, 0.0, math.sin(half), math.cos(half)]},
            "source_cube_xy_usd": src_xy,
            "target_xy_usd": tgt_xy,
            "cube_yaw_deg": yaw_deg,
            "planned_release_center_sg": [float(v) for v in release_t[:3, 3]],
            "physical_success": None,
        }
        report = {
            "checks": checks,
            "left": m_l,
            "left_pickup_full_audit": ar_l,
            "total_ticks": int(len(tape)),
            "min_gripper_table_mm": grip_min * 1000.0,
            "min_camera_table_mm": cam_min * 1000.0,
            "min_interarm_mm": inter_min * 1000.0,
            "max_arm_rate": max_arm_rate,
            "max_jaw_rate": max_jaw_rate,
            "max_payload_tilt_deg": tilt_max,
            "release_xy_error_mm": rel_xy_err_m * 1000.0,
            "release_z_error_mm": rel_z_err_m * 1000.0,
            "motion_sha256": hashlib.sha256(tape.tobytes()).hexdigest(),
        }
        emb_d = embodiment.spec_digest()
        tpl_d = task.scene_spec.spec_digest()
        sc_d = compute_effective_scene_digest(
            tpl_d,
            embodiment_digest=emb_d,
            seed=int(seed),
            category=category,
            scene_params=scene_params,
            applied_overrides=ov,
        )
        return ExpertPlanArtifact(
            task_id=NEWCOMER_TASK_ID,
            generator_id=NEWCOMER_GENERATOR_ID,
            category=category,
            seed=int(seed),
            scene_digest=sc_d,
            joint_targets_12d=tape,
            control_hz=20,
            phase_events={k: int(v) for k, v in ev_l.items()},
            scene_params=scene_params,
            clearance_report=report,
            cpu_gates_passed=True,
            qualification_status="unqualified",
            embodiment_digest=emb_d,
            template_scene_digest=tpl_d,
            max_plan_steps=task.max_plan_steps,
            eligible=True,
            stage1_handoff_supported=False,
            applied_overrides=ov,
            warnings=(
                "Standalone newcomer CPU example ONLY. Not registered for Stage 1/2 live execution "
                "and NOT a physically certified demonstration.",
            ),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "cube_reposition_cpu.yaml")
    parser.add_argument("--seed-base", type=int, default=None)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--category", choices=("nominal", "randomized"), default=None)
    parser.add_argument("--target-xy", default=None, help="Optional JSON override, e.g. '[-0.044,-0.228]'")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    cfg = _load_strict_config(args.config)
    seed_base = int(args.seed_base if args.seed_base is not None else cfg.get("seed_base", 1007900))
    count = int(args.count if args.count is not None else cfg.get("count", 1))
    category = str(args.category if args.category is not None else cfg.get("category", "nominal"))
    if seed_base < 0 or not (1 <= count <= 10):
        raise SystemExit("Require seed_base >= 0 and 1 <= count <= 10")

    seeds = [seed_base + i for i in range(count)]
    seed_check = check_seed_pool_conflicts(seeds, purpose="fresh_generation")
    if not seed_check["ok"]:
        payload = {"ok": False, "status": "SEED_CONFLICT", "seed_check": seed_check, "gpu_touched": False}
        print(json.dumps(payload, indent=2) if args.json else f"SEED_CONFLICT: {seed_check['conflicts']}")
        return 4

    ov: dict[str, Any] = {}
    if "source_cube_xy_usd" in cfg:
        ov["source_cube_xy_usd"] = _validate_xy(cfg["source_cube_xy_usd"], "source_cube_xy_usd", DEFAULT_SOURCE_XY_USD, 0.008)
    if args.target_xy is not None:
        parsed_t = json.loads(args.target_xy)
        ov["target_xy_usd"] = _validate_xy(parsed_t, "target_xy_usd", DEFAULT_TARGET_XY_USD, 0.010)
    elif "target_xy_usd" in cfg:
        ov["target_xy_usd"] = _validate_xy(cfg["target_xy_usd"], "target_xy_usd", DEFAULT_TARGET_XY_USD, 0.010)
    if "cube_yaw_deg" in cfg:
        ov["cube_yaw_deg"] = float(cfg["cube_yaw_deg"])

    task = build_newcomer_task_spec()
    emb = canonical_so101_embodiment()
    gen = NewcomerCubeRepositionGenerator()
    episodes: list[dict[str, Any]] = []
    saved: list[dict[str, str]] = []
    for s in seeds:
        art = gen.plan_episode(task, emb, s, category=category, scene_overrides=ov)
        meta = art.metadata_dict()
        if args.out_dir is not None:
            npz_p, json_p = art.save_bundle(args.out_dir)
            saved.append({"npz": str(npz_p), "json": str(json_p)})
        episodes.append(meta)

    result = {
        "ok": True,
        "status": "cpu_plan_only_unqualified",
        "task_id": NEWCOMER_TASK_ID,
        "generator_id": NEWCOMER_GENERATOR_ID,
        "stage1_handoff_supported": False,
        "physical_certification": False,
        "gpu_touched": False,
        "seeds": seeds,
        "seed_check": seed_check,
        "applied_overrides": ov,
        "saved_bundles": saved,
        "episodes": episodes,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"OK (CPU-only unqualified example): {NEWCOMER_TASK_ID} planned {len(episodes)} episode(s) for seeds {seeds}")
        for ep in episodes:
            rep = ep["clearance_report"]
            print(
                f"  seed={ep['seed']} ticks={ep['num_steps']} "
                f"gripper_clr={rep['min_gripper_table_mm']:.2f}mm "
                f"cam_clr={rep['min_camera_table_mm']:.2f}mm "
                f"inter_arm={rep['min_interarm_mm']:.2f}mm"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
