"""Unified Expert, DAgger/Recovery, and 4-category ScheduleGen bridge for Newton Lab 3.1.

Preserves exact M16 folded home (``folded_home_v1``), ``cluttered_room_v1``,
3-camera ``480x480`` @ ``20 Hz`` rig, 12D ``20 Hz`` sync (``60 Hz / decimation=3``),
all 4 intentional correction categories, explicit DART on/off switch, zero
clipping/relabeling, and strict ordered physical parity gating before bulk runs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_so101.core.task_contract import (
    CANONICAL_JOINT_ORDER_12D,
    DEFAULT_TASK_PROMPT,
    M16_CAMERA_KEYS,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_IMAGE_HW,
    M16_PHYSICS_HZ,
    BimanualM16TaskContract,
    build_default_m16_contract,
)
from bimanual_so101.data.lerobot_v3_exporter import CategoryDatasetExporter

from bimanual_so101.core.paths import REPO_ROOT

SCHEDULEGEN_CATEGORIES: tuple[str, ...] = (
    "cat1_normal",
    "cat2_pickup_corr",
    "cat3_handover_corr",
    "cat4_dual_corr",
)
DEFAULT_M16_CATEGORY_WEIGHTS: dict[str, float] = {
    "cat1_normal": 0.70,
    "cat2_pickup_corr": 0.14,
    "cat3_handover_corr": 0.08,
    "cat4_dual_corr": 0.08,
}
PARKED_R_DART_RAD: float = 0.022
PARKED_R_DART_MAX_VEL_RAD_TICK: float = 0.006

# Verified timing profiles matching bimanual_so101.core.visual_data.home_poses.resolve_home_timing_profile.
FOLDED_MAX_PLAN_STEPS: int = 1000
FOLDED_STRICT_MAX_STEPS: int = 1050
FOLDED_REALWORLD_MAX_STEPS: int = 1650
LEGACY_STRICT_MAX_STEPS: int = 900
LEGACY_REALWORLD_MAX_STEPS: int = 1500


def build_parked_r_dart_trace(
    r_start: int,
    seed: int,
    amp_rad: float,
    *,
    max_vel_rad_tick: float = PARKED_R_DART_MAX_VEL_RAD_TICK,
) -> np.ndarray:
    """Build deterministic velocity-clamped parked-R restoring DART offset trace ``(T_park, 6)``.

    Matches ``bimanual_so101.schedulegen/scripts/generate_visual_dataset_tiled.py`` verbatim:
    smooth multi-sine perturbations on right arm joints ``j0..j4`` plus coherent
    unfold-direction component ``[0.0, 0.9, -1.0, -0.9, -0.4]`` and non-negative jaw
    wave in ``[0, min(0.025, 1.15 * amp)]``, cosine-ramped over ``[2, 10]`` and
    ``[r_start - 30, r_start - 18]``, velocity-clamped to ``0.006 rad/tick``.
    """
    amp = float(amp_rad)
    r_s = int(r_start)
    if amp <= 0.0 or r_s < 40:
        return np.zeros((0, 6), dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xDA27]))
    p1 = rng.uniform(28.0, 56.0, size=5)
    p2 = rng.uniform(14.0, 26.0, size=5)
    phi1 = rng.uniform(0.0, 2.0 * math.pi, size=5)
    phi2 = rng.uniform(0.0, 2.0 * math.pi, size=5)
    p_u = float(rng.uniform(24.0, 48.0))
    phi_u = float(rng.uniform(0.0, 2.0 * math.pi))
    p_jaw = float(rng.uniform(24.0, 48.0))
    phi_jaw = float(rng.uniform(0.0, 2.0 * math.pi))
    u_dir = np.array([0.0, 0.9, -1.0, -0.9, -0.4], dtype=np.float64)
    jaw_amp = min(0.025, 1.15 * amp)

    trace = np.zeros((r_s, 6), dtype=np.float64)
    prev = np.zeros(6, dtype=np.float64)
    for t in range(r_s):
        if t < 2 or t >= r_s - 18:
            target = np.zeros(6, dtype=np.float64)
        else:
            if t < 10:
                w = 0.5 * (1.0 - math.cos(math.pi * float(t - 2) / 8.0))
            elif t <= r_s - 30:
                w = 1.0
            else:
                w = 0.5 * (1.0 + math.cos(math.pi * float(t - (r_s - 30)) / 12.0))
            arm_raw = (
                0.35 * amp * np.sin(2.0 * math.pi * float(t) / p1 + phi1)
                + 0.20 * amp * np.sin(2.0 * math.pi * float(t) / p2 + phi2)
                + 0.55 * amp * u_dir * math.sin(2.0 * math.pi * float(t) / p_u + phi_u)
            )
            arm_d = w * np.clip(arm_raw, -amp, amp)
            jaw_d = w * jaw_amp * 0.5 * (1.0 - math.cos(2.0 * math.pi * float(t) / p_jaw + phi_jaw))
            target = np.concatenate([arm_d, [jaw_d]])
        step = np.clip(target - prev, -float(max_vel_rad_tick), float(max_vel_rad_tick))
        prev = prev + step
        prev[:5] = np.clip(prev[:5], -amp, amp)
        prev[5] = float(np.clip(prev[5], 0.0, jaw_amp))
        trace[t] = prev
    return trace


def detect_right_arm_launch_step(joint_targets_12d: np.ndarray, *, threshold_rad: float = 0.02) -> int:
    """Return first tick where right arm ``j0..j4`` moves beyond ``threshold_rad`` from home."""
    q = np.asarray(joint_targets_12d, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 12 or q.shape[0] == 0:
        raise ValueError(f"Expected non-empty (T, 12) trajectory, got {q.shape}")
    moved = np.max(np.abs(q[:, 6:11] - q[0, 6:11]), axis=1) > float(threshold_rad)
    return int(np.argmax(moved)) if bool(np.any(moved)) else int(q.shape[0])

ORDERED_QUALIFICATION_STAGES: tuple[str, ...] = (
    "m2_replay",
    "m3_replay",
    "fresh_expert",
    "schedulegen_4cat",
    "dagger_recovery",
    "bulk_collect",
)

# Map ScheduleGen 4 categories onto Project 1's 4-category separated dataset convention.
SCHEDULEGEN_TO_EXPORT_CATEGORY: dict[str, str] = {
    "cat1_normal": "nominal",
    "cat2_pickup_corr": "workspace_randomized",
    "cat3_handover_corr": "cluttered_distractors",
    "cat4_dual_corr": "recovery_dagger",
}


@dataclass(frozen=True)
class ScheduleGenNewtonConfig:
    """Configuration for 4-category ScheduleGen + Expert + DAgger replay on Newton."""

    categories: tuple[str, ...] = SCHEDULEGEN_CATEGORIES
    category_counts: dict[str, int] = field(
        default_factory=lambda: {
            "cat1_normal": 4,
            "cat2_pickup_corr": 4,
            "cat3_handover_corr": 4,
            "cat4_dual_corr": 4,
        }
    )
    dart_enabled: bool = False
    parked_r_dart_rad: float = PARKED_R_DART_RAD
    physics_backend: str = "newton_mjwarp"
    renderer_variant: str = "ovrtx_pathtraced"
    evaluator_mode: str = "both"
    home_pose_preset: str = "folded_home_v1"
    scene_profile: str = "cluttered_room_v1"
    physics_hz: int = M16_PHYSICS_HZ
    control_hz: int = M16_CONTROL_HZ
    decimation: int = M16_DECIMATION
    allow_action_clipping: bool = False
    allow_failure_relabeling: bool = False
    seed_base: int = 920000

    def effective_dart_rad(self) -> float:
        return float(self.parked_r_dart_rad) if self.dart_enabled else 0.0

    def validate(self) -> None:
        if not self.categories:
            raise ValueError("categories must be non-empty")
        bad = [c for c in self.categories if c not in SCHEDULEGEN_CATEGORIES]
        if bad:
            raise ValueError(f"Unsupported ScheduleGen categories: {bad}; expected subset of {SCHEDULEGEN_CATEGORIES}")
        for cat in self.categories:
            cnt = int(self.category_counts.get(cat, 0))
            if cnt < 1:
                raise ValueError(f"Category {cat!r} count must be >= 1, got {cnt}")
        if self.dart_enabled and not (0.0 < self.parked_r_dart_rad <= 0.05):
            raise ValueError(f"Invalid parked_r_dart_rad={self.parked_r_dart_rad}")
        if self.physics_hz != self.control_hz * self.decimation:
            raise ValueError("physics_hz must equal control_hz * decimation")
        if self.evaluator_mode not in ("both", "strict_only"):
            raise ValueError(f"Invalid evaluator_mode {self.evaluator_mode!r}; expected 'both' or 'strict_only'")
        if self.allow_action_clipping:
            raise ValueError("Raw-bounds enforcement forbids action clipping during qualification/collection")
        if self.allow_failure_relabeling:
            raise ValueError("Relabeling failures as successes is strictly forbidden")


class QualificationGateChecker:
    """Enforces sequential physical qualification gates before bulk demos or training."""

    REQUIRED_PRIOR_KEYS: dict[str, tuple[str, ...]] = {
        "m2_replay": (),
        "m3_replay": ("m2_replay_reviewed",),
        "fresh_expert": ("m2_replay_passed_or_justified", "m3_exact_replay_783_passed"),
        "schedulegen_4cat": ("m3_exact_replay_783_passed", "fresh_expert_passed"),
        "dagger_recovery": ("m3_exact_replay_783_passed", "fresh_expert_passed"),
        "bulk_collect": (
            "m3_exact_replay_783_passed",
            "fresh_expert_passed",
            "schedulegen_4cat_passed",
        ),
    }

    def check_stage_allowed(
        self,
        stage: str,
        *,
        parity_receipt: Mapping[str, Any] | None = None,
        parity_receipt_path: Path | None = None,
    ) -> dict[str, Any]:
        if stage not in self.REQUIRED_PRIOR_KEYS:
            raise ValueError(f"Unknown stage {stage!r}; expected one of {ORDERED_QUALIFICATION_STAGES}")
        required = self.REQUIRED_PRIOR_KEYS[stage]
        if not required:
            return {"allowed": True, "stage": stage, "missing_gates": []}

        receipt: Mapping[str, Any] | None = parity_receipt
        if receipt is None and parity_receipt_path is not None:
            p = Path(parity_receipt_path)
            if not p.is_file():
                return {
                    "allowed": False,
                    "stage": stage,
                    "missing_gates": list(required),
                    "reason": f"Parity receipt not found: {p}",
                }
            receipt = json.loads(p.read_text(encoding="utf-8"))

        if receipt is None:
            return {
                "allowed": False,
                "stage": stage,
                "missing_gates": list(required),
                "reason": "Missing parity receipt JSON required before advancing past exact-tape replay.",
            }

        gates_map = receipt.get("gates", receipt)
        missing = [k for k in required if not bool(gates_map.get(k, False))]
        if missing:
            return {
                "allowed": False,
                "stage": stage,
                "missing_gates": missing,
                "reason": f"Prerequisite physical gates not passed: {missing}",
            }
        if int(receipt.get("collisions", 0)) != 0 or int(receipt.get("guard_rejections", 0)) != 0:
            return {
                "allowed": False,
                "stage": stage,
                "missing_gates": ["zero_collisions_and_guard_rejections"],
                "reason": "Receipt reports collisions or combined-torque guard rejections.",
            }
        return {"allowed": True, "stage": stage, "missing_gates": []}

    def require_stage_allowed(
        self,
        stage: str,
        *,
        parity_receipt: Mapping[str, Any] | None = None,
        parity_receipt_path: Path | None = None,
    ) -> None:
        res = self.check_stage_allowed(
            stage,
            parity_receipt=parity_receipt,
            parity_receipt_path=parity_receipt_path,
        )
        if not res["allowed"]:
            raise RuntimeError(f"Qualification gate blocked stage {stage!r}: {res['reason']}")


def validate_raw_recovery_action_bounds(
    actions_12d: np.ndarray,
    *,
    joint_limits_min_12: np.ndarray | None = None,
    joint_limits_max_12: np.ndarray | None = None,
    tol_rad: float = 5e-4,
) -> dict[str, Any]:
    """Validate raw unclipped 12D DAgger/recovery commands against joint limits."""
    arr = np.asarray(actions_12d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 12 or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite (T, 12) action array, got {arr.shape}")
    if joint_limits_min_12 is None:
        lo_arm = np.array([-1.919862, -1.745329, -1.689999, -1.658063, -2.743850, -0.174533])
        joint_limits_min_12 = np.concatenate((lo_arm, lo_arm))
    if joint_limits_max_12 is None:
        hi_arm = np.array([1.919862, 1.745329, 1.689999, 1.658063, 2.841210, 1.745329])
        joint_limits_max_12 = np.concatenate((hi_arm, hi_arm))
    oob_low = np.maximum(0.0, (joint_limits_min_12[None, :] - tol_rad) - arr)
    oob_high = np.maximum(0.0, arr - (joint_limits_max_12[None, :] + tol_rad))
    oob_count = int(np.sum((oob_low > 0.0) | (oob_high > 0.0)))
    max_excess = float(max(np.max(oob_low), np.max(oob_high)))
    return {
        "valid": oob_count == 0,
        "oob_count": oob_count,
        "max_excess_rad": max_excess,
        "clipped": False,
        "relabeled": False,
    }


def probe_source_expert_and_schedulegen() -> dict[str, Any]:
    """Read-only probe checking availability of in-repo ScheduleGen and evaluator modules."""
    pkg_root = REPO_ROOT / "src" / "bimanual_so101"
    core_dir = pkg_root / "core"
    sg_dir = pkg_root / "schedulegen"
    return {
        "home_poses_py_exists": (core_dir / "home_poses.py").is_file(),
        "cluttered_room_dr_py_exists": (core_dir / "cluttered_room_dr.py").is_file(),
        "realworld_eval_py_exists": (core_dir / "realworld_eval.py").is_file(),
        "schedulegen_contracts_exists": (sg_dir / "contracts.py").is_file(),
        "schedulegen_milp_exists": (sg_dir / "milp_scheduler.py").is_file(),
        "schedulegen_motion_planner_exists": (sg_dir / "motion_planner.py").is_file(),
        "schedulegen_exporter_exists": (sg_dir / "exporter.py").is_file(),
        "schedulegen_skill_extractor_exists": (sg_dir / "skill_extractor.py").is_file(),
        "schedulegen_pipeline_exists": (sg_dir / "pipeline.py").is_file(),
    }


def plan_real_schedulegen_cases_cpu(
    cfg: ScheduleGenNewtonConfig,
    *,
    max_plan_steps: int = FOLDED_STRICT_MAX_STEPS,
    max_attempts_per_case: int = 8,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the real pure-CPU ``bimanual_so101.schedulegen`` planner (zero GPU).

    Produces actual collision-checked ``joint_targets_12d`` trajectories + ``pose_spec``
    + ``dr_spec`` per category (respecting ``cfg.dart_enabled``).
    """
    cfg.validate()

    try:
        from bimanual_so101.schedulegen.cluttered_room_dr import (
            distractor_obbs_from_dr,
            sample_cluttered_room_dr,
            usd_xy_to_sg_xy,
        )
        from bimanual_so101.schedulegen.contracts import (
            NOMINAL_BASKET_XY,
            NOMINAL_CUBE_YAW,
            NOMINAL_HANDOVER_POS,
            NOMINAL_HANDOVER_YAW,
            SceneConfig,
        )
        from bimanual_so101.schedulegen.exporter import evaluate_episode_gates
        from bimanual_so101.schedulegen.milp_scheduler import schedule_bimanual_arms
        from bimanual_so101.schedulegen.motion_planner import build_arm_composite_paths
        from bimanual_so101.schedulegen.skill_extractor import adapt_skills_to_scene, load_multi_source_skill_libraries
    except Exception as exc:
        return {
            "ok": False,
            "planner_available": False,
            "blocker": f"{type(exc).__name__}: {exc}",
            "planned_cases": [],
            "failed_cases": [],
        }

    try:
        lib = load_multi_source_skill_libraries()[0]["library"]
    except Exception as exc:
        return {
            "ok": False,
            "planner_available": False,
            "blocker": f"skill_library_load_failed: {type(exc).__name__}: {exc}",
            "planned_cases": [],
            "failed_cases": [],
        }

    planned_cases: list[dict[str, Any]] = []
    failed_cases: list[dict[str, Any]] = []
    nominal_xy = (-0.34, -0.04)
    cursor_seed = int(cfg.seed_base)

    for cat in cfg.categories:
        cnt = int(cfg.category_counts[cat])
        for slot_i in range(cnt):
            seed = cursor_seed + slot_i
            rng = np.random.default_rng(seed)
            last_err = ""
            solved = None
            for att in range(int(max_attempts_per_case)):
                dx = float(rng.uniform(-0.015, 0.015))
                dy = float(rng.uniform(-0.015, 0.015))
                yaw_rad = float(np.deg2rad(rng.uniform(-10.0, 10.0)))
                xm, ym = nominal_xy[0] + dx, nominal_xy[1] + dy
                dr = sample_cluttered_room_dr(
                    seed + 1000 * att,
                    (xm, ym),
                    scene_profile=cfg.scene_profile,
                    arm_layout_preset="tabletop_parallel_v1",
                )
                dist_obbs = distractor_obbs_from_dr(dr)
                sg_x, sg_y = usd_xy_to_sg_xy(xm, ym)
                sc = SceneConfig(
                    cube_xy=(float(sg_x), float(sg_y)),
                    cube_yaw=NOMINAL_CUBE_YAW + yaw_rad,
                    handover_pos=NOMINAL_HANDOVER_POS,
                    handover_yaw=NOMINAL_HANDOVER_YAW,
                    basket_xy=NOMINAL_BASKET_XY,
                    distractors=dist_obbs,
                    lift_target_z_m=0.115,
                    demo_category=cat,  # type: ignore[arg-type]
                    correction_seed=seed,
                )
                try:
                    ad = adapt_skills_to_scene(
                        lib,
                        sc,
                        trim_safe_handover_only=False,
                        max_grasp_abs_j4_rad=0.85,
                        home_pose_preset=cfg.home_pose_preset,
                    )
                    lp, rp = build_arm_composite_paths(
                        ad,
                        seed=seed,
                        distractors=dist_obbs,
                        lift_target_z_m=0.115,
                        trim_safe_handover_only=False,
                        trim_q_via_wait=False,
                        unmask_prefix=False,
                        max_grasp_abs_j4_rad=0.85,
                        home_pose_preset=cfg.home_pose_preset,
                        jaw_only_right_home_open=True,
                    )
                    demo = schedule_bimanual_arms(
                        lp,
                        rp,
                        scene=sc,
                        max_steps=int(max_plan_steps),
                        trim_safe_handover_only=False,
                        trim_q_via_wait=False,
                    )
                    gates = evaluate_episode_gates(demo)
                    if not gates["task_evaluator_passed"]:
                        last_err = f"cpu_gates_failed:{[k for k, v in gates.items() if not v]}"
                        continue
                    q_traj = np.asarray(demo.joint_targets_12d, dtype=np.float32)
                    r_arm_launch = detect_right_arm_launch_step(q_traj)
                    npz_file: str | None = None
                    if save_dir is not None:
                        out_dir = Path(save_dir)
                        out_dir.mkdir(parents=True, exist_ok=True)
                        npz_p = out_dir / f"{cat}_seed{seed}.npz"
                        np.savez_compressed(npz_p, joint_targets_12d=q_traj)
                        npz_file = str(npz_p)
                    solved = {
                        "category": cat,
                        "seed": seed,
                        "attempts_used": att + 1,
                        "scheduled_ticks": int(q_traj.shape[0]),
                        "right_arm_launch_step": int(r_arm_launch),
                        "right_motion_start_step": int(demo.metrics.right_motion_start_step),
                        "cube_pose_xyz_xyzw": [
                            float(xm),
                            float(ym),
                            0.025,
                            0.0,
                            0.0,
                            float(np.sin(0.5 * yaw_rad)),
                            float(np.cos(0.5 * yaw_rad)),
                        ],
                        "dart_enabled": bool(cfg.dart_enabled),
                        "parked_r_dart_rad": cfg.effective_dart_rad(),
                        "cpu_gates_passed": True,
                        "npz_path": npz_file,
                        "min_camera_table_clearance_mm": float(demo.metrics.min_camera_table_clearance_mm),
                        "min_inter_arm_clearance_mm": float(demo.metrics.min_inter_arm_clearance_mm),
                        "distractor_placements": [
                            {
                                "slot_name": str(pl["slot_name"]),
                                "pos_local_xyz_m": [float(v) for v in pl["pos_local_xyz_m"]],
                                "quat_xyzw": [float(v) for v in pl["quat_xyzw"]],
                                "active": bool(pl.get("active", True)),
                                "color_rgb": [float(v) for v in pl["color_rgb"]] if pl.get("color_rgb") else None,
                            }
                            for pl in (dr.get("distractor_layout") or {}).get("placements", [])
                        ],
                    }
                    break
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
            if solved is not None:
                planned_cases.append(solved)
            else:
                failed_cases.append({"category": cat, "seed": seed, "error": last_err})
        cursor_seed += max(cnt, 100)

    return {
        "ok": len(failed_cases) == 0 and len(planned_cases) > 0,
        "planner_available": True,
        "planned_count": len(planned_cases),
        "failed_count": len(failed_cases),
        "planned_cases": planned_cases,
        "failed_cases": failed_cases,
    }


def build_schedulegen_4cat_plan(
    cfg: ScheduleGenNewtonConfig,
    *,
    contract: BimanualM16TaskContract | None = None,
) -> dict[str, Any]:
    """Generate a validated CPU-only plan covering all 4 ScheduleGen categories + DART switch."""
    cfg.validate()
    c = build_default_m16_contract() if contract is None else contract
    c.validate()
    per_cat: dict[str, Any] = {}
    cursor_seed = int(cfg.seed_base)
    total_eps = 0
    for cat in cfg.categories:
        cnt = int(cfg.category_counts[cat])
        seeds = list(range(cursor_seed, cursor_seed + cnt))
        cursor_seed += max(cnt, 100)
        total_eps += cnt
        per_cat[cat] = {
            "export_category_dir": SCHEDULEGEN_TO_EXPORT_CATEGORY[cat],
            "episode_count": cnt,
            "seeds": seeds,
            "dart_enabled": bool(cfg.dart_enabled),
            "parked_r_dart_rad": cfg.effective_dart_rad(),
        }
    return {
        "schema_version": "so101_newton_schedulegen_4cat_plan_v1",
        "mode": "plan_only_cpu",
        "physics_backend": cfg.physics_backend,
        "renderer_variant": cfg.renderer_variant,
        "evaluator_mode": cfg.evaluator_mode,
        "home_pose_preset": c.home_pose_preset,
        "scene_profile": c.scene_profile,
        "camera_order": list(M16_CAMERA_KEYS),
        "image_hw": list(M16_IMAGE_HW),
        "physics_hz": cfg.physics_hz,
        "control_hz": cfg.control_hz,
        "decimation": cfg.decimation,
        "joint_order": list(CANONICAL_JOINT_ORDER_12D),
        "dart_enabled": bool(cfg.dart_enabled),
        "parked_r_dart_rad": cfg.effective_dart_rad(),
        "total_planned_episodes": total_eps,
        "categories": per_cat,
        "category_mix_default_m16": dict(DEFAULT_M16_CATEGORY_WEIGHTS),
        "allow_action_clipping": False,
        "allow_failure_relabeling": False,
        "source_probe": probe_source_expert_and_schedulegen(),
    }



def export_4cat_lerobot_v3_layout(
    export_root: str | Path,
    category_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    image_hw: tuple[int, int] = M16_IMAGE_HW,
    allow_stub_video: bool = True,
    contract: BimanualM16TaskContract | None = None,
) -> dict[str, Any]:
    """Export episodes into isolated 4-category ``LeRobotDataset v3.0`` dirs under ``export_root``."""
    total_eps = sum(len(v) for v in category_episodes.values())
    if not category_episodes or total_eps == 0:
        raise ValueError("Refusing to export empty dataset: 0 accepted episodes")
    out_root = Path(export_root)
    exporter = CategoryDatasetExporter(
        export_root=out_root,
        fps=M16_CONTROL_HZ,
        task_prompt=contract.task_prompt if contract is not None else DEFAULT_TASK_PROMPT,
        camera_keys=M16_CAMERA_KEYS,
        allow_video_stub=allow_stub_video,
    )
    summaries: dict[str, Any] = {}
    for raw_cat, episodes in category_episodes.items():
        if raw_cat not in SCHEDULEGEN_TO_EXPORT_CATEGORY and raw_cat not in SCHEDULEGEN_TO_EXPORT_CATEGORY.values():
            raise ValueError(f"Unknown category {raw_cat!r}")
        dest_cat = SCHEDULEGEN_TO_EXPORT_CATEGORY.get(raw_cat, raw_cat)
        for ep in episodes:
            if not bool(ep.get("accepted", True)):
                raise ValueError("Refusing to export rejected episode into training dataset")
            if "steps" in ep:
                ep_payload = dict(ep)
                if not allow_stub_video:
                    ep_steps = ep_payload.get("steps") or []
                    if not ep_steps:
                        raise ValueError(f"Refusing to export 0-step episode in {raw_cat!r}")
                    for st_i, st in enumerate(ep_steps):
                        imgs = st.get("images")
                        if not isinstance(imgs, Mapping) or set(M16_CAMERA_KEYS) - set(imgs.keys()):
                            raise ValueError(
                                f"Episode in {raw_cat!r} step {st_i} missing required RGB cameras "
                                f"{list(M16_CAMERA_KEYS)} (allow_stub_video=False)"
                            )
            else:
                s12 = np.asarray(ep["states_12"], dtype=np.float32)
                s36 = np.asarray(ep["states_36"], dtype=np.float32)
                a12 = np.asarray(ep["actions_12"], dtype=np.float32)
                ad12 = np.asarray(ep["actions_delta_12"], dtype=np.float32)
                frames = ep.get("frames")
                if not allow_stub_video:
                    if frames is None or len(frames) != s12.shape[0] or s12.shape[0] == 0:
                        raise ValueError(
                            f"Refusing to export episode in {raw_cat!r} without synchronized RGB frames "
                            f"(frames={0 if frames is None else len(frames)}, steps={s12.shape[0]}, "
                            "allow_stub_video=False)"
                        )
                    for fr_i, fr in enumerate(frames):
                        if not isinstance(fr, Mapping) or set(M16_CAMERA_KEYS) - set(fr.keys()):
                            raise ValueError(
                                f"Episode in {raw_cat!r} frame {fr_i} missing required RGB cameras "
                                f"{list(M16_CAMERA_KEYS)} (allow_stub_video=False)"
                            )
                steps = []
                for idx in range(s12.shape[0]):
                    step_rec: dict[str, Any] = {
                        "observation.state": s12[idx],
                        "observation.state_deployable_36d": s36[idx],
                        "action": a12[idx],
                        "action.delta_norm_12": ad12[idx],
                    }
                    if frames is not None:
                        step_rec["images"] = frames[idx]
                    steps.append(step_rec)
                ep_payload = {
                    "accepted": True,
                    "steps": steps,
                    "task_prompt": str(
                        ep.get("task_prompt", contract.task_prompt if contract is not None else DEFAULT_TASK_PROMPT)
                    ),
                    "camera_specs": {
                        cam: {"width": int(image_hw[1]), "height": int(image_hw[0])}
                        for cam in M16_CAMERA_KEYS
                    },
                }
            exporter.add_episode(dest_cat, ep_payload)
        summaries[raw_cat] = {"dest_category": dest_cat, "episode_count": len(episodes)}
    finalized = exporter.flush(require_accepted=True)
    contract_paths: list[str] = []
    if contract is not None:
        contract.validate()
        rig = contract.camera_rig
        cams_meta: dict[str, Any] = {}
        for cam_spec in (rig.overview, rig.left_wrist, rig.right_wrist):
            cams_meta[cam_spec.name] = {
                "preset_id": cam_spec.preset_id,
                "width": int(cam_spec.resolution_wh[0]),
                "height": int(cam_spec.resolution_wh[1]),
                "fps": int(cam_spec.fps),
                "focal_length_mm": float(cam_spec.focal_length_mm),
                "horizontal_aperture_mm": float(cam_spec.horizontal_aperture_mm),
                "vertical_aperture_mm": float(cam_spec.vertical_aperture_mm),
                "pos_m": [float(v) for v in cam_spec.pos_m],
                "rot_xyzw": [float(v) for v in cam_spec.rot_xyzw],
                "convention": cam_spec.convention,
                "wrist_optical_shift_m": float(cam_spec.wrist_optical_shift_m),
                "intrinsic_3x3": cam_spec.intrinsics_3x3().tolist(),
            }
        contract_doc = {
            "schema_version": "newton_camera_and_action_contract_v1",
            "environment_profile": contract.environment_profile,
            "scene_profile": contract.scene_profile,
            "lighting_profile": contract.lighting_profile,
            "home_pose_preset": contract.home_pose_preset,
            "contract_preset": contract.contract_preset,
            "table_material_locked": bool(contract.table_material_locked),
            "table_color_rgb": [float(v) for v in contract.table_color_rgb],
            "table_roughness": float(contract.table_roughness),
            "overview_camera_preset": rig.overview.preset_id,
            "wrist_optics_preset": rig.wrist_optics_preset,
            "wrist_optical_shift_m": float(rig.wrist_optical_shift_m),
            "view_description": contract.view_description,
            "task_prompt": contract.task_prompt,
            "tasks": [contract.task_prompt],
            "state_width": 12,
            "state_deployable_36d_width": 36,
            "action_width": 12,
            "action_representation": "absolute_q_target_rad",
            "policy_relative_representation": contract.policy_relative_representation,
            "action_contract": {
                "prediction_horizon": 16,
                "execution_horizon": 8,
                "action_width": 12,
                "action_representation": "absolute_q_target_rad",
                "policy_relative_representation": contract.policy_relative_representation,
                "joint_order": list(contract.joint_order),
                "joint_units": "rad",
                "gripper_semantics": "absolute_jaw_rad",
                "action_fps": int(contract.control_hz),
            },
            "cameras": cams_meta,
        }
        root_contract_path = out_root / "camera_and_action_contract.json"
        root_contract_path.write_text(json.dumps(contract_doc, indent=2) + "\n", encoding="utf-8")
        contract_paths.append(str(root_contract_path))
        for raw_cat in summaries:
            dest_cat = summaries[raw_cat]["dest_category"]
            cat_ds_dir = out_root / dest_cat / "lerobot_v3_dataset"
            if cat_ds_dir.is_dir():
                cp = cat_ds_dir / "camera_and_action_contract.json"
                cp.write_text(json.dumps(contract_doc, indent=2) + "\n", encoding="utf-8")
                contract_paths.append(str(cp))
    return {
        "export_root": str(out_root),
        "categories": summaries,
        "finalized": finalized,
        "camera_and_action_contract_paths": contract_paths,
    }


__all__ = [
    "DEFAULT_M16_CATEGORY_WEIGHTS",
    "FOLDED_MAX_PLAN_STEPS",
    "FOLDED_REALWORLD_MAX_STEPS",
    "FOLDED_STRICT_MAX_STEPS",
    "LEGACY_REALWORLD_MAX_STEPS",
    "LEGACY_STRICT_MAX_STEPS",
    "ORDERED_QUALIFICATION_STAGES",
    "PARKED_R_DART_MAX_VEL_RAD_TICK",
    "PARKED_R_DART_RAD",
    "QualificationGateChecker",
    "SCHEDULEGEN_CATEGORIES",
    "SCHEDULEGEN_TO_EXPORT_CATEGORY",
    "ScheduleGenNewtonConfig",
    "build_parked_r_dart_trace",
    "build_schedulegen_4cat_plan",
    "detect_right_arm_launch_step",
    "export_4cat_lerobot_v3_layout",
    "plan_real_schedulegen_cases_cpu",
    "probe_source_expert_and_schedulegen",
    "validate_raw_recovery_action_bounds",
]
