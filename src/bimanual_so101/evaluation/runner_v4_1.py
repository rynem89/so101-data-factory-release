"""Safety-integrated, factory-exact OVPhysX + OVRTX closed-loop evaluator (v4.1).

Pure standalone port using only in-repo ``bimanual_so101.*`` modules.
Zero top-level ``isaaclab``, ``torch``, or ``warp`` imports so all CPU unit tests,
seed builders, and ``--plan-only`` checks run cleanly under ``CUDA_VISIBLE_DEVICES=""``.

Simulation-only benchmark evaluator — never claims physical robot results.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_so101.core.dual_assets import (
    dual_asset_contract_digest,
    make_calibrated_model,
    verify_asset_contract,
)
from bimanual_so101.core.paths import resolve_robot_usd_path
from bimanual_so101.core.quaternions import QUAT_IDENTITY_XYZW, xyzw_to_wxyz
from bimanual_so101.core.task_contract import (
    DEFAULT_TASK_PROMPT,
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    FOLDED_HOME_Q_6,
    M16_CAMERA_KEYS,
    M16_DECIMATION,
    M16_PHYSICS_HZ,
    STRICT_EFFORT_LIMIT_NM,
    STRICT_WRIST_CAM_CLEARANCE_M,
    from_native_arm_state,
    to_native_arm_targets,
)
from bimanual_so101.evaluation.batched_closed_loop import (
    DISTRACTOR_CLOSURE_PARTNERS,
    ContactTelemetryInvalidError,
    V4RenderPhysicsConfig,
    WallBudgetExceededError,
    attach_distractor_closure_sensors,
    compact_record_for_summary,
    decode_contacts_with_raw_evidence,
    dist_closure_sensor_name,
    evaluate_multi_binding_distractor_closure,
    evaluate_seeds_batched_v4,
    resolve_safe_step_targets_and_prestep_guards,
    resolve_v4_mode_config,
    revert_computed_vs_applied_failures,
    run_checked_reset_settle_substeps,
    summarize_split_results_v4_1,
)
from bimanual_so101.evaluation.eval_safety_guards import wrist_cam_clearance_local
from bimanual_so101.evaluation.eval_semantics import (
    DEFAULT_MAX_RW_STEPS,
    DEFAULT_STRICT_900_STEPS,
    DEFAULT_STRICT_MAX_STEPS,
    EVAL_SEMANTICS_VERSION,
    DualEvalTracker,
    fetch_raw_hello_metadata,
)
from bimanual_so101.evaluation.vram_guard import (
    DEFAULT_MAX_TOTAL_VRAM_MIB,
    TotalVramGuard,
    VramGuardError,
    assert_tcp_port_free,
    classify_eval_seed,
)
from bimanual_so101.policies.policy_wire import PolicyWireClient
from bimanual_so101.policies.server_manager import (
    build_policy_server_command,
    managed_policy_server,
    verify_policywire_endpoint,
)
from bimanual_so101.sim.gpu_guard import (
    DEFAULT_GPU_LOCK_PATH,
    DEFAULT_MAX_IDLE_VRAM_MIB,
    DEFAULT_MIN_ADMISSION_RAM_GIB,
    InterruptFlag,
    acquire_gpu_lock,
    await_gpu_idle,
    enforce_live_gpu_guards,
    query_total_gpu_vram_mib_strict,
    read_host_available_ram_gib,
)
from bimanual_so101.sim.solver_guards import (
    EXPECTED_KD,
    EXPECTED_KP,
    GuardViolation,
    check_contact_closure_and_retention_guard,
)

RUNNER_V4_1_SCHEMA_TAG = "candidate_v4_1_factory_aligned_ovphysx"
_SETTLE_PROVEN_DIST_SENTINEL = "__settle_proven_distractor__"


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "torch"):
        return val.torch.detach().cpu().numpy()
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    if hasattr(val, "numpy"):
        return val.numpy()
    return np.asarray(val)


def _read_object_pose_local_7(obj_data: Any, env_idx: int, origin: np.ndarray) -> np.ndarray:
    pose_src = getattr(obj_data, "root_link_pose_w", None)
    raw = _to_numpy(pose_src)[env_idx, :7] if pose_src is not None else _to_numpy(obj_data.root_state_w)[env_idx, :7]
    pose = np.asarray(raw, dtype=np.float64).copy()
    pose[:3] -= origin
    return pose


def _read_object_vel_local_6(obj_data: Any, env_idx: int) -> np.ndarray:
    vel_src = getattr(obj_data, "root_com_vel_w", None)
    if vel_src is None:
        vel_src = getattr(obj_data, "root_com_velocity_w", None)
    raw = _to_numpy(vel_src)[env_idx, :6] if vel_src is not None else _to_numpy(obj_data.root_state_w)[env_idx, 7:13]
    return np.asarray(raw, dtype=np.float64).copy()


def _read_cube_state_local_13_all(obj_data: Any, origins_np: np.ndarray) -> np.ndarray:
    """Read ``(N, 13)`` local cube state using Lab 3.1 ``root_link_pose_w`` + ``root_com_vel_w``."""
    pose_src = getattr(obj_data, "root_link_pose_w", None)
    vel_src = getattr(obj_data, "root_com_vel_w", None)
    if vel_src is None:
        vel_src = getattr(obj_data, "root_com_velocity_w", None)
    if pose_src is not None and vel_src is not None:
        pose_all = _to_numpy(pose_src)[:, :7].astype(np.float64).copy()
        vel_all = _to_numpy(vel_src)[:, :6].astype(np.float64).copy()
        out = np.concatenate((pose_all, vel_all), axis=1)
    else:
        out = _to_numpy(obj_data.root_state_w).astype(np.float64).copy()
    out[:, :3] -= origins_np
    return out


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _persist_partial_wave_v4_1(
    out_dir: Path,
    completed_records: Sequence[Mapping[str, Any]],
    *,
    total_planned: int,
    new_records: Sequence[Mapping[str, Any]],
    vram_guard: TotalVramGuard | None = None,
    mode_cfg: V4RenderPhysicsConfig | None = None,
    status: str = "in_progress",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "partial_per_seed_records.jsonl"
    if new_records:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            for rec in new_records:
                fh.write(json.dumps(compact_record_for_summary(rec), default=str) + "\n")
            fh.flush()
    nom_rows = [r for r in completed_records if r.get("split") == "val_nominal_20"]
    rnd_rows = [r for r in completed_records if r.get("split") == "val_random_20"]
    receipt: dict[str, Any] = {
        "schema_version": f"{RUNNER_V4_1_SCHEMA_TAG}_partial_receipt_v1",
        "status": str(status),
        "completed_count": len(completed_records),
        "total_planned": int(total_planned),
        "completed_seeds": [int(r["seed"]) for r in completed_records],
        "val_nominal_partial": summarize_split_results_v4_1(nom_rows),
        "val_random_partial": summarize_split_results_v4_1(rnd_rows),
        "partial_records_jsonl": str(jsonl_path),
    }
    if mode_cfg is not None:
        receipt["render_physics_config"] = mode_cfg.to_dict()
    if vram_guard is not None:
        receipt["vram_guard"] = vram_guard.report()
    _write_json_atomic(out_dir / "partial_receipt.json", receipt)


def write_telemetry_invalid_abort_receipt_v4_1(
    out_dir: Path,
    exc: ContactTelemetryInvalidError,
    *,
    completed_records: Sequence[Mapping[str, Any]],
    aborted_wave_seeds: Sequence[int],
    total_planned: int,
    total_wall_s: float,
    vram_guard_report: Mapping[str, Any] | None = None,
    owned_processes_cleaned_up: bool = True,
) -> Path:
    """Persist fail-closed telemetry abort receipt preserving raw physical evidence."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "contact_telemetry_invalid_abort_v3",
        "module": "bimanual_so101.evaluation.runner_v4_1",
        "status": "invalid_telemetry_abort",
        "telemetry_invalid": True,
        "classified_as_policy_failure": False,
        "exit_code": 4,
        "owned_processes_cleaned_up": bool(owned_processes_cleaned_up),
        "total_wall_s": round(float(total_wall_s), 2),
        "error": exc.to_dict(),
        "completed_count": len(completed_records),
        "total_planned": int(total_planned),
        "completed_seeds": [int(r["seed"]) for r in completed_records],
        "aborted_wave_seeds": [int(s) for s in aborted_wave_seeds],
        "partial_records_jsonl": str(out_dir / "partial_per_seed_records.jsonl"),
        "partial_receipt_json": str(out_dir / "partial_receipt.json"),
        "vram_guard": dict(vram_guard_report) if vram_guard_report is not None else None,
    }
    out_path = out_dir / "telemetry_invalid_abort.json"
    _write_json_atomic(out_path, payload)
    return out_path


def write_wall_budget_abort_receipt_v4_1(
    out_dir: Path,
    exc: WallBudgetExceededError,
    *,
    completed_records: Sequence[Mapping[str, Any]],
    aborted_wave_seeds: Sequence[int],
    total_planned: int,
    total_wall_s: float,
    vram_guard_report: Mapping[str, Any] | None = None,
    owned_processes_cleaned_up: bool = True,
) -> Path:
    """Persist fail-closed wall-clock budget abort receipt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "wall_budget_abort_v1",
        "module": "bimanual_so101.evaluation.runner_v4_1",
        "status": "wall_budget_abort",
        "exit_code": 5,
        "owned_processes_cleaned_up": bool(owned_processes_cleaned_up),
        "total_wall_s": round(float(total_wall_s), 2),
        "error": exc.to_dict(),
        "completed_count": len(completed_records),
        "total_planned": int(total_planned),
        "completed_seeds": [int(r["seed"]) for r in completed_records],
        "aborted_wave_seeds": [int(s) for s in aborted_wave_seeds],
        "partial_records_jsonl": str(out_dir / "partial_per_seed_records.jsonl"),
        "partial_receipt_json": str(out_dir / "partial_receipt.json"),
        "vram_guard": dict(vram_guard_report) if vram_guard_report is not None else None,
    }
    out_path = out_dir / "wall_budget_abort.json"
    _write_json_atomic(out_path, payload)
    return out_path


def _run_waves_incremental_v4_1(
    env: Any,
    client: Any,
    episode_specs: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    mode_cfg: V4RenderPhysicsConfig,
    total_planned: int,
    prior_completed: list[dict[str, Any]] | None = None,
    aborted_wave_out: list[int] | None = None,
    evaluate_fn: Callable[..., dict[str, Any]] = evaluate_seeds_batched_v4,
    vram_guard: TotalVramGuard | None = None,
    wall_t0: float | None = None,
    max_wall_s: float | None = None,
    on_wave_progress: Callable[[str], None] | None = None,
    **eval_kwargs: Any,
) -> dict[str, Any]:
    """Execute ``episode_specs`` one wave at a time with fail-closed abort persistence."""
    n = int(mode_cfg.num_envs)
    all_completed: list[dict[str, Any]] = prior_completed if prior_completed is not None else []
    split_results: list[dict[str, Any]] = []
    batch_infer_calls = 0
    infer_ms_vals: list[float] = []
    t_all0 = time.perf_counter()

    if not all_completed:
        jsonl_path = out_dir / "partial_per_seed_records.jsonl"
        if jsonl_path.exists():
            jsonl_path.unlink()

    proof_fn = getattr(env, "get_proven_distractor_proof_for_seed", None)
    for w_start in range(0, len(episode_specs), n):
        wave_specs = list(episode_specs[w_start : w_start + n])
        wave_seeds = [int(sp["seed"]) for sp in wave_specs]
        try:
            w_res = evaluate_fn(
                env,
                client,
                wave_specs,
                num_envs=n,
                render_every_tick=mode_cfg.render_every_tick,
                taa_flush_renders=mode_cfg.taa_flush_renders,
                vram_guard=vram_guard,
                wall_t0=wall_t0,
                max_wall_s=max_wall_s,
                prior_completed_count=len(all_completed),
                on_wave_progress=on_wave_progress,
                **eval_kwargs,
            )
        except ContactTelemetryInvalidError:
            if aborted_wave_out is not None:
                aborted_wave_out[:] = wave_seeds
            _persist_partial_wave_v4_1(
                out_dir,
                all_completed,
                total_planned=total_planned,
                new_records=(),
                vram_guard=vram_guard,
                mode_cfg=mode_cfg,
                status="invalid_telemetry_abort",
            )
            raise
        except WallBudgetExceededError:
            if aborted_wave_out is not None:
                aborted_wave_out[:] = wave_seeds
            _persist_partial_wave_v4_1(
                out_dir,
                all_completed,
                total_planned=total_planned,
                new_records=(),
                vram_guard=vram_guard,
                mode_cfg=mode_cfg,
                status="wall_budget_abort",
            )
            raise
        new_rows = list(w_res.get("results") or [])
        if callable(proof_fn):
            for rec in new_rows:
                proof = proof_fn(int(rec["seed"]))
                if proof is not None:
                    rec["proven_distractor_contact_proof"] = proof
        split_results.extend(new_rows)
        all_completed.extend(new_rows)
        batch_infer_calls += int(w_res.get("batch_infer_calls") or 0)
        if w_res.get("infer_ms_mean") is not None:
            infer_ms_vals.append(float(w_res["infer_ms_mean"]))
        _persist_partial_wave_v4_1(
            out_dir,
            all_completed,
            total_planned=total_planned,
            new_records=new_rows,
            vram_guard=vram_guard,
            mode_cfg=mode_cfg,
            status="in_progress",
        )

    return {
        "eval_semantics_version": EVAL_SEMANTICS_VERSION,
        "num_envs": n,
        "results": split_results,
        "wall_clock_s": round(time.perf_counter() - t_all0, 3),
        "batch_infer_calls": batch_infer_calls,
        "infer_ms_mean": round(float(np.mean(infer_ms_vals)), 2) if infer_ms_vals else None,
        "peak_total_vram_mib": vram_guard.report().get("peak_total_vram_mib") if vram_guard is not None else None,
    }


def _build_seed_specs(seeds: Sequence[int], *, split_name: str, randomized: bool) -> list[dict[str, Any]]:
    from bimanual_so101.schedulegen.cluttered_room_dr import sample_cluttered_room_dr

    nom_x, nom_y, nom_z = -0.34, -0.04, 0.025
    specs: list[dict[str, Any]] = []
    for seed in seeds:
        if randomized:
            rng = np.random.default_rng(int(seed))
            dx = float(rng.uniform(-0.02, 0.02))
            dy = float(rng.uniform(-0.02, 0.02))
            yaw_deg = float(rng.uniform(-15.0, 15.0))
        else:
            dx, dy, yaw_deg = 0.0, 0.0, 0.0
        yaw_rad = math.radians(yaw_deg)
        xm, ym = nom_x + dx, nom_y + dy
        dr = sample_cluttered_room_dr(
            int(seed), (xm, ym), scene_profile="cluttered_room_v1", arm_layout_preset="tabletop_parallel_v1"
        )
        placements = [
            {
                "slot_name": str(pl["slot_name"]),
                "pos_local_xyz_m": [float(v) for v in pl["pos_local_xyz_m"]],
                "quat_xyzw": [float(v) for v in pl["quat_xyzw"]],
                "active": bool(pl.get("active", True)),
                "color_rgb": [float(v) for v in pl["color_rgb"]] if pl.get("color_rgb") else None,
            }
            for pl in (dr.get("distractor_layout") or {}).get("placements", [])
        ]
        specs.append(
            {
                "seed": int(seed),
                "split_name": split_name,
                "randomized": randomized,
                "cube_pose_xyz_xyzw": [xm, ym, nom_z, 0.0, 0.0, math.sin(0.5 * yaw_rad), math.cos(0.5 * yaw_rad)],
                "distractor_placements": placements,
                "pose_meta": {"dx_m": round(dx, 5), "dy_m": round(dy, 5), "yaw_deg": round(yaw_deg, 3)},
            }
        )
    return specs


def _build_mixed_seed_specs(seeds: Sequence[int]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for seed in seeds:
        split_name, randomized = classify_eval_seed(int(seed))
        specs.extend(_build_seed_specs([int(seed)], split_name=split_name, randomized=randomized))
    return specs


def _make_so101_model(
    robot_usd_path: Path | None = None,
    dual_asset_contract: Mapping[str, Any] | None = None,
) -> tuple[Any, np.ndarray]:
    model, _ = make_calibrated_model(
        dual_asset_contract,
        resolve_robot_usd_path(robot_usd_path, must_exist=True),
    )
    right_base = model.base.copy()
    right_base[0, 3] = 0.25
    return model, right_base


class _FactoryAlignedOVPhysXEvalEnvV4_1:
    """Safety-integrated, factory-aligned ``OVPhysX + OVRTX`` env with explicit distractor closure."""

    def __init__(
        self,
        mode_cfg: V4RenderPhysicsConfig,
        *,
        device: str = "cuda:0",
        strict_900_steps: int = DEFAULT_STRICT_900_STEPS,
        strict_max_steps: int = DEFAULT_STRICT_MAX_STEPS,
        max_rw_steps: int = DEFAULT_MAX_RW_STEPS,
        robot_usd_path: Path | None = None,
        dual_asset_contract: Mapping[str, Any] | None = None,
    ) -> None:
        from isaaclab.app import launch_simulation
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        from bimanual_so101.core.contact_bindings import BINDINGS
        from bimanual_so101.core.realworld_eval import RealWorldTaskEvaluator
        from bimanual_so101.data.batched_factory import (
            CANONICAL_DISTRACTOR_SLOTS,
            _build_clutter_meta,
        )
        from bimanual_so101.sim.newton_runtime import build_m16_closed_loop_scene_cfg
        from bimanual_so101.sim.so101_articulation import SINGLE_ARM_JOINT_NAMES

        self.mode_cfg = mode_cfg
        self.num_envs = int(mode_cfg.num_envs)
        self.device = str(device)
        self.strict_900_steps = int(strict_900_steps)
        self.strict_max_steps = int(strict_max_steps)
        self.max_rw_steps = int(max_rw_steps)
        self._single_arm_names = tuple(SINGLE_ARM_JOINT_NAMES)
        self._robot_usd_path = resolve_robot_usd_path(robot_usd_path, must_exist=True)
        self._dual_assets = verify_asset_contract(dual_asset_contract, self._robot_usd_path)

        self._cfg = build_m16_closed_loop_scene_cfg(
            physics_backend="ov_physx",
            renderer_variant="ovrtx_pathtraced",
            motor_profile_name="ov_physx_fallback",
            num_envs=self.num_envs,
            enable_cameras=True,
            enable_contacts=True,
            environment_profile=ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
            robot_usd_path=self._robot_usd_path,
        )

        self._cfg.scene.env_spacing = float(mode_cfg.env_spacing_m)
        self._dist_closure_sensors = attach_distractor_closure_sensors(self._cfg.scene, BINDINGS)

        phys = self._cfg.sim.physics
        applied_flags: dict[str, Any] = {
            "env_spacing": float(self._cfg.scene.env_spacing),
            "render_mode": mode_cfg.render_mode,
            "deterministic_physx_override": bool(mode_cfg.deterministic_physx),
            "explicit_distractor_closure_sensors": len(self._dist_closure_sensors),
        }
        if mode_cfg.deterministic_physx:
            if hasattr(phys, "deterministic"):
                phys.deterministic = True
            if hasattr(phys, "enable_enhanced_determinism"):
                phys.enable_enhanced_determinism = True
        if hasattr(phys, "deterministic"):
            applied_flags["deterministic"] = bool(phys.deterministic)
        if hasattr(phys, "enable_enhanced_determinism"):
            applied_flags["enable_enhanced_determinism"] = bool(phys.enable_enhanced_determinism)
        applied_flags["max_envs_per_render_product_env"] = mode_cfg.max_envs_per_render_product_env
        self.applied_physics_flags = applied_flags

        self._apply_grav = bool(self._cfg.motor_profile.apply_live_gravity_comp)
        self._clutter_data, self._specs_by_slot = _build_clutter_meta()
        self._slot_names = [str(s) for s in CANONICAL_DISTRACTOR_SLOTS if s in self._specs_by_slot]
        self._model, self._right_base = _make_so101_model(self._robot_usd_path, self._dual_assets)
        self._rw_cls = RealWorldTaskEvaluator

        self._ctx = launch_simulation(
            self._cfg,
            {"headless": True, "visualizer": "none", "device": self.device, "enable_cameras": True},
        )
        self._ctx.__enter__()
        self.sim = SimulationContext(self._cfg.sim)
        self.scene = InteractiveScene(self._cfg.scene)
        self.sim.reset()
        self._left_arm = self.scene["left_arm"]
        self._right_arm = self.scene["right_arm"]
        self._left_names = list(self._left_arm.joint_names)
        self._right_names = list(self._right_arm.joint_names)
        self._left_grip_idx = self._left_arm.body_names.index("gripper")
        self._right_grip_idx = self._right_arm.body_names.index("gripper")

        self._home_12 = np.asarray(FOLDED_HOME_Q_6 + FOLDED_HOME_Q_6, dtype=np.float64)
        l_home, r_home = to_native_arm_targets(self._home_12, self._left_names, self._right_names)
        self._l_home_native = np.asarray(l_home, dtype=np.float64)
        self._r_home_native = np.asarray(r_home, dtype=np.float64)

        self._evaluators: list[Any] = []
        self._rw_evaluators: list[Any] = []
        self._trackers: list[DualEvalTracker] = []
        self._dist_monitors: list[Any] = []
        self._active_dist_slots: list[list[str]] = []
        self._wave_seeds: list[int | None] = [None] * self.num_envs
        self._prev_bilateral: list[tuple[bool, bool]] = [(False, False)] * self.num_envs
        self._prev_cube_z: list[float | None] = [None] * self.num_envs
        self._settle_proven_dist_errs: dict[int, tuple[str, dict[str, Any]]] = {}
        self._proven_distractor_proofs_by_seed: dict[int, dict[str, Any]] = {}
        self._frames_last: list[dict[str, Any]] = []
        self._control_tick = 0
        self._substep_counter = 0
        self.last_prestep_torque_max_nm: np.ndarray = np.zeros((self.num_envs,), dtype=np.float64)
        self.last_render_cycles_total = 0

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._ctx.__exit__(None, None, None)

    def get_proven_distractor_proof_for_seed(self, seed: int) -> dict[str, Any] | None:
        return self._proven_distractor_proofs_by_seed.get(int(seed))

    def _capture_rgb(self, env_idx: int) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for cam in M16_CAMERA_KEYS:
            raw = self.scene[cam].data.output["rgb"][env_idx, ..., :3]
            arr = _to_numpy(raw)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            out[cam] = np.ascontiguousarray(arr)
        return out

    def _render_and_update_cameras(self, *, cycles: int = 1) -> None:
        n_cycles = max(0, int(cycles))
        if n_cycles == 0:
            return
        dt_cam = float(M16_DECIMATION) / float(M16_PHYSICS_HZ)
        sensors = [self.scene[cam_name] for cam_name in M16_CAMERA_KEYS]
        use_batch = bool(
            self.mode_cfg.batch_camera_update
            and sensors
            and all(bool(getattr(s, "supports_batch_update", False)) for s in sensors)
        )
        if use_batch:
            from isaaclab.sensors import SensorBase

            for _ in range(n_cycles):
                self.sim.render()
                SensorBase.update_batch(sensors, float(dt_cam))
        else:
            for _ in range(n_cycles):
                self.sim.render()
                for cam_name in M16_CAMERA_KEYS:
                    self.scene[cam_name].update(dt=float(dt_cam), force_recompute=True)
        self.last_render_cycles_total += n_cycles

    def _read_q_qd_12(self, env_idx: int) -> tuple[np.ndarray, np.ndarray]:
        lq = _to_numpy(self._left_arm.data.joint_pos)[env_idx]
        rq = _to_numpy(self._right_arm.data.joint_pos)[env_idx]
        lqd = _to_numpy(self._left_arm.data.joint_vel)[env_idx]
        rqd = _to_numpy(self._right_arm.data.joint_vel)[env_idx]
        q_12 = np.array(
            [lq[self._left_names.index(n)] for n in self._single_arm_names]
            + [rq[self._right_names.index(n)] for n in self._single_arm_names],
            dtype=np.float32,
        )
        qd_12 = np.array(
            [lqd[self._left_names.index(n)] for n in self._single_arm_names]
            + [rqd[self._right_names.index(n)] for n in self._single_arm_names],
            dtype=np.float32,
        )
        return q_12, qd_12

    def _read_guard_state(self) -> dict[str, Any]:
        return {
            "l_q_cur": _to_numpy(self._left_arm.data.joint_pos).astype(np.float64),
            "r_q_cur": _to_numpy(self._right_arm.data.joint_pos).astype(np.float64),
            "l_qd_cur": _to_numpy(self._left_arm.data.joint_vel).astype(np.float64),
            "r_qd_cur": _to_numpy(self._right_arm.data.joint_vel).astype(np.float64),
            "l_grav": (
                _to_numpy(self._left_arm.data.gravity_compensation_forces).astype(np.float64)
                if self._apply_grav
                else None
            ),
            "r_grav": (
                _to_numpy(self._right_arm.data.gravity_compensation_forces).astype(np.float64)
                if self._apply_grav
                else None
            ),
            "l_computed": (
                _to_numpy(self._left_arm.data.computed_torque).astype(np.float64)
                if hasattr(self._left_arm.data, "computed_torque")
                else None
            ),
            "r_computed": (
                _to_numpy(self._right_arm.data.computed_torque).astype(np.float64)
                if hasattr(self._right_arm.data, "computed_torque")
                else None
            ),
            "l_applied": (
                _to_numpy(self._left_arm.data.applied_torque).astype(np.float64)
                if hasattr(self._left_arm.data, "applied_torque")
                else None
            ),
            "r_applied": (
                _to_numpy(self._right_arm.data.applied_torque).astype(np.float64)
                if hasattr(self._right_arm.data, "applied_torque")
                else None
            ),
        }

    def _write_targets(self, l_tgt: np.ndarray, r_tgt: np.ndarray, l_eff: np.ndarray, r_eff: np.ndarray) -> None:
        import torch

        self._left_arm.actuators.target_command.set_position_index(
            value=torch.as_tensor(l_tgt, dtype=torch.float32, device=self.scene.device)
        )
        self._right_arm.actuators.target_command.set_position_index(
            value=torch.as_tensor(r_tgt, dtype=torch.float32, device=self.scene.device)
        )
        if self._apply_grav:
            self._left_arm.actuators.target_command.set_effort_index(
                value=torch.as_tensor(l_eff, dtype=torch.float32, device=self.scene.device)
            )
            self._right_arm.actuators.target_command.set_effort_index(
                value=torch.as_tensor(r_eff, dtype=torch.float32, device=self.scene.device)
            )
        self.scene.write_data_to_sim()

    def _read_distractor_forces_for_slot(
        self, env_i: int, env_path: str, bindings: Sequence[Any]
    ) -> tuple[dict[str, dict[str, np.ndarray]], list[str]]:
        from bimanual_so101.sim import contact_bridge

        expected_map = {f"{env_path}/{partner}": partner for partner in DISTRACTOR_CLOSURE_PARTNERS}
        expected_set = set(expected_map)
        n_partners = len(DISTRACTOR_CLOSURE_PARTNERS)
        forces_by_source: dict[str, dict[str, np.ndarray]] = {}
        errors: list[str] = []

        for b in bindings:
            s_name = dist_closure_sensor_name(str(b.name))
            try:
                sensor = self.scene[s_name]
                cv = sensor.contact_view
                if cv is None:
                    errors.append(f"{s_name}:contact_view_none")
                    continue
                if hasattr(cv, "sensing_type"):
                    errors.append(f"{s_name}:unexpected_newton_contact_view")
                    continue
                if int(sensor.num_sensors) != 1:
                    errors.append(f"{s_name}:num_sensors_{sensor.num_sensors}")
                    continue
                sensor_paths = [str(p) for p in list(cv.sensor_paths)]
                expected_src = f"{env_path}/{b.source}"
                if env_i >= len(sensor_paths) or sensor_paths[env_i] != expected_src:
                    actual_src = sensor_paths[env_i] if env_i < len(sensor_paths) else "<oob>"
                    errors.append(f"{s_name}:source_mismatch:{actual_src}!={expected_src}")
                    continue
                raw_filters = list(cv.filter_paths)
                if raw_filters and isinstance(raw_filters[0], (list, tuple)):
                    actual_paths = [str(x) for x in list(raw_filters[env_i])]
                else:
                    actual_paths = [str(x) for x in raw_filters]
                if len(actual_paths) != n_partners or len(set(actual_paths)) != n_partners:
                    errors.append(f"{s_name}:filter_cardinality:{actual_paths}")
                    continue
                if set(actual_paths) != expected_set:
                    errors.append(f"{s_name}:filter_set_mismatch:{actual_paths}")
                    continue

                mat_all = np.asarray(
                    contact_bridge.native_numpy(sensor.data.normal_force_matrix_w),
                    dtype=np.float64,
                )
                if mat_all.ndim == 3 and mat_all.shape == (self.num_envs, n_partners, 3):
                    mat_all = mat_all[:, None, :, :]
                if mat_all.shape != (self.num_envs, 1, n_partners, 3) or not np.isfinite(mat_all).all():
                    errors.append(f"{s_name}:invalid_matrix_shape_or_nonfinite:{mat_all.shape}")
                    continue
                src_map: dict[str, np.ndarray] = {}
                for path, vec in zip(actual_paths, mat_all[env_i, 0], strict=True):
                    src_map[expected_map[path]] = vec.copy()
                forces_by_source[str(b.source)] = src_map
            except Exception as exc:
                errors.append(f"{s_name}:{type(exc).__name__}:{exc}")
        return forces_by_source, errors

    def _capture_closure_snapshot(self, env_i: int) -> dict[str, Any]:
        from bimanual_so101.core.contact_bindings import BINDINGS, ROBOT_PATHS
        from bimanual_so101.sim import contact_bridge

        origins_np = _to_numpy(self.scene.env_origins).astype(np.float64)
        origin = origins_np[env_i]
        env_paths = [str(p) for p in self.scene.env_prim_paths]
        env_path = env_paths[env_i]

        matrices: dict[str, Any] = {}
        net_forces: dict[str, Any] = {}
        snapshot_errors: list[str] = []
        for b in BINDINGS:
            try:
                sensor = self.scene[b.name]
                cv = sensor.contact_view
                if cv is None:
                    snapshot_errors.append(f"{b.name}:contact_view_none")
                    continue
                raw_filters = list(cv.filter_paths)
                if raw_filters and isinstance(raw_filters[0], (list, tuple)):
                    actual_paths = [str(x) for x in list(raw_filters[env_i])]
                else:
                    actual_paths = [str(x) for x in raw_filters]
                sd = sensor.data
                mat_all = np.asarray(contact_bridge.native_numpy(sd.normal_force_matrix_w), dtype=np.float64)
                net_all = np.asarray(contact_bridge.native_numpy(sd.net_normal_forces_w), dtype=np.float64)
                n_partners = len(b.partners)
                if mat_all.ndim == 3 and mat_all.shape == (self.num_envs, n_partners, 3):
                    mat_all = mat_all[:, None, :, :]
                if net_all.ndim == 2 and net_all.shape == (self.num_envs, 3):
                    net_all = net_all[:, None, :]
                matrices[b.name] = contact_bridge.reorder_matrix(b, mat_all[env_i : env_i + 1], actual_paths, env_path)
                if net_all.ndim == 3 and env_i < net_all.shape[0]:
                    net_forces[b.name] = net_all[env_i : env_i + 1]
                else:
                    snapshot_errors.append(f"{b.name}:invalid_net_shape:{net_all.shape}")
            except Exception as exc:
                snapshot_errors.append(f"{b.name}:{type(exc).__name__}:{exc}")

        dist_forces_by_source, dist_errs = self._read_distractor_forces_for_slot(env_i, env_path, BINDINGS)
        snapshot_errors.extend(dist_errs)

        cube_pose_7 = _read_object_pose_local_7(self.scene["cube"].data, env_i, origin)
        cube_vel_6 = _read_object_vel_local_6(self.scene["cube"].data, env_i)
        q_12, qd_12 = self._read_q_qd_12(env_i)
        dist_poses: dict[str, np.ndarray] = {}
        active_slots = list(self._active_dist_slots[env_i]) if env_i < len(self._active_dist_slots) else []
        dist_displacements: dict[str, dict[str, Any]] = {}
        mon = self._dist_monitors[env_i] if env_i < len(self._dist_monitors) else None
        for slot in self._slot_names:
            try:
                p7 = _read_object_pose_local_7(self.scene[slot].data, env_i, origin)
                dist_poses[slot] = p7
                if mon is not None and slot in active_slots:
                    chk = mon.check_pose(slot, p7[:3], p7[3:7], self._control_tick)
                    dist_displacements[slot] = {k: chk[k] for k in chk if isinstance(chk[k], (bool, int, float, str))}
            except Exception as exc:
                snapshot_errors.append(f"distractor:{slot}:{type(exc).__name__}:{exc}")

        closure = evaluate_multi_binding_distractor_closure(
            matrices=matrices,
            net_forces=net_forces,
            bindings=BINDINGS,
            robot_paths=ROBOT_PATHS,
            distractor_forces_by_source=dist_forces_by_source,
            snapshot_errors=snapshot_errors,
            cube_pose_local_7=cube_pose_7,
            cube_vel_local_6=cube_vel_6,
            q_12=q_12,
            qd_12=qd_12,
            distractor_poses_local_7=dist_poses,
        )
        closure["active_distractor_slots"] = active_slots
        closure["distractor_monitor_checks"] = dist_displacements
        return closure

    def _capture_raw_contact_evidence(self, env_i: int) -> dict[str, Any]:
        closure = self._capture_closure_snapshot(env_i)
        ev = dict(closure["raw_evidence"])
        ev["active_distractor_slots"] = closure["active_distractor_slots"]
        ev["distractor_monitor_checks"] = closure["distractor_monitor_checks"]
        ev["snapshot_errors"] = closure["snapshot_errors"]
        ev["multi_binding_closure"] = {k: v for k, v in closure.items() if k != "raw_evidence"}
        return ev

    def _build_env_frames(
        self,
        indices: Sequence[int],
        held_12_batch: np.ndarray,
        tick_idx: int | str,
    ) -> tuple[dict[int, Any], dict[int, tuple[str, Any]], dict[int, tuple[str, dict[str, Any]]]]:
        from bimanual_so101.sim.evaluator_bridge import make_frame

        if not indices:
            return {}, {}, {}

        origins_np = _to_numpy(self.scene.env_origins).astype(np.float64)
        lq = _to_numpy(self._left_arm.data.joint_pos).astype(np.float64)
        lqd = _to_numpy(self._left_arm.data.joint_vel).astype(np.float64)
        leff = _to_numpy(self._left_arm.data.applied_torque).astype(np.float64)
        lgrav = _to_numpy(self._left_arm.data.gravity_compensation_forces).astype(np.float64)
        rq = _to_numpy(self._right_arm.data.joint_pos).astype(np.float64)
        rqd = _to_numpy(self._right_arm.data.joint_vel).astype(np.float64)
        reff = _to_numpy(self._right_arm.data.applied_torque).astype(np.float64)
        rgrav = _to_numpy(self._right_arm.data.gravity_compensation_forces).astype(np.float64)
        cube_all = _read_cube_state_local_13_all(self.scene["cube"].data, origins_np)

        frames_out: dict[int, Any] = {}
        guard_errs: dict[int, tuple[str, Any]] = {}
        proven_dist_errs: dict[int, tuple[str, dict[str, Any]]] = {}
        t_s_val = float(tick_idx) / float(M16_PHYSICS_HZ) if isinstance(tick_idx, int) else float(self._substep_counter) / float(M16_PHYSICS_HZ)

        for ei in indices:
            try:
                contact_map = decode_contacts_with_raw_evidence(
                    self.scene,
                    [ei],
                    self.num_envs,
                    tick_idx,
                    seeds_by_slot=self._wave_seeds,
                    raw_snapshot_fn=None,
                )
            except ContactTelemetryInvalidError as exc:
                closure = self._capture_closure_snapshot(ei)
                if closure["all_proven_distractor_contact"] and closure["failure_label"] is not None:
                    d_label = str(closure["failure_label"])
                    proof = dict(closure)
                    proof["substep"] = tick_idx
                    proof["decoder_error"] = exc.error
                    proven_dist_errs[ei] = (d_label, proof)
                    seed_val = self._wave_seeds[ei] if ei < len(self._wave_seeds) else None
                    if seed_val is not None:
                        self._proven_distractor_proofs_by_seed[int(seed_val)] = proof
                    continue
                raw_ev = dict(closure["raw_evidence"])
                raw_ev["decoder_error"] = exc.error
                raw_ev["active_distractor_slots"] = closure["active_distractor_slots"]
                raw_ev["distractor_monitor_checks"] = closure["distractor_monitor_checks"]
                raw_ev["snapshot_errors"] = closure["snapshot_errors"]
                raw_ev["multi_binding_closure"] = {k: v for k, v in closure.items() if k != "raw_evidence"}
                raise ContactTelemetryInvalidError(
                    env_idx=ei,
                    substep=tick_idx,
                    error=exc.error,
                    seed=exc.seed,
                    raw_evidence=raw_ev,
                ) from exc

            pads, env_load, contacts, residuals = contact_map[ei]
            cube_z = float(cube_all[ei, 2])
            try:
                c_audit = check_contact_closure_and_retention_guard(
                    pads,
                    env_load,
                    residuals,
                    prev_bilateral=self._prev_bilateral[ei],
                    cube_z_m=cube_z,
                    prev_cube_z_m=self._prev_cube_z[ei],
                    substep_label=tick_idx,
                )
                self._prev_bilateral[ei] = (bool(c_audit["left_bilateral"]), bool(c_audit["right_bilateral"]))
                self._prev_cube_z[ei] = cube_z
            except GuardViolation as exc:
                guard_errs[ei] = (exc.failure_key, exc.detail)
                continue

            ln_tgt, rn_tgt = to_native_arm_targets(held_12_batch[ei], self._left_names, self._right_names)
            q_c = from_native_arm_state(lq[ei], rq[ei], self._left_names, self._right_names)
            t_c = from_native_arm_state(ln_tgt, rn_tgt, self._left_names, self._right_names)
            tcp = np.stack((self._model.tcp_pose(q_c[:6]), self._model.tcp_pose(q_c[6:], self._right_base)), axis=0)
            des = np.stack((self._model.tcp_pose(t_c[:6]), self._model.tcp_pose(t_c[6:], self._right_base)), axis=0)
            wrist = np.stack(
                (self._model.fk(q_c[:6])["wrist"][:3, 3], self._model.fk(q_c[6:], self._right_base)["wrist"][:3, 3]),
                axis=0,
            )
            frames_out[ei] = make_frame(
                t_s=t_s_val,
                cube_xyzw_state=cube_all[ei],
                left_names=self._left_names,
                right_names=self._right_names,
                left={"q": lq[ei], "qd": lqd[ei], "target": ln_tgt, "effort": leff[ei], "gravity": lgrav[ei]},
                right={"q": rq[ei], "qd": rqd[ei], "target": rn_tgt, "effort": reff[ei], "gravity": rgrav[ei]},
                tcp=tcp,
                desired_tcp=des,
                wrist=wrist,
                pads=pads,
                environment=env_load,
                contacts=contacts,
            )
        return frames_out, guard_errs, proven_dist_errs

    def _compute_camera_clips(self) -> list[bool]:
        origins_np = _to_numpy(self.scene.env_origins).astype(np.float64)
        l_pose_src = getattr(self._left_arm.data, "body_link_pose_w", None)
        if l_pose_src is None:
            l_pose_src = self._left_arm.data.body_pose_w
        r_pose_src = getattr(self._right_arm.data, "body_link_pose_w", None)
        if r_pose_src is None:
            r_pose_src = self._right_arm.data.body_pose_w
        l_grip = _to_numpy(l_pose_src)[:, self._left_grip_idx, :7].astype(np.float64)
        r_grip = _to_numpy(r_pose_src)[:, self._right_grip_idx, :7].astype(np.float64)
        l_clr = wrist_cam_clearance_local(l_grip, origins_np, table_z_m=0.0)
        r_clr = wrist_cam_clearance_local(r_grip, origins_np, table_z_m=0.0)
        min_clr = np.minimum(l_clr, r_clr)
        return [bool(float(min_clr[i]) < STRICT_WRIST_CAM_CLEARANCE_M) for i in range(self.num_envs)]

    def _check_distractor_slot(self, env_idx: int, origins_np: np.ndarray, tick_idx: int) -> str | None:
        if env_idx >= len(self._dist_monitors):
            return None
        mon = self._dist_monitors[env_idx]
        slots = self._active_dist_slots[env_idx]
        if mon is None or not slots:
            return None
        origin = origins_np[env_idx]
        for slot in slots:
            pose7 = _read_object_pose_local_7(self.scene[slot].data, env_idx, origin)
            res = mon.check_pose(slot, pose7[:3], pose7[3:7], tick_idx)
            if res.get("displaced") or res.get("knocked_over"):
                return f"distractor_contact:{slot}"
        return None

    def reset_wave(self, wave_specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        import torch

        from bimanual_so101.core.cluttered_room_dr import DistractorSafetyMonitor
        from bimanual_so101.core.home_poses import HomePoseTaskEvaluator
        from bimanual_so101.data.batched_factory import _resolve_distractor_pose_local

        wave_n = len(wave_specs)
        if not (1 <= wave_n <= self.num_envs):
            raise ValueError(f"wave_specs length {wave_n} out of range [1, {self.num_envs}]")

        origins_t = self.scene.env_origins.to(device=self.scene.device, dtype=torch.float32)
        origins_np = _to_numpy(origins_t).astype(np.float64)

        l_qt = torch.as_tensor(self._l_home_native, dtype=torch.float32, device=self.scene.device).unsqueeze(0).expand(self.num_envs, -1).clone()
        r_qt = torch.as_tensor(self._r_home_native, dtype=torch.float32, device=self.scene.device).unsqueeze(0).expand(self.num_envs, -1).clone()
        z6 = torch.zeros_like(l_qt)
        self._left_arm.write_joint_state_to_sim(l_qt, z6)
        self._right_arm.write_joint_state_to_sim(r_qt, z6)
        self._left_arm.actuators.target_command.set_position_index(value=l_qt)
        self._right_arm.actuators.target_command.set_position_index(value=r_qt)

        default_cube = np.array([-0.34, -0.04, 0.025, *QUAT_IDENTITY_XYZW], dtype=np.float32)
        cube_pose = np.zeros((self.num_envs, 7), dtype=np.float32)
        for i in range(self.num_envs):
            cube_pose[i] = np.asarray(wave_specs[i].get("cube_pose_xyz_xyzw", default_cube), dtype=np.float32) if i < wave_n else default_cube
        cp_t = torch.as_tensor(cube_pose, dtype=torch.float32, device=self.scene.device)
        cp_t[:, :3] += origins_t
        self.scene["cube"].write_root_link_pose_to_sim(cp_t)
        self.scene["cube"].write_root_com_velocity_to_sim(torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.scene.device))

        zeros_v6 = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.scene.device)
        for slot in self._slot_names:
            d_poses = np.zeros((self.num_envs, 7), dtype=np.float32)
            for i in range(self.num_envs):
                pls = (wave_specs[i].get("distractor_placements") or []) if i < wave_n else []
                pls_map = {str(pl.get("slot_name", "")): pl for pl in pls}
                pos, quat = _resolve_distractor_pose_local(slot, pls_map, self._clutter_data, self._specs_by_slot)
                d_poses[i, :3] = pos
                d_poses[i, 3:7] = quat
            dp_t = torch.as_tensor(d_poses, dtype=torch.float32, device=self.scene.device)
            dp_t[:, :3] += origins_t
            obj = self.scene[slot]
            obj.write_root_link_pose_to_sim(dp_t)
            obj.write_root_com_velocity_to_sim(zeros_v6.clone())

        self.scene.write_data_to_sim()
        self.sim.forward()

        self._prev_bilateral = [(False, False)] * self.num_envs
        self._prev_cube_z = [None] * self.num_envs
        self._settle_proven_dist_errs = {}
        self._proven_distractor_proofs_by_seed = {}
        self._control_tick = 0
        self._substep_counter = 0
        self.last_prestep_torque_max_nm = np.zeros((self.num_envs,), dtype=np.float64)
        self._wave_seeds = [int(wave_specs[i]["seed"]) if i < wave_n and "seed" in wave_specs[i] else None for i in range(self.num_envs)]

        dt_sim = 1.0 / float(M16_PHYSICS_HZ)
        home_batch = np.tile(self._home_12[None, :], (self.num_envs, 1))

        def _step_settle_sim() -> None:
            self.sim.step(render=False)
            self.scene.update(dt=dt_sim)
            self._substep_counter += 1

        def _check_settle_contacts(indices: Sequence[int], settle_i: int) -> tuple[dict[int, Any], dict[int, tuple[str, Any]]]:
            frames, g_errs, d_errs = self._build_env_frames(indices, home_batch, f"settle_{settle_i}")
            merged = dict(g_errs)
            for idx, (d_label, d_proof) in d_errs.items():
                self._settle_proven_dist_errs[idx] = (d_label, d_proof)
                merged[idx] = (_SETTLE_PROVEN_DIST_SENTINEL, {"label": d_label})
            return frames, merged

        settle_res = run_checked_reset_settle_substeps(
            num_envs=self.num_envs,
            settle_ticks=int(self.mode_cfg.settle_ticks),
            l_home_native=self._l_home_native,
            r_home_native=self._r_home_native,
            read_state_fn=self._read_guard_state,
            write_targets_fn=self._write_targets,
            step_sim_fn=_step_settle_sim,
            check_contacts_fn=_check_settle_contacts,
            limit_nm=STRICT_EFFORT_LIMIT_NM,
            kp=EXPECTED_KP,
            kd=EXPECTED_KD,
        )

        if self.mode_cfg.reset_cameras_per_wave:
            for cam in M16_CAMERA_KEYS:
                sensor = self.scene[cam]
                if hasattr(sensor, "reset"):
                    sensor.reset()

        self._substep_counter = 0
        self._prev_bilateral = [(False, False)] * self.num_envs
        self._prev_cube_z = [None] * self.num_envs

        self._render_and_update_cameras(cycles=1 + int(self.mode_cfg.render_warmup_frames))
        self.scene.update(dt=0.0)

        clean_init_indices = [
            i for i in range(wave_n) if i not in settle_res["init_guard_errs"] and i not in self._settle_proven_dist_errs
        ]
        init_frames, post_guard_errs, post_dist_errs = self._build_env_frames(clean_init_indices, home_batch, 0)
        merged_init_errs: dict[int, tuple[str, Any]] = {}
        merged_init_dist_errs: dict[int, tuple[str, dict[str, Any]]] = {}
        for i in range(wave_n):
            if i in self._settle_proven_dist_errs:
                merged_init_dist_errs[i] = self._settle_proven_dist_errs[i]
            elif i in post_dist_errs:
                merged_init_dist_errs[i] = post_dist_errs[i]
            elif i in settle_res["init_guard_errs"]:
                g_key, g_det = settle_res["init_guard_errs"][i]
                if g_key != _SETTLE_PROVEN_DIST_SENTINEL:
                    merged_init_errs[i] = (g_key, g_det)
            elif i in post_guard_errs:
                merged_init_errs[i] = post_guard_errs[i]

        self._evaluators = []
        self._rw_evaluators = []
        self._trackers = []
        self._dist_monitors = []
        self._active_dist_slots = []
        obs_list: list[dict[str, Any]] = []
        for i in range(wave_n):
            sp = wave_specs[i]
            cp = sp.get("cube_pose_xyz_xyzw", default_cube)
            exp_wxyz = tuple(float(v) for v in xyzw_to_wxyz((float(cp[3]), float(cp[4]), float(cp[5]), float(cp[6]))))
            ev = HomePoseTaskEvaluator(self._model.limits, self._model.adjacent, home_pose_preset="folded_home_v1")
            rw = self._rw_cls(self._model.limits, self._model.adjacent, home_pose_preset="folded_home_v1")
            tracker = DualEvalTracker(
                strict_900_steps=self.strict_900_steps,
                strict_max_steps=self.strict_max_steps,
                max_rw_steps=self.max_rw_steps,
            )

            init_g_fail: str | None = None
            init_g_det: Any = None
            init_d_fail: str | None = None
            if i in merged_init_dist_errs:
                init_d_fail, _proof = merged_init_dist_errs[i]
                tracker.record_substep(ev, rw, control_tick=0, frame=None, distractor_contact=init_d_fail)
            elif i in merged_init_errs:
                init_g_fail, init_g_det = merged_init_errs[i]
                tracker.record_substep(
                    ev, rw, control_tick=0, frame=None, guard_failure=init_g_fail, guard_detail=init_g_det
                )
            else:
                fr = init_frames.get(i)
                if fr is None:
                    raise ContactTelemetryInvalidError(
                        env_idx=i,
                        substep=0,
                        error="missing initial contact frame during reset_wave",
                        seed=self._wave_seeds[i],
                        raw_evidence=self._capture_raw_contact_evidence(i),
                    )
                ev.reset(fr, (float(cp[0]), float(cp[1])), expected_quaternion=exp_wxyz)
                rw.reset(fr, (float(cp[0]), float(cp[1])), expected_quaternion=exp_wxyz)

            mon = DistractorSafetyMonitor()
            active_slots = [
                str(pl["slot_name"])
                for pl in (sp.get("distractor_placements") or [])
                if bool(pl.get("active", True)) and str(pl["slot_name"]) in self._slot_names
            ]
            for slot in active_slots:
                pose7 = _read_object_pose_local_7(self.scene[slot].data, i, origins_np[i])
                mon.snapshot_pose_dict(slot, pose7[:3], pose7[3:7])

            self._evaluators.append(ev)
            self._rw_evaluators.append(rw)
            self._trackers.append(tracker)
            self._dist_monitors.append(mon)
            self._active_dist_slots.append(active_slots)

            q_12, qd_12 = self._read_q_qd_12(i)
            ob: dict[str, Any] = {
                "q_12": q_12,
                "qd_12": qd_12,
                "images": self._capture_rgb(i),
                "evaluator": ev,
                "relaxed_evaluator": rw,
                "tracker": tracker,
            }
            if init_g_fail is not None:
                ob["init_guard_failure"] = init_g_fail
                ob["init_guard_detail"] = init_g_det
            if init_d_fail is not None:
                ob["init_distractor_contact"] = init_d_fail
            obs_list.append(ob)
        self._frames_last = list(obs_list)
        return obs_list

    def step_control_tick(
        self,
        cmds_12_by_slot: np.ndarray,
        active_mask: Sequence[bool],
        *,
        need_cam_mask: Sequence[bool] | None = None,
        flush_renders: int = 0,
    ) -> list[dict[str, Any]]:
        l_targets_f64 = np.zeros((self.num_envs, 6), dtype=np.float64)
        r_targets_f64 = np.zeros((self.num_envs, 6), dtype=np.float64)
        for i in range(self.num_envs):
            ln, rn = to_native_arm_targets(cmds_12_by_slot[i], self._left_names, self._right_names)
            l_targets_f64[i] = np.asarray(ln, dtype=np.float64)
            r_targets_f64[i] = np.asarray(rn, dtype=np.float64)

        dt_sim = 1.0 / float(M16_PHYSICS_HZ)
        origins_np = _to_numpy(self.scene.env_origins).astype(np.float64)
        cur_tick = self._control_tick
        tick_tau_max = np.zeros((self.num_envs,), dtype=np.float64)
        n_real = len(self._trackers)

        for _ in range(M16_DECIMATION):
            sub_active = [
                i
                for i in range(n_real)
                if active_mask[i]
                and not self._trackers[i].lane_done
                and getattr(self._rw_evaluators[i], "failure", None) is None
            ]
            if not sub_active:
                break

            st = self._read_guard_state()
            pre = resolve_safe_step_targets_and_prestep_guards(
                l_targets_f64=l_targets_f64,
                r_targets_f64=r_targets_f64,
                l_q_cur=st["l_q_cur"],
                r_q_cur=st["r_q_cur"],
                l_qd_cur=st["l_qd_cur"],
                r_qd_cur=st["r_qd_cur"],
                l_grav=st["l_grav"],
                r_grav=st["r_grav"],
                sub_active=sub_active,
                substep_label=self._substep_counter,
                active_mask=active_mask,
                l_home_native=self._l_home_native,
                r_home_native=self._r_home_native,
                limit_nm=STRICT_EFFORT_LIMIT_NM,
                kp=EXPECTED_KP,
                kd=EXPECTED_KD,
            )
            tick_tau_max = np.maximum(tick_tau_max, pre["tau_max_by_slot"])
            for i, (g_key, g_det) in pre["prestep_guard_failed"].items():
                if i < n_real:
                    self._trackers[i].record_substep(
                        self._evaluators[i], self._rw_evaluators[i], control_tick=cur_tick, frame=None, guard_failure=g_key, guard_detail=g_det
                    )
            if not pre["should_step_sim"]:
                break

            self._write_targets(pre["safe_l_targets"], pre["safe_r_targets"], pre["safe_l_efforts"], pre["safe_r_efforts"])

            post_w = self._read_guard_state()
            ca = revert_computed_vs_applied_failures(
                safe_l_targets=pre["safe_l_targets"],
                safe_r_targets=pre["safe_r_targets"],
                safe_l_efforts=pre["safe_l_efforts"],
                safe_r_efforts=pre["safe_r_efforts"],
                l_q_cur=post_w["l_q_cur"],
                r_q_cur=post_w["r_q_cur"],
                l_computed=post_w["l_computed"],
                r_computed=post_w["r_computed"],
                l_applied=post_w["l_applied"],
                r_applied=post_w["r_applied"],
                remaining_active=pre["remaining_active"],
                substep_label=self._substep_counter,
                limit_nm=STRICT_EFFORT_LIMIT_NM,
            )
            for i, (g_key, g_det) in ca["ca_guard_failed"].items():
                if i < n_real:
                    self._trackers[i].record_substep(
                        self._evaluators[i], self._rw_evaluators[i], control_tick=cur_tick, frame=None, guard_failure=g_key, guard_detail=g_det
                    )
            if ca["needs_rewrite"]:
                self._write_targets(ca["safe_l_targets"], ca["safe_r_targets"], ca["safe_l_efforts"], ca["safe_r_efforts"])
            if not ca["should_step_sim"]:
                break

            self.sim.step(render=False)
            self.scene.update(dt=dt_sim)
            self._substep_counter += 1

            still_active = [
                i
                for i in ca["remaining_active"]
                if i < n_real
                and not self._trackers[i].lane_done
                and getattr(self._rw_evaluators[i], "failure", None) is None
            ]
            if not still_active:
                continue

            frames_b, contact_guard_errs, contact_dist_errs = self._build_env_frames(
                still_active, cmds_12_by_slot, self._substep_counter
            )
            cam_clips = self._compute_camera_clips()
            for i in still_active:
                if i in contact_guard_errs:
                    g_key, g_det = contact_guard_errs[i]
                    self._trackers[i].record_substep(
                        self._evaluators[i], self._rw_evaluators[i], control_tick=cur_tick, frame=None, guard_failure=g_key, guard_detail=g_det
                    )
                    continue
                if i in contact_dist_errs:
                    d_label, _d_proof = contact_dist_errs[i]
                    self._trackers[i].record_substep(
                        self._evaluators[i], self._rw_evaluators[i], control_tick=cur_tick, frame=None, distractor_contact=d_label
                    )
                    continue
                dist_err = self._check_distractor_slot(i, origins_np, cur_tick)
                self._trackers[i].record_substep(
                    self._evaluators[i],
                    self._rw_evaluators[i],
                    control_tick=cur_tick,
                    frame=frames_b[i],
                    camera_clip=cam_clips[i],
                    distractor_contact=dist_err,
                )

        self.last_prestep_torque_max_nm = tick_tau_max
        self._control_tick += 1

        any_live = any(active_mask[i] and not self._trackers[i].lane_done for i in range(n_real))
        if any_live and (need_cam_mask is None or any(need_cam_mask)):
            self._render_and_update_cameras(cycles=1 + max(0, int(flush_renders)))

        out: list[dict[str, Any]] = []
        for i in range(n_real):
            if active_mask[i]:
                q_12, qd_12 = self._read_q_qd_12(i)
                imgs = self._capture_rgb(i) if (any_live and (need_cam_mask is None or need_cam_mask[i])) else {}
                out.append({"q_12": q_12, "qd_12": qd_12, "images": imgs, "substep_tracker_updated": True})
            else:
                out.append(self._frames_last[i])
        self._frames_last = out
        return out


def _resolve_benchmark_split_status(
    *,
    policy_type: str,
    seeds: Sequence[int] | None,
    allow_unselected_diagnostic: bool,
) -> str:
    if seeds:
        return "diagnostic_custom_or_dev"
    if policy_type == "act" and allow_unselected_diagnostic:
        return "diagnostic_unselected_locked40"
    return "official_locked40"


@contextlib.contextmanager
def cosmos_external_group_server(cmd, *, host, port, ready_timeout_s, expected_policy_type):
    """Owned server deliberately shares evaluator child's PGID for outer cleanup."""
    import subprocess
    proc = subprocess.Popen(cmd) if os.name == "nt" else subprocess.Popen(cmd, start_new_session=False)
    try:
        if os.name != "nt" and os.getpgid(proc.pid) != os.getpgrp():
            raise RuntimeError("Policy server escaped evaluator-owned PGID")
        info=verify_policywire_endpoint(host,int(port),timeout_s=ready_timeout_s,expected_policy_type=expected_policy_type)
        yield proc,info
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait(timeout=5)
        if proc.poll() is None:
            raise RuntimeError("Owned policy server not reaped")

def require_cosmos_external_owner(lock_path, *, ppid_snapshot_fn=None):
    from bimanual_so101.core.file_lock import is_file_locked

    owner_pid = int(os.environ.get("COSMOS_DEV4_OWNER_PID", "-1"))
    if os.name == "nt":
        # On Windows, uv venvlauncher.exe can interpose a shim between owner and child.
        valid_owners = {os.getppid()}
        try:
            from bimanual_so101.sim.gpu_guard import _snapshot_windows_ppid_map

            snap = _snapshot_windows_ppid_map() if ppid_snapshot_fn is None else ppid_snapshot_fn()
            cur = os.getppid()
            for _ in range(3):
                if cur in valid_owners and cur in snap:
                    nxt = int(snap[cur])
                    if nxt > 0 and nxt != cur:
                        valid_owners.add(nxt)
                        cur = nxt
        except Exception:
            pass
        if owner_pid not in valid_owners:
            raise RuntimeError("Expected direct externally owned evaluator process group")
    elif owner_pid != os.getppid() or os.getpgrp() != os.getpid():
        raise RuntimeError("Expected direct externally owned evaluator process group")
    if not is_file_locked(lock_path):
        raise RuntimeError("External exclusive GPU lock is not held")


def run_closed_loop_eval_v4_1(
    *,
    policy_type: str,
    policy_path: Path,
    seeds: Sequence[int] | None = None,
    subfolder: str | None = None,
    host: str = "127.0.0.1",
    port: int = 5557,
    render_mode: str = "factory_exact",
    num_envs: int = 16,
    n_obs_steps: int | None = None,
    execution_horizon: int = 8,
    strict_900_steps: int = DEFAULT_STRICT_900_STEPS,
    strict_max_steps: int = DEFAULT_STRICT_MAX_STEPS,
    max_rw_steps: int = DEFAULT_MAX_RW_STEPS,
    flow_seed: int = 0,
    flow_replicate: int = 0,
    dtype: str = "bfloat16",
    max_total_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
    max_wall_s: float | None = None,
    out_dir: Path = Path("outputs/eval_run"),
    robot_usd_path: Path | None = None,
    dual_asset_contract: Mapping[str, Any] | None = None,
    lerobot_python: str | Path | None = None,
    lock_path: str = DEFAULT_GPU_LOCK_PATH,
    device: str = "cuda:0",
    execute: bool = False,
    explicit_go: bool = False,
    act_selection_path: Path | None = None,
    act_evidence_root: Path | None = None,
    act_selection_sha256: str | None = None,
    allow_unselected_diagnostic: bool = False,
    cosmos_hub_cache: Path | None = None,
    cosmos_dataset: Path | None = None,
    cosmos_qualification: Path | None = None,
    cosmos_qualification_sha: str | None = None,
    cosmos_external_owner: bool = False,
) -> dict[str, Any]:
    """Run guarded v4.1 factory-exact closed-loop evaluation via PolicyWire v1."""
    selection_binding = None
    cosmos_binding = None
    task_prompt = DEFAULT_TASK_PROMPT
    if cosmos_external_owner and policy_type!="cosmos3_edge":raise ValueError("External finalization only for portable Cosmos")
    if policy_type == "cosmos3_edge":
        from bimanual_so101.policies import cosmos_recipe
        import subprocess, os
        from bimanual_so101.core.paths import REPO_ROOT,resolve_lerobot_python
        if not (execute and explicit_go and cosmos_hub_cache and cosmos_dataset and cosmos_qualification and cosmos_qualification_sha and lerobot_python):
            raise ValueError("Cosmos requires actual independently reviewed native no-motion qualification and explicit local policy interpreter")
        if not (list(seeds or [])==cosmos_recipe.recipe()["dev4_seeds"] and render_mode=="factory_exact" and num_envs==16 and n_obs_steps==1 and execution_horizon==8 and dtype=="bfloat16" and flow_seed==0 and flow_replicate==0 and strict_900_steps==900 and strict_max_steps==1050 and max_rw_steps==1650 and max_wall_s is not None and 0<max_wall_s<=900 and max_total_vram_mib==28672 and host=="127.0.0.1" and device=="cuda:0"):
            raise ValueError("Standalone Cosmos admits only the fixed N16 development-four evaluation after no-motion")
        bundle=Path(policy_path)/subfolder if subfolder else Path(policy_path)
        cmd=[resolve_lerobot_python(lerobot_python),str(REPO_ROOT/"scripts/qualify_cosmos_portable.py"),"--bundle",str(bundle.resolve()),"--dataset",str(cosmos_dataset.resolve()),"--hub-cache",str(cosmos_hub_cache.resolve()),"--out",str(Path(out_dir).resolve()),"--mode","verify","--approval",str(cosmos_qualification.resolve()),"--approval-sha",cosmos_qualification_sha]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(REPO_ROOT/"src"),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        proof=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=240,check=True)
        cosmos_binding=json.loads(proof.stdout)
        task_prompt=cosmos_recipe.recipe()["prompt"]
    elif any(x is not None for x in (cosmos_hub_cache,cosmos_dataset,cosmos_qualification,cosmos_qualification_sha)):
        raise ValueError("Cosmos-only eval qualification arguments")
    if policy_type == "act" and not seeds:
        if allow_unselected_diagnostic:
            if act_selection_path or act_evidence_root or act_selection_sha256:
                raise ValueError("Cannot combine allow_unselected_diagnostic with act_selection_* arguments")
            selection_binding = {
                "official_act_selection_verified": False,
                "selection_status": "unselected_diagnostic_only",
                "diagnostic_only": True,
            }
        else:
            if not (act_selection_path and act_evidence_root and act_selection_sha256):
                raise ValueError("Official ACT locked40 requires selection path, evidence root and exact SHA (or allow_unselected_diagnostic=True)")
            if not (render_mode == "factory_exact" and int(num_envs) == 16 and n_obs_steps in (None, 1)
                    and int(execution_horizon) == 8 and dtype == "float32" and subfolder is None
                    and flow_seed == 0 and flow_replicate == 0 and strict_900_steps == 900
                    and strict_max_steps == 1050 and max_rw_steps == 1650):
                raise ValueError("Official ACT locked40 requires frozen factory_exact N16 H8 FP32 contract")
            sel_schema = json.loads(Path(act_selection_path).read_text(encoding="utf-8")).get("schema")
            if sel_schema == "act_multistage_locked40_selection_v1":
                from bimanual_so101.policies.act_milestone import validate_act_locked40_binding

                selection_binding = validate_act_locked40_binding(
                    act_selection_path,
                    evidence_root=act_evidence_root,
                    policy_path=policy_path,
                    expected_selection_sha=act_selection_sha256,
                )
            elif sel_schema == "act_adaptive_v2_locked40_selection_v1":
                from bimanual_so101.policies.act_adaptive import validate_act_adaptive_locked40_binding

                selection_binding = validate_act_adaptive_locked40_binding(
                    act_selection_path,
                    evidence_root=act_evidence_root,
                    policy_path=policy_path,
                    expected_selection_sha=act_selection_sha256,
                )
            else:
                raise ValueError(f"Unsupported ACT selection schema: {sel_schema!r}")
    elif act_selection_path or act_evidence_root or act_selection_sha256:
        raise ValueError("ACT selection binding only applies to official ACT locked40")
    if cosmos_external_owner:
        require_cosmos_external_owner(lock_path)
    enforce_live_gpu_guards(
        execute=bool(execute),
        explicit_go=bool(explicit_go),
        device=device,
        lock_path=lock_path,
        require_offline=True,
    )
    usd_path = resolve_robot_usd_path(robot_usd_path, must_exist=True)
    dual_assets = verify_asset_contract(dual_asset_contract, usd_path)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_cfg = resolve_v4_mode_config(render_mode, num_envs=int(num_envs))
    eff_n_obs = int(n_obs_steps) if n_obs_steps is not None else (2 if policy_type == "diffusion" else 1)

    server_cmd = build_policy_server_command(
        policy_type=policy_type,
        policy_path=policy_path,
        subfolder=subfolder,
        host=host,
        port=int(port),
        device=device,
        dtype=dtype,
        execution_horizon=int(execution_horizon),
        flow_seed=int(flow_seed),
        lerobot_python=lerobot_python,
        **({"cosmos_hub_cache":cosmos_hub_cache,"cosmos_manifest_sha":cosmos_binding["ema_manifest_sha256"]} if cosmos_binding else {}),
    )

    vram_guard = TotalVramGuard(max_total_vram_mib=float(max_total_vram_mib), poll_interval_s=1.0)
    completed_records: list[dict[str, Any]] = []
    aborted_wave_seeds: list[int] = []
    specs = (
        (_build_seed_specs(list(seeds[:2]),split_name="val_nominal_20",randomized=False)+_build_seed_specs(list(seeds[2:]),split_name="val_random_20",randomized=True) if cosmos_binding else _build_mixed_seed_specs(seeds))
        if seeds
        else (
            _build_seed_specs(list(range(5000, 5020)), split_name="val_nominal_20", randomized=False)
            + _build_seed_specs(list(range(5100, 5120)), split_name="val_random_20", randomized=True)
        )
    )
    total_planned = len(specs)
    t0 = time.perf_counter()
    post_idle_verified = False
    after_vram_mib: float | None = None
    after_host_ram_gib: float | None = None
    post_idle_error: str | None = None
    run_res: dict[str, Any] | None = None

    try:
        # External owner retains the same exclusive lock through process exit.
        ownership=contextlib.nullcontext() if cosmos_external_owner else acquire_gpu_lock(lock_path,timeout_s=120.0)
        with ownership:
            idle_vram = query_total_gpu_vram_mib_strict()
            idle_ram = read_host_available_ram_gib()
            if idle_vram >= DEFAULT_MAX_IDLE_VRAM_MIB:
                raise RuntimeError(
                    f"GPU not idle at eval admission: {idle_vram:.1f} MiB >= {DEFAULT_MAX_IDLE_VRAM_MIB:.1f} MiB"
                )
            if idle_ram < DEFAULT_MIN_ADMISSION_RAM_GIB:
                raise RuntimeError(
                    f"Host RAM below eval admission floor: {idle_ram:.2f} GiB < {DEFAULT_MIN_ADMISSION_RAM_GIB:.2f} GiB"
                )
            assert_tcp_port_free(host, int(port))
            try:
                with (
                    vram_guard,
                    (cosmos_external_group_server if cosmos_external_owner else managed_policy_server)(
                        server_cmd,
                        host=host,
                        port=int(port),
                        expected_policy_type=policy_type,
                        ready_timeout_s=120.0,
                    ),
                ):
                    vram_guard.check_now("post_server_ready")
                    verify_policywire_endpoint(host, int(port), expected_policy_type=policy_type, timeout_s=10.0)
                    with PolicyWireClient(host=host, port=int(port), timeout_s=60.0) as client:
                        raw_hello = fetch_raw_hello_metadata(client, client.hello())
                        if cosmos_binding is not None:
                            from bimanual_so101.policies.cosmos_portable import verified_wire_hello
                            raw_hello=verified_wire_hello(client,cosmos_binding["ema_manifest_sha256"])
                        env = _FactoryAlignedOVPhysXEvalEnvV4_1(
                            mode_cfg,
                            device=device,
                            strict_900_steps=int(strict_900_steps),
                            strict_max_steps=int(strict_max_steps),
                            max_rw_steps=int(max_rw_steps),
                            robot_usd_path=usd_path,
                            dual_asset_contract=dual_assets,
                        )
                        try:
                            vram_guard.check_now("post_env_init")
                            run_res = _run_waves_incremental_v4_1(
                                env,
                                client,
                                specs,
                                out_dir=out_dir,
                                mode_cfg=mode_cfg,
                                total_planned=total_planned,
                                prior_completed=completed_records,
                                aborted_wave_out=aborted_wave_seeds,
                                n_obs_steps=eff_n_obs,
                                execution_horizon=int(execution_horizon),
                                strict_900_steps=int(strict_900_steps),
                                strict_max_steps=int(strict_max_steps),
                                max_rw_steps=int(max_rw_steps),
                                flow_seed=int(flow_seed),
                                flow_replicate=int(flow_replicate),
                                hello_info=raw_hello,
                                task_prompt=task_prompt,
                                vram_guard=vram_guard,
                                wall_t0=t0,
                                max_wall_s=max_wall_s,
                                on_wave_progress=lambda m: print(f"[v4_1 {mode_cfg.render_mode}] {m}", flush=True),
                            )
                        finally:
                            env.close()
            finally:
                # The external owner verifies actual release AFTER this native
                # renderer process exits, without relaxing the idle threshold.
                if not cosmos_external_owner:
                    try:
                        after_vram_mib, after_host_ram_gib = await_gpu_idle(
                            InterruptFlag(),
                            time.monotonic() + 30.0,
                            max_seconds=30.0,
                            max_idle_vram_mib=DEFAULT_MAX_IDLE_VRAM_MIB,
                            min_ram_gib=DEFAULT_MIN_ADMISSION_RAM_GIB,
                            check_interrupt=False,
                        )
                        post_idle_verified = True
                    except Exception as idle_exc:
                        post_idle_verified = False
                        post_idle_error = f"{type(idle_exc).__name__}: {idle_exc}"

        if not cosmos_external_owner and not post_idle_verified:
            raise RuntimeError(post_idle_error or "Post-eval GPU idle release verification failed")
        assert run_res is not None
        vram_guard.check_now("post_eval_done")
        clean_rows = [compact_record_for_summary(r) for r in run_res["results"]]
        nom_rows = [r for r in clean_rows if r.get("split") == "val_nominal_20"]
        rnd_rows = [r for r in clean_rows if r.get("split") == "val_random_20"]
        guard_rep = vram_guard.report()
        eval_wall = float(run_res["wall_clock_s"])
        verified_dual = verify_asset_contract(dual_assets, usd_path)
        summary: dict[str, Any] = {
            "schema_version": f"{RUNNER_V4_1_SCHEMA_TAG}_{'seeds' if seeds else '40seeds'}_summary_v1",
            "environment_domain": "simulation",
            "dual_asset_contract": verified_dual,
            "dual_asset_contract_digest": dual_asset_contract_digest(verified_dual),
            "act_selection_binding": selection_binding,
            **({"cosmos_portable_binding":cosmos_binding,"new_portable_candidate":True} if cosmos_binding else {}),
            "benchmark_split_status": _resolve_benchmark_split_status(
                policy_type=policy_type,
                seeds=seeds,
                allow_unselected_diagnostic=allow_unselected_diagnostic,
            ),
            "eval_semantics_version": EVAL_SEMANTICS_VERSION,
            "render_physics_config": mode_cfg.to_dict(),
            "n_obs_steps": eff_n_obs,
            "execution_horizon": int(execution_horizon),
            "flow_seed": int(flow_seed),
            "flow_replicate": int(flow_replicate),
            "eval_wall_s": round(eval_wall, 3),
            "infer_ms_mean": run_res.get("infer_ms_mean"),
            "total_wall_s": round(time.perf_counter() - t0, 2),
            "peak_total_vram_mib": guard_rep["peak_total_vram_mib"],
            "post_idle_verified": post_idle_verified,
            "after_vram_mib": after_vram_mib,
            "after_host_ram_gib": after_host_ram_gib,
            "post_idle_error": post_idle_error,
            "vram_guard": guard_rep,
            "val_nominal_20" if not seeds else "val_nominal": summarize_split_results_v4_1(nom_rows),
            "val_random_20" if not seeds else "val_random": summarize_split_results_v4_1(rnd_rows),
            "per_seed": {"val_nominal_20": nom_rows, "val_random_20": rnd_rows} if not seeds else clean_rows,
        }
        summary_name = "eval_seeds_summary.json" if seeds else "eval_40seeds_summary.json"
        if cosmos_external_owner:
            summary["external_owner_pending"]=True
            summary["post_idle_verified"]=False
            _write_json_atomic(out_dir/"child_completed_pending_owner.json",summary)
        else:
            _write_json_atomic(out_dir / summary_name, summary)
        return summary
    except ContactTelemetryInvalidError as exc:
        write_telemetry_invalid_abort_receipt_v4_1(
            out_dir,
            exc,
            completed_records=completed_records,
            aborted_wave_seeds=aborted_wave_seeds,
            total_planned=total_planned,
            total_wall_s=time.perf_counter() - t0,
            vram_guard_report=vram_guard.report(),
            owned_processes_cleaned_up=post_idle_verified,
        )
        raise
    except WallBudgetExceededError as exc:
        write_wall_budget_abort_receipt_v4_1(
            out_dir,
            exc,
            completed_records=completed_records,
            aborted_wave_seeds=aborted_wave_seeds,
            total_planned=total_planned,
            total_wall_s=time.perf_counter() - t0,
            vram_guard_report=vram_guard.report(),
            owned_processes_cleaned_up=post_idle_verified,
        )
        raise
    except VramGuardError as exc:
        abort_payload = {
            "schema_version": "vram_guard_abort_v1",
            "module": "bimanual_so101.evaluation.runner_v4_1",
            "owned_processes_cleaned_up": post_idle_verified,
            "post_idle_verified": post_idle_verified,
            "after_vram_mib": after_vram_mib,
            "after_host_ram_gib": after_host_ram_gib,
            "post_idle_error": post_idle_error,
            "total_wall_s": round(time.perf_counter() - t0, 2),
            "completed_count": len(completed_records),
            "completed_seeds": [int(r["seed"]) for r in completed_records],
            "error": exc.to_dict(),
            "vram_guard": vram_guard.report(),
        }
        _write_json_atomic(out_dir / "vram_guard_abort.json", abort_payload)
        raise


__all__ = [
    "RUNNER_V4_1_SCHEMA_TAG",
    "_FactoryAlignedOVPhysXEvalEnvV4_1",
    "_build_mixed_seed_specs",
    "_build_seed_specs",
    "_run_waves_incremental_v4_1",
    "run_closed_loop_eval_v4_1",
    "write_telemetry_invalid_abort_receipt_v4_1",
    "write_wall_budget_abort_receipt_v4_1",
]
