"""Two-stage batched data factory for ``m16_hybrid_legacy_overhead_v1``.

Stage 0: Parallel pure-CPU ``bimanual_so101.schedulegen`` planning (read-only import).
Stage 1: Batched ``N``-env headless ``ov_physx`` certification with unchanged
         ``HomePoseTaskEvaluator`` + ``RealWorldTaskEvaluator`` and strict
         per-env contact/torque guards.
Stage 2: Batched ``N_r``-env exact state-aligned ``OVRTX RTPT`` rendering
         streaming directly to H.264 MP4s and unified ``LeRobotDataset v3.0``.

Never imports Isaac Lab simulation runtime or initializes CUDA at module import.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import os
import subprocess
import time
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_so101.core.geometry import DEFAULT_ARM_LAYOUT_NAME
from bimanual_so101.core.quaternions import QUAT_IDENTITY_XYZW, xyzw_to_wxyz
from .lerobot_v3_exporter import (
    StreamingMP4Writer,
    write_unified_lerobot_v3_from_streamed_episodes,
)

from bimanual_so101.sim.solver_guards import (
    COMPUTED_VS_APPLIED_TOL_NM,
    EXPECTED_KD,
    EXPECTED_KP,
    GuardViolation,
    check_computed_vs_applied_guard,
    check_contact_closure_and_retention_guard,
    check_prestep_total_torque_guard,
)
from bimanual_so101.core.dual_assets import (
    check_stage1_dual_evidence,
    dual_asset_contract_digest,
    make_calibrated_model,
    verify_asset_contract,
)
from bimanual_so101.core.paths import CONFIGS_DIR, REPO_ROOT, resolve_robot_usd_path
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    FOLDED_HOME_Q_6,
    M16_CAMERA_KEYS,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_IMAGE_HW,
    M16_PHYSICS_HZ,
    STRICT_EFFORT_LIMIT_NM,
    STRICT_WRIST_CAM_CLEARANCE_M,
    BimanualM16TaskContract,
    build_contract_for_profile,
    from_native_arm_state,
    to_native_arm_targets,
)
from bimanual_so101.evaluation.eval_safety_guards import (
    resolve_safe_step_targets_and_prestep_guards,
    revert_computed_vs_applied_failures,
    run_checked_reset_settle_substeps,
    wrist_cam_clearance_local,
)

MIGRATION_M16_DIR = CONFIGS_DIR

DEFAULT_MAX_TOTAL_VRAM_MIB: float = 28672.0
CANONICAL_DISTRACTOR_SLOTS: tuple[str, ...] = (
    "Distractor_0",
    "Distractor_1",
    "Distractor_2",
    "Distractor_3",
    "Distractor_4",
)
WORKSPACE_MODES: dict[str, tuple[float, float]] = {
    "parity_15mm_10deg": (0.015, 10.0),
    "coverage_20mm_15deg": (0.020, 15.0),
}

# ---------------------------------------------------------------------------
# GPU VRAM safety helpers
# ---------------------------------------------------------------------------


def query_total_gpu_vram_mib() -> float | None:
    """Return total GPU memory used in MiB (all processes incl. desktop), or None."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode != 0:
            return None
        first = proc.stdout.strip().splitlines()[0].strip()
        return float(first)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError, IndexError, ValueError):
        return None


def check_vram_budget(max_total_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB, label: str = "") -> float | None:
    """Fail closed if total GPU VRAM (incl. desktop) exceeds ``max_total_mib``."""
    used = query_total_gpu_vram_mib()
    if used is not None and used > float(max_total_mib):
        raise RuntimeError(
            f"VRAM budget exceeded at {label or 'check'}: {used:.0f} MiB > {float(max_total_mib):.0f} MiB cap"
        )
    return used


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ffprobe_video_info(path: Path) -> dict[str, Any]:
    """Return frame count, width, height, fps, codec via ``ffprobe``."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,nb_read_packets,pix_fmt",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30.0)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe found no video stream in {path}")
    st = streams[0]
    return {
        "codec_name": str(st.get("codec_name", "")),
        "pix_fmt": str(st.get("pix_fmt", "")),
        "width": int(st.get("width", 0)),
        "height": int(st.get("height", 0)),
        "r_frame_rate": str(st.get("r_frame_rate", "")),
        "frame_count": int(st.get("nb_read_packets", 0)),
    }


# ---------------------------------------------------------------------------
# Stage 0: Parallel pure-CPU ScheduleGen planner (read-only import)
# ---------------------------------------------------------------------------

_WORKER_LIB: Any = None


def _planner_worker_init(source_parquet: str | None = None) -> None:
    import sys

    from bimanual_so101.schedulegen.skill_extractor import load_multi_source_skill_libraries

    global _WORKER_LIB
    _WORKER_LIB = load_multi_source_skill_libraries([source_parquet] if source_parquet else None)[0]["library"]


def _plan_single_seed_worker(args: tuple[str, int, str, str, int, int, str | None, bool, float]) -> dict[str, Any]:
    (
        cat,
        seed,
        scene_profile,
        workspace_mode,
        max_plan_steps,
        max_attempts_per_case,
        save_dir_str,
        dart_enabled,
        effective_dart_rad,
    ) = args
    import sys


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

    from bimanual_so101.schedulegen.bridge import (
        detect_right_arm_launch_step,
        validate_raw_recovery_action_bounds,
    )

    global _WORKER_LIB
    if _WORKER_LIB is None:
        _WORKER_LIB = load_multi_source_skill_libraries()[0]["library"]
    lib = _WORKER_LIB

    xy_half_m, yaw_half_deg = WORKSPACE_MODES[workspace_mode]
    nominal_xy = (-0.34, -0.04)
    rng = np.random.default_rng(int(seed))
    last_err = ""
    attempts_detail: list[dict[str, Any]] = []

    for att in range(int(max_attempts_per_case)):
        dx = float(rng.uniform(-xy_half_m, xy_half_m))
        dy = float(rng.uniform(-xy_half_m, xy_half_m))
        yaw_deg = float(rng.uniform(-yaw_half_deg, yaw_half_deg))
        yaw_rad = float(np.deg2rad(yaw_deg))
        xm, ym = nominal_xy[0] + dx, nominal_xy[1] + dy
        dr = sample_cluttered_room_dr(
            int(seed) + 1000 * att,
            (xm, ym),
            scene_profile=scene_profile,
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
            correction_seed=int(seed),
        )
        try:
            ad = adapt_skills_to_scene(
                lib,
                sc,
                trim_safe_handover_only=False,
                max_grasp_abs_j4_rad=0.85,
                home_pose_preset="folded_home_v1",
            )
            lp, rp = build_arm_composite_paths(
                ad,
                seed=int(seed),
                distractors=dist_obbs,
                lift_target_z_m=0.115,
                trim_safe_handover_only=False,
                trim_q_via_wait=False,
                unmask_prefix=False,
                max_grasp_abs_j4_rad=0.85,
                home_pose_preset="folded_home_v1",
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
                attempts_detail.append(
                    {"attempt": att + 1, "dx_m": dx, "dy_m": dy, "yaw_deg": yaw_deg, "error": last_err}
                )
                continue
            q_traj = np.asarray(demo.joint_targets_12d, dtype=np.float32)
            bounds = validate_raw_recovery_action_bounds(q_traj)
            if not bounds["valid"]:
                last_err = "raw_bounds_oob"
                attempts_detail.append(
                    {"attempt": att + 1, "dx_m": dx, "dy_m": dy, "yaw_deg": yaw_deg, "error": last_err}
                )
                continue
            r_arm_launch = detect_right_arm_launch_step(q_traj)
            npz_file: str | None = None
            if save_dir_str is not None:
                out_dir = Path(save_dir_str)
                out_dir.mkdir(parents=True, exist_ok=True)
                npz_p = out_dir / f"{cat}_seed{seed}.npz"
                np.savez_compressed(npz_p, joint_targets_12d=q_traj)
                npz_file = str(npz_p)
            return {
                "ok": True,
                "case": {
                    "category": cat,
                    "seed": int(seed),
                    "attempts_used": att + 1,
                    "scheduled_ticks": int(q_traj.shape[0]),
                    "right_arm_launch_step": int(r_arm_launch),
                    "right_motion_start_step": int(demo.metrics.right_motion_start_step),
                    "cube_dx_m": float(dx),
                    "cube_dy_m": float(dy),
                    "cube_yaw_deg": float(yaw_deg),
                    "workspace_mode": workspace_mode,
                    "cube_pose_xyz_xyzw": [
                        float(xm),
                        float(ym),
                        0.025,
                        0.0,
                        0.0,
                        float(np.sin(0.5 * yaw_rad)),
                        float(np.cos(0.5 * yaw_rad)),
                    ],
                    "dart_enabled": bool(dart_enabled),
                    "parked_r_dart_rad": float(effective_dart_rad),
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
                },
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            attempts_detail.append({"attempt": att + 1, "dx_m": dx, "dy_m": dy, "yaw_deg": yaw_deg, "error": last_err})

    return {
        "ok": False,
        "failure": {
            "category": cat,
            "seed": int(seed),
            "workspace_mode": workspace_mode,
            "error": last_err,
            "attempts": attempts_detail,
        },
    }


def plan_schedulegen_cases_parallel(
    category_seeds: Mapping[str, Sequence[int]],
    *,
    scene_profile: str = "cluttered_room_v1",
    workspace_mode: str = "parity_15mm_10deg",
    max_plan_steps: int = 1050,
    max_attempts_per_case: int = 8,
    save_dir: Path | None = None,
    dart_enabled: bool = False,
    effective_dart_rad: float = 0.0,
    max_workers: int | None = None,
    source_parquet: str | Path | None = None,
) -> dict[str, Any]:
    """Plan explicit ``category -> [seeds...]`` trajectories across CPU worker processes."""
    if source_parquet is not None:
        source_parquet = Path(source_parquet).expanduser().resolve(strict=True)
        if not source_parquet.is_file() or source_parquet.suffix != ".parquet":
            raise ValueError("Explicit source must be a local .parquet file")
    source_arg = str(source_parquet) if source_parquet is not None else None
    source_hash_before = sha256_file(Path(source_arg)) if source_arg else None
    if max_workers is not None and int(max_workers) < 1:
        raise ValueError("max_workers must be >=1")
    if max_attempts_per_case < 1 or max_plan_steps < 1:
        raise ValueError("planning attempts and steps must be positive")
    if workspace_mode not in WORKSPACE_MODES:
        raise ValueError(f"Unknown workspace_mode {workspace_mode!r}; expected one of {sorted(WORKSPACE_MODES)}")
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    save_dir_str = str(save_dir) if save_dir is not None else None
    tasks: list[tuple[str, int, str, str, int, int, str | None, bool, float]] = []
    seen_seeds: set[int] = set()
    for cat, seeds in category_seeds.items():
        for seed in seeds:
            s_int = int(seed)
            if s_int in seen_seeds:
                raise ValueError(f"Duplicate seed {s_int} in category_seeds")
            seen_seeds.add(s_int)
            tasks.append(
                (
                    str(cat),
                    s_int,
                    str(scene_profile),
                    str(workspace_mode),
                    int(max_plan_steps),
                    int(max_attempts_per_case),
                    save_dir_str,
                    bool(dart_enabled),
                    float(effective_dart_rad),
                )
            )
    if not tasks:
        return {
            "ok": False,
            "workspace_mode": workspace_mode,
            "planned_count": 0,
            "failed_count": 0,
            "planned_cases": [],
            "failed_cases": [],
            "wall_s": 0.0,
        }

    workers = min(len(tasks), max_workers if max_workers is not None else min(8, os.cpu_count() or 4))
    t0 = time.perf_counter()
    if workers <= 1:
        _planner_worker_init(source_arg)
        results = [_plan_single_seed_worker(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_planner_worker_init, initargs=(source_arg,)) as ex:
            results = list(ex.map(_plan_single_seed_worker, tasks))
    wall_s = time.perf_counter() - t0
    if source_arg and sha256_file(Path(source_arg)) != source_hash_before:
        raise RuntimeError("Explicit skill source changed during CPU planning")

    planned_cases: list[dict[str, Any]] = []
    failed_cases: list[dict[str, Any]] = []
    for res in results:
        if res["ok"]:
            planned_cases.append(res["case"])
        else:
            failed_cases.append(res["failure"])

    return {
        "ok": len(planned_cases) > 0,
        "all_succeeded": len(failed_cases) == 0 and len(planned_cases) == len(tasks),
        "workspace_mode": workspace_mode,
        "max_workers": int(workers),
        "skill_source": "explicit_local_parquet" if source_arg else "built_in_synthetic_templates",
        "skill_source_sha256": source_hash_before,
        "requested_count": len(tasks),
        "planned_count": len(planned_cases),
        "failed_count": len(failed_cases),
        "wall_s": round(wall_s, 3),
        "planned_cases": planned_cases,
        "failed_cases": failed_cases,
    }


# ---------------------------------------------------------------------------
# Batched OVPhysX contact decoder (single D2H transfer per binding per step)
# ---------------------------------------------------------------------------


def exact_contact_frames_batched_ov_physx(
    scene: Any,
    active_indices: Sequence[int],
    *,
    num_envs: int | None = None,
) -> dict[int, tuple[Any, Any, Any, Any]]:
    """Decode per-env contact force matrices for ``ov_physx`` with fail-closed identity checks.

    Returns ``env_i -> (pads, env_load, contacts, residuals)`` matching single-env
    ``_exact_contact_frames_any_backend`` identically for every ``env_i`` in ``active_indices``.
    """
    from bimanual_so101.sim import contact_bridge
    from bimanual_so101.core.contact_bindings import BINDINGS, decode_forces

    if not active_indices:
        return {}
    n_envs = int(num_envs if num_envs is not None else len(scene.env_prim_paths))
    env_paths = [str(p) for p in scene.env_prim_paths]
    if len(env_paths) != n_envs:
        raise RuntimeError(f"Expected {n_envs} env_prim_paths, got {len(env_paths)}")

    per_binding: dict[str, tuple[Any, np.ndarray, np.ndarray, list[str], list[list[str]]]] = {}
    for b in BINDINGS:
        sensor = scene[b.name]
        cv = sensor.contact_view
        if cv is None:
            raise RuntimeError(f"Missing OVPhysX contact_view for {b.name}")
        if hasattr(cv, "sensing_type"):
            raise RuntimeError(f"Expected OVPhysX contact view for {b.name}, got Newton ContactView")
        n_sens = int(sensor.num_sensors)
        if n_sens != 1:
            raise RuntimeError(f"Unexpected OVPhysX sensors-per-env cardinality for {b.name}: {n_sens} != 1")
        sensor_paths = [str(p) for p in list(cv.sensor_paths)]
        if len(sensor_paths) != n_envs:
            raise RuntimeError(f"Unexpected sensor_paths len for {b.name}: {len(sensor_paths)} != {n_envs}")
        raw_filters = list(cv.filter_paths)
        if raw_filters and isinstance(raw_filters[0], (list, tuple)):
            filter_paths_per_env = [[str(x) for x in list(row)] for row in raw_filters]
            if len(filter_paths_per_env) != n_envs:
                raise RuntimeError(f"Unexpected filter_paths len for {b.name}: {len(filter_paths_per_env)} != {n_envs}")
        else:
            flat_filters = [str(x) for x in raw_filters]
            filter_paths_per_env = [flat_filters] * n_envs

        sd = sensor.data
        mat_all = np.asarray(contact_bridge.native_numpy(sd.normal_force_matrix_w))
        net_all = np.asarray(contact_bridge.native_numpy(sd.net_normal_forces_w))
        n_partners = len(b.partners)
        if mat_all.ndim == 3 and mat_all.shape == (n_envs, n_partners, 3):
            mat_all = mat_all[:, None, :, :]
        if mat_all.shape != (n_envs, 1, n_partners, 3) or not np.isfinite(mat_all).all():
            raise RuntimeError(
                f"Invalid batched OVPhysX normal_force_matrix_w shape/values for {b.name}: "
                f"{mat_all.shape} (expected ({n_envs}, 1, {n_partners}, 3))"
            )
        if net_all.ndim == 2 and net_all.shape == (n_envs, 3):
            net_all = net_all[:, None, :]
        if net_all.shape != (n_envs, 1, 3) or not np.isfinite(net_all).all():
            raise RuntimeError(
                f"Invalid batched OVPhysX net_normal_forces_w shape/values for {b.name}: "
                f"{net_all.shape} (expected ({n_envs}, 1, 3))"
            )
        per_binding[b.name] = (b, mat_all, net_all, sensor_paths, filter_paths_per_env)

    out: dict[int, tuple[Any, Any, Any, Any]] = {}
    for env_i in active_indices:
        ei = int(env_i)
        env_path = env_paths[ei]
        matrices: dict[str, Any] = {}
        net: dict[str, Any] = {}
        for b in BINDINGS:
            _, mat_all, net_all, sensor_paths, filter_paths_per_env = per_binding[b.name]
            expected_src = f"{env_path}/{b.source}"
            if sensor_paths[ei] != expected_src:
                raise RuntimeError(
                    f"Unexpected OVPhysX source identity for {b.name} env={ei}: "
                    f"{sensor_paths[ei]!r} != {expected_src!r}"
                )
            actual_paths = filter_paths_per_env[ei]
            matrices[b.name] = contact_bridge.reorder_matrix(b, mat_all[ei : ei + 1], actual_paths, env_path)
            net[b.name] = net_all[ei : ei + 1]
        out[ei] = decode_forces(matrices, net)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Batched N-env headless OVPhysX certification
# ---------------------------------------------------------------------------


def _build_clutter_meta() -> tuple[dict[str, Any], dict[str, tuple[int, Mapping[str, Any]]]]:
    clutter_json = MIGRATION_M16_DIR / "clutter_geometry.json"
    data = json.loads(clutter_json.read_text(encoding="utf-8"))
    specs = {str(s["slot_name"]): (i, s) for i, s in enumerate(data.get("distractors", []))}
    return data, specs


def _resolve_distractor_pose_local(
    slot_name: str,
    placements_by_slot: Mapping[str, Mapping[str, Any]],
    clutter_data: Mapping[str, Any],
    specs_by_slot: Mapping[str, tuple[int, Mapping[str, Any]]],
) -> tuple[list[float], list[float]]:
    idx_s, spec_s = specs_by_slot[slot_name]
    pl = placements_by_slot.get(slot_name)
    if pl is not None and bool(pl.get("active", True)):
        return [float(v) for v in pl["pos_local_xyz_m"]], [float(v) for v in pl["quat_xyzw"]]
    park_base = clutter_data["park_pad_position"]
    park_size = clutter_data["park_pad_size"]
    pos = [
        float(park_base[0]) + (idx_s - 2.0) * 0.08,
        float(park_base[1]),
        float(park_base[2]) + 0.5 * float(park_size[2]) + float(spec_s["rest_z_m"]),
    ]
    return pos, list(QUAT_IDENTITY_XYZW)


def _derive_eval_phase(ev_flags: Mapping[str, Any], rw_flags: Mapping[str, Any]) -> str:
    """Derive monotonic evaluator-backed phase label (never expert guesses)."""
    if bool(ev_flags.get("placement")) and bool(rw_flags.get("basket_settled")) and bool(rw_flags.get("retreat_bonus")):
        return "placement_home_settled"
    if bool(rw_flags.get("basket_settled")):
        return "basket_settled"
    if bool(ev_flags.get("handover")):
        return "handover"
    if bool(ev_flags.get("lift")):
        return "lift"
    if bool(ev_flags.get("pickup")):
        return "pickup"
    return "approach"


def load_stage1_cert_receipt(
    receipt_path: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Legacy v1 Stage 1 receipt loader for **inspection/preview ONLY**.

    MUST NEVER be used to authorize live Stage 2 dispatch; live rendering requires
    :func:`bimanual_so101.factory.profiles.validate_stage1_cert_gate` with rehashed
    robot USD bytes and owner-produced provenance artifacts.
    """
    rp = Path(receipt_path).expanduser().resolve()
    if not rp.is_file():
        raise FileNotFoundError(f"Stage 1 certification receipt not found: {rp}")
    data = json.loads(rp.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Stage 1 receipt must be a JSON object: {rp}")
    if data.get("stage") != "stage1_batched_cert":
        raise ValueError(f"Expected stage='stage1_batched_cert', got {data.get('stage')!r}")
    recs = data.get("certified_records")
    if not isinstance(recs, list) or not recs:
        raise ValueError(f"Stage 1 receipt contains no certified_records: {rp}")
    normalized: list[dict[str, Any]] = []
    for idx, rec in enumerate(recs):
        if not isinstance(rec, Mapping):
            raise ValueError(f"certified_records[{idx}] must be a JSON object")
        for req_key in ("seed", "category", "cert_npz_path"):
            if req_key not in rec or rec[req_key] in (None, ""):
                raise ValueError(f"certified_records[{idx}] missing required key {req_key!r}")
        npz_raw = Path(str(rec["cert_npz_path"]))
        npz_path = npz_raw if npz_raw.is_absolute() else (rp.parent / npz_raw)
        if not npz_path.is_file() or npz_path.stat().st_size <= 0:
            raise FileNotFoundError(
                f"certified_records[{idx}] references missing or empty cert_npz_path: {npz_path}"
            )
        row = dict(rec)
        row["cert_npz_path"] = str(npz_path.resolve())
        normalized.append(row)
    ledger = data.get("ledger")
    if ledger is None:
        ledger_list: list[dict[str, Any]] = []
    elif isinstance(ledger, list):
        ledger_list = [dict(x) for x in ledger if isinstance(x, Mapping)]
    else:
        raise ValueError("Stage 1 receipt 'ledger' must be a list when present")
    return normalized, ledger_list


def _select_next_certification_batch(
    pending: Sequence[Mapping[str, Any]],
    cursor: int,
    n_envs: int,
    accepted_per_cat: Mapping[str, int],
    stop_after_quotas: Mapping[str, int] | None,
    *,
    quota_tight: bool = False,
) -> tuple[list[Mapping[str, Any]], int]:
    """Select the next certification batch; opt-in ``quota_tight`` caps per-category over-scheduling."""
    batch: list[Mapping[str, Any]] = []
    in_batch: dict[str, int] = {}
    while cursor < len(pending) and len(batch) < int(n_envs):
        cand = pending[cursor]
        cat = str(cand["category"])
        if stop_after_quotas:
            quota = int(stop_after_quotas.get(cat, 0))
            accepted = int(accepted_per_cat.get(cat, 0))
            if accepted >= quota:
                cursor += 1
                continue
            # Keep cursor before capped-but-unsatisfied categories so replacements
            # remain available if any in-batch candidate fails certification.
            if quota_tight and accepted + in_batch.get(cat, 0) >= quota:
                break
        cursor += 1
        batch.append(cand)
        in_batch[cat] = in_batch.get(cat, 0) + 1
    return batch, cursor


def _resolve_gripper_body_idx(arm: Any, arm_label: str) -> int:
    body_names = list(getattr(arm, "body_names", None) or ())
    if "gripper" not in body_names:
        raise RuntimeError(f"Could not resolve 'gripper' body index on {arm_label} (body_names={body_names!r})")
    return body_names.index("gripper")


def _measure_wrist_cam_clearances(
    left_arm: Any,
    right_arm: Any,
    left_grip_idx: int,
    right_grip_idx: int,
    origins_np: np.ndarray,
    to_numpy_fn: Any,
    *,
    table_z_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    l_src = getattr(left_arm.data, "body_link_pose_w", None)
    if l_src is None:
        l_src = left_arm.data.body_pose_w
    r_src = getattr(right_arm.data, "body_link_pose_w", None)
    if r_src is None:
        r_src = right_arm.data.body_pose_w
    l_grip = np.asarray(to_numpy_fn(l_src), dtype=np.float64)[:, int(left_grip_idx), :7]
    r_grip = np.asarray(to_numpy_fn(r_src), dtype=np.float64)[:, int(right_grip_idx), :7]
    return (
        wrist_cam_clearance_local(l_grip, origins_np, table_z_m=table_z_m),
        wrist_cam_clearance_local(r_grip, origins_np, table_z_m=table_z_m),
    )


_PHYSICAL_EVALUATOR_FAILURE_KEYS: frozenset[str] = frozenset(
    {
        "actuator_limit",
        "joint_position_limit",
        "object_fell_off_table",
        "carried_object_environment_contact",
        "wrist_camera_clearance_clip",
        "nonfinite_physics_observation",
        "invalid_cube_quaternion",
        "invalid_frame_timestamp",
        "forbidden_contact",
    }
)
_PHYSICAL_EVALUATOR_FAILURE_PREFIXES: tuple[str, ...] = (
    "forbidden_contact:",
    "placeholder_uncalibrated_kinematics:",
)


def is_physical_evaluator_failure(failure: str | None) -> bool:
    """Return True for physical/safety evaluator failures requiring fail-closed wave stop.

    Excludes ordinary semantic failures (e.g. ``timeout``, ``stable_grasp_slip``,
    ``base_block_displaced``, ``right_arm_unparked``).
    """
    if not failure:
        return False
    key = str(failure)
    return key in _PHYSICAL_EVALUATOR_FAILURE_KEYS or key.startswith(_PHYSICAL_EVALUATOR_FAILURE_PREFIXES)


def _run_canonical_guarded_reset_settle(
    *,
    num_envs: int,
    b_sz: int,
    settle_ticks: int,
    l_home_native: np.ndarray,
    r_home_native: np.ndarray,
    read_guard_state_fn: Any,
    write_targets_fn: Any,
    step_sim_fn: Any,
    read_settle_contacts_fn: Any,
    read_wrist_cam_clearance_fn: Any,
    limit_nm: float = STRICT_EFFORT_LIMIT_NM,
    kp: float = EXPECTED_KP,
    kd: float = EXPECTED_KD,
    allow_sibling_continue_on_guard_failure: bool = False,
) -> dict[str, Any]:
    """Run guarded 60 Hz reset settle ticks for canonical Stage 1 certification."""

    def _check_contacts(active_idx: Sequence[int], settle_i: int) -> tuple[dict[int, Any], dict[int, tuple[str, Any]]]:
        c_errs: dict[int, tuple[str, Any]] = {}
        l_clr, r_clr = read_wrist_cam_clearance_fn()
        real_active = [int(x) for x in active_idx if int(x) < b_sz]
        for ei in real_active:
            if min(float(l_clr[ei]), float(r_clr[ei])) < float(STRICT_WRIST_CAM_CLEARANCE_M):
                c_errs[ei] = (
                    "wrist_camera_clearance_clip",
                    {
                        "substep": f"settle_{settle_i}",
                        "wrist_cam_clearance_m": [float(l_clr[ei]), float(r_clr[ei])],
                        "min_required_m": float(STRICT_WRIST_CAM_CLEARANCE_M),
                    },
                )
        check_c = [ei for ei in real_active if ei not in c_errs]
        if check_c:
            _, contact_errs = read_settle_contacts_fn(check_c, settle_i)
            c_errs.update(contact_errs)
        return {}, c_errs

    return run_checked_reset_settle_substeps(
        num_envs=int(num_envs),
        settle_ticks=int(settle_ticks),
        l_home_native=l_home_native,
        r_home_native=r_home_native,
        read_state_fn=read_guard_state_fn,
        write_targets_fn=write_targets_fn,
        step_sim_fn=step_sim_fn,
        check_contacts_fn=_check_contacts,
        limit_nm=limit_nm,
        kp=kp,
        kd=kd,
        allow_sibling_continue_on_guard_failure=bool(allow_sibling_continue_on_guard_failure),
        active_real_slots=b_sz,
    )


def _execute_guarded_task_stage1_batch(
    *,
    trajs: Sequence[np.ndarray],
    n_envs: int,
    b_sz: int,
    home_q_12: np.ndarray,
    left_names: Sequence[str],
    right_names: Sequence[str],
    evaluators: list[Any],
    reset_evaluator_fn: Any,
    read_guard_state_fn: Any,
    write_targets_fn: Any,
    step_sim_fn: Any,
    read_obs_fn: Any,
    req_objs: Sequence[str],
    apply_grav: bool,
    settle_ticks: int = 12,
    decimation: int = M16_DECIMATION,
    control_hz: int = M16_CONTROL_HZ,
    physics_hz: int = M16_PHYSICS_HZ,
    limit_nm: float = STRICT_EFFORT_LIMIT_NM,
    kp: float = EXPECTED_KP,
    kd: float = EXPECTED_KD,
    allow_sibling_continue_on_guard_failure: bool = False,
    phase2_replan_fn: Any = None,
    boundary_replan_hook: Any = None,
    supported_sort_relays: Any = None,
    max_control_steps: int | None = None,
    record_reset_evidence: bool = False,
    record_prestep_evidence: bool = False,
) -> dict[str, Any]:
    """Pure-CPU fail-closed guarded execution kernel for multi-object Stage 1 batches.

    Guarantees:
    - Pre-step torque guards (PD + gravity when enabled, PD when disabled) run BEFORE any command write.
    - On pre-step violation at N=1 (or default all-wave stop for N>1), ZERO writes and ZERO sim.step() execute.
    - On computed-vs-applied violation, safe measured q_cur + 0 effort targets are rewritten BEFORE stopping.
    - Inactive/finished/failed lanes hold their measured q_cur (never snapped to home or sibling targets).
    - Every post-step frame enforces measured wrist-camera clearance >= STRICT_WRIST_CAM_CLEARANCE_M.
    """
    dt_sim = 1.0 / float(physics_hz)
    dt_ctrl = float(decimation) * dt_sim
    l_home_native, r_home_native = to_native_arm_targets(home_q_12.reshape(12), left_names, right_names)
    l_home_f64 = np.asarray(l_home_native, dtype=np.float64).reshape(6)
    r_home_f64 = np.asarray(r_home_native, dtype=np.float64).reshape(6)

    env_active = [True] * b_sz
    guard_fail: list[str | None] = [None] * b_sz
    guard_detail: list[dict[str, Any] | None] = [None] * b_sz
    max_res_n = [0.0] * b_sz
    max_ca_diff = [0.0] * b_sz
    torque_checks = [0] * b_sz
    closure_checks = [0] * b_sz
    prev_bilateral_obj: dict[str, list[tuple[bool, bool]]] = {on: [(False, False)] * b_sz for on in req_objs}
    prev_obj_z: dict[str, list[float | None]] = {on: [None] * b_sz for on in req_objs}
    rec_q20: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
    rec_qd20: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
    rec_obj20: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
    rec_s12: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
    rec_s36: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
    rec_a12: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
    rec_ad12: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
    rec_phase: list[list[str]] = [[] for _ in range(b_sz)]
    rec_ts: list[list[float]] = [[] for _ in range(b_sz)]
    rec_applied12: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
    rec_tick_id: list[list[int]] = [[] for _ in range(b_sz)]
    prev_cmd = [home_q_12.reshape(12).copy() for _ in range(b_sz)]
    reset_held_target_12 = [home_q_12.reshape(12).copy() for _ in range(b_sz)]
    prev_q_meas = [home_q_12.reshape(12).copy() for _ in range(b_sz)]
    hold_l_native = np.tile(l_home_f64[None, :], (n_envs, 1))
    hold_r_native = np.tile(r_home_f64[None, :], (n_envs, 1))
    home_batch = np.tile(home_q_12.reshape(12)[None, :], (n_envs, 1))
    wave_aborted = False

    settle_trace = [deque(maxlen=24) for _ in range(b_sz)] if record_reset_evidence else None
    settle_steps_seen = [0] * b_sz

    def _abort_remaining_siblings(trigger_slots: Sequence[int], substep_label: int | str) -> None:
        trig = sorted(int(x) for x in trigger_slots)
        for j in range(b_sz):
            if env_active[j] and guard_fail[j] is None:
                guard_fail[j] = "wave_aborted_unproven_multiworld_isolation"
                guard_detail[j] = {"trigger_env_slots": trig, "substep": substep_label}
                env_active[j] = False

    def _read_settle_state() -> dict[str, Any]:
        st = dict(read_guard_state_fn())
        if not apply_grav:
            st["l_grav"] = np.zeros((n_envs, 6), dtype=np.float64)
            st["r_grav"] = np.zeros((n_envs, 6), dtype=np.float64)
        return st

    def _check_settle_contacts(active_idx: Sequence[int], settle_i: int) -> tuple[dict[int, Any], dict[int, tuple[str, Any]]]:
        obs = read_obs_fn([int(x) for x in active_idx if int(x) < b_sz], home_batch, 0.0)
        c_errs: dict[int, tuple[str, Any]] = {}
        frames_only: dict[int, Any] = {}
        for i in active_idx:
            ei = int(i)
            if ei >= b_sz:
                continue
            fr_s, objs_s, res_s = obs[ei]
            frames_only[ei] = fr_s
            settle_steps_seen[ei] += 1
            if settle_trace is not None:
                settle_trace[ei].append({
                    "physics_step": settle_i + 1,
                    "joint_velocity_rad_s": fr_s.qd.tolist(),
                    "objects_xyz_wxyz_v_omega": {name: fr_s.objects[name].tolist() for name in req_objs},
                    "pair_forces_n": [[a, b, float(force)] for (a, b), force in fr_s.pair_forces.items()],
                    "contact_residual_n": {name: float(value) for name, value in res_s.items()},
                })
            for rv in res_s.values():
                max_res_n[ei] = max(max_res_n[ei], float(rv))
            if fr_s.wrist_cam_clearance_m is None or float(np.min(fr_s.wrist_cam_clearance_m)) < float(STRICT_WRIST_CAM_CLEARANCE_M):
                clr_val = None if fr_s.wrist_cam_clearance_m is None else [float(x) for x in fr_s.wrist_cam_clearance_m]
                c_errs[ei] = (
                    "wrist_camera_clearance_clip",
                    {"substep": f"settle_{settle_i}", "wrist_cam_clearance_m": clr_val, "min_required_m": float(STRICT_WRIST_CAM_CLEARANCE_M)},
                )
                continue
            for oname in req_objs:
                try:
                    c_audit = check_contact_closure_and_retention_guard(
                        fr_s.object_pad_forces[oname],
                        np.zeros(6, dtype=np.float64),
                        res_s,
                        prev_bilateral=prev_bilateral_obj[oname][ei],
                        cube_z_m=float(objs_s[oname][2]),
                        prev_cube_z_m=prev_obj_z[oname][ei],
                        substep_label=f"settle_{settle_i}.{oname}",
                        fail_on_retention_drop=True,
                    )
                    prev_bilateral_obj[oname][ei] = (bool(c_audit["left_bilateral"]), bool(c_audit["right_bilateral"]))
                    prev_obj_z[oname][ei] = float(objs_s[oname][2])
                except GuardViolation as gv:
                    c_errs[ei] = (gv.failure_key, gv.detail)
                    break
        return frames_only, c_errs

    if int(settle_ticks) > 0:
        settle_res = run_checked_reset_settle_substeps(
            num_envs=n_envs,
            settle_ticks=int(settle_ticks),
            l_home_native=l_home_f64,
            r_home_native=r_home_f64,
            read_state_fn=_read_settle_state,
            write_targets_fn=write_targets_fn,
            step_sim_fn=step_sim_fn,
            check_contacts_fn=_check_settle_contacts,
            limit_nm=limit_nm,
            kp=kp,
            kd=kd,
            allow_sibling_continue_on_guard_failure=bool(allow_sibling_continue_on_guard_failure),
            active_real_slots=b_sz,
        )
        hold_l_native = np.asarray(settle_res["hold_l_native"], dtype=np.float64).copy()
        hold_r_native = np.asarray(settle_res["hold_r_native"], dtype=np.float64).copy()
        real_settle_errs = {i: v for i, v in settle_res["init_guard_errs"].items() if int(i) < b_sz}
        for i, (g_key, g_det) in real_settle_errs.items():
            guard_fail[int(i)] = str(g_key)
            guard_detail[int(i)] = dict(g_det) if isinstance(g_det, Mapping) else {"detail": g_det}
            env_active[int(i)] = False
        if (real_settle_errs and not allow_sibling_continue_on_guard_failure) or bool(settle_res.get("wave_aborted")):
            _abort_remaining_siblings(list(real_settle_errs.keys()), "settle")
            wave_aborted = True

    if not wave_aborted and any(env_active):
        st0 = read_guard_state_fn()
        for i in range(b_sz):
            hold_l_native[i] = np.asarray(st0["l_q_cur"][i], dtype=np.float64).copy()
            hold_r_native[i] = np.asarray(st0["r_q_cur"][i], dtype=np.float64).copy()
        init_idx = [i for i in range(b_sz) if env_active[i]]
        init_frames = read_obs_fn(init_idx, home_batch, 0.0)
        init_failed: list[int] = []
        for i in init_idx:
            fr0, _, _ = init_frames[i]
            held0_12 = from_native_arm_state(hold_l_native[i], hold_r_native[i], left_names, right_names)
            reset_held_target_12[i] = held0_12.reshape(12).copy()
            prev_q_meas[i] = fr0.q.reshape(12).copy()
            prev_cmd[i] = held0_12.reshape(12).copy()
            if fr0.wrist_cam_clearance_m is None or float(np.min(fr0.wrist_cam_clearance_m)) < float(STRICT_WRIST_CAM_CLEARANCE_M):
                guard_fail[i] = "wrist_camera_clearance_clip"
                guard_detail[i] = {
                    "substep": "reset",
                    "wrist_cam_clearance_m": None if fr0.wrist_cam_clearance_m is None else [float(x) for x in fr0.wrist_cam_clearance_m],
                    "min_required_m": float(STRICT_WRIST_CAM_CLEARANCE_M),
                }
                env_active[i] = False
                init_failed.append(i)
                continue
            try:
                reset_evaluator_fn(i, fr0)
            except Exception as exc:  # noqa: BLE001
                guard_fail[i] = "invalid_reset"
                guard_detail[i] = {"error": str(exc)}
                env_active[i] = False
                init_failed.append(i)
        if init_failed and not allow_sibling_continue_on_guard_failure:
            _abort_remaining_siblings(init_failed, "reset")
            wave_aborted = True

    if settle_trace is not None:
        for i, detail in enumerate(guard_detail):
            if detail is not None and guard_fail[i] != "wave_aborted_unproven_multiworld_isolation":
                detail["reset_settle_trace"] = list(settle_trace[i])

    trajs_mut = [np.asarray(tr, dtype=np.float64) for tr in trajs]
    if supported_sort_relays is not None:
        if len(supported_sort_relays) != b_sz:
            raise ValueError("supported_sort_relays length must match batch size")
        trajs_mut = [supported_sort_relays[i].initial_prefix(trajs_mut[i]) for i in range(b_sz)]
    replan_done = [False] * b_sz
    replan_records: list[dict[str, Any] | None] = [None] * b_sz
    phase2_tapes_f64: list[np.ndarray | None] = [None] * b_sz
    replan_boundary_snapshots: list[dict[str, Any] | None] = [None] * b_sz
    home_12_f64 = home_q_12.reshape(12).astype(np.float64)

    t = 0
    while not wave_aborted:
        cached_boundary_frames: dict[int, Any] = {}
        if phase2_replan_fn is not None:
            boundary_lanes = [
                i
                for i in range(b_sz)
                if env_active[i] and (not replan_done[i]) and t == int(trajs_mut[i].shape[0])
            ]
            if boundary_lanes:
                from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256

                boundary_frames = read_obs_fn(boundary_lanes, home_batch, float(t) * dt_ctrl)
                for i in boundary_lanes:
                    ev_i = evaluators[i]
                    mb_i = getattr(ev_i, "measured_base_handoff", None)
                    if not (ev_i.flags.get("right_home_handoff") is True and mb_i is not None):
                        ev_i._fail("right_home_handoff_not_achieved")
                        env_active[i] = False
                        continue
                    try:
                        mb_boundary = ev_i.revalidate_measured_base_at_replan_boundary(
                            boundary_frames[i][0],
                            boundary_tick=int(t),
                        )
                    except Exception as exc:  # noqa: BLE001
                        ev_i._fail(f"replan_boundary_invalid:{exc}")
                        env_active[i] = False
                        continue
                    try:
                        p2_res = phase2_replan_fn(i, mb_boundary, len(rec_a12[i]))
                        p2_tape = np.ascontiguousarray(p2_res.phase2_tape_12d, dtype=np.float64)
                        if p2_tape.ndim != 2 or p2_tape.shape[1] != 12 or p2_tape.shape[0] < 2 or not np.isfinite(p2_tape).all():
                            raise ValueError(f"Invalid replanned Phase-2 shape/values: {p2_tape.shape}")
                        if float(np.max(np.abs(p2_tape[0] - home_12_f64))) > 1e-3:
                            raise ValueError("Replanned Phase-2 trajectory does not start at folded home")
                        if max_control_steps is not None and int(trajs_mut[i].shape[0]) + int(p2_tape.shape[0]) > int(max_control_steps):
                            raise ValueError(
                                f"Replanned Phase-2 exceeds max_control_steps "
                                f"({trajs_mut[i].shape[0]} + {p2_tape.shape[0]} > {max_control_steps})"
                            )
                        actual_p2_sha = compute_phase2_tape_sha256(p2_tape)
                        claimed_p2_sha = str(getattr(p2_res, "phase2_motion_sha256", ""))
                        if claimed_p2_sha != actual_p2_sha:
                            raise ValueError(
                                f"Replanned Phase-2 digest mismatch: claimed {claimed_p2_sha!r} != actual {actual_p2_sha!r}"
                            )
                        trajs_mut[i] = np.vstack([trajs_mut[i], p2_tape])
                        replan_done[i] = True
                        if hasattr(ev_i, "record_phase2_replan"):
                            ev_i.record_phase2_replan(p2_res, boundary_tick=int(t))
                        phase2_tapes_f64[i] = p2_tape.copy()
                        snap_ev = getattr(ev_i, "replan_boundary_frame_snapshot", None)
                        replan_boundary_snapshots[i] = dict(snap_ev) if isinstance(snap_ev, Mapping) else None
                        cached_boundary_frames[i] = boundary_frames[i]
                        replan_records[i] = {
                            "replan_triggered": True,
                            "replan_from_measured_base": bool(p2_res.replan_from_measured_base),
                            "used_measured_pose": bool(p2_res.used_measured_pose),
                            "replan_boundary_tick": int(t),
                            "replan_boundary_revalidated": True,
                            "phase2_motion_sha256": actual_p2_sha,
                            "phase2_ticks": int(p2_tape.shape[0]),
                            "phase2_tape_dtype": "float64",
                        }
                    except Exception as exc:  # noqa: BLE001
                        ev_i._fail(f"measured_base_replan_failed:{type(exc).__name__}")
                        env_active[i] = False
                        continue
        elif boundary_replan_hook is not None:
            boundary_lanes = [
                i
                for i in range(b_sz)
                if env_active[i] and t == int(trajs_mut[i].shape[0]) and bool(boundary_replan_hook["has_pending"](i, evaluators[i]))
            ]
            if boundary_lanes:
                boundary_frames = read_obs_fn(boundary_lanes, home_batch, float(t) * dt_ctrl)
                for i in boundary_lanes:
                    ev_i = evaluators[i]
                    try:
                        next_tape = boundary_replan_hook["replan"](
                            i,
                            ev_i,
                            boundary_frames[i][0],
                            int(t),
                            len(rec_a12[i]),
                            max_control_steps,
                        )
                        next_f64 = np.ascontiguousarray(next_tape, dtype=np.float64)
                        if next_f64.ndim != 2 or next_f64.shape[1] != 12 or next_f64.shape[0] < 2 or not np.isfinite(next_f64).all():
                            raise ValueError(f"Invalid replanned segment shape/values: {next_f64.shape}")
                        if max_control_steps is not None and int(trajs_mut[i].shape[0]) + int(next_f64.shape[0]) > int(max_control_steps):
                            raise ValueError(
                                f"Replanned segment exceeds max_control_steps "
                                f"({trajs_mut[i].shape[0]} + {next_f64.shape[0]} > {max_control_steps})"
                            )
                        trajs_mut[i] = np.vstack([trajs_mut[i], next_f64])
                        cached_boundary_frames[i] = boundary_frames[i]
                    except Exception as exc:  # noqa: BLE001
                        ev_i._fail(f"online_replan_failed:{type(exc).__name__}:{exc}")
                        env_active[i] = False
                        continue

        if supported_sort_relays is not None:
            for i in range(b_sz):
                if not env_active[i] or t != len(trajs_mut[i]) or supported_sort_relays[i].terminal():
                    continue
                boundary = read_obs_fn([i], home_batch, float(t) * dt_ctrl)[i]
                try:
                    next_tape = supported_sort_relays[i].extend(t, boundary[0], prev_cmd[i], evaluators[i])
                    if len(next_tape) < 1 or (max_control_steps is not None and len(trajs_mut[i]) + len(next_tape) > max_control_steps):
                        raise ValueError("supported sort horizon")
                    trajs_mut[i] = np.vstack([trajs_mut[i], next_tape])
                    cached_boundary_frames[i] = boundary
                except (ValueError, AssertionError) as exc:
                    guard_fail[i] = "supported_sort_boundary_invalid"
                    guard_detail[i] = {"substep": f"{t}.pre", "error": str(exc)}
                    env_active[i] = False
                    if not allow_sibling_continue_on_guard_failure:
                        wave_aborted = True
                        break
            if wave_aborted:
                break
        active = [i for i in range(b_sz) if env_active[i] and t < int(trajs_mut[i].shape[0])]
        if not active:
            break
        need_obs = [i for i in active if i not in cached_boundary_frames]
        cur_frames = read_obs_fn(need_obs, home_batch, float(t) * dt_ctrl) if need_obs else {}
        for i, cached_fr in cached_boundary_frames.items():
            if i in active:
                cur_frames[i] = cached_fr
        snap_by_i: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = {}
        cand_l = hold_l_native.copy()
        cand_r = hold_r_native.copy()
        cmd_batch = np.zeros((n_envs, 12), dtype=np.float64)
        for i in range(b_sz):
            cmd_batch[i] = from_native_arm_state(hold_l_native[i], hold_r_native[i], left_names, right_names)
        for i in range(b_sz, n_envs):
            cmd_batch[i] = home_q_12.reshape(12)
        for i in active:
            fr, objs_xyzw, _ = cur_frames[i]
            cmd12 = np.asarray(trajs_mut[i][t], dtype=np.float64).reshape(12)
            if supported_sort_relays is not None:
                cmd12 = supported_sort_relays[i].apply(t,fr,cmd12,prev_cmd[i],evaluators[i])
            cmd_batch[i] = cmd12
            q12 = fr.q.reshape(12).copy()
            qd12 = fr.qd.reshape(12).copy()
            s36 = np.concatenate([q12, qd12, prev_cmd[i]], axis=0).astype(np.float32)
            objs_arr = np.stack([objs_xyzw[on] for on in req_objs], axis=0).astype(np.float32)
            snap_by_i[i] = (q12, qd12, objs_arr, s36, evaluators[i].phase)
            lt, rt = to_native_arm_targets(cmd12, left_names, right_names)
            cand_l[i] = np.asarray(lt, dtype=np.float64)
            cand_r[i] = np.asarray(rt, dtype=np.float64)

        for sub in range(int(decimation)):
            sub_active = [i for i in active if env_active[i]]
            if not sub_active:
                break
            st = read_guard_state_fn()
            l_q_cur = np.asarray(st["l_q_cur"], dtype=np.float64)
            r_q_cur = np.asarray(st["r_q_cur"], dtype=np.float64)
            l_qd_cur = np.asarray(st["l_qd_cur"], dtype=np.float64)
            r_qd_cur = np.asarray(st["r_qd_cur"], dtype=np.float64)
            l_grav_chk = (
                np.asarray(st["l_grav"], dtype=np.float64)
                if apply_grav and st.get("l_grav") is not None
                else np.zeros((n_envs, 6), dtype=np.float64)
            )
            r_grav_chk = (
                np.asarray(st["r_grav"], dtype=np.float64)
                if apply_grav and st.get("r_grav") is not None
                else np.zeros((n_envs, 6), dtype=np.float64)
            )
            active_mask = [i in sub_active for i in range(n_envs)]
            # Keep inactive real lanes latched at measured q_cur; padded slots hold home.
            for i in range(b_sz):
                if i not in sub_active:
                    cand_l[i] = hold_l_native[i]
                    cand_r[i] = hold_r_native[i]
            pre = resolve_safe_step_targets_and_prestep_guards(
                l_targets_f64=cand_l,
                r_targets_f64=cand_r,
                l_q_cur=l_q_cur,
                r_q_cur=r_q_cur,
                l_qd_cur=l_qd_cur,
                r_qd_cur=r_qd_cur,
                l_grav=l_grav_chk,
                r_grav=r_grav_chk,
                sub_active=sub_active,
                substep_label=f"{t}.{sub}",
                active_mask=active_mask,
                l_home_native=l_home_f64,
                r_home_native=r_home_f64,
                limit_nm=limit_nm,
                kp=kp,
                kd=kd,
            )
            # Ensure inactive real lanes explicitly hold latched hold_*_native instead of drifting.
            safe_l_out = np.asarray(pre["safe_l_targets"], dtype=np.float64).copy()
            safe_r_out = np.asarray(pre["safe_r_targets"], dtype=np.float64).copy()
            safe_le_out = np.asarray(pre["safe_l_efforts"], dtype=np.float64).copy()
            safe_re_out = np.asarray(pre["safe_r_efforts"], dtype=np.float64).copy()
            for i in range(b_sz):
                if i not in sub_active:
                    safe_l_out[i] = hold_l_native[i]
                    safe_r_out[i] = hold_r_native[i]
                    if not apply_grav:
                        safe_le_out[i] = 0.0
                        safe_re_out[i] = 0.0
            if not apply_grav:
                safe_le_out[:] = 0.0
                safe_re_out[:] = 0.0

            if pre["prestep_guard_failed"]:
                for i, (g_key, g_det) in pre["prestep_guard_failed"].items():
                    guard_fail[i] = str(g_key)
                    guard_detail[i] = dict(g_det) if isinstance(g_det, Mapping) else {"detail": g_det}
                    if record_prestep_evidence:
                        guard_detail[i]["prestep_inputs"] = {
                            "left_joint_names": list(left_names),
                            "right_joint_names": list(right_names),
                            "left_target_rad": cand_l[i].tolist(),
                            "right_target_rad": cand_r[i].tolist(),
                            "left_q_rad": l_q_cur[i].tolist(),
                            "right_q_rad": r_q_cur[i].tolist(),
                            "left_qd_rad_s": l_qd_cur[i].tolist(),
                            "right_qd_rad_s": r_qd_cur[i].tolist(),
                            "tick_start_pad_forces_n": {
                                name: forces.tolist()
                                for name, forces in cur_frames[i][0].object_pad_forces.items()
                            },
                        }
                    env_active[i] = False
                    hold_l_native[i] = l_q_cur[i].copy()
                    hold_r_native[i] = r_q_cur[i].copy()
                if (not allow_sibling_continue_on_guard_failure) or (not pre["should_step_sim"]):
                    if not allow_sibling_continue_on_guard_failure:
                        _abort_remaining_siblings(list(pre["prestep_guard_failed"].keys()), f"{t}.{sub}")
                    wave_aborted = True
                    break

            write_targets_fn(safe_l_out, safe_r_out, safe_le_out, safe_re_out)

            post_w = read_guard_state_fn()
            l_q_post = np.asarray(post_w["l_q_cur"], dtype=np.float64)
            r_q_post = np.asarray(post_w["r_q_cur"], dtype=np.float64)
            l_comp = post_w.get("l_computed")
            r_comp = post_w.get("r_computed")
            l_app = post_w.get("l_applied")
            r_app = post_w.get("r_applied")
            ca_diffs_sub: dict[int, float] = {}
            ca_ran_sub: set[int] = set()

            def _ca_wrap(ct_arr: np.ndarray, ap_arr: np.ndarray, *, limit_nm: float, substep_label: int | str, arm_idx: int) -> tuple[float, float]:
                ct_m, cd = check_computed_vs_applied_guard(
                    ct_arr,
                    ap_arr,
                    limit_nm=limit_nm,
                    tol_nm=COMPUTED_VS_APPLIED_TOL_NM,
                    substep_label=substep_label,
                    arm_idx=arm_idx,
                )
                ca_diffs_sub[int(arm_idx)] = float(cd)
                return ct_m, cd

            ca_failed_any: dict[int, tuple[str, Any]] = {}
            ca_out_l = safe_l_out.copy()
            ca_out_r = safe_r_out.copy()
            ca_out_le = safe_le_out.copy()
            ca_out_re = safe_re_out.copy()
            still_after_ca: list[int] = []
            for i in pre["remaining_active"]:
                ca_diffs_sub.clear()
                one = revert_computed_vs_applied_failures(
                    safe_l_targets=ca_out_l,
                    safe_r_targets=ca_out_r,
                    safe_l_efforts=ca_out_le,
                    safe_r_efforts=ca_out_re,
                    l_q_cur=l_q_post,
                    r_q_cur=r_q_post,
                    l_computed=l_comp,
                    r_computed=r_comp,
                    l_applied=l_app,
                    r_applied=r_app,
                    remaining_active=[i],
                    substep_label=f"{t}.{sub}",
                    limit_nm=limit_nm,
                    ca_guard_fn=_ca_wrap,
                )
                if (l_comp is not None and l_app is not None) or (r_comp is not None and r_app is not None):
                    ca_ran_sub.add(i)
                if one["ca_guard_failed"]:
                    ca_failed_any.update(one["ca_guard_failed"])
                    ca_out_l[i] = l_q_post[i].copy()
                    ca_out_r[i] = r_q_post[i].copy()
                    ca_out_le[i] = 0.0
                    ca_out_re[i] = 0.0
                else:
                    if ca_diffs_sub:
                        max_ca_diff[i] = max(max_ca_diff[i], max(ca_diffs_sub.values()))
                    still_after_ca.append(i)

            if ca_failed_any:
                for i, (g_key, g_det) in ca_failed_any.items():
                    guard_fail[i] = str(g_key)
                    guard_detail[i] = dict(g_det) if isinstance(g_det, Mapping) else {"detail": g_det}
                    env_active[i] = False
                    hold_l_native[i] = l_q_post[i].copy()
                    hold_r_native[i] = r_q_post[i].copy()
                if (not allow_sibling_continue_on_guard_failure) or (not still_after_ca):
                    # Revert ALL active lanes to safe measured q_cur + 0 effort before refusing sim.step().
                    rev_l = ca_out_l.copy()
                    rev_r = ca_out_r.copy()
                    rev_le = np.zeros((n_envs, 6), dtype=np.float64)
                    rev_re = np.zeros((n_envs, 6), dtype=np.float64)
                    for j in pre["remaining_active"]:
                        rev_l[j] = l_q_post[j].copy()
                        rev_r[j] = r_q_post[j].copy()
                    write_targets_fn(rev_l, rev_r, rev_le, rev_re)
                    if not allow_sibling_continue_on_guard_failure:
                        _abort_remaining_siblings(list(ca_failed_any.keys()), f"{t}.{sub}")
                    wave_aborted = True
                    break
                write_targets_fn(ca_out_l, ca_out_r, ca_out_le, ca_out_re)

            for i in still_after_ca:
                if apply_grav or i in ca_ran_sub:
                    torque_checks[i] += 1

            step_sim_fn()

            if sub == 0:
                for i in still_after_ca:
                    q12, qd12, objs_arr, s36, ph0 = snap_by_i[i]
                    cmd12 = np.asarray(trajs_mut[i][t], dtype=np.float64).reshape(12)
                    rec_q20[i].append(q12.astype(np.float32))
                    rec_qd20[i].append(qd12.astype(np.float32))
                    rec_obj20[i].append(objs_arr)
                    rec_s12[i].append(q12.astype(np.float32))
                    rec_s36[i].append(s36)
                    rec_a12[i].append(cmd12.astype(np.float32))
                    rec_ad12[i].append((cmd12 - prev_q_meas[i]).astype(np.float32))
                    rec_phase[i].append(ph0)
                    rec_ts[i].append(float(t) / float(control_hz))
                    applied12 = from_native_arm_state(ca_out_l[i], ca_out_r[i], left_names, right_names)
                    rec_applied12[i].append(applied12.astype(np.float32))
                    rec_tick_id[i].append(int(t))
                    prev_q_meas[i] = q12.copy()
                    prev_cmd[i] = applied12.copy()

            sub_obs = read_obs_fn(still_after_ca, cmd_batch, float(t) * dt_ctrl + float(sub + 1) * dt_sim)
            post_guard_triggered: list[int] = []
            for i in still_after_ca:
                try:
                    fr_sub, objs_sub, res_sub = sub_obs[i]
                    for rv in res_sub.values():
                        max_res_n[i] = max(max_res_n[i], float(rv))
                    if fr_sub.wrist_cam_clearance_m is None or float(np.min(fr_sub.wrist_cam_clearance_m)) < float(STRICT_WRIST_CAM_CLEARANCE_M):
                        clr_val = None if fr_sub.wrist_cam_clearance_m is None else [float(x) for x in fr_sub.wrist_cam_clearance_m]
                        guard_fail[i] = "wrist_camera_clearance_clip"
                        guard_detail[i] = {
                            "substep": f"{t}.{sub}",
                            "wrist_cam_clearance_m": clr_val,
                            "min_required_m": float(STRICT_WRIST_CAM_CLEARANCE_M),
                        }
                        env_active[i] = False
                        ln_h, rn_h = to_native_arm_targets(fr_sub.q.reshape(12), left_names, right_names)
                        hold_l_native[i] = np.asarray(ln_h, dtype=np.float64)
                        hold_r_native[i] = np.asarray(rn_h, dtype=np.float64)
                        post_guard_triggered.append(i)
                        continue
                    for oname in req_objs:
                        obj_z = float(objs_sub[oname][2])
                        c_audit = check_contact_closure_and_retention_guard(
                            fr_sub.object_pad_forces[oname],
                            np.zeros(6, dtype=np.float64),
                            res_sub,
                            prev_bilateral=prev_bilateral_obj[oname][i],
                            cube_z_m=obj_z,
                            prev_cube_z_m=prev_obj_z[oname][i],
                            substep_label=f"{t}.{sub}.{oname}",
                            fail_on_retention_drop=True,
                        )
                        prev_bilateral_obj[oname][i] = (
                            bool(c_audit["left_bilateral"]),
                            bool(c_audit["right_bilateral"]),
                        )
                        prev_obj_z[oname][i] = obj_z
                    closure_checks[i] += 1
                    evaluators[i].update(fr_sub)
                    if supported_sort_relays is not None:
                        try:
                            supported_sort_relays[i].post(t,sub,fr_sub)
                        except ValueError as exc:
                            guard_fail[i]="supported_sort_retention_invalid"
                            guard_detail[i]={"substep":f"{t}.{sub}","error":str(exc)}
                            env_active[i]=False
                            post_guard_triggered.append(i)
                            continue
                    if rec_phase[i]:
                        rec_phase[i][-1] = evaluators[i].phase
                    if evaluators[i].failure is not None:
                        env_active[i] = False
                        ln_h, rn_h = to_native_arm_targets(fr_sub.q.reshape(12), left_names, right_names)
                        hold_l_native[i] = np.asarray(ln_h, dtype=np.float64)
                        hold_r_native[i] = np.asarray(rn_h, dtype=np.float64)
                        if is_physical_evaluator_failure(evaluators[i].failure):
                            guard_fail[i] = str(evaluators[i].failure)
                            guard_detail[i] = {
                                "substep": f"{t}.{sub}",
                                "source": "evaluator",
                                "failure": str(evaluators[i].failure),
                            }
                            post_guard_triggered.append(i)
                    elif sub == int(decimation) - 1 and (t + 1) >= int(trajs_mut[i].shape[0]):
                        # Latch measured q_cur when lane finishes early so siblings never snap it home.
                        ln_h, rn_h = to_native_arm_targets(fr_sub.q.reshape(12), left_names, right_names)
                        hold_l_native[i] = np.asarray(ln_h, dtype=np.float64)
                        hold_r_native[i] = np.asarray(rn_h, dtype=np.float64)
                except GuardViolation as gv:
                    guard_fail[i] = gv.failure_key
                    guard_detail[i] = gv.detail
                    env_active[i] = False
                    post_guard_triggered.append(i)
                    if i in sub_obs:
                        ln_h, rn_h = to_native_arm_targets(sub_obs[i][0].q.reshape(12), left_names, right_names)
                        hold_l_native[i] = np.asarray(ln_h, dtype=np.float64)
                        hold_r_native[i] = np.asarray(rn_h, dtype=np.float64)

            if post_guard_triggered and not allow_sibling_continue_on_guard_failure:
                _abort_remaining_siblings(post_guard_triggered, f"{t}.{sub}")
                wave_aborted = True
                break

        if wave_aborted:
            break
        t += 1

    return {
        "wave_aborted": wave_aborted,
        "env_active": env_active,
        "guard_fail": guard_fail,
        "guard_detail": guard_detail,
        "max_res_n": max_res_n,
        "max_ca_diff": max_ca_diff,
        "torque_checks": torque_checks,
        "closure_checks": closure_checks,
        "rec_q20": rec_q20,
        "rec_qd20": rec_qd20,
        "rec_obj20": rec_obj20,
        "rec_s12": rec_s12,
        "rec_s36": rec_s36,
        "rec_a12": rec_a12,
        "rec_ad12": rec_ad12,
        "rec_phase": rec_phase,
        "rec_ts": rec_ts,
        "rec_applied12": rec_applied12,
        "rec_tick_id": rec_tick_id,
        "reset_held_target_12": reset_held_target_12,
        "reset_settle_substeps_observed": settle_steps_seen,
        "hold_l_native": hold_l_native,
        "hold_r_native": hold_r_native,
        "replan_records": replan_records,
        "phase2_tapes_f64": phase2_tapes_f64,
        "replan_boundary_snapshots": replan_boundary_snapshots,
        "planned_steps": [int(tr.shape[0]) for tr in trajs_mut],
    }


def run_stage1_batched_certification(
    planned_cases: Sequence[Mapping[str, Any]],
    cert_dir: Path,
    *,
    num_envs: int = 4,
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    motor_profile_name: str = "ov_physx_fallback",
    max_control_steps: int = 1050,
    relaxed_max_control_steps: int = 1650,
    settle_ticks: int = 12,
    device: str = "cuda:0",
    max_total_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
    stop_after_quotas: Mapping[str, int] | None = None,
    quota_tight: bool = False,
    allow_sibling_continue_on_guard_failure: bool = False,
    robot_usd_path: str | Path | None = None,
    dual_asset_contract: Mapping[str, Any] | None = None,
    effective_scene_digest: str | None = None,
    job_identity_digest: str | None = None,
    run_request_digest: str | None = None,
    task_id: str = "cube_handover_v1",
    scene_digest: str | None = None,
    embodiment_digest: str | None = None,
    profile_id: str = "canonical_n16_32g",
    source: str = "built_in_synthetic_templates",
    owner_id: str = "two_stage_factory_owner_v1",
    live_viewer: Any = None,
) -> dict[str, Any]:
    """Certify planned trajectories in batches of ``num_envs`` on headless ``ov_physx``."""
    if live_viewer is not None and (num_envs!=1 or len(planned_cases)!=1 or task_id!="cube_handover_v1" or allow_sibling_continue_on_guard_failure):
        raise ValueError("Live viewer is isolated one-world one-handover diagnostic only")
    if not planned_cases:
        raise ValueError("No planned cases supplied to Stage 1 certification")
    # Fail-closed dual-asset verification strictly BEFORE importing torch / Isaac Lab.
    resolved_usd = resolve_robot_usd_path(robot_usd_path, must_exist=True)
    dual_assets = verify_asset_contract(dual_asset_contract, resolved_usd)

    import torch

    from isaaclab.app import launch_simulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

    from bimanual_so101.sim.newton_runtime import (
        _load_realworld_evaluator_cls,
        _to_numpy,
        build_m16_closed_loop_scene_cfg,
    )
    from bimanual_so101.sim.evaluator_bridge import make_frame
    from bimanual_so101.core.home_poses import HomePoseTaskEvaluator

    cert_dir = Path(cert_dir)
    cert_dir.mkdir(parents=True, exist_ok=True)
    n_envs = max(1, int(num_envs))

    clutter_data, specs_by_slot = _build_clutter_meta()
    slot_names = [str(s) for s in CANONICAL_DISTRACTOR_SLOTS if s in specs_by_slot]
    rw_cls = _load_realworld_evaluator_cls()
    if rw_cls is None:
        raise RuntimeError("RealWorldTaskEvaluator could not be loaded from sibling repo")

    t_total0 = time.perf_counter()
    cfg = build_m16_closed_loop_scene_cfg(
        physics_backend="ov_physx",
        renderer_variant="none",
        motor_profile_name=motor_profile_name,
        num_envs=n_envs,
        enable_cameras=False,
        enable_contacts=True,
        environment_profile=environment_profile,
        robot_usd_path=resolved_usd,
    )
    apply_grav = bool(cfg.motor_profile.apply_live_gravity_comp)

    model, calibration_proof = make_calibrated_model(dual_assets, resolved_usd)
    right_base = model.base.copy()
    right_base[0, 3] = 0.25

    launch_args = {"headless": True, "visualizer": "none", "device": str(device), "enable_cameras": False}
    if live_viewer is not None:
        live_viewer.configure(cfg,launch_args)
    peak_vram_mib = 0.0
    ledger: list[dict[str, Any]] = []
    certified_records: list[dict[str, Any]] = []
    accepted_per_cat: dict[str, int] = {}
    batch_timings: list[dict[str, Any]] = []

    def _sample_vram(label: str) -> float | None:
        nonlocal peak_vram_mib
        v = check_vram_budget(max_total_vram_mib, label=label)
        if v is not None and v > peak_vram_mib:
            peak_vram_mib = v
        return v

    def _quotas_met() -> bool:
        if not stop_after_quotas:
            return False
        return all(accepted_per_cat.get(cat, 0) >= int(q) for cat, q in stop_after_quotas.items())

    # Filter cases dynamically per batch when stop_after_quotas is given so we skip surplus cats.
    pending: list[Mapping[str, Any]] = list(planned_cases)

    t_launch0 = time.perf_counter()
    with launch_simulation(cfg, launch_args):
        sim = SimulationContext(cfg.sim)
        scene = InteractiveScene(cfg.scene)
        sim.reset()
        launch_setup_s = time.perf_counter() - t_launch0
        _sample_vram("stage1_after_reset")

        left_arm = scene["left_arm"]
        right_arm = scene["right_arm"]
        left_names = list(left_arm.joint_names)
        right_names = list(right_arm.joint_names)
        left_grip_idx = _resolve_gripper_body_idx(left_arm, "left_arm")
        right_grip_idx = _resolve_gripper_body_idx(right_arm, "right_arm")
        origins_t = scene.env_origins.to(device=scene.device, dtype=torch.float32)
        origins_np = _to_numpy(origins_t).astype(np.float64)
        home_12 = np.asarray(FOLDED_HOME_Q_6 + FOLDED_HOME_Q_6, dtype=np.float64)
        home_l_nat, home_r_nat = to_native_arm_targets(home_12, left_names, right_names)
        home_l_f64 = np.asarray(home_l_nat, dtype=np.float64).reshape(6)
        home_r_f64 = np.asarray(home_r_nat, dtype=np.float64).reshape(6)
        home_l_t = torch.as_tensor(home_l_nat, dtype=torch.float32, device=scene.device).unsqueeze(0).expand(n_envs, 6)
        home_r_t = torch.as_tensor(home_r_nat, dtype=torch.float32, device=scene.device).unsqueeze(0).expand(n_envs, 6)
        zeros_j = torch.zeros((n_envs, 6), dtype=torch.float32, device=scene.device)
        zeros_v6 = torch.zeros((n_envs, 6), dtype=torch.float32, device=scene.device)

        cursor = 0
        batch_idx = 0
        t_rollout_all0 = time.perf_counter()
        while cursor < len(pending) and not _quotas_met():
            batch, cursor = _select_next_certification_batch(
                pending,
                cursor,
                n_envs,
                accepted_per_cat,
                stop_after_quotas,
                quota_tight=bool(quota_tight),
            )
            if not batch:
                break

            b_sz = len(batch)
            t_b0 = time.perf_counter()
            trajs: list[np.ndarray] = []
            cube_init_list: list[np.ndarray] = []
            for case in batch:
                q_traj = np.asarray(np.load(Path(case["npz_path"]))["joint_targets_12d"], dtype=np.float64)
                if q_traj.ndim != 2 or q_traj.shape[1] != 12 or q_traj.shape[0] == 0:
                    raise ValueError(f"Bad trajectory {case['npz_path']}: {q_traj.shape}")
                if q_traj.shape[0] > int(max_control_steps):
                    raise ValueError(
                        f"Case {case['category']} seed={case['seed']} has {q_traj.shape[0]} > {max_control_steps}"
                    )
                trajs.append(q_traj)
                cube_init_list.append(np.asarray(case["cube_pose_xyz_xyzw"], dtype=np.float32))

            # Reset all N_envs simultaneously (unused padding slots hold home & default cube).
            left_arm.write_joint_state_to_sim(home_l_t.clone(), zeros_j.clone())
            right_arm.write_joint_state_to_sim(home_r_t.clone(), zeros_j.clone())
            left_arm.actuators.target_command.set_position_index(value=home_l_t.clone())
            right_arm.actuators.target_command.set_position_index(value=home_r_t.clone())

            cube_poses = np.zeros((n_envs, 7), dtype=np.float32)
            default_cube = np.array([-0.34, -0.04, 0.025, *QUAT_IDENTITY_XYZW], dtype=np.float32)
            for i in range(n_envs):
                cube_poses[i] = cube_init_list[i] if i < b_sz else default_cube
            cp_t = torch.as_tensor(cube_poses, dtype=torch.float32, device=scene.device)
            cp_t[:, :3] += origins_t
            scene["cube"].write_root_link_pose_to_sim(cp_t)
            scene["cube"].write_root_com_velocity_to_sim(zeros_v6.clone())

            for slot in slot_names:
                d_poses = np.zeros((n_envs, 7), dtype=np.float32)
                for i in range(n_envs):
                    pls = (batch[i].get("distractor_placements") or []) if i < b_sz else []
                    pls_map = {str(pl.get("slot_name", "")): pl for pl in pls}
                    pos, quat = _resolve_distractor_pose_local(slot, pls_map, clutter_data, specs_by_slot)
                    d_poses[i, :3] = pos
                    d_poses[i, 3:7] = quat
                dp_t = torch.as_tensor(d_poses, dtype=torch.float32, device=scene.device)
                dp_t[:, :3] += origins_t
                obj = scene[slot]
                obj.write_root_link_pose_to_sim(dp_t)
                obj.write_root_com_velocity_to_sim(zeros_v6.clone())

            scene.write_data_to_sim()
            sim.forward()

            def _snapshot_states() -> tuple[np.ndarray, ...]:
                lq = _to_numpy(left_arm.data.joint_pos).astype(np.float64)
                lqd = _to_numpy(left_arm.data.joint_vel).astype(np.float64)
                leff = _to_numpy(left_arm.data.applied_torque).astype(np.float64)
                lgrav = _to_numpy(left_arm.data.gravity_compensation_forces).astype(np.float64)
                rq = _to_numpy(right_arm.data.joint_pos).astype(np.float64)
                rqd = _to_numpy(right_arm.data.joint_vel).astype(np.float64)
                reff = _to_numpy(right_arm.data.applied_torque).astype(np.float64)
                rgrav = _to_numpy(right_arm.data.gravity_compensation_forces).astype(np.float64)
                return lq, lqd, leff, lgrav, rq, rqd, reff, rgrav

            def _read_cube_local() -> np.ndarray:
                cs = _to_numpy(scene["cube"].data.root_state_w).astype(np.float64)
                cs[:, :3] -= origins_np
                return cs

            def _write_canon_targets(sl: np.ndarray, sr: np.ndarray, sle: np.ndarray, sre: np.ndarray) -> None:
                left_arm.actuators.target_command.set_position_index(
                    value=torch.as_tensor(sl.astype(np.float32), dtype=torch.float32, device=scene.device)
                )
                right_arm.actuators.target_command.set_position_index(
                    value=torch.as_tensor(sr.astype(np.float32), dtype=torch.float32, device=scene.device)
                )
                if apply_grav:
                    left_arm.actuators.target_command.set_effort_index(
                        value=torch.as_tensor(sle.astype(np.float32), dtype=torch.float32, device=scene.device)
                    )
                    right_arm.actuators.target_command.set_effort_index(
                        value=torch.as_tensor(sre.astype(np.float32), dtype=torch.float32, device=scene.device)
                    )
                scene.write_data_to_sim()

            def _read_canon_guard_state() -> dict[str, Any]:
                lq_s, lqd_s, leff_s, lgrav_s, rq_s, rqd_s, reff_s, rgrav_s = _snapshot_states()
                return {
                    "l_q_cur": lq_s,
                    "r_q_cur": rq_s,
                    "l_qd_cur": lqd_s,
                    "r_qd_cur": rqd_s,
                    "l_grav": lgrav_s if apply_grav else np.zeros((n_envs, 6), dtype=np.float64),
                    "r_grav": rgrav_s if apply_grav else np.zeros((n_envs, 6), dtype=np.float64),
                    "l_computed": _to_numpy(left_arm.data.computed_torque).astype(np.float64) if hasattr(left_arm.data, "computed_torque") else None,
                    "r_computed": _to_numpy(right_arm.data.computed_torque).astype(np.float64) if hasattr(right_arm.data, "computed_torque") else None,
                    "l_applied": _to_numpy(left_arm.data.applied_torque).astype(np.float64) if hasattr(left_arm.data, "applied_torque") else leff_s,
                    "r_applied": _to_numpy(right_arm.data.applied_torque).astype(np.float64) if hasattr(right_arm.data, "applied_torque") else reff_s,
                }

            def _step_canon_sim() -> None:
                sim.step(render=False)
                scene.update(1.0 / float(M16_PHYSICS_HZ))

            prev_bilateral: list[tuple[bool, bool]] = [(False, False)] * n_envs
            prev_cube_z: list[float | None] = [None] * n_envs
            guard_fail: list[str | None] = [None] * n_envs
            guard_detail: list[str | None] = [None] * n_envs
            max_res_n: list[float] = [0.0] * n_envs
            max_ca_diff: list[float] = [0.0] * n_envs
            contact_closure_checks: list[int] = [0] * n_envs
            torque_guard_checks: list[int] = [0] * n_envs
            env_active = [True] * b_sz
            hold_l_native = np.tile(home_l_f64[None, :], (n_envs, 1))
            hold_r_native = np.tile(home_r_f64[None, :], (n_envs, 1))
            wave_aborted = False

            def _check_canon_settle_contacts(indices: Sequence[int], settle_i: int) -> tuple[dict[int, Any], dict[int, tuple[str, Any]]]:
                cube_all_s = _read_cube_local()
                cmap_s = exact_contact_frames_batched_ov_physx(scene, list(indices), num_envs=n_envs)
                c_errs: dict[int, tuple[str, Any]] = {}
                for ei in indices:
                    pads, env_load, _contacts, residuals = cmap_s[ei]
                    cube_z = float(cube_all_s[ei, 2])
                    try:
                        c_audit = check_contact_closure_and_retention_guard(
                            pads,
                            env_load,
                            residuals,
                            prev_bilateral=prev_bilateral[ei],
                            cube_z_m=cube_z,
                            prev_cube_z_m=prev_cube_z[ei],
                            substep_label=f"settle_{settle_i}",
                        )
                        prev_bilateral[ei] = (bool(c_audit["left_bilateral"]), bool(c_audit["right_bilateral"]))
                        prev_cube_z[ei] = cube_z
                        max_res_n[ei] = max(max_res_n[ei], float(c_audit["max_residual_n"]))
                    except GuardViolation as exc:
                        c_errs[ei] = (exc.failure_key, exc.detail)
                return {}, c_errs

            # Guarded 12-tick settle @ 60 Hz (pre-step torque, CA revert, wrist camera clearance, contact closure).
            if int(settle_ticks) > 0:
                settle_res = _run_canonical_guarded_reset_settle(
                    num_envs=n_envs,
                    b_sz=b_sz,
                    settle_ticks=int(settle_ticks),
                    l_home_native=home_l_f64,
                    r_home_native=home_r_f64,
                    read_guard_state_fn=_read_canon_guard_state,
                    write_targets_fn=_write_canon_targets,
                    step_sim_fn=_step_canon_sim,
                    read_settle_contacts_fn=_check_canon_settle_contacts,
                    read_wrist_cam_clearance_fn=lambda: _measure_wrist_cam_clearances(
                        left_arm, right_arm, left_grip_idx, right_grip_idx, origins_np, _to_numpy, table_z_m=0.0
                    ),
                    limit_nm=STRICT_EFFORT_LIMIT_NM,
                    kp=EXPECTED_KP,
                    kd=EXPECTED_KD,
                    allow_sibling_continue_on_guard_failure=bool(allow_sibling_continue_on_guard_failure),
                )
                hold_l_native = np.asarray(settle_res["hold_l_native"], dtype=np.float64).copy()
                hold_r_native = np.asarray(settle_res["hold_r_native"], dtype=np.float64).copy()
                real_settle_errs = {i: v for i, v in settle_res["init_guard_errs"].items() if int(i) < b_sz}
                for i, (g_key, g_det) in real_settle_errs.items():
                    guard_fail[int(i)] = str(g_key)
                    guard_detail[int(i)] = str(g_det)
                    env_active[int(i)] = False
                if (real_settle_errs and not allow_sibling_continue_on_guard_failure) or bool(settle_res.get("wave_aborted")):
                    for j in range(b_sz):
                        if env_active[j] and guard_fail[j] is None:
                            guard_fail[j] = "wave_aborted_unproven_multiworld_isolation"
                            guard_detail[j] = f"settle_trigger={sorted(real_settle_errs.keys())}"
                            env_active[j] = False
                    wave_aborted = True

            def _read_distractors_local() -> np.ndarray:
                out = np.zeros((n_envs, len(slot_names), 7), dtype=np.float32)
                for si, slot in enumerate(slot_names):
                    ds = _to_numpy(scene[slot].data.root_state_w).astype(np.float64)
                    ds[:, :3] -= origins_np
                    out[:, si, :3] = ds[:, :3].astype(np.float32)
                    out[:, si, 3:7] = ds[:, 3:7].astype(np.float32)
                return out

            def _make_env_frames(
                indices: Sequence[int],
                held_12_batch: np.ndarray,
                tick_idx: int,
                prev_bilateral: list[tuple[bool, bool]],
                prev_cube_z: list[float | None],
                guard_fail: list[str | None],
                guard_detail: list[str | None],
                max_res_n: list[float],
                contact_closure_checks: list[int],
            ) -> dict[int, Any]:
                lq, lqd, leff, lgrav, rq, rqd, reff, rgrav = _snapshot_states()
                cube_all = _read_cube_local()
                contact_map = exact_contact_frames_batched_ov_physx(scene, indices, num_envs=n_envs)
                frames_out: dict[int, Any] = {}
                for ei in indices:
                    pads, env_load, contacts, residuals = contact_map[ei]
                    cube_z = float(cube_all[ei, 2])
                    try:
                        c_audit = check_contact_closure_and_retention_guard(
                            pads,
                            env_load,
                            residuals,
                            prev_bilateral=prev_bilateral[ei],
                            cube_z_m=cube_z,
                            prev_cube_z_m=prev_cube_z[ei],
                            substep_label=tick_idx,
                        )
                        prev_bilateral[ei] = (bool(c_audit["left_bilateral"]), bool(c_audit["right_bilateral"]))
                        prev_cube_z[ei] = cube_z
                        max_res_n[ei] = max(max_res_n[ei], float(c_audit["max_residual_n"]))
                        contact_closure_checks[ei] += 1
                    except GuardViolation as exc:
                        guard_fail[ei] = exc.failure_key
                        guard_detail[ei] = exc.detail
                    ln_tgt, rn_tgt = to_native_arm_targets(held_12_batch[ei], left_names, right_names)
                    q_c = from_native_arm_state(lq[ei], rq[ei], left_names, right_names)
                    t_c = from_native_arm_state(ln_tgt, rn_tgt, left_names, right_names)
                    tcp = np.stack((model.tcp_pose(q_c[:6]), model.tcp_pose(q_c[6:], right_base)), axis=0)
                    des = np.stack((model.tcp_pose(t_c[:6]), model.tcp_pose(t_c[6:], right_base)), axis=0)
                    wrist = np.stack(
                        (model.fk(q_c[:6])["wrist"][:3, 3], model.fk(q_c[6:], right_base)["wrist"][:3, 3]), axis=0
                    )
                    frames_out[ei] = make_frame(
                        t_s=float(tick_idx) / float(M16_PHYSICS_HZ),
                        cube_xyzw_state=cube_all[ei],
                        left_names=left_names,
                        right_names=right_names,
                        left={"q": lq[ei], "qd": lqd[ei], "target": ln_tgt, "effort": leff[ei], "gravity": lgrav[ei]},
                        right={"q": rq[ei], "qd": rqd[ei], "target": rn_tgt, "effort": reff[ei], "gravity": rgrav[ei]},
                        tcp=tcp,
                        desired_tcp=des,
                        wrist=wrist,
                        pads=pads,
                        environment=env_load,
                        contacts=contacts,
                    )
                return frames_out

            home_batch = np.tile(home_12[None, :], (n_envs, 1))
            evaluators: list[Any] = [
                HomePoseTaskEvaluator(model.limits, model.adjacent, home_pose_preset="folded_home_v1")
                for _ in range(b_sz)
            ]
            rw_evaluators: list[Any] = [
                rw_cls(model.limits, model.adjacent, home_pose_preset="folded_home_v1")
                for _ in range(b_sz)
            ]
            max_lift_dwell_s: list[float] = [0.0] * b_sz
            max_handover_dwell_s: list[float] = [0.0] * b_sz
            max_placement_dwell_s: list[float] = [0.0] * b_sz
            last_frames: dict[int, Any] = {}
            prev_q_meas = [home_12.reshape(12).copy() for _ in range(b_sz)]
            prev_cmd_12 = [home_12.reshape(12).copy() for _ in range(b_sz)]
            reset_held_target_12 = [home_12.reshape(12).copy() for _ in range(b_sz)]

            if not wave_aborted and any(env_active):
                init_idx = [i for i in range(b_sz) if env_active[i]]
                init_frames = _make_env_frames(
                    init_idx,
                    home_batch,
                    0,
                    prev_bilateral,
                    prev_cube_z,
                    guard_fail,
                    guard_detail,
                    max_res_n,
                    contact_closure_checks,
                )
                l_clr0, r_clr0 = _measure_wrist_cam_clearances(
                    left_arm, right_arm, left_grip_idx, right_grip_idx, origins_np, _to_numpy, table_z_m=0.0
                )
                init_failed: list[int] = []
                for i in init_idx:
                    last_frames[i] = init_frames[i]
                    held0_12 = from_native_arm_state(hold_l_native[i], hold_r_native[i], left_names, right_names)
                    reset_held_target_12[i] = held0_12.reshape(12).copy()
                    prev_q_meas[i] = np.asarray(init_frames[i].q, dtype=np.float64).reshape(12).copy()
                    prev_cmd_12[i] = held0_12.reshape(12).copy()
                    if min(float(l_clr0[i]), float(r_clr0[i])) < float(STRICT_WRIST_CAM_CLEARANCE_M):
                        guard_fail[i] = "wrist_camera_clearance_clip"
                        guard_detail[i] = f"l={float(l_clr0[i]):.5f}m,r={float(r_clr0[i]):.5f}m"
                        env_active[i] = False
                        init_failed.append(i)
                        continue
                    c_xyzw = cube_init_list[i]
                    expected_wxyz = tuple(float(v) for v in xyzw_to_wxyz(tuple(float(x) for x in c_xyzw[3:7])))
                    try:
                        evaluators[i].reset(init_frames[i], (float(c_xyzw[0]), float(c_xyzw[1])), expected_quaternion=expected_wxyz)
                        rw_evaluators[i].reset(init_frames[i], (float(c_xyzw[0]), float(c_xyzw[1])), expected_quaternion=expected_wxyz)
                    except Exception as exc:  # noqa: BLE001
                        guard_fail[i] = "invalid_reset"
                        guard_detail[i] = str(exc)
                        env_active[i] = False
                        init_failed.append(i)
                if init_failed and not allow_sibling_continue_on_guard_failure:
                    for j in range(b_sz):
                        if env_active[j] and guard_fail[j] is None:
                            guard_fail[j] = "wave_aborted_unproven_multiworld_isolation"
                            guard_detail[j] = f"reset_trigger={sorted(init_failed)}"
                            env_active[j] = False
                    wave_aborted = True

            # Per-env recording buffers (20 Hz state snapshots + labels).
            rec_q20: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_qd20: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_cube20: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_dist20: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_s12: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_s36: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_a12: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_ad12: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_phase: list[list[str]] = [[] for _ in range(b_sz)]
            rec_ts: list[list[float]] = [[] for _ in range(b_sz)]
            rec_applied12: list[list[np.ndarray]] = [[] for _ in range(b_sz)]
            rec_tick_id: list[list[int]] = [[] for _ in range(b_sz)]

            tick_counter = 0
            t_max = max(tr.shape[0] for tr in trajs)

            # Execute 3 physics substeps @ 60 Hz with pre-write guards and fail-closed stop semantics (DART OFF).
            if not wave_aborted:
                lq_s0, _, _, _, rq_s0, _, _, _ = _snapshot_states()
                for i in range(b_sz):
                    hold_l_native[i] = lq_s0[i].copy()
                    hold_r_native[i] = rq_s0[i].copy()

            for step_idx in range(0 if wave_aborted else t_max):
                active_now = [i for i in range(b_sz) if env_active[i] and step_idx < trajs[i].shape[0]]
                if not active_now:
                    break
                # Capture 20 Hz pre-step snapshot; append ONLY when sub==0 passes guards and executes sim.step().
                cube_snap = _read_cube_local()
                dist_snap = _read_distractors_local()
                cand_l = hold_l_native.copy()
                cand_r = hold_r_native.copy()
                cmd_batch = np.zeros((n_envs, 12), dtype=np.float64)
                for i in range(b_sz):
                    cmd_batch[i] = from_native_arm_state(hold_l_native[i], hold_r_native[i], left_names, right_names)
                for i in range(b_sz, n_envs):
                    cmd_batch[i] = home_12.reshape(12)
                snap_by_i: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = {}
                for i in active_now:
                    cmd_clean = np.asarray(trajs[i][step_idx], dtype=np.float64).reshape(12)
                    cmd_batch[i] = cmd_clean
                    q_m = np.asarray(last_frames[i].q, dtype=np.float64).reshape(12).copy()
                    qd_m = np.asarray(last_frames[i].qd, dtype=np.float64).reshape(12).copy()
                    snap_by_i[i] = (
                        q_m,
                        qd_m,
                        cube_snap[i].astype(np.float32),
                        dist_snap[i].astype(np.float32),
                        np.concatenate((q_m, qd_m, prev_cmd_12[i])).astype(np.float32),
                        cmd_clean,
                        _derive_eval_phase(evaluators[i].flags, rw_evaluators[i].flags),
                    )
                    ln_t, rn_t = to_native_arm_targets(cmd_clean, left_names, right_names)
                    cand_l[i] = np.asarray(ln_t, dtype=np.float64)
                    cand_r[i] = np.asarray(rn_t, dtype=np.float64)

                def _write_canon_targets(sl: np.ndarray, sr: np.ndarray, sle: np.ndarray, sre: np.ndarray) -> None:
                    left_arm.actuators.target_command.set_position_index(
                        value=torch.as_tensor(sl.astype(np.float32), dtype=torch.float32, device=scene.device)
                    )
                    right_arm.actuators.target_command.set_position_index(
                        value=torch.as_tensor(sr.astype(np.float32), dtype=torch.float32, device=scene.device)
                    )
                    if apply_grav:
                        left_arm.actuators.target_command.set_effort_index(
                            value=torch.as_tensor(sle.astype(np.float32), dtype=torch.float32, device=scene.device)
                        )
                        right_arm.actuators.target_command.set_effort_index(
                            value=torch.as_tensor(sre.astype(np.float32), dtype=torch.float32, device=scene.device)
                        )
                    scene.write_data_to_sim()

                for sub_i in range(M16_DECIMATION):
                    sub_active = [i for i in active_now if env_active[i]]
                    if not sub_active:
                        break
                    lq_p, lqd_p, _, lgrav_p, rq_p, rqd_p, _, rgrav_p = _snapshot_states()
                    l_grav_chk = lgrav_p if apply_grav else np.zeros((n_envs, 6), dtype=np.float64)
                    r_grav_chk = rgrav_p if apply_grav else np.zeros((n_envs, 6), dtype=np.float64)
                    for i in range(b_sz):
                        if i not in sub_active:
                            cand_l[i] = hold_l_native[i]
                            cand_r[i] = hold_r_native[i]
                    pre = resolve_safe_step_targets_and_prestep_guards(
                        l_targets_f64=cand_l,
                        r_targets_f64=cand_r,
                        l_q_cur=lq_p,
                        r_q_cur=rq_p,
                        l_qd_cur=lqd_p,
                        r_qd_cur=rqd_p,
                        l_grav=l_grav_chk,
                        r_grav=r_grav_chk,
                        sub_active=sub_active,
                        substep_label=tick_counter,
                        active_mask=[i in sub_active for i in range(n_envs)],
                        l_home_native=home_l_f64,
                        r_home_native=home_r_f64,
                        limit_nm=STRICT_EFFORT_LIMIT_NM,
                        kp=EXPECTED_KP,
                        kd=EXPECTED_KD,
                    )
                    safe_l_out = np.asarray(pre["safe_l_targets"], dtype=np.float64).copy()
                    safe_r_out = np.asarray(pre["safe_r_targets"], dtype=np.float64).copy()
                    safe_le_out = np.asarray(pre["safe_l_efforts"], dtype=np.float64).copy() if apply_grav else np.zeros((n_envs, 6), dtype=np.float64)
                    safe_re_out = np.asarray(pre["safe_r_efforts"], dtype=np.float64).copy() if apply_grav else np.zeros((n_envs, 6), dtype=np.float64)
                    for i in range(b_sz):
                        if i not in sub_active:
                            safe_l_out[i] = hold_l_native[i]
                            safe_r_out[i] = hold_r_native[i]
                    if pre["prestep_guard_failed"]:
                        for i, (g_key, g_det) in pre["prestep_guard_failed"].items():
                            guard_fail[i] = str(g_key)
                            guard_detail[i] = dict(g_det) if isinstance(g_det, Mapping) else str(g_det)
                            env_active[i] = False
                            hold_l_native[i] = lq_p[i].copy()
                            hold_r_native[i] = rq_p[i].copy()
                        if (not allow_sibling_continue_on_guard_failure) or (not pre["should_step_sim"]):
                            if not allow_sibling_continue_on_guard_failure:
                                for j in range(b_sz):
                                    if env_active[j] and guard_fail[j] is None:
                                        guard_fail[j] = "wave_aborted_unproven_multiworld_isolation"
                                        guard_detail[j] = f"trigger={sorted(pre['prestep_guard_failed'].keys())}"
                                        env_active[j] = False
                            wave_aborted = True
                            break

                    _write_canon_targets(safe_l_out, safe_r_out, safe_le_out, safe_re_out)

                    l_comp = _to_numpy(left_arm.data.computed_torque).astype(np.float64) if hasattr(left_arm.data, "computed_torque") else None
                    r_comp = _to_numpy(right_arm.data.computed_torque).astype(np.float64) if hasattr(right_arm.data, "computed_torque") else None
                    l_app = _to_numpy(left_arm.data.applied_torque).astype(np.float64) if hasattr(left_arm.data, "applied_torque") else None
                    r_app = _to_numpy(right_arm.data.applied_torque).astype(np.float64) if hasattr(right_arm.data, "applied_torque") else None
                    lq_pw, _, _, _, rq_pw, _, _, _ = _snapshot_states()
                    ca_failed: dict[int, tuple[str, Any]] = {}
                    still_after_ca: list[int] = []
                    ca_out_l = safe_l_out.copy()
                    ca_out_r = safe_r_out.copy()
                    ca_out_le = safe_le_out.copy()
                    ca_out_re = safe_re_out.copy()
                    for i in pre["remaining_active"]:
                        sub_ran = bool(apply_grav)
                        sub_ok = True
                        for arm_i, ct_all, ap_all in ((0, l_comp, l_app), (1, r_comp, r_app)):
                            if ct_all is not None and ap_all is not None:
                                sub_ran = True
                                try:
                                    _, ca_diff = check_computed_vs_applied_guard(
                                        ct_all[i],
                                        ap_all[i],
                                        limit_nm=STRICT_EFFORT_LIMIT_NM,
                                        tol_nm=COMPUTED_VS_APPLIED_TOL_NM,
                                        substep_label=tick_counter,
                                        arm_idx=arm_i,
                                    )
                                    max_ca_diff[i] = max(max_ca_diff[i], ca_diff)
                                except GuardViolation as exc:
                                    ca_failed[i] = (exc.failure_key, exc.detail)
                                    sub_ok = False
                                    break
                        if sub_ok:
                            if sub_ran:
                                torque_guard_checks[i] += 1
                            still_after_ca.append(i)
                        else:
                            ca_out_l[i] = lq_pw[i].copy()
                            ca_out_r[i] = rq_pw[i].copy()
                            ca_out_le[i] = 0.0
                            ca_out_re[i] = 0.0
                    if ca_failed:
                        for i, (g_key, g_det) in ca_failed.items():
                            guard_fail[i] = str(g_key)
                            guard_detail[i] = dict(g_det) if isinstance(g_det, Mapping) else str(g_det)
                            env_active[i] = False
                            hold_l_native[i] = lq_pw[i].copy()
                            hold_r_native[i] = rq_pw[i].copy()
                        if (not allow_sibling_continue_on_guard_failure) or (not still_after_ca):
                            rev_l = ca_out_l.copy()
                            rev_r = ca_out_r.copy()
                            for j in pre["remaining_active"]:
                                rev_l[j] = lq_pw[j].copy()
                                rev_r[j] = rq_pw[j].copy()
                            _write_canon_targets(rev_l, rev_r, np.zeros((n_envs, 6), dtype=np.float64), np.zeros((n_envs, 6), dtype=np.float64))
                            if not allow_sibling_continue_on_guard_failure:
                                for j in range(b_sz):
                                    if env_active[j] and guard_fail[j] is None:
                                        guard_fail[j] = "wave_aborted_unproven_multiworld_isolation"
                                        guard_detail[j] = f"trigger={sorted(ca_failed.keys())}"
                                        env_active[j] = False
                            wave_aborted = True
                            break
                        _write_canon_targets(ca_out_l, ca_out_r, ca_out_le, ca_out_re)

                    sim.step(render=False)
                    scene.update(1.0 / float(M16_PHYSICS_HZ))
                    tick_counter += 1
                    if sub_i == 0:
                        for i in still_after_ca:
                            q_m, qd_m, c_s, d_s, s36_m, cmd_clean, ph0 = snap_by_i[i]
                            rec_q20[i].append(q_m.astype(np.float32))
                            rec_qd20[i].append(qd_m.astype(np.float32))
                            rec_cube20[i].append(c_s)
                            rec_dist20[i].append(d_s)
                            rec_s12[i].append(q_m.astype(np.float32))
                            rec_s36[i].append(s36_m)
                            rec_a12[i].append(cmd_clean.astype(np.float32))
                            rec_ad12[i].append((cmd_clean - prev_q_meas[i]).astype(np.float32))
                            rec_phase[i].append(ph0)
                            rec_ts[i].append(float(step_idx) / float(M16_CONTROL_HZ))
                            applied12 = from_native_arm_state(ca_out_l[i], ca_out_r[i], left_names, right_names)
                            rec_applied12[i].append(applied12.astype(np.float32))
                            rec_tick_id[i].append(int(step_idx))
                            prev_q_meas[i] = q_m
                            prev_cmd_12[i] = applied12.copy()

                    step_frames = _make_env_frames(
                        still_after_ca,
                        cmd_batch,
                        tick_counter,
                        prev_bilateral,
                        prev_cube_z,
                        guard_fail,
                        guard_detail,
                        max_res_n,
                        contact_closure_checks,
                    )
                    l_clr, r_clr = _measure_wrist_cam_clearances(
                        left_arm, right_arm, left_grip_idx, right_grip_idx, origins_np, _to_numpy, table_z_m=0.0
                    )
                    post_guard_trig: list[int] = []
                    for i in still_after_ca:
                        fr = step_frames[i]
                        last_frames[i] = fr
                        if min(float(l_clr[i]), float(r_clr[i])) < float(STRICT_WRIST_CAM_CLEARANCE_M):
                            guard_fail[i] = "wrist_camera_clearance_clip"
                            guard_detail[i] = f"l={float(l_clr[i]):.5f}m,r={float(r_clr[i]):.5f}m"
                            env_active[i] = False
                            ln_h, rn_h = to_native_arm_targets(fr.q.reshape(12), left_names, right_names)
                            hold_l_native[i] = np.asarray(ln_h, dtype=np.float64)
                            hold_r_native[i] = np.asarray(rn_h, dtype=np.float64)
                            post_guard_trig.append(i)
                            continue
                        if guard_fail[i] is not None:
                            env_active[i] = False
                            ln_h, rn_h = to_native_arm_targets(fr.q.reshape(12), left_names, right_names)
                            hold_l_native[i] = np.asarray(ln_h, dtype=np.float64)
                            hold_r_native[i] = np.asarray(rn_h, dtype=np.float64)
                            post_guard_trig.append(i)
                            continue
                        evaluators[i].update(fr)
                        rw_evaluators[i].update(fr)
                        ev_d = getattr(evaluators[i], "dwell", {}) or {}
                        max_lift_dwell_s[i] = max(max_lift_dwell_s[i], float(ev_d.get("lift", 0.0)))
                        max_handover_dwell_s[i] = max(max_handover_dwell_s[i], float(ev_d.get("handover", 0.0)))
                        max_placement_dwell_s[i] = max(max_placement_dwell_s[i], float(ev_d.get("placement", 0.0)))
                        if rec_phase[i]:
                            rec_phase[i][-1] = _derive_eval_phase(evaluators[i].flags, rw_evaluators[i].flags)
                        if evaluators[i].failure is not None:
                            env_active[i] = False
                            ln_h, rn_h = to_native_arm_targets(fr.q.reshape(12), left_names, right_names)
                            hold_l_native[i] = np.asarray(ln_h, dtype=np.float64)
                            hold_r_native[i] = np.asarray(rn_h, dtype=np.float64)
                            if is_physical_evaluator_failure(evaluators[i].failure):
                                guard_fail[i] = str(evaluators[i].failure)
                                guard_detail[i] = f"source=evaluator,substep={tick_counter},failure={evaluators[i].failure}"
                                post_guard_trig.append(i)
                        elif sub_i == M16_DECIMATION - 1 and (step_idx + 1) >= trajs[i].shape[0]:
                            ln_h, rn_h = to_native_arm_targets(fr.q.reshape(12), left_names, right_names)
                            hold_l_native[i] = np.asarray(ln_h, dtype=np.float64)
                            hold_r_native[i] = np.asarray(rn_h, dtype=np.float64)
                    if post_guard_trig and not allow_sibling_continue_on_guard_failure:
                        for j in range(b_sz):
                            if env_active[j] and guard_fail[j] is None:
                                guard_fail[j] = "wave_aborted_unproven_multiworld_isolation"
                                guard_detail[j] = f"trigger={sorted(post_guard_trig)}"
                                env_active[j] = False
                        wave_aborted = True
                        break
                    if live_viewer is not None and sub_i==M16_DECIMATION-1 and not wave_aborted:
                        # After all original physical guards: rendering only, never sim.step,
                        # no command writes, no label changes and no policy camera inputs.
                        q_live=from_native_arm_state(_to_numpy(left_arm.data.joint_pos)[0],_to_numpy(right_arm.data.joint_pos)[0],left_names,right_names)
                        live_viewer.on_control(sim,step_idx,q_live)
                if wave_aborted:
                    break

            batch_wall_s = time.perf_counter() - t_b0
            vram_now = _sample_vram(f"stage1_batch_{batch_idx}")
            batch_accepted = 0
            for i, case in enumerate(batch):
                steps_exec = len(rec_a12[i])
                ev = evaluators[i]
                rw = rw_evaluators[i]
                guard_ok = guard_fail[i] is None
                strict_passed = bool(
                    steps_exec > 0
                    and steps_exec <= int(max_control_steps)
                    and guard_ok
                    and ev.success
                    and ev.failure is None
                )
                relaxed_passed = bool(
                    steps_exec > 0
                    and steps_exec <= int(relaxed_max_control_steps)
                    and guard_ok
                    and rw.flags.get("basket_settled", False)
                    and rw.failure is None
                )
                accepted = bool(strict_passed and relaxed_passed)
                cert_npz_path: str | None = None
                cert_npz_sha256: str | None = None
                if accepted:
                    cat = str(case["category"])
                    seed = int(case["seed"])
                    cert_npz = cert_dir / f"{cat}_seed{seed}_cert.npz"
                    np.savez_compressed(
                        cert_npz,
                        q_20hz=np.asarray(rec_q20[i], dtype=np.float32),
                        qd_20hz=np.asarray(rec_qd20[i], dtype=np.float32),
                        cube_20hz_xyzw=np.asarray(rec_cube20[i], dtype=np.float32),
                        distractors_20hz_xyzw=np.asarray(rec_dist20[i], dtype=np.float32),
                        distractor_slot_names=np.asarray(slot_names),
                        states_12=np.asarray(rec_s12[i], dtype=np.float32),
                        states_36=np.asarray(rec_s36[i], dtype=np.float32),
                        actions_12=np.asarray(rec_a12[i], dtype=np.float32),
                        actions_delta_12=np.asarray(rec_ad12[i], dtype=np.float32),
                        reset_held_target_12=np.asarray(reset_held_target_12[i], dtype=np.float32),
                        applied_targets_12=np.asarray(rec_applied12[i], dtype=np.float32),
                        requested_actions_12=np.asarray(rec_a12[i], dtype=np.float32),
                        control_tick_ids=np.asarray(rec_tick_id[i], dtype=np.int64),
                        phases=np.asarray(rec_phase[i]),
                        timestamps=np.asarray(rec_ts[i], dtype=np.float32),
                    )
                    cert_npz_path = str(cert_npz)
                    cert_npz_sha256 = sha256_file(cert_npz)
                    batch_accepted += 1
                    accepted_per_cat[cat] = accepted_per_cat.get(cat, 0) + 1
                    certified_records.append(
                        {
                            "category": cat,
                            "seed": seed,
                            "cert_npz_path": cert_npz_path,
                            "cert_npz_sha256": cert_npz_sha256,
                            "steps_executed": steps_exec,
                            "planned_steps": int(trajs[i].shape[0]),
                            "cube_dx_m": case.get("cube_dx_m"),
                            "cube_dy_m": case.get("cube_dy_m"),
                            "cube_yaw_deg": case.get("cube_yaw_deg"),
                            "dart_applied_ticks": 0,
                        }
                    )
                ledger.append(
                    {
                        "category": str(case["category"]),
                        "seed": int(case["seed"]),
                        "batch_idx": batch_idx,
                        "env_slot": i,
                        "accepted": accepted,
                        "strict_passed": strict_passed,
                        "relaxed_passed": relaxed_passed,
                        "strict_failure": ev.failure,
                        "relaxed_failure": rw.failure,
                        "guard_failure": guard_fail[i],
                        "guard_detail": guard_detail[i],
                        "row_guard_outcome": "pass" if guard_ok else "fail",
                        "contact_closure_verified": bool(guard_ok and contact_closure_checks[i] >= steps_exec * M16_DECIMATION),
                        "contact_closure_substeps_checked": int(contact_closure_checks[i]),
                        "torque_guard_substeps_checked": int(torque_guard_checks[i]),
                        "max_contact_residual_n": round(float(max_res_n[i]), 6),
                        "max_computed_minus_applied_torque_nm": float(max_ca_diff[i]),
                        "steps_executed": steps_exec,
                        "planned_steps": int(trajs[i].shape[0]),
                        "dart_applied_ticks": 0,
                        "cert_npz_path": cert_npz_path,
                        "cert_npz_sha256": cert_npz_sha256,
                        "strict_flags": {k: bool(v) for k, v in (getattr(ev, "flags", {}) or {}).items()},
                        "relaxed_flags": {k: bool(v) for k, v in (getattr(rw, "flags", {}) or {}).items()},
                        "evaluator_summary": {
                            "strict_reset_verified": bool(getattr(ev, "reset_verified", False)),
                            "relaxed_reset_verified": bool(getattr(rw, "reset_verified", False)),
                            "final_contained_in_bin": bool(getattr(rw, "final_contained_in_bin", False)),
                            "final_no_pad": bool(getattr(rw, "final_no_pad", False)),
                            "terminal_phase": rec_phase[i][-1] if rec_phase[i] else "approach",
                            "elapsed_s": float(getattr(ev, "elapsed_s", 0.0)),
                            "max_lift_dwell_s": float(max_lift_dwell_s[i]),
                            "max_handover_dwell_s": float(max_handover_dwell_s[i]),
                            "max_placement_dwell_s": float(max_placement_dwell_s[i]),
                            "max_basket_settle_ticks": int(getattr(rw, "max_basket_settle_ticks", 0)),
                            "max_retreat_dwell_ticks": int(getattr(rw, "max_retreat_dwell_ticks", 0)),
                        },
                    }
                )
            batch_timings.append(
                _build_stage1_batch_timing_row(
                    batch_idx=batch_idx,
                    batch_size=b_sz,
                    accepted=batch_accepted,
                    t_max=t_max,
                    wall_s=batch_wall_s,
                    total_vram_mib=vram_now,
                )
            )
            batch_idx += 1

        rollout_all_s = time.perf_counter() - t_rollout_all0
        if live_viewer is not None:
            live_viewer.finish()

    total_wall_s = time.perf_counter() - t_total0
    if scene_digest is None:
        from bimanual_so101.factory.tasks.cube_handover import build_cube_handover_task_spec

        scene_digest = build_cube_handover_task_spec().scene_spec.spec_digest()
    if embodiment_digest is None:
        from bimanual_so101.factory.contracts import canonical_so101_embodiment

        embodiment_digest = canonical_so101_embodiment().spec_digest()
    robot_usd_sha = sha256_file(resolved_usd)
    result = {
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "stage": "stage1_batched_cert",
        "environment_profile": environment_profile,
        "motor_profile": motor_profile_name,
        "num_envs": n_envs,
        "provenance": {
            "task_id": str(task_id),
            "scene_digest": str(scene_digest),
            "effective_scene_digest": effective_scene_digest,
            "job_identity_digest": job_identity_digest,
            "run_request_digest": run_request_digest,
            "embodiment_digest": str(embodiment_digest),
            "calibration_id": "so101_new_calib_v1_rad",
            "environment_profile": str(environment_profile),
            "motor_profile": str(motor_profile_name),
            "profile_id": str(profile_id),
            "source": str(source),
            "owner": str(owner_id),
            "robot_usd_sha256": robot_usd_sha,
            "dual_asset_contract": dual_assets,
            "dual_asset_contract_digest": dual_asset_contract_digest(dual_assets),
            "analytical_calibration_proof": calibration_proof,
            "quota_tight": bool(quota_tight),
            "allow_sibling_continue_on_guard_failure": bool(allow_sibling_continue_on_guard_failure),
            "control_hz": int(M16_CONTROL_HZ),
            "physics_hz": int(M16_PHYSICS_HZ),
        },
        "control_evidence": {
            "control_hz": int(M16_CONTROL_HZ),
            "physics_hz": int(M16_PHYSICS_HZ),
            "decimation": int(M16_DECIMATION),
            "strict_effort_limit_nm": float(STRICT_EFFORT_LIMIT_NM),
            "kp": float(EXPECTED_KP),
            "kd": float(EXPECTED_KD),
            "computed_minus_applied_tol_nm": float(COMPUTED_VS_APPLIED_TOL_NM),
            "guarded_reset_settle": True,
            "settle_ticks": int(settle_ticks),
        },
        "attempted_count": len(ledger),
        "accepted_count": len(certified_records),
        "rejected_count": len(ledger) - len(certified_records),
        "accepted_per_cat": accepted_per_cat,
        "peak_total_vram_mib": round(peak_vram_mib, 1),
        "timing": {
            "launch_setup_s": round(launch_setup_s, 3),
            "rollout_all_s": round(rollout_all_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "accepted_demos_per_min_stage1": (
                round(60.0 * len(certified_records) / total_wall_s, 3) if total_wall_s > 0 else 0.0
            ),
            "batch_timings": batch_timings,
        },
        "certified_records": certified_records,
        "ledger": ledger,
    }
    receipt_path = cert_dir / "stage1_cert_receipt.json"
    tmp_receipt = receipt_path.with_suffix(".json.tmp")
    tmp_receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp_receipt.replace(receipt_path)
    return result


# ---------------------------------------------------------------------------
# Stage 2: Batched N_r-env state-aligned OVRTX RTPT render + unified v3 export
# ---------------------------------------------------------------------------



def _write_contract_json(path: Path, contract: BimanualM16TaskContract) -> None:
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
    doc = {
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def verify_and_write_stage2_causal36_receipt(
    *,
    ds_root: Path,
    out_dir: Path,
    certified_records: Sequence[Mapping[str, Any]],
    ep_provenance: Sequence[Mapping[str, Any]],
    contract: BimanualM16TaskContract,
    resolve_base: Path | None = None,
    camera_frame_counts_by_ep: Mapping[int, Mapping[str, int]] | None = None,
    expected_fps: int = 20,
) -> tuple[dict[str, Any], str]:
    """Enforce source-bound causal 36D validation before promoting Stage 2 export manifests."""
    from .clean100_manifest import verify_stage2_causal_36d_export

    rec_by_key = {(str(r["category"]), int(r["seed"])): r for r in certified_records}
    source_episodes: list[dict[str, Any]] = []
    for prov in sorted(ep_provenance, key=lambda p: int(p["episode_index"])):
        ep_idx = int(prov["episode_index"])
        key = (str(prov["category"]), int(prov["seed"]))
        rec = rec_by_key.get(key)
        if rec is None:
            raise RuntimeError(f"Missing certified_records entry for episode {ep_idx} ({key})")
        raw_p = Path(str(rec.get("cert_npz_path", "")))
        npz_path = (raw_p if raw_p.is_absolute() or resolve_base is None else (resolve_base / raw_p)).resolve()
        if not npz_path.is_file():
            raise RuntimeError(f"Missing certified NPZ for causal 36D gate: {npz_path}")
        actual_sha = sha256_file(npz_path)
        expected_sha = str(rec.get("cert_npz_sha256") or "").lower()
        if expected_sha and actual_sha != expected_sha:
            raise RuntimeError(
                f"Certified NPZ SHA-256 changed before Stage 2 causal 36D gate: {actual_sha} != {expected_sha}"
            )
        with np.load(npz_path, allow_pickle=False) as d:
            files = set(d.files)
            reset_tgt = np.asarray(d["reset_held_target_12"], dtype=np.float64) if "reset_held_target_12" in files else None
            applied = np.asarray(d["applied_targets_12"], dtype=np.float64) if "applied_targets_12" in files else None
            req_act = (
                np.asarray(d["requested_actions_12"], dtype=np.float64)
                if "requested_actions_12" in files
                else (np.asarray(d["actions_12"], dtype=np.float64) if "actions_12" in files else None)
            )
            q_src = np.asarray(d["q_20hz"], dtype=np.float64) if "q_20hz" in files else None
            qd_src = np.asarray(d["qd_20hz"], dtype=np.float64) if "qd_20hz" in files else None
            ticks = np.asarray(d["control_tick_ids"], dtype=np.int64) if "control_tick_ids" in files else None
            ts_src = np.asarray(d["timestamps"], dtype=np.float64) if "timestamps" in files else None
        source_episodes.append(
            {
                "episode_index": ep_idx,
                "cert_npz_sha256": expected_sha or actual_sha,
                "steps_executed": int(prov["steps_executed"]),
                "guard_interrupted": bool(rec.get("guard_failure") not in (None, "")),
                "reset_held_target_12": reset_tgt,
                "applied_targets_12": applied,
                "requested_actions_12": req_act,
                "q_20hz": q_src,
                "qd_20hz": qd_src,
                "control_tick_ids": ticks,
                "timestamps": ts_src,
                "joint_order": list(contract.joint_order),
                "action_representation": "absolute_q_target_rad",
                "camera_frame_counts": (
                    dict(camera_frame_counts_by_ep[ep_idx])
                    if camera_frame_counts_by_ep and ep_idx in camera_frame_counts_by_ep
                    else None
                ),
            }
        )

    receipt = verify_stage2_causal_36d_export(
        ds_root,
        source_episodes,
        expected_fps=int(expected_fps),
        expected_joint_order=list(contract.joint_order),
        expected_action_representation="absolute_q_target_rad",
    )
    if not receipt["ok"]:
        raise RuntimeError(
            f"Stage 2 causal 36D gate HOLD (export not promoted): {receipt['errors'][:6]}"
        )
    receipt_path = out_dir / "stage2_causal_36d_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt, sha256_file(receipt_path)


def _build_stage1_batch_timing_row(
    *,
    batch_idx: int,
    batch_size: int,
    accepted: int,
    t_max: int,
    wall_s: float,
    total_vram_mib: float | None,
) -> dict[str, Any]:
    return {
        "batch_idx": int(batch_idx),
        "batch_size": int(batch_size),
        "accepted": int(accepted),
        "t_max": int(t_max),
        "wall_s": round(float(wall_s), 3),
        "total_vram_mib": total_vram_mib,
    }


def _build_legacy_stage2_task_meta(
    *,
    task_id: str,
    contract: BimanualM16TaskContract,
    cfg: Any,
    height: int,
    width: int,
    renderer_variant: str,
    inter_env_checks: int,
    min_inter_env_mae_seen: float,
) -> dict[str, Any]:
    raw_custom_poses = getattr(cfg, "custom_camera_poses", None)
    return {
        "task_id": str(task_id),
        "task_prompt": contract.task_prompt,
        "resolution_hw": [int(height), int(width)],
        "renderer_variant": str(renderer_variant),
        "arm_layout_preset": str(getattr(cfg, "arm_layout_preset", None) or DEFAULT_ARM_LAYOUT_NAME),
        "home_pose_preset": contract.home_pose_preset,
        "overview_camera_preset": contract.camera_rig.overview.preset_id,
        "custom_camera_poses": {k: dict(v) for k, v in (raw_custom_poses or {}).items()},
        "inter_env_checks": int(inter_env_checks),
        "min_inter_env_mae": round(float(min_inter_env_mae_seen), 3) if inter_env_checks > 0 else None,
    }


def run_stage2_batched_render_and_export(
    certified_records: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    num_envs: int = 4,
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    motor_profile_name: str = "ov_physx_fallback",
    renderer_variant: str = "ovrtx_pathtraced",
    render_warmup_frames: int = 8,
    max_readback_err: float = 1e-5,
    min_frame_luma: float = 25.0,
    min_frame_std: float = 5.0,
    min_inter_env_mae: float = 1.0,
    stats_samples_per_ep: int = 4,
    device: str = "cuda:0",
    max_total_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
    seed_ledger: Sequence[Mapping[str, Any]] | None = None,
    verify_ffprobe: bool = True,
    compute_sha256: bool = True,
    robot_usd_path: str | Path | None = None,
    dual_asset_contract: Mapping[str, Any] | None = None,
    stage1_receipt_path: str | Path | None = None,
    owner_receipt_path: str | Path | None = None,
    expected_profile_id: str | None = None,
    expected_scene_digest: str | None = None,
    expected_embodiment_digest: str | None = None,
    expected_calibration_id: str | None = None,
    expected_effective_scene_digest: str | None = None,
    expected_job_identity_digest: str | None = None,
    expected_stage1_receipt_sha256: str | None = None,
    expected_stage1_run_request_digest: str | None = None,
    stage2_run_request_digest: str | None = None,
    expected_run_request_digest: str | None = None,
    expected_job_spec_digest: str | None = None,
    scene_overrides: Mapping[str, Any] | None = None,
    allow_noncanonical_robot_usd: bool = False,
    task_id: str = "cube_handover_v1",
    allow_seed_pools: Sequence[str] | None = None,
    vectorized_pose_pack: bool = False,
    pack_waves_by_length: bool = False,
    encode_queue_depth: int = 0,
    ffmpeg_threads: int | None = None,
) -> dict[str, Any]:
    """Render certified 20 Hz trajectories with batched ``OVRTX RTPT`` and finalize unified v3.0."""
    # Enforce strict Stage 1 certification, actual USD bytes, and owner provenance purely on CPU BEFORE importing torch/isaaclab.
    if type(encode_queue_depth) is not int or not (0 <= encode_queue_depth <= 64):
        raise ValueError(f"encode_queue_depth must be strict int in [0, 64], got {encode_queue_depth!r}")
    if ffmpeg_threads is not None and (type(ffmpeg_threads) is not int or ffmpeg_threads < 1):
        raise ValueError(f"ffmpeg_threads must be strict int >= 1 or None, got {ffmpeg_threads!r}")
    from bimanual_so101.factory.contracts import canonical_so101_embodiment
    from bimanual_so101.factory.profiles import CANONICAL_CALIBRATION_ID, validate_stage1_cert_gate
    from bimanual_so101.factory.tasks.cube_handover import build_cube_handover_task_spec

    if stage1_receipt_path is None:
        raise ValueError(
            "Direct Stage 2 dispatch requires stage1_receipt_path (unverified records without a Stage 1 v2 receipt are refused)"
        )
    if robot_usd_path is None:
        raise ValueError(
            "Direct Stage 2 dispatch requires robot_usd_path so actual USD file bytes can be bound to Stage 1 provenance"
        )
    resolved_usd = resolve_robot_usd_path(robot_usd_path, must_exist=True)
    receipt_p = Path(stage1_receipt_path).expanduser().resolve()
    if owner_receipt_path is not None:
        resolved_owner = Path(owner_receipt_path).expanduser().resolve()
    else:
        cand_prov = receipt_p.parent.parent / "stage1_owner_provenance.json"
        cand_own = receipt_p.parent.parent / "owner_receipt.json"
        if cand_prov.is_file():
            resolved_owner = cand_prov
        elif cand_own.is_file():
            resolved_owner = cand_own
        else:
            raise ValueError(
                "Direct Stage 2 dispatch requires owner_receipt_path (no stage1_owner_provenance.json or owner_receipt.json found)"
            )

    exp_s1_rr = expected_stage1_run_request_digest or expected_run_request_digest
    exp_scene = expected_scene_digest or build_cube_handover_task_spec().scene_spec.spec_digest()
    exp_emb = expected_embodiment_digest or canonical_so101_embodiment().spec_digest()
    gate_res = validate_stage1_cert_gate(
        receipt_p,
        expected_task_id=task_id,
        expected_scene_digest=exp_scene,
        expected_embodiment_digest=exp_emb,
        expected_calibration_id=expected_calibration_id or CANONICAL_CALIBRATION_ID,
        expected_motor_profile=motor_profile_name,
        expected_profile_id=expected_profile_id,
        expected_environment_profile=environment_profile,
        robot_usd_path=resolved_usd,
        owner_receipt_path=resolved_owner,
        allow_seed_pools=allow_seed_pools,
        require_robot_usd_sha=True,
        require_owner_provenance=True,
        allow_noncanonical_robot_usd=bool(allow_noncanonical_robot_usd),
        expected_effective_scene_digest=expected_effective_scene_digest,
        expected_job_identity_digest=expected_job_identity_digest,
        expected_receipt_sha256=expected_stage1_receipt_sha256,
        expected_run_request_digest=exp_s1_rr,
        expected_job_spec_digest=expected_job_spec_digest,
    )
    if gate_res.get("ready_for_stage2_render") is not True:
        raise ValueError(
            f"Stage 1 gate refused live Stage 2 render (gate_status={gate_res.get('gate_status')!r})"
        )

    # Bind passed certified_records (and seed_ledger if supplied) strictly to the validated receipt.
    receipt_dir = receipt_p.parent

    def _norm_rec_tuple(recs: Sequence[Mapping[str, Any]], *, resolve_base: Path | None) -> list[tuple[str, int, str, str, int]]:
        out = []
        for r in recs:
            raw_p = Path(str(r.get("cert_npz_path", "")))
            res_p = (raw_p if raw_p.is_absolute() or resolve_base is None else (resolve_base / raw_p)).resolve()
            out.append((str(r.get("category", "")), int(r.get("seed", -1)), str(res_p), str(r.get("cert_npz_sha256", "")), int(r.get("steps_executed", -1))))
        return sorted(out)

    expected_tuples = _norm_rec_tuple(gate_res["certified_records"], resolve_base=receipt_dir)
    passed_tuples = _norm_rec_tuple(certified_records, resolve_base=receipt_dir)
    if passed_tuples != expected_tuples:
        raise ValueError(
            "Stage 2 certified_records do not match the validated stage1_receipt_path contents (swap/forgery refused)"
        )
    if seed_ledger is not None:
        if list(seed_ledger) != list(gate_res["ledger"]):
            raise ValueError(
                "Stage 2 seed_ledger does not match the validated stage1_receipt_path ledger (swap/forgery refused)"
            )

    dual_assets = check_stage1_dual_evidence(receipt_p, resolved_owner, dual_asset_contract, resolved_usd)

    import torch

    from isaaclab.app import launch_simulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

    from bimanual_so101.sim.newton_runtime import _to_numpy, build_m16_closed_loop_scene_cfg

    out_dir = Path(out_dir)
    ds_root = out_dir / "lerobot_v3_dataset"
    ds_root.mkdir(parents=True, exist_ok=True)
    n_envs = max(1, int(num_envs))
    contract = build_contract_for_profile(environment_profile)
    h, w = int(M16_IMAGE_HW[0]), int(M16_IMAGE_HW[1])
    eff_ffmpeg_threads = int(ffmpeg_threads) if ffmpeg_threads is not None else (1 if n_envs >= 4 else None)
    dt_cam = float(M16_DECIMATION) / float(M16_PHYSICS_HZ)

    t_total0 = time.perf_counter()
    cfg = build_m16_closed_loop_scene_cfg(
        physics_backend="ov_physx",
        renderer_variant=renderer_variant,
        motor_profile_name=motor_profile_name,
        num_envs=n_envs,
        enable_cameras=True,
        enable_contacts=False,
        environment_profile=environment_profile,
        robot_usd_path=robot_usd_path,
    )
    launch_args = {"headless": True, "visualizer": "none", "device": str(device), "enable_cameras": True}

    peak_vram_mib = 0.0
    max_q_err_all = 0.0
    max_cube_err_all = 0.0
    min_luma_seen = 999.0
    min_std_seen = 999.0
    min_inter_env_mae_seen = 999.0
    inter_env_checks = 0
    rgb_samples: dict[str, list[np.ndarray]] = {cam: [] for cam in M16_CAMERA_KEYS}
    unified_episodes: list[dict[str, Any]] = []
    batch_timings: list[dict[str, Any]] = []
    ep_provenance: list[dict[str, Any]] = []

    def _sample_vram(label: str) -> float | None:
        nonlocal peak_vram_mib
        v = check_vram_budget(max_total_vram_mib, label=label)
        if v is not None and v > peak_vram_mib:
            peak_vram_mib = v
        return v

    from bimanual_so101.data.stage2_pack import prepare_canonical_stage2_pose_batch, schedule_stage2_waves

    wave_plan = schedule_stage2_waves(
        certified_records,
        n_envs,
        pack_by_length=bool(pack_waves_by_length),
    )

    t_launch0 = time.perf_counter()
    with launch_simulation(cfg, launch_args):
        sim = SimulationContext(cfg.sim)
        scene = InteractiveScene(cfg.scene)
        sim.reset()
        launch_setup_s = time.perf_counter() - t_launch0
        _sample_vram("stage2_after_reset")

        left_arm = scene["left_arm"]
        right_arm = scene["right_arm"]
        left_names = list(left_arm.joint_names)
        right_names = list(right_arm.joint_names)
        origins_t = scene.env_origins.to(device=scene.device, dtype=torch.float32)
        origins_np = _to_numpy(origins_t).astype(np.float64)
        zeros_v6 = torch.zeros((n_envs, 6), dtype=torch.float32, device=scene.device)
        cam_objs = {cam: scene[cam] for cam in M16_CAMERA_KEYS}

        t_render_all0 = time.perf_counter()
        total_frames_rendered = 0
        for batch_idx, indexed_batch in enumerate(wave_plan["waves"]):
            ep_indices = [int(ep_i) for ep_i, _ in indexed_batch]
            batch = [rec for _, rec in indexed_batch]
            b_sz = len(batch)
            t_b0 = time.perf_counter()

            loaded: list[dict[str, np.ndarray]] = []
            ep_lens: list[int] = []
            sample_tick_sets: list[set[int]] = []
            for rec in batch:
                with np.load(Path(rec["cert_npz_path"]), allow_pickle=False) as d:
                    payload = {k: d[k] for k in d.files}
                loaded.append(payload)
                ep_len = int(payload["q_20hz"].shape[0])
                ep_lens.append(ep_len)
                k_samp = min(ep_len, max(1, int(stats_samples_per_ep)))
                sample_tick_sets.append({int(x) for x in np.unique(np.linspace(0, ep_len - 1, k_samp, dtype=int))})

            t_max = max(ep_lens)
            slot_names = [str(s) for s in loaded[0]["distractor_slot_names"].tolist()]
            n_dist = len(slot_names)
            packed = (
                prepare_canonical_stage2_pose_batch(loaded, left_names, right_names, n_envs)
                if vectorized_pose_pack
                else None
            )

            # Open streaming H.264 writers directly into final LeRobot v3 video paths.
            writers: dict[tuple[int, str], StreamingMP4Writer] = {}
            with contextlib.ExitStack() as stack:
                for i in range(b_sz):
                    ep_idx = ep_indices[i]
                    for cam in M16_CAMERA_KEYS:
                        vid_dir = ds_root / "videos" / f"observation.images.{cam}" / "chunk-000"
                        dst_mp4 = vid_dir / f"file-{ep_idx:03d}.mp4"
                        wr = stack.enter_context(
                            StreamingMP4Writer(
                                dst_mp4,
                                width=w,
                                height=h,
                                fps=M16_CONTROL_HZ,
                                backend="ffmpeg",
                                allow_stub=False,
                                threads=eff_ffmpeg_threads,
                                queue_depth=int(encode_queue_depth),
                            )
                        )
                        writers[(i, cam)] = wr

                def _apply_pose_at_tick(
                    t: int,
                    _loaded: list[dict[str, np.ndarray]] = loaded,
                    _ep_lens: list[int] = ep_lens,
                    _b_sz: int = b_sz,
                    _n_dist: int = n_dist,
                    _slot_names: list[str] = slot_names,
                    _packed: dict[str, np.ndarray] | None = packed,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                    if _packed is not None:
                        q_exp = _packed["q_exp"][t]
                        lq_nat = _packed["lq_nat"][t]
                        rq_nat = _packed["rq_nat"][t]
                        lqd_nat = _packed["lqd_nat"][t]
                        rqd_nat = _packed["rqd_nat"][t]
                        cube_p = _packed["cube_p"][t]
                        cube_v = _packed["cube_v"][t]
                        dist_p = _packed["dist_p"][t]
                    else:
                        lq_nat = np.zeros((n_envs, 6), dtype=np.float32)
                        lqd_nat = np.zeros((n_envs, 6), dtype=np.float32)
                        rq_nat = np.zeros((n_envs, 6), dtype=np.float32)
                        rqd_nat = np.zeros((n_envs, 6), dtype=np.float32)
                        q_exp = np.zeros((n_envs, 12), dtype=np.float64)
                        cube_p = np.zeros((n_envs, 7), dtype=np.float32)
                        cube_v = np.zeros((n_envs, 6), dtype=np.float32)
                        dist_p = np.zeros((n_envs, _n_dist, 7), dtype=np.float32)
                        for i in range(n_envs):
                            src_i = i if i < _b_sz else 0
                            ti = min(t, _ep_lens[src_i] - 1)
                            q12 = _loaded[src_i]["q_20hz"][ti].astype(np.float64)
                            qd12 = _loaded[src_i]["qd_20hz"][ti].astype(np.float64)
                            q_exp[i] = q12
                            ln_q, rn_q = to_native_arm_targets(q12, left_names, right_names)
                            ln_qd, rn_qd = to_native_arm_targets(qd12, left_names, right_names)
                            lq_nat[i], rq_nat[i] = ln_q, rn_q
                            lqd_nat[i], rqd_nat[i] = ln_qd, rn_qd
                            cs = _loaded[src_i]["cube_20hz_xyzw"][ti]
                            cube_p[i] = cs[:7]
                            cube_v[i] = cs[7:13]
                            dist_p[i] = _loaded[src_i]["distractors_20hz_xyzw"][ti]

                    left_arm.write_joint_state_to_sim(
                        torch.as_tensor(lq_nat, device=scene.device), torch.as_tensor(lqd_nat, device=scene.device)
                    )
                    right_arm.write_joint_state_to_sim(
                        torch.as_tensor(rq_nat, device=scene.device), torch.as_tensor(rqd_nat, device=scene.device)
                    )
                    cp_t = torch.as_tensor(cube_p, device=scene.device).clone()
                    cp_t[:, :3] += origins_t
                    scene["cube"].write_root_link_pose_to_sim(cp_t)
                    scene["cube"].write_root_com_velocity_to_sim(torch.as_tensor(cube_v, device=scene.device))
                    for si, sname in enumerate(_slot_names):
                        dp_t = torch.as_tensor(dist_p[:, si, :], device=scene.device).clone()
                        dp_t[:, :3] += origins_t
                        scene[sname].write_root_link_pose_to_sim(dp_t)
                        scene[sname].write_root_com_velocity_to_sim(zeros_v6)
                    scene.write_data_to_sim()
                    sim.forward()
                    return q_exp, cube_p.astype(np.float64), lq_nat, rq_nat

                mid_tick = t_max // 2
                for t in range(t_max):
                    q_exp, cube_exp, _, _ = _apply_pose_at_tick(t)
                    # Readback verification on every active env.
                    lq_rb = _to_numpy(left_arm.data.joint_pos).astype(np.float64)
                    rq_rb = _to_numpy(right_arm.data.joint_pos).astype(np.float64)
                    cs_rb = _to_numpy(scene["cube"].data.root_state_w).astype(np.float64)
                    cs_rb[:, :3] -= origins_np
                    for i in range(b_sz):
                        if t >= ep_lens[i]:
                            continue
                        q_got = from_native_arm_state(lq_rb[i], rq_rb[i], left_names, right_names)
                        q_err = float(np.max(np.abs(q_got - q_exp[i])))
                        c_err = float(np.max(np.abs(cs_rb[i, :7] - cube_exp[i, :7])))
                        if q_err > max_q_err_all:
                            max_q_err_all = q_err
                        if c_err > max_cube_err_all:
                            max_cube_err_all = c_err
                        if q_err > float(max_readback_err) or c_err > float(max_readback_err):
                            raise RuntimeError(
                                f"Stage 2 readback mismatch ep={ep_indices[i]} t={t}: "
                                f"q_err={q_err:.3e}, cube_err={c_err:.3e}"
                            )

                    n_renders = (1 + max(0, int(render_warmup_frames))) if t == 0 else 1
                    for _ in range(n_renders):
                        sim.render()
                        for cam_name in M16_CAMERA_KEYS:
                            cam_objs[cam_name].update(dt=dt_cam, force_recompute=True)

                    # One batched D2H transfer per camera per tick.
                    cam_batches: dict[str, np.ndarray] = {}
                    for cam_name in M16_CAMERA_KEYS:
                        rgb_raw = cam_objs[cam_name].data.output["rgb"][:b_sz, ..., :3]
                        arr = _to_numpy(rgb_raw)
                        if arr.dtype != np.uint8:
                            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
                        if arr.shape != (b_sz, h, w, 3):
                            raise RuntimeError(f"Unexpected RGB batch shape for {cam_name}: {arr.shape}")
                        cam_batches[cam_name] = np.ascontiguousarray(arr)

                    # Inter-env independence check on t=0 and t=mid.
                    # overview MUST show distinct distractors/cube positions (MAE >= 0.5);
                    # wrist cameras can share nearly identical cube-in-jaw or folded-home views
                    # across two cat1_normal episodes, so require strictly non-identical (MAE >= 0.01).
                    if b_sz >= 2 and t in (0, mid_tick):
                        for cam_name in M16_CAMERA_KEYS:
                            min_cam_req = 0.5 if cam_name == "overview" else 0.01
                            cb = cam_batches[cam_name]
                            for a_i in range(b_sz):
                                for b_i in range(a_i + 1, b_sz):
                                    if t >= ep_lens[a_i] or t >= ep_lens[b_i]:
                                        continue
                                    diff = cb[a_i].astype(np.float32) - cb[b_i].astype(np.float32)
                                    mae = float(np.mean(np.abs(diff)))
                                    if mae < min_inter_env_mae_seen:
                                        min_inter_env_mae_seen = mae
                                    inter_env_checks += 1
                                    if mae < min_cam_req:
                                        raise RuntimeError(
                                            f"Inter-env camera leakage suspected cam={cam_name} t={t} "
                                            f"env {a_i} vs {b_i}: MAE={mae:.3f} < {min_cam_req}"
                                        )

                    for i in range(b_sz):
                        if t >= ep_lens[i]:
                            continue
                        total_frames_rendered += 1
                        is_sample = t in sample_tick_sets[i]
                        for cam_name in M16_CAMERA_KEYS:
                            fr = cam_batches[cam_name][i]
                            if is_sample:
                                luma = float(np.mean(fr))
                                std = float(np.std(fr))
                                if luma < min_luma_seen:
                                    min_luma_seen = luma
                                if std < min_std_seen:
                                    min_std_seen = std
                                if luma < float(min_frame_luma) or std < float(min_frame_std):
                                    raise RuntimeError(
                                        f"Bad rendered frame ep={ep_indices[i]} cam={cam_name} t={t}: "
                                        f"luma={luma:.2f} (min {min_frame_luma}), std={std:.2f} (min {min_frame_std})"
                                    )
                                rgb_samples[cam_name].append(fr[None, ...])
                            writers[(i, cam_name)].write_frame(fr)

            for i, rec in enumerate(batch):
                ep_idx = ep_indices[i]
                pl = loaded[i]
                unified_episodes.append(
                    {
                        "episode_index": ep_idx,
                        "accepted": True,
                        "task_prompt": contract.task_prompt,
                        "states_12": pl["states_12"],
                        "states_36": pl["states_36"],
                        "actions_12": pl["actions_12"],
                        "actions_delta_12": pl["actions_delta_12"],
                    }
                )
                ep_provenance.append(
                    {
                        "episode_index": ep_idx,
                        "category": str(rec["category"]),
                        "seed": int(rec["seed"]),
                        "steps_executed": int(ep_lens[i]),
                        "cube_dx_m": rec.get("cube_dx_m"),
                        "cube_dy_m": rec.get("cube_dy_m"),
                        "cube_yaw_deg": rec.get("cube_yaw_deg"),
                        "dart_applied_ticks": int(rec.get("dart_applied_ticks", 0)),
                    }
                )

            batch_wall_s = time.perf_counter() - t_b0
            vram_now = _sample_vram(f"stage2_batch_{batch_idx}")
            batch_timings.append(
                {
                    "batch_idx": batch_idx,
                    "batch_size": b_sz,
                    "t_max": t_max,
                    "wall_s": round(batch_wall_s, 3),
                    "total_vram_mib": vram_now,
                }
            )

        render_all_s = time.perf_counter() - t_render_all0

    unified_episodes.sort(key=lambda e: int(e["episode_index"]))
    ep_provenance.sort(key=lambda e: int(e["episode_index"]))
    if [int(e["episode_index"]) for e in unified_episodes] != list(range(len(certified_records))):
        raise RuntimeError("Stage 2 finalization failed episode_index ordering invariant")

    # Finalize unified LeRobotDataset v3.0, contract, GR00T v2.1 meta, ffprobe, SHA-256.
    t_fin0 = time.perf_counter()
    export_summary = write_unified_lerobot_v3_from_streamed_episodes(
        ds_root,
        unified_episodes,
        fps=M16_CONTROL_HZ,
        task_prompt=contract.task_prompt,
        camera_keys=M16_CAMERA_KEYS,
        image_hw=(h, w),
        rgb_samples_per_cam=rgb_samples,
        video_backends=("ffmpeg",),
        category_tag="hybrid_4cat_unified",
        require_accepted=True,
    )
    _write_contract_json(out_dir / "camera_and_action_contract.json", contract)
    _write_contract_json(ds_root / "camera_and_action_contract.json", contract)
    task_meta = _build_legacy_stage2_task_meta(
        task_id=task_id,
        contract=contract,
        cfg=cfg,
        height=h,
        width=w,
        renderer_variant=renderer_variant,
        inter_env_checks=inter_env_checks,
        min_inter_env_mae_seen=min_inter_env_mae_seen,
    )
    for base_p in (out_dir, ds_root):
        cp = base_p / "camera_and_action_contract.json"
        doc_c = json.loads(cp.read_text(encoding="utf-8"))
        doc_c["task_override"] = task_meta
        cp.write_text(json.dumps(doc_c, indent=2) + "\n", encoding="utf-8")

    ffprobe_mismatches: list[dict[str, Any]] = []
    cam_counts_by_ep: dict[int, dict[str, int]] = {}
    if verify_ffprobe:
        for prov in ep_provenance:
            ep_idx = int(prov["episode_index"])
            exp_len = int(prov["steps_executed"])
            cam_counts_by_ep[ep_idx] = {}
            for cam in M16_CAMERA_KEYS:
                mp4 = ds_root / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{ep_idx:03d}.mp4"
                info = ffprobe_video_info(mp4)
                cam_counts_by_ep[ep_idx][cam] = int(info["frame_count"])
                if info["frame_count"] != exp_len or info["width"] != w or info["height"] != h:
                    ffprobe_mismatches.append(
                        {"episode_index": ep_idx, "camera": cam, "expected_frames": exp_len, "got": info}
                    )
        if ffprobe_mismatches:
            raise RuntimeError(f"ffprobe mismatches found: {ffprobe_mismatches[:5]}")

    causal36_receipt, causal36_sha = verify_and_write_stage2_causal36_receipt(
        ds_root=ds_root,
        out_dir=out_dir,
        certified_records=certified_records,
        ep_provenance=ep_provenance,
        contract=contract,
        resolve_base=stage1_receipt_path.parent if stage1_receipt_path is not None else None,
        camera_frame_counts_by_ep=cam_counts_by_ep if verify_ffprobe else None,
        expected_fps=M16_CONTROL_HZ,
    )

    sha256_manifest: dict[str, str] = {}
    if compute_sha256:
        for rel in (
            "meta/info.json",
            "meta/tasks.parquet",
            "meta/stats.json",
            "meta/episodes/chunk-000/file-000.parquet",
            "data/chunk-000/file-000.parquet",
            "camera_and_action_contract.json",
        ):
            fp = ds_root / rel
            sha256_manifest[rel] = sha256_file(fp)
        for prov in ep_provenance:
            ep_idx = int(prov["episode_index"])
            for cam in M16_CAMERA_KEYS:
                rel = f"videos/observation.images.{cam}/chunk-000/file-{ep_idx:03d}.mp4"
                sha256_manifest[rel] = sha256_file(ds_root / rel)
        (out_dir / "sha256_manifest.json").write_text(json.dumps(sha256_manifest, indent=2) + "\n", encoding="utf-8")

    finalize_hash_s = time.perf_counter() - t_fin0
    total_wall_s = time.perf_counter() - t_total0

    orig_s1_rr = gate_res["provenance"].get("run_request_digest")
    manifest = {
        "schema_version": "hybrid_two_stage_dataset_manifest_v1",
        "dual_asset_contract": verify_asset_contract(dual_assets, resolved_usd),
        "dual_asset_contract_digest": dual_asset_contract_digest(dual_assets),
        "effective_scene_digest": expected_effective_scene_digest or gate_res["provenance"].get("effective_scene_digest"),
        "job_identity_digest": expected_job_identity_digest or gate_res["provenance"].get("job_identity_digest"),
        "stage1_receipt_sha256": gate_res.get("receipt_sha256"),
        "stage1_run_request_digest": orig_s1_rr,
        "stage2_run_request_digest": stage2_run_request_digest,
        "run_request_digest": stage2_run_request_digest or orig_s1_rr,
        "environment_profile": environment_profile,
        "physics_backend": "ov_physx",
        "renderer_variant": renderer_variant,
        "motor_profile": motor_profile_name,
        "num_render_envs": n_envs,
        "render_warmup_frames": int(render_warmup_frames),
        "total_episodes": len(unified_episodes),
        "total_frames": int(export_summary["total_frames"]),
        "total_frames_rendered": int(total_frames_rendered),
        "category_counts": {
            cat: sum(1 for p in ep_provenance if p["category"] == cat)
            for cat in sorted({p["category"] for p in ep_provenance})
        },
        "quality_checks": {
            "max_q_readback_err": float(max_q_err_all),
            "max_cube_readback_err": float(max_cube_err_all),
            "min_sampled_luma": round(float(min_luma_seen), 3),
            "min_sampled_std": round(float(min_std_seen), 3),
            "inter_env_checks": int(inter_env_checks),
            "min_inter_env_mae": round(float(min_inter_env_mae_seen), 3) if inter_env_checks > 0 else None,
            "ffprobe_verified": bool(verify_ffprobe),
            "ffprobe_mismatches": len(ffprobe_mismatches),
            "sha256_count": len(sha256_manifest),
            "causal_36d_verified": bool(causal36_receipt["ok"]),
            "stage2_causal_36d_receipt_sha256": causal36_sha,
        },
        "causal_36d_summary": {
            "checked_episodes": causal36_receipt["checked_episodes"],
            "total_rows_checked": causal36_receipt["total_rows_checked"],
            "first_row_mismatch_count": causal36_receipt["first_row_mismatch_count"],
            "intra_episode_mismatch_count": causal36_receipt["intra_episode_mismatch_count"],
            "informative_rows": causal36_receipt["informative_rows"],
            "informative_leak_rows": causal36_receipt["informative_leak_rows"],
            "constant_target_episodes": causal36_receipt["constant_target_episodes"],
        },
        "peak_total_vram_mib": round(peak_vram_mib, 1),
        "timing": {
            "launch_setup_s": round(launch_setup_s, 3),
            "render_encode_all_s": round(render_all_s, 3),
            "finalize_hash_s": round(finalize_hash_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "accepted_demos_per_min_stage2": (
                round(60.0 * len(unified_episodes) / total_wall_s, 3) if total_wall_s > 0 else 0.0
            ),
            "vectorized_pose_pack": bool(vectorized_pose_pack),
            "pack_waves_by_length": bool(pack_waves_by_length),
            "encode_queue_depth": int(encode_queue_depth),
            "ffmpeg_threads": eff_ffmpeg_threads,
            "baseline_wave_ticks": wave_plan["baseline_wave_ticks"],
            "scheduled_wave_ticks": wave_plan["scheduled_wave_ticks"],
            "saved_wave_ticks": wave_plan["saved_wave_ticks"],
            "batch_timings": batch_timings,
        },
        "export_summary": export_summary,
        "episode_provenance": ep_provenance,
        "seed_ledger": list(seed_ledger) if seed_ledger is not None else [],
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Multi-object task-aware Stage 1 / Stage 2 runners
# (cube_stack_v1, cooperative_stack_native_v0, bimanual_cube_sort_v1, plus the 4 hard bimanual rigid tasks)
# ---------------------------------------------------------------------------


_MULTI_OBJECT_STAGE_TASKS: tuple[str, ...] = (
    "cube_stack_v1",
    "cooperative_stack_native_v0",
    "bimanual_cube_sort_v1",
    "multicolor_cube_sort_v1",
    "cooperative_stack_bimanual_v1",
    "cooperative_stack_bimanual_supported_v0",
)


def _verify_stage2_multicolor_bin_colors(
    cfg_bin_colors_rgb: Mapping[str, Any],
    *,
    supported_source_context: Mapping[str, Any] | None,
    episode_export_bundles: Mapping[Any, Mapping[str, Any]],
) -> None:
    """Verify Stage 2 same-color platform RGB mapping matches certified source fail-closed."""
    if supported_source_context is not None:
        expected_rgb = supported_source_context["ledger"]["evaluator_summary"]["bin_colors_rgb"]
        if cfg_bin_colors_rgb != expected_rgb:
            raise ValueError("Stage2 same-color platform assignment changed from certified source")
        return

    if not episode_export_bundles:
        raise ValueError("Stage2 same-color platform verification requires non-empty episode_export_bundles")
    first_rgb: Mapping[str, Any] | None = None
    for ekey, bundle in episode_export_bundles.items():
        task_meta = bundle.get("task_metadata") if isinstance(bundle, Mapping) else None
        ep_rgb = task_meta.get("bin_colors_rgb") if isinstance(task_meta, Mapping) else None
        if not isinstance(ep_rgb, Mapping) or not ep_rgb:
            raise ValueError(
                f"Stage2 episode bundle {ekey!r} missing required task_metadata.bin_colors_rgb"
            )
        if first_rgb is None:
            first_rgb = ep_rgb
        elif ep_rgb != first_rgb:
            raise ValueError(
                f"Stage2 certified episodes disagree on bin_colors_rgb ({ekey!r}: {ep_rgb!r} != {first_rgb!r})"
            )
    if cfg_bin_colors_rgb != first_rgb:
        raise ValueError("Stage2 same-color platform assignment changed from certified source")


def _parse_task_required_objects(
    task_id: str,
    scene_overrides: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    ov = dict(scene_overrides or {})
    if task_id in ("cube_stack_v1", "cooperative_stack_native_v0"):
        return ("RedCube", "BlueBaseBlock")
    if task_id == "bimanual_cube_sort_v1":
        return ("RedCubeLeft", "BlueCubeRight")
    if task_id == "multicolor_cube_sort_v1":
        from bimanual_so101.factory.tasks.multicolor_cube_sort import (
            ALL_TARGET_CUBES,
            DEFAULT_TARGET_CUBES,
            DISTRACTOR_ARCHETYPES,
        )

        cubes = ALL_TARGET_CUBES if bool(ov.get("include_yellow_cube", False)) else DEFAULT_TARGET_CUBES
        n_dist = int(ov.get("num_distractors", 3))
        dists = tuple(str(d["name"]) for d in DISTRACTOR_ARCHETYPES[:n_dist])
        return cubes + dists
    if task_id in ("cooperative_stack_bimanual_v1", "cooperative_stack_bimanual_supported_v0"):
        return ("BlueBaseBlock", "RedCubeMid", "GreenCubeTop")
    raise ValueError(
        f"Unsupported multi-object task_id {task_id!r}; expected one of {list(_MULTI_OBJECT_STAGE_TASKS)}"
    )


def extract_stage2_task_episode_export_bundle(
    task_id: str,
    certified_record: Mapping[str, Any],
    ledger_row: Mapping[str, Any] | None,
    *,
    receipt_dir: Path | None = None,
    scene_provenance: Mapping[str, Any] | None = None,
    seed_purpose: str = "fresh_generation",
    allow_seed_pools: Sequence[str] | None = None,
    verify_npz_bytes: bool = True,
    supported_source_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-CPU task-aware Stage 2 prompt & metadata extractor (fail-closed for hard bimanual tasks)."""
    from bimanual_so101.factory.tasks import TASK_REGISTRY

    if task_id not in TASK_REGISTRY:
        raise ValueError(f"Unknown task_id {task_id!r}")
    default_prompt = TASK_REGISTRY[task_id].language_intent
    row = dict(ledger_row or {})
    rec = dict(certified_record)
    raw_npz = rec.get("cert_npz_path") or row.get("cert_npz_path")
    resolved_npz: Path | None = None
    if isinstance(raw_npz, str) and raw_npz.strip():
        p = Path(raw_npz)
        resolved_npz = (p if p.is_absolute() or receipt_dir is None else (receipt_dir / p)).resolve()

    merged: dict[str, Any] = {**row, **rec, "task_id": task_id}
    if resolved_npz is not None:
        merged["cert_npz_path"] = str(resolved_npz)

    if task_id == "multicolor_cube_sort_v1" and supported_source_context is not None:
        from bimanual_so101.factory.tasks.multicolor_stage2_admission import verify_record, ROUTE
        c=verify_record(merged,supported_source_context)
        ev=c['ledger']['evaluator_summary']
        return {"task_id":task_id,"task_prompt":ev['prompt'],"task_metadata":{
            "schema_version":"so101_supported_color_relay_stage2_metadata_v1", "task_id":task_id,
            "route_contract":ROUTE,"supported_cross_arm_relay_verified":True,
            "cross_arm_handover_verified":False,"cross_arm_handover_count":0,"cross_arm_handovers":[],
            "task_prompt":ev['prompt'],"color_to_bin":ev['color_to_bin'],"color_match_contract":ev['color_match_contract'],
            "bin_colors_rgb":ev['bin_colors_rgb'],"target_cubes":ev['target_cubes'],"distractors":ev['distractors'],
            "raw_trace_sha256":c['raw_trace_sha256'],"receiver_native_proof":c['receiver'],"cert_npz_sha256":c['record']['cert_npz_sha256']}}
    if task_id == "multicolor_cube_sort_v1":
        from bimanual_so101.factory.tasks.multicolor_stage2_admission import verify_generic_relay_record
        if supported_source_context is None and merged.get("route_contract") == "supported_table_relay_dynamic_retention_edge_v8":
            return verify_generic_relay_record(merged)
        from bimanual_so101.sim.scene_multicolor_sort import extract_multicolor_sort_stage2_metadata

        meta = extract_multicolor_sort_stage2_metadata(
            merged,
            seed_purpose=seed_purpose,
            allow_seed_pools=allow_seed_pools,
            verify_npz_bytes=verify_npz_bytes,
        )
        return {
            "task_id": task_id,
            "task_prompt": str(meta["task_prompt"]),
            "task_metadata": meta,
        }
    if task_id == "cooperative_stack_bimanual_supported_v0":
        from bimanual_so101.factory.tasks.supported_three.stage2_admission import verify_record
        verified=verify_record(merged,merged.get("evaluator_summary"),supported_source_context)
        return {"task_id":task_id,"task_prompt":default_prompt,"task_metadata":verified}
    if task_id == "cooperative_stack_bimanual_v1":
        from bimanual_so101.sim.scene_cooperative_bimanual import (
            validate_cooperative_bimanual_stage1_record,
        )

        ev_sum = merged.get("evaluator_summary")
        if not isinstance(ev_sum, Mapping):
            raise ValueError("cooperative_stack_bimanual_v1 Stage 2 export missing evaluator_summary")
        verified = validate_cooperative_bimanual_stage1_record(
            merged,
            ev_sum,
            strict_flags=merged.get("strict_flags"),
            seed_purpose=seed_purpose,
            allow_seed_pools=allow_seed_pools,
        )
        meta = {
            "schema_version": "so101_coop_bimanual_stage2_meta_v1",
            "task_id": task_id,
            "qualification_status": "unqualified",
            "live_gpu_qualified": False,
            "seed": int(verified["seed"]),
            "category": str(merged.get("category", "randomized")),
            "green_spawn_side": str(ev_sum.get("green_spawn_side", "right")),
            "cross_side_handover_detected": bool(ev_sum.get("cross_side_handover_detected", False)),
            "replan1_boundary_tick": int(verified["replan1_boundary_tick"]),
            "phase2_ticks": int(verified["phase2_ticks"]),
            "phase2_motion_sha256": str(verified["phase2_motion_sha256"]),
            "replan2_boundary_tick": int(verified["replan2_boundary_tick"]),
            "phase3_ticks": int(verified["phase3_ticks"]),
            "phase3_motion_sha256": str(verified["phase3_motion_sha256"]),
            "stage1_concurrent_ticks": int(verified["stage1_concurrent_ticks"]),
            "stage2_concurrent_ticks": int(verified["stage2_concurrent_ticks"]),
            "cert_npz_sha256": str(verified["cert_npz_sha256"]),
        }
        return {
            "task_id": task_id,
            "task_prompt": default_prompt,
            "task_metadata": meta,
        }
    return {
        "task_id": task_id,
        "task_prompt": default_prompt,
        "task_metadata": {},
    }


def _derive_sort_target_pads_from_cases(planned_cases: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    from bimanual_so101.sim.task_scene_builders import (
        BIMANUAL_SORT_LEFT_PAD_NOMINAL_XY,
        BIMANUAL_SORT_RIGHT_PAD_NOMINAL_XY,
    )

    first_sp = planned_cases[0].get("scene_params") if planned_cases else {}
    if not isinstance(first_sp, Mapping):
        first_sp = {}
    lp = first_sp.get("left_pad_xy_usd", list(BIMANUAL_SORT_LEFT_PAD_NOMINAL_XY))
    rp = first_sp.get("right_pad_xy_usd", list(BIMANUAL_SORT_RIGHT_PAD_NOMINAL_XY))
    return {
        "LeftTargetPad": [float(lp[0]), float(lp[1])],
        "RightTargetPad": [float(rp[0]), float(rp[1])],
    }


def _load_task_plan_case_trajectory(case: Mapping[str, Any], req_objs: tuple[str, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from bimanual_so101.factory.profiles import _is_valid_sha256

    npz_p = Path(str(case.get("npz_path", "")))
    if not npz_p.is_file():
        raise FileNotFoundError(f"Task Stage 1 planned case missing NPZ: {npz_p}")
    expected_npz_sha = case.get("npz_sha256")
    if not _is_valid_sha256(expected_npz_sha):
        raise ValueError(
            f"Task Stage 1 planned case missing valid 64-hex npz_sha256 (seed={case.get('seed')}, file={npz_p.name})"
        )
    actual_npz_sha = sha256_file(npz_p)
    if actual_npz_sha != str(expected_npz_sha):
        raise ValueError(
            f"Task Stage 1 planned case NPZ hash mismatch for {npz_p.name}: "
            f"actual={actual_npz_sha} != expected={expected_npz_sha}"
        )
    if case.get("json_path") and case.get("json_sha256"):
        jp = Path(str(case["json_path"]))
        if not jp.is_file():
            raise FileNotFoundError(f"Task Stage 1 planned case missing JSON metadata: {jp}")
        actual_json_sha = sha256_file(jp)
        if actual_json_sha != str(case["json_sha256"]):
            raise ValueError(
                f"Task Stage 1 planned case JSON hash mismatch for {jp.name}: "
                f"actual={actual_json_sha} != expected={case['json_sha256']}"
            )
    with np.load(npz_p, allow_pickle=False) as arc:
        if "joint_targets_12d" not in arc.files:
            raise ValueError(f"Task plan NPZ missing 'joint_targets_12d': {npz_p.name}")
        raw_jt = arc["joint_targets_12d"]
        traj = np.asarray(raw_jt, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] != 12 or traj.shape[0] < 2 or not np.isfinite(traj).all():
        raise ValueError(f"Invalid joint_targets_12d shape/values in {npz_p.name}: {traj.shape}")
    expected_jt_sha = case.get("joint_targets_sha256")
    if expected_jt_sha is not None:
        if not _is_valid_sha256(expected_jt_sha):
            raise ValueError(f"Invalid joint_targets_sha256 for {npz_p.name}: {expected_jt_sha!r}")
        actual_jt_sha = hashlib.sha256(np.ascontiguousarray(traj.astype(np.float32)).tobytes()).hexdigest()
        if actual_jt_sha != str(expected_jt_sha):
            raise ValueError(
                f"Task Stage 1 planned case joint_targets_12d hash mismatch for {npz_p.name}: "
                f"actual={actual_jt_sha} != expected={expected_jt_sha}"
            )
    raw_objs = case.get("objects_init_xyzw")
    if not isinstance(raw_objs, Mapping):
        raise ValueError(f"Task plan case missing objects_init_xyzw mapping (seed={case.get('seed')})")
    objs: dict[str, np.ndarray] = {}
    for oname in req_objs:
        if oname not in raw_objs:
            raise ValueError(f"Task plan case missing initial pose for {oname!r} (seed={case.get('seed')})")
        pose = np.asarray(raw_objs[oname], dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f"Invalid initial pose for {oname!r}: shape={pose.shape}")
        objs[oname] = pose
    return traj, objs


def _resolve_stage2_task_scene_overrides(
    task_id: str,
    prov: Mapping[str, Any],
    *,
    explicit_scene_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve and cross-check Stage 2 scene overrides from Stage 1 provenance (fail-closed)."""
    from bimanual_so101.factory.generators import validate_task_scene_overrides

    raw_prov_ov = prov.get("scene_overrides")
    if raw_prov_ov is None:
        merged: dict[str, Any] = {}
    elif isinstance(raw_prov_ov, Mapping):
        merged = dict(raw_prov_ov)
    else:
        raise ValueError("Stage 1 provenance 'scene_overrides' must be a JSON object when present")

    if task_id == "bimanual_cube_sort_v1" and prov.get("target_pads_xy") is not None:
        pads_raw = prov["target_pads_xy"]
        if not isinstance(pads_raw, Mapping):
            raise ValueError("Stage 1 provenance 'target_pads_xy' must be a mapping")
        for ov_k, pad_k in (("left_pad_xy_usd", "LeftTargetPad"), ("right_pad_xy_usd", "RightTargetPad")):
            if pad_k not in pads_raw:
                raise ValueError(f"Stage 1 provenance 'target_pads_xy' missing {pad_k!r}")
            p_xy = [float(pads_raw[pad_k][0]), float(pads_raw[pad_k][1])]
            if ov_k in merged:
                existing = [float(merged[ov_k][0]), float(merged[ov_k][1])]
                if max(abs(existing[0] - p_xy[0]), abs(existing[1] - p_xy[1])) > 1e-6:
                    raise ValueError(
                        f"Conflicting {ov_k!r} in scene_overrides ({existing}) vs target_pads_xy[{pad_k!r}] ({p_xy})"
                    )
            else:
                merged[ov_k] = p_xy
    elif task_id == "multicolor_cube_sort_v1" and prov.get("bins_xy_usd") is not None:
        bins_raw = prov["bins_xy_usd"]
        if not isinstance(bins_raw, Mapping):
            raise ValueError("Stage 1 provenance 'bins_xy_usd' must be a mapping")
        if "bins_xy_usd" not in merged:
            merged["bins_xy_usd"] = {str(k): [float(v[0]), float(v[1])] for k, v in bins_raw.items()}

    def _vals_equal(a: Any, b: Any) -> bool:
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
            return all(_vals_equal(x, y) for x, y in zip(a, b, strict=True))
        if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
            return abs(float(a) - float(b)) <= 1e-6
        return a == b

    if explicit_scene_overrides is not None:
        clean_exp = validate_task_scene_overrides(task_id, explicit_scene_overrides)
        for k, v in clean_exp.items():
            if k not in merged:
                raise ValueError(f"Stage 2 explicit scene_overrides[{k!r}]={v!r} absent from Stage 1 provenance")
            if not _vals_equal(merged[k], v):
                raise ValueError(
                    f"Stage 2 explicit scene_overrides[{k!r}]={v!r} conflicts with Stage 1 provenance {merged[k]!r}"
                )

    return validate_task_scene_overrides(task_id, merged)


# Contact-clearing vertical drop used on multi-object Stage 1 reset when settle_ticks >= 6.
# Exceeds OVPhysX's default Table+Cube contact_offset pair sum (0.00545 + 0.00545 = 0.0109 m)
# before and through tick 0 so stale GPU persistent friction anchors break before landing.
STAGE1_TASK_RESET_DROP_CLEARANCE_M: float = 0.015
STAGE1_TASK_RESET_MIN_SETTLE_TICKS_FOR_DROP: int = 6


def resolve_stage1_task_reset_drop_clearance_m(settle_ticks: int) -> float:
    """Return the validated vertical reset drop clearance (m) for ``settle_ticks``."""
    if isinstance(settle_ticks, bool) or not isinstance(settle_ticks, (int, np.integer)):
        raise ValueError(f"settle_ticks must be a non-negative integer, got {settle_ticks!r}")
    ticks = int(settle_ticks)
    if ticks < 0:
        raise ValueError(f"settle_ticks must be >= 0, got {ticks}")
    if ticks == 0:
        return 0.0
    if ticks < STAGE1_TASK_RESET_MIN_SETTLE_TICKS_FOR_DROP:
        raise ValueError(
            f"settle_ticks={ticks} is too small for safe contact-clearing reset drop; "
            f"use 0 (CPU synthetic only) or >= {STAGE1_TASK_RESET_MIN_SETTLE_TICKS_FOR_DROP}"
        )
    return float(STAGE1_TASK_RESET_DROP_CLEARANCE_M)


def _build_stage1_task_reset_object_poses(
    init_objs: Sequence[Mapping[str, np.ndarray]],
    oname: str,
    *,
    n_envs: int,
    b_sz: int,
    settle_ticks: int,
) -> np.ndarray:
    """Build ``(n_envs, 7)`` XYZW reset poses with validated contact-clearing Z drop offset."""
    if isinstance(n_envs, bool) or not isinstance(n_envs, (int, np.integer)) or int(n_envs) < 1:
        raise ValueError(f"n_envs must be an integer >= 1, got {n_envs!r}")
    if isinstance(b_sz, bool) or not isinstance(b_sz, (int, np.integer)) or not (1 <= int(b_sz) <= int(n_envs)):
        raise ValueError(f"b_sz must be in [1, {int(n_envs)}], got {b_sz!r}")
    if len(init_objs) < int(b_sz):
        raise ValueError(f"init_objs length {len(init_objs)} < b_sz {int(b_sz)}")
    drop_clearance_m = resolve_stage1_task_reset_drop_clearance_m(settle_ticks)
    poses_7 = np.zeros((int(n_envs), 7), dtype=np.float32)
    for ei in range(int(n_envs)):
        ref_i = ei if ei < int(b_sz) else 0
        raw = np.asarray(init_objs[ref_i][oname], dtype=np.float64)
        if raw.shape != (7,) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid initial pose for {oname!r} at slot {ref_i}: shape={raw.shape}")
        q_norm = float(np.linalg.norm(raw[3:7]))
        if abs(q_norm - 1.0) > 1e-3:
            raise ValueError(f"Unnormalized quaternion for {oname!r} at slot {ref_i}: norm={q_norm:.6f}")
        poses_7[ei] = raw.astype(np.float32)
        poses_7[ei, 2] = np.float32(float(raw[2]) + drop_clearance_m)
    return poses_7


def run_stage1_task_batched_certification(
    planned_cases: Sequence[Mapping[str, Any]],
    *,
    task_id: str,
    cert_dir: Path,
    num_envs: int = 1,
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    device: str = "cuda:0",
    max_total_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
    robot_usd_path: Path | None = None,
    dual_asset_contract: Mapping[str, Any] | None = None,
    effective_scene_digest: str | None = None,
    job_identity_digest: str | None = None,
    run_request_digest: str | None = None,
    profile_id: str = "canonical_n1",
    source: str = "plan_bundle_bridge",
    owner_id: str = "two_stage_factory_owner_v1",
    plan_bundle_manifest_sha256: str | None = None,
    plan_bundle_dir: Path | None = None,
    job_spec: Mapping[str, Any] | None = None,
    arm_layout_preset: str = "tabletop_parallel_v1",
    home_pose_preset: str = "folded_home_v1",
    motor_profile_name: str = "ov_physx_fallback",
    settle_ticks: int | None = None,
    stop_after_quotas: Mapping[str, int] | None = None,
    quota_tight: bool = False,
    allow_sibling_continue_on_guard_failure: bool = False,
    capture_simscale_source_boundary: bool = False,
    enable_simscale_grasp_correction: bool = False,
    simscale_source_cert_npz: str | Path | None = None,
    simscale_source_cert_sha256: str | None = None,
    supported_sort_reference_cert: str | Path | None = None,
) -> dict[str, Any]:
    """Task-aware batched headless OVPhysX Stage 1 certification for multi-object rigid tasks.

    Validates task, planned cases, NPZ/array hashes, dual-asset contract, JobSpec, and
    ``plan_bundle_manifest_sha256`` strictly on CPU BEFORE importing ``torch`` or Isaac Lab.
    """
    if task_id not in _MULTI_OBJECT_STAGE_TASKS:
        raise ValueError(
            f"run_stage1_task_batched_certification supports only {list(_MULTI_OBJECT_STAGE_TASKS)}, got {task_id!r}"
        )
    _carry_refs={}
    if capture_simscale_source_boundary or enable_simscale_grasp_correction:
        from bimanual_so101.factory.hard3_grasp_correction import TASK_EVENTS,load_rigid_event_reference
        if task_id!="cooperative_stack_bimanual_v1" or (capture_simscale_source_boundary and enable_simscale_grasp_correction):
            raise ValueError("Hard3 source capture/correction mutually exclusive and scoped to concurrent hard3")
        if enable_simscale_grasp_correction:
            if not simscale_source_cert_npz or not simscale_source_cert_sha256:
                raise ValueError("Exact actual hard3 source path/SHA required")
            _carry_refs={es.event:load_rigid_event_reference(simscale_source_cert_npz,simscale_source_cert_sha256,task_id,es)
                         for es in TASK_EVENTS[task_id]}
    if not planned_cases:
        raise ValueError("planned_cases must be non-empty")
    if settle_ticks is None:
        settle_ticks = 12
    reset_drop_clearance_m = resolve_stage1_task_reset_drop_clearance_m(settle_ticks)
    from bimanual_so101.factory.contracts import canonical_so101_embodiment, compute_job_spec_digest
    from bimanual_so101.factory.profiles import _is_valid_sha256

    if source == "plan_bundle_bridge" and not _is_valid_sha256(plan_bundle_manifest_sha256):
        raise ValueError("source='plan_bundle_bridge' requires valid non-trivial 64-hex plan_bundle_manifest_sha256")
    if supported_sort_reference_cert is not None:
        from bimanual_so101.data.multicolor_relay_runtime import HARD3_CERT_SHA, verify_supported_relay_prefix
        if task_id!="multicolor_cube_sort_v1" or sha256_file(Path(supported_sort_reference_cert))!=HARD3_CERT_SHA:
            raise ValueError("supported-color relay reference certificate digest mismatch")
        for _case in planned_cases:
            verify_supported_relay_prefix(_case, manifest_sha=plan_bundle_manifest_sha256)
    elif task_id=="multicolor_cube_sort_v1":
        from bimanual_so101.data.multicolor_relay_runtime import verify_supported_relay_prefix
        for _case in planned_cases:
            verify_supported_relay_prefix(_case, manifest_sha=plan_bundle_manifest_sha256)
    resolved_usd = resolve_robot_usd_path(robot_usd_path, must_exist=True)
    dual_assets = verify_asset_contract(dual_asset_contract, resolved_usd)
    if job_spec is not None:
        if not isinstance(job_spec, Mapping) or job_spec.get("schema_version") != "so101_factory_job_spec_v1":
            raise ValueError("job_spec must be a valid so101_factory_job_spec_v1 object")
        if job_spec.get("job_spec_digest") != compute_job_spec_digest(job_spec):
            raise ValueError("job_spec has tampered or mismatched job_spec_digest")
    if source == "plan_bundle_bridge" and plan_bundle_dir is not None:
        from bimanual_so101.factory.stage_bridge import load_and_verify_plan_bundles

        emb_chk = canonical_so101_embodiment(arm_layout_preset=arm_layout_preset, home_pose_preset=home_pose_preset)
        reverified = load_and_verify_plan_bundles(
            plan_bundle_dir,
            expected_task_id=task_id,
            expected_embodiment=emb_chk,
            expected_bundle_manifest_sha256=plan_bundle_manifest_sha256,
            expected_job_spec_digest=str(job_spec["job_spec_digest"]) if job_spec is not None else None,
            expected_num_cert_envs=int(num_envs),
            expected_environment_profile=environment_profile,
        )
        planned_cases = list(reverified["planned_cases"])
        if job_spec is None:
            job_spec = dict(reverified["job_spec"])
    # Enforce uniform overrides & static target pads across the entire batch before launching sim.
    first_ov = dict(planned_cases[0].get("applied_overrides") or {})
    for ci, c in enumerate(planned_cases[1:], start=1):
        ov_i = dict(c.get("applied_overrides") or {})
        if ov_i != first_ov:
            raise ValueError(
                f"Mixed applied_overrides in planned_cases[{ci}] ({ov_i}) != planned_cases[0] ({first_ov})"
            )
    req_objs = _parse_task_required_objects(task_id, first_ov)
    loaded_cases = [_load_task_plan_case_trajectory(c, req_objs) for c in planned_cases]
    sort_pads_xy = _derive_sort_target_pads_from_cases(planned_cases) if task_id == "bimanual_cube_sort_v1" else None
    if sort_pads_xy is not None:
        for ci, c in enumerate(planned_cases[1:], start=1):
            pads_i = _derive_sort_target_pads_from_cases([c])
            if pads_i != sort_pads_xy:
                raise ValueError(
                    f"Mixed target_pads_xy in planned_cases[{ci}] ({pads_i}) != planned_cases[0] ({sort_pads_xy})"
                )

    from bimanual_so101.core.arm_layouts import configure_model_for_arm_layout
    from bimanual_so101.core.home_poses import home_pose_q_2x6
    from bimanual_so101.factory.contracts import canonical_so101_embodiment
    from bimanual_so101.factory.task_evaluators import (
        BimanualCubeSortTaskEvaluator,
        CooperativeBimanualStackTaskEvaluator,
        CooperativeStackTaskEvaluator,
        CubeStackTaskEvaluator,
        MulticolorCubeSortTaskEvaluator,
        make_multi_object_frame,
    )
    from bimanual_so101.factory.tasks import TASK_REGISTRY
    from bimanual_so101.sim.task_scene_builders import (
        build_task_native_scene_cfg,
        exact_task_contact_frames_batched_ov_physx,
    )

    max_control_steps = int(TASK_REGISTRY[task_id].max_plan_steps)
    for ci, (tr, _) in enumerate(loaded_cases):
        if int(tr.shape[0]) > max_control_steps:
            raise ValueError(
                f"planned_cases[{ci}] seed={planned_cases[ci].get('seed')} exceeds {task_id} "
                f"max_control_steps ({tr.shape[0]} > {max_control_steps})"
            )
    if task_id == "cooperative_stack_native_v0":
        # Execute Phase 1 right-arm strictly; Phase 2 MUST be replanned online from measured settled base.
        sliced_loaded: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
        home_ref_12 = np.asarray(
            np.concatenate([
                canonical_so101_embodiment(arm_layout_preset=arm_layout_preset, home_pose_preset=home_pose_preset).q_home_left_rad,
                canonical_so101_embodiment(arm_layout_preset=arm_layout_preset, home_pose_preset=home_pose_preset).q_home_right_rad,
            ]),
            dtype=np.float64,
        )
        for ci, (tr, init_o) in enumerate(loaded_cases):
            sp = planned_cases[ci].get("scene_params") or {}
            if sp.get("requires_measured_base_replan") is not True:
                raise ValueError(f"planned_cases[{ci}] missing requires_measured_base_replan=True")
            p1_n = sp.get("phase1_right_ticks")
            if type(p1_n) is not int or not (0 < p1_n < int(tr.shape[0])):
                raise ValueError(f"planned_cases[{ci}] invalid phase1_right_ticks={p1_n!r}")
            p1_tr = tr[:p1_n].copy()
            if float(np.max(np.abs(p1_tr[:, :6] - home_ref_12[None, :6]))) > 1e-4:
                raise ValueError(f"planned_cases[{ci}] Phase 1 left arm is not strictly parked at home")
            if float(np.max(np.abs(p1_tr[-1] - home_ref_12))) > 1e-4:
                raise ValueError(f"planned_cases[{ci}] Phase 1 does not end at folded home boundary")
            sliced_loaded.append((p1_tr, init_o))
        loaded_cases = sliced_loaded
    elif task_id == "cooperative_stack_bimanual_supported_v0":
        for ci,(tr,_) in enumerate(loaded_cases):
            sp=planned_cases[ci].get("scene_params") or {}
            if sp.get("requires_three_measured_replans") is not True or sp.get("stage1_initial_tape_only") is not True or sp.get("stage1_ticks")!=len(tr):raise ValueError("supported-three initial-only tape")
    elif task_id == "cooperative_stack_bimanual_v1":
        # Execute Stage 1 strictly; Stage 2 & Stage 3 MUST be replanned online from measured tower states.
        sliced_loaded = []
        for ci, (tr, init_o) in enumerate(loaded_cases):
            sp = planned_cases[ci].get("scene_params") or {}
            if sp.get("requires_dual_measured_replan") is not True:
                raise ValueError(f"planned_cases[{ci}] missing requires_dual_measured_replan=True")
            s1_n = sp.get("stage1_ticks")
            if type(s1_n) is not int or not (0 < s1_n < int(tr.shape[0])):
                raise ValueError(f"planned_cases[{ci}] invalid stage1_ticks={s1_n!r}")
            sliced_loaded.append((tr[:s1_n].copy(), init_o))
        loaded_cases = sliced_loaded

    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    from bimanual_so101.sim.newton_runtime import _to_numpy

    cert_dir = Path(cert_dir)
    cert_dir.mkdir(parents=True, exist_ok=True)
    n_envs = max(1, int(num_envs))
    home_q_2x6 = home_pose_q_2x6(home_pose_preset)
    emb_spec = canonical_so101_embodiment(arm_layout_preset=arm_layout_preset, home_pose_preset=home_pose_preset)
    limits = np.asarray(emb_spec.joint_limits_rad, dtype=np.float64)
    scene_digest = TASK_REGISTRY[task_id].scene_spec.spec_digest()
    emb_digest = emb_spec.spec_digest()
    dt_sim = 1.0 / float(M16_PHYSICS_HZ)
    dt_ctrl = float(M16_DECIMATION) * dt_sim

    scene_ov = first_ov if first_ov else None

    t_total0 = time.perf_counter()
    cfg = build_task_native_scene_cfg(
        task_id,
        physics_backend="ov_physx",
        renderer_variant="none",
        motor_profile_name=motor_profile_name,
        num_envs=n_envs,
        enable_cameras=False,
        enable_contacts=True,
        environment_profile=environment_profile,
        arm_layout_preset=arm_layout_preset,
        home_pose_preset=home_pose_preset,
        scene_overrides=scene_ov,
        robot_usd_path=resolved_usd,
    )
    apply_grav = bool(cfg.motor_profile.apply_live_gravity_comp)
    launch_args = {"headless": True, "visualizer": "none", "device": str(device), "enable_cameras": False}
    peak_vram_mib = 0.0
    ledger: list[dict[str, Any]] = []
    certified_records: list[dict[str, Any]] = []
    accepted_per_cat: dict[str, int] = {}
    batch_timings: list[dict[str, Any]] = []

    def _sample_vram(label: str) -> float | None:
        nonlocal peak_vram_mib
        used = check_vram_budget(max_total_vram_mib, label)
        if used is not None and used > peak_vram_mib:
            peak_vram_mib = used
        return used

    model, calibration_proof = make_calibrated_model(dual_assets, resolved_usd)
    t_left_base, t_right_base = configure_model_for_arm_layout(model, arm_layout_preset)

    with launch_simulation(cfg, launch_args):
        sim = SimulationContext(cfg.sim)
        scene = InteractiveScene(cfg.scene)
        sim.reset()
        if task_id=="multicolor_cube_sort_v1":
            from bimanual_so101.sim.scene_multicolor_sort import verify_native_same_color_materials
            native_color_proof=verify_native_same_color_materials(sim.stage,scene.env_prim_paths,cfg.bin_colors_rgb)
        left_arm = scene["left_arm"]
        right_arm = scene["right_arm"]
        left_names = list(left_arm.joint_names)
        right_names = list(right_arm.joint_names)
        left_grip_idx = _resolve_gripper_body_idx(left_arm, "left_arm")
        right_grip_idx = _resolve_gripper_body_idx(right_arm, "right_arm")
        origins_np = _to_numpy(scene.env_origins).astype(np.float64)
        obj_handles = {oname: scene[cfg.object_attr_map[oname]] for oname in req_objs}
        launch_setup_s = time.perf_counter() - t_total0
        _sample_vram("task_stage1_post_launch")
        t_rollout_all0 = time.perf_counter()

        adj_pairs = frozenset(
            frozenset(p)
            for p in (
                ("base", "shoulder"),
                ("shoulder", "upper_arm"),
                ("upper_arm", "lower_arm"),
                ("lower_arm", "wrist"),
                ("wrist", "gripper"),
                ("gripper", "jaw"),
            )
        )

        paired_pending = [
            {**dict(c), "_loaded_pair": pair}
            for c, pair in zip(planned_cases, loaded_cases)
        ]
        cursor = 0
        batch_idx = 0
        while cursor < len(paired_pending) and not (
            stop_after_quotas and all(accepted_per_cat.get(cat, 0) >= int(q) for cat, q in stop_after_quotas.items())
        ):
            batch_wrapped, cursor = _select_next_certification_batch(
                paired_pending,
                cursor,
                n_envs,
                accepted_per_cat,
                stop_after_quotas,
                quota_tight=bool(quota_tight),
            )
            if not batch_wrapped:
                break
            batch = [{k: v for k, v in cw.items() if k != "_loaded_pair"} for cw in batch_wrapped]
            batch_loaded = [cw["_loaded_pair"] for cw in batch_wrapped]
            b_sz = len(batch)
            trajs = [pair[0] for pair in batch_loaded]
            init_objs = [pair[1] for pair in batch_loaded]
            t_max = max(int(tr.shape[0]) for tr in trajs)
            t_b0 = time.perf_counter()

            # Reset joint states and object poses across all env slots (native Isaac Lab 3.1 quaternions are XYZW).
            lq_init = np.zeros((n_envs, len(left_names)), dtype=np.float32)
            rq_init = np.zeros((n_envs, len(right_names)), dtype=np.float32)
            l_home_native, r_home_native = to_native_arm_targets(home_q_2x6.reshape(12), left_names, right_names)
            for ei in range(n_envs):
                lq_init[ei] = l_home_native
                rq_init[ei] = r_home_native
            origins_t = torch.as_tensor(origins_np, dtype=torch.float32, device=scene.device)
            zero_vel = torch.zeros((n_envs, len(left_names)), dtype=torch.float32, device=scene.device)
            zeros_v6 = torch.zeros((n_envs, 6), dtype=torch.float32, device=scene.device)
            home_l_t = torch.as_tensor(lq_init, dtype=torch.float32, device=scene.device)
            home_r_t = torch.as_tensor(rq_init, dtype=torch.float32, device=scene.device)
            left_arm.write_joint_state_to_sim(home_l_t, zero_vel)
            right_arm.write_joint_state_to_sim(home_r_t, zero_vel)
            left_arm.actuators.target_command.set_position_index(value=home_l_t.clone())
            right_arm.actuators.target_command.set_position_index(value=home_r_t.clone())
            for oname in req_objs:
                poses_7 = _build_stage1_task_reset_object_poses(
                    init_objs,
                    oname,
                    n_envs=n_envs,
                    b_sz=b_sz,
                    settle_ticks=int(settle_ticks),
                )
                p_t = torch.as_tensor(poses_7, dtype=torch.float32, device=scene.device)
                p_t[:, :3] += origins_t
                obj_handles[oname].write_root_link_pose_to_sim(p_t)
                obj_handles[oname].write_root_com_velocity_to_sim(zeros_v6.clone())
            scene.write_data_to_sim()
            sim.forward()

            evaluators: list[Any] = []
            for i in range(b_sz):
                if task_id == "cube_stack_v1":
                    ev = CubeStackTaskEvaluator(limits, adj_pairs, home_pose_preset=home_pose_preset)
                elif task_id == "cooperative_stack_native_v0":
                    ev = CooperativeStackTaskEvaluator(limits, adj_pairs, home_pose_preset=home_pose_preset)
                elif task_id == "bimanual_cube_sort_v1":
                    ev = BimanualCubeSortTaskEvaluator(limits, adj_pairs, home_pose_preset=home_pose_preset)
                elif task_id == "multicolor_cube_sort_v1":
                    ev = MulticolorCubeSortTaskEvaluator(limits, adj_pairs, home_pose_preset=home_pose_preset, supported_relay=True)
                elif task_id == "cooperative_stack_bimanual_supported_v0":
                    from bimanual_so101.factory.tasks.supported_three.native_boundary import SupportedEvaluator
                    ev = SupportedEvaluator(limits,adj_pairs,home_pose_preset=home_pose_preset,arm_layout_preset=arm_layout_preset)
                elif task_id == "cooperative_stack_bimanual_v1":
                    ev = CooperativeBimanualStackTaskEvaluator(
                        limits,
                        adj_pairs,
                        home_pose_preset=home_pose_preset,
                        arm_layout_preset=arm_layout_preset,
                    )
                else:
                    raise ValueError(f"No Stage 1 evaluator configured for {task_id!r}")
                evaluators.append(ev)

            def _read_guard_state() -> dict[str, Any]:
                return {
                    "l_q_cur": _to_numpy(left_arm.data.joint_pos).astype(np.float64),
                    "r_q_cur": _to_numpy(right_arm.data.joint_pos).astype(np.float64),
                    "l_qd_cur": _to_numpy(left_arm.data.joint_vel).astype(np.float64),
                    "r_qd_cur": _to_numpy(right_arm.data.joint_vel).astype(np.float64),
                    "l_grav": _to_numpy(left_arm.data.gravity_compensation_forces).astype(np.float64) if apply_grav else None,
                    "r_grav": _to_numpy(right_arm.data.gravity_compensation_forces).astype(np.float64) if apply_grav else None,
                    "l_computed": _to_numpy(left_arm.data.computed_torque).astype(np.float64) if hasattr(left_arm.data, "computed_torque") else None,
                    "r_computed": _to_numpy(right_arm.data.computed_torque).astype(np.float64) if hasattr(right_arm.data, "computed_torque") else None,
                    "l_applied": _to_numpy(left_arm.data.applied_torque).astype(np.float64) if hasattr(left_arm.data, "applied_torque") else None,
                    "r_applied": _to_numpy(right_arm.data.applied_torque).astype(np.float64) if hasattr(right_arm.data, "applied_torque") else None,
                }

            def _write_targets(sl: np.ndarray, sr: np.ndarray, sle: np.ndarray, sre: np.ndarray) -> None:
                left_arm.actuators.target_command.set_position_index(
                    value=torch.as_tensor(sl.astype(np.float32), dtype=torch.float32, device=scene.device)
                )
                right_arm.actuators.target_command.set_position_index(
                    value=torch.as_tensor(sr.astype(np.float32), dtype=torch.float32, device=scene.device)
                )
                if apply_grav:
                    left_arm.actuators.target_command.set_effort_index(
                        value=torch.as_tensor(sle.astype(np.float32), dtype=torch.float32, device=scene.device)
                    )
                    right_arm.actuators.target_command.set_effort_index(
                        value=torch.as_tensor(sre.astype(np.float32), dtype=torch.float32, device=scene.device)
                    )
                scene.write_data_to_sim()

            def _step_sim() -> None:
                sim.step(render=False)
                scene.update(dt=dt_sim)

            def _read_obs(active_idx: list[int], held_12_batch: np.ndarray, t_s: float) -> dict[int, Any]:
                if not active_idx:
                    return {}
                lq = _to_numpy(left_arm.data.joint_pos).astype(np.float64)
                lqd = _to_numpy(left_arm.data.joint_vel).astype(np.float64)
                leff = _to_numpy(left_arm.data.applied_torque).astype(np.float64)
                lgrav = _to_numpy(left_arm.data.gravity_compensation_forces).astype(np.float64)
                rq = _to_numpy(right_arm.data.joint_pos).astype(np.float64)
                rqd = _to_numpy(right_arm.data.joint_vel).astype(np.float64)
                reff = _to_numpy(right_arm.data.applied_torque).astype(np.float64)
                rgrav = _to_numpy(right_arm.data.gravity_compensation_forces).astype(np.float64)
                l_clr, r_clr = _measure_wrist_cam_clearances(
                    left_arm, right_arm, left_grip_idx, right_grip_idx, origins_np, _to_numpy, table_z_m=0.0
                )
                obj_states = {
                    oname: _to_numpy(obj_handles[oname].data.root_state_w).astype(np.float64)
                    for oname in req_objs
                }
                c_frames = exact_task_contact_frames_batched_ov_physx(
                    scene,
                    active_idx,
                    cfg.contact_bindings,
                    dynamic_prims=cfg.dynamic_prims,
                    static_prims=cfg.static_prims,
                    num_envs=n_envs,
                )
                out: dict[int, Any] = {}
                for ei in active_idx:
                    objs_xyzw: dict[str, np.ndarray] = {}
                    for oname in req_objs:
                        st = obj_states[oname][ei].copy()
                        st[:3] -= origins_np[ei]
                        objs_xyzw[oname] = st
                    pad_f, pair_f, contacts, residuals = c_frames[ei]
                    ln_tgt, rn_tgt = to_native_arm_targets(held_12_batch[ei], left_names, right_names)
                    q_c = from_native_arm_state(lq[ei], rq[ei], left_names, right_names)
                    t_c = from_native_arm_state(ln_tgt, rn_tgt, left_names, right_names)
                    tcp = np.stack(
                        (model.tcp_pose(q_c[:6], t_left_base), model.tcp_pose(q_c[6:], t_right_base)),
                        axis=0,
                    )
                    des_tcp = np.stack(
                        (model.tcp_pose(t_c[:6], t_left_base), model.tcp_pose(t_c[6:], t_right_base)),
                        axis=0,
                    )
                    wrist = np.stack(
                        (
                            model.fk(q_c[:6], t_left_base)["wrist"][:3, 3],
                            model.fk(q_c[6:], t_right_base)["wrist"][:3, 3],
                        ),
                        axis=0,
                    )
                    frame = make_multi_object_frame(
                        t_s=t_s,
                        objects_xyzw=objs_xyzw,
                        left_names=left_names,
                        right_names=right_names,
                        left={"q": lq[ei], "qd": lqd[ei], "target": ln_tgt, "effort": leff[ei], "gravity": lgrav[ei]},
                        right={"q": rq[ei], "qd": rqd[ei], "target": rn_tgt, "effort": reff[ei], "gravity": rgrav[ei]},
                        tcp=tcp,
                        desired_tcp=des_tcp,
                        wrist=wrist,
                        object_pad_forces=pad_f,
                        pair_forces=pair_f,
                        contacts=contacts,
                        wrist_cam_clearance_m=(float(l_clr[ei]), float(r_clr[ei])),
                        require_measured_kinematics=True,
                    )
                    out[ei] = (frame, objs_xyzw, residuals)
                return out

            def _reset_ev(i: int, fr0: Any) -> None:
                if task_id == "cube_stack_v1":
                    evaluators[i].reset(
                        fr0,
                        init_objs[i]["RedCube"][:2],
                        init_objs[i]["BlueBaseBlock"][:2],
                        expected_red_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["RedCube"][3:7])),
                        expected_base_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["BlueBaseBlock"][3:7])),
                    )
                elif task_id == "cooperative_stack_native_v0":
                    sp_i = batch[i].get("scene_params") or {}
                    evaluators[i].reset(
                        fr0,
                        init_objs[i]["RedCube"][:2],
                        init_objs[i]["BlueBaseBlock"][:2],
                        sp_i.get("stack_target_xy_usd", (-0.04, -0.23)),
                        expected_red_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["RedCube"][3:7])),
                        expected_base_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["BlueBaseBlock"][3:7])),
                    )
                elif task_id == "bimanual_cube_sort_v1":
                    assert sort_pads_xy is not None
                    evaluators[i].reset(
                        fr0,
                        init_objs[i]["RedCubeLeft"][:2],
                        init_objs[i]["BlueCubeRight"][:2],
                        sort_pads_xy["LeftTargetPad"],
                        sort_pads_xy["RightTargetPad"],
                        expected_left_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["RedCubeLeft"][3:7])),
                        expected_right_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["BlueCubeRight"][3:7])),
                    )
                elif task_id == "multicolor_cube_sort_v1":
                    sp_i = batch[i].get("scene_params") or {}
                    from bimanual_so101.factory.tasks.multicolor_cube_sort import validate_same_color_plan
                    if str(scene.env_prim_paths[i]) not in native_color_proof or validate_same_color_plan(sp_i,first_ov)!=cfg.bin_colors_rgb:
                        raise RuntimeError("native bound same-color material mismatch")
                    t_names = list(sp_i.get("target_cube_names") or ())
                    d_names = list(sp_i.get("distractor_names") or ())
                    evaluators[i].reset(
                        fr0,
                        color_to_bin=sp_i["color_to_bin"],
                        bins_xy_usd=sp_i["bins_xy_usd"],
                        expected_cubes_xyz={c: init_objs[i][c][:3] for c in t_names},
                        expected_distractors_xyz={d: init_objs[i][d][:3] for d in d_names},
                        expected_quats_wxyz={
                            n: xyzw_to_wxyz(tuple(float(v) for v in init_objs[i][n][3:7]))
                            for n in t_names + d_names
                        },
                        prompt=sp_i.get("prompt"),
                        bin_colors_rgb=cfg.bin_colors_rgb,
                    )
                    evaluators[i].native_shader_color_proof=native_color_proof[str(scene.env_prim_paths[i])]
                elif task_id in ("cooperative_stack_bimanual_v1","cooperative_stack_bimanual_supported_v0"):
                    sp_i = batch[i].get("scene_params") or {}
                    evaluators[i].reset(
                        fr0,
                        init_objs[i]["BlueBaseBlock"][:2],
                        init_objs[i]["RedCubeMid"][:2],
                        init_objs[i]["GreenCubeTop"][:2],
                        sp_i.get("stack_target_xy_usd", (-0.04, -0.23)),
                        green_spawn_side=str(sp_i.get("green_spawn_side", "right")),
                        expected_blue_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["BlueBaseBlock"][3:7])),
                        expected_red_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["RedCubeMid"][3:7])),
                        expected_green_quat_wxyz=xyzw_to_wxyz(tuple(float(v) for v in init_objs[i]["GreenCubeTop"][3:7])),
                    )

            _coop_replan_fn = None
            _boundary_replan_hook = None
            if task_id == "cooperative_stack_native_v0":
                from bimanual_so101.factory.tasks.cooperative_stack_native import replan_left_stack_from_measured_base

                def _coop_replan_fn(lane_i: int, measured_base: Any, p1_steps: int) -> Any:
                    sp_i = batch[lane_i].get("scene_params") or {}
                    return replan_left_stack_from_measured_base(
                        measured_base=measured_base,
                        left_cube_xy_usd=sp_i["left_source_xy_usd"],
                        left_cube_yaw_deg=float(sp_i.get("left_source_yaw_deg", 0.0)),
                        embodiment=emb_spec,
                        seed=int(batch[lane_i]["seed"]),
                        phase1_steps_executed=int(p1_steps),
                        max_total_steps=int(max_control_steps),
                    )
            elif task_id == "cooperative_stack_bimanual_supported_v0":
                from bimanual_so101.factory.tasks.supported_three.native_boundary import BoundaryHook
                hooks=[BoundaryHook(batch[i]["scene_params"],int(batch[i]["seed"])) for i in range(len(batch))]
                _boundary_replan_hook={"has_pending":lambda i,ev:hooks[i].has_pending(i,ev),"replan":lambda i,ev,fr,t,p,mx:hooks[i].replan(i,ev,fr,t,p,mx)}
            elif task_id == "cooperative_stack_bimanual_v1":
                from bimanual_so101.factory.tasks.cooperative_stack_bimanual import (
                    replan_mid_stack_from_measured_base,
                    replan_top_stack_from_measured_mid,
                )

                def _coop_bi_has_pending(lane_i: int, ev_i: Any) -> bool:
                    del lane_i
                    return ev_i.phase2_replan_info is None or ev_i.phase3_replan_info is None

                def _coop_bi_replan(lane_i: int, ev_i: Any, fr_b: Any, tick_b: int, prior_steps: int, max_steps_lim: int | None) -> np.ndarray:
                    sp_i = batch[lane_i].get("scene_params") or {}
                    if ev_i.phase2_replan_info is None:
                        mt1 = ev_i.revalidate_boundary1_at_replan(fr_b, boundary_tick=int(tick_b))
                        _left_measured_rel=None;_left_info=None
                        if capture_simscale_source_boundary or enable_simscale_grasp_correction:
                            from bimanual_so101.factory.hard3_grasp_correction import TASK_EVENTS,capture_rigid_event,hard3_measured_relation
                            es=next(x for x in TASK_EVENTS[task_id] if x.event=="mid_boundary1")
                            event=capture_rigid_event(es,fr_b,ev_i,tick=tick_b,task_id=task_id,
                                lane_id=f"{task_id}:b{batch_idx}:l{lane_i}:s{batch[lane_i]['seed']}")
                            if event is None:
                                raise ValueError("Hard3 measured mid boundary source event unavailable")
                            _carry_events[lane_i][es.event]=event
                            if enable_simscale_grasp_correction:
                                _left_measured_rel,_left_info=hard3_measured_relation(event,es,_carry_refs[es.event],simscale_source_cert_sha256)
                        res2 = replan_mid_stack_from_measured_base(
                            measured_tower=mt1,
                            red_cube_xy_usd=sp_i["red_source_xy_usd"],
                            red_cube_yaw_deg=float(sp_i.get("red_source_yaw_deg", 0.0)),
                            left_rel_tcp_to_cube=_left_measured_rel,
                            measured_grasp_retreat=_left_measured_rel is not None,
                            green_cube_xy_usd=sp_i["green_source_xy_usd"],
                            green_cube_yaw_deg=float(sp_i.get("green_source_yaw_deg", 0.0)),
                            green_spawn_side=str(sp_i.get("green_spawn_side", "right")),
                            embodiment=emb_spec,
                            seed=int(batch[lane_i]["seed"]),
                            stage1_steps_executed=int(prior_steps),
                            max_total_steps=int(max_steps_lim or max_control_steps),
                        )
                        ev_i.record_mid_replan(res2, boundary_tick=int(tick_b))
                        if _left_info is not None:
                            _left_info.update(source_path=str(Path(simscale_source_cert_npz).resolve()),phase_motion_sha256=res2.phase_motion_sha256,post_release_escape=res2.clearance_report.get("measured_post_release_escape"))
                            _carry_applied[lane_i]["mid_boundary1"]=_left_info
                        return np.asarray(res2.phase_tape_12d, dtype=np.float64)
                    mt2 = ev_i.revalidate_boundary2_at_replan(fr_b, boundary_tick=int(tick_b))
                    _right_measured_rel=None;_right_info=None
                    if capture_simscale_source_boundary or enable_simscale_grasp_correction:
                        from bimanual_so101.factory.hard3_grasp_correction import TASK_EVENTS,capture_rigid_event,hard3_measured_relation
                        es=next(x for x in TASK_EVENTS[task_id] if x.event=="top_boundary2")
                        event=capture_rigid_event(es,fr_b,ev_i,tick=tick_b,task_id=task_id,
                            lane_id=f"{task_id}:b{batch_idx}:l{lane_i}:s{batch[lane_i]['seed']}")
                        if event is None:
                            raise ValueError("Hard3 measured top boundary source event unavailable")
                        _carry_events[lane_i][es.event]=event
                        if enable_simscale_grasp_correction:
                            _right_measured_rel,_right_info=hard3_measured_relation(event,es,_carry_refs[es.event],simscale_source_cert_sha256)
                    res3 = replan_top_stack_from_measured_mid(
                        measured_tower=mt2,
                        green_cube_xy_usd=sp_i["green_source_xy_usd"],
                        green_cube_yaw_deg=float(sp_i.get("green_source_yaw_deg", 0.0)),
                        right_rel_tcp_to_cube=_right_measured_rel,
                        green_spawn_side=str(sp_i.get("green_spawn_side", "right")),
                        embodiment=emb_spec,
                        seed=int(batch[lane_i]["seed"]),
                        prior_steps_executed=int(prior_steps),
                        max_total_steps=int(max_steps_lim or max_control_steps),
                    )
                    ev_i.record_top_replan(res3, boundary_tick=int(tick_b))
                    if _right_info is not None:
                        _right_info.update(source_path=str(Path(simscale_source_cert_npz).resolve()),phase_motion_sha256=res3.phase_motion_sha256)
                        _carry_applied[lane_i]["top_boundary2"]=_right_info
                    return np.asarray(res3.phase_tape_12d, dtype=np.float64)

                _boundary_replan_hook = {"has_pending": _coop_bi_has_pending, "replan": _coop_bi_replan}

            _sort_relays=None
            if task_id == "multicolor_cube_sort_v1":
                from bimanual_so101.data.multicolor_relay_runtime import Relay
                _sort_relays=[Relay(batch[lane_i],trajs[lane_i],supported_sort_reference_cert) for lane_i in range(b_sz)]
            _carry_events: list[dict[str, Any]] = [{} for _ in range(b_sz)]
            _carry_applied: list[dict[str, Any]] = [{} for _ in range(b_sz)]
            exec_res = _execute_guarded_task_stage1_batch(
                trajs=trajs,
                n_envs=n_envs,
                b_sz=b_sz,
                home_q_12=home_q_2x6.reshape(12),
                left_names=left_names,
                right_names=right_names,
                evaluators=evaluators,
                reset_evaluator_fn=_reset_ev,
                read_guard_state_fn=_read_guard_state,
                write_targets_fn=_write_targets,
                step_sim_fn=_step_sim,
                read_obs_fn=_read_obs,
                req_objs=req_objs,
                apply_grav=apply_grav,
                settle_ticks=int(settle_ticks),
                decimation=M16_DECIMATION,
                control_hz=M16_CONTROL_HZ,
                physics_hz=M16_PHYSICS_HZ,
                limit_nm=STRICT_EFFORT_LIMIT_NM,
                kp=EXPECTED_KP,
                kd=EXPECTED_KD,
                allow_sibling_continue_on_guard_failure=bool(allow_sibling_continue_on_guard_failure),
                phase2_replan_fn=_coop_replan_fn,
                boundary_replan_hook=_boundary_replan_hook,
                supported_sort_relays=_sort_relays,
                max_control_steps=int(max_control_steps),
                record_prestep_evidence=task_id == "multicolor_cube_sort_v1",
            )
            if _sort_relays is not None:
                for _li, _trace in enumerate(_sort_relays):
                    _seed_i = int(batch[_li]["seed"])
                    _payload = json.dumps({"boundaries":_trace.boundaries,"control":_trace.trace,"native_substeps":_trace.subtrace,"diagnostic":_trace.diagnostic},indent=2,allow_nan=False)
                    (Path(cert_dir)/f"measured_supported_color_relay_trace_seed{_seed_i}.json").write_text(_payload)
                if len(planned_cases) == 1:
                    (Path(cert_dir)/"measured_supported_color_relay_trace.json").write_text(_payload)
            planned_steps_per_lane = exec_res["planned_steps"]
            guard_fail = exec_res["guard_fail"]
            guard_detail = exec_res["guard_detail"]
            max_res_n = exec_res["max_res_n"]
            max_ca_diff = exec_res["max_ca_diff"]
            torque_checks = exec_res["torque_checks"]
            closure_checks = exec_res["closure_checks"]
            rec_q20 = exec_res["rec_q20"]
            rec_qd20 = exec_res["rec_qd20"]
            rec_obj20 = exec_res["rec_obj20"]
            rec_s12 = exec_res["rec_s12"]
            rec_s36 = exec_res["rec_s36"]
            rec_a12 = exec_res["rec_a12"]
            rec_ad12 = exec_res["rec_ad12"]
            rec_phase = exec_res["rec_phase"]
            rec_ts = exec_res["rec_ts"]
            rec_applied12 = exec_res["rec_applied12"]
            rec_tick_id = exec_res["rec_tick_id"]
            reset_held_target_12 = exec_res["reset_held_target_12"]
            batch_idx_val = batch_idx
            batch_idx += 1

            batch_wall_s = time.perf_counter() - t_b0
            vram_now = _sample_vram(f"task_stage1_batch_{batch_idx_val}")
            batch_accepted = 0
            for i, case in enumerate(batch):
                steps_exec = len(rec_a12[i])
                ev = evaluators[i]
                guard_ok = guard_fail[i] is None
                coop_ready = True
                if task_id == "cooperative_stack_native_v0":
                    coop_ready = (
                        ev.replan_boundary_tick is not None
                        and ev.replan_boundary_frame_snapshot is not None
                        and ev.phase2_tape_12d_f64 is not None
                        and ev.phase2_replan_info is not None
                    )
                elif task_id == "cooperative_stack_bimanual_supported_v0":
                    coop_ready=ev.support_replan_info is not None and ev.phase2_replan_info is not None and ev.phase3_replan_info is not None and ev.replan1_boundary_snapshot is not None and ev.replan2_boundary_snapshot is not None and ev.support_tape is not None
                elif task_id == "cooperative_stack_bimanual_v1":
                    coop_ready = (
                        ev.replan1_boundary_tick is not None
                        and ev.replan1_boundary_snapshot is not None
                        and ev.phase2_tape_12d_f64 is not None
                        and ev.phase2_replan_info is not None
                        and ev.replan2_boundary_tick is not None
                        and ev.replan2_boundary_snapshot is not None
                        and ev.phase3_tape_12d_f64 is not None
                        and ev.phase3_replan_info is not None
                    )
                strict_passed = bool(
                    steps_exec > 0
                    and steps_exec <= max_control_steps
                    and guard_ok
                    and ev.success
                    and ev.failure is None
                    and coop_ready
                )
                relaxed_passed = strict_passed
                _carry_status={"status":"disabled","captured_events":[],"missing_events":[]}
                if capture_simscale_source_boundary:
                    from bimanual_so101.factory.hard3_grasp_correction import source_event_status
                    _carry_status=source_event_status(task_id,_carry_events[i])
                _corrected_diagnostic_passed=bool(strict_passed and enable_simscale_grasp_correction and set(_carry_applied[i])==set(_carry_refs))
                accepted=strict_passed and _carry_status["status"]!="source_events_missing"
                if enable_simscale_grasp_correction: accepted=_corrected_diagnostic_passed
                cert_npz_path: str | None = None
                cert_npz_sha256: str | None = None
                if accepted:
                    cat = str(case["category"])
                    seed = int(case["seed"])
                    cert_npz = cert_dir / f"{cat}_seed{seed}_cert.npz"
                    npz_kwargs: dict[str, Any] = {
                        "q_20hz": np.asarray(rec_q20[i], dtype=np.float32),
                        "qd_20hz": np.asarray(rec_qd20[i], dtype=np.float32),
                        "objects_20hz_xyzw": np.asarray(rec_obj20[i], dtype=np.float32),
                        "object_names": np.asarray(req_objs),
                        "states_12": np.asarray(rec_s12[i], dtype=np.float32),
                        "states_36": np.asarray(rec_s36[i], dtype=np.float32),
                        "actions_12": np.asarray(rec_a12[i], dtype=np.float32),
                        "actions_delta_12": np.asarray(rec_ad12[i], dtype=np.float32),
                        "reset_held_target_12": np.asarray(reset_held_target_12[i], dtype=np.float32),
                        "applied_targets_12": np.asarray(rec_applied12[i], dtype=np.float32),
                        "requested_actions_12": np.asarray(rec_a12[i], dtype=np.float32),
                        "control_tick_ids": np.asarray(rec_tick_id[i], dtype=np.int64),
                        "phases": np.asarray(rec_phase[i]),
                        "timestamps": np.asarray(rec_ts[i], dtype=np.float32),
                    }
                    if capture_simscale_source_boundary or enable_simscale_grasp_correction:
                        from bimanual_so101.factory.hard3_grasp_correction import event_npz_fields
                        npz_kwargs.update(event_npz_fields(_carry_events[i]))
                    if enable_simscale_grasp_correction:
                        npz_kwargs["hard3_measured_correction_mode"]=np.asarray("measured_relation_in_original_concurrent_replanner")
                    cert_rec: dict[str, Any] = {
                        "category": cat,
                        "seed": seed,
                        "steps_executed": steps_exec,
                        "planned_steps": int(planned_steps_per_lane[i]),
                        "dart_applied_ticks": 0,
                    }
                    if task_id == "cooperative_stack_native_v0":
                        assert ev.replan_boundary_tick is not None
                        assert ev.replan_boundary_frame_snapshot is not None
                        assert ev.phase2_tape_12d_f64 is not None
                        assert ev.phase2_replan_info is not None
                        snap = ev.replan_boundary_frame_snapshot
                        npz_kwargs.update(
                            {
                                "replan_boundary_tick": np.asarray(int(ev.replan_boundary_tick), dtype=np.int64),
                                "replan_boundary_t_s": np.asarray(float(snap["t_s"]), dtype=np.float64),
                                "replan_boundary_base_state_xyzw": np.asarray(snap["base_state_xyzw"], dtype=np.float64),
                                "replan_boundary_red_state_xyzw": np.asarray(snap["red_state_xyzw"], dtype=np.float64),
                                "replan_boundary_q_12": np.asarray(snap["q_12"], dtype=np.float64),
                                "replan_boundary_forces": np.asarray(snap["forces"], dtype=np.float64),
                                "phase2_replanned_actions_12_f64": np.asarray(ev.phase2_tape_12d_f64, dtype=np.float64),
                            }
                        )
                        cert_rec.update(
                            {
                                "replan_boundary_tick": int(ev.replan_boundary_tick),
                                "phase2_ticks": int(ev.phase2_replan_info["phase2_ticks"]),
                                "phase2_motion_sha256": str(ev.phase2_replan_info["phase2_motion_sha256"]),
                            }
                        )
                    elif task_id == "cooperative_stack_bimanual_supported_v0":
                        from bimanual_so101.factory.tasks.supported_three.support_certificate import native_certificate_fields
                        add_npz,add_meta=native_certificate_fields(ev,npz_kwargs,steps_exec)
                        npz_kwargs.update(add_npz);cert_rec.update(add_meta)
                    elif task_id == "cooperative_stack_bimanual_v1":
                        assert ev.replan1_boundary_tick is not None and ev.replan1_boundary_snapshot is not None
                        assert ev.phase2_tape_12d_f64 is not None and ev.phase2_replan_info is not None
                        assert ev.replan2_boundary_tick is not None and ev.replan2_boundary_snapshot is not None
                        assert ev.phase3_tape_12d_f64 is not None and ev.phase3_replan_info is not None
                        s1_snap = ev.replan1_boundary_snapshot
                        s2_snap = ev.replan2_boundary_snapshot
                        npz_kwargs.update(
                            {
                                "replan1_boundary_tick": np.asarray(int(ev.replan1_boundary_tick), dtype=np.int64),
                                "replan1_boundary_t_s": np.asarray(float(s1_snap["t_s"]), dtype=np.float64),
                                "replan1_boundary_base_state_xyzw": np.asarray(s1_snap["base_state_xyzw"], dtype=np.float64),
                                "replan1_boundary_q_12": np.asarray(s1_snap["q_12"], dtype=np.float64),
                                "replan1_boundary_forces": np.asarray(s1_snap["forces"], dtype=np.float64),
                                "phase2_replanned_actions_12_f64": np.asarray(ev.phase2_tape_12d_f64, dtype=np.float64),
                                "replan2_boundary_tick": np.asarray(int(ev.replan2_boundary_tick), dtype=np.int64),
                                "replan2_boundary_t_s": np.asarray(float(s2_snap["t_s"]), dtype=np.float64),
                                "replan2_boundary_base_state_xyzw": np.asarray(s2_snap["base_state_xyzw"], dtype=np.float64),
                                "replan2_boundary_mid_state_xyzw": np.asarray(s2_snap["mid_state_xyzw"], dtype=np.float64),
                                "replan2_boundary_q_12": np.asarray(s2_snap["q_12"], dtype=np.float64),
                                "replan2_boundary_forces": np.asarray(s2_snap["forces"], dtype=np.float64),
                                "phase3_replanned_actions_12_f64": np.asarray(ev.phase3_tape_12d_f64, dtype=np.float64),
                            }
                        )
                        cert_rec.update(
                            {
                                "replan1_boundary_tick": int(ev.replan1_boundary_tick),
                                "phase2_ticks": int(ev.phase2_replan_info["phase_ticks"]),
                                "phase2_motion_sha256": str(ev.phase2_replan_info["phase_motion_sha256"]),
                                "replan2_boundary_tick": int(ev.replan2_boundary_tick),
                                "phase3_ticks": int(ev.phase3_replan_info["phase_ticks"]),
                                "phase3_motion_sha256": str(ev.phase3_replan_info["phase_motion_sha256"]),
                            }
                        )
                    elif task_id == "multicolor_cube_sort_v1":
                        sp_c = case.get("scene_params") or {}
                        cert_rec.update(
                            {
                                "prompt": sp_c.get("prompt"),
                                "color_to_bin": sp_c.get("color_to_bin"),
                                **({"route_contract":"supported_table_relay_dynamic_retention_edge_v8","stage2_admitted":True} if _sort_relays is not None else {}),
                            }
                        )
                    np.savez_compressed(cert_npz, **npz_kwargs)
                    cert_npz_path = str(cert_npz)
                    cert_npz_sha256 = sha256_file(cert_npz)
                    cert_rec["cert_npz_path"] = cert_npz_path
                    cert_rec["cert_npz_sha256"] = cert_npz_sha256
                    batch_accepted += 1
                    accepted_per_cat[cat] = accepted_per_cat.get(cat, 0) + 1
                    certified_records.append(cert_rec)
                ev_summary = ev.summary()
                if sort_pads_xy is not None:
                    ev_summary["target_pads_xy"] = sort_pads_xy
                ledger.append(
                    {
                        "category": str(case["category"]),
                        "seed": int(case["seed"]),
                        "batch_idx": batch_idx_val,
                        "env_slot": i,
                        "accepted": accepted,
                        "strict_passed": strict_passed,
                        "relaxed_passed": relaxed_passed,
                        "strict_failure": ev.failure,
                        "relaxed_failure": ev.failure,
                        "guard_failure": guard_fail[i],
                        "guard_detail": guard_detail[i],
                        "row_guard_outcome": "pass" if guard_ok else "fail",
                        "rigid_carry_source_status":_carry_status,
                        "rigid_carry_corrections":_carry_applied[i],
                        "rigid_carry_corrected_diagnostic_passed":_corrected_diagnostic_passed,
                        "contact_closure_verified": bool(guard_ok and closure_checks[i] >= steps_exec * M16_DECIMATION),
                        "contact_closure_substeps_checked": int(closure_checks[i]),
                        "torque_guard_substeps_checked": int(torque_checks[i]),
                        "max_contact_residual_n": round(float(max_res_n[i]), 6),
                        "max_computed_minus_applied_torque_nm": float(max_ca_diff[i]),
                        "steps_executed": steps_exec,
                        "reset_settle_substeps_observed": exec_res["reset_settle_substeps_observed"][i],

                        "planned_steps": int(planned_steps_per_lane[i]),
                        "dart_applied_ticks": 0,
                        "cert_npz_path": cert_npz_path,
                        "cert_npz_sha256": cert_npz_sha256,
                        "strict_flags": {k: bool(v) for k, v in ev.flags.items()},
                        "relaxed_flags": {k: bool(v) for k, v in ev.flags.items()},
                        "evaluator_summary": ev_summary,
                    }
                )
            batch_timings.append(
                {
                    "batch_idx": batch_idx_val,
                    "batch_size": b_sz,
                    "accepted": batch_accepted,
                    "t_max": max((int(x) for x in planned_steps_per_lane), default=0),
                    "wall_s": round(batch_wall_s, 3),
                    "total_vram_mib": vram_now,
                    "wave_aborted": bool(exec_res["wave_aborted"]),
                }
            )
        rollout_all_s = time.perf_counter() - t_rollout_all0

    total_wall_s = time.perf_counter() - t_total0
    robot_usd_sha = sha256_file(resolved_usd)
    prov: dict[str, Any] = {
        "task_id": str(task_id),
        "scene_digest": str(scene_digest),
        "effective_scene_digest": effective_scene_digest,
        "job_identity_digest": job_identity_digest,
        "run_request_digest": run_request_digest,
        "embodiment_digest": str(emb_digest),
        "arm_layout_preset": str(arm_layout_preset),
        "home_pose_preset": str(home_pose_preset),
        "calibration_id": "so101_new_calib_v1_rad",
        "environment_profile": str(environment_profile),
        "motor_profile": str(motor_profile_name),
        "profile_id": str(profile_id),
        "source": str(source),
        "owner": str(owner_id),
        "robot_usd_sha256": robot_usd_sha,
        "dual_asset_contract": dual_assets,
        "dual_asset_contract_digest": dual_asset_contract_digest(dual_assets),
        "analytical_calibration_proof": calibration_proof,
        "quota_tight": bool(quota_tight),
        "allow_sibling_continue_on_guard_failure": bool(allow_sibling_continue_on_guard_failure),
        "control_hz": int(M16_CONTROL_HZ),
        "physics_hz": int(M16_PHYSICS_HZ),
    }
    if plan_bundle_manifest_sha256 is not None:
        prov["plan_bundle_manifest_sha256"] = str(plan_bundle_manifest_sha256)
    prov["scene_overrides"] = dict(first_ov)
    if job_spec is not None:
        prov["job_spec"] = dict(job_spec)
        prov["job_spec_digest"] = str(job_spec["job_spec_digest"])
    if sort_pads_xy is not None:
        prov["target_pads_xy"] = sort_pads_xy
    if task_id == "multicolor_cube_sort_v1" and getattr(cfg, "bins_xy_usd", None) is not None:
        prov["bins_xy_usd"] = dict(cfg.bins_xy_usd)
    result = {
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "stage": "stage1_batched_cert",
        "environment_profile": environment_profile,
        "motor_profile": motor_profile_name,
        "num_envs": n_envs,
        "provenance": prov,
        "control_evidence": {
            "control_hz": int(M16_CONTROL_HZ),
            "physics_hz": int(M16_PHYSICS_HZ),
            "decimation": int(M16_DECIMATION),
            "strict_effort_limit_nm": float(STRICT_EFFORT_LIMIT_NM),
            "kp": float(EXPECTED_KP),
            "kd": float(EXPECTED_KD),
            "computed_minus_applied_tol_nm": float(COMPUTED_VS_APPLIED_TOL_NM),
            "guarded_reset_settle": True,
            "settle_ticks": int(settle_ticks),
            "reset_drop_clearance_m": float(reset_drop_clearance_m),
        },
        "attempted_count": len(ledger),
        "accepted_count": len(certified_records),
        "rejected_count": len(ledger) - len(certified_records),
        "accepted_per_cat": accepted_per_cat,
        "peak_total_vram_mib": round(peak_vram_mib, 1),
        "timing": {
            "launch_setup_s": round(launch_setup_s, 3),
            "rollout_all_s": round(rollout_all_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "accepted_demos_per_min_stage1": (
                round(60.0 * len(certified_records) / total_wall_s, 3) if total_wall_s > 0 else 0.0
            ),
            "batch_timings": batch_timings,
        },
        "certified_records": certified_records,
        "ledger": ledger,
    }
    receipt_path = cert_dir / "stage1_cert_receipt.json"
    tmp_receipt = receipt_path.with_suffix(".json.tmp")
    tmp_receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp_receipt.replace(receipt_path)
    return result


def run_stage2_task_batched_render_and_export(
    certified_records: Sequence[Mapping[str, Any]],
    *,
    task_id: str,
    out_dir: Path,
    num_envs: int = 1,
    render_warmup_frames: int = 8,
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    device: str = "cuda:0",
    max_total_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
    seed_ledger: Sequence[Mapping[str, Any]] | None = None,
    robot_usd_path: Path | None = None,
    dual_asset_contract: Mapping[str, Any] | None = None,
    stage1_receipt_path: Path | None = None,
    owner_receipt_path: Path | None = None,
    expected_profile_id: str | None = None,
    expected_calibration_id: str | None = None,
    expected_effective_scene_digest: str | None = None,
    expected_job_identity_digest: str | None = None,
    expected_stage1_receipt_sha256: str | None = None,
    supported_source_proof: Mapping[str, Any] | None = None,
    expected_stage1_run_request_digest: str | None = None,
    stage2_run_request_digest: str | None = None,
    expected_run_request_digest: str | None = None,
    expected_job_spec_digest: str | None = None,
    scene_overrides: Mapping[str, Any] | None = None,
    allow_noncanonical_robot_usd: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
    motor_profile_name: str = "ov_physx_fallback",
    renderer_variant: str = "ovrtx_pathtraced",
    resolution_hw: tuple[int, int] = M16_IMAGE_HW,
    arm_layout_preset: str = "tabletop_parallel_v1",
    home_pose_preset: str = "folded_home_v1",
    overview_camera_preset: str | None = None,
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
    max_readback_err: float = 1e-5,
    min_frame_luma: float = 25.0,
    min_frame_std: float = 5.0,
    stats_samples_per_ep: int = 4,
    verify_ffprobe: bool = True,
    compute_sha256: bool = True,
    vectorized_pose_pack: bool = False,
    pack_waves_by_length: bool = False,
    encode_queue_depth: int = 0,
    ffmpeg_threads: int | None = None,
) -> dict[str, Any]:
    """Task-aware batched state-aligned Stage 2 render + LeRobot v3.0 export.

    Enforces full ``validate_stage1_cert_gate`` with actual USD bytes AND
    owner-produced Stage 1 provenance strictly on CPU BEFORE importing ``torch``.
    """
    if task_id == "multicolor_cube_sort_v1" and supported_source_proof is not None and (
        num_envs != 1 or not verify_ffprobe or not compute_sha256 or allow_noncanonical_robot_usd
        or not expected_stage1_receipt_sha256 or not expected_stage1_run_request_digest
        or resolution_hw != (480,480) or renderer_variant != "ovrtx_pathtraced"
    ):
        raise ValueError("Supported same-color Stage2 with pinned proof requires N1 rendering and complete video/hash guards")
    if task_id == "multicolor_cube_sort_v1" and supported_source_proof is None and (
        not verify_ffprobe or not compute_sha256 or allow_noncanonical_robot_usd
    ):
        raise ValueError("Supported same-color Stage2 requires canonical USD and complete video/hash verification")
    if type(encode_queue_depth) is not int or not (0 <= encode_queue_depth <= 64):
        raise ValueError(f"encode_queue_depth must be strict int in [0, 64], got {encode_queue_depth!r}")
    if ffmpeg_threads is not None and (type(ffmpeg_threads) is not int or ffmpeg_threads < 1):
        raise ValueError(f"ffmpeg_threads must be strict int >= 1 or None, got {ffmpeg_threads!r}")
    if task_id == "cooperative_stack_bimanual_supported_v0" and (
        num_envs != 1 or not verify_ffprobe or not compute_sha256 or allow_noncanonical_robot_usd
        or not expected_stage1_receipt_sha256 or not expected_stage1_run_request_digest or supported_source_proof is None
        or resolution_hw != (480,480) or renderer_variant != "ovrtx_pathtraced"
    ):
        raise ValueError("Hard3 Stage2 requires exact reviewed physical source, N1 rendering and complete video/hash guards.")
    if task_id not in _MULTI_OBJECT_STAGE_TASKS:
        raise ValueError(
            f"run_stage2_task_batched_render_and_export supports only {list(_MULTI_OBJECT_STAGE_TASKS)}, got {task_id!r}"
        )
    if not certified_records:
        raise ValueError("certified_records must be non-empty")
    if stage1_receipt_path is None:
        raise ValueError("stage1_receipt_path is required for Stage 2 rendering")
    if robot_usd_path is None:
        raise ValueError("robot_usd_path is required for Stage 2 rendering")
    if owner_receipt_path is None:
        raise ValueError("owner_receipt_path is required for Stage 2 rendering")

    from bimanual_so101.factory.contracts import canonical_so101_embodiment
    from bimanual_so101.factory.profiles import CANONICAL_CALIBRATION_ID, validate_stage1_cert_gate
    from bimanual_so101.factory.tasks import TASK_REGISTRY

    receipt_p = Path(stage1_receipt_path).expanduser().resolve()
    resolved_usd = Path(robot_usd_path).expanduser().resolve()
    resolved_owner = Path(owner_receipt_path).expanduser().resolve()
    exp_s1_rr = expected_stage1_run_request_digest or expected_run_request_digest
    exp_scene = TASK_REGISTRY[task_id].scene_spec.spec_digest()
    exp_emb = canonical_so101_embodiment(arm_layout_preset=arm_layout_preset, home_pose_preset=home_pose_preset).spec_digest()

    gate_res = validate_stage1_cert_gate(
        receipt_p,
        expected_task_id=task_id,
        expected_scene_digest=exp_scene,
        expected_embodiment_digest=exp_emb,
        expected_calibration_id=expected_calibration_id or CANONICAL_CALIBRATION_ID,
        expected_motor_profile=motor_profile_name,
        expected_profile_id=expected_profile_id,
        expected_environment_profile=environment_profile,
        robot_usd_path=resolved_usd,
        owner_receipt_path=resolved_owner,
        allow_seed_pools=allow_seed_pools,
        require_robot_usd_sha=True,
        require_owner_provenance=True,
        allow_noncanonical_robot_usd=bool(allow_noncanonical_robot_usd),
        expected_effective_scene_digest=expected_effective_scene_digest,
        expected_job_identity_digest=expected_job_identity_digest,
        expected_receipt_sha256=expected_stage1_receipt_sha256,
        supported_source_proof=supported_source_proof,
        expected_run_request_digest=exp_s1_rr,
        expected_job_spec_digest=expected_job_spec_digest,
    )
    if gate_res.get("ready_for_stage2_render") is not True:
        raise ValueError(
            f"Stage 1 gate refused live Stage 2 render for {task_id} (gate_status={gate_res.get('gate_status')!r})"
        )

    receipt_dir = receipt_p.parent

    def _norm_rec_tuple(recs: Sequence[Mapping[str, Any]]) -> list[tuple[str, int, str, str, int]]:
        out = []
        for r in recs:
            raw_p = Path(str(r.get("cert_npz_path", "")))
            res_p = (raw_p if raw_p.is_absolute() else (receipt_dir / raw_p)).resolve()
            out.append((str(r.get("category", "")), int(r.get("seed", -1)), str(res_p), str(r.get("cert_npz_sha256", "")), int(r.get("steps_executed", -1))))
        return sorted(out)

    if _norm_rec_tuple(certified_records) != _norm_rec_tuple(gate_res["certified_records"]):
        raise ValueError("Stage 2 certified_records do not match validated stage1_receipt_path contents")
    if seed_ledger is not None and list(seed_ledger) != list(gate_res["ledger"]):
        raise ValueError("Stage 2 seed_ledger does not match validated stage1_receipt_path ledger")

    dual_assets = check_stage1_dual_evidence(receipt_p, resolved_owner, dual_asset_contract, resolved_usd)
    resolved_scene_ov = _resolve_stage2_task_scene_overrides(
        task_id,
        gate_res["provenance"],
        explicit_scene_overrides=scene_overrides,
    )
    js_prov = gate_res["provenance"].get("job_spec")
    if isinstance(js_prov, Mapping):
        if str(js_prov.get("renderer_variant", "none")) != "none" and str(js_prov["renderer_variant"]) != str(renderer_variant):
            raise ValueError(
                f"Stage 2 renderer_variant={renderer_variant!r} != Stage 1 JobSpec {js_prov['renderer_variant']!r}"
            )
        if list(js_prov.get("resolution_hw") or []) != [int(resolution_hw[0]), int(resolution_hw[1])]:
            raise ValueError(
                f"Stage 2 resolution_hw={list(resolution_hw)} != Stage 1 JobSpec {js_prov.get('resolution_hw')!r}"
            )
        if int(js_prov.get("num_render_envs", -1)) != max(1, int(num_envs)):
            raise ValueError(
                f"Stage 2 num_envs={max(1, int(num_envs))} != Stage 1 JobSpec num_render_envs={js_prov.get('num_render_envs')!r}"
            )
        if js_prov.get("overview_camera_preset") is not None and js_prov.get("overview_camera_preset") != overview_camera_preset:
            raise ValueError(
                f"Stage 2 overview_camera_preset={overview_camera_preset!r} != Stage 1 JobSpec {js_prov.get('overview_camera_preset')!r}"
            )
        if str(js_prov.get("arm_layout_preset")) != str(arm_layout_preset):
            raise ValueError(
                f"Stage 2 arm_layout_preset={arm_layout_preset!r} != Stage 1 JobSpec {js_prov.get('arm_layout_preset')!r}"
            )
        if str(js_prov.get("home_pose_preset")) != str(home_pose_preset):
            raise ValueError(
                f"Stage 2 home_pose_preset={home_pose_preset!r} != Stage 1 JobSpec {js_prov.get('home_pose_preset')!r}"
            )
        if str(js_prov.get("environment_profile")) != str(environment_profile):
            raise ValueError(
                f"Stage 2 environment_profile={environment_profile!r} != Stage 1 JobSpec {js_prov.get('environment_profile')!r}"
            )
        from bimanual_so101.factory.contracts import normalize_custom_camera_poses

        js_cams = normalize_custom_camera_poses(js_prov.get("custom_camera_poses"))
        req_cams = normalize_custom_camera_poses(custom_camera_poses)
        if req_cams != js_cams:
            raise ValueError(
                f"Stage 2 custom_camera_poses={req_cams} != Stage 1 JobSpec {js_cams}"
            )

    req_objs = _parse_task_required_objects(task_id, resolved_scene_ov)
    task_prompt = TASK_REGISTRY[task_id].language_intent
    ledger_by_key = {
        (str(r.get("category", "")), int(r.get("seed", -1))): r
        for r in gate_res["ledger"]
        if isinstance(r, Mapping)
    }
    s2_seed_purpose = "clean100_repro" if (allow_seed_pools and "clean100_train" in allow_seed_pools) else "fresh_generation"
    supported_source_context = None
    if task_id == "cooperative_stack_bimanual_supported_v0":
        from bimanual_so101.factory.tasks.supported_three.stage2_admission import verify_source
        supported_source_context = verify_source(receipt_p,resolved_owner,expected_stage1_receipt_sha256,supported_source_proof)
    if task_id == "multicolor_cube_sort_v1" and supported_source_proof is not None:
        from bimanual_so101.factory.tasks.multicolor_stage2_admission import verify_source
        supported_source_context = verify_source(receipt_p,resolved_owner,expected_stage1_receipt_sha256,supported_source_proof)
    episode_export_bundles: dict[tuple[str, int], dict[str, Any]] = {}
    for rec in certified_records:
        ekey = (str(rec["category"]), int(rec["seed"]))
        episode_export_bundles[ekey] = extract_stage2_task_episode_export_bundle(
            task_id,
            rec,
            ledger_by_key.get(ekey),
            receipt_dir=receipt_dir,
            scene_provenance=gate_res["provenance"],
            seed_purpose=s2_seed_purpose,
            allow_seed_pools=allow_seed_pools,
            verify_npz_bytes=True,
            supported_source_context=supported_source_context,
        )

    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    from bimanual_so101.sim.newton_runtime import _to_numpy
    from bimanual_so101.sim.task_scene_builders import build_task_native_scene_cfg

    out_dir = Path(out_dir)
    ds_root = out_dir / "lerobot_v3_dataset"
    ds_root.mkdir(parents=True, exist_ok=True)
    n_envs = max(1, int(num_envs))
    contract = build_contract_for_profile(environment_profile)
    h, w = int(resolution_hw[0]), int(resolution_hw[1])
    eff_ffmpeg_threads = int(ffmpeg_threads) if ffmpeg_threads is not None else (1 if n_envs >= 4 else None)
    dt_cam = float(M16_DECIMATION) / float(M16_PHYSICS_HZ)

    t_total0 = time.perf_counter()
    cfg = build_task_native_scene_cfg(
        task_id,
        physics_backend="ov_physx",
        renderer_variant=renderer_variant,
        motor_profile_name=motor_profile_name,
        num_envs=n_envs,
        enable_cameras=True,
        enable_contacts=False,
        environment_profile=environment_profile,
        arm_layout_preset=arm_layout_preset,
        home_pose_preset=home_pose_preset,
        resolution_hw=(h, w),
        overview_camera_preset=overview_camera_preset,
        custom_camera_poses=custom_camera_poses,
        scene_overrides=resolved_scene_ov or None,
        robot_usd_path=resolved_usd,
    )
    launch_args = {"headless": True, "visualizer": "none", "device": str(device), "enable_cameras": True}

    peak_vram_mib = 0.0
    max_q_err_all = 0.0
    max_obj_err_all = 0.0
    min_luma_seen = 999.0
    min_std_seen = 999.0
    rgb_samples: dict[str, list[np.ndarray]] = {cam: [] for cam in M16_CAMERA_KEYS}
    unified_episodes: list[dict[str, Any]] = []
    ep_provenance: list[dict[str, Any]] = []
    batch_timings: list[dict[str, Any]] = []
    total_frames_rendered = 0

    def _sample_vram(label: str) -> float | None:
        nonlocal peak_vram_mib
        used = check_vram_budget(max_total_vram_mib, label)
        if used is not None and used > peak_vram_mib:
            peak_vram_mib = used
        return used

    from bimanual_so101.data.stage2_pack import prepare_task_stage2_pose_batch, schedule_stage2_waves

    wave_plan = schedule_stage2_waves(
        certified_records,
        n_envs,
        pack_by_length=bool(pack_waves_by_length),
    )
    inter_env_checks = 0
    min_inter_env_mae_seen = 999.0
    with launch_simulation(cfg, launch_args):
        sim = SimulationContext(cfg.sim)
        scene = InteractiveScene(cfg.scene)
        sim.reset()
        left_arm = scene["left_arm"]
        right_arm = scene["right_arm"]
        left_names = list(left_arm.joint_names)
        right_names = list(right_arm.joint_names)
        origins_np = _to_numpy(scene.env_origins).astype(np.float64)
        obj_handles = {oname: scene[cfg.object_attr_map[oname]] for oname in req_objs}
        if task_id == "multicolor_cube_sort_v1":
            from bimanual_so101.sim.scene_multicolor_sort import verify_native_same_color_materials
            _verify_stage2_multicolor_bin_colors(
                cfg.bin_colors_rgb,
                supported_source_context=supported_source_context,
                episode_export_bundles=episode_export_bundles,
            )
            verify_native_same_color_materials(sim.stage,scene.env_prim_paths,cfg.bin_colors_rgb)
        cam_objs = {cam: scene[cam] for cam in M16_CAMERA_KEYS}
        launch_setup_s = time.perf_counter() - t_total0
        _sample_vram("task_stage2_post_launch")
        t_render_all0 = time.perf_counter()

        for batch_idx, indexed_batch in enumerate(wave_plan["waves"]):
            ep_indices = [int(ep_i) for ep_i, _ in indexed_batch]
            batch = [rec for _, rec in indexed_batch]
            b_sz = len(batch)
            loaded: list[dict[str, Any]] = []
            for rec in batch:
                raw_npz_p = Path(str(rec["cert_npz_path"]))
                npz_p = (raw_npz_p if raw_npz_p.is_absolute() else (receipt_dir / raw_npz_p)).resolve()
                with np.load(npz_p, allow_pickle=False) as arc:
                    obj_names_npz = tuple(str(x) for x in arc["object_names"].tolist())
                    if obj_names_npz != req_objs:
                        raise ValueError(
                            f"Stage 2 NPZ object_names {list(obj_names_npz)} != required {list(req_objs)} ({npz_p.name})"
                        )
                    loaded.append(
                        {
                            "q_20hz": np.asarray(arc["q_20hz"], dtype=np.float64),
                            "qd_20hz": np.asarray(arc["qd_20hz"], dtype=np.float64),
                            "objects_20hz_xyzw": np.asarray(arc["objects_20hz_xyzw"], dtype=np.float64),
                            "object_names": obj_names_npz,
                            "states_12": np.asarray(arc["states_12"], dtype=np.float32),
                            "states_36": np.asarray(arc["states_36"], dtype=np.float32),
                            "actions_12": np.asarray(arc["actions_12"], dtype=np.float32),
                            "actions_delta_12": np.asarray(arc["actions_delta_12"], dtype=np.float32),
                        }
                    )
            ep_lens = [int(pl["q_20hz"].shape[0]) for pl in loaded]
            t_max = max(ep_lens)
            mid_tick = t_max // 2
            packed = (
                prepare_task_stage2_pose_batch(loaded, req_objs, left_names, right_names, n_envs)
                if vectorized_pose_pack
                else None
            )
            sample_tick_sets = [
                {int(x) for x in np.unique(np.linspace(0, el - 1, max(1, min(int(stats_samples_per_ep), el)), dtype=int))}
                for el in ep_lens
            ]
            t_b0 = time.perf_counter()

            with contextlib.ExitStack() as stack:
                writers: dict[tuple[int, str], StreamingMP4Writer] = {}
                for i in range(b_sz):
                    ep_idx = ep_indices[i]
                    for cam_name in M16_CAMERA_KEYS:
                        mp4_p = ds_root / "videos" / f"observation.images.{cam_name}" / "chunk-000" / f"file-{ep_idx:03d}.mp4"
                        writers[(i, cam_name)] = stack.enter_context(
                            StreamingMP4Writer(
                                mp4_p,
                                width=w,
                                height=h,
                                fps=M16_CONTROL_HZ,
                                backend="ffmpeg",
                                allow_stub=False,
                                threads=eff_ffmpeg_threads,
                                queue_depth=int(encode_queue_depth),
                            )
                        )
                origins_t = torch.as_tensor(origins_np, dtype=torch.float32, device=scene.device)
                zeros_v6 = torch.zeros((n_envs, 6), dtype=torch.float32, device=scene.device)
                for t in range(t_max):
                    if packed is not None:
                        lq_t = packed["lq_nat"][t]
                        rq_t = packed["rq_nat"][t]
                        lqd_t = packed["lqd_nat"][t]
                        rqd_t = packed["rqd_nat"][t]
                        q_exp_mat = packed["q_exp"][t]
                        objs_p_t = packed["objects_p"][t]
                        left_arm.write_joint_state_to_sim(torch.as_tensor(lq_t, device=scene.device), torch.as_tensor(lqd_t, device=scene.device))
                        right_arm.write_joint_state_to_sim(torch.as_tensor(rq_t, device=scene.device), torch.as_tensor(rqd_t, device=scene.device))
                        for oi, oname in enumerate(req_objs):
                            p_t = torch.as_tensor(objs_p_t[:, oi, :], dtype=torch.float32, device=scene.device).clone()
                            p_t[:, :3] += origins_t
                            obj_handles[oname].write_root_link_pose_to_sim(p_t)
                            obj_handles[oname].write_root_com_velocity_to_sim(zeros_v6)
                        q_exp = [q_exp_mat[ei] for ei in range(b_sz)]
                        objs_exp = {on: [objs_p_t[ei, oi] for ei in range(b_sz)] for oi, on in enumerate(req_objs)}
                    else:
                        lq_t = np.zeros((n_envs, len(left_names)), dtype=np.float32)
                        lqd_t = np.zeros((n_envs, len(left_names)), dtype=np.float32)
                        rq_t = np.zeros((n_envs, len(right_names)), dtype=np.float32)
                        rqd_t = np.zeros((n_envs, len(right_names)), dtype=np.float32)
                        q_exp = []
                        objs_exp = {on: [] for on in req_objs}
                        for ei in range(n_envs):
                            src_i = ei if ei < b_sz else 0
                            ti = min(t, ep_lens[src_i] - 1)
                            q12 = loaded[src_i]["q_20hz"][ti]
                            qd12 = loaded[src_i]["qd_20hz"][ti]
                            lt, rt = to_native_arm_targets(q12, left_names, right_names)
                            l_vd, r_vd = to_native_arm_targets(qd12, left_names, right_names)
                            lq_t[ei], rq_t[ei] = lt, rt
                            lqd_t[ei], rqd_t[ei] = l_vd, r_vd
                            if ei < b_sz:
                                q_exp.append(q12)
                        left_arm.write_joint_state_to_sim(torch.as_tensor(lq_t, device=scene.device), torch.as_tensor(lqd_t, device=scene.device))
                        right_arm.write_joint_state_to_sim(torch.as_tensor(rq_t, device=scene.device), torch.as_tensor(rqd_t, device=scene.device))
                        for oi, oname in enumerate(req_objs):
                            poses_7 = np.zeros((n_envs, 7), dtype=np.float32)
                            for ei in range(n_envs):
                                src_i = ei if ei < b_sz else 0
                                ti = min(t, ep_lens[src_i] - 1)
                                pose = loaded[src_i]["objects_20hz_xyzw"][ti, oi, :7]
                                poses_7[ei] = pose
                                if ei < b_sz:
                                    objs_exp[oname].append(pose.copy())
                            p_t = torch.as_tensor(poses_7, dtype=torch.float32, device=scene.device)
                            p_t[:, :3] += origins_t
                            obj_handles[oname].write_root_link_pose_to_sim(p_t)
                            obj_handles[oname].write_root_com_velocity_to_sim(zeros_v6)
                    scene.write_data_to_sim()
                    sim.forward()

                    lq_rb = _to_numpy(left_arm.data.joint_pos).astype(np.float64)
                    rq_rb = _to_numpy(right_arm.data.joint_pos).astype(np.float64)
                    obj_rb = {on: _to_numpy(obj_handles[on].data.root_state_w).astype(np.float64) for on in req_objs}
                    for i in range(b_sz):
                        if t >= ep_lens[i]:
                            continue
                        q_got = from_native_arm_state(lq_rb[i], rq_rb[i], left_names, right_names)
                        q_err = float(np.max(np.abs(q_got - q_exp[i])))
                        max_q_err_all = max(max_q_err_all, q_err)
                        if q_err > float(max_readback_err):
                            raise RuntimeError(f"Task Stage 2 q readback mismatch ep={ep_indices[i]} t={t}: {q_err:.3e}")
                        for on in req_objs:
                            st = obj_rb[on][i].copy()
                            st[:3] -= origins_np[i]
                            o_err = float(np.max(np.abs(st[:7] - objs_exp[on][i])))
                            max_obj_err_all = max(max_obj_err_all, o_err)
                            if o_err > float(max_readback_err):
                                raise RuntimeError(f"Task Stage 2 {on} readback mismatch ep={ep_indices[i]} t={t}: {o_err:.3e}")

                    n_renders = (1 + max(0, int(render_warmup_frames))) if t == 0 else 1
                    for _ in range(n_renders):
                        sim.render()
                        for cam_name in M16_CAMERA_KEYS:
                            cam_objs[cam_name].update(dt=dt_cam, force_recompute=True)

                    cam_batches: dict[str, np.ndarray] = {}
                    for cam_name in M16_CAMERA_KEYS:
                        rgb_raw = cam_objs[cam_name].data.output["rgb"][:b_sz, ..., :3]
                        arr = _to_numpy(rgb_raw)
                        if arr.dtype != np.uint8:
                            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
                        cam_batches[cam_name] = np.ascontiguousarray(arr)
                    if b_sz >= 2 and t in (0, mid_tick):
                        for cam_name in M16_CAMERA_KEYS:
                            min_cam_req = 0.5 if cam_name == "overview" else 0.01
                            cb = cam_batches[cam_name]
                            for a_i in range(b_sz):
                                for b_i in range(a_i + 1, b_sz):
                                    if t >= ep_lens[a_i] or t >= ep_lens[b_i]:
                                        continue
                                    mae = float(np.mean(np.abs(cb[a_i].astype(np.float32) - cb[b_i].astype(np.float32))))
                                    min_inter_env_mae_seen = min(min_inter_env_mae_seen, mae)
                                    inter_env_checks += 1
                                    if mae < min_cam_req:
                                        raise RuntimeError(
                                            f"Inter-env camera leakage suspected cam={cam_name} t={t} "
                                            f"env {a_i} vs {b_i}: MAE={mae:.3f} < {min_cam_req}"
                                        )
                    for cam_name in M16_CAMERA_KEYS:
                        for i in range(b_sz):
                            if t >= ep_lens[i]:
                                continue
                            fr = cam_batches[cam_name][i]
                            if t in sample_tick_sets[i]:
                                luma = float(np.mean(fr))
                                std = float(np.std(fr))
                                min_luma_seen = min(min_luma_seen, luma)
                                min_std_seen = min(min_std_seen, std)
                                if luma < float(min_frame_luma) or std < float(min_frame_std):
                                    raise RuntimeError(
                                        f"Bad rendered frame ep={ep_indices[i]} cam={cam_name} t={t}: "
                                        f"luma={luma:.2f}, std={std:.2f}"
                                    )
                                rgb_samples[cam_name].append(fr[None, ...])
                            writers[(i, cam_name)].write_frame(fr)
                    for i in range(b_sz):
                        if t < ep_lens[i]:
                            total_frames_rendered += 1

            for i, rec in enumerate(batch):
                ep_idx = ep_indices[i]
                pl = loaded[i]
                ekey = (str(rec["category"]), int(rec["seed"]))
                ep_bundle = episode_export_bundles.get(ekey) or {"task_prompt": task_prompt, "task_metadata": {}}
                ep_prompt = str(ep_bundle["task_prompt"])
                ep_task_meta = dict(ep_bundle.get("task_metadata") or {})
                unified_episodes.append(
                    {
                        "episode_index": ep_idx,
                        "accepted": True,
                        "task_prompt": ep_prompt,
                        "states_12": pl["states_12"],
                        "states_36": pl["states_36"],
                        "actions_12": pl["actions_12"],
                        "actions_delta_12": pl["actions_delta_12"],
                    }
                )
                prov_entry: dict[str, Any] = {
                    "episode_index": ep_idx,
                    "category": str(rec["category"]),
                    "seed": int(rec["seed"]),
                    "steps_executed": int(ep_lens[i]),
                    "task_id": task_id,
                    "task_prompt": ep_prompt,
                }
                if ep_task_meta:
                    prov_entry["task_metadata"] = ep_task_meta
                ep_provenance.append(prov_entry)
            batch_timings.append(
                {
                    "batch_idx": batch_idx,
                    "batch_size": b_sz,
                    "t_max": t_max,
                    "wall_s": round(time.perf_counter() - t_b0, 3),
                    "total_vram_mib": _sample_vram(f"task_stage2_batch_{batch_idx}"),
                }
            )
        render_all_s = time.perf_counter() - t_render_all0

    unified_episodes.sort(key=lambda e: int(e["episode_index"]))
    ep_provenance.sort(key=lambda e: int(e["episode_index"]))
    if [int(e["episode_index"]) for e in unified_episodes] != list(range(len(certified_records))):
        raise RuntimeError("Task Stage 2 finalization failed episode_index ordering invariant")

    t_fin0 = time.perf_counter()
    export_summary = write_unified_lerobot_v3_from_streamed_episodes(
        ds_root,
        unified_episodes,
        fps=M16_CONTROL_HZ,
        task_prompt=task_prompt,
        camera_keys=M16_CAMERA_KEYS,
        image_hw=(h, w),
        rgb_samples_per_cam=rgb_samples,
        video_backends=("ffmpeg",),
        category_tag=f"{task_id}_unified",
        require_accepted=True,
    )
    _write_contract_json(out_dir / "camera_and_action_contract.json", contract)
    _write_contract_json(ds_root / "camera_and_action_contract.json", contract)
    task_meta = {
        "task_id": task_id,
        "task_prompt": task_prompt,
        "resolution_hw": [h, w],
        "renderer_variant": renderer_variant,
        "arm_layout_preset": arm_layout_preset,
        "home_pose_preset": home_pose_preset,
        "overview_camera_preset": overview_camera_preset,
        "custom_camera_poses": {k: dict(v) for k, v in (custom_camera_poses or {}).items()},
        "inter_env_checks": int(inter_env_checks),
        "min_inter_env_mae": round(float(min_inter_env_mae_seen), 3) if inter_env_checks > 0 else None,
    }
    for base_p in (out_dir, ds_root):
        cp = base_p / "camera_and_action_contract.json"
        doc_c = json.loads(cp.read_text(encoding="utf-8"))
        doc_c["task_override"] = task_meta
        cp.write_text(json.dumps(doc_c, indent=2) + "\n", encoding="utf-8")

    ffprobe_mismatches: list[dict[str, Any]] = []
    cam_counts_by_ep: dict[int, dict[str, int]] = {}
    if verify_ffprobe:
        for prov in ep_provenance:
            ep_idx = int(prov["episode_index"])
            exp_len = int(prov["steps_executed"])
            cam_counts_by_ep[ep_idx] = {}
            for cam in M16_CAMERA_KEYS:
                mp4 = ds_root / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{ep_idx:03d}.mp4"
                info = ffprobe_video_info(mp4)
                cam_counts_by_ep[ep_idx][cam] = int(info["frame_count"])
                if info["frame_count"] != exp_len or info["width"] != w or info["height"] != h:
                    ffprobe_mismatches.append({"episode_index": ep_idx, "camera": cam, "expected_frames": exp_len, "got": info})
        if ffprobe_mismatches:
            raise RuntimeError(f"ffprobe mismatches found: {ffprobe_mismatches[:5]}")

    causal36_receipt, causal36_sha = verify_and_write_stage2_causal36_receipt(
        ds_root=ds_root,
        out_dir=out_dir,
        certified_records=certified_records,
        ep_provenance=ep_provenance,
        contract=contract,
        resolve_base=stage1_receipt_path.parent if stage1_receipt_path is not None else None,
        camera_frame_counts_by_ep=cam_counts_by_ep if verify_ffprobe else None,
        expected_fps=M16_CONTROL_HZ,
    )

    sha256_manifest: dict[str, str] = {}
    if compute_sha256:
        for rel in (
            "meta/info.json",
            "meta/tasks.parquet",
            "meta/stats.json",
            "meta/episodes/chunk-000/file-000.parquet",
            "data/chunk-000/file-000.parquet",
            "camera_and_action_contract.json",
        ):
            sha256_manifest[rel] = sha256_file(ds_root / rel)
        for prov in ep_provenance:
            ep_idx = int(prov["episode_index"])
            for cam in M16_CAMERA_KEYS:
                rel = f"videos/observation.images.{cam}/chunk-000/file-{ep_idx:03d}.mp4"
                sha256_manifest[rel] = sha256_file(ds_root / rel)
        (out_dir / "sha256_manifest.json").write_text(json.dumps(sha256_manifest, indent=2) + "\n", encoding="utf-8")

    finalize_hash_s = time.perf_counter() - t_fin0
    total_wall_s = time.perf_counter() - t_total0
    orig_s1_rr = gate_res["provenance"].get("run_request_digest")
    manifest = {
        "schema_version": "hybrid_two_stage_dataset_manifest_v1",
        "dual_asset_contract": verify_asset_contract(dual_assets, resolved_usd),
        "dual_asset_contract_digest": dual_asset_contract_digest(dual_assets),
        "effective_scene_digest": expected_effective_scene_digest or gate_res["provenance"].get("effective_scene_digest"),
        "job_identity_digest": expected_job_identity_digest or gate_res["provenance"].get("job_identity_digest"),
        "stage1_receipt_sha256": gate_res.get("receipt_sha256"),
        "stage1_run_request_digest": orig_s1_rr,
        "stage2_run_request_digest": stage2_run_request_digest,
        "run_request_digest": stage2_run_request_digest or orig_s1_rr,
        "job_spec": dict(js_prov) if isinstance(js_prov, Mapping) else None,
        "job_spec_digest": gate_res["provenance"].get("job_spec_digest"),
        "scene_overrides": dict(resolved_scene_ov),
        "task_id": task_id,
        "environment_profile": environment_profile,
        "physics_backend": "ov_physx",
        "renderer_variant": renderer_variant,
        "resolution_hw": [h, w],
        "motor_profile": motor_profile_name,
        "num_render_envs": n_envs,
        "render_warmup_frames": int(render_warmup_frames),
        "total_episodes": len(unified_episodes),
        "total_frames": int(export_summary["total_frames"]),
        "total_frames_rendered": int(total_frames_rendered),
        "quality_checks": {
            "max_q_readback_err": float(max_q_err_all),
            "max_obj_readback_err": float(max_obj_err_all),
            "min_sampled_luma": round(float(min_luma_seen), 3),
            "min_sampled_std": round(float(min_std_seen), 3),
            "ffprobe_verified": bool(verify_ffprobe),
            "ffprobe_mismatches": len(ffprobe_mismatches),
            "sha256_count": len(sha256_manifest),
            "causal_36d_verified": bool(causal36_receipt["ok"]),
            "stage2_causal_36d_receipt_sha256": causal36_sha,
        },
        "causal_36d_summary": {
            "checked_episodes": causal36_receipt["checked_episodes"],
            "total_rows_checked": causal36_receipt["total_rows_checked"],
            "first_row_mismatch_count": causal36_receipt["first_row_mismatch_count"],
            "intra_episode_mismatch_count": causal36_receipt["intra_episode_mismatch_count"],
            "informative_rows": causal36_receipt["informative_rows"],
            "informative_leak_rows": causal36_receipt["informative_leak_rows"],
            "constant_target_episodes": causal36_receipt["constant_target_episodes"],
        },
        "peak_total_vram_mib": round(peak_vram_mib, 1),
        "timing": {
            "launch_setup_s": round(launch_setup_s, 3),
            "render_encode_all_s": round(render_all_s, 3),
            "finalize_hash_s": round(finalize_hash_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "accepted_demos_per_min_stage2": (
                round(60.0 * len(unified_episodes) / total_wall_s, 3) if total_wall_s > 0 else 0.0
            ),
            "vectorized_pose_pack": bool(vectorized_pose_pack),
            "pack_waves_by_length": bool(pack_waves_by_length),
            "encode_queue_depth": int(encode_queue_depth),
            "ffmpeg_threads": eff_ffmpeg_threads,
            "baseline_wave_ticks": wave_plan["baseline_wave_ticks"],
            "scheduled_wave_ticks": wave_plan["scheduled_wave_ticks"],
            "saved_wave_ticks": wave_plan["saved_wave_ticks"],
            "batch_timings": batch_timings,
        },
        "export_summary": export_summary,
        "episode_provenance": ep_provenance,
        "seed_ledger": list(seed_ledger) if seed_ledger is not None else [],
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


__all__ = [
    "CANONICAL_DISTRACTOR_SLOTS",
    "DEFAULT_MAX_TOTAL_VRAM_MIB",
    "WORKSPACE_MODES",
    "_execute_guarded_task_stage1_batch",
    "_load_task_plan_case_trajectory",
    "_resolve_stage2_task_scene_overrides",
    "_run_canonical_guarded_reset_settle",
    "_select_next_certification_batch",
    "check_vram_budget",
    "exact_contact_frames_batched_ov_physx",
    "extract_stage2_task_episode_export_bundle",
    "ffprobe_video_info",
    "is_physical_evaluator_failure",
    "load_stage1_cert_receipt",
    "plan_schedulegen_cases_parallel",
    "query_total_gpu_vram_mib",
    "run_stage1_batched_certification",
    "run_stage1_task_batched_certification",
    "run_stage2_batched_render_and_export",
    "run_stage2_task_batched_render_and_export",
    "sha256_file",
]
