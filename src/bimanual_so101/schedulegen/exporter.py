"""Exporters for ScheduleGen replay bundles, benchmark summaries, and LeRobot v3.0 datasets."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from bimanual_so101.schedulegen.contracts import (
    ARM_STEP_DELTA_MAX_RAD,
    CAMERA_CUBE_MIN_CLEARANCE_M,
    CANONICAL_PHASE_NAMES,
    CONTROL_FPS,
    DT_S,
    GRIPPER_STEP_DELTA_MAX_RAD,
    GRIPPER_TABLE_MIN_Z_M,
    INTER_ARM_SAFETY_MARGIN_M,
    JOINT_LIMITS_12D_RAD,
    JOINT_ORDER,
    ScheduledDemonstration,
    WRIST_CAMERA_TABLE_MIN_Z_M,
    compute_phase_boundaries,
)

TASK_PROMPT: str = (
    "Pick up the cube with the left arm, hand it over in mid-air to the right arm, "
    "place it in the basket, and return both arms to home."
)
CONTRACT_SCHEMA_VERSION: str = "m6_camera_and_action_contract_v2"
REPLAY_SCHEMA_VERSION: str = "schedulegen_bimanual_replay_v1"

_DELTA_EPS: float = 1e-7
_LIMIT_EPS: float = 1e-6


def evaluate_episode_gates(demo: ScheduledDemonstration) -> dict[str, bool]:
    """Evaluate TaskEvaluator physical, clearance, step-delta, and joint-limit gates."""
    m = demo.metrics
    q = np.asarray(demo.joint_targets_12d, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 12 or len(q) == 0:
        in_limits = False
        arm_delta_ok = False
        gripper_delta_ok = False
    else:
        in_limits = bool(
            np.all(q >= JOINT_LIMITS_12D_RAD[:, 0] - _LIMIT_EPS)
            and np.all(q <= JOINT_LIMITS_12D_RAD[:, 1] + _LIMIT_EPS)
        )
        if len(q) > 1:
            dq = np.abs(np.diff(q, axis=0))
            arm_cols = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
            grip_cols = [5, 11]
            max_arm = float(np.max(dq[:, arm_cols]))
            max_grip = float(np.max(dq[:, grip_cols]))
        else:
            max_arm = 0.0
            max_grip = 0.0
        arm_delta_ok = (
            max_arm <= ARM_STEP_DELTA_MAX_RAD + _DELTA_EPS
            and m.max_arm_step_delta_rad <= ARM_STEP_DELTA_MAX_RAD + _DELTA_EPS
        )
        gripper_delta_ok = (
            max_grip <= GRIPPER_STEP_DELTA_MAX_RAD + _DELTA_EPS
            and m.max_gripper_step_delta_rad <= GRIPPER_STEP_DELTA_MAX_RAD + _DELTA_EPS
        )

    gates = {
        "zero_conflict_violations": bool(m.zero_conflict_violations),
        "inter_arm_clearance": bool(
            m.min_inter_arm_clearance_mm >= INTER_ARM_SAFETY_MARGIN_M * 1000.0
        ),
        "camera_cube_clearance": bool(
            m.min_camera_cube_clearance_mm >= CAMERA_CUBE_MIN_CLEARANCE_M * 1000.0
        ),
        "gripper_table_clearance": bool(
            m.min_gripper_table_clearance_mm >= GRIPPER_TABLE_MIN_Z_M * 1000.0
        ),
        "camera_table_clearance": bool(
            m.min_camera_table_clearance_mm >= WRIST_CAMERA_TABLE_MIN_Z_M * 1000.0
        ),
        "distractor_clearance": bool(
            not demo.scene.distractors
            or (
                m.min_distractor_clearance_mm >= 5.0
                and m.min_carried_cube_distractor_clearance_mm >= 10.0
            )
        ),
        "right_after_left_pickup": bool(
            m.right_prestage_mode != "after_left_pickup"
            or m.right_motion_start_step >= m.left_lift_start_step
        ),
        "arm_step_delta": bool(arm_delta_ok),
        "gripper_step_delta": bool(gripper_delta_ok),
        "joint_limits": bool(in_limits),
    }
    gates["task_evaluator_passed"] = all(gates.values())
    return gates


def _scene_to_dict(demo: ScheduledDemonstration) -> dict[str, Any]:
    s = demo.scene
    return {
        "cube_xy": [float(s.cube_xy[0]), float(s.cube_xy[1])],
        "cube_yaw": float(s.cube_yaw),
        "handover_pos": [float(v) for v in s.handover_pos],
        "handover_yaw": float(s.handover_yaw),
        "basket_xy": [float(s.basket_xy[0]), float(s.basket_xy[1])],
        "lift_target_z_m": None if s.lift_target_z_m is None else float(s.lift_target_z_m),
        "template_style": str(s.template_style),
        "demo_category": str(s.demo_category),
        "correction_seed": int(s.correction_seed),
        "num_distractors": len(s.distractors),
    }


def _metrics_to_dict(demo: ScheduledDemonstration) -> dict[str, Any]:
    raw = asdict(demo.metrics)
    clean: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, (bool, np.bool_)):
            clean[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            clean[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            clean[k] = float(v)
        else:
            clean[k] = v
    return clean


def export_episode_replay(
    demo: ScheduledDemonstration, output_dir: str | Path, episode_idx: int
) -> dict[str, Path]:
    """Export one scheduled episode to Isaac Sim replay `.npz` and `.json` files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / f"episode_{episode_idx:04d}.npz"
    json_path = out_dir / f"episode_{episode_idx:04d}.json"

    joint_targets = np.asarray(demo.joint_targets_12d, dtype=np.float32)
    observation_state = np.asarray(demo.observation_state_12d, dtype=np.float32)
    action_delta_norm_12 = np.asarray(demo.action_delta_norm_12d, dtype=np.float32)
    timestamps = np.asarray(demo.timestamps_s, dtype=np.float32)

    np.savez(
        npz_path,
        joint_targets=joint_targets,
        observation_state=observation_state,
        action_delta_norm_12=action_delta_norm_12,
        timestamps=timestamps,
        cube_xy=np.asarray(demo.scene.cube_xy, dtype=np.float32),
        cube_yaw=np.asarray(demo.scene.cube_yaw, dtype=np.float32),
        handover_pos=np.asarray(demo.scene.handover_pos, dtype=np.float32),
        basket_xy=np.asarray(demo.scene.basket_xy, dtype=np.float32),
    )

    gates = evaluate_episode_gates(demo)
    phase_bounds = compute_phase_boundaries(demo.sync_events, int(joint_targets.shape[0]))
    payload: dict[str, Any] = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "action_contract_version": CONTRACT_SCHEMA_VERSION,
        "episode_index": int(episode_idx),
        "control_fps": int(CONTROL_FPS),
        "dt_s": float(DT_S),
        "num_steps": int(joint_targets.shape[0]),
        "joint_order": list(JOINT_ORDER),
        "objective": str(demo.objective),
        "scene": _scene_to_dict(demo),
        "sync_events": {str(k): int(v) for k, v in demo.sync_events.items()},
        "phase_boundaries": phase_bounds,
        "metrics": _metrics_to_dict(demo),
        "gate_checks": gates,
        "task_evaluator_passed": bool(gates["task_evaluator_passed"]),
        "left_skill_trace": list(demo.left_skill_trace),
        "right_skill_trace": list(demo.right_skill_trace),
        "joint_targets_rad": np.asarray(demo.joint_targets_12d, dtype=np.float64).tolist(),
        "npz_file": npz_path.name,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return {"npz": npz_path, "json": json_path}


def _agg_stats(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.min(arr)), float(np.max(arr))


def export_benchmark_summary(
    demos: list[ScheduledDemonstration], output_dir: str | Path
) -> Path:
    """Write aggregate mean/min/max benchmark statistics across all episodes."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "benchmark_summary.json"

    if not demos:
        summary: dict[str, Any] = {
            "num_episodes": 0,
            "objective": "none",
            "mean_scheduled_ticks": 0.0,
            "min_scheduled_ticks": 0,
            "max_scheduled_ticks": 0,
            "mean_sequential_ticks": 0.0,
            "min_sequential_ticks": 0,
            "max_sequential_ticks": 0,
            "mean_makespan_reduction_pct": 0.0,
            "min_makespan_reduction_pct": 0.0,
            "max_makespan_reduction_pct": 0.0,
            "mean_concurrency_ratio_pct": 0.0,
            "min_concurrency_ratio_pct": 0.0,
            "max_concurrency_ratio_pct": 0.0,
            "mean_active_concurrency_ratio_pct": 0.0,
            "min_active_concurrency_ratio_pct": 0.0,
            "max_active_concurrency_ratio_pct": 0.0,
            "min_inter_arm_clearance_mm": 0.0,
            "mean_inter_arm_clearance_mm": 0.0,
            "max_inter_arm_clearance_mm": 0.0,
            "min_camera_cube_clearance_mm": 0.0,
            "mean_camera_cube_clearance_mm": 0.0,
            "max_camera_cube_clearance_mm": 0.0,
            "min_gripper_table_clearance_mm": 0.0,
            "mean_gripper_table_clearance_mm": 0.0,
            "max_gripper_table_clearance_mm": 0.0,
            "min_camera_table_clearance_mm": 0.0,
            "mean_camera_table_clearance_mm": 0.0,
            "max_camera_table_clearance_mm": 0.0,
            "max_arm_step_delta_rad": 0.0,
            "max_gripper_step_delta_rad": 0.0,
            "max_milp_solve_time_ms": 0.0,
            "min_milp_solve_time_ms": 0.0,
            "mean_milp_solve_time_ms": 0.0,
            "all_passed_task_evaluator_gates": False,
            "per_episode": [],
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary_path

    objectives = {d.objective for d in demos}
    objective_label = next(iter(objectives)) if len(objectives) == 1 else "mixed"

    sched_mean, sched_min, sched_max = _agg_stats([float(d.metrics.scheduled_ticks) for d in demos])
    seq_mean, seq_min, seq_max = _agg_stats([float(d.metrics.sequential_baseline_ticks) for d in demos])
    red_mean, red_min, red_max = _agg_stats([float(d.metrics.makespan_reduction_pct) for d in demos])
    conc_mean, conc_min, conc_max = _agg_stats([float(d.metrics.concurrency_ratio_pct) for d in demos])
    aconc_mean, aconc_min, aconc_max = _agg_stats(
        [float(d.metrics.active_concurrency_ratio_pct) for d in demos]
    )
    ia_mean, ia_min, ia_max = _agg_stats([float(d.metrics.min_inter_arm_clearance_mm) for d in demos])
    cc_mean, cc_min, cc_max = _agg_stats([float(d.metrics.min_camera_cube_clearance_mm) for d in demos])
    gt_mean, gt_min, gt_max = _agg_stats([float(d.metrics.min_gripper_table_clearance_mm) for d in demos])
    ct_mean, ct_min, ct_max = _agg_stats([float(d.metrics.min_camera_table_clearance_mm) for d in demos])
    dc_mean, dc_min, dc_max = _agg_stats([float(d.metrics.min_distractor_clearance_mm) for d in demos])
    milp_mean, milp_min, milp_max = _agg_stats([float(d.metrics.milp_solve_time_ms) for d in demos])

    per_episode: list[dict[str, Any]] = []
    all_passed = True
    for idx, demo in enumerate(demos):
        gates = evaluate_episode_gates(demo)
        passed = bool(gates["task_evaluator_passed"])
        all_passed = all_passed and passed
        ep_entry: dict[str, Any] = {
            "episode_index": idx,
            "scene": _scene_to_dict(demo),
            "task_evaluator_passed": passed,
            "gate_checks": gates,
        }
        ep_entry.update(_metrics_to_dict(demo))
        per_episode.append(ep_entry)

    summary = {
        "num_episodes": len(demos),
        "objective": objective_label,
        "mean_scheduled_ticks": round(sched_mean, 3),
        "min_scheduled_ticks": int(round(sched_min)),
        "max_scheduled_ticks": int(round(sched_max)),
        "mean_sequential_ticks": round(seq_mean, 3),
        "min_sequential_ticks": int(round(seq_min)),
        "max_sequential_ticks": int(round(seq_max)),
        "mean_makespan_reduction_pct": round(red_mean, 3),
        "min_makespan_reduction_pct": round(red_min, 3),
        "max_makespan_reduction_pct": round(red_max, 3),
        "mean_concurrency_ratio_pct": round(conc_mean, 3),
        "min_concurrency_ratio_pct": round(conc_min, 3),
        "max_concurrency_ratio_pct": round(conc_max, 3),
        "mean_active_concurrency_ratio_pct": round(aconc_mean, 3),
        "min_active_concurrency_ratio_pct": round(aconc_min, 3),
        "max_active_concurrency_ratio_pct": round(aconc_max, 3),
        "min_inter_arm_clearance_mm": round(ia_min, 3),
        "mean_inter_arm_clearance_mm": round(ia_mean, 3),
        "max_inter_arm_clearance_mm": round(ia_max, 3),
        "min_camera_cube_clearance_mm": round(cc_min, 3),
        "mean_camera_cube_clearance_mm": round(cc_mean, 3),
        "max_camera_cube_clearance_mm": round(cc_max, 3),
        "min_gripper_table_clearance_mm": round(gt_min, 3),
        "mean_gripper_table_clearance_mm": round(gt_mean, 3),
        "max_gripper_table_clearance_mm": round(gt_max, 3),
        "min_camera_table_clearance_mm": round(ct_min, 3),
        "mean_camera_table_clearance_mm": round(ct_mean, 3),
        "max_camera_table_clearance_mm": round(ct_max, 3),
        "min_distractor_clearance_mm": round(dc_min, 3),
        "mean_distractor_clearance_mm": round(dc_mean, 3),
        "max_distractor_clearance_mm": round(dc_max, 3),
        "max_arm_step_delta_rad": round(
            max(float(d.metrics.max_arm_step_delta_rad) for d in demos), 6
        ),
        "max_gripper_step_delta_rad": round(
            max(float(d.metrics.max_gripper_step_delta_rad) for d in demos), 6
        ),
        "max_milp_solve_time_ms": round(milp_max, 3),
        "min_milp_solve_time_ms": round(milp_min, 3),
        "mean_milp_solve_time_ms": round(milp_mean, 3),
        "all_passed_task_evaluator_gates": bool(all_passed),
        "per_episode": per_episode,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def export_lerobot_v3_dataset(
    demos: list[ScheduledDemonstration], output_dir: str | Path
) -> Path:
    """Export scheduled demonstrations as a LeRobot v3.0 tabular Parquet dataset."""
    out_dir = Path(output_dir)
    data_file = out_dir / "data" / "chunk-000" / "file-000.parquet"
    ep_meta_file = out_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    tasks_file = out_dir / "meta" / "tasks.parquet"
    info_file = out_dir / "meta" / "info.json"

    for p in (data_file, ep_meta_file, tasks_file, info_file):
        p.parent.mkdir(parents=True, exist_ok=True)

    timestamps_all: list[np.ndarray] = []
    frame_indices_all: list[np.ndarray] = []
    episode_indices_all: list[np.ndarray] = []
    obs_state_all: list[list[float]] = []
    action_all: list[list[float]] = []
    delta_norm_all: list[list[float]] = []

    ep_indices: list[int] = []
    ep_tasks: list[list[str]] = []
    ep_lengths: list[int] = []
    ep_from: list[int] = []
    ep_to: list[int] = []

    global_idx = 0
    for ep_idx, demo in enumerate(demos):
        T = int(len(demo.joint_targets_12d))
        ts = np.asarray(demo.timestamps_s, dtype=np.float32)
        obs = np.asarray(demo.observation_state_12d, dtype=np.float32)
        act = np.asarray(demo.joint_targets_12d, dtype=np.float32)
        dnorm = np.asarray(demo.action_delta_norm_12d, dtype=np.float32)

        timestamps_all.append(ts)
        frame_indices_all.append(np.arange(T, dtype=np.int64))
        episode_indices_all.append(np.full(T, ep_idx, dtype=np.int64))
        obs_state_all.extend(obs.tolist())
        action_all.extend(act.tolist())
        delta_norm_all.extend(dnorm.tolist())

        ep_indices.append(ep_idx)
        ep_tasks.append([TASK_PROMPT])
        ep_lengths.append(T)
        ep_from.append(global_idx)
        global_idx += T
        ep_to.append(global_idx)

    total_frames = global_idx
    if demos:
        ts_col = np.concatenate(timestamps_all)
        fi_col = np.concatenate(frame_indices_all)
        ei_col = np.concatenate(episode_indices_all)
    else:
        ts_col = np.empty(0, dtype=np.float32)
        fi_col = np.empty(0, dtype=np.int64)
        ei_col = np.empty(0, dtype=np.int64)

    data_schema = pa.schema(
        [
            pa.field("timestamp", pa.float32(), nullable=False),
            pa.field("frame_index", pa.int64(), nullable=False),
            pa.field("episode_index", pa.int64(), nullable=False),
            pa.field("index", pa.int64(), nullable=False),
            pa.field("task_index", pa.int64(), nullable=False),
            pa.field("observation.state", pa.list_(pa.float32())),
            pa.field("action", pa.list_(pa.float32())),
            pa.field("action.delta_norm_12", pa.list_(pa.float32())),
        ]
    )
    data_table = pa.table(
        {
            "timestamp": pa.array(ts_col, type=pa.float32()),
            "frame_index": pa.array(fi_col, type=pa.int64()),
            "episode_index": pa.array(ei_col, type=pa.int64()),
            "index": pa.array(np.arange(total_frames, dtype=np.int64), type=pa.int64()),
            "task_index": pa.array(np.zeros(total_frames, dtype=np.int64), type=pa.int64()),
            "observation.state": pa.array(obs_state_all, type=pa.list_(pa.float32())),
            "action": pa.array(action_all, type=pa.list_(pa.float32())),
            "action.delta_norm_12": pa.array(delta_norm_all, type=pa.list_(pa.float32())),
        },
        schema=data_schema,
    )
    pq.write_table(data_table, data_file)

    num_eps = len(demos)
    zeros_ep = np.zeros(num_eps, dtype=np.int64)
    ep_schema = pa.schema(
        [
            pa.field("episode_index", pa.int64(), nullable=False),
            pa.field("tasks", pa.list_(pa.string())),
            pa.field("length", pa.int64(), nullable=False),
            pa.field("data/chunk_index", pa.int64(), nullable=False),
            pa.field("data/file_index", pa.int64(), nullable=False),
            pa.field("dataset_from_index", pa.int64(), nullable=False),
            pa.field("dataset_to_index", pa.int64(), nullable=False),
            pa.field("meta/episodes/chunk_index", pa.int64(), nullable=False),
            pa.field("meta/episodes/file_index", pa.int64(), nullable=False),
        ]
    )
    ep_table = pa.table(
        {
            "episode_index": pa.array(ep_indices, type=pa.int64()),
            "tasks": pa.array(ep_tasks, type=pa.list_(pa.string())),
            "length": pa.array(ep_lengths, type=pa.int64()),
            "data/chunk_index": pa.array(zeros_ep, type=pa.int64()),
            "data/file_index": pa.array(zeros_ep, type=pa.int64()),
            "dataset_from_index": pa.array(ep_from, type=pa.int64()),
            "dataset_to_index": pa.array(ep_to, type=pa.int64()),
            "meta/episodes/chunk_index": pa.array(zeros_ep, type=pa.int64()),
            "meta/episodes/file_index": pa.array(zeros_ep, type=pa.int64()),
        },
        schema=ep_schema,
    )
    pq.write_table(ep_table, ep_meta_file)

    tasks_schema = pa.schema(
        [
            pa.field("task", pa.string(), nullable=False),
            pa.field("task_index", pa.int64(), nullable=False),
        ]
    )
    tasks_table = pa.table(
        {
            "task": pa.array([TASK_PROMPT], type=pa.string()),
            "task_index": pa.array([0], type=pa.int64()),
        },
        schema=tasks_schema,
    )
    pq.write_table(tasks_table, tasks_file)

    joint_names = list(JOINT_ORDER)
    info = {
        "codebase_version": "v3.0",
        "contract_schema_version": CONTRACT_SCHEMA_VERSION,
        "generator": "bimanual_so101.schedulegen",
        "robot_type": "so101_bimanual",
        "total_episodes": num_eps,
        "total_frames": total_frames,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "fps": int(CONTROL_FPS),
        "splits": {"train": f"0:{num_eps}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            "observation.state": {
                "dtype": "float32",
                "shape": [12],
                "names": joint_names,
            },
            "action": {
                "dtype": "float32",
                "shape": [12],
                "names": joint_names,
            },
            "action.delta_norm_12": {
                "dtype": "float32",
                "shape": [12],
                "names": joint_names,
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    info_file.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    # Sidecar phase subtask metadata (leaves core LeRobot v3.0 data/episodes schemas untouched)
    phase_json_file = out_dir / "meta" / "phase_metadata.json"
    phase_pq_file = out_dir / "meta" / "phase_metadata.parquet"
    phase_records: list[dict[str, Any]] = []
    pm_cols: dict[str, list[int]] = {
        "episode_index": [],
        "seed": [],
        "num_frames": [],
    }
    for pname in CANONICAL_PHASE_NAMES:
        pm_cols[f"{pname}_start_frame"] = []
        pm_cols[f"{pname}_end_frame"] = []
    for ep_idx, demo in enumerate(demos):
        T = int(len(demo.joint_targets_12d))
        pb = demo.phase_boundaries or compute_phase_boundaries(demo.sync_events, T)
        phase_records.append(
            {
                "episode_index": int(ep_idx),
                "seed": int(demo.scene.correction_seed),
                "num_frames": T,
                "demo_category": str(demo.scene.demo_category),
                "sync_events": {str(k): int(v) for k, v in demo.sync_events.items()},
                "phase_boundaries": pb,
            }
        )
        pm_cols["episode_index"].append(int(ep_idx))
        pm_cols["seed"].append(int(demo.scene.correction_seed))
        pm_cols["num_frames"].append(T)
        for pname in CANONICAL_PHASE_NAMES:
            pinfo = pb["phases"][pname]
            pm_cols[f"{pname}_start_frame"].append(int(pinfo["start_frame"]))
            pm_cols[f"{pname}_end_frame"].append(int(pinfo["end_frame"]))

    phase_json_file.write_text(
        json.dumps(
            {
                "schema_version": "schedulegen_phase_metadata_v1",
                "fps": int(CONTROL_FPS),
                "phase_order": list(CANONICAL_PHASE_NAMES),
                "total_episodes": len(phase_records),
                "episodes": phase_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    pm_schema = pa.schema([pa.field(k, pa.int64(), nullable=False) for k in pm_cols])
    pm_table = pa.table({k: pa.array(v, type=pa.int64()) for k, v in pm_cols.items()}, schema=pm_schema)
    pq.write_table(pm_table, phase_pq_file)

    return out_dir
