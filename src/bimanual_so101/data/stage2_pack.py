"""Opt-in vectorized Stage 2 pose packing and length-bucketed wave scheduling.

Pure-CPU helpers with zero Torch/CUDA/Kit imports. When disabled (default),
Stage 2 preserves exact sequential wave slicing and scalar per-tick assembly.
When enabled:
  - ``schedule_stage2_waves(..., pack_by_length=True)`` stably groups internal
    execution batches by descending episode length while preserving every true
    published ``episode_index`` (0..M-1) as an exact bijection.
  - ``prepare_canonical_stage2_pose_batch(...)`` and
    ``prepare_task_stage2_pose_batch(...)`` precompute contiguous arrays with
    bit-for-bit dtype/shape parity vs the legacy scalar loop, including padded
    tail waves and arbitrary permuted native joint names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bimanual_so101.core.task_contract import to_native_arm_targets

__all__ = [
    "prepare_canonical_stage2_pose_batch",
    "prepare_task_stage2_pose_batch",
    "schedule_stage2_waves",
]


def schedule_stage2_waves(
    certified_records: Sequence[Mapping[str, Any]],
    num_envs: int,
    *,
    pack_by_length: bool = False,
) -> dict[str, Any]:
    """Build Stage 2 execution waves while preserving true published ``episode_index``."""
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError(f"num_envs must be strict int >= 1, got {num_envs!r}")
    if not certified_records:
        raise ValueError("certified_records must be non-empty")

    indexed: list[tuple[int, Mapping[str, Any]]] = [(idx, rec) for idx, rec in enumerate(certified_records)]
    n_eps = len(indexed)

    def _rec_len(rec: Mapping[str, Any]) -> int:
        raw = rec.get("steps_executed")
        if type(raw) is not int or raw <= 0:
            raise ValueError(f"pack_by_length requires positive strict int steps_executed, got {raw!r}")
        return int(raw)

    seq_waves = [indexed[i : i + num_envs] for i in range(0, n_eps, num_envs)]
    have_lengths = all(type(r.get("steps_executed")) is int and int(r["steps_executed"]) > 0 for _, r in indexed)
    if pack_by_length:
        # Validate every episode has strict positive steps_executed when packing is requested.
        order = sorted(indexed, key=lambda pair: (-_rec_len(pair[1]), pair[0]))
        waves = [order[i : i + num_envs] for i in range(0, n_eps, num_envs)]
        baseline_wave_ticks = sum(max(_rec_len(r) for _, r in w) for w in seq_waves)
        scheduled_wave_ticks = sum(max(_rec_len(r) for _, r in w) for w in waves)
    else:
        waves = seq_waves
        if have_lengths:
            baseline_wave_ticks = sum(max(_rec_len(r) for _, r in w) for w in seq_waves)
            scheduled_wave_ticks = baseline_wave_ticks
        else:
            baseline_wave_ticks = None
            scheduled_wave_ticks = None

    flat_ids = sorted(ep_idx for w in waves for ep_idx, _ in w)
    if flat_ids != list(range(n_eps)):
        raise RuntimeError(f"Stage 2 wave scheduler broke episode_index bijection: {flat_ids}")

    saved_wave_ticks = (
        (int(baseline_wave_ticks) - int(scheduled_wave_ticks))
        if (baseline_wave_ticks is not None and scheduled_wave_ticks is not None)
        else None
    )
    return {
        "waves": waves,
        "pack_by_length": bool(pack_by_length),
        "baseline_wave_ticks": baseline_wave_ticks,
        "scheduled_wave_ticks": scheduled_wave_ticks,
        "saved_wave_ticks": saved_wave_ticks,
    }


def _validate_finite_2d_or_3d(arr: Any, name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    out = np.asarray(arr)
    if out.shape != expected_shape or not np.isfinite(out).all():
        raise ValueError(f"Invalid {name}: expected finite shape {expected_shape}, got {out.shape}")
    return out


def prepare_canonical_stage2_pose_batch(
    loaded: Sequence[Mapping[str, Any]],
    left_names: Sequence[str],
    right_names: Sequence[str],
    num_envs: int,
) -> dict[str, np.ndarray]:
    """Vectorized bit-exact pose pre-packing for canonical ``cube_handover_v1`` Stage 2."""
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError(f"num_envs must be strict int >= 1, got {num_envs!r}")
    b_sz = len(loaded)
    if not (0 < b_sz <= num_envs):
        raise ValueError(f"Batch size {b_sz} must satisfy 1 <= b_sz <= num_envs ({num_envs})")

    slot_ref = np.asarray(loaded[0]["distractor_slot_names"])
    n_dist = int(slot_ref.shape[0])
    ep_lens: list[int] = []
    for idx, d in enumerate(loaded):
        slots_i = np.asarray(d["distractor_slot_names"])
        if not np.array_equal(slots_i, slot_ref):
            raise ValueError(f"loaded[{idx}] distractor_slot_names mismatch vs loaded[0]")
        q = np.asarray(d["q_20hz"])
        if q.ndim != 2 or q.shape[0] <= 0 or q.shape[1] != 12 or not np.isfinite(q).all():
            raise ValueError(f"loaded[{idx}] invalid q_20hz shape/values: {q.shape}")
        n_t = int(q.shape[0])
        _validate_finite_2d_or_3d(d["qd_20hz"], f"loaded[{idx}].qd_20hz", (n_t, 12))
        _validate_finite_2d_or_3d(d["cube_20hz_xyzw"], f"loaded[{idx}].cube_20hz_xyzw", (n_t, 13))
        _validate_finite_2d_or_3d(d["distractors_20hz_xyzw"], f"loaded[{idx}].distractors_20hz_xyzw", (n_t, n_dist, 7))
        ep_lens.append(n_t)

    t_max = max(ep_lens)
    ts = np.arange(t_max, dtype=np.int64)

    def _stack_clamped(key: str, dtype: np.dtype[Any] | type[np.floating[Any]]) -> np.ndarray:
        return np.stack(
            [
                np.asarray(loaded[i if i < b_sz else 0][key], dtype=dtype)[
                    np.minimum(ts, ep_lens[i if i < b_sz else 0] - 1)
                ]
                for i in range(num_envs)
            ],
            axis=1,
        )

    q_exp = _stack_clamped("q_20hz", np.float64)
    qd_f64 = _stack_clamped("qd_20hz", np.float64)
    lq_nat, rq_nat = to_native_arm_targets(q_exp, left_names, right_names)
    lqd_nat, rqd_nat = to_native_arm_targets(qd_f64, left_names, right_names)
    cube_all = _stack_clamped("cube_20hz_xyzw", np.float32)
    dist_all = _stack_clamped("distractors_20hz_xyzw", np.float32)

    return {
        "q_exp": np.ascontiguousarray(q_exp, dtype=np.float64),
        "lq_nat": np.ascontiguousarray(lq_nat, dtype=np.float32),
        "rq_nat": np.ascontiguousarray(rq_nat, dtype=np.float32),
        "lqd_nat": np.ascontiguousarray(lqd_nat, dtype=np.float32),
        "rqd_nat": np.ascontiguousarray(rqd_nat, dtype=np.float32),
        "cube_p": np.ascontiguousarray(cube_all[..., :7], dtype=np.float32),
        "cube_v": np.ascontiguousarray(cube_all[..., 7:13], dtype=np.float32),
        "dist_p": np.ascontiguousarray(dist_all, dtype=np.float32),
    }


def prepare_task_stage2_pose_batch(
    loaded: Sequence[Mapping[str, Any]],
    req_objs: Sequence[str],
    left_names: Sequence[str],
    right_names: Sequence[str],
    num_envs: int,
) -> dict[str, np.ndarray]:
    """Vectorized bit-exact pose pre-packing for multi-object task Stage 2."""
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError(f"num_envs must be strict int >= 1, got {num_envs!r}")
    b_sz = len(loaded)
    if not (0 < b_sz <= num_envs):
        raise ValueError(f"Batch size {b_sz} must satisfy 1 <= b_sz <= num_envs ({num_envs})")
    req_tuple = tuple(str(x) for x in req_objs)
    n_objs = len(req_tuple)
    if n_objs <= 0:
        raise ValueError("req_objs must be non-empty")

    ep_lens: list[int] = []
    for idx, d in enumerate(loaded):
        names_i = tuple(str(x) for x in d["object_names"])
        if names_i != req_tuple:
            raise ValueError(f"loaded[{idx}] object_names {list(names_i)} != required {list(req_tuple)}")
        q = np.asarray(d["q_20hz"])
        if q.ndim != 2 or q.shape[0] <= 0 or q.shape[1] != 12 or not np.isfinite(q).all():
            raise ValueError(f"loaded[{idx}] invalid q_20hz shape/values: {q.shape}")
        n_t = int(q.shape[0])
        _validate_finite_2d_or_3d(d["qd_20hz"], f"loaded[{idx}].qd_20hz", (n_t, 12))
        _validate_finite_2d_or_3d(d["objects_20hz_xyzw"], f"loaded[{idx}].objects_20hz_xyzw", (n_t, n_objs, 13))
        ep_lens.append(n_t)

    t_max = max(ep_lens)
    ts = np.arange(t_max, dtype=np.int64)

    def _stack_clamped(key: str, dtype: np.dtype[Any] | type[np.floating[Any]]) -> np.ndarray:
        return np.stack(
            [
                np.asarray(loaded[i if i < b_sz else 0][key], dtype=dtype)[
                    np.minimum(ts, ep_lens[i if i < b_sz else 0] - 1)
                ]
                for i in range(num_envs)
            ],
            axis=1,
        )

    q_exp = _stack_clamped("q_20hz", np.float64)
    qd_f64 = _stack_clamped("qd_20hz", np.float64)
    lq_nat, rq_nat = to_native_arm_targets(q_exp, left_names, right_names)
    lqd_nat, rqd_nat = to_native_arm_targets(qd_f64, left_names, right_names)
    objs_all = _stack_clamped("objects_20hz_xyzw", np.float32)

    return {
        "q_exp": np.ascontiguousarray(q_exp, dtype=np.float64),
        "lq_nat": np.ascontiguousarray(lq_nat, dtype=np.float32),
        "rq_nat": np.ascontiguousarray(rq_nat, dtype=np.float32),
        "lqd_nat": np.ascontiguousarray(lqd_nat, dtype=np.float32),
        "rqd_nat": np.ascontiguousarray(rqd_nat, dtype=np.float32),
        "objects_p": np.ascontiguousarray(objs_all[..., :7], dtype=np.float32),
    }
