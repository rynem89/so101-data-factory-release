"""Pure-CPU deterministic multi-seed randomized planner for handled_loaded_box_source_v1.

Generates bounded rigid-box pose perturbations (dx, dy, yaw) and non-overlapping
interior hex-nut jitters while keeping all 20 nuts strictly inside the box cavity
and retargeting the dual-arm handle approach/descend/close/lift/early-carry joint
trajectories smoothly back to the centered shelf drop pose.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from .bundle import DYN, HOME, PHASES, SourceBundle, need

CANONICAL_START = np.array([0.0, -0.15, 0.0], dtype=np.float64)
INNER_CAVITY_HALF_XY = np.array([0.100, 0.034], dtype=np.float64)
MIN_NUT_SEPARATION_M = 0.0145
MAX_STEP_RAD_DEFAULT = 0.0205
SO101_ARM_LIMITS_5 = np.array(
    [
        [-1.91986, 1.91986],
        [-1.74533, 1.74533],
        [-1.69, 1.69],
        [-1.65806, 1.65806],
        [-2.74385, 2.84121],
    ],
    dtype=np.float64,
)
SO101_GRIPPER_LIMITS = np.array([-0.17453, 1.74533], dtype=np.float64)


def _clamp_joints(q12: np.ndarray) -> np.ndarray:
    out = np.asarray(q12, dtype=np.float64).copy()
    for arm_off in (0, 6):
        out[..., arm_off : arm_off + 5] = np.clip(
            out[..., arm_off : arm_off + 5],
            SO101_ARM_LIMITS_5[:, 0],
            SO101_ARM_LIMITS_5[:, 1],
        )
        out[..., arm_off + 5] = np.clip(
            out[..., arm_off + 5],
            SO101_GRIPPER_LIMITS[0],
            SO101_GRIPPER_LIMITS[1],
        )
    return out


def _solve_arm_delta_for_pose(
    q_ref_5: np.ndarray,
    arm: str,
    target_delta_xyz_usd: np.ndarray,
    target_dyaw_rad: float,
    *,
    max_dq_rad: float = 0.18,
) -> np.ndarray:
    """Compute a small damped-least-squares joint delta tracking a handle perturbation."""
    from bimanual_so101.schedulegen.arm_layouts import T_SG_FROM_USD
    from bimanual_so101.schedulegen.kinematics import forward_kinematics, use_arm_layout

    delta_sg = T_SG_FROM_USD[:3, :3] @ np.asarray(target_delta_xyz_usd, dtype=np.float64)
    q = np.asarray(q_ref_5, dtype=np.float64).copy()
    eps = 1e-4
    with use_arm_layout("tabletop_parallel_v1"):
        fk0 = forward_kinematics(q, arm)
        p0 = fk0.T_tcp[:3, 3].copy()
        yaw0 = float(np.arctan2(fk0.T_tcp[1, 0], fk0.T_tcp[0, 0]))
        J = np.zeros((4, 5), dtype=np.float64)
        for j in range(5):
            qp = q.copy()
            qp[j] += eps
            fk_p = forward_kinematics(qp, arm)
            J[:3, j] = (fk_p.T_tcp[:3, 3] - p0) / eps
            dy = float(np.arctan2(fk_p.T_tcp[1, 0], fk_p.T_tcp[0, 0]) - yaw0)
            J[3, j] = (np.arctan2(np.sin(dy), np.cos(dy))) / eps
    rhs = np.array([delta_sg[0], delta_sg[1], delta_sg[2], target_dyaw_rad], dtype=np.float64)
    lam = 0.02
    dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(4), rhs)
    dq = np.clip(dq, -max_dq_rad, max_dq_rad)
    return dq


def _perturb_state0(
    base_state0: Mapping[str, np.ndarray],
    *,
    seed: int,
    max_box_dx_m: float,
    max_box_dy_m: float,
    max_box_yaw_deg: float,
    max_nut_jitter_m: float,
) -> tuple[dict[str, np.ndarray], np.ndarray, float, dict[str, float]]:
    rng = np.random.default_rng(int(seed))
    dx = float(rng.uniform(-max_box_dx_m, max_box_dx_m))
    dy = float(rng.uniform(-max_box_dy_m, max_box_dy_m))
    yaw_rad = float(np.deg2rad(rng.uniform(-max_box_yaw_deg, max_box_yaw_deg)))

    old_box = np.asarray(base_state0["Box"], dtype=np.float64)
    old_pos = old_box[:3]
    old_rot = Rotation.from_quat(old_box[[4, 5, 6, 3]])
    new_pos = old_pos + np.array([dx, dy, 0.0], dtype=np.float64)
    delta_rot = Rotation.from_euler("z", yaw_rad)
    new_rot = delta_rot * old_rot

    # Extract nut local XY positions inside the Box cavity, apply bounded non-overlapping jitter.
    nut_names = [n for n in DYN[1:] if n in base_state0]
    local_xyz: dict[str, np.ndarray] = {}
    local_rot: dict[str, Rotation] = {}
    for n in nut_names:
        s = np.asarray(base_state0[n], dtype=np.float64)
        local_xyz[n] = old_rot.inv().apply(s[:3] - old_pos)
        local_rot[n] = old_rot.inv() * Rotation.from_quat(s[[4, 5, 6, 3]])

    accepted_jitters = 0
    if max_nut_jitter_m > 0.0:
        for n in nut_names:
            cand = local_xyz[n].copy()
            cand[0] += float(rng.uniform(-max_nut_jitter_m, max_nut_jitter_m))
            cand[1] += float(rng.uniform(-max_nut_jitter_m, max_nut_jitter_m))
            if abs(cand[0]) > INNER_CAVITY_HALF_XY[0] or abs(cand[1]) > INNER_CAVITY_HALF_XY[1]:
                continue
            ok = True
            for other in nut_names:
                if other == n:
                    continue
                if float(np.linalg.norm(cand[:2] - local_xyz[other][:2])) < MIN_NUT_SEPARATION_M:
                    ok = False
                    break
            if ok:
                local_xyz[n] = cand
                accepted_jitters += 1

    out: dict[str, np.ndarray] = {}
    box_s = np.zeros(13, dtype=np.float64)
    box_s[:3] = new_pos
    box_s[3:7] = new_rot.as_quat()[[3, 0, 1, 2]]
    out["Box"] = box_s
    for n in nut_names:
        ns = np.zeros(13, dtype=np.float64)
        ns[:3] = new_pos + new_rot.apply(local_xyz[n])
        ns[3:7] = (new_rot * local_rot[n]).as_quat()[[3, 0, 1, 2]]
        out[n] = ns

    meta = {
        "box_dx_m": dx,
        "box_dy_m": dy,
        "box_yaw_deg": float(np.rad2deg(yaw_rad)),
        "nuts_jittered": accepted_jitters,
    }
    return out, new_pos, yaw_rad, meta


def _smoothstep_ramp(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    return np.sin(0.5 * np.pi * t) ** 2


def plan_handled_box_from_arrays(
    base_state0: Mapping[str, np.ndarray],
    base_tapes: Mapping[str, np.ndarray],
    *,
    seed: int = 0,
    max_box_dx_m: float = 0.010,
    max_box_dy_m: float = 0.010,
    max_box_yaw_deg: float = 2.5,
    max_nut_jitter_m: float = 0.002,
    max_step_rad: float = MAX_STEP_RAD_DEFAULT,
) -> dict[str, Any]:
    """Plan a canonical (seed=0) or deterministically randomized (seed>0) box episode on CPU."""
    need(isinstance(seed, (int, np.integer)) and int(seed) >= 0, "seed must be a nonnegative integer")
    seed_i = int(seed)
    need(tuple(base_tapes.keys()) == PHASES or set(PHASES) <= set(base_tapes.keys()), "missing box trajectory phases")

    if seed_i == 0:
        state0 = {k: np.asarray(v, dtype=np.float64).copy() for k, v in base_state0.items()}
        tapes = {p: np.asarray(base_tapes[p], dtype=np.float64).copy() for p in PHASES}
        start_pos = np.asarray(state0["Box"][:3], dtype=np.float64).copy()
        return {
            "seed": 0,
            "randomized": False,
            "state0": state0,
            "tapes": tapes,
            "start_pos": start_pos,
            "start_yaw_rad": 0.0,
            "perturbation": {"box_dx_m": 0.0, "box_dy_m": 0.0, "box_yaw_deg": 0.0, "nuts_jittered": 0},
            "max_step_rad": float(np.max(np.abs(np.diff(np.vstack([HOME, *[tapes[p] for p in PHASES]]), axis=0)))),
        }

    state0, start_pos, yaw_rad, meta = _perturb_state0(
        base_state0,
        seed=seed_i,
        max_box_dx_m=float(max_box_dx_m),
        max_box_dy_m=float(max_box_dy_m),
        max_box_yaw_deg=float(max_box_yaw_deg),
        max_nut_jitter_m=float(max_nut_jitter_m),
    )

    # Handle positions in canonical box frame (left end -x, right end +x)
    rot_d = Rotation.from_euler("z", yaw_rad)
    offset_xy = np.array([meta["box_dx_m"], meta["box_dy_m"], 0.0], dtype=np.float64)
    left_handle_local = np.array([-0.11312, 0.0, 0.054], dtype=np.float64)
    right_handle_local = np.array([0.11312, 0.0, 0.054], dtype=np.float64)
    d_left = offset_xy + (rot_d.apply(left_handle_local) - left_handle_local)
    d_right = offset_xy + (rot_d.apply(right_handle_local) - right_handle_local)

    q_close = np.asarray(base_tapes["close"][-1], dtype=np.float64)
    dq_l = _solve_arm_delta_for_pose(q_close[:5], "left", d_left, yaw_rad)
    dq_r = _solve_arm_delta_for_pose(q_close[6:11], "right", d_right, yaw_rad)
    dq12 = np.zeros(12, dtype=np.float64)
    dq12[:5] = dq_l
    dq12[6:11] = dq_r

    tapes: dict[str, np.ndarray] = {}
    for p in PHASES:
        arr = np.asarray(base_tapes[p], dtype=np.float64).copy()
        n = len(arr)
        if p == "approach":
            w = _smoothstep_ramp(n)[:, None]
            arr = arr + w * dq12
        elif p in ("descend", "close", "lift"):
            arr = arr + dq12
        elif p == "carry":
            w = (1.0 - _smoothstep_ramp(n))[:, None]
            arr = arr + w * dq12
        tapes[p] = _clamp_joints(arr)

    full = np.vstack([HOME, *[tapes[p] for p in PHASES]])
    observed_max_step = float(np.max(np.abs(np.diff(full, axis=0))))
    # If the perturbed step slightly exceeds max_step_rad, scale delta smoothly so step rate stays inside guard.
    if observed_max_step > float(max_step_rad):
        excess = max(1e-9, observed_max_step - float(np.max(np.abs(np.diff(np.vstack([HOME, *[np.asarray(base_tapes[p], dtype=np.float64) for p in PHASES]]), axis=0)))))
        scale = max(0.0, min(1.0, (float(max_step_rad) - 0.0200) / excess))
        for p in PHASES:
            base_arr = np.asarray(base_tapes[p], dtype=np.float64)
            tapes[p] = _clamp_joints(base_arr + scale * (tapes[p] - base_arr))
        full = np.vstack([HOME, *[tapes[p] for p in PHASES]])
        observed_max_step = float(np.max(np.abs(np.diff(full, axis=0))))

    need(all(np.isfinite(tapes[p]).all() for p in PHASES), "nonfinite randomized box trajectory")
    need(observed_max_step <= float(max_step_rad) + 1e-6, f"randomized box step rate {observed_max_step:.5f} exceeds {max_step_rad}")

    return {
        "seed": seed_i,
        "randomized": True,
        "state0": state0,
        "tapes": tapes,
        "start_pos": start_pos,
        "start_yaw_rad": yaw_rad,
        "perturbation": meta,
        "max_step_rad": observed_max_step,
    }


def plan_handled_box_episode(
    bundle: SourceBundle,
    seed: int = 0,
    *,
    max_box_dx_m: float = 0.010,
    max_box_dy_m: float = 0.010,
    max_box_yaw_deg: float = 2.5,
    max_nut_jitter_m: float = 0.002,
    max_step_rad: float = MAX_STEP_RAD_DEFAULT,
) -> dict[str, Any]:
    """Plan one canonical or randomized handled-box episode from a verified SourceBundle."""
    tapes, _, _ = bundle.plan()
    state0 = bundle.state0()
    return plan_handled_box_from_arrays(
        state0,
        tapes,
        seed=seed,
        max_box_dx_m=max_box_dx_m,
        max_box_dy_m=max_box_dy_m,
        max_box_yaw_deg=max_box_yaw_deg,
        max_nut_jitter_m=max_nut_jitter_m,
        max_step_rad=max_step_rad,
    )


def plan_handled_box_cohort(
    bundle: SourceBundle,
    seed_base: int,
    count: int,
    *,
    max_box_dx_m: float = 0.010,
    max_box_dy_m: float = 0.010,
    max_box_yaw_deg: float = 2.5,
    max_nut_jitter_m: float = 0.002,
) -> list[dict[str, Any]]:
    """Plan ``count`` deterministic handled-box episodes starting at ``seed_base``."""
    need(count >= 1 and count <= 1000, "count must be in 1..1000")
    from bimanual_so101.factory.contracts import check_seed_pool_conflicts

    seeds = [int(seed_base) + k for k in range(int(count))]
    if int(seed_base) > 0:
        chk = check_seed_pool_conflicts(seeds, purpose="fresh_generation")
        need(chk["ok"], f"Refusing reserved/protected box seeds: {chk['conflicts']}")
    return [
        plan_handled_box_episode(
            bundle,
            seed=s,
            max_box_dx_m=max_box_dx_m,
            max_box_dy_m=max_box_dy_m,
            max_box_yaw_deg=max_box_yaw_deg,
            max_nut_jitter_m=max_nut_jitter_m,
        )
        for s in seeds
    ]
