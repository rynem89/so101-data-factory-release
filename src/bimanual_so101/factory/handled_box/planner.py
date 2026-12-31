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


def _solve_arm_pose_delta_iter_sg(
    q_ref_5: np.ndarray,
    arm: str,
    target_delta_xyz_sg: np.ndarray,
    target_dyaw_rad: float,
    *,
    q_init_5: np.ndarray | None = None,
    max_dq_rad: float = 0.22,
    n_iters: int = 5,
    lam: float = 0.005,
) -> np.ndarray:
    """Solve a damped-least-squares Gauss-Newton joint delta in ScheduleGen frame.

    Assumes caller is inside ``use_arm_layout("tabletop_parallel_v1")``.
    Tracks ``p_target = fk(q_ref).p + target_delta_xyz_sg`` and
    ``yaw_target = fk(q_ref).yaw + target_dyaw_rad`` iteratively so nonlinear
    Jacobian curvature across lift/carry does not stretch the bimanual handle span.
    """
    from bimanual_so101.schedulegen.kinematics import forward_kinematics

    q_ref = np.asarray(q_ref_5, dtype=np.float64)
    fk_ref = forward_kinematics(q_ref, arm)
    p_target = fk_ref.T_tcp[:3, 3] + np.asarray(target_delta_xyz_sg, dtype=np.float64)
    yaw_ref = float(np.arctan2(fk_ref.T_tcp[1, 0], fk_ref.T_tcp[0, 0]))
    yaw_target = yaw_ref + float(target_dyaw_rad)

    q = (np.asarray(q_init_5, dtype=np.float64) if q_init_5 is not None else q_ref).copy()
    eps = 1e-4
    reg = (lam**2) * np.eye(4, dtype=np.float64)
    for _ in range(max(1, int(n_iters))):
        fk = forward_kinematics(q, arm)
        p_cur = fk.T_tcp[:3, 3]
        yaw_cur = float(np.arctan2(fk.T_tcp[1, 0], fk.T_tcp[0, 0]))
        dp = p_target - p_cur
        dyaw = float(np.arctan2(np.sin(yaw_target - yaw_cur), np.cos(yaw_target - yaw_cur)))
        err = np.array([dp[0], dp[1], dp[2], dyaw], dtype=np.float64)
        if float(np.linalg.norm(dp)) < 1e-6 and abs(dyaw) < 1e-6:
            break
        J = np.zeros((4, 5), dtype=np.float64)
        for j in range(5):
            qp = q.copy()
            qp[j] += eps
            fk_p = forward_kinematics(qp, arm)
            J[:3, j] = (fk_p.T_tcp[:3, 3] - p_cur) / eps
            dy = float(np.arctan2(fk_p.T_tcp[1, 0], fk_p.T_tcp[0, 0]) - yaw_cur)
            J[3, j] = float(np.arctan2(np.sin(dy), np.cos(dy))) / eps
        step = J.T @ np.linalg.solve(J @ J.T + reg, err)
        q = q + step
        dq_total = np.clip(q - q_ref, -max_dq_rad, max_dq_rad)
        q = q_ref + dq_total
        q = np.clip(q, SO101_ARM_LIMITS_5[:, 0], SO101_ARM_LIMITS_5[:, 1])
    return q - q_ref


def _solve_arm_delta_for_pose(
    q_ref_5: np.ndarray,
    arm: str,
    target_delta_xyz_usd: np.ndarray,
    target_dyaw_rad: float,
    *,
    max_dq_rad: float = 0.22,
    n_iters: int = 5,
) -> np.ndarray:
    """Compute an iterative damped-least-squares joint delta tracking a handle perturbation."""
    from bimanual_so101.schedulegen.arm_layouts import T_SG_FROM_USD
    from bimanual_so101.schedulegen.kinematics import use_arm_layout

    delta_sg = T_SG_FROM_USD[:3, :3] @ np.asarray(target_delta_xyz_usd, dtype=np.float64)
    with use_arm_layout("tabletop_parallel_v1"):
        return _solve_arm_pose_delta_iter_sg(
            q_ref_5,
            arm,
            delta_sg,
            target_dyaw_rad,
            max_dq_rad=max_dq_rad,
            n_iters=n_iters,
        )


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

    from bimanual_so101.schedulegen.arm_layouts import T_SG_FROM_USD
    from bimanual_so101.schedulegen.kinematics import forward_kinematics, use_arm_layout

    r_sg_from_usd = T_SG_FROM_USD[:3, :3]

    def _retarget_tapes_cartesian(dx_m: float, dy_m: float, yaw_delta_rad: float) -> dict[str, np.ndarray]:
        """Solve per-tick rigid-body Cartesian handle tracking across descend/close/lift/carry."""
        solved: dict[str, np.ndarray] = {}
        # Precompute exact canonical TCP poses & rigid-body deltas for contacting/carried phases.
        with use_arm_layout("tabletop_parallel_v1"):
            prev_dq_l: np.ndarray | None = None
            prev_dq_r: np.ndarray | None = None
            for p in ("descend", "close", "lift", "carry"):
                base_arr = np.asarray(base_tapes[p], dtype=np.float64)
                n = len(base_arr)
                out_arr = base_arr.copy()
                weights = (1.0 - _smoothstep_ramp(n)) if p == "carry" else np.ones(n, dtype=np.float64)
                for i in range(n):
                    w_i = float(weights[i])
                    if w_i <= 1e-12:
                        continue
                    q_ref = base_arr[i]
                    p_l = forward_kinematics(q_ref[:5], "left").T_tcp[:3, 3]
                    p_r = forward_kinematics(q_ref[6:11], "right").T_tcp[:3, 3]
                    c_mid = 0.5 * (p_l + p_r)
                    offset_sg = r_sg_from_usd @ np.array([w_i * dx_m, w_i * dy_m, 0.0], dtype=np.float64)
                    yaw_i = w_i * yaw_delta_rad
                    rz = Rotation.from_euler("z", yaw_i)
                    v_l = p_l - c_mid
                    v_r = p_r - c_mid
                    d_l_sg = offset_sg + (rz.apply(v_l) - v_l)
                    d_r_sg = offset_sg + (rz.apply(v_r) - v_r)
                    q_init_l = (q_ref[:5] + prev_dq_l) if prev_dq_l is not None else None
                    q_init_r = (q_ref[6:11] + prev_dq_r) if prev_dq_r is not None else None
                    dq_l = _solve_arm_pose_delta_iter_sg(
                        q_ref[:5], "left", d_l_sg, yaw_i, q_init_5=q_init_l
                    )
                    dq_r = _solve_arm_pose_delta_iter_sg(
                        q_ref[6:11], "right", d_r_sg, yaw_i, q_init_5=q_init_r
                    )
                    prev_dq_l = dq_l
                    prev_dq_r = dq_r
                    out_arr[i, :5] = q_ref[:5] + dq_l
                    out_arr[i, 6:11] = q_ref[6:11] + dq_r
                    # Preserve exact canonical gripper commands (q[5], q[11]).
                solved[p] = _clamp_joints(out_arr)

        dq12_descend_start = solved["descend"][0] - np.asarray(base_tapes["descend"][0], dtype=np.float64)
        for p in PHASES:
            if p in solved:
                continue
            arr = np.asarray(base_tapes[p], dtype=np.float64).copy()
            if p == "approach":
                w = _smoothstep_ramp(len(arr))[:, None]
                arr = arr + w * dq12_descend_start
            solved[p] = _clamp_joints(arr)
        return {p: solved[p] for p in PHASES}

    base_max_step = float(
        np.max(np.abs(np.diff(np.vstack([HOME, *[np.asarray(base_tapes[p], dtype=np.float64) for p in PHASES]]), axis=0)))
    )
    dx_orig = float(meta["box_dx_m"])
    dy_orig = float(meta["box_dy_m"])
    yaw_orig = float(yaw_rad)
    tapes = _retarget_tapes_cartesian(dx_orig, dy_orig, yaw_orig)
    full = np.vstack([HOME, *[tapes[p] for p in PHASES]])
    observed_max_step = float(np.max(np.abs(np.diff(full, axis=0))))

    # If a perturbed step exceeds max_step_rad, scale the Cartesian perturbation (NOT joint deltas)
    # and re-solve so rigid-body inter-TCP handle span remains exact while respecting the step guard.
    if observed_max_step > float(max_step_rad):
        excess = max(1e-9, observed_max_step - base_max_step)
        scale = max(0.0, min(0.95, (float(max_step_rad) - 0.0200) / excess))
        for _ in range(4):
            tapes = _retarget_tapes_cartesian(scale * dx_orig, scale * dy_orig, scale * yaw_orig)
            full = np.vstack([HOME, *[tapes[p] for p in PHASES]])
            observed_max_step = float(np.max(np.abs(np.diff(full, axis=0))))
            if observed_max_step <= float(max_step_rad) + 1e-6:
                break
            scale *= 0.75
        if scale != 1.0:
            # Keep state0 box/nut perturbation strictly consistent with scaled Cartesian solve.
            scaled_dx = scale * dx_orig
            scaled_dy = scale * dy_orig
            scaled_yaw = scale * yaw_orig
            old_box = np.asarray(base_state0["Box"], dtype=np.float64)
            old_pos = old_box[:3]
            old_rot = Rotation.from_quat(old_box[[4, 5, 6, 3]])
            new_pos = old_pos + np.array([scaled_dx, scaled_dy, 0.0], dtype=np.float64)
            new_rot = Rotation.from_euler("z", scaled_yaw) * old_rot
            nut_names = [n for n in DYN[1:] if n in base_state0]
            unscaled_rot = Rotation.from_euler("z", yaw_orig) * old_rot
            unscaled_pos = start_pos
            new_state0: dict[str, np.ndarray] = {}
            box_s = np.zeros(13, dtype=np.float64)
            box_s[:3] = new_pos
            box_s[3:7] = new_rot.as_quat()[[3, 0, 1, 2]]
            new_state0["Box"] = box_s
            for n in nut_names:
                ns_prev = np.asarray(state0[n], dtype=np.float64)
                lp = unscaled_rot.inv().apply(ns_prev[:3] - unscaled_pos)
                lr = unscaled_rot.inv() * Rotation.from_quat(ns_prev[[4, 5, 6, 3]])
                ns = np.zeros(13, dtype=np.float64)
                ns[:3] = new_pos + new_rot.apply(lp)
                ns[3:7] = (new_rot * lr).as_quat()[[3, 0, 1, 2]]
                new_state0[n] = ns
            state0 = new_state0
            start_pos = new_pos
            yaw_rad = scaled_yaw
            meta["box_dx_m"] = scaled_dx
            meta["box_dy_m"] = scaled_dy
            meta["box_yaw_deg"] = float(np.rad2deg(scaled_yaw))
            meta["cartesian_step_scale"] = float(scale)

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
