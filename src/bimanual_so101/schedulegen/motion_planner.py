"""Collision-free 5-DoF joint-space motion planning and ArmCompositePath construction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy.interpolate import BSpline, CubicSpline, PchipInterpolator

from bimanual_so101.schedulegen.contracts import (
    DISTRACTOR_CARRIED_CUBE_MARGIN_M,
    DISTRACTOR_SAFETY_MARGIN_M,
    GRIPPER_HOME_CLOSED_RAD,
    GRIPPER_OPEN_RAD,
    LEFT_UNMASK_GRIPPER_RAD,
    Q_LEFT_UNMASK_RAD,
    SINGLE_ARM_SOFT_MAX_RAD,
    SINGLE_ARM_SOFT_MIN_RAD,
    AdaptedSkill,
    ArmCompositePath,
    DistractorOBB,
    WaypointNode,
)
from bimanual_so101.schedulegen.home_poses import (
    DEFAULT_HOME_POSE_PRESET,
    HOME_POSE_PRESET_ZERO,
    home_pose_q5,
    home_pose_return_jaw_rad,
    home_pose_unfold_via_q5,
    validate_home_pose_preset,
)
from bimanual_so101.schedulegen.kinematics import (
    arm_to_distractors_clearance,
    camera_table_clearance,
    carried_cube_to_distractors_clearance,
    forward_kinematics,
    gripper_table_clearance,
    solve_ik_5dof,
    use_arm_layout,
)

_SOFT_LIMIT_TOL_RAD: float = 1e-6
_MIN_GRIPPER_TABLE_M: float = 0.0085
_MIN_CAMERA_TABLE_M: float = 0.0155
_MIN_CARRIED_CUBE_Z_M: float = 0.015

_DENSE_CHECK_STEP_RAD: float = 0.02
_RRT_STEP_SIZE_RAD: float = 0.12
_RRT_MAX_ITERS: int = 1500
_SHORTCUT_PASSES: int = 60

_MACRO_ARM_STEP_RAD: float = 0.174
_MACRO_GRIPPER_STEP_RAD: float = 0.199  # <= 0.20 rad (~5 ticks at 0.0398 rad/tick)
_EDGE_ARM_RATE_RAD: float = 0.0348
_EDGE_GRIPPER_RATE_RAD: float = 0.0398

_WAIT_ALLOWED_EVENTS: frozenset[str] = frozenset(
    {
        "right_pre_stage",
        "handover_arrival",
        "right_handover_hold_end",
    }
)


def is_state_valid(
    q_arm: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool = False,
    distractors: Sequence[DistractorOBB] = (),
    *,
    arm_layout_preset: str | None = None,
) -> bool:
    """Check soft joint limits, table/cube clearances, and optional distractor OBBs for one 5-DoF arm."""
    q = np.asarray(q_arm, dtype=np.float64)
    if q.shape != (5,) or not bool(np.all(np.isfinite(q))):
        return False

    if not np.allclose(q, 0.0, atol=1e-9):
        if bool(np.any(q < SINGLE_ARM_SOFT_MIN_RAD - _SOFT_LIMIT_TOL_RAD)) or bool(
            np.any(q > SINGLE_ARM_SOFT_MAX_RAD + _SOFT_LIMIT_TOL_RAD)
        ):
            return False

    fk = (
        forward_kinematics(q, arm, arm_layout_preset=arm_layout_preset)
        if arm_layout_preset is not None
        else forward_kinematics(q, arm)
    )
    if gripper_table_clearance(fk) < _MIN_GRIPPER_TABLE_M:
        return False
    if camera_table_clearance(fk) < _MIN_CAMERA_TABLE_M:
        return False
    if carrying_cube and float(fk.cube_center[2]) < _MIN_CARRIED_CUBE_Z_M:
        return False
    if distractors:
        if arm_to_distractors_clearance(fk, distractors, carrying_cube=carrying_cube) < DISTRACTOR_SAFETY_MARGIN_M:
            return False
        if (
            carrying_cube
            and carried_cube_to_distractors_clearance(fk, distractors) < DISTRACTOR_CARRIED_CUBE_MARGIN_M
        ):
            return False
    return True


def _check_state_valid(
    q_arm: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    distractors: Sequence[DistractorOBB] = (),
) -> bool:
    """Call `is_state_valid` without `distractors` kwarg when empty (preserves monkeypatched tests)."""
    if distractors:
        return is_state_valid(q_arm, arm, carrying_cube, distractors=distractors)
    return is_state_valid(q_arm, arm, carrying_cube)


def _is_edge_valid(
    q_a: np.ndarray,
    q_b: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    step: float = _DENSE_CHECK_STEP_RAD,
    distractors: Sequence[DistractorOBB] = (),
) -> bool:
    """Check dense linear segment `[q_a, q_b]` at resolution `<= step` rad."""
    diff = q_b - q_a
    dist = float(np.linalg.norm(diff))
    if dist < 1e-12:
        return _check_state_valid(q_a, arm, carrying_cube, distractors=distractors)

    n_steps = max(1, int(np.ceil(dist / step)))
    # Check midpoint first for faster rejection on blocked segments.
    if n_steps >= 2:
        if not _check_state_valid(0.5 * (q_a + q_b), arm, carrying_cube, distractors=distractors):
            return False
    for k in range(n_steps + 1):
        alpha = k / n_steps
        if not _check_state_valid(q_a + alpha * diff, arm, carrying_cube, distractors=distractors):
            return False
    return True


def _densify_polyline(q_pts: np.ndarray, max_step: float = _DENSE_CHECK_STEP_RAD) -> np.ndarray:
    """Subdivide polyline segments linearly so consecutive L2 steps are `<= max_step`."""
    if len(q_pts) <= 1:
        return q_pts.copy()

    out: list[np.ndarray] = [q_pts[0].copy()]
    for i in range(len(q_pts) - 1):
        qa = q_pts[i]
        qb = q_pts[i + 1]
        dist = float(np.linalg.norm(qb - qa))
        n_sub = max(1, int(np.ceil(dist / max_step)))
        for k in range(1, n_sub + 1):
            out.append(qa + (k / n_sub) * (qb - qa))
    out[-1] = q_pts[-1].copy()
    return np.asarray(out, dtype=np.float64)


def _interpolate_gripper_by_arclength(
    q_path: np.ndarray,
    g_start: float,
    g_goal: float,
) -> np.ndarray:
    """Linearly interpolate gripper aperture along `q_path` arc-length."""
    m = len(q_path)
    if abs(g_goal - g_start) <= 1e-12:
        return np.full(m, float(g_start), dtype=np.float64)

    diffs = np.linalg.norm(np.diff(q_path, axis=0), axis=1)
    s = np.concatenate([np.array([0.0], dtype=np.float64), np.cumsum(diffs)])
    if s[-1] <= 1e-12:
        alpha = np.linspace(0.0, 1.0, m, dtype=np.float64)
    else:
        alpha = s / s[-1]
    g_path = float(g_start) + alpha * (float(g_goal) - float(g_start))
    g_path[0] = float(g_start)
    g_path[-1] = float(g_goal)
    return g_path


def _evaluate_smooth_arc(
    knots_q: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    distractors: Sequence[DistractorOBB] = (),
) -> np.ndarray | None:
    """Evaluate a smooth clamped spline through `knots_q` and validate densely."""
    diffs = np.linalg.norm(np.diff(knots_q, axis=0), axis=1)
    total_len = float(np.sum(diffs))
    if total_len <= 1e-9:
        if _check_state_valid(knots_q[0], arm, carrying_cube, distractors=distractors) and _check_state_valid(
            knots_q[-1], arm, carrying_cube, distractors=distractors
        ):
            return np.vstack([knots_q[0], knots_q[-1]])
        return None

    s_knots = np.concatenate([np.array([0.0], dtype=np.float64), np.cumsum(diffs)])
    s_knots /= s_knots[-1]

    candidates = [
        CubicSpline(s_knots, knots_q, axis=0, bc_type="clamped"),
        PchipInterpolator(s_knots, knots_q, axis=0),
    ]
    n_eval = max(25, int(np.ceil(total_len / (_DENSE_CHECK_STEP_RAD * 0.75))) + 1)
    u_eval = np.linspace(0.0, 1.0, n_eval, dtype=np.float64)

    for interp in candidates:
        q_dense = np.asarray(interp(u_eval), dtype=np.float64)
        q_dense[0] = knots_q[0]
        q_dense[-1] = knots_q[-1]

        # Refine if curvature stretched any step past _DENSE_CHECK_STEP_RAD.
        for _ in range(3):
            max_step = float(np.max(np.linalg.norm(np.diff(q_dense, axis=0), axis=1)))
            if max_step <= _DENSE_CHECK_STEP_RAD:
                break
            n_eval = int(np.ceil(n_eval * (max_step / (_DENSE_CHECK_STEP_RAD * 0.85)))) + 2
            u_eval = np.linspace(0.0, 1.0, n_eval, dtype=np.float64)
            q_dense = np.asarray(interp(u_eval), dtype=np.float64)
            q_dense[0] = knots_q[0]
            q_dense[-1] = knots_q[-1]

        if float(np.max(np.linalg.norm(np.diff(q_dense, axis=0), axis=1))) > _DENSE_CHECK_STEP_RAD:
            q_dense = _densify_polyline(q_dense, _DENSE_CHECK_STEP_RAD)

        if all(_check_state_valid(q, arm, carrying_cube, distractors=distractors) for q in q_dense):
            return q_dense
    return None


def _build_via_knots(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    arm: Literal["left", "right"],
    *,
    q_home_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Build 2- or 3-point knots with an elevated-shoulder via-point for large pan sweeps."""
    pan_delta = abs(float(q_goal[0] - q_start[0]))
    if pan_delta <= 0.6:
        return np.vstack([q_start, q_goal])

    q_via = 0.5 * (q_start + q_goal)
    home_ref = np.zeros(5, dtype=np.float64) if q_home_ref is None else np.asarray(q_home_ref, dtype=np.float64)
    if arm == "left" and q_start[0] > 0.8 and float(np.linalg.norm(q_goal - home_ref)) < 0.25:
        # High-clearance pull-back-first sweep retreating cleanly away from Right at handover.
        q_pull = 0.82 * q_start + 0.18 * q_goal
        q_pull[1] = min(float(q_start[1]), -1.42)
        q_pull[2] = max(float(q_start[2]), 1.38)
        q_via[1] = min(float(q_start[1]), float(q_goal[1]), -1.32)
        q_via[2] = max(float(q_start[2]), float(q_goal[2]), 1.30)
        q_pull = np.clip(q_pull, SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)
        q_via = np.clip(q_via, SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)
        return np.vstack([q_start, q_pull, q_via, q_goal])
    elif arm == "right" and q_start[0] < -0.8 and q_goal[0] > -0.2:
        # Elevated transit from handover to basket clearing table and basket rim.
        q_via[1] = min(float(q_start[1]), float(q_goal[1]), -0.90)
        q_via[2] = 0.65
    else:
        q_via[1] = min(float(q_start[1]), float(q_goal[1]), -0.45)
        q_via[2] = max(float(q_start[2]), float(q_goal[2]), 0.45)

    q_via = np.clip(q_via, SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)
    return np.vstack([q_start, q_via, q_goal])


def _rrt_nearest(nodes: list[np.ndarray], q_target: np.ndarray) -> int:
    arr = np.asarray(nodes, dtype=np.float64)
    dists = np.linalg.norm(arr - q_target[None, :], axis=1)
    return int(np.argmin(dists))


def _rrt_extend(
    nodes: list[np.ndarray],
    parents: list[int],
    q_target: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    step_size: float = _RRT_STEP_SIZE_RAD,
    distractors: Sequence[DistractorOBB] = (),
) -> tuple[Literal["reached", "advanced", "trapped"], int]:
    idx_near = _rrt_nearest(nodes, q_target)
    q_near = nodes[idx_near]
    diff = q_target - q_near
    dist = float(np.linalg.norm(diff))
    if dist < 1e-9:
        return "reached", idx_near

    if dist <= step_size:
        q_new = q_target.copy()
        status: Literal["reached", "advanced"] = "reached"
    else:
        q_new = q_near + (step_size / dist) * diff
        status = "advanced"

    if _is_edge_valid(q_near, q_new, arm, carrying_cube, step=_DENSE_CHECK_STEP_RAD, distractors=distractors):
        nodes.append(q_new)
        parents.append(idx_near)
        return status, len(nodes) - 1
    return "trapped", idx_near


def _rrt_connect(
    nodes: list[np.ndarray],
    parents: list[int],
    q_target: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    step_size: float = _RRT_STEP_SIZE_RAD,
    distractors: Sequence[DistractorOBB] = (),
) -> tuple[Literal["reached", "trapped"], int]:
    while True:
        status, idx = _rrt_extend(nodes, parents, q_target, arm, carrying_cube, step_size, distractors=distractors)
        if status == "reached":
            return "reached", idx
        if status == "trapped":
            return "trapped", idx


def _trace_chain(nodes: list[np.ndarray], parents: list[int], idx: int) -> list[np.ndarray]:
    chain: list[np.ndarray] = []
    cur = idx
    while cur != -1:
        chain.append(nodes[cur])
        cur = parents[cur]
    chain.reverse()
    return chain


def _bidirectional_rrt_connect(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    rng: np.random.Generator,
    step_size: float = _RRT_STEP_SIZE_RAD,
    max_iters: int = _RRT_MAX_ITERS,
    distractors: Sequence[DistractorOBB] = (),
) -> np.ndarray:
    """Run deterministic Bidirectional RRT-Connect in 5-DoF joint space."""
    nodes_a: list[np.ndarray] = [q_start.copy()]
    parents_a: list[int] = [-1]
    nodes_b: list[np.ndarray] = [q_goal.copy()]
    parents_b: list[int] = [-1]
    a_is_start = True

    for _ in range(max_iters):
        if float(rng.random()) < 0.10:
            q_rand = q_goal.copy() if a_is_start else q_start.copy()
        else:
            q_rand = rng.uniform(SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)

        status_a, idx_a = _rrt_extend(
            nodes_a, parents_a, q_rand, arm, carrying_cube, step_size, distractors=distractors
        )
        if status_a != "trapped":
            status_b, idx_b = _rrt_connect(
                nodes_b, parents_b, nodes_a[idx_a], arm, carrying_cube, step_size, distractors=distractors
            )
            if status_b == "reached":
                chain_a = _trace_chain(nodes_a, parents_a, idx_a)
                chain_b = _trace_chain(nodes_b, parents_b, idx_b)
                if a_is_start:
                    # chain_b[-1] equals chain_a[-1]
                    path = chain_a + list(reversed(chain_b[:-1]))
                else:
                    path = chain_b + list(reversed(chain_a[:-1]))
                return np.asarray(path, dtype=np.float64)

        nodes_a, nodes_b = nodes_b, nodes_a
        parents_a, parents_b = parents_b, parents_a
        a_is_start = not a_is_start

    raise RuntimeError(
        f"Bidirectional RRT-Connect failed for {arm} arm after {max_iters} iterations "
        f"(start={np.round(q_start, 4)}, goal={np.round(q_goal, 4)}, carrying_cube={carrying_cube})"
    )


def _greedy_shortcut(
    waypoints: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    rng: np.random.Generator,
    passes: int = _SHORTCUT_PASSES,
    distractors: Sequence[DistractorOBB] = (),
) -> np.ndarray:
    """Greedily shortcut an RRT polyline while maintaining dense edge validity."""
    pts = [w.copy() for w in waypoints]
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    if _is_edge_valid(pts[0], pts[-1], arm, carrying_cube, step=_DENSE_CHECK_STEP_RAD, distractors=distractors):
        return np.vstack([pts[0], pts[-1]])

    for _ in range(passes):
        n = len(pts)
        if n <= 2:
            break
        i = int(rng.integers(0, n - 2))
        j = int(rng.integers(i + 2, n))
        if _is_edge_valid(pts[i], pts[j], arm, carrying_cube, step=_DENSE_CHECK_STEP_RAD, distractors=distractors):
            pts = pts[: i + 1] + pts[j:]
    return np.asarray(pts, dtype=np.float64)


def _clamped_bspline_smooth(
    waypoints: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    distractors: Sequence[DistractorOBB] = (),
) -> np.ndarray:
    """Smooth a validated polyline with a clamped B-spline, re-checking dense validity."""
    if len(waypoints) <= 2:
        return _densify_polyline(waypoints, _DENSE_CHECK_STEP_RAD)

    ctrl = waypoints.copy()
    for _ in range(5):
        n_ctrl = len(ctrl)
        k = min(3, n_ctrl - 1)
        n_interior = max(0, n_ctrl - k - 1)
        interior = np.linspace(0.0, 1.0, n_interior + 2, dtype=np.float64)[1:-1]
        knots = np.concatenate(
            [
                np.zeros(k + 1, dtype=np.float64),
                interior,
                np.ones(k + 1, dtype=np.float64),
            ]
        )
        bsp = BSpline(knots, ctrl, k)

        chord_len = float(np.sum(np.linalg.norm(np.diff(ctrl, axis=0), axis=1)))
        n_eval = max(25, int(np.ceil(chord_len / (_DENSE_CHECK_STEP_RAD * 0.75))) + 1)
        u_eval = np.linspace(0.0, 1.0, n_eval, dtype=np.float64)
        q_dense = np.asarray(bsp(u_eval), dtype=np.float64)
        q_dense[0] = waypoints[0]
        q_dense[-1] = waypoints[-1]
        if float(np.max(np.linalg.norm(np.diff(q_dense, axis=0), axis=1))) > _DENSE_CHECK_STEP_RAD:
            q_dense = _densify_polyline(q_dense, _DENSE_CHECK_STEP_RAD)

        if all(_check_state_valid(q, arm, carrying_cube, distractors=distractors) for q in q_dense):
            return q_dense

        # Pull control polygon closer to the already-validated polyline.
        sub: list[np.ndarray] = [ctrl[0]]
        for idx in range(len(ctrl) - 1):
            sub.append(0.5 * (ctrl[idx] + ctrl[idx + 1]))
            sub.append(ctrl[idx + 1])
        ctrl = np.asarray(sub, dtype=np.float64)

    return _densify_polyline(waypoints, _DENSE_CHECK_STEP_RAD)


def plan_connecting_segment(
    q_start: np.ndarray,
    g_start: float,
    q_goal: np.ndarray,
    g_goal: float,
    arm: Literal["left", "right"],
    skill_name: str = "connect",
    carrying_cube: bool = False,
    handover_role: str = "none",
    seed: int = 0,
    distractors: Sequence[DistractorOBB] = (),
    *,
    arm_layout_preset: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Plan a valid 5-DoF connecting trajectory `(q_path (M, 5), g_path (M,))`."""
    if arm_layout_preset is not None:
        with use_arm_layout(arm_layout_preset):
            return plan_connecting_segment(
                q_start,
                g_start,
                q_goal,
                g_goal,
                arm,
                skill_name=skill_name,
                carrying_cube=carrying_cube,
                handover_role=handover_role,
                seed=seed,
                distractors=distractors,
                arm_layout_preset=None,
            )
    del skill_name, handover_role
    qs = np.asarray(q_start, dtype=np.float64).copy()
    qg = np.asarray(q_goal, dtype=np.float64).copy()
    if qs.shape != (5,) or qg.shape != (5,):
        raise ValueError(f"Expected (5,) joint vectors, got {qs.shape} and {qg.shape}")
    if not _check_state_valid(qs, arm, carrying_cube, distractors=distractors):
        raise ValueError(f"Invalid start state for {arm} arm: {np.round(qs, 4)}")
    if not _check_state_valid(qg, arm, carrying_cube, distractors=distractors):
        raise ValueError(f"Invalid goal state for {arm} arm: {np.round(qg, 4)}")

    if np.allclose(qs, qg, atol=1e-7):
        dg = abs(float(g_goal) - float(g_start))
        m = max(2, int(np.ceil(dg / _DENSE_CHECK_STEP_RAD)) + 1)
        alphas = np.linspace(0.0, 1.0, m, dtype=np.float64)
        q_path = qs[None, :] + alphas[:, None] * (qg - qs)[None, :]
        q_path[0] = qs
        q_path[-1] = qg
        g_path = np.linspace(float(g_start), float(g_goal), m, dtype=np.float64)
        return q_path, g_path

    knots_q = _build_via_knots(qs, qg, arm)
    q_path = _evaluate_smooth_arc(knots_q, arm, carrying_cube, distractors=distractors)
    if q_path is None and distractors:
        # Try elevated shoulder via-points and clear-before-translate arc clearing 64 mm distractors
        for s_lift, e_flex in ((-0.55, 0.55), (-0.80, 0.72), (-1.05, 0.88)):
            q_hi = 0.5 * (qs + qg)
            q_hi[1] = min(float(qs[1]), float(qg[1]), s_lift)
            q_hi[2] = max(float(qs[2]), float(qg[2]), e_flex)
            q_hi = np.clip(q_hi, SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)
            q_path = _evaluate_smooth_arc(np.vstack([qs, q_hi, qg]), arm, carrying_cube, distractors=distractors)
            if q_path is not None:
                break
            if carrying_cube and arm == "left":
                q_up = qs.copy()
                q_up[1] = min(float(qs[1]) - 0.22, s_lift)
                q_up[2] = max(float(qs[2]) + 0.18, e_flex)
                q_up = np.clip(q_up, SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)
                q_path = _evaluate_smooth_arc(
                    np.vstack([qs, q_up, q_hi, qg]), arm, carrying_cube, distractors=distractors
                )
                if q_path is not None:
                    break
    if q_path is None:
        rng = np.random.default_rng(seed)
        raw_rrt = _bidirectional_rrt_connect(qs, qg, arm, carrying_cube, rng, distractors=distractors)
        shortcut = _greedy_shortcut(raw_rrt, arm, carrying_cube, rng, distractors=distractors)
        q_path = _clamped_bspline_smooth(shortcut, arm, carrying_cube, distractors=distractors)

    q_path[0] = qs
    q_path[-1] = qg
    g_path = _interpolate_gripper_by_arclength(q_path, float(g_start), float(g_goal))
    return q_path, g_path


def _decimate_dense_path(
    q_path: np.ndarray,
    g_path: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample a dense `(q_path, g_path)` into macro steps `<= 0.174 rad` arm, `<= 0.20 rad` gripper."""
    m = len(q_path)
    if m <= 1:
        return q_path.copy(), g_path.copy()

    macro_q: list[np.ndarray] = [q_path[0].copy()]
    macro_g: list[float] = [float(g_path[0])]
    idx = 0
    while idx < m - 1:
        best = idx
        for j in range(idx + 1, m):
            dq = float(np.max(np.abs(q_path[j] - q_path[idx])))
            dg = abs(float(g_path[j]) - float(g_path[idx]))
            if dq <= _MACRO_ARM_STEP_RAD and dg <= _MACRO_GRIPPER_STEP_RAD:
                best = j
            else:
                break
        if best == idx:
            # Linearly subdivide the single dense step if its gripper delta exceeded macro step.
            qa = q_path[idx]
            qb = q_path[idx + 1]
            ga = float(g_path[idx])
            gb = float(g_path[idx + 1])
            n_sub = max(
                1,
                int(np.ceil(float(np.max(np.abs(qb - qa))) / _MACRO_ARM_STEP_RAD)),
                int(np.ceil(abs(gb - ga) / _MACRO_GRIPPER_STEP_RAD)),
            )
            for s in range(1, n_sub + 1):
                alpha = s / n_sub
                macro_q.append(qa + alpha * (qb - qa))
                macro_g.append(ga + alpha * (gb - ga))
            idx += 1
        else:
            macro_q.append(q_path[best].copy())
            macro_g.append(float(g_path[best]))
            idx = best

    macro_q[-1] = q_path[-1].copy()
    macro_g[-1] = float(g_path[-1])
    return np.asarray(macro_q, dtype=np.float64), np.asarray(macro_g, dtype=np.float64)


def _subdivide_edge(
    q_a: np.ndarray,
    g_a: float,
    q_b: np.ndarray,
    g_b: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return interior macro points strictly between `(q_a, g_a)` and `(q_b, g_b)`."""
    max_dq = float(np.max(np.abs(q_b - q_a)))
    abs_dg = abs(float(g_b - g_a))
    n_sub = max(
        1,
        int(np.ceil(max_dq / _MACRO_ARM_STEP_RAD)),
        int(np.ceil(abs_dg / _MACRO_GRIPPER_STEP_RAD)),
    )
    if n_sub <= 1:
        return np.empty((0, 5), dtype=np.float64), np.empty((0,), dtype=np.float64)

    alphas = np.arange(1, n_sub, dtype=np.float64) / n_sub
    q_int = q_a[None, :] + alphas[:, None] * (q_b - q_a)[None, :]
    g_int = float(g_a) + alphas * (float(g_b) - float(g_a))
    return q_int, g_int


def _transition_handover_role(
    arm: Literal["left", "right"],
    role_a: str,
    role_b: str,
) -> str:
    if arm == "left" and (role_a == "hold" or role_b == "hold"):
        return "hold"
    if arm == "right" and (role_a == "cograsp" or role_b == "cograsp"):
        return "cograsp"
    return "none"


def _node_max_wait(
    idx_hint_is_endpoint: bool,
    skill_name: str,
    event_tag: str,
) -> float | None:
    if idx_hint_is_endpoint or skill_name.startswith("connect") or event_tag in _WAIT_ALLOWED_EVENTS:
        return None
    return 0.0


def _preserve_edge_validity_on_decimation(
    q_dense: np.ndarray,
    g_dense: np.ndarray,
    macro_q: np.ndarray,
    macro_g: np.ndarray,
    arm: Literal["left", "right"],
    carrying_cube: bool,
    distractors: Sequence[DistractorOBB],
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure decimated chords never cut inside distractor or carried-cube clearance margins."""
    if not distractors or len(macro_q) <= 1:
        return macro_q, macro_g

    out_q: list[np.ndarray] = [macro_q[0]]
    out_g: list[float] = [float(macro_g[0])]
    d_idx = 0
    for k in range(len(macro_q) - 1):
        qa, qb = macro_q[k], macro_q[k + 1]
        if _is_edge_valid(qa, qb, arm, carrying_cube, distractors=distractors):
            out_q.append(qb)
            out_g.append(float(macro_g[k + 1]))
            continue
        # Locate dense slice spanning [qa, qb] and retain dense waypoints along that chord
        best_j = d_idx
        best_err = float("inf")
        for j in range(d_idx, len(q_dense)):
            err = float(np.linalg.norm(q_dense[j] - qb))
            if err < best_err:
                best_err = err
                best_j = j
                if err < 1e-6:
                    break
        if best_j > d_idx:
            for j in range(d_idx + 1, best_j + 1):
                out_q.append(q_dense[j])
                out_g.append(float(g_dense[j]))
            d_idx = best_j
        else:
            out_q.append(qb)
            out_g.append(float(macro_g[k + 1]))
    out_q[-1] = macro_q[-1]
    out_g[-1] = float(macro_g[-1])
    return np.asarray(out_q, dtype=np.float64), np.asarray(out_g, dtype=np.float64)


def _append_connect_segment(
    nodes: list[WaypointNode],
    q_goal: np.ndarray,
    g_goal: float,
    arm: Literal["left", "right"],
    skill_name: str,
    carrying_cube: bool,
    seed: int,
    distractors: Sequence[DistractorOBB] = (),
) -> None:
    """Plan and append interior macro nodes from `nodes[-1]` to `(q_goal, g_goal)`."""
    last = nodes[-1]
    q_dense, g_dense = plan_connecting_segment(
        last.q_arm,
        last.gripper,
        q_goal,
        g_goal,
        arm=arm,
        skill_name=skill_name,
        carrying_cube=carrying_cube,
        handover_role="none",
        seed=seed,
        distractors=distractors,
    )
    macro_q, macro_g = _decimate_dense_path(q_dense, g_dense)
    if distractors:
        macro_q, macro_g = _preserve_edge_validity_on_decimation(
            q_dense, g_dense, macro_q, macro_g, arm, carrying_cube, distractors
        )
    # Interior nodes only; endpoint node is appended by the caller with its own metadata.
    for k in range(1, len(macro_q) - 1):
        nodes.append(
            WaypointNode(
                q_arm=macro_q[k].copy(),
                gripper=float(macro_g[k]),
                skill_name=skill_name,
                min_dwell_ticks=0.0,
                max_wait_ticks=None,
                carrying_cube=carrying_cube,
                handover_role="none",
                event_tag="",
            )
        )


def _append_skill(
    nodes: list[WaypointNode],
    skill: AdaptedSkill,
    connect_before: bool,
    connect_name: str,
    seed: int,
    distractors: Sequence[DistractorOBB] = (),
) -> None:
    """Append an `AdaptedSkill` (optionally preceded by a `connect` arc) with macro subdivision."""
    q_wp0 = np.asarray(skill.q_waypoints[0], dtype=np.float64)
    g_wp0 = float(skill.gripper_waypoints[0])
    last = nodes[-1]
    entry_carrying = bool(last.carrying_cube and skill.carrying_cube[0])

    if connect_before:
        _append_connect_segment(
            nodes,
            q_wp0,
            g_wp0,
            arm=skill.arm,
            skill_name=connect_name,
            carrying_cube=entry_carrying,
            seed=seed,
            distractors=distractors,
        )
    else:
        # Direct skill-to-skill transition: subdivide linearly if valid, else fall back to planner.
        if _is_edge_valid(last.q_arm, q_wp0, skill.arm, entry_carrying, distractors=distractors):
            q_int, g_int = _subdivide_edge(last.q_arm, last.gripper, q_wp0, g_wp0)
        else:
            q_dense, g_dense = plan_connecting_segment(
                last.q_arm,
                last.gripper,
                q_wp0,
                g_wp0,
                arm=skill.arm,
                skill_name=skill.name,
                carrying_cube=entry_carrying,
                handover_role=skill.handover_roles[0],
                seed=seed,
                distractors=distractors,
            )
            macro_q, macro_g = _decimate_dense_path(q_dense, g_dense)
            q_int, g_int = macro_q[1:-1], macro_g[1:-1]

        trans_role = _transition_handover_role(skill.arm, last.handover_role, skill.handover_roles[0])
        for k in range(len(q_int)):
            nodes.append(
                WaypointNode(
                    q_arm=q_int[k].copy(),
                    gripper=float(g_int[k]),
                    skill_name=skill.name,
                    min_dwell_ticks=0.0,
                    max_wait_ticks=0.0,
                    carrying_cube=entry_carrying,
                    handover_role=trans_role,
                    event_tag="",
                )
            )

    n_wp = len(skill.q_waypoints)
    for k in range(n_wp):
        q_cur = np.asarray(skill.q_waypoints[k], dtype=np.float64)
        g_cur = float(skill.gripper_waypoints[k])
        role_cur = str(skill.handover_roles[k])
        tag_cur = str(skill.event_tags[k])
        carry_cur = bool(skill.carrying_cube[k])

        if k > 0:
            prev = nodes[-1]
            sub_carry = bool(prev.carrying_cube and carry_cur)
            sub_role = _transition_handover_role(skill.arm, prev.handover_role, role_cur)
            if _is_edge_valid(prev.q_arm, q_cur, skill.arm, sub_carry, distractors=distractors):
                q_int, g_int = _subdivide_edge(prev.q_arm, prev.gripper, q_cur, g_cur)
            else:
                q_dense, g_dense = plan_connecting_segment(
                    prev.q_arm,
                    prev.gripper,
                    q_cur,
                    g_cur,
                    arm=skill.arm,
                    skill_name=skill.name,
                    carrying_cube=sub_carry,
                    handover_role=sub_role,
                    seed=seed + k,
                    distractors=distractors,
                )
                macro_q, macro_g = _decimate_dense_path(q_dense, g_dense)
                q_int, g_int = macro_q[1:-1], macro_g[1:-1]

            for m_idx in range(len(q_int)):
                nodes.append(
                    WaypointNode(
                        q_arm=q_int[m_idx].copy(),
                        gripper=float(g_int[m_idx]),
                        skill_name=skill.name,
                        min_dwell_ticks=0.0,
                        max_wait_ticks=0.0,
                        carrying_cube=sub_carry,
                        handover_role=sub_role,
                        event_tag="",
                    )
                )

        nodes.append(
            WaypointNode(
                q_arm=q_cur.copy(),
                gripper=g_cur,
                skill_name=skill.name,
                min_dwell_ticks=float(skill.dwell_ticks[k]),
                max_wait_ticks=_node_max_wait(False, skill.name, tag_cur),
                carrying_cube=carry_cur,
                handover_role=role_cur,
                event_tag=tag_cur,
            )
        )


def _finalize_composite_path(arm: Literal["left", "right"], nodes: list[WaypointNode]) -> ArmCompositePath:
    """Set boundary wait rules, compute `min_edge_ticks`, and build `event_indices`."""
    nodes[0].max_wait_ticks = None
    nodes[-1].max_wait_ticks = None

    n = len(nodes)
    min_edge_ticks = np.empty(n - 1, dtype=np.float64)
    for i in range(n - 1):
        max_abs_dq = float(np.max(np.abs(nodes[i + 1].q_arm - nodes[i].q_arm)))
        abs_dg = abs(float(nodes[i + 1].gripper - nodes[i].gripper))
        min_edge_ticks[i] = max(
            1.0,
            float(np.ceil(max(max_abs_dq / _EDGE_ARM_RATE_RAD, abs_dg / _EDGE_GRIPPER_RATE_RAD))),
        )

    event_indices: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        if node.event_tag:
            if node.event_tag in event_indices:
                raise ValueError(f"Duplicate event_tag {node.event_tag!r} in {arm} path")
            event_indices[node.event_tag] = idx

    return ArmCompositePath(
        arm=arm,
        nodes=nodes,
        min_edge_ticks=min_edge_ticks,
        event_indices=event_indices,
    )


def _make_home_open_sequence(
    arm: Literal["left", "right"],
    *,
    home_pose_preset: str = DEFAULT_HOME_POSE_PRESET,
    jaw_only_home_open: bool = False,
) -> list[WaypointNode]:
    """Build Home (g=0.0) -> Home Open / Unfold Via (g=0.7854) macro nodes for one arm."""
    active_home = validate_home_pose_preset(home_pose_preset)
    q_home = home_pose_q5(active_home, arm)
    q_via = home_pose_unfold_via_q5(active_home)
    q_open_end = q_home if q_via is None else q_via
    nodes: list[WaypointNode] = [
        WaypointNode(
            q_arm=q_home.copy(),
            gripper=GRIPPER_HOME_CLOSED_RAD,
            skill_name="connect_home_open",
            min_dwell_ticks=0.0,
            max_wait_ticks=None,
            carrying_cube=False,
            handover_role="none",
            event_tag="",
        )
    ]
    if jaw_only_home_open and q_via is not None:
        # Pure jaw-only open while arm stays motionless at q_home, subdivided into 4 equal chords
        # (4 * ceil(0.19635 / 0.032) = 28 ticks, 0.02805 rad/tick) to match m12_352's exact pre-open
        # buffer and keep PD-lagged jaw targets strictly inside the 0.040 rad/tick step-box.
        for frac in (0.25, 0.50, 0.75, 1.0):
            nodes.append(
                WaypointNode(
                    q_arm=q_home.copy(),
                    gripper=float(frac * GRIPPER_OPEN_RAD),
                    skill_name="connect_home_open",
                    min_dwell_ticks=0.0,
                    max_wait_ticks=None,
                    carrying_cube=False,
                    handover_role="none",
                    event_tag="",
                )
            )
        q_int, g_int = _subdivide_edge(q_home, GRIPPER_OPEN_RAD, q_open_end, GRIPPER_OPEN_RAD)
    else:
        q_int, g_int = _subdivide_edge(q_home, GRIPPER_HOME_CLOSED_RAD, q_open_end, GRIPPER_OPEN_RAD)
    for k in range(len(q_int)):
        nodes.append(
            WaypointNode(
                q_arm=q_int[k].copy(),
                gripper=float(g_int[k]),
                skill_name="connect_home_open",
                min_dwell_ticks=0.0,
                max_wait_ticks=None,
                carrying_cube=False,
                handover_role="none",
                event_tag="",
            )
        )
    nodes.append(
        WaypointNode(
            q_arm=q_open_end.copy(),
            gripper=GRIPPER_OPEN_RAD,
            skill_name="connect_home_open",
            min_dwell_ticks=0.0,
            max_wait_ticks=None,
            carrying_cube=False,
            handover_role="none",
            event_tag="",
        )
    )
    return nodes


def _compute_overhead_pickup_approach(
    q_pregrasp: np.ndarray,
    distractors: Sequence[DistractorOBB] = (),
    lift_target_z_m: float | None = None,
    *,
    max_grasp_abs_j4_rad: float | None = None,
) -> np.ndarray | None:
    """Solve a high vertical overhead approach pose (`z_tcp >= 0.110 m`, `>50 mm` above the 40 mm cube)."""
    fk_pre = forward_kinematics(q_pregrasp, "left")
    T_high = fk_pre.T_tcp.copy()
    z_floor = max(0.110, float(lift_target_z_m or 0.110))
    T_high[2, 3] = max(z_floor, float(T_high[2, 3]) + 0.050)
    q_high = solve_ik_5dof(T_high, q_pregrasp, arm="left", min_tcp_z=0.009, max_iters=65)
    if max_grasp_abs_j4_rad is not None and abs(float(q_high[4])) > float(max_grasp_abs_j4_rad) + 1e-9:
        return None
    if not is_state_valid(q_high, "left", carrying_cube=False, distractors=distractors):
        return None
    fk_high = forward_kinematics(q_high, "left")
    if float(np.linalg.norm(fk_high.T_tcp[:2, 3] - fk_pre.T_tcp[:2, 3])) > 0.005:
        return None
    if float(fk_high.T_tcp[2, 3]) < float(fk_pre.T_tcp[2, 3]) + 0.035:
        return None
    return q_high


def _inject_wide_open_pickup_descent(
    pickup_skill: AdaptedSkill,
    distractors: Sequence[DistractorOBB] = (),
    *,
    max_grasp_abs_j4_rad: float | None = None,
) -> AdaptedSkill:
    """Shift open-jaw vertical descent +4.5 mm along ``+X_tcp`` before sliding in to grasp.

    Fixes Bug A (high-stop missed pickups where the fixed finger barely grazes the 40 mm
    cube top during vertical descent) without mutating ``adapt_skills_to_scene``.
    """
    if "left_grasp_locked" not in pickup_skill.event_tags:
        return pickup_skill
    i_lock = pickup_skill.event_tags.index("left_grasp_locked")
    i_grasp_open = i_lock - 1
    i_pre = i_lock - 2
    if i_pre < 0:
        return pickup_skill

    q_pre = pickup_skill.q_waypoints[i_pre]
    q_open = pickup_skill.q_waypoints[i_grasp_open]
    fk_pre = forward_kinematics(q_pre, "left")
    fk_open = forward_kinematics(q_open, "left")
    x_dir = fk_open.T_tcp[:3, 0].copy()
    x_dir[2] = 0.0
    n_x = float(np.linalg.norm(x_dir))
    if n_x < 1e-6:
        return pickup_skill
    x_dir /= n_x

    shift = 0.0045 * x_dir
    T_pre_c = fk_pre.T_tcp.copy()
    T_pre_c[:3, 3] = T_pre_c[:3, 3] + shift
    T_desc_c = fk_open.T_tcp.copy()
    T_desc_c[:3, 3] = T_desc_c[:3, 3] + shift

    q_pre_c = solve_ik_5dof(T_pre_c, q_pre, arm="left", min_tcp_z=0.0090, max_iters=65)
    q_desc_c = solve_ik_5dof(T_desc_c, q_pre_c, arm="left", min_tcp_z=0.0090, max_iters=65)
    if max_grasp_abs_j4_rad is not None:
        cap = float(max_grasp_abs_j4_rad) + 1e-9
        if abs(float(q_pre_c[4])) > cap or abs(float(q_desc_c[4])) > cap:
            return pickup_skill

    fk_pc = forward_kinematics(q_pre_c, "left")
    fk_dc = forward_kinematics(q_desc_c, "left")
    if float(np.linalg.norm(fk_pc.T_tcp[:3, 3] - T_pre_c[:3, 3])) > 0.0035:
        return pickup_skill
    if float(np.linalg.norm(fk_dc.T_tcp[:3, 3] - T_desc_c[:3, 3])) > 0.0035:
        return pickup_skill
    if not (
        _check_state_valid(q_pre_c, "left", False, distractors=distractors)
        and _check_state_valid(q_desc_c, "left", False, distractors=distractors)
        and _is_edge_valid(q_pre_c, q_desc_c, "left", False, distractors=distractors)
        and _is_edge_valid(q_desc_c, q_open, "left", False, distractors=distractors)
    ):
        return pickup_skill

    q_wps = pickup_skill.q_waypoints.copy()
    q_wps[i_pre] = q_pre_c
    q_new = np.vstack([q_wps[:i_grasp_open], q_desc_c[None, :], q_wps[i_grasp_open:]])
    g_new = np.concatenate(
        [
            pickup_skill.gripper_waypoints[:i_grasp_open],
            [GRIPPER_OPEN_RAD],
            pickup_skill.gripper_waypoints[i_grasp_open:],
        ]
    )
    d_new = np.concatenate(
        [
            pickup_skill.dwell_ticks[:i_grasp_open],
            [3.0],
            pickup_skill.dwell_ticks[i_grasp_open:],
        ]
    )
    c_new = np.concatenate(
        [
            pickup_skill.carrying_cube[:i_grasp_open],
            [False],
            pickup_skill.carrying_cube[i_grasp_open:],
        ]
    )
    r_new = pickup_skill.handover_roles[:i_grasp_open] + ("none",) + pickup_skill.handover_roles[i_grasp_open:]
    t_new = pickup_skill.event_tags[:i_grasp_open] + ("",) + pickup_skill.event_tags[i_grasp_open:]
    return AdaptedSkill(
        name=pickup_skill.name,
        arm=pickup_skill.arm,
        q_waypoints=q_new,
        gripper_waypoints=g_new,
        dwell_ticks=d_new,
        carrying_cube=c_new,
        handover_roles=r_new,
        event_tags=t_new,
    )


def build_arm_composite_paths(
    adapted_skills: dict[str, AdaptedSkill],
    seed: int = 42,
    distractors: Sequence[DistractorOBB] = (),
    lift_target_z_m: float | None = None,
    *,
    trim_q_via_wait: bool = False,
    trim_safe_handover_only: bool = False,
    unmask_prefix: bool = False,
    max_grasp_abs_j4_rad: float | None = None,
    arm_layout_preset: str | None = None,
    home_pose_preset: str = DEFAULT_HOME_POSE_PRESET,
    jaw_only_right_home_open: bool = False,
) -> tuple[ArmCompositePath, ArmCompositePath]:
    """Assemble Left and Right `ArmCompositePath` sequences from adapted contact skills."""
    active_home = validate_home_pose_preset(home_pose_preset)
    if arm_layout_preset is not None:
        with use_arm_layout(arm_layout_preset):
            return build_arm_composite_paths(
                adapted_skills,
                seed=seed,
                distractors=distractors,
                lift_target_z_m=lift_target_z_m,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
                unmask_prefix=unmask_prefix,
                max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
                arm_layout_preset=None,
                home_pose_preset=active_home,
                jaw_only_right_home_open=jaw_only_right_home_open,
            )
    if trim_q_via_wait and trim_safe_handover_only:
        raise ValueError("Cannot combine trim_q_via_wait=True and trim_safe_handover_only=True")
    if trim_safe_handover_only and unmask_prefix:
        raise ValueError("Cannot combine trim_safe_handover_only=True with unmask_prefix=True")
    required = (
        "left_pickup_cube",
        "left_lift_to_handover",
        "left_release_retreat",
        "right_handover_grasp",
        "right_place_in_basket",
        "right_retreat_home",
    )
    for key in required:
        if key not in adapted_skills:
            raise KeyError(f"Missing required adapted skill: {key!r}")

    # Left composite path:
    # Home (g=0) -> [optional collision-checked unmask arc] -> connect_left_pickup
    # (via z>=110mm overhead approach opening jaw concurrently)
    # -> vertical drop into left_pickup_cube -> connect -> left_lift_to_handover
    # -> left_release_retreat -> connect -> Left Home (g=0.7854)
    q_home = home_pose_q5(active_home, "left")
    q_home_r = home_pose_q5(active_home, "right")
    q_via_home = home_pose_unfold_via_q5(active_home)
    ret_jaw = (
        GRIPPER_OPEN_RAD
        if active_home == HOME_POSE_PRESET_ZERO
        else home_pose_return_jaw_rad(active_home)
    )
    left_nodes = [
        WaypointNode(
            q_arm=q_home.copy(),
            gripper=GRIPPER_HOME_CLOSED_RAD,
            skill_name="connect_left_pickup",
            min_dwell_ticks=0.0,
            max_wait_ticks=None,
            carrying_cube=False,
            handover_role="none",
            event_tag="",
        )
    ]
    if q_via_home is not None and _check_state_valid(
        q_via_home, "left", False, distractors=distractors
    ) and _is_edge_valid(q_home, q_via_home, "left", False, distractors=distractors):
        q_int_hv, g_int_hv = _subdivide_edge(
            q_home, GRIPPER_HOME_CLOSED_RAD, q_via_home, GRIPPER_OPEN_RAD
        )
        for k in range(len(q_int_hv)):
            left_nodes.append(
                WaypointNode(
                    q_arm=q_int_hv[k].copy(),
                    gripper=float(g_int_hv[k]),
                    skill_name="connect_left_pickup",
                    min_dwell_ticks=0.0,
                    max_wait_ticks=None,
                    carrying_cube=False,
                    handover_role="none",
                    event_tag="",
                )
            )
        left_nodes.append(
            WaypointNode(
                q_arm=q_via_home.copy(),
                gripper=GRIPPER_OPEN_RAD,
                skill_name="connect_left_pickup",
                min_dwell_ticks=0.0,
                max_wait_ticks=None,
                carrying_cube=False,
                handover_role="none",
                event_tag="",
            )
        )
    if unmask_prefix:
        q_unmask = np.asarray(Q_LEFT_UNMASK_RAD, dtype=np.float64).copy()
        if _check_state_valid(q_unmask, "left", False, distractors=distractors) and _is_edge_valid(
            q_home, q_unmask, "left", False, distractors=distractors
        ):
            q_int_u, g_int_u = _subdivide_edge(
                q_home, GRIPPER_HOME_CLOSED_RAD, q_unmask, LEFT_UNMASK_GRIPPER_RAD
            )
            for k in range(len(q_int_u)):
                left_nodes.append(
                    WaypointNode(
                        q_arm=q_int_u[k].copy(),
                        gripper=float(g_int_u[k]),
                        skill_name="connect_left_unmask",
                        min_dwell_ticks=0.0,
                        max_wait_ticks=0.0,
                        carrying_cube=False,
                        handover_role="none",
                        event_tag="",
                    )
                )
            left_nodes.append(
                WaypointNode(
                    q_arm=q_unmask.copy(),
                    gripper=LEFT_UNMASK_GRIPPER_RAD,
                    skill_name="connect_left_unmask",
                    min_dwell_ticks=0.0,
                    max_wait_ticks=0.0,
                    carrying_cube=False,
                    handover_role="none",
                    event_tag="left_unmask_clear",
                )
            )
    pickup_skill = _inject_wide_open_pickup_descent(
        adapted_skills["left_pickup_cube"],
        distractors=distractors,
        max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
    )
    q_high_pickup = _compute_overhead_pickup_approach(
        pickup_skill.q_waypoints[0],
        distractors=distractors,
        lift_target_z_m=lift_target_z_m,
        max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
    )
    if q_high_pickup is not None:
        _append_connect_segment(
            left_nodes,
            q_high_pickup,
            GRIPPER_OPEN_RAD,
            arm="left",
            skill_name="connect_left_pickup",
            carrying_cube=False,
            seed=seed,
            distractors=distractors,
        )
        # Preserve m12's 5-tick overhead hover dwell under trim_safe_handover_only=True
        high_hover_dwell = 2.0 if trim_q_via_wait else 5.0
        left_nodes.append(
            WaypointNode(
                q_arm=q_high_pickup.copy(),
                gripper=GRIPPER_OPEN_RAD,
                skill_name="connect_left_pickup",
                min_dwell_ticks=high_hover_dwell,
                max_wait_ticks=None,
                carrying_cube=False,
                handover_role="none",
                event_tag="",
            )
        )
        _append_skill(
            left_nodes,
            pickup_skill,
            connect_before=False,
            connect_name="",
            seed=seed + 5,
            distractors=distractors,
        )
    else:
        _append_skill(
            left_nodes,
            pickup_skill,
            connect_before=True,
            connect_name="connect_left_pickup",
            seed=seed,
            distractors=distractors,
        )
    _append_skill(
        left_nodes,
        adapted_skills["left_lift_to_handover"],
        connect_before=True,
        connect_name="connect_left_lift",
        seed=seed + 10,
        distractors=distractors,
    )
    _append_skill(
        left_nodes,
        adapted_skills["left_release_retreat"],
        connect_before=False,
        connect_name="",
        seed=seed + 20,
        distractors=distractors,
    )
    if q_via_home is not None and _check_state_valid(
        q_via_home, "left", False, distractors=distractors
    ) and _is_edge_valid(q_via_home, q_home, "left", False, distractors=distractors):
        _append_connect_segment(
            left_nodes,
            q_via_home,
            GRIPPER_OPEN_RAD,
            arm="left",
            skill_name="connect_left_retreat_home",
            carrying_cube=False,
            seed=seed + 30,
            distractors=distractors,
        )
        left_nodes.append(
            WaypointNode(
                q_arm=q_via_home.copy(),
                gripper=GRIPPER_OPEN_RAD,
                skill_name="connect_left_retreat_home",
                min_dwell_ticks=0.0,
                max_wait_ticks=None,
                carrying_cube=False,
                handover_role="none",
                event_tag="",
            )
        )
        q_int_rf, g_int_rf = _subdivide_edge(q_via_home, GRIPPER_OPEN_RAD, q_home, ret_jaw)
        for k in range(len(q_int_rf)):
            left_nodes.append(
                WaypointNode(
                    q_arm=q_int_rf[k].copy(),
                    gripper=float(g_int_rf[k]),
                    skill_name="connect_left_retreat_home",
                    min_dwell_ticks=0.0,
                    max_wait_ticks=None,
                    carrying_cube=False,
                    handover_role="none",
                    event_tag="",
                )
            )
    else:
        _append_connect_segment(
            left_nodes,
            q_home,
            ret_jaw,
            arm="left",
            skill_name="connect_left_retreat_home",
            carrying_cube=False,
            seed=seed + 30,
            distractors=distractors,
        )
    left_nodes.append(
        WaypointNode(
            q_arm=q_home.copy(),
            gripper=ret_jaw,
            skill_name="connect_left_retreat_home",
            min_dwell_ticks=0.0,
            max_wait_ticks=None,
            carrying_cube=False,
            handover_role="none",
            event_tag="",
        )
    )
    left_path = _finalize_composite_path("left", left_nodes)

    # Right composite path:
    # Default: Home (g=0) -> Home Open (g=0.7854) -> connect -> right_handover_grasp
    # Trimmed (--trim-q-via-wait or --trim-safe-handover-only): open jaw concurrently during
    # connect_right_pre_stage and pin max_wait_ticks=0.0 on nodes 1..j_pre so Right stays at Home until just-in-time.
    trim_right_prestage = bool(trim_q_via_wait or trim_safe_handover_only)
    if trim_right_prestage:
        right_nodes = [
            WaypointNode(
                q_arm=q_home_r.copy(),
                gripper=GRIPPER_HOME_CLOSED_RAD,
                skill_name="connect_right_pre_stage",
                min_dwell_ticks=0.0,
                max_wait_ticks=None,
                carrying_cube=False,
                handover_role="none",
                event_tag="",
            )
        ]
        if q_via_home is not None and _check_state_valid(
            q_via_home, "right", False, distractors=distractors
        ) and _is_edge_valid(q_home_r, q_via_home, "right", False, distractors=distractors):
            q_int_rv, g_int_rv = _subdivide_edge(
                q_home_r, GRIPPER_HOME_CLOSED_RAD, q_via_home, GRIPPER_OPEN_RAD
            )
            for k in range(len(q_int_rv)):
                right_nodes.append(
                    WaypointNode(
                        q_arm=q_int_rv[k].copy(),
                        gripper=float(g_int_rv[k]),
                        skill_name="connect_right_pre_stage",
                        min_dwell_ticks=0.0,
                        max_wait_ticks=None,
                        carrying_cube=False,
                        handover_role="none",
                        event_tag="",
                    )
                )
            right_nodes.append(
                WaypointNode(
                    q_arm=q_via_home.copy(),
                    gripper=GRIPPER_OPEN_RAD,
                    skill_name="connect_right_pre_stage",
                    min_dwell_ticks=0.0,
                    max_wait_ticks=None,
                    carrying_cube=False,
                    handover_role="none",
                    event_tag="",
                )
            )
    else:
        right_nodes = _make_home_open_sequence(
            "right",
            home_pose_preset=active_home,
            jaw_only_home_open=jaw_only_right_home_open,
        )
    _append_skill(
        right_nodes,
        adapted_skills["right_handover_grasp"],
        connect_before=True,
        connect_name="connect_right_pre_stage",
        seed=seed + 40,
        distractors=distractors,
    )
    _append_skill(
        right_nodes,
        adapted_skills["right_place_in_basket"],
        connect_before=True,
        connect_name="connect_right_basket",
        seed=seed + 50,
        distractors=distractors,
    )
    _append_skill(
        right_nodes,
        adapted_skills["right_retreat_home"],
        connect_before=False,
        connect_name="",
        seed=seed + 60,
        distractors=distractors,
    )
    right_path = _finalize_composite_path("right", right_nodes)
    if trim_right_prestage and "right_pre_stage" in right_path.event_indices:
        j_pre = int(right_path.event_indices["right_pre_stage"])
        for k in range(1, j_pre + 1):
            right_path.nodes[k].max_wait_ticks = 0.0

    return left_path, right_path
