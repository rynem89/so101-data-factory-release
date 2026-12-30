"""Exact HiGHS MILP bimanual scheduler, physics-aware retimer, and 3D conflict-rectangle builder."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from bimanual_so101.schedulegen.contracts import (
    DEFAULT_MAX_STEPS,
    DEFAULT_RIGHT_PRESTAGE_MODE,
    DT_S,
    INTER_ARM_SAFETY_MARGIN_M,
    PER_STEP_DELTA_12D_RAD,
    RIGHT_PRESTAGE_MODES,
    ArmCompositePath,
    EpisodeMetrics,
    RightPrestageMode,
    SceneConfig,
    ScheduledDemonstration,
    compute_phase_boundaries,
)
from bimanual_so101.schedulegen.kinematics import (
    CARRIED_CUBE_RADIUS_M,
    ArmFKResult,
    evaluate_trajectory_clearances,
    forward_kinematics,
    inter_arm_clearance,
)

# 14 mm non-cograsp safety margin (includes carried cube surface clearance; > 10.5 mm cograsp margin)
NON_COGRASP_SAFETY_MARGIN_M: float = 0.014
# Conservative AABB bound: 2 * max(CARRIED_CUBE_RADIUS_M) + NON_COGRASP_SAFETY_MARGIN_M
_AABB_PRUNE_THRESHOLD_M: float = 2.0 * CARRIED_CUBE_RADIUS_M + NON_COGRASP_SAFETY_MARGIN_M
_EDGE_SAMPLE_ALPHAS: tuple[float, ...] = (0.0, 0.33, 0.67, 1.0)

# Physics-aware PD-lag pacing & TaskEvaluator 60 Hz dwell budgets (1 control step = 3 physics ticks):
# - _PD_SAFE_ARM_RATE_RAD leaves ~0.010 rad/tick margin below 0.035 rad/tick step-box so gravity PD lag never clips
# - _POSTLIFT_TO_RECEIVER_MIN_STEPS guarantees >= 180 physics ticks (>= 60 steps) post-lift hold (flags['lift'] == True)
# - _HANDOVER_ARRIVAL_SETTLE_STEPS settles Left PD servos so cube_z >= 0.165 m before Right enters contact zone
# - _BILATERAL_DUAL_HOLD_STEPS enforces >= 40 control steps (2.0 s at 20 Hz) clean bilateral dual-support before Left opens
# - _RECEIVER_SOLO_HOLD_AFTER_RELEASE_STEPS guarantees >= 180 physics ticks (>= 60 steps) receiver-only hold after peel
# - _SETTLE_TICKS guarantees >= 180 physics ticks (>= 60 steps) placement hold with both arms at Home (< 3 deg)
_PD_SAFE_TRANSIT_ARM_RATE_RAD: float = 0.0280
_PD_SAFE_TRANSIT_ARM_RATE_TRIMMED_RAD: float = 0.0320
_PD_SAFE_APPROACH_ARM_RATE_RAD: float = 0.0220
_PD_SAFE_CONTACT_ARM_RATE_RAD: float = 0.0160
_PD_SAFE_GRIPPER_RATE_RAD: float = 0.0320
_PD_SAFE_GRIPPER_RATE_TRIMMED_RAD: float = 0.0360
_SETTLE_TICKS: int = 5


def _physics_aware_edge_ticks(
    path: ArmCompositePath,
    *,
    trim_q_via_wait: bool = False,
    trim_safe_handover_only: bool = False,
) -> np.ndarray:
    """Compute PD-lag-safe minimum edge durations (`>= path.min_edge_ticks`)."""
    if trim_q_via_wait and trim_safe_handover_only:
        raise ValueError("Cannot combine trim_q_via_wait=True and trim_safe_handover_only=True")
    nodes = path.nodes
    n = len(nodes)
    paced = np.empty(n - 1, dtype=np.float64)
    # trim_safe_handover_only STRICTLY preserves legacy 0.028 arm / 0.032 jaw caps!
    transit_rate = _PD_SAFE_TRANSIT_ARM_RATE_TRIMMED_RAD if trim_q_via_wait else _PD_SAFE_TRANSIT_ARM_RATE_RAD
    grip_rate = _PD_SAFE_GRIPPER_RATE_TRIMMED_RAD if trim_q_via_wait else _PD_SAFE_GRIPPER_RATE_RAD

    # Under trim_safe_handover_only=True, identify non-contact free-air segments on the Right arm
    # (pre-stage / handover-correction backoff / recenter before final q_pre -> q_grasp contact approach,
    # and empty-gripper lift out of basket after right_basket_release) so they run at the legacy
    # 0.028 transit cap instead of being over-throttled to 0.022 across subdivided interior nodes.
    j_r_pre_free_end: int | None = None
    j_r_bask_rel: int | None = None
    if trim_safe_handover_only and path.arm == "right":
        j_pre_stage = path.event_indices.get("right_pre_stage")
        j_preload = path.event_indices.get("right_grasp_preload_locked")
        j_ho_rec = path.event_indices.get("right_handover_recenter")
        if j_pre_stage is not None and j_preload is not None:
            scan_start = (int(j_ho_rec) + 1) if j_ho_rec is not None else (int(j_pre_stage) + 1)
            for k in range(scan_start, int(j_preload)):
                if nodes[k].skill_name == "right_handover_grasp" and nodes[k].min_dwell_ticks > 0.0:
                    j_r_pre_free_end = k
                    break
        if "right_basket_release" in path.event_indices:
            j_r_bask_rel = int(path.event_indices["right_basket_release"])

    for i in range(n - 1):
        n0, n1 = nodes[i], nodes[i + 1]
        max_abs_dq = float(np.max(np.abs(n1.q_arm - n0.q_arm)))
        abs_dg = abs(float(n1.gripper - n0.gripper))
        s1 = n1.skill_name
        is_safe_free_air_right = (
            trim_safe_handover_only
            and path.arm == "right"
            and (
                (
                    s1 == "right_handover_grasp"
                    and j_r_pre_free_end is not None
                    and i < j_r_pre_free_end
                    and not n0.carrying_cube
                    and not n1.carrying_cube
                )
                or (
                    s1 == "right_place_in_basket"
                    and j_r_bask_rel is not None
                    and i >= j_r_bask_rel
                    and not n0.carrying_cube
                    and not n1.carrying_cube
                )
            )
        )
        if (
            s1.startswith("connect")
            or s1 in ("left_lift_to_handover", "right_retreat_home")
            or (s1 == "right_handover_grasp" and n0.event_tag == "right_pre_stage")
            or (s1 == "right_place_in_basket" and n0.event_tag == "right_basket_release")
            or is_safe_free_air_right
        ):
            arm_rate = transit_rate
        elif s1 in ("right_handover_grasp", "right_place_in_basket"):
            arm_rate = _PD_SAFE_APPROACH_ARM_RATE_RAD
        else:
            arm_rate = _PD_SAFE_CONTACT_ARM_RATE_RAD
        if trim_safe_handover_only and s1 not in ("connect_left_pickup", "left_pickup_cube", "connect_left_unmask"):
            # Avoid per-subchord integer ceil() waste on non-pickup segments; by L_inf convexity,
            # continuous edge durations >= max(dq/arm_rate, dg/grip_rate) guarantee exact <=0.028/0.032
            # per integer control tick while eliminating ~20-25 ticks of artificial rounding slack.
            pd_ticks = max(1.0, max_abs_dq / arm_rate, abs_dg / grip_rate)
            min_edge_bound = max(1.0, max_abs_dq / 0.0348, abs_dg / 0.0398)
            paced[i] = max(min_edge_bound, pd_ticks)
        else:
            pd_ticks = max(
                1.0,
                float(np.ceil(max(max_abs_dq / arm_rate, abs_dg / grip_rate))),
            )
            paced[i] = max(float(path.min_edge_ticks[i]), pd_ticks)
    return paced


def _fk_aabb(fk: ArmFKResult) -> tuple[np.ndarray, np.ndarray]:
    """Compute tight 3D axis-aligned bounding box over moving links, camera, and cube."""
    pts = np.vstack([fk.link_points[1:], fk.T_cam_v2[:3, 3], fk.cube_center])
    return np.min(pts, axis=0), np.max(pts, axis=0)


def _aabb_distance(min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray) -> float:
    """Exact Euclidean distance between two 3D axis-aligned bounding boxes."""
    gap = np.maximum(0.0, np.maximum(min_a - max_b, min_b - max_a))
    return float(np.linalg.norm(gap))


def _resolve_event_idx(path: ArmCompositePath, tag: str) -> int:
    """Resolve an event tag to its node index via `event_indices` or node scan."""
    if tag in path.event_indices:
        return int(path.event_indices[tag])
    for idx, node in enumerate(path.nodes):
        if node.event_tag == tag:
            return idx
    raise ValueError(f"Missing required event_tag {tag!r} in {path.arm} ArmCompositePath")


def _optional_event_idx(path: ArmCompositePath, tag: str) -> int | None:
    """Return event node index if `tag` exists on `path`, else `None`."""
    if tag in path.event_indices:
        return int(path.event_indices[tag])
    for idx, node in enumerate(path.nodes):
        if node.event_tag == tag:
            return idx
    return None


def _interval_roles(
    path: ArmCompositePath,
    arm: Literal["left", "right"],
) -> list[str]:
    """Determine handover_role ('hold', 'cograsp', or 'none') for all 2*N-1 intervals."""
    n_nodes = len(path.nodes)
    n_intervals = 2 * n_nodes - 1
    roles = ["none"] * n_intervals

    if arm == "left":
        i_ho = path.event_indices.get("handover_arrival")
        i_clr = path.event_indices.get("left_retreat_clear")
        for m in range(n_intervals):
            if m % 2 == 0:
                i = m // 2
                in_span = i_ho is not None and i_clr is not None and (i_ho <= i < i_clr)
                if path.nodes[i].handover_role == "hold" or in_span:
                    roles[m] = "hold"
            else:
                i = m // 2
                in_span = i_ho is not None and i_clr is not None and (i_ho <= i < i_clr)
                if path.nodes[i].handover_role == "hold" or in_span:
                    roles[m] = "hold"
    else:
        j_pre = path.event_indices.get("right_pre_stage")
        j_end = path.event_indices.get("right_handover_hold_end")
        for n in range(n_intervals):
            if n % 2 == 0:
                j = n // 2
                in_span = j_pre is not None and j_end is not None and (j_pre < j <= j_end)
                if path.nodes[j].handover_role == "cograsp" or in_span:
                    roles[n] = "cograsp"
            else:
                j = n // 2
                in_span = j_pre is not None and j_end is not None and (j_pre <= j < j_end)
                if path.nodes[j + 1].handover_role == "cograsp" or in_span:
                    roles[n] = "cograsp"
    return roles


def _precompute_interval_samples(
    path: ArmCompositePath,
    arm: Literal["left", "right"],
) -> tuple[
    list[list[tuple[ArmFKResult, float]]],
    list[bool],
    list[str],
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Precompute `(FK, gripper_q)` samples, carrying flags, roles, and interval AABBs for S[0..2N-2]."""
    nodes = path.nodes
    n_nodes = len(nodes)
    node_fks = [forward_kinematics(node.q_arm, arm) for node in nodes]
    node_aabbs = [_fk_aabb(fk) for fk in node_fks]

    roles = _interval_roles(path, arm)
    samples: list[list[tuple[ArmFKResult, float]]] = []
    carrying: list[bool] = []
    aabbs: list[tuple[np.ndarray, np.ndarray]] = []

    for m in range(2 * n_nodes - 1):
        if m % 2 == 0:
            i = m // 2
            samples.append([(node_fks[i], float(nodes[i].gripper))])
            carrying.append(bool(nodes[i].carrying_cube))
            aabbs.append(node_aabbs[i])
        else:
            i = m // 2
            q0, g0 = nodes[i].q_arm, float(nodes[i].gripper)
            q1, g1 = nodes[i + 1].q_arm, float(nodes[i + 1].gripper)
            a1, a2 = _EDGE_SAMPLE_ALPHAS[1], _EDGE_SAMPLE_ALPHAS[2]
            fk_mid1 = forward_kinematics((1.0 - a1) * q0 + a1 * q1, arm)
            fk_mid2 = forward_kinematics((1.0 - a2) * q0 + a2 * q1, arm)
            g_mid1 = (1.0 - a1) * g0 + a1 * g1
            g_mid2 = (1.0 - a2) * g0 + a2 * g1
            samples.append(
                [
                    (node_fks[i], g0),
                    (fk_mid1, g_mid1),
                    (fk_mid2, g_mid2),
                    (node_fks[i + 1], g1),
                ]
            )
            carrying.append(bool(nodes[i].carrying_cube))
            edge_aabbs = [node_aabbs[i], _fk_aabb(fk_mid1), _fk_aabb(fk_mid2), node_aabbs[i + 1]]
            aabbs.append(
                (
                    np.min([b[0] for b in edge_aabbs], axis=0),
                    np.max([b[1] for b in edge_aabbs], axis=0),
                )
            )

    return samples, carrying, roles, aabbs


def _greedy_cover_rectangles(conflict_matrix: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Greedily cover all True cells in `conflict_matrix` with maximal all-True rectangles."""
    m_l, m_r = conflict_matrix.shape
    uncovered = conflict_matrix.copy()
    rectangles: list[tuple[int, int, int, int]] = []

    while np.any(uncovered):
        coords = np.argwhere(uncovered)
        r0, c0 = int(coords[0, 0]), int(coords[0, 1])

        max_c = c0
        while max_c + 1 < m_r and conflict_matrix[r0, max_c + 1]:
            max_c += 1

        best_rect = (r0, r0, c0, max_c)
        best_score = (int(np.sum(uncovered[r0 : r0 + 1, c0 : max_c + 1])), max_c - c0 + 1)

        cur_max_c = max_c
        for r2 in range(r0, m_l):
            if not conflict_matrix[r2, c0]:
                break
            while cur_max_c >= c0 and not np.all(conflict_matrix[r2, c0 : cur_max_c + 1]):
                cur_max_c -= 1
            if cur_max_c < c0:
                break
            uncov_cnt = int(np.sum(uncovered[r0 : r2 + 1, c0 : cur_max_c + 1]))
            area = (r2 - r0 + 1) * (cur_max_c - c0 + 1)
            score = (uncov_cnt, area)
            if score > best_score:
                best_score = score
                best_rect = (r0, r2, c0, cur_max_c)

        m1, m2, n1, n2 = best_rect
        rectangles.append((m1, m2, n1, n2))
        uncovered[m1 : m2 + 1, n1 : n2 + 1] = False

    return rectangles


def compute_conflict_matrix(
    left_path: ArmCompositePath,
    right_path: ArmCompositePath,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Build 3D elementary-interval conflict matrix and greedy covering rectangles.

    Evaluates clearances across `S_L[0..2*N_L-2]` and `S_R[0..2*N_R-2]` (Hold `H_i`
    and Move `E_i` at alphas `[0.0, 0.33, 0.67, 1.0]`). Uses `INTER_ARM_SAFETY_MARGIN_M`
    (10.5 mm) with `cograsp_mode=True` when Left is `'hold'` and Right is `'cograsp'`,
    and `0.014` m (14 mm) with `cograsp_mode=False` otherwise.
    """
    samples_l, carry_l, roles_l, aabbs_l = _precompute_interval_samples(left_path, "left")
    samples_r, carry_r, roles_r, aabbs_r = _precompute_interval_samples(right_path, "right")

    m_l = len(samples_l)
    m_r = len(samples_r)
    conflict_matrix = np.zeros((m_l, m_r), dtype=bool)

    for m in range(m_l):
        min_l, max_l = aabbs_l[m]
        l_carry = carry_l[m]
        l_hold = roles_l[m] == "hold"
        fks_l = samples_l[m]

        for n in range(m_r):
            min_r, max_r = aabbs_r[n]
            if _aabb_distance(min_l, max_l, min_r, max_r) >= _AABB_PRUNE_THRESHOLD_M:
                continue

            cograsp = l_hold and (roles_r[n] == "cograsp")
            threshold = INTER_ARM_SAFETY_MARGIN_M if cograsp else NON_COGRASP_SAFETY_MARGIN_M
            r_carry = carry_r[n]
            fks_r = samples_r[n]

            in_conflict = False
            for fk_l, g_l in fks_l:
                for fk_r, g_r in fks_r:
                    clr = inter_arm_clearance(
                        fk_l,
                        fk_r,
                        left_carrying=l_carry,
                        right_carrying=r_carry,
                        cograsp_mode=cograsp,
                        left_gripper_q=g_l,
                        right_gripper_q=g_r,
                    )
                    if clr < threshold:
                        in_conflict = True
                        break
                if in_conflict:
                    break
            conflict_matrix[m, n] = in_conflict

    rectangles = _greedy_cover_rectangles(conflict_matrix)
    return conflict_matrix, rectangles


def _add_common_timing_constraints(
    left_path: ArmCompositePath,
    right_path: ArmCompositePath,
    num_vars: int,
    big_m: float,
    right_prestage_mode: RightPrestageMode = DEFAULT_RIGHT_PRESTAGE_MODE,
    *,
    trim_q_via_wait: bool = False,
    trim_safe_handover_only: bool = False,
) -> tuple[list[np.ndarray], list[float], list[float], Bounds, dict[str, Any]]:
    """Build variable index offsets, bounds, and physics-aware dwell/edge/makespan/sync constraints."""
    if right_prestage_mode not in RIGHT_PRESTAGE_MODES:
        raise ValueError(
            f"Unsupported right_prestage_mode: {right_prestage_mode!r}; expected one of {RIGHT_PRESTAGE_MODES}"
        )
    n_l = len(left_path.nodes)
    n_r = len(right_path.nodes)

    off_l_arr = 0
    off_l_dep = n_l
    off_r_arr = 2 * n_l
    off_r_dep = 2 * n_l + n_r
    idx_tmake = 2 * (n_l + n_r)

    lb = np.zeros(num_vars, dtype=np.float64)
    ub = np.full(num_vars, big_m, dtype=np.float64)
    ub[off_l_arr] = 0.0
    ub[off_r_arr] = 0.0

    rows: list[np.ndarray] = []
    c_lb: list[float] = []
    c_ub: list[float] = []

    def add_row(coeffs: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(num_vars, dtype=np.float64)
        for col, val in coeffs.items():
            row[col] = val
        rows.append(row)
        c_lb.append(low)
        c_ub.append(high)

    paced_l = _physics_aware_edge_ticks(
        left_path,
        trim_q_via_wait=trim_q_via_wait,
        trim_safe_handover_only=trim_safe_handover_only,
    )
    paced_r = _physics_aware_edge_ticks(
        right_path,
        trim_q_via_wait=trim_q_via_wait,
        trim_safe_handover_only=trim_safe_handover_only,
    )

    # Dwell & PD-lag-safe Move constraints for Left and Right
    for path, paced_edges, arr_off, dep_off in (
        (left_path, paced_l, off_l_arr, off_l_dep),
        (right_path, paced_r, off_r_arr, off_r_dep),
    ):
        n_nodes = len(path.nodes)
        for i, node in enumerate(path.nodes):
            hi = (
                node.min_dwell_ticks + node.max_wait_ticks
                if node.max_wait_ticks is not None
                else np.inf
            )
            add_row({dep_off + i: 1.0, arr_off + i: -1.0}, float(node.min_dwell_ticks), float(hi))

        for i in range(n_nodes - 1):
            e_min = float(paced_edges[i])
            add_row({arr_off + i + 1: 1.0, dep_off + i: -1.0}, e_min, 1.20 * e_min)

    # Makespan bounds
    add_row({idx_tmake: 1.0, off_l_dep + n_l - 1: -1.0}, 0.0, np.inf)
    add_row({idx_tmake: 1.0, off_r_dep + n_r - 1: -1.0}, 0.0, np.inf)

    # Physics-aware Handover synchronization constraints driven by node min_dwell_ticks
    i_grasp = _optional_event_idx(left_path, "left_grasp_locked")
    i_ho = _resolve_event_idx(left_path, "handover_arrival")
    i_rel = _optional_event_idx(left_path, "left_release_done")
    i_clr = _resolve_event_idx(left_path, "left_retreat_clear")
    j_pre = _resolve_event_idx(right_path, "right_pre_stage")
    j_preload = _resolve_event_idx(right_path, "right_grasp_preload_locked")
    j_ho_end = _resolve_event_idx(right_path, "right_handover_hold_end")

    # 0. Optional expert-matched coordination: keep Right strictly parked at Home until Left
    #    completes cube grasp closure and starts breakaway lift (`dep[i_grasp]`).
    if right_prestage_mode == "after_left_pickup" and i_grasp is not None:
        add_row({off_r_dep + 0: 1.0, off_l_dep + i_grasp: -1.0}, 1.0, np.inf)

    # 1. Post-lift hold (>= 180 physics ticks = >= 60 control steps after cube_z >= 0.06 m)
    #    plus stationary PD-settle at handover arrival before Right enters contact zone
    if i_grasp is not None and i_grasp + 1 < i_ho:
        pickup_skill = left_path.nodes[i_grasp].skill_name
        pickup_post_indices = [
            k for k in range(i_grasp + 1, i_ho) if left_path.nodes[k].skill_name == pickup_skill
        ]
        i_postlift = pickup_post_indices[-1] if pickup_post_indices else (i_grasp + 1)
        postlift_dwell_cfg = sum(
            float(left_path.nodes[k].min_dwell_ticks) for k in range(i_grasp + 1, i_ho)
        )
        if postlift_dwell_cfg >= 5.0:
            add_row(
                {off_r_dep + j_pre: 1.0, off_l_arr + i_postlift: -1.0},
                max(62.0, postlift_dwell_cfg),
                np.inf,
            )
        elif postlift_dwell_cfg > 0.0:
            add_row({off_r_dep + j_pre: 1.0, off_l_dep + i_grasp: -1.0}, postlift_dwell_cfg, np.inf)
    ho_settle = max(2.0, float(left_path.nodes[i_ho].min_dwell_ticks))
    j_ho_miss = _optional_event_idx(right_path, "right_handover_miss")
    if trim_safe_handover_only and j_ho_miss is not None:
        # On cat3/cat4 handover-correction episodes, let Right glide through free-air
        # q_via -> q_miss (still 3D conflict-matrix checked!) so it arrives at off-center
        # q_miss exactly after Left settles at handover instead of idling at q_via.
        add_row({off_r_arr + j_ho_miss: 1.0, off_l_arr + i_ho: -1.0}, ho_settle, np.inf)
    else:
        add_row({off_r_dep + j_pre: 1.0, off_l_arr + i_ho: -1.0}, ho_settle, np.inf)

    # 2. Bilateral dual-support hold (>= 40 steps on adapted skills) before Left jaw begins opening
    dual_hold = max(1.0, float(right_path.nodes[j_preload].min_dwell_ticks))
    add_row({off_l_dep + i_ho: 1.0, off_r_arr + j_preload: -1.0}, dual_hold, np.inf)

    # 3. Receiver-only handover hold after Left jaw release + downward peel, while Left retreats concurrently
    solo_hold = float(right_path.nodes[j_ho_end].min_dwell_ticks)
    if i_rel is not None and solo_hold > 2.0:
        add_row({off_r_dep + j_ho_end: 1.0, off_l_arr + i_rel: -1.0}, solo_hold, np.inf)
    add_row({off_r_dep + j_ho_end: 1.0, off_l_arr + i_clr: -1.0}, 0.0, np.inf)

    meta: dict[str, Any] = {
        "n_l": n_l,
        "n_r": n_r,
        "off_l_arr": off_l_arr,
        "off_l_dep": off_l_dep,
        "off_r_arr": off_r_arr,
        "off_r_dep": off_r_dep,
        "idx_tmake": idx_tmake,
        "i_ho": i_ho,
        "i_clr": i_clr,
        "j_pre": j_pre,
        "j_preload": j_preload,
        "j_ho_end": j_ho_end,
        "paced_l": paced_l,
        "paced_r": paced_r,
    }
    return rows, c_lb, c_ub, Bounds(lb, ub), meta


def _makespan_objective_vector(
    left_path: ArmCompositePath,
    right_path: ArmCompositePath,
    meta: dict[str, Any],
    num_vars: int,
) -> np.ndarray:
    """Construct the linear cost vector for the makespan-minimization objective."""
    del left_path, right_path
    n_l = int(meta["n_l"])
    n_r = int(meta["n_r"])
    c = np.zeros(num_vars, dtype=np.float64)
    c[meta["idx_tmake"]] = 1.0
    c[meta["off_l_arr"] + n_l - 1] += 1e-3
    c[meta["off_r_arr"] + n_r - 1] += 1e-3
    c[meta["off_r_dep"] + 0] += 1e-5

    for i in range(n_l - 1):
        c[meta["off_l_arr"] + i + 1] += 1e-4
        c[meta["off_l_dep"] + i] -= 1e-4
    for j in range(n_r - 1):
        c[meta["off_r_arr"] + j + 1] += 1e-4
        c[meta["off_r_dep"] + j] -= 1e-4
    return c


def _clean_timing_solution(
    x: np.ndarray,
    left_path: ArmCompositePath,
    right_path: ArmCompositePath,
    meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract and cleanly clamp `(t_l_arr, t_l_dep, t_r_arr, t_r_dep, T_make)`."""
    n_l = int(meta["n_l"])
    n_r = int(meta["n_r"])
    paced_l = np.asarray(meta["paced_l"], dtype=np.float64)
    paced_r = np.asarray(meta["paced_r"], dtype=np.float64)

    def _clean_arm(
        path: ArmCompositePath,
        paced_edges: np.ndarray,
        arr_raw: np.ndarray,
        dep_raw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        arr = np.maximum(0.0, arr_raw.copy())
        dep = np.maximum(0.0, dep_raw.copy())
        arr[0] = 0.0
        for i, node in enumerate(path.nodes):
            if i > 0:
                min_arr = dep[i - 1] + float(paced_edges[i - 1])
                if arr[i] < min_arr:
                    arr[i] = min_arr
            min_dep = arr[i] + float(node.min_dwell_ticks)
            if dep[i] < min_dep:
                dep[i] = min_dep
        return arr, dep

    t_l_arr, t_l_dep = _clean_arm(
        left_path,
        paced_l,
        x[meta["off_l_arr"] : meta["off_l_arr"] + n_l],
        x[meta["off_l_dep"] : meta["off_l_dep"] + n_l],
    )
    t_r_arr, t_r_dep = _clean_arm(
        right_path,
        paced_r,
        x[meta["off_r_arr"] : meta["off_r_arr"] + n_r],
        x[meta["off_r_dep"] : meta["off_r_dep"] + n_r],
    )
    t_make = float(max(x[meta["idx_tmake"]], t_l_dep[-1], t_r_dep[-1]))
    return t_l_arr, t_l_dep, t_r_arr, t_r_dep, t_make


def solve_sequential_baseline(
    left_path: ArmCompositePath,
    right_path: ArmCompositePath,
    big_m: float = 3600.0,
    *,
    trim_q_via_wait: bool = False,
    trim_safe_handover_only: bool = False,
) -> dict[str, Any]:
    """Solve the sequential non-overlapping turn-taking dual-arm baseline schedule via HiGHS LP."""
    n_l = len(left_path.nodes)
    n_r = len(right_path.nodes)
    num_vars = 2 * (n_l + n_r) + 1

    rows, c_lb, c_ub, bounds, meta = _add_common_timing_constraints(
        left_path,
        right_path,
        num_vars=num_vars,
        big_m=big_m,
        trim_q_via_wait=trim_q_via_wait,
        trim_safe_handover_only=trim_safe_handover_only,
    )

    def add_seq_row(coeffs: dict[int, float], low: float) -> None:
        row = np.zeros(num_vars, dtype=np.float64)
        for col, val in coeffs.items():
            row[col] = val
        rows.append(row)
        c_lb.append(low)
        c_ub.append(np.inf)

    # Sequential non-overlap:
    # 1) Right stays at Home until Left completes sequential jaw-open + pickup + lift + handover arrival
    solo_dwell = float(right_path.nodes[meta["j_ho_end"]].min_dwell_ticks)
    seq_preopen = 38.0 if solo_dwell >= 30.0 else 0.0
    seq_solo_after_left_home = max(0.0, solo_dwell - 2.0)
    add_seq_row({meta["off_r_dep"] + 0: 1.0, meta["off_l_arr"] + meta["i_ho"]: -1.0}, seq_preopen)
    # 2) Left returns all the way to Left Home before Right completes its solo handover verification hold
    add_seq_row({meta["off_r_dep"] + meta["j_ho_end"]: 1.0, meta["off_l_arr"] + n_l - 1: -1.0}, seq_solo_after_left_home)

    c = _makespan_objective_vector(left_path, right_path, meta, num_vars)
    A = np.vstack(rows)
    constraints = LinearConstraint(A, np.asarray(c_lb, dtype=np.float64), np.asarray(c_ub, dtype=np.float64))

    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=np.zeros(num_vars, dtype=int),
        bounds=bounds,
        constraints=constraints,
        options={"presolve": True},
    )
    solve_ms = (time.perf_counter() - t0) * 1000.0

    if not res.success:
        raise RuntimeError(f"Sequential baseline LP failed: {res.message} (status={res.status})")

    t_l_arr, t_l_dep, t_r_arr, t_r_dep, t_make = _clean_timing_solution(res.x, left_path, right_path, meta)
    scheduled_ticks = int(np.ceil(t_make - 1e-6)) + 1 + _SETTLE_TICKS

    return {
        "scheduled_ticks": scheduled_ticks,
        "t_left_arr": t_l_arr,
        "t_left_dep": t_l_dep,
        "t_right_arr": t_r_arr,
        "t_right_dep": t_r_dep,
        "solve_time_ms": float(solve_ms),
    }


def _resample_arm_trajectory(
    path: ArmCompositePath,
    t_arr: np.ndarray,
    t_dep: np.ndarray,
    num_ticks: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Resample piecewise-linear (q_arm, gripper) trajectory and skill trace at integer ticks."""
    n_nodes = len(path.nodes)
    q_traj = np.empty((num_ticks, 5), dtype=np.float64)
    g_traj = np.empty(num_ticks, dtype=np.float64)
    skill_trace: list[str] = []

    q_nodes = np.vstack([node.q_arm for node in path.nodes])
    g_nodes = np.array([node.gripper for node in path.nodes], dtype=np.float64)
    names = [node.skill_name for node in path.nodes]

    seg_idx = 0
    for k in range(num_ticks):
        t = float(k)
        while seg_idx < n_nodes - 1 and t > t_arr[seg_idx + 1] + 1e-9:
            seg_idx += 1

        if t <= t_dep[seg_idx] + 1e-9 or seg_idx == n_nodes - 1:
            q_traj[k] = q_nodes[seg_idx]
            g_traj[k] = g_nodes[seg_idx]
            skill_trace.append(names[seg_idx])
        else:
            dt = max(1e-9, t_arr[seg_idx + 1] - t_dep[seg_idx])
            alpha = float(np.clip((t - t_dep[seg_idx]) / dt, 0.0, 1.0))
            q_traj[k] = (1.0 - alpha) * q_nodes[seg_idx] + alpha * q_nodes[seg_idx + 1]
            g_traj[k] = (1.0 - alpha) * g_nodes[seg_idx] + alpha * g_nodes[seg_idx + 1]
            if names[seg_idx] == names[seg_idx + 1]:
                skill_trace.append(names[seg_idx])
            elif names[seg_idx + 1].startswith("connect"):
                skill_trace.append(names[seg_idx + 1])
            else:
                skill_trace.append(names[seg_idx + 1])

    return q_traj, g_traj, skill_trace


def _build_objective_vector(
    objective: Literal["makespan", "minimum_wait", "early_retreat"],
    left_path: ArmCompositePath,
    right_path: ArmCompositePath,
    meta: dict[str, Any],
    num_vars: int,
) -> np.ndarray:
    """Build the MILP objective vector for `'makespan'`, `'minimum_wait'`, or `'early_retreat'`."""
    if objective == "makespan":
        return _makespan_objective_vector(left_path, right_path, meta, num_vars)

    n_l = int(meta["n_l"])
    n_r = int(meta["n_r"])
    c = np.zeros(num_vars, dtype=np.float64)
    c[meta["idx_tmake"]] = 1.0

    if objective == "minimum_wait":
        for i in range(1, n_l - 1):
            c[meta["off_l_dep"] + i] += 0.25
            c[meta["off_l_arr"] + i] -= 0.25
        for j in range(1, n_r - 1):
            c[meta["off_r_dep"] + j] += 0.25
            c[meta["off_r_arr"] + j] -= 0.25
        for i in range(n_l - 1):
            c[meta["off_l_arr"] + i + 1] += 1e-3
            c[meta["off_l_dep"] + i] -= 1e-3
        for j in range(n_r - 1):
            c[meta["off_r_arr"] + j + 1] += 1e-3
            c[meta["off_r_dep"] + j] -= 1e-3
        return c

    if objective == "early_retreat":
        c[meta["off_l_arr"] + n_l - 1] += 0.35
        c[meta["off_l_arr"] + meta["i_clr"]] += 0.20
        c[meta["off_r_arr"] + meta["j_pre"]] += 0.10
        for i in range(n_l):
            c[meta["off_l_arr"] + i] += 1e-3
        for j in range(n_r):
            c[meta["off_r_arr"] + j] += 1e-3
        return c

    raise ValueError(f"Unsupported objective: {objective!r}")


def _build_sync_events(
    left_path: ArmCompositePath,
    right_path: ArmCompositePath,
    t_l_arr: np.ndarray,
    t_l_dep: np.ndarray,
    t_r_arr: np.ndarray,
    t_r_dep: np.ndarray,
    num_ticks: int,
) -> dict[str, int]:
    """Convert continuous MILP event arrival/departure times to integer tick indices."""
    sync_events: dict[str, int] = {}
    for tag, idx in left_path.event_indices.items():
        if tag == "handover_arrival":
            tick = int(np.floor(t_l_arr[idx] + 1e-6))
        elif tag == "left_retreat_clear":
            tick = int(np.ceil(t_l_arr[idx] - 1e-6))
        else:
            tick = int(np.round(t_l_arr[idx]))
        sync_events[tag] = int(np.clip(tick, 0, num_ticks - 1))

    if "left_grasp_locked" in left_path.event_indices:
        i_grasp = int(left_path.event_indices["left_grasp_locked"])
        sync_events["left_lift_start"] = int(np.clip(int(np.floor(t_l_dep[i_grasp] + 1e-6)) + 1, 0, num_ticks - 1))

    for tag, idx in right_path.event_indices.items():
        if tag == "right_handover_hold_end":
            tick = int(np.ceil(t_r_dep[idx] - 1e-6))
        else:
            tick = int(np.round(t_r_arr[idx]))
        sync_events[tag] = int(np.clip(tick, 0, num_ticks - 1))

    sync_events["right_motion_start"] = int(np.clip(int(np.floor(t_r_dep[0] + 1e-6)) + 1, 0, num_ticks - 1))
    return sync_events


def schedule_bimanual_arms(
    left_path: ArmCompositePath,
    right_path: ArmCompositePath,
    scene: SceneConfig,
    objective: Literal["makespan", "minimum_wait", "early_retreat"] = "makespan",
    big_m: float = 3600.0,
    max_steps: int = DEFAULT_MAX_STEPS,
    right_prestage_mode: RightPrestageMode = DEFAULT_RIGHT_PRESTAGE_MODE,
    *,
    trim_q_via_wait: bool = False,
    trim_safe_handover_only: bool = False,
) -> ScheduledDemonstration:
    """Solve the ScheduleGen HiGHS MILP and resample a verified 20 Hz 12-DoF demo."""
    if trim_q_via_wait and trim_safe_handover_only:
        raise ValueError("Cannot combine trim_q_via_wait=True and trim_safe_handover_only=True")
    if objective not in ("makespan", "minimum_wait", "early_retreat"):
        raise ValueError(f"Unsupported objective: {objective!r}")
    if right_prestage_mode not in RIGHT_PRESTAGE_MODES:
        raise ValueError(
            f"Unsupported right_prestage_mode: {right_prestage_mode!r}; expected one of {RIGHT_PRESTAGE_MODES}"
        )

    conflict_matrix, rectangles = compute_conflict_matrix(left_path, right_path)
    seq_baseline = solve_sequential_baseline(
        left_path,
        right_path,
        trim_q_via_wait=trim_q_via_wait,
        trim_safe_handover_only=trim_safe_handover_only,
    )

    n_l = len(left_path.nodes)
    n_r = len(right_path.nodes)
    num_rect = len(rectangles)
    num_cont = 2 * (n_l + n_r) + 1
    num_vars = num_cont + num_rect

    rows, c_lb, c_ub, bounds, meta = _add_common_timing_constraints(
        left_path,
        right_path,
        num_vars=num_vars,
        big_m=big_m,
        right_prestage_mode=right_prestage_mode,
        trim_q_via_wait=trim_q_via_wait,
        trim_safe_handover_only=trim_safe_handover_only,
    )

    bounds.lb[num_cont:] = 0.0
    bounds.ub[num_cont:] = 1.0
    integrality = np.zeros(num_vars, dtype=int)
    integrality[num_cont:] = 1

    def add_disj_row(coeffs: dict[int, float], high: float) -> None:
        row = np.zeros(num_vars, dtype=np.float64)
        for col, val in coeffs.items():
            row[col] = val
        rows.append(row)
        c_lb.append(-np.inf)
        c_ub.append(high)

    for r_idx, (m1, m2, n1, n2) in enumerate(rectangles):
        y_col = num_cont + r_idx
        l_start_col = meta["off_l_arr"] + (m1 // 2) if m1 % 2 == 0 else meta["off_l_dep"] + (m1 // 2)
        l_end_col = meta["off_l_dep"] + (m2 // 2) if m2 % 2 == 0 else meta["off_l_arr"] + ((m2 + 1) // 2)
        r_start_col = meta["off_r_arr"] + (n1 // 2) if n1 % 2 == 0 else meta["off_r_dep"] + (n1 // 2)
        r_end_col = meta["off_r_dep"] + (n2 // 2) if n2 % 2 == 0 else meta["off_r_arr"] + ((n2 + 1) // 2)

        # y_r = 1 -> tL_end(m2) <= tR_start(n1)
        add_disj_row({l_end_col: 1.0, r_start_col: -1.0, y_col: big_m}, big_m)
        # y_r = 0 -> tR_end(n2) <= tL_start(m1)
        add_disj_row({r_end_col: 1.0, l_start_col: -1.0, y_col: -big_m}, 0.0)

    c = _build_objective_vector(objective, left_path, right_path, meta, num_vars)
    A = np.vstack(rows)
    constraints = LinearConstraint(A, np.asarray(c_lb, dtype=np.float64), np.asarray(c_ub, dtype=np.float64))

    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"presolve": True, "time_limit": 5.0},
    )
    solve_ms = (time.perf_counter() - t0) * 1000.0

    if not res.success:
        raise RuntimeError(f"ScheduleGen MILP failed ({objective}): {res.message} (status={res.status})")

    t_l_arr, t_l_dep, t_r_arr, t_r_dep, t_make = _clean_timing_solution(res.x, left_path, right_path, meta)
    num_ticks = int(np.ceil(t_make - 1e-6)) + 1 + _SETTLE_TICKS
    if max_steps > 0 and num_ticks > int(max_steps):
        raise RuntimeError(
            f"Scheduled trajectory length {num_ticks} exceeds max_steps={int(max_steps)}"
        )

    q_l, g_l, left_trace = _resample_arm_trajectory(left_path, t_l_arr, t_l_dep, num_ticks)
    q_r, g_r, right_trace = _resample_arm_trajectory(right_path, t_r_arr, t_r_dep, num_ticks)

    joint_targets_12d = np.column_stack([q_l, g_l[:, None], q_r, g_r[:, None]])

    observation_state_12d = np.empty_like(joint_targets_12d)
    observation_state_12d[0] = joint_targets_12d[0]
    if num_ticks > 1:
        observation_state_12d[1:] = joint_targets_12d[:-1]

    delta_12d = joint_targets_12d - observation_state_12d
    action_delta_norm_12d = np.clip(delta_12d / PER_STEP_DELTA_12D_RAD[None, :], -1.0, 1.0)

    arm_cols = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
    grip_cols = [5, 11]
    max_arm_delta = float(np.max(np.abs(delta_12d[:, arm_cols]))) if num_ticks > 1 else 0.0
    max_grip_delta = float(np.max(np.abs(delta_12d[:, grip_cols]))) if num_ticks > 1 else 0.0

    timestamps_s = np.arange(num_ticks, dtype=np.float64) * DT_S
    sync_events = _build_sync_events(left_path, right_path, t_l_arr, t_l_dep, t_r_arr, t_r_dep, num_ticks)

    clearances = evaluate_trajectory_clearances(
        joint_targets_12d,
        sync_events,
        handover_cube_T=scene.T_world_handover_cube(),
        table_cube_T=scene.T_world_cube(),
        distractors=scene.distractors,
    )

    if num_ticks > 1:
        l_moving = np.max(np.abs(delta_12d[:, :6]), axis=1) > 1e-6
        r_moving = np.max(np.abs(delta_12d[:, 6:12]), axis=1) > 1e-6
        both_moving = int(np.sum(l_moving & r_moving))
        any_moving = int(np.sum(l_moving | r_moving))
        l_active = np.linalg.norm(joint_targets_12d[:, :5], axis=1) > 1e-3
        r_active = np.linalg.norm(joint_targets_12d[:, 6:11], axis=1) > 1e-3
        both_off_home = int(np.sum(l_active & r_active))
    else:
        both_moving = 0
        any_moving = 0
        both_off_home = 0

    # Coordination timing & category correction geometry telemetry
    left_lift_start_step = int(sync_events.get("left_lift_start", 0))
    if "left_grasp_locked" in left_path.event_indices:
        i_grasp_ev = int(left_path.event_indices["left_grasp_locked"])
        t_scan0 = max(1, int(np.floor(t_l_dep[i_grasp_ev] + 1e-6)))
        for tk in range(t_scan0, num_ticks):
            if float(np.max(np.abs(q_l[tk] - q_l[tk - 1]))) > 1e-4:
                left_lift_start_step = tk
                break
    right_motion_start_step = int(sync_events.get("right_motion_start", 0))
    for tk in range(1, num_ticks):
        if float(np.max(np.abs(joint_targets_12d[tk, 6:12] - joint_targets_12d[0, 6:12]))) > 1e-4:
            right_motion_start_step = tk
            break

    pickup_offset_xy_mm = 0.0
    pickup_retract_mm = 0.0
    if "left_pickup_miss" in sync_events and "left_pickup_retract" in sync_events:
        fk_pm = forward_kinematics(q_l[sync_events["left_pickup_miss"]], "left")
        fk_pr = forward_kinematics(q_l[sync_events["left_pickup_retract"]], "left")
        pickup_offset_xy_mm = float(
            np.hypot(fk_pm.T_tcp[0, 3] - scene.cube_xy[0], fk_pm.T_tcp[1, 3] - scene.cube_xy[1]) * 1000.0
        )
        pickup_retract_mm = float((fk_pr.T_tcp[2, 3] - fk_pm.T_tcp[2, 3]) * 1000.0)

    handover_offset_lat_mm = 0.0
    handover_entry_z_mm = 0.0
    handover_backoff_mm = 0.0
    right_twist_deg = 0.0
    if (
        "right_handover_miss" in sync_events
        and "right_handover_backoff" in sync_events
        and "right_grasp_preload_locked" in sync_events
    ):
        q_hm = q_r[sync_events["right_handover_miss"]]
        q_hb = q_r[sync_events["right_handover_backoff"]]
        q_hg = q_r[sync_events["right_grasp_preload_locked"]]
        q_hrc = q_r[sync_events.get("right_handover_recenter", sync_events["right_handover_backoff"])]
        fk_hm = forward_kinematics(q_hm, "right")
        fk_hb = forward_kinematics(q_hb, "right")
        fk_hg = forward_kinematics(q_hg, "right")
        R_hg = fk_hg.T_tcp[:3, :3]
        p_hg = fk_hg.T_tcp[:3, 3]
        rel_mm = (R_hg.T @ (fk_hm.T_tcp[:3, 3] - p_hg)) * 1000.0
        handover_offset_lat_mm = float(np.hypot(rel_mm[0], rel_mm[1]))
        handover_entry_z_mm = float(rel_mm[2])
        handover_backoff_mm = float(np.dot(fk_hm.T_tcp[:3, 3] - fk_hb.T_tcp[:3, 3], R_hg[:, 2]) * 1000.0)
        right_twist_deg = float(
            np.rad2deg(max(abs(q_hm[4] - q_hg[4]), abs(q_hb[4] - q_hg[4]), abs(q_hrc[4] - q_hg[4])))
        )

    seq_ticks = int(seq_baseline["scheduled_ticks"])
    reduction_pct = 100.0 * (seq_ticks - num_ticks) / max(1, seq_ticks)

    metrics = EpisodeMetrics(
        scheduled_ticks=num_ticks,
        sequential_baseline_ticks=seq_ticks,
        makespan_reduction_pct=round(float(reduction_pct), 3),
        concurrency_ratio_pct=round(100.0 * both_off_home / max(1, num_ticks), 3),
        active_concurrency_ratio_pct=round(100.0 * both_moving / max(1, any_moving), 3),
        min_inter_arm_clearance_mm=float(clearances["min_inter_arm_clearance_mm"]),
        min_camera_cube_clearance_mm=float(clearances["min_camera_cube_clearance_mm"]),
        min_gripper_table_clearance_mm=float(clearances["min_gripper_table_clearance_mm"]),
        min_camera_table_clearance_mm=float(clearances["min_camera_table_clearance_mm"]),
        max_arm_step_delta_rad=round(max_arm_delta, 6),
        max_gripper_step_delta_rad=round(max_grip_delta, 6),
        milp_solve_time_ms=round(float(solve_ms), 3),
        milp_num_binary_vars=num_rect,
        milp_num_conflict_zones=num_rect,
        objective=str(objective),
        zero_conflict_violations=bool(
            clearances["conflict_violations"] == 0 and clearances["distractor_violations"] == 0
        ),
        min_distractor_clearance_mm=float(clearances["min_distractor_clearance_mm"]),
        min_carried_cube_distractor_clearance_mm=float(
            clearances["min_carried_cube_distractor_clearance_mm"]
        ),
        max_abs_left_wrist_roll_rad=round(float(np.max(np.abs(joint_targets_12d[:, 4]))), 4),
        demo_category=str(scene.demo_category),
        right_prestage_mode=str(right_prestage_mode),
        left_lift_start_step=int(left_lift_start_step),
        right_motion_start_step=int(right_motion_start_step),
        pickup_offset_xy_mm=round(pickup_offset_xy_mm, 3),
        pickup_retract_mm=round(pickup_retract_mm, 3),
        handover_offset_lat_mm=round(handover_offset_lat_mm, 3),
        handover_entry_z_mm=round(handover_entry_z_mm, 3),
        handover_backoff_mm=round(handover_backoff_mm, 3),
        right_twist_deg=round(right_twist_deg, 3),
    )

    return ScheduledDemonstration(
        scene=scene,
        objective=str(objective),
        joint_targets_12d=joint_targets_12d,
        observation_state_12d=observation_state_12d,
        action_delta_norm_12d=action_delta_norm_12d,
        timestamps_s=timestamps_s,
        left_skill_trace=left_trace,
        right_skill_trace=right_trace,
        sync_events=sync_events,
        t_left_arr=t_l_arr,
        t_left_dep=t_l_dep,
        t_right_arr=t_r_arr,
        t_right_dep=t_r_dep,
        conflict_matrix=conflict_matrix,
        metrics=metrics,
        phase_boundaries=compute_phase_boundaries(sync_events, num_ticks),
    )
