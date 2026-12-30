"""SO-101 m6_v2 seed trajectory loading, skill segmentation, 90-deg yaw folding, and SE(3) scene adaptation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from bimanual_so101.schedulegen.arm_layouts import DEFAULT_ARM_LAYOUT_PRESET
from bimanual_so101.schedulegen.home_poses import (
    DEFAULT_HOME_POSE_PRESET,
    HOME_POSE_PRESET_ZERO,
    home_pose_q5,
    home_pose_return_jaw_rad,
    home_pose_unfold_via_q5,
    validate_home_pose_preset,
)
from bimanual_so101.schedulegen.contracts import (
    CAMERA_CUBE_MIN_CLEARANCE_M,
    CUBE_HALF_EXTENT_M,
    DEFAULT_SEED_PARQUET,
    DEMO_CATEGORIES,
    DISTRACTOR_CARRIED_CUBE_MARGIN_M,
    DISTRACTOR_SAFETY_MARGIN_M,
    GRIPPER_HOME_CLOSED_RAD,
    GRIPPER_OPEN_RAD,
    GRIPPER_TABLE_MIN_Z_M,
    INTER_ARM_SAFETY_MARGIN_M,
    JOINT_LIMITS_12D_RAD,
    LEFT_BASE_XYZ,
    LEFT_GRASP_CLOSED_RAD,
    NOMINAL_HANDOVER_POS,
    NOMINAL_HANDOVER_YAW,
    RIGHT_GRASP_TIGHT_RAD,
    RIGHT_PRELOAD_LOCK_RAD,
    SINGLE_ARM_SOFT_MAX_RAD,
    SINGLE_ARM_SOFT_MIN_RAD,
    WRIST_CAMERA_TABLE_MIN_Z_M,
    AdaptedSkill,
    SceneConfig,
    TypedSkillTemplate,
    make_se3_z,
)
from bimanual_so101.schedulegen.kinematics import (
    arm_to_distractors_clearance,
    camera_table_clearance,
    camera_to_cube_clearance,
    carried_cube_to_distractors_clearance,
    fixed_finger_cube_top_margin_m,
    forward_kinematics,
    get_active_arm_layout,
    get_arm_base_tf,
    gripper_table_clearance,
    inter_arm_clearance,
    solve_ik_5dof,
    use_arm_layout,
)

# Canonical m6_v2 Episode-0-anchored keyframes for standalone synthetic seed synthesis
_Q_HOME = np.zeros(5, dtype=np.float64)
_Q_L_PREGRASP = np.array([-0.338599, 0.432979, -0.405541, 1.456016, -1.909636], dtype=np.float64)
_Q_L_GRASP = np.array([-0.338599, 0.473423, -0.203263, 1.213294, -1.909636], dtype=np.float64)
_Q_L_LIFT = np.array([-0.340327, 0.176904, -0.156203, 1.288302, -1.947219], dtype=np.float64)
_Q_L_MID_HO = np.array([0.484763, -0.068008, 0.423030, 0.279637, -1.779579], dtype=np.float64)
_Q_L_HO_HOLD = np.array([1.494679, -0.379498, 1.132607, -0.976717, -1.583587], dtype=np.float64)
_Q_L_RETREAT = np.array([1.449418, -0.604438, 1.349180, -0.968361, -1.581320], dtype=np.float64)

_Q_R_PRESTAGE = np.array([-1.516679, -1.639404, 1.308196, 0.505222, 0.033967], dtype=np.float64)
_Q_R_PREPINCH = np.array([-1.541372, -1.092250, 1.292447, -0.085238, 0.033622], dtype=np.float64)
_Q_R_GRASP = np.array([-1.541862, -1.094202, 1.263390, -0.054229, 0.033595], dtype=np.float64)
_Q_R_PREBASKET = np.array([0.179601, -0.046431, -0.332188, 1.345938, -1.358847], dtype=np.float64)
_Q_R_BASKET_DROP = np.array([0.382304, 0.325497, -0.582028, 1.565856, -1.570796], dtype=np.float64)
_Q_R_POSTDROP = np.array([0.382331, -0.124529, -0.382041, 1.565858, -1.570795], dtype=np.float64)
_Q_R_MID_RETRACT = np.array([0.238608, -0.074077, -0.240941, 0.977398, -0.980332], dtype=np.float64)

# Verified v2_clearance-safe minimal-left.wrist_roll handover poses (H1 seated configuration):
# - Left wrist_roll = -0.0245 rad (-1.4 deg), camL = 27.9 mm, camR = 24.3 mm, inter_arm = 16.1 mm
# - Right wrist_roll = -1.5462 rad (pre-aligned with basket drop -1.5708 rad, 0.10 mm 3D cube alignment)
# - Left 2-stage downward peel (_Q_H1_L_DOWN) unloads bottom fixed finger cleanly before backoff (_Q_H1_L_BACK)
_Q_H1_L_MID = np.array([0.6200, -0.4500, 0.5500, 0.2500, -0.1400], dtype=np.float64)
_Q_H1_L_HO = np.array([1.5427, -0.5891, 1.0383, -0.4085, -0.0245], dtype=np.float64)
_Q_H1_L_DOWN = np.array([1.5427, -0.6330, 1.1793, -0.5057, -0.0245], dtype=np.float64)
_Q_H1_L_BACK = np.array([1.5427, -1.2885, 1.4231, -0.0939, -0.0245], dtype=np.float64)

_Q_H1_R_VIA = np.array([-1.6178, -1.7103, 1.1295, 0.8051, -1.5455], dtype=np.float64)
_Q_H1_R_PRE = np.array([-1.6215, -1.6253, 1.4295, 0.1551, -1.5450], dtype=np.float64)
_Q_H1_R_GRASP = np.array([-1.5955, -1.0701, 1.2881, -0.2587, -1.5456], dtype=np.float64)

# Physics-aware contact dwells (20 Hz control steps; 1 step = 3 PhysX substeps at 60 Hz):
# - Overhead approach + Pregrasp & Grasp_Open settle dwells eliminate PD tracking lag before jaw closure
# - Post-lift hold + carry-to-HO gives ~98 steps (~294 ticks >= 180 ticks) with cube_z >= 0.06 m -> flags['lift'] = True
# - >= 42 bilateral dual-support steps (2.10 s >= 40 steps = 2.0 s at 20 Hz) before Left jaw opens
# - >= 67 receiver hold steps after Left release (~61 solo steps = 183 >= 180 ticks) -> flags['handover'] = True
# - >= 57 home dwell steps (+ 5 settle ticks = 62 steps = 186 >= 180 ticks) -> flags['placement'] = True
_LEFT_PREGRASP_SETTLE_STEPS: float = 6.0
_LEFT_GRASP_OPEN_SETTLE_STEPS: float = 6.0
_LEFT_GRASP_LOCK_DWELL_STEPS: float = 10.0
_LEFT_POSTLIFT_HOLD_STEPS: float = 12.0
_LEFT_HO_ARRIVAL_SETTLE_STEPS: float = 6.0
_RIGHT_PREAPPROACH_SETTLE_STEPS: float = 5.0
_RIGHT_GRASP_OPEN_SETTLE_STEPS: float = 5.0
_RIGHT_BILATERAL_DUAL_HOLD_STEPS: float = 42.0
_RIGHT_RECEIVER_SOLO_HOLD_STEPS: float = 68.0
_RIGHT_PREBASKET_SETTLE_STEPS: float = 4.0
_RIGHT_BASKET_PREOPEN_SETTLE_STEPS: float = 3.0
_RIGHT_BASKET_RELEASE_DWELL_STEPS: float = 4.0
_RIGHT_HOME_PLACEMENT_HOLD_STEPS: float = 62.0


def fold_cube_yaw_symmetry(yaw_rad: float) -> float:
    """Fold cube yaw modulo 90 deg (`pi/2`) into `[-pi/4, +pi/4]` (`[-45 deg, +45 deg]`)."""
    half_pi = 0.5 * np.pi
    quarter_pi = 0.25 * np.pi
    folded = ((float(yaw_rad) + quarter_pi) % half_pi) - quarter_pi
    return float(folded)


def _interp_arm_6d(
    q0: np.ndarray,
    g0: float,
    q1: np.ndarray,
    g1: float,
    arm_step: float = 0.032,
    grip_step: float = 0.036,
) -> np.ndarray:
    """Linearly interpolate a 6D `(q[5], g)` arm segment within per-tick delta limits."""
    dq = float(np.max(np.abs(q1 - q0)))
    dg = abs(float(g1 - g0))
    n_ticks = max(1, int(np.ceil(max(dq / arm_step, dg / grip_step))))
    alphas = np.linspace(1.0 / n_ticks, 1.0, n_ticks, dtype=np.float64)
    q_seg = q0[None, :] + alphas[:, None] * (q1 - q0)[None, :]
    g_seg = g0 + alphas * (g1 - g0)
    return np.column_stack([q_seg, g_seg])


def _append_arm_phase(
    frames: list[np.ndarray],
    q_target: np.ndarray,
    g_target: float,
    hold_ticks: int = 0,
) -> None:
    """Append an interpolated move to `(q_target, g_target)` plus optional stationary dwell."""
    cur = frames[-1]
    seg = _interp_arm_6d(cur[:5], float(cur[5]), q_target, g_target)
    frames.extend(seg)
    if hold_ticks > 0:
        last = frames[-1].copy()
        frames.extend([last.copy() for _ in range(hold_ticks)])


def build_canonical_synthetic_seeds(num_seeds: int = 2) -> list[np.ndarray]:
    """Generate `(T, 12)` synthetic seed trajectories anchored to SO-101 m6_v2 Ep 0/1 waypoints.

    Every trajectory obeys `<= 0.035 rad/tick` arm and `<= 0.040 rad/tick` gripper deltas
    and stays within `JOINT_LIMITS_12D_RAD`, allowing standalone operation without parquet files.
    """
    if num_seeds <= 0:
        return []

    seeds: list[np.ndarray] = []
    for seed_idx in range(num_seeds):
        extra_dwell = 2 if (seed_idx % 2 == 1) else 0
        roll_delta = -0.004 if (seed_idx % 2 == 1) else 0.0

        q_l_ho = _Q_L_HO_HOLD.copy()
        q_l_ret = _Q_L_RETREAT.copy()
        if seed_idx > 0:
            q_l_ho[4] += roll_delta
            q_l_ret[4] += roll_delta

        # Build Left 6D trajectory up to handover arrival (concurrent jaw open during Home->Pregrasp)
        left_frames: list[np.ndarray] = [np.append(_Q_HOME, GRIPPER_HOME_CLOSED_RAD)]
        _append_arm_phase(left_frames, _Q_L_PREGRASP, GRIPPER_OPEN_RAD, hold_ticks=0)
        _append_arm_phase(left_frames, _Q_L_GRASP, GRIPPER_OPEN_RAD, hold_ticks=0)
        _append_arm_phase(left_frames, _Q_L_GRASP, LEFT_GRASP_CLOSED_RAD, hold_ticks=15 + extra_dwell)
        _append_arm_phase(left_frames, _Q_L_LIFT, LEFT_GRASP_CLOSED_RAD, hold_ticks=57)
        # Use equal 65-tick halves across _Q_L_MID_HO so midpoint index (start + arr)//2 matches m6_v2 Ep 0
        seg_ho_1 = _interp_arm_6d(
            left_frames[-1][:5],
            LEFT_GRASP_CLOSED_RAD,
            _Q_L_MID_HO,
            LEFT_GRASP_CLOSED_RAD,
            arm_step=float(np.max(np.abs(_Q_L_MID_HO - _Q_L_LIFT))) / 65.0 + 1e-9,
        )
        seg_ho_2 = _interp_arm_6d(
            _Q_L_MID_HO,
            LEFT_GRASP_CLOSED_RAD,
            q_l_ho,
            LEFT_GRASP_CLOSED_RAD,
            arm_step=float(np.max(np.abs(q_l_ho - _Q_L_MID_HO))) / 65.0 + 1e-9,
        )
        left_frames.extend(seg_ho_1)
        left_frames.extend(seg_ho_2)
        left_frames.extend([left_frames[-1].copy() for _ in range(2)])
        t_l_ho_arr = len(left_frames) - 1

        # Build Right 6D trajectory up to handover grasp & preload
        right_frames: list[np.ndarray] = [np.append(_Q_HOME, GRIPPER_HOME_CLOSED_RAD)]
        wait_ticks = max(2, t_l_ho_arr - 90)
        right_frames.extend([right_frames[0].copy() for _ in range(wait_ticks)])
        _append_arm_phase(right_frames, _Q_R_PRESTAGE, GRIPPER_OPEN_RAD, hold_ticks=2)
        while len(right_frames) < t_l_ho_arr + 4:
            right_frames.append(right_frames[-1].copy())
        _append_arm_phase(right_frames, _Q_R_PREPINCH, GRIPPER_OPEN_RAD, hold_ticks=0)
        _append_arm_phase(right_frames, _Q_R_GRASP, GRIPPER_OPEN_RAD, hold_ticks=0)
        _append_arm_phase(right_frames, _Q_R_GRASP, RIGHT_PRELOAD_LOCK_RAD, hold_ticks=12)

        # Synchronize Left release with Right preload lock
        t_sync_lock = len(right_frames) - 1
        while len(left_frames) <= t_sync_lock:
            left_frames.append(left_frames[-1].copy())
        _append_arm_phase(left_frames, q_l_ho, GRIPPER_OPEN_RAD, hold_ticks=5)
        t_l_rel_done = len(left_frames) - 1

        # Right tightens preload while Left finishes opening & begins retreat
        while len(right_frames) < t_l_rel_done:
            right_frames.append(right_frames[-1].copy())
        _append_arm_phase(right_frames, _Q_R_GRASP, RIGHT_GRASP_TIGHT_RAD, hold_ticks=42)

        # Left pulls back then returns Home
        _append_arm_phase(left_frames, q_l_ret, GRIPPER_OPEN_RAD, hold_ticks=3)
        _append_arm_phase(left_frames, _Q_HOME, GRIPPER_OPEN_RAD, hold_ticks=10)
        t_l_ret_clear = len(left_frames) - 1

        # Right places cube in basket and retracts Home
        while len(right_frames) < t_l_ret_clear - 40:
            right_frames.append(right_frames[-1].copy())
        _append_arm_phase(right_frames, _Q_R_PREBASKET, RIGHT_GRASP_TIGHT_RAD, hold_ticks=0)
        _append_arm_phase(right_frames, _Q_R_BASKET_DROP, RIGHT_GRASP_TIGHT_RAD, hold_ticks=2)
        _append_arm_phase(right_frames, _Q_R_BASKET_DROP, GRIPPER_OPEN_RAD, hold_ticks=4)
        _append_arm_phase(right_frames, _Q_R_POSTDROP, GRIPPER_OPEN_RAD, hold_ticks=0)
        _append_arm_phase(right_frames, _Q_R_MID_RETRACT, GRIPPER_OPEN_RAD, hold_ticks=0)
        _append_arm_phase(right_frames, _Q_HOME, GRIPPER_OPEN_RAD, hold_ticks=57 + extra_dwell)

        T_total = max(len(left_frames), len(right_frames))
        while len(left_frames) < T_total:
            left_frames.append(left_frames[-1].copy())
        while len(right_frames) < T_total:
            right_frames.append(right_frames[-1].copy())

        traj = np.hstack([np.asarray(left_frames, dtype=np.float64), np.asarray(right_frames, dtype=np.float64)])
        traj = np.clip(traj, JOINT_LIMITS_12D_RAD[:, 0], JOINT_LIMITS_12D_RAD[:, 1])
        seeds.append(traj)

    return seeds


def load_seed_demonstrations(
    seed_parquet: str | Path | None = None,
    max_episodes: int = 2,
) -> list[np.ndarray]:
    """Load up to `max_episodes` `(T, 12)` `action` trajectories from `seed_parquet`.

    Reads `seed_parquet` or `DEFAULT_SEED_PARQUET` (`so101_bimanual_m6_v2`) via
    `pyarrow.parquet` (strictly read-only) when present; falls back cleanly to
    `build_canonical_synthetic_seeds` only if the file does not exist.
    """
    if max_episodes <= 0:
        return []

    raw_seed = seed_parquet if seed_parquet is not None else DEFAULT_SEED_PARQUET
    if not raw_seed:
        return build_canonical_synthetic_seeds(num_seeds=max_episodes)
    path = Path(raw_seed)
    if not path.is_file():
        return build_canonical_synthetic_seeds(max_episodes)

    table = pq.read_table(path, columns=["episode_index", "action"])
    ep_col = table["episode_index"].to_numpy()
    act_col = table["action"].to_numpy()

    if len(ep_col) == 0:
        raise ValueError(f"Seed parquet {path} contains no episodes")

    _, first_indices = np.unique(ep_col, return_index=True)
    ordered_ep_ids = ep_col[np.sort(first_indices)][:max_episodes]

    trajectories: list[np.ndarray] = []
    for ep_id in ordered_ep_ids:
        mask = ep_col == ep_id
        ep_actions = np.stack(act_col[mask]).astype(np.float64, copy=False)
        if ep_actions.ndim != 2 or ep_actions.shape[1] != 12:
            raise ValueError(f"Expected (T, 12) actions for episode {int(ep_id)}, got {ep_actions.shape}")
        trajectories.append(ep_actions)

    return trajectories


def resolve_source_parquet_paths(source_parquets: Sequence[str | Path]) -> list[Path]:
    """Resolve explicit `.parquet` files, LeRobot dataset dirs, or manifest dirs to readable sources."""
    resolved: list[Path] = []
    for raw in source_parquets:
        p = Path(raw).expanduser()
        if p.is_file():
            resolved.append(p)
            continue
        if not p.is_dir():
            continue
        # Check common LeRobot v3 dataset layouts first
        candidates = (
            p / "lerobot_v3_dataset" / "data" / "chunk-000" / "file-000.parquet",
            p / "data" / "chunk-000" / "file-000.parquet",
        )
        found = next((c for c in candidates if c.is_file()), None)
        if found is not None:
            resolved.append(found)
            continue
        pq_files = sorted(
            f for f in p.rglob("*.parquet") if "meta" not in f.parts
        )
        if pq_files:
            resolved.append(pq_files[0])
            continue
        # Support episode manifest dirs (e.g., cluttered_expert_smoke5/episodes)
        ep_dir = p / "episodes" if (p / "episodes").is_dir() else p
        if any(ep_dir.glob("ep_*_manifest.json")):
            resolved.append(ep_dir)
    return resolved


def _load_manifest_dir_trajectories(ep_dir: Path, max_episodes: int = 4) -> list[np.ndarray]:
    """Load accepted `(T, 12)` `q_held_target_12` trajectories from `ep_*_manifest.json` files."""
    trajs: list[np.ndarray] = []
    for mf in sorted(ep_dir.glob("ep_*_manifest.json")):
        if len(trajs) >= max_episodes:
            break
        try:
            payload = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not bool(payload.get("accepted", False)):
            continue
        steps = payload.get("steps") or []
        if not steps:
            continue
        key = "q_held_target_12" if "q_held_target_12" in steps[0] else "q_measured_12"
        arr = np.asarray([s[key] for s in steps], dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 12:
            trajs.append(arr)
    return trajs


def _infer_template_style(source_path: str | Path, traj: np.ndarray) -> Literal["nominal", "recovery"]:
    """Detect whether a template source represents a nominal or corrective recovery skill."""
    low = str(source_path).lower()
    if any(tok in low for tok in ("recovery", "backoff", "cluttered_expert", "dagger")):
        return "recovery"
    if len(traj) >= 760:
        return "recovery"
    return "nominal"


def load_multi_source_skill_libraries(
    source_parquets: Sequence[str | Path] | None = None,
    max_episodes_per_source: int = 4,
) -> list[dict[str, Any]]:
    """Extract skill libraries from one or more clean and/or recovery parquet/manifest sources."""
    if not source_parquets:
        trajs = load_seed_demonstrations(seed_parquet=None, max_episodes=max(2, int(max_episodes_per_source)))
        return [
            {
                "source": str(DEFAULT_SEED_PARQUET if (DEFAULT_SEED_PARQUET and Path(DEFAULT_SEED_PARQUET).is_file()) else "synthetic_fallback"),
                "style": "nominal",
                "library": extract_skill_library(trajs),
            }
        ]

    resolved = resolve_source_parquet_paths(source_parquets)
    if not resolved:
        raise FileNotFoundError(
            f"None of the supplied --source-parquets paths contained valid parquets/manifests: {list(source_parquets)}"
        )

    out: list[dict[str, Any]] = []
    for src in resolved:
        if src.is_dir():
            trajs = _load_manifest_dir_trajectories(src, max_episodes=max_episodes_per_source)
        else:
            trajs = load_seed_demonstrations(src, max_episodes=max_episodes_per_source)
        if not trajs:
            continue
        # Extract the first compatible trajectory from each source
        extracted = None
        chosen_traj = None
        for tr in trajs:
            try:
                extracted = extract_skill_library([tr])
                chosen_traj = tr
                break
            except ValueError:
                continue
        if extracted is not None and chosen_traj is not None:
            out.append(
                {
                    "source": str(src),
                    "style": _infer_template_style(src, chosen_traj),
                    "library": extracted,
                }
            )
    if not out:
        raise ValueError(f"Failed to extract any skill library from sources: {[str(s) for s in resolved]}")
    return out


def _find_gripper_transitions(
    g: np.ndarray,
    min_delta: float = 5e-4,
    max_gap: int = 3,
) -> list[tuple[int, int, float, float]]:
    """Return signed-direction contiguous gripper transition intervals `(start_idx, end_idx, g_start, g_end)`.

    Separating opening (`dg > min_delta`) from closing (`dg < -min_delta`) prevents
    concurrent Home->Grasp jaw opening (`0 -> 0.7854`) from merging into the immediate
    grasp closure (`0.7854 -> 0.3353`) in `so101_bimanual_m6_v2`.
    """
    dg = np.diff(g)
    signs = np.where(dg > min_delta, 1, np.where(dg < -min_delta, -1, 0))
    idx = np.where(signs != 0)[0]
    if len(idx) == 0:
        return []

    groups: list[list[int]] = [[int(idx[0]), int(idx[0]) + 1, int(signs[idx[0]])]]
    for k in idx[1:]:
        sk = int(signs[k])
        if sk == groups[-1][2] and int(k) <= groups[-1][1] + max_gap:
            groups[-1][1] = int(k) + 1
        else:
            groups.append([int(k), int(k) + 1, sk])

    return [(s, e, float(g[s]), float(g[e])) for s, e, _ in groups]


def _find_motion_changepoints(
    q: np.ndarray,
    vel_thresh: float = 1e-4,
    cos_thresh: float = 0.96,
) -> dict[str, list[int]]:
    """Detect arm motion `starts`, `stops`, and direction `turns` along `(T, 5)` joint trace."""
    dq = np.diff(q, axis=0)
    norms = np.linalg.norm(dq, axis=1)
    starts: list[int] = []
    stops: list[int] = []
    turns: list[int] = []
    for k in range(1, len(dq)):
        n0, n1 = float(norms[k - 1]), float(norms[k])
        if n0 <= vel_thresh < n1:
            starts.append(k)
        elif n0 > vel_thresh >= n1:
            stops.append(k)
        elif n0 > vel_thresh and n1 > vel_thresh:
            cos_val = float(np.dot(dq[k - 1], dq[k]) / (n0 * n1))
            if cos_val < cos_thresh:
                turns.append(k)
    return {"starts": starts, "stops": stops, "turns": turns}


def _anchor_relative_poses(
    seed_q_seq: np.ndarray,
    arm: Literal["left", "right"],
    T_world_anchor: np.ndarray,
) -> np.ndarray:
    """Compute `(K, 4, 4)` anchor-to-TCP transforms `inv(T_world_anchor) @ T_world_tcp`."""
    T_inv = np.linalg.inv(T_world_anchor)
    return np.stack(
        [T_inv @ forward_kinematics(q, arm).T_tcp for q in seed_q_seq],
        axis=0,
    )


def _closest_turn_or_z_frame(
    q_seq: np.ndarray,
    arm: Literal["left", "right"],
    turns: list[int],
    lo: int,
    hi: int,
    target_z: float,
) -> int:
    """Pick the motion turn in `[lo, hi]` closest to `target_z`, else scan all frames."""
    turn_cands = [k for k in turns if lo <= k <= hi]
    cands = turn_cands if turn_cands else list(range(lo, hi + 1))
    best_k = cands[0]
    best_dz = float("inf")
    for k in cands:
        z_tcp = float(forward_kinematics(q_seq[k], arm).T_tcp[2, 3])
        dz = abs(z_tcp - target_z)
        if dz < best_dz:
            best_dz = dz
            best_k = k
    return best_k


def extract_skill_library(
    seed_trajectories: list[np.ndarray] | None = None,
) -> dict[str, TypedSkillTemplate]:
    """Segment m6_v2 seed trajectories into the 6 canonical object-relative SO-101 skill templates."""
    with use_arm_layout(DEFAULT_ARM_LAYOUT_PRESET):
        return _extract_skill_library_impl(seed_trajectories)


def _extract_skill_library_impl(
    seed_trajectories: list[np.ndarray] | None = None,
) -> dict[str, TypedSkillTemplate]:
    if seed_trajectories is None:
        seed_trajectories = load_seed_demonstrations()
    if not seed_trajectories:
        raise ValueError("seed_trajectories must contain at least one (T, 12) trajectory")

    traj = np.asarray(seed_trajectories[0], dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] != 12:
        raise ValueError(f"Expected (T, 12) seed trajectory, got {traj.shape}")

    q_L, g_L = traj[:, :5], traj[:, 5]
    q_R, g_R = traj[:, 6:11], traj[:, 11]
    T_len = len(traj)

    scene_nom = SceneConfig()
    T_cube_nom = scene_nom.T_world_cube()
    T_ho_nom = scene_nom.T_world_handover_cube()
    T_bask_nom = scene_nom.T_world_basket()

    l_trans = _find_gripper_transitions(g_L)
    r_trans = _find_gripper_transitions(g_R)
    l_cp = _find_motion_changepoints(q_L)
    r_cp = _find_motion_changepoints(q_R)

    # --- 1. Left pickup cube ---
    l_closes = [tr for tr in l_trans if tr[2] > 0.6 and tr[3] < 0.45]
    if not l_closes:
        raise ValueError("Failed to detect left grasp close transition in seed trajectory")
    k_l_close_start, k_l_close_end, _, _ = l_closes[0]

    l_stops_pre = [k for k in l_cp["stops"] if k <= k_l_close_start + 1]
    k_l_grasp = l_stops_pre[-1] if l_stops_pre else k_l_close_start
    z_l_grasp = float(forward_kinematics(q_L[k_l_grasp], "left").T_tcp[2, 3])

    k_l_pregrasp = _closest_turn_or_z_frame(
        q_L, "left", l_cp["turns"], max(0, k_l_grasp - 30), max(0, k_l_grasp - 2), z_l_grasp + 0.0355
    )

    l_stops_post = [k for k in l_cp["stops"] if k > k_l_close_end]
    k_l_postlift = l_stops_post[0] if l_stops_post else min(T_len - 1, k_l_close_end + 20)

    q_pickup = np.stack([q_L[k_l_pregrasp], q_L[k_l_grasp], q_L[k_l_grasp], q_L[k_l_postlift]], axis=0)
    left_pickup = TypedSkillTemplate(
        name="left_pickup_cube",
        arm="left",
        anchor_type="cube",
        T_anchor_to_tcp_seq=_anchor_relative_poses(q_pickup, "left", T_cube_nom),
        seed_q_seq=q_pickup,
        gripper_seq=np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD]),
        dwell_ticks_seq=np.array([0.0, 0.0, 15.0, 0.0]),
        carrying_cube_seq=np.array([False, False, True, True], dtype=bool),
        handover_roles=("none", "none", "none", "none"),
        event_tags=("", "", "left_grasp_locked", ""),
    )

    # --- 2. Left lift to handover ---
    l_opens = [tr for tr in l_trans if tr[0] > k_l_close_end and tr[2] < 0.45 and tr[3] > 0.6]
    if not l_opens:
        raise ValueError("Failed to detect left handover release transition in seed trajectory")
    k_l_open_start, k_l_open_end, _, _ = l_opens[0]

    l_starts_ho = [k for k in l_cp["starts"] if k >= k_l_postlift and k < k_l_open_start]
    k_l_ho_move_start = l_starts_ho[0] if l_starts_ho else k_l_postlift

    l_stops_ho = [k for k in l_cp["stops"] if k_l_ho_move_start < k <= k_l_open_start + 1]
    if l_stops_ho:
        k_l_ho_arr = min(
            l_stops_ho,
            key=lambda k: float(np.linalg.norm(forward_kinematics(q_L[k], "left").T_tcp[:3, 3] - T_ho_nom[:3, 3])),
        )
    else:
        k_l_ho_arr = k_l_open_start
    k_l_mid = (k_l_ho_move_start + k_l_ho_arr) // 2

    q_lift_ho = np.stack([q_L[k_l_mid], q_L[k_l_ho_arr]], axis=0)
    left_lift_ho = TypedSkillTemplate(
        name="left_lift_to_handover",
        arm="left",
        anchor_type="handover_cube",
        T_anchor_to_tcp_seq=_anchor_relative_poses(q_lift_ho, "left", T_ho_nom),
        seed_q_seq=q_lift_ho,
        gripper_seq=np.array([LEFT_GRASP_CLOSED_RAD, LEFT_GRASP_CLOSED_RAD]),
        dwell_ticks_seq=np.array([0.0, 2.0]),
        carrying_cube_seq=np.array([True, True], dtype=bool),
        handover_roles=("none", "hold"),
        event_tags=("", "handover_arrival"),
    )

    # --- 3. Right handover grasp ---
    r_closes = [tr for tr in r_trans if tr[2] > 0.6 and tr[3] < 0.45]
    if not r_closes:
        raise ValueError("Failed to detect right handover close transition in seed trajectory")
    k_r_close_start, k_r_close_end, _, _ = r_closes[0]

    r_stops_pre = [k for k in r_cp["stops"] if k <= k_r_close_start + 1]
    k_r_grasp = r_stops_pre[-1] if r_stops_pre else k_r_close_start

    r_turns_pre = [k for k in r_cp["turns"] if max(0, k_r_grasp - 10) <= k < k_r_grasp]
    k_r_prepinch = r_turns_pre[-1] if r_turns_pre else max(0, k_r_grasp - 3)

    fk_l_ho = forward_kinematics(q_L[k_l_ho_arr], "left")
    k_r_prestage = max(0, k_r_prepinch - 25)
    for k in range(k_r_prepinch, max(0, k_r_prepinch - 60), -1):
        fk_r_k = forward_kinematics(q_R[k], "right")
        clr = inter_arm_clearance(fk_l_ho, fk_r_k, left_carrying=True, right_carrying=False, cograsp_mode=False)
        if clr >= 0.030:
            k_r_prestage = k
            break

    q_r_ho = np.stack(
        [q_R[k_r_prestage], q_R[k_r_prepinch], q_R[k_r_grasp], q_R[k_r_grasp], q_R[k_r_grasp]],
        axis=0,
    )
    right_handover = TypedSkillTemplate(
        name="right_handover_grasp",
        arm="right",
        anchor_type="handover_cube",
        T_anchor_to_tcp_seq=_anchor_relative_poses(q_r_ho, "right", T_ho_nom),
        seed_q_seq=q_r_ho,
        gripper_seq=np.array(
            [GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, RIGHT_PRELOAD_LOCK_RAD, RIGHT_GRASP_TIGHT_RAD]
        ),
        dwell_ticks_seq=np.array([0.0, 0.0, 0.0, 1.0, 2.0]),
        carrying_cube_seq=np.array([False, False, False, True, True], dtype=bool),
        handover_roles=("none", "cograsp", "cograsp", "cograsp", "cograsp"),
        event_tags=("right_pre_stage", "", "", "right_grasp_preload_locked", "right_handover_hold_end"),
    )

    # --- 4. Left release & retreat ---
    fk_r_grasp = forward_kinematics(q_R[k_r_grasp], "right")
    y_ho_tcp = float(fk_l_ho.T_tcp[1, 3])
    l_retreat_cands = [
        k
        for k in sorted(set(l_cp["turns"] + l_cp["stops"]))
        if k > k_l_open_end + 5
        and (
            float(forward_kinematics(q_L[k], "left").T_tcp[1, 3]) >= y_ho_tcp + 0.035
            or inter_arm_clearance(
                forward_kinematics(q_L[k], "left"),
                fk_r_grasp,
                left_carrying=False,
                right_carrying=True,
                cograsp_mode=False,
            )
            >= 0.024
        )
    ]
    k_l_retreat = l_retreat_cands[0] if l_retreat_cands else min(T_len - 1, k_l_open_end + 60)

    q_l_rel = np.stack([q_L[k_l_ho_arr], q_L[k_l_retreat]], axis=0)
    left_release = TypedSkillTemplate(
        name="left_release_retreat",
        arm="left",
        anchor_type="handover_cube",
        T_anchor_to_tcp_seq=_anchor_relative_poses(q_l_rel, "left", T_ho_nom),
        seed_q_seq=q_l_rel,
        gripper_seq=np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]),
        dwell_ticks_seq=np.array([1.0, 0.0]),
        carrying_cube_seq=np.array([False, False], dtype=bool),
        handover_roles=("hold", "none"),
        event_tags=("left_release_done", "left_retreat_clear"),
    )

    # --- 5. Right place in basket ---
    r_opens = [tr for tr in r_trans if tr[0] > k_r_close_end and tr[2] < 0.45 and tr[3] > 0.6]
    if not r_opens:
        raise ValueError("Failed to detect right basket release transition in seed trajectory")
    k_r_bask_open_start, k_r_bask_open_end, _, _ = r_opens[0]

    r_stops_bask = [k for k in r_cp["stops"] if k_r_close_end < k <= k_r_bask_open_start + 1]
    k_r_bask_drop = r_stops_bask[-1] if r_stops_bask else k_r_bask_open_start

    k_r_pre_bask = _closest_turn_or_z_frame(
        q_R, "right", [], max(k_r_close_end, k_r_bask_drop - 40), max(k_r_close_end, k_r_bask_drop - 5), 0.165
    )

    r_turns_post = [k for k in r_cp["turns"] if k > k_r_bask_drop + 5]
    if r_turns_post:
        k_r_post_drop = r_turns_post[0]
    else:
        k_r_post_drop = _closest_turn_or_z_frame(
            q_R, "right", [], k_r_bask_drop + 5, min(T_len - 1, k_r_bask_open_end + 25), 0.163
        )

    q_bask = np.stack([q_R[k_r_pre_bask], q_R[k_r_bask_drop], q_R[k_r_bask_drop], q_R[k_r_post_drop]], axis=0)
    right_basket = TypedSkillTemplate(
        name="right_place_in_basket",
        arm="right",
        anchor_type="basket",
        T_anchor_to_tcp_seq=_anchor_relative_poses(q_bask, "right", T_bask_nom),
        seed_q_seq=q_bask,
        gripper_seq=np.array([RIGHT_GRASP_TIGHT_RAD, RIGHT_GRASP_TIGHT_RAD, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]),
        dwell_ticks_seq=np.array([0.0, 0.0, 2.0, 0.0]),
        carrying_cube_seq=np.array([True, True, False, False], dtype=bool),
        handover_roles=("none", "none", "none", "none"),
        event_tags=("", "", "right_basket_release", ""),
    )

    # --- 6. Right retreat home ---
    r_stops_home = [k for k in r_cp["stops"] if k > k_r_post_drop]
    k_r_home = r_stops_home[0] if r_stops_home else T_len - 1
    r_turns_retract = [k for k in r_cp["turns"] if k_r_post_drop + 2 <= k <= k_r_home - 2]
    if r_turns_retract:
        k_r_mid_retract = r_turns_retract[0]
    else:
        q_target_mid = 0.625 * q_R[k_r_post_drop]
        k_r_mid_retract = min(
            range(k_r_post_drop, k_r_home + 1),
            key=lambda k: float(np.linalg.norm(q_R[k] - q_target_mid)),
        )

    q_r_ret = np.stack([q_R[k_r_mid_retract], np.zeros(5, dtype=np.float64)], axis=0)
    right_retreat = TypedSkillTemplate(
        name="right_retreat_home",
        arm="right",
        anchor_type="home",
        T_anchor_to_tcp_seq=_anchor_relative_poses(q_r_ret, "right", np.eye(4, dtype=np.float64)),
        seed_q_seq=q_r_ret,
        gripper_seq=np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD]),
        dwell_ticks_seq=np.array([0.0, 0.0]),
        carrying_cube_seq=np.array([False, False], dtype=bool),
        handover_roles=("none", "none"),
        event_tags=("", "right_home"),
    )

    return {
        "left_pickup_cube": left_pickup,
        "left_lift_to_handover": left_lift_ho,
        "right_handover_grasp": right_handover,
        "left_release_retreat": left_release,
        "right_place_in_basket": right_basket,
        "right_retreat_home": right_retreat,
    }


def _solve_waypoint_ik(
    T_tgt: np.ndarray,
    q_seed: np.ndarray,
    arm: Literal["left", "right"],
    handover_cube_T: np.ndarray | None,
) -> np.ndarray:
    """Solve 5-DoF IK with table/camera guards and bounded LSQ fallback near joint limits."""
    min_tcp_z = 0.0092
    min_cam_clr = 0.0145
    q = solve_ik_5dof(
        T_tgt,
        q_seed,
        arm=arm,
        min_tcp_z=min_tcp_z,
        handover_cube_T=handover_cube_T,
        min_cam_cube_clearance=min_cam_clr,
        max_iters=70,
    )
    fk = forward_kinematics(q, arm)
    pos_err = float(np.linalg.norm(fk.T_tcp[:3, 3] - T_tgt[:3, 3]))
    if pos_err <= 0.0018:
        return q

    q0 = np.clip(np.asarray(q_seed, dtype=np.float64), SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)

    def _residual(qv: np.ndarray) -> np.ndarray:
        fkv = forward_kinematics(qv, arm)
        ep_v = (fkv.T_tcp[:3, 3] - T_tgt[:3, 3]) * 220.0
        ez_v = (fkv.T_tcp[:3, 2] - T_tgt[:3, 2]) * 2.0
        ex_v = (fkv.T_tcp[:3, 0] - T_tgt[:3, 0]) * 1.5
        reg = (qv - q0) * 0.05
        pen_tbl = max(0.0, min_tcp_z - gripper_table_clearance(fkv, LEFT_GRASP_CLOSED_RAD)) * 500.0
        pen_cam_tbl = max(0.0, 0.016 - camera_table_clearance(fkv)) * 500.0
        pen_cam_c = 0.0
        if handover_cube_T is not None:
            pen_cam_c = max(0.0, min_cam_clr - camera_to_cube_clearance(fkv, handover_cube_T)) * 500.0
        return np.concatenate([ep_v, ez_v, ex_v, reg, [pen_tbl, pen_cam_tbl, pen_cam_c]])

    res = least_squares(_residual, q0, bounds=(SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD), max_nfev=90)
    q_ref = solve_ik_5dof(
        T_tgt,
        res.x,
        arm=arm,
        min_tcp_z=min_tcp_z,
        handover_cube_T=handover_cube_T,
        min_cam_cube_clearance=min_cam_clr,
        max_iters=0,
    )
    fk_ref = forward_kinematics(q_ref, arm)
    if float(np.linalg.norm(fk_ref.T_tcp[:3, 3] - T_tgt[:3, 3])) < pos_err:
        return q_ref
    return q


def _make_pitched_topdown_tcp(
    xyz: tuple[float, float, float],
    jaw_yaw_rad: float,
    radial_dir_xy: np.ndarray,
    pitch_rad: float,
) -> np.ndarray:
    """Build top-down TCP pose with jaw closing axis along `jaw_yaw_rad` and natural 5-DoF radial pitch."""
    c, s = float(np.cos(jaw_yaw_rad)), float(np.sin(jaw_yaw_rad))
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, 0] = [c, s, 0.0]
    T0[:3, 1] = [s, -c, 0.0]
    T0[:3, 2] = [0.0, 0.0, -1.0]
    axis = np.array([-radial_dir_xy[1], radial_dir_xy[0], 0.0], dtype=np.float64)
    R_tilt = Rotation.from_rotvec(-float(pitch_rad) * axis).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_tilt @ T0[:3, :3]
    T[:3, 3] = xyz
    return T


def _solve_bounded_j4_ik(
    T_tgt: np.ndarray,
    q_seed: np.ndarray,
    j4_cap: float,
    *,
    min_tcp_z: float = 0.0090,
) -> np.ndarray:
    """Bounded least-squares 5-DoF left IK strictly keeping ``|q[4]| <= j4_cap``."""
    lo = SINGLE_ARM_SOFT_MIN_RAD.copy()
    hi = SINGLE_ARM_SOFT_MAX_RAD.copy()
    lo[4] = max(float(lo[4]), -float(j4_cap))
    hi[4] = min(float(hi[4]), float(j4_cap))
    q0 = np.clip(np.asarray(q_seed, dtype=np.float64), lo, hi)
    p_tgt = T_tgt[:3, 3]
    z_tgt = T_tgt[:3, 2]
    x_tgt = T_tgt[:3, 0]

    def _res(qv: np.ndarray) -> np.ndarray:
        fkv = forward_kinematics(qv, "left")
        ep = (fkv.T_tcp[:3, 3] - p_tgt) * 350.0
        ez = (fkv.T_tcp[:3, 2] - z_tgt) * 5.0
        ex = (fkv.T_tcp[:3, 0] - x_tgt) * 3.0
        reg = np.array([qv[4] * 1.5])
        pen_tbl = max(0.0, min_tcp_z - gripper_table_clearance(fkv, LEFT_GRASP_CLOSED_RAD)) * 500.0
        pen_cam = max(0.0, 0.016 - camera_table_clearance(fkv)) * 500.0
        return np.concatenate([ep, ez, ex, reg, [pen_tbl, pen_cam]])

    sol = least_squares(_res, q0, bounds=(lo, hi), max_nfev=120)
    return np.clip(sol.x, lo, hi)


def _adapt_left_pickup_symmetric(
    tmpl: TypedSkillTemplate,
    scene: SceneConfig,
    *,
    max_grasp_abs_j4_rad: float | None = None,
    home_pose_preset: str = DEFAULT_HOME_POSE_PRESET,
) -> np.ndarray:
    """Adapt `left_pickup_cube` with 90-deg cube-symmetry yaw folding (`[-45, +45]` deg) minimizing `|left.wrist_roll|`."""
    if max_grasp_abs_j4_rad is not None and float(max_grasp_abs_j4_rad) <= 0.0:
        raise ValueError(f"max_grasp_abs_j4_rad must be > 0, got {max_grasp_abs_j4_rad}")
    j4_cap: float | None = None if max_grasp_abs_j4_rad is None else float(max_grasp_abs_j4_rad)
    # Opt-in folded_home_v1 analytical table-clearance floor (+0.6 mm over 8.5 mm SG FK -> ~9.55 mm exact USD FK)
    # to guard against measured +0.66 mm descent-arrest overshoot; home_zero_v1 stays bit-identical at 8.5 mm.
    min_grip_tbl_m = (
        0.0091 if validate_home_pose_preset(home_pose_preset) != HOME_POSE_PRESET_ZERO else GRIPPER_TABLE_MIN_Z_M
    )
    cx, cy = float(scene.cube_xy[0]), float(scene.cube_xy[1])
    T_cube = scene.T_world_cube()
    yaw_folded = fold_cube_yaw_symmetry(scene.cube_yaw)

    active_layout = get_active_arm_layout()
    if active_layout == DEFAULT_ARM_LAYOUT_PRESET:
        left_bx, left_by = float(LEFT_BASE_XYZ[0]), float(LEFT_BASE_XYZ[1])
        r_vec = np.array([cx - left_bx, cy - left_by], dtype=np.float64)
        pan_seed_val = float(np.clip(-np.arctan2(cy - left_by, cx), -1.85, 1.85))
    else:
        t_left = get_arm_base_tf("left")
        t_left_nom = get_arm_base_tf("left", arm_layout_preset=DEFAULT_ARM_LAYOUT_PRESET)
        left_bx, left_by = float(t_left[0, 3]), float(t_left[1, 3])
        r_vec = np.array([cx - left_bx, cy - left_by], dtype=np.float64)
        p_equiv = t_left_nom @ (np.linalg.inv(t_left) @ np.array([cx, cy, 0.025, 1.0], dtype=np.float64))
        pan_seed_val = float(
            np.clip(-np.arctan2(float(p_equiv[1]) - float(LEFT_BASE_XYZ[1]), float(p_equiv[0])), -1.85, 1.85)
        )
    r_norm = float(np.linalg.norm(r_vec))
    if r_norm < 1e-6:
        raise ValueError(f"Cube XY {(cx, cy)} coincides with Left arm base")
    r_dir = r_vec / r_norm

    # Extract target Z heights from template anchor transforms; center XY directly on (cx, cy) (<0.2 mm FK error)
    T_raw = [T_cube @ tmpl.T_anchor_to_tcp_seq[k] for k in range(len(tmpl.seed_q_seq))]
    z_pre = max(0.058, float(T_raw[0][2, 3]))
    z_grasp = max(0.0250, float(T_raw[1][2, 3]))
    z_lift = max(0.0800, float(T_raw[3][2, 3]), float(scene.lift_target_z_m or 0.0))
    grasp_profiles = (
        ((z_pre, 0.06), (z_grasp, 0.015)),
        ((z_pre, 0.12), (z_grasp, 0.08)),
        ((z_pre, 0.18), (max(0.0255, z_grasp), 0.12)),
        ((z_pre, 0.24), (max(0.0265, z_grasp), 0.16)),
    )
    lift_pitches = (0.14, 0.24, 0.35, 0.45) if j4_cap is None else (0.14, 0.24, 0.35, 0.45, 0.55, 0.06)

    # On SO-101 Left arm (J0 z-axis points -Z_world), +Y displacement requires negative shoulder_pan
    pan_seed = pan_seed_val
    best_q: np.ndarray | None = None
    best_cost = float("inf")
    has_distractors = bool(scene.distractors)
    if j4_cap is None:
        roll_inits: tuple[float, ...] = (0.0, -0.55, 0.55, -1.10, 1.10)
    else:
        r_mid = min(0.40, 0.50 * j4_cap)
        r_hi = min(0.75, 0.90 * j4_cap)
        roll_inits = (0.0, -r_mid, r_mid, -r_hi, r_hi)

    # Search all 4 90-deg symmetric cube face orientations; decouple lift pitch from pregrasp/grasp pitch
    for prof_idx, (pre_spec, grasp_spec) in enumerate(grasp_profiles):
        for m in (2, 1, -1, 0):
            jaw_yaw = yaw_folded + m * (0.5 * np.pi)
            c_jaw, s_jaw = float(np.cos(jaw_yaw)), float(np.sin(jaw_yaw))
            for roll_init in roll_inits:
                q_wps = np.empty((4, 5), dtype=np.float64)
                valid = True
                max_xy_err = 0.0
                min_obs_clr = float("inf")
                g_margin_grasp = 0.0
                base_seed = np.array([pan_seed, 0.46, -0.30, 1.28, roll_init], dtype=np.float64)

                # Solve grasp (k=1) then pregrasp (k=0) strictly
                for k, (z_t, pitch_t) in ((1, grasp_spec), (0, pre_spec)):
                    # +1.40 mm open-side jaw centering (+X_tcp shifts fixed finger outward away from cube top)
                    # while keeping calibrated USD FK TCP XY error <= 2.2 mm (< 2.5 mm contract)
                    tx = cx + 0.00140 * c_jaw
                    ty = cy + 0.00140 * s_jaw
                    T_tgt = _make_pitched_topdown_tcp((tx, ty, z_t), jaw_yaw, r_dir, pitch_t)
                    seed_k = base_seed if k == 1 else q_wps[1]
                    qk = solve_ik_5dof(T_tgt, seed_k, arm="left", min_tcp_z=0.0090, max_iters=80)
                    if j4_cap is not None and j4_cap < abs(float(qk[4])) <= j4_cap + 0.15:
                        seed_zero = seed_k.copy()
                        seed_zero[4] = float(np.clip(qk[4], -j4_cap, j4_cap))
                        qk = _solve_bounded_j4_ik(T_tgt, seed_zero, j4_cap, min_tcp_z=0.0090)
                    if j4_cap is not None and abs(float(qk[4])) > j4_cap + 1e-9:
                        valid = False
                        break
                    fkk = forward_kinematics(qk, "left")
                    if j4_cap is not None:
                        jaw_xy = fkk.T_tcp[:2, 0]
                        jaw_xy_norm = float(np.linalg.norm(jaw_xy))
                        jaw_align_cos = (
                            float((jaw_xy[0] * c_jaw + jaw_xy[1] * s_jaw) / jaw_xy_norm)
                            if jaw_xy_norm > 1e-6
                            else -1.0
                        )
                        if jaw_align_cos < 0.990:
                            valid = False
                            break
                    pos_err = float(np.linalg.norm(fkk.T_tcp[:3, 3] - np.array([tx, ty, z_t])))
                    xy_err = float(np.linalg.norm(fkk.T_tcp[:2, 3] - np.array([cx, cy])))
                    g_check = LEFT_GRASP_CLOSED_RAD if k == 1 else GRIPPER_OPEN_RAD
                    if (
                        pos_err > 0.0022
                        or xy_err > 0.0022
                        or gripper_table_clearance(fkk, g_check) < min_grip_tbl_m
                        or camera_table_clearance(fkk) < WRIST_CAMERA_TABLE_MIN_Z_M
                        or camera_to_cube_clearance(fkk, T_cube) < CAMERA_CUBE_MIN_CLEARANCE_M
                        or np.any(qk < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                        or np.any(qk > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
                    ):
                        valid = False
                        break
                    if k == 1:
                        g_margin_grasp = fixed_finger_cube_top_margin_m(fkk, (cx, cy), scene.cube_yaw)
                        if g_margin_grasp < 0.0010:
                            valid = False
                            break
                    if has_distractors:
                        obs_clr = arm_to_distractors_clearance(
                            fkk, scene.distractors, gripper_q=g_check, carrying_cube=False
                        )
                        if obs_clr < DISTRACTOR_SAFETY_MARGIN_M:
                            valid = False
                            break
                        min_obs_clr = min(min_obs_clr, obs_clr)
                    max_xy_err = max(max_xy_err, xy_err)
                    q_wps[k] = qk

                if not valid:
                    continue

                # Solve lift waypoint (k=3) independently across lift heights & pitches seeded from q_wps[1]
                q_lift_ok: np.ndarray | None = None
                lift_obs_clr = float("inf")
                z_lift_cands = (z_lift, z_lift + 0.015) if has_distractors else (z_lift,)
                for z_lc in z_lift_cands:
                    for lift_pitch in lift_pitches:
                        T_lift = _make_pitched_topdown_tcp((cx, cy, z_lc), jaw_yaw, r_dir, lift_pitch)
                        q3 = solve_ik_5dof(T_lift, q_wps[1], arm="left", min_tcp_z=0.0090, max_iters=80)
                        if j4_cap is not None and j4_cap < abs(float(q3[4])) <= j4_cap + 0.15:
                            q3 = _solve_bounded_j4_ik(T_lift, q_wps[1], j4_cap, min_tcp_z=0.0090)
                        if j4_cap is not None and abs(float(q3[4])) > j4_cap + 1e-9:
                            continue
                        fk3 = forward_kinematics(q3, "left")
                        pos_err3 = float(np.linalg.norm(fk3.T_tcp[:3, 3] - np.array([cx, cy, z_lc])))
                        xy_err3 = float(np.linalg.norm(fk3.T_tcp[:2, 3] - np.array([cx, cy])))
                        if (
                            pos_err3 > 0.0040
                            or xy_err3 > 0.0040
                            or gripper_table_clearance(fk3, LEFT_GRASP_CLOSED_RAD) < min_grip_tbl_m
                            or camera_table_clearance(fk3) < WRIST_CAMERA_TABLE_MIN_Z_M
                            or camera_to_cube_clearance(fk3, T_cube) < CAMERA_CUBE_MIN_CLEARANCE_M
                            or np.any(q3 < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
                            or np.any(q3 > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
                        ):
                            continue
                        if has_distractors:
                            oc3 = arm_to_distractors_clearance(
                                fk3, scene.distractors, gripper_q=LEFT_GRASP_CLOSED_RAD, carrying_cube=True
                            )
                            cc3 = carried_cube_to_distractors_clearance(fk3, scene.distractors)
                            if oc3 < DISTRACTOR_SAFETY_MARGIN_M or cc3 < DISTRACTOR_CARRIED_CUBE_MARGIN_M:
                                continue
                            lift_obs_clr = min(oc3, cc3)
                        q_lift_ok = q3
                        break
                    if q_lift_ok is not None:
                        break

                if q_lift_ok is None:
                    continue

                q_wps[2] = q_wps[1]
                q_wps[3] = q_lift_ok
                if has_distractors and np.isfinite(lift_obs_clr):
                    min_obs_clr = min(min_obs_clr, lift_obs_clr)
                max_roll = float(np.max(np.abs(q_wps[:, 4])))
                if j4_cap is not None and max_roll > j4_cap + 1e-9:
                    continue
                obs_bonus = (
                    -0.15 * min(min_obs_clr, 0.08)
                    if (has_distractors and np.isfinite(min_obs_clr))
                    else 0.0
                )
                finger_pen = 0.10 if g_margin_grasp < 0.0015 else 0.0
                finger_bonus = -0.15 * min(g_margin_grasp, 0.006)
                roll_weight = 1.5 if j4_cap is not None else 1.0
                cost = roll_weight * max_roll + 2.0 * max_xy_err + 0.05 * prof_idx + obs_bonus + finger_pen + finger_bonus
                if cost < best_cost:
                    best_cost = cost
                    best_q = q_wps.copy()
        if best_q is not None and not has_distractors and best_cost <= 0.82:
            break

    if best_q is None:
        cap_msg = f" with max_grasp_abs_j4_rad={j4_cap:.4f}" if j4_cap is not None else ""
        raise ValueError(f"left_pickup_cube failed 90-deg symmetric v2_clearance IK{cap_msg} for scene={scene}")
    return best_q


def _adapt_h1_handover_pose(
    q_nom_h1: np.ndarray,
    arm: Literal["left", "right"],
    T_ho_target: np.ndarray,
    T_ho_nom_inv: np.ndarray,
    is_nominal_ho: bool,
) -> np.ndarray:
    """Re-target a verified H1 handover waypoint to `T_ho_target`."""
    if is_nominal_ho:
        return q_nom_h1.copy()
    # _Q_H1_* reference joint angles are calibrated under tabletop_parallel_v1; compute nominal TCP there
    T_tcp_nom = forward_kinematics(q_nom_h1, arm, arm_layout_preset=DEFAULT_ARM_LAYOUT_PRESET).T_tcp
    T_tcp_target = T_ho_target @ (T_ho_nom_inv @ T_tcp_nom)
    return _solve_waypoint_ik(T_tcp_target, q_nom_h1, arm=arm, handover_cube_T=T_ho_target)


def _verify_waypoint_safety(
    skill_name: str,
    wp_idx: int,
    q: np.ndarray,
    gripper_q: float,
    arm: Literal["left", "right"],
    anchor_type: Literal["cube", "handover_cube", "basket", "home"],
    scene: SceneConfig,
) -> None:
    """Validate soft joint limits, USD gripper/jaw table clearances, and v2 camera-to-cube clearances."""
    if not np.allclose(q, 0.0, atol=1e-9):
        if np.any(q < SINGLE_ARM_SOFT_MIN_RAD - 1e-6) or np.any(q > SINGLE_ARM_SOFT_MAX_RAD + 1e-6):
            raise ValueError(
                f"{skill_name}[{wp_idx}] violated soft joint limits: q={np.round(q, 4).tolist()}"
            )
    fk = forward_kinematics(q, arm)
    grip_tbl = gripper_table_clearance(fk, gripper_q)
    if grip_tbl < GRIPPER_TABLE_MIN_Z_M:
        raise ValueError(
            f"{skill_name}[{wp_idx}] gripper/jaw table clearance {grip_tbl:.4f}m < {GRIPPER_TABLE_MIN_Z_M}m"
        )
    cam_tbl = camera_table_clearance(fk)
    if cam_tbl < WRIST_CAMERA_TABLE_MIN_Z_M:
        raise ValueError(
            f"{skill_name}[{wp_idx}] camera table clearance {cam_tbl:.4f}m < {WRIST_CAMERA_TABLE_MIN_Z_M}m"
        )
    if anchor_type == "handover_cube":
        if float(scene.handover_pos[2]) < CUBE_HALF_EXTENT_M + GRIPPER_TABLE_MIN_Z_M:
            raise ValueError(
                f"{skill_name}[{wp_idx}] handover_pos z={scene.handover_pos[2]:.4f}m below safe table threshold"
            )
        cam_cube = camera_to_cube_clearance(fk, scene.T_world_handover_cube())
        if cam_cube < CAMERA_CUBE_MIN_CLEARANCE_M:
            raise ValueError(
                f"{skill_name}[{wp_idx}] handover camera-cube clearance {cam_cube:.4f}m < {CAMERA_CUBE_MIN_CLEARANCE_M}m"
            )
    elif anchor_type == "cube":
        cam_cube = camera_to_cube_clearance(fk, scene.T_world_cube())
        if cam_cube < CAMERA_CUBE_MIN_CLEARANCE_M:
            raise ValueError(
                f"{skill_name}[{wp_idx}] table camera-cube clearance {cam_cube:.4f}m < {CAMERA_CUBE_MIN_CLEARANCE_M}m"
            )


def _solve_level_left_ik(
    T_tgt: np.ndarray,
    q_seed: np.ndarray,
    max_roll_rad: float = 0.85,
) -> np.ndarray:
    """Solve 5-DoF left-arm IK with bounded least-squares fallback keeping wrist roll compact."""
    q = solve_ik_5dof(T_tgt, q_seed, arm="left", min_tcp_z=0.0090, max_iters=80)
    fk = forward_kinematics(q, "left")
    if float(np.linalg.norm(fk.T_tcp[:3, 3] - T_tgt[:3, 3])) <= 0.0030 and abs(float(q[4])) <= max_roll_rad:
        return q

    lo = SINGLE_ARM_SOFT_MIN_RAD.copy()
    hi = SINGLE_ARM_SOFT_MAX_RAD.copy()
    lo[4] = max(float(lo[4]), -float(max_roll_rad))
    hi[4] = min(float(hi[4]), float(max_roll_rad))
    q0 = np.clip(np.asarray(q_seed, dtype=np.float64), lo, hi)
    p_tgt = T_tgt[:3, 3]
    z_tgt = T_tgt[:3, 2]
    x_tgt = T_tgt[:3, 0]

    def _residual(qv: np.ndarray) -> np.ndarray:
        fkv = forward_kinematics(qv, "left")
        ep = (fkv.T_tcp[:3, 3] - p_tgt) * 350.0
        ez = (fkv.T_tcp[:3, 2] - z_tgt) * 6.0
        ex = (fkv.T_tcp[:3, 0] - x_tgt) * 2.5
        er = np.array([(qv[4] - q0[4]) * 12.0])
        return np.concatenate([ep, ez, ex, er])

    res = least_squares(_residual, q0, bounds=(lo, hi), max_nfev=120)
    fk_ref = forward_kinematics(res.x, "left")
    if abs(float(q[4])) > max_roll_rad or float(np.linalg.norm(fk_ref.T_tcp[:3, 3] - p_tgt)) < float(np.linalg.norm(fk.T_tcp[:3, 3] - p_tgt)):
        return res.x
    return q


def _left_pose_and_edge_safe(
    q: np.ndarray,
    scene: SceneConfig,
    T_cube: np.ndarray,
    *,
    max_roll_rad: float = 0.85,
) -> bool:
    """Validate soft limits, wrist roll, table, camera-cube, and distractor clearances."""
    if np.any(q < SINGLE_ARM_SOFT_MIN_RAD - 1e-6) or np.any(q > SINGLE_ARM_SOFT_MAX_RAD + 1e-6):
        return False
    if abs(float(q[4])) > max_roll_rad:
        return False
    fk = forward_kinematics(q, "left")
    if gripper_table_clearance(fk, GRIPPER_OPEN_RAD) < GRIPPER_TABLE_MIN_Z_M:
        return False
    if camera_table_clearance(fk) < WRIST_CAMERA_TABLE_MIN_Z_M:
        return False
    if camera_to_cube_clearance(fk, T_cube) < CAMERA_CUBE_MIN_CLEARANCE_M:
        return False
    if scene.distractors:
        if (
            arm_to_distractors_clearance(fk, scene.distractors, gripper_q=GRIPPER_OPEN_RAD, carrying_cube=False)
            < DISTRACTOR_SAFETY_MARGIN_M
        ):
            return False
    return True


def _build_cat2_pickup_correction_waypoints(
    q_pre: np.ndarray,
    scene: SceneConfig,
    *,
    max_grasp_abs_j4_rad: float | None = None,
) -> np.ndarray:
    """Build genuine Stage-1 off-center pickup correction `[q_miss, q_retract, q_recenter]`.

    Guarantees:
      - `22 <= XY_offset <= 32 mm` at pre-contact height (`z_miss ≈ 55–59 mm`)
      - `45 <= vertical_retract <= 50 mm` straight up with `<= 4 mm` lateral drift
      - Obstacle-checked against table, camera, cube, and all 4 distractors on poses & edges.
    """
    fk_pre = forward_kinematics(q_pre, "left")
    T_cube = scene.T_world_cube()
    cx, cy = float(scene.cube_xy[0]), float(scene.cube_xy[1])
    z_miss = max(0.055, min(0.059, float(fk_pre.T_tcp[2, 3]) - 0.002))
    z_retract = z_miss + 0.048
    R_pre = fk_pre.T_tcp[:3, :3]

    start_idx = abs(int(scene.correction_seed)) % 8
    angles = [((start_idx + k) % 8) * (0.25 * np.pi) for k in range(8)]
    angles += [((start_idx + k) % 8) * (0.25 * np.pi) + 0.125 * np.pi for k in range(8)]
    radii_m = (0.027, 0.024, 0.030, 0.023, 0.031)
    if max_grasp_abs_j4_rad is not None:
        cap = float(max_grasp_abs_j4_rad)
        roll_tiers = (
            (cap, z_miss),
            (cap, max(0.056, min(0.062, z_miss + 0.002))),
        )
    else:
        roll_tiers = (
            (max(0.85, abs(float(q_pre[4])) + 0.15), z_miss),
            (max(1.10, abs(float(q_pre[4])) + 0.25), max(0.056, min(0.062, z_miss + 0.002))),
        )

    for max_roll, zm in roll_tiers:
        zr = zm + 0.048
        for r_m in radii_m:
            for ang in angles:
                ox = float(r_m * np.cos(ang))
                oy = float(r_m * np.sin(ang))
                T_miss = np.eye(4, dtype=np.float64)
                T_miss[:3, :3] = R_pre
                T_miss[:3, 3] = (cx + ox, cy + oy, zm)

                T_ret = np.eye(4, dtype=np.float64)
                T_ret[:3, :3] = R_pre
                T_ret[:3, 3] = (cx + ox, cy + oy, zr)

                T_rec = np.eye(4, dtype=np.float64)
                T_rec[:3, :3] = R_pre
                T_rec[:3, 3] = (cx, cy, zr)

                q_miss = _solve_level_left_ik(T_miss, q_pre, max_roll_rad=max_roll)
                q_ret = _solve_level_left_ik(T_ret, q_miss, max_roll_rad=max_roll)
                q_rec = _solve_level_left_ik(T_rec, q_ret, max_roll_rad=max_roll)

                fk_m = forward_kinematics(q_miss, "left")
                fk_r = forward_kinematics(q_ret, "left")
                fk_c = forward_kinematics(q_rec, "left")

                off_xy_m = float(np.hypot(fk_m.T_tcp[0, 3] - cx, fk_m.T_tcp[1, 3] - cy))
                ret_dz_m = float(fk_r.T_tcp[2, 3] - fk_m.T_tcp[2, 3])
                ret_drift_m = float(np.hypot(fk_r.T_tcp[0, 3] - fk_m.T_tcp[0, 3], fk_r.T_tcp[1, 3] - fk_m.T_tcp[1, 3]))
                rec_err_xy_m = float(np.hypot(fk_c.T_tcp[0, 3] - cx, fk_c.T_tcp[1, 3] - cy))

                if not (0.022 <= off_xy_m <= 0.032):
                    continue
                if not (0.045 <= ret_dz_m <= 0.0505):
                    continue
                if ret_drift_m > 0.0045 or rec_err_xy_m > 0.0035:
                    continue
                if not (
                    _left_pose_and_edge_safe(q_miss, scene, T_cube, max_roll_rad=max_roll)
                    and _left_pose_and_edge_safe(q_ret, scene, T_cube, max_roll_rad=max_roll)
                    and _left_pose_and_edge_safe(q_rec, scene, T_cube, max_roll_rad=max_roll)
                ):
                    continue

                # Check intermediate linear edge samples against distractors, table, and cube
                edges_ok = True
                for qa, qb in ((q_miss, q_ret), (q_ret, q_rec), (q_rec, q_pre)):
                    for alpha in (0.25, 0.50, 0.75):
                        qm = (1.0 - alpha) * qa + alpha * qb
                        if not _left_pose_and_edge_safe(qm, scene, T_cube, max_roll_rad=max_roll):
                            edges_ok = False
                            break
                    if not edges_ok:
                        break
                if not edges_ok:
                    continue

                return np.vstack([q_miss, q_ret, q_rec])

    raise ValueError(
        f"Failed to synthesize distractor-safe cat2_pickup_corr waypoints for scene={scene}"
    )


def _solve_level_right_handover_ik(
    target_pos: np.ndarray,
    R_grasp: np.ndarray,
    q_seed: np.ndarray,
    wrist_roll_fixed: float,
    *,
    ez_weight: float,
) -> np.ndarray:
    """Solve twist-free 5-DoF right-arm IK pinning ``wrist_roll`` to ``wrist_roll_fixed``."""
    q0 = np.clip(np.asarray(q_seed, dtype=np.float64), SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)
    p_tgt = np.asarray(target_pos, dtype=np.float64)
    x_tgt = R_grasp[:, 0]
    z_tgt = R_grasp[:, 2]

    def _residual(qv: np.ndarray) -> np.ndarray:
        fkv = forward_kinematics(qv, "right")
        ep = (fkv.T_tcp[:3, 3] - p_tgt) * 400.0
        ex = (fkv.T_tcp[:3, 0] - x_tgt) * 10.0
        ez = (fkv.T_tcp[:3, 2] - z_tgt) * float(ez_weight)
        ewr = np.array([(qv[4] - float(wrist_roll_fixed)) * 120.0])
        return np.concatenate([ep, ex, ez, ewr])

    res = least_squares(
        _residual,
        q0,
        bounds=(SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD),
        max_nfev=200,
    )
    return res.x


def _build_cat3_handover_correction_waypoints(
    q_via: np.ndarray,
    q_pre: np.ndarray,
    q_grasp: np.ndarray,
    q_l_ho: np.ndarray,
    T_ho_cube: np.ndarray,
    scene: SceneConfig,
) -> np.ndarray:
    """Build twist-free Stage-4 receiver correction `[q_ho_miss, q_ho_backoff, q_ho_recenter]`.

    Guarantees:
      - Lateral/vertical offset `14–22 mm` at `-32..-42 mm` `z_R` in `R_grasp` frame
      - Prominent `+45–50 mm` `+Z_R` axial backoff away from cube
      - Level right wrist (`|wrist_roll - q_grasp[4]| <= 2.0 deg`, zero angled twist)
      - Verified cograsp inter-arm, camera-cube, table, and distractor clearances.
    """
    fk_g = forward_kinematics(q_grasp, "right")
    fk_l = forward_kinematics(q_l_ho, "left")
    R_g = fk_g.T_tcp[:3, :3]
    p_g = fk_g.T_tcp[:3, 3]
    wr0 = float(q_grasp[4])

    families: tuple[tuple[str, float, float, float, float], ...] = (
        ("up_yR_18", 0.000, 0.018, 0.036, 0.084),
        ("lat_pos_xR_18", 0.018, 0.000, 0.036, 0.084),
        ("diag_pp_18", 0.014, 0.012, 0.036, 0.084),
        ("up_yR_16_deep", 0.000, 0.016, 0.038, 0.086),
        ("lat_pos_xR_16_deep", 0.016, 0.006, 0.038, 0.086),
    )
    rot_start = abs(int(scene.correction_seed)) % len(families)
    ordered = families[rot_start:] + families[:rot_start]

    def _right_pose_safe(qr: np.ndarray) -> bool:
        if np.any(qr < SINGLE_ARM_SOFT_MIN_RAD - 1e-6) or np.any(qr > SINGLE_ARM_SOFT_MAX_RAD + 1e-6):
            return False
        if abs(float(qr[4]) - wr0) > np.deg2rad(2.0):
            return False
        fkr = forward_kinematics(qr, "right")
        if gripper_table_clearance(fkr, GRIPPER_OPEN_RAD) < GRIPPER_TABLE_MIN_Z_M:
            return False
        if camera_table_clearance(fkr) < WRIST_CAMERA_TABLE_MIN_Z_M:
            return False
        if camera_to_cube_clearance(fkr, T_ho_cube) < CAMERA_CUBE_MIN_CLEARANCE_M:
            return False
        clr = inter_arm_clearance(
            fk_l,
            fkr,
            left_carrying=True,
            right_carrying=False,
            cograsp_mode=True,
            left_gripper_q=LEFT_GRASP_CLOSED_RAD,
            right_gripper_q=GRIPPER_OPEN_RAD,
        )
        if clr < max(INTER_ARM_SAFETY_MARGIN_M, 0.022):
            return False
        if scene.distractors:
            if (
                arm_to_distractors_clearance(fkr, scene.distractors, gripper_q=GRIPPER_OPEN_RAD, carrying_cube=False)
                < DISTRACTOR_SAFETY_MARGIN_M
            ):
                return False
        return True

    for _name, dx, dy, d_ent, d_back in ordered:
        p_ent = p_g + R_g @ np.array([dx, dy, -d_ent], dtype=np.float64)
        p_bk = p_g + R_g @ np.array([dx, dy, -d_back], dtype=np.float64)
        p_rec = p_g + R_g @ np.array([0.0, 0.0, -d_back], dtype=np.float64)

        q_miss = _solve_level_right_handover_ik(p_ent, R_g, q_pre, wr0, ez_weight=15.0)
        q_bk = _solve_level_right_handover_ik(p_bk, R_g, q_via, wr0, ez_weight=1.0)
        q_rec = _solve_level_right_handover_ik(p_rec, R_g, q_via, wr0, ez_weight=1.0)

        fk_m = forward_kinematics(q_miss, "right")
        fk_b = forward_kinematics(q_bk, "right")
        fk_c = forward_kinematics(q_rec, "right")

        rel_m_mm = (R_g.T @ (fk_m.T_tcp[:3, 3] - p_g)) * 1000.0
        lat_mm = float(np.hypot(rel_m_mm[0], rel_m_mm[1]))
        z_ent_mm = float(rel_m_mm[2])
        backoff_mm = float(np.dot(fk_m.T_tcp[:3, 3] - fk_b.T_tcp[:3, 3], R_g[:, 2]) * 1000.0)
        rec_lat_mm = float(np.hypot(*(R_g.T @ (fk_c.T_tcp[:3, 3] - p_g))[:2]) * 1000.0)

        if not (14.0 <= lat_mm <= 22.0):
            continue
        if not (-42.0 <= z_ent_mm <= -32.0):
            continue
        if not (45.0 <= backoff_mm <= 50.5):
            continue
        if rec_lat_mm > 3.5:
            continue
        if not (_right_pose_safe(q_miss) and _right_pose_safe(q_bk) and _right_pose_safe(q_rec)):
            continue

        edges_ok = True
        for qa, qb in ((q_via, q_miss), (q_miss, q_bk), (q_bk, q_rec), (q_rec, q_pre)):
            for alpha in (0.25, 0.50, 0.75):
                if not _right_pose_safe((1.0 - alpha) * qa + alpha * qb):
                    edges_ok = False
                    break
            if not edges_ok:
                break
        if not edges_ok:
            continue

        return np.vstack([q_miss, q_bk, q_rec])

    raise ValueError(
        f"Failed to synthesize twist-free cat3_handover_corr waypoints for scene={scene}"
    )


def adapt_skills_to_scene(
    library: dict[str, TypedSkillTemplate],
    scene: SceneConfig,
    *,
    trim_q_via_wait: bool = False,
    trim_safe_handover_only: bool = False,
    max_grasp_abs_j4_rad: float | None = None,
    arm_layout_preset: str | None = None,
    home_pose_preset: str = DEFAULT_HOME_POSE_PRESET,
) -> dict[str, AdaptedSkill]:
    """Re-target all 6 `TypedSkillTemplate`s to `scene` with 90-deg yaw folding and v2_clearance safety."""
    active_home_pose = validate_home_pose_preset(home_pose_preset)
    if arm_layout_preset is not None:
        with use_arm_layout(arm_layout_preset):
            return adapt_skills_to_scene(
                library,
                scene,
                trim_q_via_wait=trim_q_via_wait,
                trim_safe_handover_only=trim_safe_handover_only,
                max_grasp_abs_j4_rad=max_grasp_abs_j4_rad,
                arm_layout_preset=None,
                home_pose_preset=active_home_pose,
            )
    if trim_q_via_wait and trim_safe_handover_only:
        raise ValueError("Cannot combine trim_q_via_wait=True and trim_safe_handover_only=True")
    if max_grasp_abs_j4_rad is not None and float(max_grasp_abs_j4_rad) <= 0.0:
        raise ValueError(f"max_grasp_abs_j4_rad must be > 0, got {max_grasp_abs_j4_rad}")
    if scene.demo_category not in DEMO_CATEGORIES:
        raise ValueError(f"Unsupported demo_category: {scene.demo_category!r}; expected one of {DEMO_CATEGORIES}")
    if float(scene.handover_pos[2]) < CUBE_HALF_EXTENT_M + GRIPPER_TABLE_MIN_Z_M:
        raise ValueError(f"Unsafe handover_pos z={scene.handover_pos[2]:.4f}m below table clearance")

    trim_handover_and_right = bool(trim_q_via_wait or trim_safe_handover_only)
    T_ho_cube = scene.T_world_handover_cube()
    T_ho_nom = make_se3_z(NOMINAL_HANDOVER_POS, NOMINAL_HANDOVER_YAW)
    T_ho_nom_inv = np.linalg.inv(T_ho_nom)
    is_nominal_ho = bool(
        get_active_arm_layout() == DEFAULT_ARM_LAYOUT_PRESET
        and np.allclose(scene.handover_pos, NOMINAL_HANDOVER_POS, atol=1e-9)
        and abs(float(scene.handover_yaw) - float(NOMINAL_HANDOVER_YAW)) <= 1e-9
    )
    q_l_ho_shared = _adapt_h1_handover_pose(_Q_H1_L_HO, "left", T_ho_cube, T_ho_nom_inv, is_nominal_ho)

    anchor_map: dict[str, np.ndarray] = {
        "cube": scene.T_world_cube(),
        "handover_cube": T_ho_cube,
        "basket": scene.T_world_basket(),
        "home": np.eye(4, dtype=np.float64),
    }

    want_pickup_corr = scene.demo_category in ("cat2_pickup_corr", "cat4_dual_corr")
    want_handover_corr = scene.demo_category in ("cat3_handover_corr", "cat4_dual_corr")

    adapted: dict[str, AdaptedSkill] = {}
    for name, tmpl in library.items():
        gripper_wps = tmpl.gripper_seq.copy()
        dwell_wps = tmpl.dwell_ticks_seq.copy()
        carry_wps = tmpl.carrying_cube_seq.copy()
        roles = tmpl.handover_roles
        tags = tmpl.event_tags

        if name == "left_pickup_cube":
            q_waypoints = _adapt_left_pickup_symmetric(
                tmpl, scene, max_grasp_abs_j4_rad=max_grasp_abs_j4_rad, home_pose_preset=active_home_pose
            )
            if trim_q_via_wait:
                dwell_wps = np.array([3.0, 5.0, _LEFT_GRASP_LOCK_DWELL_STEPS, 6.0], dtype=np.float64)
            else:
                # Preserves m12's exact proven pickup dwells (6, 6, 10, 12) for both default and trim_safe_handover_only
                dwell_wps = np.array(
                    [
                        _LEFT_PREGRASP_SETTLE_STEPS,
                        _LEFT_GRASP_OPEN_SETTLE_STEPS,
                        _LEFT_GRASP_LOCK_DWELL_STEPS,
                        _LEFT_POSTLIFT_HOLD_STEPS,
                    ],
                    dtype=np.float64,
                )
            if want_pickup_corr:
                q_corr = _build_cat2_pickup_correction_waypoints(
                    q_waypoints[0], scene, max_grasp_abs_j4_rad=max_grasp_abs_j4_rad
                )
                q_waypoints = np.vstack([q_corr, q_waypoints])
                gripper_wps = np.concatenate([[GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD], gripper_wps])
                corr_dwells = [3.0, 1.0, 0.0] if trim_safe_handover_only else [4.0, 2.0, 2.0]
                dwell_wps = np.concatenate([corr_dwells, dwell_wps])
                carry_wps = np.concatenate([[False, False, False], carry_wps])
                roles = ("none", "none", "none") + roles
                tags = ("left_pickup_miss", "left_pickup_retract", "") + tags
            elif scene.template_style == "recovery":
                fk_pre = forward_kinematics(q_waypoints[0], "left")
                T_rec = fk_pre.T_tcp.copy()
                T_rec[0, 3] += 0.006
                T_rec[2, 3] += 0.015
                q_rec = solve_ik_5dof(T_rec, q_waypoints[0], arm="left", min_tcp_z=0.0090, max_iters=60)
                fk_rec = forward_kinematics(q_rec, "left")
                obs_ok = (
                    not scene.distractors
                    or arm_to_distractors_clearance(
                        fk_rec, scene.distractors, gripper_q=GRIPPER_OPEN_RAD, carrying_cube=False
                    )
                    >= DISTRACTOR_SAFETY_MARGIN_M
                )
                rec_roll_lim = 0.82 if max_grasp_abs_j4_rad is None else min(0.82, float(max_grasp_abs_j4_rad))
                if (
                    obs_ok
                    and float(np.max(np.abs(q_rec[4]))) <= rec_roll_lim
                    and gripper_table_clearance(fk_rec, GRIPPER_OPEN_RAD) >= GRIPPER_TABLE_MIN_Z_M
                    and camera_table_clearance(fk_rec) >= WRIST_CAMERA_TABLE_MIN_Z_M
                    and camera_to_cube_clearance(fk_rec, scene.T_world_cube()) >= CAMERA_CUBE_MIN_CLEARANCE_M
                    and bool(np.all(q_rec >= SINGLE_ARM_SOFT_MIN_RAD - 1e-6))
                    and bool(np.all(q_rec <= SINGLE_ARM_SOFT_MAX_RAD + 1e-6))
                ):
                    q_waypoints = np.vstack([q_rec, q_waypoints])
                    gripper_wps = np.concatenate([[GRIPPER_OPEN_RAD], gripper_wps])
                    dwell_wps = np.concatenate([[2.0], dwell_wps])
                    carry_wps = np.concatenate([[False], carry_wps])
                    roles = ("none",) + roles
                    tags = ("",) + tags
        elif name == "left_lift_to_handover":
            q_mid = _adapt_h1_handover_pose(_Q_H1_L_MID, "left", T_ho_cube, T_ho_nom_inv, is_nominal_ho)
            q_ho = q_l_ho_shared.copy()
            q_waypoints = np.vstack([q_mid, q_ho])
            ho_dwell = 3.0 if trim_handover_and_right else _LEFT_HO_ARRIVAL_SETTLE_STEPS
            dwell_wps = np.array([0.0, ho_dwell], dtype=np.float64)
        elif name == "right_handover_grasp":
            q_via = _adapt_h1_handover_pose(_Q_H1_R_VIA, "right", T_ho_cube, T_ho_nom_inv, is_nominal_ho)
            q_pre = _adapt_h1_handover_pose(_Q_H1_R_PRE, "right", T_ho_cube, T_ho_nom_inv, is_nominal_ho)
            q_grasp = _adapt_h1_handover_pose(_Q_H1_R_GRASP, "right", T_ho_cube, T_ho_nom_inv, is_nominal_ho)
            r_pre_dwell = 2.0 if trim_handover_and_right else _RIGHT_PREAPPROACH_SETTLE_STEPS
            r_open_dwell = 4.0 if trim_handover_and_right else _RIGHT_GRASP_OPEN_SETTLE_STEPS
            r_solo_dwell = 64.0 if trim_handover_and_right else _RIGHT_RECEIVER_SOLO_HOLD_STEPS
            if want_handover_corr:
                q_ho_corr = _build_cat3_handover_correction_waypoints(
                    q_via, q_pre, q_grasp, q_l_ho_shared, T_ho_cube, scene
                )
                q_waypoints = np.vstack([q_via, q_ho_corr, q_pre, q_grasp, q_grasp, q_grasp])
                gripper_wps = np.array(
                    [
                        GRIPPER_OPEN_RAD,
                        GRIPPER_OPEN_RAD,
                        GRIPPER_OPEN_RAD,
                        GRIPPER_OPEN_RAD,
                        GRIPPER_OPEN_RAD,
                        GRIPPER_OPEN_RAD,
                        RIGHT_PRELOAD_LOCK_RAD,
                        RIGHT_GRASP_TIGHT_RAD,
                    ],
                    dtype=np.float64,
                )
                ho_corr_dwells = (2.0, 1.0, 1.0) if trim_safe_handover_only else (5.0, 4.0, 2.0)
                dwell_wps = np.array(
                    [
                        0.0,
                        ho_corr_dwells[0],
                        ho_corr_dwells[1],
                        ho_corr_dwells[2],
                        r_pre_dwell,
                        r_open_dwell,
                        _RIGHT_BILATERAL_DUAL_HOLD_STEPS,
                        r_solo_dwell,
                    ],
                    dtype=np.float64,
                )
                carry_wps = np.array([False, False, False, False, False, False, True, True], dtype=bool)
                roles = ("none", "cograsp", "cograsp", "cograsp", "cograsp", "cograsp", "cograsp", "cograsp")
                tags = (
                    "right_pre_stage",
                    "right_handover_miss",
                    "right_handover_backoff",
                    "right_handover_recenter",
                    "",
                    "",
                    "right_grasp_preload_locked",
                    "right_handover_hold_end",
                )
            else:
                q_waypoints = np.vstack([q_via, q_pre, q_grasp, q_grasp, q_grasp])
                dwell_wps = np.array(
                    [
                        0.0,
                        r_pre_dwell,
                        r_open_dwell,
                        _RIGHT_BILATERAL_DUAL_HOLD_STEPS,
                        r_solo_dwell,
                    ],
                    dtype=np.float64,
                )
        elif name == "left_release_retreat":
            q_ho = q_l_ho_shared.copy()
            q_down = _adapt_h1_handover_pose(_Q_H1_L_DOWN, "left", T_ho_cube, T_ho_nom_inv, is_nominal_ho)
            q_back = _adapt_h1_handover_pose(_Q_H1_L_BACK, "left", T_ho_cube, T_ho_nom_inv, is_nominal_ho)
            q_waypoints = np.vstack([q_ho, q_down, q_back])
            gripper_wps = np.array([GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD], dtype=np.float64)
            dwell_wps = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            carry_wps = np.array([False, False, False], dtype=bool)
            roles = ("hold", "hold", "none")
            tags = ("left_release_done", "", "left_retreat_clear")
        elif tmpl.anchor_type == "home":
            q_waypoints = np.clip(tmpl.seed_q_seq, SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)
            if name == "right_retreat_home" and len(dwell_wps) == 2:
                # 58 + 1 + 5 settle = 64 control steps = 192 > 180 physics ticks for 3.0s placement dwell
                r_home_dwell = 58.0 if trim_safe_handover_only else _RIGHT_HOME_PLACEMENT_HOLD_STEPS
                if active_home_pose != HOME_POSE_PRESET_ZERO:
                    q_home_r = home_pose_q5(active_home_pose, "right")
                    q_via = home_pose_unfold_via_q5(active_home_pose)
                    ret_jaw = home_pose_return_jaw_rad(active_home_pose)
                    q_lift_safe = q_waypoints[0].copy()
                    if q_via is not None:
                        q_waypoints = np.vstack([q_lift_safe, q_via, q_home_r, q_home_r, q_home_r])
                        gripper_wps = np.array(
                            [GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, GRIPPER_OPEN_RAD, ret_jaw, ret_jaw],
                            dtype=np.float64,
                        )
                        dwell_wps = np.array([0.0, 0.0, 0.0, 0.0, r_home_dwell], dtype=np.float64)
                        carry_wps = np.zeros(5, dtype=bool)
                        roles = ("none", "none", "none", "none", "none")
                        tags = ("", "", "", "", "right_home")
                    else:
                        q_waypoints = np.vstack([q_lift_safe, q_home_r, q_home_r])
                        gripper_wps = np.array([GRIPPER_OPEN_RAD, ret_jaw, ret_jaw], dtype=np.float64)
                        dwell_wps = np.array([0.0, 0.0, r_home_dwell], dtype=np.float64)
                        carry_wps = np.zeros(3, dtype=bool)
                        roles = ("none", "none", "none")
                        tags = ("", "", "right_home")
                else:
                    dwell_wps = np.array([0.0, r_home_dwell], dtype=np.float64)
        else:
            K = len(tmpl.seed_q_seq)
            q_waypoints = np.empty((K, 5), dtype=np.float64)
            T_world_anchor = anchor_map[tmpl.anchor_type]
            for k in range(K):
                if k > 0 and np.allclose(tmpl.seed_q_seq[k], tmpl.seed_q_seq[k - 1], atol=1e-9):
                    q_waypoints[k] = q_waypoints[k - 1]
                    continue
                T_world_tcp_new = T_world_anchor @ tmpl.T_anchor_to_tcp_seq[k]
                q_waypoints[k] = _solve_waypoint_ik(
                    T_world_tcp_new,
                    tmpl.seed_q_seq[k],
                    arm=tmpl.arm,
                    handover_cube_T=None,
                )
            if name == "right_place_in_basket" and len(dwell_wps) == 4:
                r_bask_rel = 3.0 if trim_safe_handover_only else _RIGHT_BASKET_RELEASE_DWELL_STEPS
                dwell_wps = np.array(
                    [
                        2.0 if trim_handover_and_right else _RIGHT_PREBASKET_SETTLE_STEPS,
                        2.0 if trim_handover_and_right else _RIGHT_BASKET_PREOPEN_SETTLE_STEPS,
                        r_bask_rel,
                        0.0,
                    ],
                    dtype=np.float64,
                )

        for k in range(len(q_waypoints)):
            _verify_waypoint_safety(
                name,
                k,
                q_waypoints[k],
                float(gripper_wps[k]),
                tmpl.arm,
                tmpl.anchor_type,
                scene,
            )

        adapted[name] = AdaptedSkill(
            name=tmpl.name,
            arm=tmpl.arm,
            q_waypoints=q_waypoints,
            gripper_waypoints=gripper_wps,
            dwell_ticks=dwell_wps,
            carrying_cube=carry_wps,
            handover_roles=roles,
            event_tags=tags,
        )

    return adapted
