"""Pure-CPU full-workspace reachable-envelope sampler for ScheduleGen.

Loads the verified full left-arm reachable convex hull from
``so101_left_workspace_envelope.json`` (read-only from
``legacy-project``), stratifies spawns across the whole
``48 cm x 34.5 cm`` table (``X in [-510, -30] mm``, ``Y in [-340, +5] mm``,
``yaw in [-90, +90] deg``), balances all 8 compass sectors, enforces strict
disjointness against BOTH ``eval_seeds_lock.json`` and
``val_workspace_edge_20.json``, and verifies 4 valid non-red distractors per
sampled pose when ``scene_profile == "cluttered_room_v1"``.

Zero ``torch`` or ``pyarrow`` imports.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bimanual_so101.schedulegen.arm_layouts import (
    DEFAULT_ARM_LAYOUT_PRESET,
    arm_layout_distractor_exclusions,
    validate_arm_layout_preset,
)
from bimanual_so101.schedulegen.cluttered_room_dr import (
    SCENE_PROFILE_CLUTTERED,
    sample_cluttered_room_dr,
)
from bimanual_so101.schedulegen.contracts import (
    DEFAULT_SPATIAL_MIX_PRESET,
    SPATIAL_MIX_PRESETS,
    SpatialMixPreset,
)

DEFAULT_WORKSPACE_ENVELOPE_JSON: Path = Path("outputs/validation/workspace_envelope.json")
DEFAULT_VAL_EDGE_MANIFEST_JSON: Path = Path("configs/val_workspace_edge_20.json")
from bimanual_so101.core.paths import SEED_SPLITS_JSON_PATH as DEFAULT_EVAL_SEEDS_LOCK_JSON

NOMINAL_USD_XY_M: tuple[float, float] = (-0.34, -0.04)
LEFT_BASE_USD_XY_M: tuple[float, float] = (-0.25, -0.30)
RIGHT_BASE_USD_XY_M: tuple[float, float] = (0.25, -0.30)
CUBE_SPAWN_Z_M: float = 0.025

TABLE_SAFE_X_RANGE_M: tuple[float, float] = (-0.5697, 0.5697)
TABLE_SAFE_Y_RANGE_M: tuple[float, float] = (-0.3697, 0.3697)
BASKET_EXCL_X_M: tuple[float, float] = (0.24, 0.44)
BASKET_EXCL_Y_M: tuple[float, float] = (-0.14, 0.06)
LEFT_BASE_MIN_RADIUS_M: float = 0.105
RIGHT_BASE_MIN_RADIUS_M: float = 0.105

COMPASS_8_DIRS: tuple[tuple[str, float], ...] = (
    ("E", 0.0),
    ("NE", 45.0),
    ("N", 90.0),
    ("NW", 135.0),
    ("W", 180.0),
    ("SW", 225.0),
    ("S", 270.0),
    ("SE", 315.0),
)

UNIFIED_4CAT_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("cat1_normal", 368),
    ("cat2_pickup_corr", 72),
    ("cat3_handover_corr", 36),
    ("cat4_dual_corr", 36),
)
PREVIEW_4EP_CATEGORIES: tuple[str, ...] = (
    "cat1_normal",
    "cat1_normal",
    "cat2_pickup_corr",
    "cat4_dual_corr",
)
PREVIEW_4EP_TIERS: tuple[str, ...] = (
    "near_nominal",
    "val_random_box",
    "wide_hull",
    "val_random_box",
)


def allocate_unified_4cat_counts(
    num_episodes: int,
    *,
    preview_4ep: bool = False,
) -> dict[str, int]:
    """Allocate exact canonical 4-category episode counts.

    - ``preview_4ep=True`` or ``num_episodes == 4``: exact
      ``{cat1_normal: 2, cat2_pickup_corr: 1, cat3_handover_corr: 0, cat4_dual_corr: 1}``.
    - ``num_episodes == 512``: exact
      ``{cat1_normal: 368, cat2_pickup_corr: 72, cat3_handover_corr: 36, cat4_dual_corr: 36}``.
    - Any other ``num_episodes >= 1``: deterministic largest-remainder proportional scaling.
    """
    n_eps = int(num_episodes)
    if n_eps <= 0:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")
    if preview_4ep and n_eps != 4:
        raise ValueError(f"preview_4ep requires num_episodes == 4, got {num_episodes}")
    if preview_4ep or n_eps == 4:
        return {
            "cat1_normal": 2,
            "cat2_pickup_corr": 1,
            "cat3_handover_corr": 0,
            "cat4_dual_corr": 1,
        }

    total_w = sum(w for _, w in UNIFIED_4CAT_WEIGHTS)
    raw = [(cat, (n_eps * w) / total_w) for cat, w in UNIFIED_4CAT_WEIGHTS]
    counts = {cat: int(math.floor(val)) for cat, val in raw}
    rem = n_eps - sum(counts.values())
    if rem > 0:
        order = sorted(
            range(len(raw)),
            key=lambda idx: (-(raw[idx][1] - math.floor(raw[idx][1])), idx),
        )
        for idx in order[:rem]:
            counts[raw[idx][0]] += 1
    return counts


def assign_unified_4cat_categories(
    tiers: Sequence[str],
    *,
    preview_4ep: bool = False,
) -> list[str]:
    """Assign canonical 4-category labels stratified evenly across spatial tiers.

    Guarantees exact global counts from :func:`allocate_unified_4cat_counts`, dense
    nominal ``<= 5.5 mm`` coverage across every category (for ``512`` episodes:
    exact ``92/18/9/9`` in ``near_nominal``, ``184/36/18/18`` in ``val_random_box``,
    ``92/18/9/9`` in ``wide_hull``), and ``cat1_normal`` on episode 0 (exact nominal).
    """
    n_eps = len(tiers)
    if n_eps <= 0:
        return []
    if preview_4ep and n_eps != 4:
        raise ValueError(f"preview_4ep requires len(tiers) == 4, got {n_eps}")
    if preview_4ep or n_eps == 4:
        return list(PREVIEW_4EP_CATEGORIES)

    global_counts = allocate_unified_4cat_counts(n_eps, preview_4ep=False)
    cats_order = tuple(cat for cat, _ in UNIFIED_4CAT_WEIGHTS)

    # Group indices by tier preserving encounter order (tiers[0] is first so episode 0 gets cat1_normal)
    tier_order: list[str] = []
    tier_indices: dict[str, list[int]] = {}
    for idx, t in enumerate(tiers):
        ts = str(t)
        if ts not in tier_indices:
            tier_order.append(ts)
            tier_indices[ts] = []
        tier_indices[ts].append(idx)
    ordered_idxs = [idx for t in tier_order for idx in tier_indices[t]]

    # Build a Bresenham-uniform category stream with exact global_counts so every contiguous
    # tier block (near_nominal / val_random_box / wide_hull) gets exact proportional category shares.
    rem_counts = dict(global_counts)
    targets = {c: global_counts[c] / n_eps for c in cats_order}
    placed = {c: 0 for c in cats_order}
    stream: list[str] = []
    for k in range(n_eps):
        if k == 0 and rem_counts["cat1_normal"] > 0:
            best = "cat1_normal"
        else:
            cands = [c for c in cats_order if rem_counts[c] > 0]
            best = max(
                cands,
                key=lambda c: ((k + 1) * targets[c] - placed[c], rem_counts[c], -cats_order.index(c)),
            )
        stream.append(best)
        rem_counts[best] -= 1
        placed[best] += 1

    out = [""] * n_eps
    for pos, orig_idx in enumerate(ordered_idxs):
        out[orig_idx] = stream[pos]
    return out


def _angular_diff_deg(a_deg: float, b_deg: float) -> float:
    return abs((float(a_deg) - float(b_deg) + 180.0) % 360.0 - 180.0)


def compass_sector_8(dx_m: float, dy_m: float) -> str:
    """Map ``(dx_m, dy_m)`` relative to nominal cube XY to nearest 8-wind compass sector."""
    if math.hypot(float(dx_m), float(dy_m)) < 1e-6:
        return "CENTER"
    ang = math.degrees(math.atan2(float(dy_m), float(dx_m))) % 360.0
    idx = int((ang + 22.5) // 45.0) % 8
    return COMPASS_8_DIRS[idx][0]


def load_reserved_seeds_all(
    lock_path: str | Path = DEFAULT_EVAL_SEEDS_LOCK_JSON,
    val_edge_path: str | Path = DEFAULT_VAL_EDGE_MANIFEST_JSON,
) -> set[int]:
    """Union ALL reserved val/holdout seeds from ``eval_seeds_lock.json`` and ``val_workspace_edge_20.json``."""
    reserved: set[int] = set()
    lp = Path(lock_path)
    if lp.is_file():
        data = json.loads(lp.read_text(encoding="utf-8"))
        for name, spec in (data.get("pools") or {}).items():
            if name == "train_curriculum":
                continue
            if isinstance(spec, list):
                reserved.update(int(s) for s in spec)
            elif isinstance(spec, Mapping):
                if "seeds" in spec:
                    reserved.update(int(s) for s in spec["seeds"])
                elif "start" in spec and "end_inclusive" in spec:
                    reserved.update(range(int(spec["start"]), int(spec["end_inclusive"]) + 1))

    vp = Path(val_edge_path)
    if vp.is_file():
        vdata = json.loads(vp.read_text(encoding="utf-8"))
        sr = vdata.get("seed_range")
        if isinstance(sr, list) and len(sr) == 2:
            reserved.update(range(int(sr[0]), int(sr[1]) + 1))
        for item in vdata.get("items") or ():
            if isinstance(item, Mapping) and "seed" in item:
                reserved.add(int(item["seed"]))
    return reserved


def load_forbidden_poses(
    lock_path: str | Path = DEFAULT_EVAL_SEEDS_LOCK_JSON,
    val_edge_path: str | Path = DEFAULT_VAL_EDGE_MANIFEST_JSON,
    *,
    include_nominal: bool = True,
) -> list[tuple[float, float, float]]:
    """Load reserved ``(x_m, y_m, yaw_deg)`` poses from locked nominal & edge-val manifests."""
    poses: list[tuple[float, float, float]] = []
    seen: set[tuple[float, float, float]] = set()

    def _add(x_m: float, y_m: float, yaw_deg: float) -> None:
        key = (round(float(x_m), 4), round(float(y_m), 4), round(float(yaw_deg), 2))
        if key not in seen:
            seen.add(key)
            poses.append(key)

    if include_nominal:
        _add(NOMINAL_USD_XY_M[0], NOMINAL_USD_XY_M[1], 0.0)
        lp = Path(lock_path)
        if lp.is_file():
            data = json.loads(lp.read_text(encoding="utf-8"))
            for spec_key in ("randomized_benchmark_spec", "nominal_jitter_benchmark_spec"):
                spec = data.get(spec_key)
                if isinstance(spec, Mapping):
                    nom = spec.get("nominal_cube_xyz_m")
                    if isinstance(nom, list) and len(nom) >= 2:
                        _add(float(nom[0]), float(nom[1]), 0.0)

    vp = Path(val_edge_path)
    if vp.is_file():
        vdata = json.loads(vp.read_text(encoding="utf-8"))
        for item in vdata.get("items") or ():
            if not isinstance(item, Mapping):
                continue
            cp = item.get("cube_pose_local_xyzw")
            if isinstance(cp, list) and len(cp) >= 2:
                px, py = float(cp[0]), float(cp[1])
                if not include_nominal and math.hypot(px - NOMINAL_USD_XY_M[0], py - NOMINAL_USD_XY_M[1]) < 1e-3:
                    continue
                yaw = float(item.get("yaw_deg", math.degrees(2.0 * math.atan2(float(cp[5]), float(cp[6])))))
                _add(px, py, yaw)
            elif "x_m" in item and "y_m" in item:
                px, py = float(item["x_m"]), float(item["y_m"])
                if not include_nominal and math.hypot(px - NOMINAL_USD_XY_M[0], py - NOMINAL_USD_XY_M[1]) < 1e-3:
                    continue
                _add(px, py, float(item.get("yaw_deg", 0.0)))
    return poses


def point_in_convex_hull_2d(
    x_mm: float,
    y_mm: float,
    hull_verts_mm: Sequence[Sequence[float]],
    *,
    tol_mm: float = 0.05,
) -> bool:
    """Exact cross-product half-space test (works for both CCW and CW hull winding)."""
    n = len(hull_verts_mm)
    if n < 3:
        return False
    pos = False
    neg = False
    for i in range(n):
        x1, y1 = float(hull_verts_mm[i][0]), float(hull_verts_mm[i][1])
        x2, y2 = float(hull_verts_mm[(i + 1) % n][0]), float(hull_verts_mm[(i + 1) % n][1])
        edge_len = math.hypot(x2 - x1, y2 - y1)
        if edge_len <= 1e-12:
            continue
        signed_dist = ((x2 - x1) * (y_mm - y1) - (y2 - y1) * (x_mm - x1)) / edge_len
        if signed_dist > tol_mm:
            pos = True
        elif signed_dist < -tol_mm:
            neg = True
        if pos and neg:
            return False
    return True


_HUMANOID_SECTOR_MAX_RADIUS_M: dict[str, float] = {
    "E": 0.055,
    "NE": 0.115,
    "N": 0.105,
    "NW": 0.115,
    "W": 0.065,
    "SW": 0.065,
    "S": 0.075,
    "SE": 0.048,
}
_NONDEFAULT_TABLETOP_MAX_LEFT_BASE_REACH_M: float = 0.31


def _clip_point_for_arm_layout(
    x_m: float,
    y_m: float,
    sector: str,
    arm_layout_preset: str,
) -> tuple[float, float]:
    """Keep sampled hull anchors inside the layout's reachable left-arm footprint (no-op for default)."""
    if arm_layout_preset == DEFAULT_ARM_LAYOUT_PRESET:
        return (x_m, y_m)
    nom_x, nom_y = NOMINAL_USD_XY_M
    if arm_layout_preset == "humanoid_shoulder_v1":
        cap = _HUMANOID_SECTOR_MAX_RADIUS_M.get(sector, 0.055)
        vx, vy = x_m - nom_x, y_m - nom_y
        d = math.hypot(vx, vy)
        if d > cap and d > 1e-9:
            s = cap / d
            return (nom_x + s * vx, nom_y + s * vy)
        return (x_m, y_m)
    excl = arm_layout_distractor_exclusions(arm_layout_preset)
    bx, by = float(excl["left_base_xy_m"][0]), float(excl["left_base_xy_m"][1])
    if math.hypot(x_m - bx, y_m - by) <= _NONDEFAULT_TABLETOP_MAX_LEFT_BASE_REACH_M:
        return (x_m, y_m)
    # Binary-search along ray from nominal so point stays within left-base reach
    vx, vy = x_m - nom_x, y_m - nom_y
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if math.hypot((nom_x + mid * vx) - bx, (nom_y + mid * vy) - by) <= _NONDEFAULT_TABLETOP_MAX_LEFT_BASE_REACH_M:
            lo = mid
        else:
            hi = mid
    return (nom_x + lo * vx, nom_y + lo * vy)


def _clip_sector_anchors_for_arm_layout(
    anchors_by_sector: dict[str, tuple[float, float, float]],
    far_cells_by_sector: dict[str, list[tuple[float, float, float]]],
    arm_layout_preset: str,
) -> None:
    if arm_layout_preset == DEFAULT_ARM_LAYOUT_PRESET:
        return
    for sec, (ax, ay, ayaw) in list(anchors_by_sector.items()):
        cx, cy = _clip_point_for_arm_layout(ax, ay, sec, arm_layout_preset)
        anchors_by_sector[sec] = (cx, cy, ayaw)
    for sec, cells in far_cells_by_sector.items():
        far_cells_by_sector[sec] = [
            (*_clip_point_for_arm_layout(x, y, sec, arm_layout_preset), yaw) for (x, y, yaw) in cells
        ]


def _sample_cluttered_room_dr_for_layout(
    seed: int,
    cube_xy_usd: tuple[float, float],
    *,
    scene_profile: str,
    arm_layout_preset: str,
) -> dict[str, Any]:
    return sample_cluttered_room_dr(
        seed,
        cube_xy_usd,
        scene_profile=scene_profile,
        arm_layout_preset=arm_layout_preset,
    )


def _is_valid_table_xy(
    x_m: float,
    y_m: float,
    *,
    arm_layout_preset: str = DEFAULT_ARM_LAYOUT_PRESET,
) -> bool:
    if x_m < TABLE_SAFE_X_RANGE_M[0] or x_m > TABLE_SAFE_X_RANGE_M[1]:
        return False
    if y_m < TABLE_SAFE_Y_RANGE_M[0] or y_m > TABLE_SAFE_Y_RANGE_M[1]:
        return False
    if BASKET_EXCL_X_M[0] <= x_m <= BASKET_EXCL_X_M[1] and BASKET_EXCL_Y_M[0] <= y_m <= BASKET_EXCL_Y_M[1]:
        return False
    layout = validate_arm_layout_preset(arm_layout_preset)
    if layout == DEFAULT_ARM_LAYOUT_PRESET:
        left_xy = LEFT_BASE_USD_XY_M
        right_xy = RIGHT_BASE_USD_XY_M
    else:
        excl = arm_layout_distractor_exclusions(layout)
        left_xy = (float(excl["left_base_xy_m"][0]), float(excl["left_base_xy_m"][1]))
        right_xy = (float(excl["right_base_xy_m"][0]), float(excl["right_base_xy_m"][1]))
    if math.hypot(x_m - left_xy[0], y_m - left_xy[1]) < LEFT_BASE_MIN_RADIUS_M:
        return False
    if math.hypot(x_m - right_xy[0], y_m - right_xy[1]) < RIGHT_BASE_MIN_RADIUS_M:
        return False
    return True


def _is_disjoint(
    x_m: float,
    y_m: float,
    yaw_deg: float,
    forbidden: Sequence[tuple[float, float, float]],
    used: Sequence[tuple[float, float, float]],
    *,
    forb_xy_mm: float = 4.0,
    forb_yaw_deg: float = 5.0,
    used_xy_mm: float = 2.5,
    used_yaw_deg: float = 2.5,
) -> bool:
    for fx, fy, fyaw in forbidden:
        d_mm = math.hypot((x_m - fx) * 1000.0, (y_m - fy) * 1000.0)
        if forb_xy_mm > 0.0:
            if d_mm < forb_xy_mm:
                return False
            if d_mm < max(forb_xy_mm + 1.0, 5.0) and _angular_diff_deg(yaw_deg, fyaw) < forb_yaw_deg:
                return False
        else:
            if d_mm < 0.5 and _angular_diff_deg(yaw_deg, fyaw) < 1.0:
                return False
    for ux, uy, uyaw in used:
        d_mm = math.hypot((x_m - ux) * 1000.0, (y_m - uy) * 1000.0)
        if d_mm < used_xy_mm and _angular_diff_deg(yaw_deg, uyaw) < used_yaw_deg:
            return False
    return True


def _build_balanced_cluttered_v2_tiers(n_eps: int) -> list[str]:
    """Build exact 25% near_nominal, 50% val_random_box, 25% wide_hull tier order.

    For ``n_eps >= 3``, the first 3 entries are always
    ``["near_nominal", "val_random_box", "wide_hull"]`` so any preview batch
    covers exact nominal center, the val_random_20 box, and the wider hull.
    """
    if n_eps == 1:
        return ["near_nominal"]
    if n_eps == 2:
        return ["near_nominal", "val_random_box"]
    if n_eps == 3:
        return ["near_nominal", "val_random_box", "wide_hull"]

    n_near = max(1, int(round(0.25 * n_eps)))
    n_wide = max(1, int(round(0.25 * n_eps)))
    n_box = max(0, n_eps - n_near - n_wide)
    if n_box == 0:
        n_box = 1
        if n_near >= n_wide:
            n_near -= 1
        else:
            n_wide -= 1

    seq = ["near_nominal", "val_random_box", "wide_hull"]
    counts = {
        "near_nominal": n_near - 1,
        "val_random_box": n_box - 1,
        "wide_hull": n_wide - 1,
    }
    rem = n_eps - 3
    if rem <= 0:
        return seq
    targets = {k: counts[k] / rem for k in counts}
    placed = {k: 0 for k in counts}
    order = ("val_random_box", "near_nominal", "wide_hull")
    for k in range(rem):
        cands = [t for t in order if counts[t] > 0]
        best = max(cands, key=lambda t: ((k + 1) * targets[t] - placed[t], counts[t]))
        seq.append(best)
        counts[best] -= 1
        placed[best] += 1
    return seq


def _build_tier_sequence(
    n_eps: int,
    core_fraction: float,
    mid_fraction: float,
) -> list[str]:
    """Interleave ``far_horizon``, ``mid_workspace``, and ``core`` evenly across episode order."""
    n_core = int(round(float(core_fraction) * n_eps)) if float(core_fraction) > 0.0 else 0
    if float(core_fraction) > 0.0 and n_eps >= 4 and n_core == 0:
        n_core = 1
    n_core = min(n_core, n_eps)
    n_mid = min(int(round(float(mid_fraction) * n_eps)), max(0, n_eps - n_core))
    n_far = max(0, n_eps - n_core - n_mid)

    # Interleave deterministically using Bresenham-like cumulative ratios so every
    # 4-episode category slice receives a representative mix of far/mid/(core).
    counts = {"far_horizon": n_far, "mid_workspace": n_mid, "core": n_core}
    targets = {"far_horizon": n_far / n_eps, "mid_workspace": n_mid / n_eps, "core": n_core / n_eps}
    placed = {"far_horizon": 0, "mid_workspace": 0, "core": 0}
    seq: list[str] = []
    for k in range(n_eps):
        cands = [t for t in ("far_horizon", "mid_workspace", "core") if counts[t] > 0]
        best = max(cands, key=lambda t: ((k + 1) * targets[t] - placed[t], counts[t]))
        seq.append(best)
        counts[best] -= 1
        placed[best] += 1
    return seq


def _build_sector_sequence(n_non_core: int) -> list[str]:
    """Cycle through all 8 compass sectors in balanced order (cardinal + diagonal spread)."""
    order = ("E", "SW", "N", "SE", "W", "NE", "S", "NW")
    return [order[i % len(order)] for i in range(n_non_core)]


def sample_workspace_envelope_poses(
    num_episodes: int,
    *,
    seed_start: int = 49500,
    envelope_path: str | Path | None = None,
    lock_path: str | Path | None = None,
    val_edge_path: str | Path | None = None,
    scene_profile: str = SCENE_PROFILE_CLUTTERED,
    core_fraction: float = 0.15,
    mid_fraction: float = 0.40,
    reserved_seeds: set[int] | None = None,
    spatial_mix: SpatialMixPreset = DEFAULT_SPATIAL_MIX_PRESET,
    forb_xy_mm: float | None = None,
    exclude_nominal_pose: bool | None = None,
    arm_layout_preset: str = DEFAULT_ARM_LAYOUT_PRESET,
) -> list[dict[str, Any]]:
    """Sample stratified full-workspace poses inside ``so101_left_workspace_envelope.json``."""
    layout_name = validate_arm_layout_preset(arm_layout_preset)
    n_eps = int(num_episodes)
    if n_eps <= 0:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")
    if spatial_mix not in SPATIAL_MIX_PRESETS:
        raise ValueError(f"Unsupported spatial_mix: {spatial_mix!r}; expected one of {SPATIAL_MIX_PRESETS}")

    is_balanced_v2 = spatial_mix == "balanced_cluttered_v2"
    eff_excl_nom = (not is_balanced_v2) if exclude_nominal_pose is None else bool(exclude_nominal_pose)
    eff_forb_xy = 4.0 if forb_xy_mm is None else float(forb_xy_mm)
    if eff_forb_xy < 0.0:
        raise ValueError(f"forb_xy_mm must be >= 0.0, got {eff_forb_xy}")

    env_p = Path(envelope_path) if envelope_path is not None else DEFAULT_WORKSPACE_ENVELOPE_JSON
    lock_p = Path(lock_path) if lock_path is not None else DEFAULT_EVAL_SEEDS_LOCK_JSON
    val_p = Path(val_edge_path) if val_edge_path is not None else DEFAULT_VAL_EDGE_MANIFEST_JSON
    if not env_p.is_file():
        raise FileNotFoundError(f"Missing workspace envelope JSON: {env_p}")

    envelope = json.loads(env_p.read_text(encoding="utf-8"))
    hull_verts_mm = [[float(v[0]), float(v[1])] for v in envelope["convex_hull_vertices_mm"]]
    yaw_env = envelope.get("yaw_envelope_deg", {})
    yaw_min = float(yaw_env.get("global_yaw_min_deg", -90.0))
    yaw_max = float(yaw_env.get("global_yaw_max_deg", 90.0))

    comp_bounds_raw = envelope.get("compass_boundaries") or {}
    anchors_by_sector: dict[str, tuple[float, float, float]] = {}
    for sector, _ang in COMPASS_8_DIRS:
        cb = comp_bounds_raw.get(sector)
        if isinstance(cb, Mapping):
            anchors_by_sector[sector] = (float(cb["x_m"]), float(cb["y_m"]), float(cb.get("yaw_deg", 0.0)))

    # Add extra verified cells per sector so far-horizon spans the full hull
    far_cells_by_sector: dict[str, list[tuple[float, float, float]]] = {s: [] for s, _ in COMPASS_8_DIRS}
    for s, triple in anchors_by_sector.items():
        far_cells_by_sector[s].append(triple)
    for cell in envelope.get("verified_cells") or ():
        s = str(cell.get("compass_from_nominal") or "")
        if s in far_cells_by_sector and cell.get("tier") == "horizon_edge_cases":
            far_cells_by_sector[s].append(
                (float(cell["x_m"]), float(cell["y_m"]), float(cell.get("yaw_deg", 0.0)))
            )
    _clip_sector_anchors_for_arm_layout(anchors_by_sector, far_cells_by_sector, layout_name)

    reserved = (
        load_reserved_seeds_all(lock_p, val_p)
        if reserved_seeds is None
        else (set(int(s) for s in reserved_seeds) | load_reserved_seeds_all(lock_p, val_p))
    )
    forbidden = load_forbidden_poses(lock_p, val_p, include_nominal=eff_excl_nom)

    # Collect strictly disjoint training seeds
    seeds: list[int] = []
    cand_seed = int(seed_start)
    while len(seeds) < n_eps:
        if cand_seed not in reserved:
            seeds.append(cand_seed)
        cand_seed += 1

    if is_balanced_v2:
        tier_seq = _build_balanced_cluttered_v2_tiers(n_eps)
        n_non_core = sum(1 for t in tier_seq if t == "wide_hull")
    else:
        tier_seq = _build_tier_sequence(n_eps, core_fraction=core_fraction, mid_fraction=mid_fraction)
        n_non_core = sum(1 for t in tier_seq if t != "core")
    sector_seq = _build_sector_sequence(n_non_core)
    sec_cursor = 0
    far_idx = 0
    near_idx = 0
    box_idx = 0
    wide_idx = 0

    octants_8 = (
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (-1.0, -1.0, -1.0),
    )

    nom_x, nom_y = NOMINAL_USD_XY_M
    used_poses: list[tuple[float, float, float]] = []
    sector_angles = {s: math.radians(a) for s, a in COMPASS_8_DIRS}
    out: list[dict[str, Any]] = []

    for idx, (seed, tier) in enumerate(zip(seeds, tier_seq)):
        rng = np.random.default_rng(np.random.SeedSequence([abs(int(seed)) % (1 << 31), 0x5A01E17E]))
        is_exact_nom_slot = False
        wide_is_far = False
        used_xy_tol = 2.5
        used_yaw_tol = 2.5
        if tier in ("core", "near_nominal"):
            target_sector = "CENTER"
            if tier == "near_nominal":
                is_exact_nom_slot = (near_idx % 10 == 0)
                cur_near_idx = near_idx
                near_idx += 1
                used_xy_tol = 0.25
                used_yaw_tol = 0.25
            else:
                cur_near_idx = -1
        elif tier == "val_random_box":
            target_sector = "BOX"
            cur_box_idx = box_idx
            box_idx += 1
            used_xy_tol = 1.0
            used_yaw_tol = 1.5
        else:
            target_sector = sector_seq[sec_cursor]
            sec_cursor += 1
            if tier == "wide_hull":
                wide_is_far = (wide_idx % 2 == 0)
                wide_idx += 1
                if wide_is_far:
                    far_idx += 1
            elif tier == "far_horizon":
                wide_is_far = True
                far_idx += 1

        chosen: dict[str, Any] | None = None
        extreme_yaw_slot = wide_is_far and (far_idx % 2 == 1)

        for attempt in range(180):
            if tier == "core":
                min_r = 0.0055 if eff_excl_nom else 0.0
                rad_m = float(rng.uniform(min_r, 0.020))
                ang = float(rng.uniform(-math.pi, math.pi))
                x_m = nom_x + rad_m * math.cos(ang)
                y_m = nom_y + rad_m * math.sin(ang)
                yaw_deg = float(rng.uniform(-15.0, 15.0))
            elif tier == "near_nominal":
                if is_exact_nom_slot and attempt == 0:
                    x_m = nom_x
                    y_m = nom_y
                    yaw_deg = 0.0 if cur_near_idx == 0 else float(rng.uniform(-0.25, 0.25))
                else:
                    rad_m = 0.0055 * math.sqrt(float(rng.uniform(0.0, 1.0)))
                    ang = float(rng.uniform(-math.pi, math.pi))
                    x_m = nom_x + rad_m * math.cos(ang)
                    y_m = nom_y + rad_m * math.sin(ang)
                    yaw_deg = float(rng.uniform(-5.0, 5.0))
            elif tier == "val_random_box":
                sx, sy, syaw = octants_8[cur_box_idx % len(octants_8)]
                dx_b = sx * float(rng.uniform(0.002, 0.020))
                dy_b = sy * float(rng.uniform(0.002, 0.020))
                x_m = nom_x + dx_b
                y_m = nom_y + dy_b
                yaw_deg = syaw * float(rng.uniform(0.5, 15.0))
            elif tier == "mid_workspace" or (tier == "wide_hull" and not wide_is_far):
                ax, ay, ayaw = anchors_by_sector[target_sector]
                vx, vy = ax - nom_x, ay - nom_y
                dist_a = math.hypot(vx, vy)
                if dist_a < 0.055:
                    base_ang = sector_angles[target_sector] + float(rng.uniform(-0.26, 0.26))
                    r_lo = 0.030 if tier == "wide_hull" else 0.025
                    rad_m = float(rng.uniform(r_lo, 0.060))
                    x_m = nom_x + rad_m * math.cos(base_ang)
                    y_m = nom_y + rad_m * math.sin(base_ang)
                else:
                    alpha = float(rng.uniform(0.35, 0.72))
                    perp_x, perp_y = -vy / dist_a, vx / dist_a
                    lat_m = float(rng.uniform(-0.015, 0.015))
                    x_m = nom_x + alpha * vx + lat_m * perp_x
                    y_m = nom_y + alpha * vy + lat_m * perp_y
                yaw_deg = float(rng.uniform(-50.0, 50.0)) if attempt < 90 else float(ayaw + rng.uniform(-25.0, 25.0))
            else:
                cands = far_cells_by_sector[target_sector]
                ax, ay, ayaw = cands[attempt % len(cands)]
                vx, vy = ax - nom_x, ay - nom_y
                dist_a = math.hypot(vx, vy)
                if dist_a < 0.015:
                    base_ang = sector_angles[target_sector] + float(rng.uniform(-0.22, 0.22))
                    rad_m = float(rng.uniform(0.025, 0.045))
                    x_m = nom_x + rad_m * math.cos(base_ang)
                    y_m = nom_y + rad_m * math.sin(base_ang)
                else:
                    scale = float(rng.uniform(0.82, 0.985))
                    perp_x, perp_y = -vy / dist_a, vx / dist_a
                    lat_m = float(rng.uniform(-0.012, 0.012))
                    x_m = nom_x + scale * vx + lat_m * perp_x
                    y_m = nom_y + scale * vy + lat_m * perp_y
                if extreme_yaw_slot:
                    sign = -1.0 if ((far_idx // 2 + idx) % 2 == 0) else 1.0
                    yaw_deg = float(sign * rng.uniform(55.0, 90.0))
                else:
                    yaw_deg = float(rng.uniform(yaw_min, yaw_max))

            x_m = round(x_m, 4)
            y_m = round(y_m, 4)
            if tier == "val_random_box":
                x_m = round(max(nom_x - 0.020, min(nom_x + 0.020, x_m)), 4)
                y_m = round(max(nom_y - 0.020, min(nom_y + 0.020, y_m)), 4)
                yaw_deg = round(max(-15.0, min(15.0, yaw_deg)), 2)
            else:
                yaw_deg = round(max(yaw_min, min(yaw_max, yaw_deg)), 2)

            if not _is_valid_table_xy(x_m, y_m, arm_layout_preset=layout_name):
                continue
            if not point_in_convex_hull_2d(x_m * 1000.0, y_m * 1000.0, hull_verts_mm):
                continue
            if tier == "wide_hull" and attempt < 120:
                if max(abs(x_m - nom_x), abs(y_m - nom_y)) <= 0.020:
                    continue
            actual_sector = compass_sector_8(x_m - nom_x, y_m - nom_y)
            if tier in ("mid_workspace", "far_horizon", "wide_hull") and actual_sector != target_sector and attempt < 110:
                continue
            eff_used_xy = used_xy_tol if attempt < 140 else 0.05
            eff_used_yaw = used_yaw_tol if attempt < 140 else 0.05
            if not (is_exact_nom_slot and cur_near_idx == 0 and attempt == 0):
                if not _is_disjoint(
                    x_m,
                    y_m,
                    yaw_deg,
                    forbidden,
                    used_poses,
                    forb_xy_mm=eff_forb_xy,
                    used_xy_mm=eff_used_xy,
                    used_yaw_deg=eff_used_yaw,
                ):
                    continue
            elif eff_excl_nom or not _is_disjoint(
                x_m,
                y_m,
                yaw_deg,
                forbidden,
                (),
                forb_xy_mm=eff_forb_xy,
            ):
                continue

            try:
                dr_spec = _sample_cluttered_room_dr_for_layout(
                    seed, (x_m, y_m), scene_profile=scene_profile, arm_layout_preset=layout_name
                )
            except RuntimeError:
                continue

            dx_m = x_m - nom_x
            dy_m = y_m - nom_y
            yaw_rad = math.radians(yaw_deg)
            used_poses.append((x_m, y_m, yaw_deg))
            chosen = {
                "case_index": idx,
                "seed": int(seed),
                "arm_layout_preset": layout_name,
                "spatial_mix": str(spatial_mix),
                "tier": tier,
                "compass_sector": actual_sector,
                "x_m": float(x_m),
                "y_m": float(y_m),
                "x_mm": round(x_m * 1000.0, 2),
                "y_mm": round(y_m * 1000.0, 2),
                "dx_m": round(dx_m, 6),
                "dy_m": round(dy_m, 6),
                "yaw_deg": float(yaw_deg),
                "yaw_rad": float(yaw_rad),
                "dist_from_nominal_mm": round(math.hypot(dx_m, dy_m) * 1000.0, 2),
                "cube_pose_local_xyzw": [
                    float(x_m),
                    float(y_m),
                    CUBE_SPAWN_Z_M,
                    0.0,
                    0.0,
                    math.sin(0.5 * yaw_rad),
                    math.cos(0.5 * yaw_rad),
                ],
                "dr_spec": dr_spec,
            }
            break

        if chosen is None:
            raise RuntimeError(
                f"Failed to sample valid workspace_envelope pose for idx={idx}, seed={seed}, "
                f"tier={tier}, sector={target_sector}, spatial_mix={spatial_mix}"
            )
        out.append(chosen)

    return out


def sample_replacement_workspace_pose(
    *,
    case_index: int,
    seed: int,
    tier: str,
    target_sector: str,
    used_poses: Sequence[tuple[float, float, float]] = (),
    envelope_path: str | Path | None = None,
    lock_path: str | Path | None = None,
    val_edge_path: str | Path | None = None,
    scene_profile: str = SCENE_PROFILE_CLUTTERED,
    spatial_mix: SpatialMixPreset = DEFAULT_SPATIAL_MIX_PRESET,
    forb_xy_mm: float | None = None,
    exclude_nominal_pose: bool | None = None,
    wide_is_far: bool = False,
    octant_idx: int = 0,
    arm_layout_preset: str = DEFAULT_ARM_LAYOUT_PRESET,
) -> dict[str, Any]:
    """Deterministically sample a single replacement workspace pose preserving ``(tier, target_sector)``."""
    layout_name = validate_arm_layout_preset(arm_layout_preset)
    is_balanced_v2 = spatial_mix == "balanced_cluttered_v2"
    eff_excl_nom = (not is_balanced_v2) if exclude_nominal_pose is None else bool(exclude_nominal_pose)
    eff_forb_xy = 4.0 if forb_xy_mm is None else float(forb_xy_mm)

    env_p = Path(envelope_path) if envelope_path is not None else DEFAULT_WORKSPACE_ENVELOPE_JSON
    lock_p = Path(lock_path) if lock_path is not None else DEFAULT_EVAL_SEEDS_LOCK_JSON
    val_p = Path(val_edge_path) if val_edge_path is not None else DEFAULT_VAL_EDGE_MANIFEST_JSON
    envelope = json.loads(env_p.read_text(encoding="utf-8"))
    hull_verts_mm = [[float(v[0]), float(v[1])] for v in envelope["convex_hull_vertices_mm"]]
    yaw_env = envelope.get("yaw_envelope_deg", {})
    yaw_min = float(yaw_env.get("global_yaw_min_deg", -90.0))
    yaw_max = float(yaw_env.get("global_yaw_max_deg", 90.0))

    comp_bounds_raw = envelope.get("compass_boundaries") or {}
    anchors_by_sector: dict[str, tuple[float, float, float]] = {}
    for sector, _ang in COMPASS_8_DIRS:
        cb = comp_bounds_raw.get(sector)
        if isinstance(cb, Mapping):
            anchors_by_sector[sector] = (float(cb["x_m"]), float(cb["y_m"]), float(cb.get("yaw_deg", 0.0)))
    far_cells_by_sector: dict[str, list[tuple[float, float, float]]] = {s: [] for s, _ in COMPASS_8_DIRS}
    for s, triple in anchors_by_sector.items():
        far_cells_by_sector[s].append(triple)
    for cell in envelope.get("verified_cells") or ():
        s = str(cell.get("compass_from_nominal") or "")
        if s in far_cells_by_sector and cell.get("tier") == "horizon_edge_cases":
            far_cells_by_sector[s].append(
                (float(cell["x_m"]), float(cell["y_m"]), float(cell.get("yaw_deg", 0.0)))
            )
    _clip_sector_anchors_for_arm_layout(anchors_by_sector, far_cells_by_sector, layout_name)

    forbidden = load_forbidden_poses(lock_p, val_p, include_nominal=eff_excl_nom)
    sector_angles = {s: math.radians(a) for s, a in COMPASS_8_DIRS}
    nom_x, nom_y = NOMINAL_USD_XY_M
    octants_8 = (
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (-1.0, -1.0, -1.0),
    )

    eff_sector = target_sector if target_sector in anchors_by_sector else "E"
    rng = np.random.default_rng(np.random.SeedSequence([abs(int(seed)) % (1 << 31), 0x5A01E17E]))
    used_xy_tol = 0.25 if tier == "near_nominal" else (1.0 if tier == "val_random_box" else 2.5)
    used_yaw_tol = 0.25 if tier == "near_nominal" else (1.5 if tier == "val_random_box" else 2.5)

    for attempt in range(220):
        if tier == "core":
            min_r = 0.0055 if eff_excl_nom else 0.0
            rad_m = float(rng.uniform(min_r, 0.020))
            ang = float(rng.uniform(-math.pi, math.pi))
            x_m = nom_x + rad_m * math.cos(ang)
            y_m = nom_y + rad_m * math.sin(ang)
            yaw_deg = float(rng.uniform(-15.0, 15.0))
        elif tier == "near_nominal":
            if case_index == 0 and attempt == 0:
                x_m, y_m, yaw_deg = nom_x, nom_y, 0.0
            else:
                rad_m = 0.0055 * math.sqrt(float(rng.uniform(0.0, 1.0)))
                ang = float(rng.uniform(-math.pi, math.pi))
                x_m = nom_x + rad_m * math.cos(ang)
                y_m = nom_y + rad_m * math.sin(ang)
                yaw_deg = float(rng.uniform(-5.0, 5.0))
        elif tier == "val_random_box":
            sx, sy, syaw = octants_8[(octant_idx + attempt) % len(octants_8)]
            x_m = nom_x + sx * float(rng.uniform(0.002, 0.020))
            y_m = nom_y + sy * float(rng.uniform(0.002, 0.020))
            yaw_deg = syaw * float(rng.uniform(0.5, 15.0))
        elif tier == "mid_workspace" or (tier == "wide_hull" and not wide_is_far):
            ax, ay, ayaw = anchors_by_sector[eff_sector]
            vx, vy = ax - nom_x, ay - nom_y
            dist_a = math.hypot(vx, vy)
            if dist_a < 0.055:
                base_ang = sector_angles[eff_sector] + float(rng.uniform(-0.26, 0.26))
                rad_m = float(rng.uniform(0.030 if tier == "wide_hull" else 0.025, 0.060))
                x_m = nom_x + rad_m * math.cos(base_ang)
                y_m = nom_y + rad_m * math.sin(base_ang)
            else:
                alpha = float(rng.uniform(0.35, 0.72))
                perp_x, perp_y = -vy / dist_a, vx / dist_a
                lat_m = float(rng.uniform(-0.015, 0.015))
                x_m = nom_x + alpha * vx + lat_m * perp_x
                y_m = nom_y + alpha * vy + lat_m * perp_y
            yaw_deg = float(rng.uniform(-50.0, 50.0)) if attempt < 110 else float(ayaw + rng.uniform(-25.0, 25.0))
        else:
            cands = far_cells_by_sector[eff_sector]
            ax, ay, _ayaw = cands[attempt % len(cands)]
            vx, vy = ax - nom_x, ay - nom_y
            dist_a = math.hypot(vx, vy)
            if dist_a < 0.015:
                base_ang = sector_angles[eff_sector] + float(rng.uniform(-0.22, 0.22))
                rad_m = float(rng.uniform(0.025, 0.045))
                x_m = nom_x + rad_m * math.cos(base_ang)
                y_m = nom_y + rad_m * math.sin(base_ang)
            else:
                scale = float(rng.uniform(0.70, 0.96)) if attempt >= 80 else float(rng.uniform(0.82, 0.985))
                perp_x, perp_y = -vy / dist_a, vx / dist_a
                lat_m = float(rng.uniform(-0.012, 0.012))
                x_m = nom_x + scale * vx + lat_m * perp_x
                y_m = nom_y + scale * vy + lat_m * perp_y
            yaw_deg = float(rng.uniform(yaw_min, yaw_max))

        x_m = round(x_m, 4)
        y_m = round(y_m, 4)
        if tier == "val_random_box":
            x_m = round(max(nom_x - 0.020, min(nom_x + 0.020, x_m)), 4)
            y_m = round(max(nom_y - 0.020, min(nom_y + 0.020, y_m)), 4)
            yaw_deg = round(max(-15.0, min(15.0, yaw_deg)), 2)
        else:
            yaw_deg = round(max(yaw_min, min(yaw_max, yaw_deg)), 2)

        if not _is_valid_table_xy(x_m, y_m, arm_layout_preset=layout_name):
            continue
        if not point_in_convex_hull_2d(x_m * 1000.0, y_m * 1000.0, hull_verts_mm):
            continue
        if tier == "wide_hull" and attempt < 150:
            if max(abs(x_m - nom_x), abs(y_m - nom_y)) <= 0.020:
                continue
        actual_sector = compass_sector_8(x_m - nom_x, y_m - nom_y)
        if tier in ("mid_workspace", "far_horizon", "wide_hull") and actual_sector != eff_sector and attempt < 120:
            continue
        eff_used_xy = used_xy_tol if attempt < 160 else 0.05
        eff_used_yaw = used_yaw_tol if attempt < 160 else 0.05
        if not (case_index == 0 and tier == "near_nominal" and attempt == 0):
            if not _is_disjoint(
                x_m,
                y_m,
                yaw_deg,
                forbidden,
                used_poses,
                forb_xy_mm=eff_forb_xy,
                used_xy_mm=eff_used_xy,
                used_yaw_deg=eff_used_yaw,
            ):
                continue
        elif eff_excl_nom or not _is_disjoint(x_m, y_m, yaw_deg, forbidden, (), forb_xy_mm=eff_forb_xy):
            continue

        try:
            dr_spec = _sample_cluttered_room_dr_for_layout(
                seed, (x_m, y_m), scene_profile=scene_profile, arm_layout_preset=layout_name
            )
        except RuntimeError:
            continue

        dx_m = x_m - nom_x
        dy_m = y_m - nom_y
        yaw_rad = math.radians(yaw_deg)
        return {
            "case_index": int(case_index),
            "seed": int(seed),
            "arm_layout_preset": layout_name,
            "spatial_mix": str(spatial_mix),
            "tier": str(tier),
            "compass_sector": actual_sector,
            "x_m": float(x_m),
            "y_m": float(y_m),
            "x_mm": round(x_m * 1000.0, 2),
            "y_mm": round(y_m * 1000.0, 2),
            "dx_m": round(dx_m, 6),
            "dy_m": round(dy_m, 6),
            "yaw_deg": float(yaw_deg),
            "yaw_rad": float(yaw_rad),
            "dist_from_nominal_mm": round(math.hypot(dx_m, dy_m) * 1000.0, 2),
            "cube_pose_local_xyzw": [
                float(x_m),
                float(y_m),
                CUBE_SPAWN_Z_M,
                0.0,
                0.0,
                math.sin(0.5 * yaw_rad),
                math.cos(0.5 * yaw_rad),
            ],
            "dr_spec": dr_spec,
        }

    raise RuntimeError(
        f"Failed to sample replacement workspace_envelope pose for idx={case_index}, seed={seed}, "
        f"tier={tier}, sector={eff_sector}, spatial_mix={spatial_mix}"
    )


__all__ = [
    "COMPASS_8_DIRS",
    "DEFAULT_EVAL_SEEDS_LOCK_JSON",
    "DEFAULT_VAL_EDGE_MANIFEST_JSON",
    "DEFAULT_WORKSPACE_ENVELOPE_JSON",
    "NOMINAL_USD_XY_M",
    "PREVIEW_4EP_CATEGORIES",
    "PREVIEW_4EP_TIERS",
    "UNIFIED_4CAT_WEIGHTS",
    "allocate_unified_4cat_counts",
    "assign_unified_4cat_categories",
    "compass_sector_8",
    "load_forbidden_poses",
    "load_reserved_seeds_all",
    "point_in_convex_hull_2d",
    "sample_replacement_workspace_pose",
    "sample_workspace_envelope_poses",
]
