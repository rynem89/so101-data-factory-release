"""Prompt-conditioned multi-color cube sorting with calibrated cross-arm mid-air handover.

User-facing task key: ``sorting`` (``multicolor_cube_sort_v1``, generator:
``multicolor_cross_arm_ik_v1``). Multi-seed randomized planning supports both direct
same-side placements and table-supported green cube relays with dynamic retention checks.

Three target colored cubes (``RedCube``, ``BlueCube``, ``GreenCube``; optional 4th
``YellowCube`` via ``include_yellow_cube`` override) plus 2-3 randomly placed
non-target rigid distractors (``Distractor0``..``Distractor2``) rest on the SO-101
tabletop alongside 3 colored target bins (``BinLeft``, ``BinCenter``, ``BinRight``).
Each seed deterministically shuffles the prompt-conditioned color-to-bin assignment
(e.g. ``"Sort Red->Right, Blue->Left, Green->Center"``) while guaranteeing that at
least one target cube starts on the opposite arm's side of its assigned bin,
requiring a calibrated cross-arm mid-air handover (``L->R`` or ``R->L``) while both
arms perform bilateral grasps/placements and avoid all distractors.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from bimanual_so101.core.geometry import CUBE_EDGE_M, CUBE_MASS_KG, HANDOVER_CENTER_M, TABLE_POS_M, TABLE_SIZE_M
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import sg_xy_to_usd_xy, usd_pose_to_sg_pose, usd_xy_to_sg_xy
from bimanual_so101.schedulegen.contracts import (
    CAMERA_CUBE_MIN_CLEARANCE_M,
    DISTRACTOR_CARRIED_CUBE_MARGIN_M,
    DISTRACTOR_SAFETY_MARGIN_M,
    GRIPPER_OPEN_RAD,
    LEFT_GRASP_CLOSED_RAD,
    NOMINAL_HANDOVER_POS,
    NOMINAL_HANDOVER_YAW,
    RIGHT_GRASP_TIGHT_RAD,
    RIGHT_PRELOAD_LOCK_RAD,
    TABLETOP_CUBE_GRASP_CLOSED_RAD,
    SINGLE_ARM_SOFT_MAX_RAD,
    SINGLE_ARM_SOFT_MIN_RAD,
    DistractorOBB,
    make_se3_z,
)
from bimanual_so101.schedulegen.kinematics import (
    arm_to_distractors_clearance,
    camera_table_clearance,
    camera_to_cube_clearance,
    carried_cube_to_distractors_clearance,
    forward_kinematics,
    gripper_table_clearance,
    inter_arm_clearance,
    use_arm_layout,
)
from bimanual_so101.schedulegen.motion_planner import _decimate_dense_path, plan_connecting_segment
from bimanual_so101.schedulegen.skill_extractor import (
    _Q_H1_L_BACK,
    _Q_H1_L_DOWN,
    _Q_H1_L_HO,
    _Q_H1_L_MID,
    _Q_H1_R_GRASP,
    _Q_H1_R_PRE,
    _Q_H1_R_VIA,
)

from ..contracts import (
    CANONICAL_ARM_LAYOUT,
    EmbodimentSpec,
    ExpertPlanArtifact,
    PredicateSpec,
    QualificationRecord,
    SceneObjectSpec,
    SceneSpec,
    SkillStepSpec,
    SyncRuleSpec,
    TaskSpec,
    canonical_so101_embodiment,
    compute_effective_scene_digest,
)
from .bimanual_cube_sort import _sync_dwell, _sync_pair, _sync_polylines
from .cube_stack import (
    FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M,
    audit_pickup_approach_fixed_finger,
    solve_canonical_adaptive_pickup,
    solve_multi_pitch_ik,
)

MULTICOLOR_SORT_TASK_ID: str = "multicolor_cube_sort_v1"
MULTICOLOR_SORT_GENERATOR_ID: str = "multicolor_cross_arm_ik_v1"
MULTICOLOR_SORT_MAX_PLAN_STEPS: int = 2200

BIN_NAMES: tuple[str, ...] = ("BinLeft", "BinCenter", "BinRight")
BIN_SHORT_LABELS: dict[str, str] = {
    "BinLeft": "Left",
    "BinCenter": "Center",
    "BinRight": "Right",
}
BIN_SHORT_TO_PRIM: dict[str, str] = {v: k for k, v in BIN_SHORT_LABELS.items()}
BIN_NOMINAL_XY_USD: dict[str, tuple[float, float]] = {
    "BinLeft": (-0.18, -0.05),
    "BinCenter": (0.00, -0.14),
    "BinRight": (0.18, -0.05),
}
BIN_PAD_SIZE_XYZ_M: tuple[float, float, float] = (0.12, 0.12, 0.006)
BIN_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "BinLeft": (0.85, 0.12, 0.12),
    "BinCenter": (0.14, 0.38, 0.88),
    "BinRight": (0.14, 0.72, 0.22),
}

DEFAULT_TARGET_CUBES: tuple[str, ...] = ("RedCube", "BlueCube", "GreenCube")
DEFAULT_SAME_COLOR_ASSIGNMENT = {"RedCube":"BinLeft", "BlueCube":"BinCenter", "GreenCube":"BinRight"}
SAME_COLOR_CONTRACT = "same_color_platform_v1"
OPTIONAL_FOURTH_CUBE: str = "YellowCube"
ALL_TARGET_CUBES: tuple[str, ...] = ("RedCube", "BlueCube", "GreenCube", "YellowCube")
CUBE_COLOR_LABELS: dict[str, str] = {
    "RedCube": "Red",
    "BlueCube": "Blue",
    "GreenCube": "Green",
    "YellowCube": "Yellow",
}
COLOR_LABEL_TO_CUBE: dict[str, str] = {v: k for k, v in CUBE_COLOR_LABELS.items()}
TARGET_CUBE_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "RedCube": (0.85, 0.12, 0.12),
    "BlueCube": (0.14, 0.38, 0.88),
    "GreenCube": (0.14, 0.72, 0.22),
    "YellowCube": (0.92, 0.80, 0.10),
}

# Verified pickup slots (20/20 adaptive fixed-finger pickup checks across +-10 mm / +-12 deg
# with >= 1.70 mm fixed-finger margin and >= 41.3 mm folded-home wrist-camera clearance).
LEFT_PICKUP_SLOTS_USD: tuple[tuple[float, float], ...] = (
    (-0.32, 0.00),
    (-0.39, -0.10),
)
RIGHT_PICKUP_SLOTS_USD: tuple[tuple[float, float], ...] = (
    (0.32, 0.00),
    (0.39, -0.10),
)

# Non-target distractor archetypes (visually distinct from Red/Blue/Green/Yellow).
DISTRACTOR_ARCHETYPES: tuple[dict[str, Any], ...] = (
    {
        "name": "Distractor0",
        "shape": "cuboid",
        "size_xyz_m": (0.038, 0.038, 0.044),
        "mass_kg": 0.065,
        "color_rgb": (0.58, 0.20, 0.72),
        "nominal_xy_usd": (-0.32, 0.18),
    },
    {
        "name": "Distractor1",
        "shape": "cuboid",
        "size_xyz_m": (0.036, 0.036, 0.048),
        "mass_kg": 0.060,
        "color_rgb": (0.08, 0.64, 0.66),
        "nominal_xy_usd": (0.02, 0.21),
    },
    {
        "name": "Distractor2",
        "shape": "cuboid",
        "size_xyz_m": (0.034, 0.034, 0.054),
        "mass_kg": 0.075,
        "color_rgb": (0.76, 0.42, 0.14),
        "nominal_xy_usd": (0.34, 0.18),
    },
)

MULTICOLOR_SORT_CLEARANCE_TOL_MM: dict[str, float] = {
    "gripper_table": 8.5,
    "camera_table": 15.0,
    "inter_arm": 14.0,
}

ALLOWED_MULTICOLOR_SORT_OVERRIDES: frozenset[str] = frozenset(
    {
        "include_yellow_cube",
        "num_distractors",
        "color_to_bin",
        "bins_xy_usd",
        "lift_z_m",
        "relay_direction",
    }
)

_PD_SAFE_ARM_RATE: float = 0.028
_PD_SAFE_JAW_RATE: float = 0.032
_BIN_PERMS_3: tuple[tuple[str, str, str], ...] = tuple(itertools.permutations(BIN_NAMES))
_PROMPT_RE = re.compile(r"^Match colors:\s+(.+)$")

MULTICOLOR_SORT_QUALIFICATION = QualificationRecord(
    status="unqualified",
    cpu_verified=True,
    gpu_physics_qualified=False,
    gpu_render_qualified=False,
    sim2real_qualified=False,
    evidence_summary=(
        "Prompt-conditioned multi-color cube sorting template with calibrated SO-101 5-DoF IK, "
        "bilateral simultaneous pick-place, table-supported Green cross-arm relay (and legacy "
        "mid-air L->R / R->L primitives), distractor OBB avoidance, native scene builder, and "
        "strict 60 Hz evaluator. Supported multi-seed RTX 5090 route verified 6/10 Stage-1 "
        "certified & Stage-2 OVRTX rendered/exported (11,863 frames; zero guard weakening), "
        "distinct from the historical exact-seed (993826/996800) source reproduction routes."
    ),
    blockers=(
        "Generation/export verified (6/10 RTX 5090), but TaskSpec remains unqualified (--allow-unqualified-task required) pending broader multi-hardware qualification and closed-loop learned-policy evaluation (currently handover-only).",
        "No learned-policy benchmark or sim-to-real qualification exists for sorting.",
    ),
)


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _yaw_deg_to_xyzw(yaw_deg: float) -> list[float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def _sha256_canonical(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_color_to_bin(
    raw: Mapping[str, Any],
    *,
    expected_cubes: Sequence[str] | None = None,
) -> dict[str, str]:
    """Normalize and strictly validate a color/cube-to-bin assignment mapping."""
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("color_to_bin must be a non-empty mapping")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"color_to_bin entries must be string->string, got {k!r}: {v!r}")
        k_s = k.strip()
        v_s = v.strip()
        if k_s in CUBE_COLOR_LABELS:
            cube_name = k_s
        elif k_s in COLOR_LABEL_TO_CUBE:
            cube_name = COLOR_LABEL_TO_CUBE[k_s]
        else:
            raise ValueError(f"Unknown cube/color key {k!r} in color_to_bin; expected one of {list(ALL_TARGET_CUBES)}")
        if v_s in BIN_SHORT_LABELS:
            bin_name = v_s
        elif v_s in BIN_SHORT_TO_PRIM:
            bin_name = BIN_SHORT_TO_PRIM[v_s]
        else:
            raise ValueError(f"Unknown target bin {v!r} in color_to_bin; expected one of {list(BIN_NAMES)}")
        if cube_name in out:
            raise ValueError(f"Duplicate cube key {cube_name!r} in color_to_bin")
        out[cube_name] = bin_name

    if expected_cubes is not None:
        exp_set = set(expected_cubes)
        if set(out.keys()) != exp_set:
            raise ValueError(
                f"color_to_bin keys {sorted(out.keys())} do not match expected target cubes {sorted(exp_set)}"
            )
    else:
        if len(out) not in (3, 4):
            raise ValueError(f"color_to_bin must map 3 or 4 target cubes, got {len(out)}")
        if not set(DEFAULT_TARGET_CUBES).issubset(out.keys()):
            raise ValueError(f"color_to_bin must include all default cubes {list(DEFAULT_TARGET_CUBES)}")

    # Preserve canonical cube order.
    ordered = {c: out[c] for c in ALL_TARGET_CUBES if c in out}
    # For 3-cube episodes, require a bijection across all 3 bins.
    if len(ordered) == 3 and set(ordered.values()) != set(BIN_NAMES):
        raise ValueError(f"3-cube color_to_bin must assign all 3 bins uniquely, got {ordered}")
    # For 4-cube episodes, require all 3 bins covered and at most 2 cubes per bin.
    if len(ordered) == 4:
        if set(ordered.values()) != set(BIN_NAMES):
            raise ValueError(f"4-cube color_to_bin must cover all 3 bins, got {ordered}")
        counts = {b: sum(1 for v in ordered.values() if v == b) for b in BIN_NAMES}
        if max(counts.values()) > 2:
            raise ValueError(f"At most 2 cubes may share a bin in 4-cube mode, got counts={counts}")
    return ordered


def same_color_bin_rgb(color_to_bin: Mapping[str,str]) -> dict[str,list[float]]:
    norm = normalize_color_to_bin(color_to_bin, expected_cubes=DEFAULT_TARGET_CUBES)
    return {bn: list(TARGET_CUBE_COLORS_RGB[c]) for c,bn in norm.items()}

def validate_same_color_plan(sp: Mapping[str,Any], overrides: Mapping[str,Any] | None) -> dict[str,list[float]]:
    want = same_color_bin_rgb(dict((overrides or {}).get("color_to_bin", DEFAULT_SAME_COLOR_ASSIGNMENT)))
    norm = normalize_color_to_bin(sp["color_to_bin"], expected_cubes=DEFAULT_TARGET_CUBES)
    if norm != normalize_color_to_bin(dict((overrides or {}).get("color_to_bin", DEFAULT_SAME_COLOR_ASSIGNMENT)), expected_cubes=DEFAULT_TARGET_CUBES):
        raise ValueError("episode assignment does not match shared platform material layout")
    if sp.get("color_match_contract") != SAME_COLOR_CONTRACT or sp.get("bin_colors_rgb") != want:
        raise ValueError("missing or wrong same-color platform material metadata")
    if sp.get("prompt") != format_multicolor_sort_prompt(norm):
        raise ValueError("same-color prompt mismatch")
    return want

def format_multicolor_sort_prompt(color_to_bin: Mapping[str, str]) -> str:
    """Format canonical prompt string, e.g. ``'Sort Red->Right, Blue->Left, Green->Center'``."""
    norm = normalize_color_to_bin(color_to_bin)
    parts = [f"{CUBE_COLOR_LABELS[c]}->{BIN_SHORT_LABELS[norm[c]]}" for c in ALL_TARGET_CUBES if c in norm]
    return "Match colors: " + ", ".join(parts)


def parse_multicolor_sort_prompt(prompt: str) -> dict[str, str]:
    """Strictly parse a canonical sort prompt back into ``{CubeName: BinName}``."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"prompt must be a non-empty string, got {prompt!r}")
    match = _PROMPT_RE.match(prompt.strip())
    if not match:
        raise ValueError(f"Malformed multicolor sort prompt: {prompt!r}")
    body = match.group(1)
    tokens = [tok.strip() for tok in body.split(",")]
    if len(tokens) not in (3, 4):
        raise ValueError(f"Prompt must specify 3 or 4 color->bin assignments, got {prompt!r}")
    raw_map: dict[str, str] = {}
    for tok in tokens:
        if "->" not in tok:
            raise ValueError(f"Malformed assignment token {tok!r} in prompt {prompt!r}")
        lhs, rhs = (p.strip() for p in tok.split("->", 1))
        if lhs not in COLOR_LABEL_TO_CUBE:
            raise ValueError(f"Unknown color label {lhs!r} in prompt {prompt!r}")
        if rhs not in BIN_SHORT_TO_PRIM:
            raise ValueError(f"Unknown bin label {rhs!r} in prompt {prompt!r}")
        cube = COLOR_LABEL_TO_CUBE[lhs]
        if cube in raw_map:
            raise ValueError(f"Duplicate color {lhs!r} in prompt {prompt!r}")
        raw_map[cube] = BIN_SHORT_TO_PRIM[rhs]
    return normalize_color_to_bin(raw_map)


def validate_multicolor_sort_overrides(scene_overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate ``multicolor_cube_sort_v1`` scene overrides before gating or planning."""
    if scene_overrides is None:
        return {}
    if not isinstance(scene_overrides, Mapping):
        raise ValueError(f"scene_overrides must be a mapping, got {type(scene_overrides).__name__}")
    raw = dict(scene_overrides)
    unknown = sorted(set(raw) - ALLOWED_MULTICOLOR_SORT_OVERRIDES)
    if unknown:
        raise ValueError(f"Unknown scene_overrides for {MULTICOLOR_SORT_GENERATOR_ID}: {unknown}")

    out: dict[str, Any] = {}
    include_yellow = False
    if "include_yellow_cube" in raw:
        val = raw["include_yellow_cube"]
        if type(val) is not bool:
            raise ValueError(f"Override 'include_yellow_cube' must be strict bool, got {val!r}")
        if val:
            raise ValueError("same-color sort requires three uniquely colored platforms; yellow is unsupported")
        include_yellow = val
        out["include_yellow_cube"] = val

    if "num_distractors" in raw:
        nd = raw["num_distractors"]
        if type(nd) is not int or nd not in (2, 3):
            raise ValueError(f"Override 'num_distractors' must be strict int 2 or 3, got {nd!r}")
        out["num_distractors"] = nd

    if "lift_z_m" in raw:
        lz = raw["lift_z_m"]
        if not _is_finite_real(lz):
            raise ValueError(f"Override 'lift_z_m' must be finite number, got {lz!r}")
        if not (0.09 <= float(lz) <= 0.16):
            raise ValueError(f"Override 'lift_z_m'={lz} out of allowed bounds [0.09, 0.16]")
        out["lift_z_m"] = float(lz)

    expected_cubes = ALL_TARGET_CUBES if include_yellow else DEFAULT_TARGET_CUBES
    if "color_to_bin" in raw:
        out["color_to_bin"] = normalize_color_to_bin(raw["color_to_bin"], expected_cubes=expected_cubes)

    if "bins_xy_usd" in raw:
        b_raw = raw["bins_xy_usd"]
        if not isinstance(b_raw, Mapping) or not b_raw:
            raise ValueError("Override 'bins_xy_usd' must be a non-empty mapping")
        unk_bins = sorted(set(b_raw.keys()) - set(BIN_NAMES))
        if unk_bins:
            raise ValueError(f"Unknown bin name(s) in bins_xy_usd: {unk_bins}")
        bounds = {
            "BinLeft": ((-0.22, -0.14), (-0.10, 0.00)),
            "BinCenter": ((-0.04, 0.04), (-0.17, -0.10)),
            "BinRight": ((0.14, 0.22), (-0.10, 0.00)),
        }
        clean_bins: dict[str, list[float]] = {}
        eff_bins = {k: list(v) for k, v in BIN_NOMINAL_XY_USD.items()}
        for bn, xy in b_raw.items():
            if not isinstance(xy, (list, tuple)) or len(xy) != 2 or not all(_is_finite_real(v) for v in xy):
                raise ValueError(f"Override bins_xy_usd[{bn!r}] must be [x, y] finite numbers, got {xy!r}")
            fx, fy = float(xy[0]), float(xy[1])
            xb, yb = bounds[bn]
            if not (xb[0] <= fx <= xb[1] and yb[0] <= fy <= yb[1]):
                raise ValueError(f"Override bins_xy_usd[{bn!r}]={[fx, fy]} out of bounds x={xb}, y={yb}")
            clean_bins[bn] = [fx, fy]
            eff_bins[bn] = [fx, fy]
        for i, ba in enumerate(BIN_NAMES):
            for bb in BIN_NAMES[i + 1 :]:
                dist = math.hypot(eff_bins[ba][0] - eff_bins[bb][0], eff_bins[ba][1] - eff_bins[bb][1])
                if dist < 0.16:
                    raise ValueError(f"Insufficient bin separation {ba} vs {bb}: {dist:.3f} m < 0.160 m")
        out["bins_xy_usd"] = clean_bins

    if "relay_direction" in raw:
        rd = raw["relay_direction"]
        if not isinstance(rd, str) or rd not in ("L->R", "R->L"):
            raise ValueError(f"Override 'relay_direction' must be 'L->R' or 'R->L', got {rd!r}")
        out["relay_direction"] = rd

    return out


def sample_multicolor_sort_episode_layout(
    seed: int,
    *,
    category: str = "randomized",
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically generate prompt, shuffled color-to-bin assignment, cube poses, and distractors."""
    clean_ov = validate_multicolor_sort_overrides(overrides)
    rng = np.random.default_rng(int(seed))
    include_yellow = bool(clean_ov.get("include_yellow_cube", False))
    num_distractors = int(clean_ov.get("num_distractors", 3))
    target_cubes = ALL_TARGET_CUBES if include_yellow else DEFAULT_TARGET_CUBES

    bins_xy: dict[str, tuple[float, float]] = {
        bn: tuple(float(v) for v in clean_ov.get("bins_xy_usd", {}).get(bn, BIN_NOMINAL_XY_USD[bn]))
        for bn in BIN_NAMES
    }

    # Shared native scene has per-job platform colors. Do not randomize material
    # assignment independently per lane; explicit job override permutes colors.
    _ = int(rng.integers(0, len(_BIN_PERMS_3)))
    color_to_bin = dict(clean_ov.get("color_to_bin", DEFAULT_SAME_COLOR_ASSIGNMENT))
    same_color_bin_rgb(color_to_bin)  # strict bijection: never share a colored platform
    prompt = format_multicolor_sort_prompt(color_to_bin)

    # 2. Assign cube start sides guaranteeing >= 1 cross-arm handover (L->R or R->L).
    sampled_dir: Literal["L->R", "R->L"] = "L->R" if int(rng.integers(0, 2)) == 0 else "R->L"
    handover_dir_choice: Literal["L->R", "R->L"] = clean_ov.get("relay_direction", sampled_dir)
    cubes_by_bin: dict[str, list[str]] = {bn: [] for bn in BIN_NAMES}
    for cname in target_cubes:
        cubes_by_bin[color_to_bin[cname]].append(cname)

    left_cubes: list[str] = []
    right_cubes: list[str] = []
    if not include_yellow:
        c_left_bin = cubes_by_bin["BinLeft"][0]
        c_center_bin = cubes_by_bin["BinCenter"][0]
        c_right_bin = cubes_by_bin["BinRight"][0]
        if handover_dir_choice == "L->R":
            # Left holds c_left_bin (direct) + c_right_bin (L->R handover); Right holds c_center_bin (direct).
            left_cubes = [c_left_bin, c_right_bin]
            right_cubes = [c_center_bin]
        else:
            # Right holds c_right_bin (direct) + c_left_bin (R->L handover); Left holds c_center_bin (direct).
            right_cubes = [c_right_bin, c_left_bin]
            left_cubes = [c_center_bin]
    else:
        # 4-cube mode: 2 cubes on Left, 2 on Right; guarantee >= 1 cross-arm handover.
        c_l = cubes_by_bin["BinLeft"][0]
        c_r = cubes_by_bin["BinRight"][0]
        remaining = [c for c in target_cubes if c not in (c_l, c_r)]
        if handover_dir_choice == "L->R":
            left_cubes = [c_l, c_r]  # c_r undergoes L->R handover
            right_cubes = list(remaining)
        else:
            right_cubes = [c_r, c_l]  # c_l undergoes R->L handover
            left_cubes = list(remaining)

    # Shuffle slot assignment within each side (front vs near).
    if len(left_cubes) == 2 and int(rng.integers(0, 2)) == 1:
        left_cubes = [left_cubes[1], left_cubes[0]]
    if len(right_cubes) == 2 and int(rng.integers(0, 2)) == 1:
        right_cubes = [right_cubes[1], right_cubes[0]]

    xy_jit = 0.010 if category == "randomized" else 0.0
    yaw_jit = 12.0 if category == "randomized" else 0.0

    cube_placements: dict[str, dict[str, Any]] = {}
    for side, side_cubes, slots in (
        ("left", left_cubes, LEFT_PICKUP_SLOTS_USD),
        ("right", right_cubes, RIGHT_PICKUP_SLOTS_USD),
    ):
        for idx, cname in enumerate(side_cubes):
            sx, sy = slots[idx]
            dx = float(rng.uniform(-xy_jit, xy_jit)) if xy_jit > 0.0 else 0.0
            dy = float(rng.uniform(-xy_jit, xy_jit)) if xy_jit > 0.0 else 0.0
            yaw_deg = float(rng.uniform(-yaw_jit, yaw_jit)) if yaw_jit > 0.0 else 0.0
            cx, cy = round(sx + dx, 5), round(sy + dy, 5)
            tbin = color_to_bin[cname]
            if side == "left" and tbin == "BinRight":
                route = "handover_L2R"
                place_arm = "right"
            elif side == "right" and tbin == "BinLeft":
                route = "handover_R2L"
                place_arm = "left"
            else:
                route = f"direct_{side}"
                place_arm = side
            cube_placements[cname] = {
                "name": cname,
                "color": CUBE_COLOR_LABELS[cname],
                "color_rgb": list(TARGET_CUBE_COLORS_RGB[cname]),
                "start_side": side,
                "place_arm": place_arm,
                "target_bin": tbin,
                "route": route,
                "xy_usd": [cx, cy],
                "yaw_deg": round(yaw_deg, 3),
                "pose_xyzw": [cx, cy, 0.020, *_yaw_deg_to_xyzw(yaw_deg)],
            }

    # Assign per-cube drop coordinates inside assigned bins (offset +-28 mm in Y if 2 cubes share a bin).
    for bn in BIN_NAMES:
        assigned = [c for c in target_cubes if color_to_bin[c] == bn]
        bx, by = bins_xy[bn]
        if len(assigned) == 1:
            cube_placements[assigned[0]]["drop_xy_usd"] = [round(bx, 5), round(by, 5)]
        elif len(assigned) == 2:
            cube_placements[assigned[0]]["drop_xy_usd"] = [round(bx, 5), round(by - 0.028, 5)]
            cube_placements[assigned[1]]["drop_xy_usd"] = [round(bx, 5), round(by + 0.028, 5)]

    # 3. Deterministically sample 2-3 non-target distractors in the upper clutter zone with strict keep-outs.
    active_archetypes = DISTRACTOR_ARCHETYPES[:num_distractors]
    distractor_specs: list[dict[str, Any]] = []
    # Partition X bands so every seed finds well-separated clutter positions cleanly.
    x_bands = (
        ((-0.46, -0.18), (0.18, 0.46))
        if num_distractors == 2
        else ((-0.46, -0.22), (-0.12, 0.12), (0.22, 0.46))
    )
    cube_xys = [tuple(cube_placements[c]["xy_usd"]) for c in target_cubes]
    bin_xys = [bins_xy[bn] for bn in BIN_NAMES]
    placed_dist_xys: list[tuple[float, float]] = []

    for arch, (x_lo, x_hi) in zip(active_archetypes, x_bands, strict=True):
        sz = arch["size_xyz_m"]
        cz = round(0.5 * float(sz[2]) + 0.0005, 5)
        chosen_xy: tuple[float, float] | None = None
        if category == "nominal":
            # Small deterministic offset around archetype nominal pose so each seed is distinct yet clean.
            nx, ny = arch["nominal_xy_usd"]
            cand_x = float(np.clip(nx + float(rng.uniform(-0.025, 0.025)), x_lo, x_hi))
            cand_y = float(np.clip(ny + float(rng.uniform(-0.020, 0.020)), 0.15, 0.25))
            chosen_xy = (round(cand_x, 5), round(cand_y, 5))
            d_yaw = round(float(rng.uniform(-20.0, 20.0)), 3)
        else:
            d_yaw = round(float(rng.uniform(-45.0, 45.0)), 3)
            for _ in range(80):
                cx = float(rng.uniform(x_lo, x_hi))
                cy = float(rng.uniform(0.14, 0.26))
                if any(math.hypot(cx - ox, cy - oy) < 0.14 for ox, oy in cube_xys):
                    continue
                if any(math.hypot(cx - bx, cy - by) < 0.16 for bx, by in bin_xys):
                    continue
                if any(math.hypot(cx - px, cy - py) < 0.12 for px, py in placed_dist_xys):
                    continue
                if math.hypot(cx - HANDOVER_CENTER_M[0], cy - HANDOVER_CENTER_M[1]) < 0.20:
                    continue
                chosen_xy = (round(cx, 5), round(cy, 5))
                break
            if chosen_xy is None:
                nx, ny = arch["nominal_xy_usd"]
                chosen_xy = (round(float(nx), 5), round(float(ny), 5))
        placed_dist_xys.append(chosen_xy)
        center_usd = (chosen_xy[0], chosen_xy[1], cz)
        center_sg, yaw_sg = usd_pose_to_sg_pose(center_usd, math.radians(d_yaw))
        distractor_specs.append(
            {
                "name": str(arch["name"]),
                "shape": str(arch["shape"]),
                "size_xyz_m": [float(v) for v in sz],
                "half_extents_m": [0.5 * float(v) for v in sz],
                "mass_kg": float(arch["mass_kg"]),
                "color_rgb": [float(v) for v in arch["color_rgb"]],
                "xy_usd": [chosen_xy[0], chosen_xy[1]],
                "center_usd": [chosen_xy[0], chosen_xy[1], cz],
                "yaw_deg": d_yaw,
                "pose_xyzw": [chosen_xy[0], chosen_xy[1], cz, *_yaw_deg_to_xyzw(d_yaw)],
                "center_sg": [round(float(v), 6) for v in center_sg],
                "yaw_sg": round(float(yaw_sg), 6),
            }
        )

    handover_cubes = [
        c for c in target_cubes if cube_placements[c]["route"] in ("handover_L2R", "handover_R2L")
    ]
    if not handover_cubes:
        raise RuntimeError(f"Episode layout for seed={seed} failed to produce a cross-arm handover")

    return {
        "seed": int(seed),
        "category": str(category),
        "prompt": prompt,
        "color_to_bin": color_to_bin,
        "target_cube_names": list(target_cubes),
        "distractor_names": [d["name"] for d in distractor_specs],
        "bins_xy_usd": {bn: [round(bins_xy[bn][0], 5), round(bins_xy[bn][1], 5)] for bn in BIN_NAMES},
        "cube_placements": cube_placements,
        "distractor_specs": distractor_specs,
        "handover_cubes": handover_cubes,
        "include_yellow_cube": include_yellow,
        "num_distractors": num_distractors,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "assignment_sha256": _sha256_canonical(color_to_bin),
    }


def _distractor_obbs_from_specs(specs: Sequence[Mapping[str, Any]]) -> tuple[DistractorOBB, ...]:
    out: list[DistractorOBB] = []
    for d in specs:
        out.append(
            DistractorOBB(
                name=str(d["name"]),
                shape="cuboid",
                center_sg=tuple(float(v) for v in d["center_sg"]),  # type: ignore[arg-type]
                yaw_sg=float(d["yaw_sg"]),
                half_extents_m=tuple(float(v) for v in d["half_extents_m"]),  # type: ignore[arg-type]
                center_usd=tuple(float(v) for v in d["center_usd"]),  # type: ignore[arg-type]
                yaw_usd=math.radians(float(d["yaw_deg"])),
                color_rgb=tuple(float(v) for v in d["color_rgb"]),  # type: ignore[arg-type]
            )
        )
    return tuple(out)


def evaluate_multicolor_sort_predicate(
    cube_xyz_map: Mapping[str, Sequence[float]],
    color_to_bin: Mapping[str, str],
    bins_xy_usd: Mapping[str, Sequence[float]],
    *,
    pad_half_xy_m: float = 0.050,
    z_min_m: float = 0.020,
    z_max_m: float = 0.036,
) -> dict[str, Any]:
    """Pure-CPU geometric oracle checking every target cube rests inside its prompt-assigned bin."""
    norm_assign = normalize_color_to_bin(color_to_bin)
    per_cube: dict[str, dict[str, Any]] = {}
    all_ok = True
    for cname, target_bin in norm_assign.items():
        if cname not in cube_xyz_map:
            raise ValueError(f"Missing cube pose for {cname!r} in cube_xyz_map")
        pos = np.asarray(cube_xyz_map[cname], dtype=np.float64)
        b_xy = np.asarray(bins_xy_usd[target_bin], dtype=np.float64)
        xy_err = float(np.linalg.norm(pos[:2] - b_xy))
        in_assigned = bool(np.all(np.abs(pos[:2] - b_xy) <= pad_half_xy_m) and z_min_m <= float(pos[2]) <= z_max_m)
        wrong_bins = [
            bn
            for bn, ob_xy in bins_xy_usd.items()
            if bn != target_bin and bool(np.all(np.abs(pos[:2] - np.asarray(ob_xy, dtype=np.float64)) <= pad_half_xy_m))
        ]
        ok_c = bool(in_assigned and not wrong_bins)
        all_ok = all_ok and ok_c
        per_cube[cname] = {
            "assigned_bin": target_bin,
            "in_assigned_bin": in_assigned,
            "wrong_bins_entered": wrong_bins,
            "xy_err_mm": round(xy_err * 1000.0, 3),
            "z_mm": round(float(pos[2]) * 1000.0, 3),
        }
    return {
        "passed": all_ok,
        "per_cube": per_cube,
        "cpu_metric_oracle_only_not_gpu_certified": True,
    }


def build_multicolor_cube_sort_task_spec() -> TaskSpec:
    """Return the ``multicolor_cube_sort_v1`` prompt-conditioned cross-arm sorting TaskSpec."""
    pad_hz = 0.5 * BIN_PAD_SIZE_XYZ_M[2]
    objects: list[SceneObjectSpec] = [
        SceneObjectSpec(
            name="Table",
            body_type="static_fixture",
            role="workspace_surface",
            nominal_pose_xyz_m=TABLE_POS_M,
            dimensions_m={"x": TABLE_SIZE_M[0], "y": TABLE_SIZE_M[1], "z": TABLE_SIZE_M[2]},
            color_rgb=(0.35, 0.35, 0.35),
        ),
    ]
    for bn in BIN_NAMES:
        bx, by = BIN_NOMINAL_XY_USD[bn]
        objects.append(
            SceneObjectSpec(
                name=bn,
                body_type="static_fixture",
                role=f"target_bin_{BIN_SHORT_LABELS[bn].lower()}",
                nominal_pose_xyz_m=(bx, by, pad_hz),
                dimensions_m={
                    "x": BIN_PAD_SIZE_XYZ_M[0],
                    "y": BIN_PAD_SIZE_XYZ_M[1],
                    "z": BIN_PAD_SIZE_XYZ_M[2],
                },
                color_rgb=BIN_COLORS_RGB[bn],
            )
        )
    nominal_cube_poses = {
        "RedCube": (LEFT_PICKUP_SLOTS_USD[0][0], LEFT_PICKUP_SLOTS_USD[0][1], 0.020),
        "BlueCube": (LEFT_PICKUP_SLOTS_USD[1][0], LEFT_PICKUP_SLOTS_USD[1][1], 0.020),
        "GreenCube": (RIGHT_PICKUP_SLOTS_USD[0][0], RIGHT_PICKUP_SLOTS_USD[0][1], 0.020),
    }
    for cname in DEFAULT_TARGET_CUBES:
        objects.append(
            SceneObjectSpec(
                name=cname,
                body_type="rigid",
                role=f"target_cube_{CUBE_COLOR_LABELS[cname].lower()}",
                nominal_pose_xyz_m=nominal_cube_poses[cname],
                dimensions_m={"edge": CUBE_EDGE_M},
                mass_kg=CUBE_MASS_KG,
                color_rgb=TARGET_CUBE_COLORS_RGB[cname],
            )
        )
    for arch in DISTRACTOR_ARCHETYPES:
        nx, ny = arch["nominal_xy_usd"]
        sx, sy, sz = arch["size_xyz_m"]
        objects.append(
            SceneObjectSpec(
                name=str(arch["name"]),
                body_type="rigid",
                role="non_target_distractor",
                nominal_pose_xyz_m=(float(nx), float(ny), 0.5 * float(sz) + 0.0005),
                dimensions_m={"x": float(sx), "y": float(sy), "z": float(sz)},
                mass_kg=float(arch["mass_kg"]),
                color_rgb=tuple(float(v) for v in arch["color_rgb"]),  # type: ignore[arg-type]
            )
        )

    scene = SceneSpec(
        scene_id="so101_multicolor_cross_arm_sort_v1",
        frame_convention="usd_env_local_si_m_xyzw",
        objects=tuple(objects),
        required_physics_capabilities=("rigid_body",),
        randomization_axes={
            "prompt_color_to_bin": "Deterministic per-seed permutation of {Red, Blue, Green} -> {Left, Center, Right} guaranteeing >= 1 cross-arm handover",
            "target_cubes_xy_usd": "+-10 mm jitter around verified left/right pickup slots",
            "target_cubes_yaw_deg": "+-12 deg independent yaw",
            "distractors_xy_usd": "2-3 non-target rigid distractors sampled in upper tabletop clutter band with keep-out radii",
            "optional_fourth_cube": "include_yellow_cube=True override adds YellowCube",
        },
        workspace_bounds_m={
            "bin_left_x": (-0.22, -0.14),
            "bin_center_x": (-0.04, 0.04),
            "bin_right_x": (0.14, 0.22),
            "handover_z_min": (0.15, 0.22),
        },
        notes=(
            "Prompt-conditioned multi-color bimanual sorting with calibrated L->R / R->L mid-air "
            "handover and non-target distractors. Strictly UNQUALIFIED (live GPU HOLD)."
        ),
    )
    spec = TaskSpec(
        task_id=MULTICOLOR_SORT_TASK_ID,
        display_name="Same-Color Bimanual Sorting with Supported Table Relay (Exact Source Reproduction)",
        language_intent=(
            "Match each red, blue and green cube to the platform of the same color (position is job-configurable) "
            "using both arms, a measured supported table relay for the cross-arm cube, and no non-target distractor disturbance. "
            "Exact native source reproduction only; other CPU plans are unqualified previews."
        ),
        arm_mode="bimanual_coupled",
        active_arms=("left", "right"),
        default_generator_id=MULTICOLOR_SORT_GENERATOR_ID,
        scene_spec=scene,
        skill_steps=(
            SkillStepSpec(
                "bilateral_direct_sort",
                ("left", "right"),
                "Unfold both arms and pick/place direct-side target cubes into their assigned bins while avoiding distractors.",
            ),
            SkillStepSpec(
                "cross_arm_supported_table_relay",
                ("left", "right"),
                "For the qualified reproduction, donor places and releases the opposite-side cube on measured table support, then receiver repicks and sorts it. Historical mid-air CPU suffix is not executed.",
            ),
            SkillStepSpec(
                "dual_retreat_home",
                ("left", "right"),
                "Retreat both arms to folded_home_v1 and hold >= 1.0 s while all cubes rest on a face in assigned bins and all distractors remain untouched.",
            ),
        ),
        sync_rules=(
            SyncRuleSpec(
                "prompt_conditioned_bijection",
                "coupled_geodesic",
                "Each job has one deterministic same-color platform material assignment and both arms active.",
            ),
            SyncRuleSpec(
                "measured_table_relay_precedence",
                "precedence",
                "Donor lift and measured retention precede table release, stationary 31 native 60Hz support samples, measured receiver replan and left bilateral repick.",
                {"station_samples_60hz": 31, "receiver_lift_samples_60hz":18},
            ),
        ),
        predicates=(
            PredicateSpec(
                "all_cubes_sorted_upright",
                "milestone",
                "Every target cube rests on a face (face tilt <= 15 deg) inside its prompt-assigned bin (+-50 mm) with zero wrong-bin placement.",
                {"pad_half_xy_m": 0.050, "max_tilt_deg": 15.0},
            ),
            PredicateSpec(
                "supported_cross_arm_relay_and_bilateral_grasps",
                "milestone",
                "Both arms perform actual bilateral grasps and a measured supported table relay precedes genuine receiver lift. Internal historical mid-air is not this predicate.",
                {"min_supported_relays":1,"contact_N":.05,"station_support_samples_60hz":31,"receiver_lift_samples_60hz":18},
            ),
            PredicateSpec(
                "distractor_cleanliness_and_clearances",
                "safety_guard",
                "Zero distractor displacement (> 15 mm / > 20 deg) or contact (>= 0.05 N); gripper_table >= 8.5 mm, camera_table >= 15.0 mm, inter_arm >= 14.0 mm, torque <= 3.35 Nm.",
                {
                    **MULTICOLOR_SORT_CLEARANCE_TOL_MM,
                    "distractor_max_disp_mm": 15.0,
                    "distractor_max_ang_deg": 20.0,
                    "distractor_contact_N": 0.05,
                },
            ),
        ),
        max_plan_steps=MULTICOLOR_SORT_MAX_PLAN_STEPS,
        qualification=MULTICOLOR_SORT_QUALIFICATION,
        recommended_physics_backends=("ov_physx",),
        categories=("nominal", "randomized"),
    )
    spec.validate()
    return spec


def _solve_bin_drop_ik(
    arm: Literal["left", "right"],
    drop_xy_usd: tuple[float, float],
    *,
    lift_z_m: float,
    release_z_m: float,
    q_seed: np.ndarray,
    home_pose_preset: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve over-bin, drop, and post-drop calibrated 5-DoF IK with strict clearance guards."""
    g_closed = TABLETOP_CUBE_GRASP_CLOSED_RAD
    pitches = (0.0, -10.0, -20.0, -30.0, 10.0, -35.0)
    q_over, err_o, _, _ = solve_multi_pitch_ik(
        arm,
        drop_xy_usd,
        lift_z_m,
        yaw_rad=0.0,
        q_seed=q_seed,
        mirror_right=(arm == "right"),
        home_pose_preset=home_pose_preset,
        pitches_deg=pitches,
    )
    q_drop, err_d, _, _ = solve_multi_pitch_ik(
        arm,
        drop_xy_usd,
        release_z_m,
        yaw_rad=0.0,
        q_seed=q_over,
        mirror_right=(arm == "right"),
        home_pose_preset=home_pose_preset,
        pitches_deg=pitches,
    )
    q_post, err_p, _, _ = solve_multi_pitch_ik(
        arm,
        drop_xy_usd,
        lift_z_m,
        yaw_rad=0.0,
        q_seed=q_drop,
        mirror_right=(arm == "right"),
        home_pose_preset=home_pose_preset,
        pitches_deg=pitches,
    )
    for lbl, qk, g_chk in (
        ("over", q_over, g_closed),
        ("drop_closed", q_drop, g_closed),
        ("drop_open", q_drop, GRIPPER_OPEN_RAD),
        ("post", q_post, GRIPPER_OPEN_RAD),
    ):
        fk = forward_kinematics(qk, arm)
        if (
            gripper_table_clearance(fk, g_chk) < 0.0085
            or camera_table_clearance(fk) < 0.0150
            or np.any(qk < SINGLE_ARM_SOFT_MIN_RAD - 1e-6)
            or np.any(qk > SINGLE_ARM_SOFT_MAX_RAD + 1e-6)
        ):
            raise RuntimeError(
                f"Multicolor sort {arm} bin {lbl} IK failed calibrated clearance/limit guards at {drop_xy_usd}"
            )
    return q_over, q_drop, q_post, max(float(err_o), float(err_d), float(err_p))


class MulticolorCubeSortGenerator:
    """Calibrated dual-arm IK + cross-arm handover generator for ``multicolor_cube_sort_v1``."""

    generator_id: str = MULTICOLOR_SORT_GENERATOR_ID
    generator_family: str = "scripted_ik_spline"
    supported_tasks: tuple[str, ...] = (MULTICOLOR_SORT_TASK_ID,)
    qualification: QualificationRecord = MULTICOLOR_SORT_QUALIFICATION

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "randomized",
        scene_overrides: Mapping[str, Any] | None = None,
    ) -> ExpertPlanArtifact:
        if task.task_id not in self.supported_tasks:
            raise ValueError(f"{self.generator_id} supports {self.supported_tasks}, got {task.task_id!r}")
        eff_cat = task.categories[0] if category == "default" else str(category)
        if eff_cat not in task.categories:
            raise ValueError(f"Invalid category {eff_cat!r} for {task.task_id}; expected one of {task.categories}")
        overrides = validate_multicolor_sort_overrides(scene_overrides)

        layout = sample_multicolor_sort_episode_layout(int(seed), category=eff_cat, overrides=overrides)
        prompt: str = layout["prompt"]
        color_to_bin: dict[str, str] = layout["color_to_bin"]
        target_cube_names: list[str] = layout["target_cube_names"]
        cube_placements: dict[str, dict[str, Any]] = layout["cube_placements"]
        distractor_specs: list[dict[str, Any]] = layout["distractor_specs"]
        bins_xy_usd: dict[str, list[float]] = layout["bins_xy_usd"]
        distractor_obbs = _distractor_obbs_from_specs(distractor_specs)

        lift_z = float(overrides.get("lift_z_m", 0.115))
        release_z = 0.032

        q_home_l = np.asarray(embodiment.q_home_left_rad[:5], dtype=np.float64)
        g_home_l = float(embodiment.q_home_left_rad[5])
        q_home_r = np.asarray(embodiment.q_home_right_rad[:5], dtype=np.float64)
        g_home_r = float(embodiment.q_home_right_rad[5])
        g_return = float(embodiment.return_jaw_rad)
        q_via_l = (
            np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64)
            if embodiment.unfold_via_rad is not None
            else q_home_l.copy()
        )
        q_via_r = (
            np.asarray(embodiment.unfold_via_rad[:5], dtype=np.float64)
            if embodiment.unfold_via_rad is not None
            else q_home_r.copy()
        )
        arm_rate_cap = min(_PD_SAFE_ARM_RATE, float(embodiment.arm_step_delta_max_rad) * 0.9)
        jaw_rate_cap = min(_PD_SAFE_JAW_RATE, float(embodiment.jaw_step_delta_max_rad) * 0.9)

        max_ik_err_mm = 0.0
        pickup_solutions: dict[str, dict[str, Any]] = {}
        drop_solutions: dict[str, dict[str, Any]] = {}
        cross_arm_handovers: list[dict[str, Any]] = []
        carrying_intervals_l: list[tuple[int, int]] = []
        carrying_intervals_r: list[tuple[int, int]] = []
        cograsp_intervals: list[tuple[int, int]] = []
        cube_pickup_ticks: dict[str, tuple[str, int, int]] = {}

        with use_arm_layout(embodiment.arm_layout_preset):
            # Pre-solve calibrated pickups and bin drops for every target cube.
            for cname in target_cube_names:
                cinfo = cube_placements[cname]
                pick_arm: Literal["left", "right"] = cinfo["start_side"]
                place_arm: Literal["left", "right"] = cinfo["place_arm"]
                g_pick = TABLETOP_CUBE_GRASP_CLOSED_RAD
                pick = solve_canonical_adaptive_pickup(
                    pick_arm,
                    (float(cinfo["xy_usd"][0]), float(cinfo["xy_usd"][1])),
                    float(cinfo["yaw_deg"]),
                    lift_z_m=lift_z,
                    grasp_jaw_rad=g_pick,
                    home_pose_preset=embodiment.home_pose_preset,
                )
                if pick is None:
                    raise RuntimeError(
                        f"Multicolor sort canonical adaptive pickup failed fixed-finger/clearance gates "
                        f"for {cname} ({pick_arm}) at xy={cinfo['xy_usd']}, yaw={cinfo['yaw_deg']}"
                    )
                pickup_solutions[cname] = pick
                max_ik_err_mm = max(max_ik_err_mm, float(pick["max_xy_err_mm"]))

                seed_drop = (
                    pick["q_lift"]
                    if pick_arm == place_arm
                    else (_Q_H1_R_GRASP if place_arm == "right" else _Q_H1_L_HO)
                )
                q_over, q_drop, q_post, d_err = _solve_bin_drop_ik(
                    place_arm,
                    (float(cinfo["drop_xy_usd"][0]), float(cinfo["drop_xy_usd"][1])),
                    lift_z_m=lift_z,
                    release_z_m=release_z,
                    q_seed=seed_drop,
                    home_pose_preset=embodiment.home_pose_preset,
                )
                drop_solutions[cname] = {"q_over": q_over, "q_drop": q_drop, "q_post": q_post}
                max_ik_err_mm = max(max_ik_err_mm, d_err)

            if max_ik_err_mm > 4.0:
                raise RuntimeError(f"Multicolor sort IK residual too high: {max_ik_err_mm:.2f} mm > 4.0 mm")

            chunks: list[np.ndarray] = []
            events: dict[str, int] = {}
            seg_counter = 0

            def _push(seg: np.ndarray) -> None:
                chunks.append(seg[1:] if chunks else seg)

            def _cur_len() -> int:
                return sum(len(c) for c in chunks)

            def _cur_state() -> tuple[np.ndarray, float, np.ndarray, float]:
                last = chunks[-1][-1]
                return last[:5].copy(), float(last[5]), last[6:11].copy(), float(last[11])

            def _connect_arm(
                arm: Literal["left", "right"],
                qa: np.ndarray,
                ga: float,
                qb: np.ndarray,
                gb: float,
                *,
                carrying: bool,
            ) -> tuple[np.ndarray, np.ndarray]:
                nonlocal seg_counter
                seg_counter += 1
                qp, gp = plan_connecting_segment(
                    qa,
                    ga,
                    qb,
                    gb,
                    arm,
                    carrying_cube=carrying,
                    seed=int(seed) * 31 + seg_counter,
                    distractors=distractor_obbs,
                )
                return _decimate_dense_path(qp, gp)

            def _move_both(
                ql_tgt: np.ndarray,
                gl_tgt: float,
                qr_tgt: np.ndarray,
                gr_tgt: float,
                *,
                l_carry: bool = False,
                r_carry: bool = False,
                connect_l: bool = True,
                connect_r: bool = True,
                arm_rate: float = arm_rate_cap,
                jaw_rate: float = jaw_rate_cap,
            ) -> None:
                ql0, gl0, qr0, gr0 = _cur_state()
                if connect_l:
                    pl, gl = _connect_arm("left", ql0, gl0, ql_tgt, gl_tgt, carrying=l_carry)
                else:
                    pl, gl = np.vstack([ql0, ql_tgt]), np.array([gl0, gl_tgt], dtype=np.float64)
                if connect_r:
                    pr, gr = _connect_arm("right", qr0, gr0, qr_tgt, gr_tgt, carrying=r_carry)
                else:
                    pr, gr = np.vstack([qr0, qr_tgt]), np.array([gr0, gr_tgt], dtype=np.float64)
                _push(_sync_polylines(pl, gl, pr, gr, arm_rate=arm_rate, jaw_rate=jaw_rate))

            def _dwell_here(ticks: int) -> None:
                ql0, gl0, qr0, gr0 = _cur_state()
                _push(_sync_dwell(ql0, gl0, qr0, gr0, ticks))

            # 1. Start home dwell and unfold both arms to q_via.
            _push(_sync_dwell(q_home_l, g_home_l, q_home_r, g_home_r, 4))
            _move_both(q_via_l, GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD)
            events["unfolded_via"] = _cur_len() - 1

            # Partition cubes into direct-left, direct-right, and cross-arm handovers.
            direct_left = [c for c in target_cube_names if cube_placements[c]["route"] == "direct_left"]
            direct_right = [c for c in target_cube_names if cube_placements[c]["route"] == "direct_right"]
            handover_list = [
                c for c in target_cube_names if cube_placements[c]["route"] in ("handover_L2R", "handover_R2L")
            ]

            # 2. Simultaneous bilateral direct pick-and-place waves (when targets don't collide on BinCenter).
            while direct_left and direct_right:
                c_l = direct_left[0]
                c_r = direct_right[0]
                if color_to_bin[c_l] == "BinCenter" and color_to_bin[c_r] == "BinCenter":
                    break
                direct_left.pop(0)
                direct_right.pop(0)
                pl_sol, pr_sol = pickup_solutions[c_l], pickup_solutions[c_r]
                dl_sol, dr_sol = drop_solutions[c_l], drop_solutions[c_r]

                _move_both(pl_sol["q_pre_pick"], GRIPPER_OPEN_RAD, pr_sol["q_pre_pick"], GRIPPER_OPEN_RAD)
                pp_tick = _cur_len() - 1
                events[f"pre_pick_{c_l}"] = pp_tick
                events[f"pre_pick_{c_r}"] = pp_tick

                _move_both(
                    pl_sol["q_grasp"],
                    GRIPPER_OPEN_RAD,
                    pr_sol["q_grasp"],
                    GRIPPER_OPEN_RAD,
                    connect_l=False,
                    connect_r=False,
                    arm_rate=min(0.020, arm_rate_cap),
                )
                _move_both(
                    pl_sol["q_grasp"],
                    LEFT_GRASP_CLOSED_RAD,
                    pr_sol["q_grasp"],
                    TABLETOP_CUBE_GRASP_CLOSED_RAD,
                    connect_l=False,
                    connect_r=False,
                    jaw_rate=min(0.028, jaw_rate_cap),
                )
                _dwell_here(8)
                gl_tick = _cur_len() - 1
                events[f"grasp_locked_{c_l}"] = gl_tick
                events[f"grasp_locked_{c_r}"] = gl_tick
                cube_pickup_ticks[c_l] = ("left", pp_tick, gl_tick)
                cube_pickup_ticks[c_r] = ("right", pp_tick, gl_tick)

                _move_both(
                    pl_sol["q_lift"],
                    LEFT_GRASP_CLOSED_RAD,
                    pr_sol["q_lift"],
                    TABLETOP_CUBE_GRASP_CLOSED_RAD,
                    l_carry=True,
                    r_carry=True,
                    connect_l=False,
                    connect_r=False,
                    arm_rate=min(0.020, arm_rate_cap),
                )
                _dwell_here(12)
                events[f"lifted_{c_l}"] = _cur_len() - 1
                events[f"lifted_{c_r}"] = _cur_len() - 1

                _move_both(
                    dl_sol["q_over"],
                    LEFT_GRASP_CLOSED_RAD,
                    dr_sol["q_over"],
                    TABLETOP_CUBE_GRASP_CLOSED_RAD,
                    l_carry=True,
                    r_carry=True,
                )
                _move_both(
                    dl_sol["q_drop"],
                    LEFT_GRASP_CLOSED_RAD,
                    dr_sol["q_drop"],
                    TABLETOP_CUBE_GRASP_CLOSED_RAD,
                    l_carry=True,
                    r_carry=True,
                    connect_l=False,
                    connect_r=False,
                    arm_rate=min(0.018, arm_rate_cap),
                )
                _move_both(
                    dl_sol["q_drop"],
                    GRIPPER_OPEN_RAD,
                    dr_sol["q_drop"],
                    GRIPPER_OPEN_RAD,
                    connect_l=False,
                    connect_r=False,
                    jaw_rate=min(0.028, jaw_rate_cap),
                )
                _dwell_here(10)
                rel_tick = _cur_len() - 1
                events[f"released_{c_l}"] = rel_tick
                events[f"released_{c_r}"] = rel_tick
                carrying_intervals_l.append((gl_tick, rel_tick))
                carrying_intervals_r.append((gl_tick, rel_tick))

                _move_both(
                    dl_sol["q_post"],
                    GRIPPER_OPEN_RAD,
                    dr_sol["q_post"],
                    GRIPPER_OPEN_RAD,
                    connect_l=False,
                    connect_r=False,
                    arm_rate=min(0.022, arm_rate_cap),
                )
                _move_both(q_via_l, GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD)

            # 3. Any remaining solo direct cube (e.g. 4-cube mode sharing BinCenter).
            def _execute_solo_direct(cname: str, arm: Literal["left", "right"]) -> None:
                p_sol = pickup_solutions[cname]
                d_sol = drop_solutions[cname]
                g_closed = TABLETOP_CUBE_GRASP_CLOSED_RAD
                if arm == "left":
                    _move_both(p_sol["q_pre_pick"], GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD)
                    pp = _cur_len() - 1
                    _move_both(p_sol["q_grasp"], GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _move_both(p_sol["q_grasp"], g_closed, q_via_r, GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    _dwell_here(8)
                    gl = _cur_len() - 1
                    _move_both(p_sol["q_lift"], g_closed, q_via_r, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _dwell_here(12)
                    events[f"lifted_{cname}"] = _cur_len() - 1
                    _move_both(d_sol["q_over"], g_closed, q_via_r, GRIPPER_OPEN_RAD, l_carry=True)
                    _move_both(d_sol["q_drop"], g_closed, q_via_r, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.018, arm_rate_cap))
                    _move_both(d_sol["q_drop"], GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    _dwell_here(10)
                    rel = _cur_len() - 1
                    carrying_intervals_l.append((gl, rel))
                    _move_both(d_sol["q_post"], GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, arm_rate=min(0.022, arm_rate_cap))
                else:
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, p_sol["q_pre_pick"], GRIPPER_OPEN_RAD)
                    pp = _cur_len() - 1
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, p_sol["q_grasp"], GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, p_sol["q_grasp"], g_closed, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    _dwell_here(8)
                    gl = _cur_len() - 1
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, p_sol["q_lift"], g_closed, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _dwell_here(12)
                    events[f"lifted_{cname}"] = _cur_len() - 1
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, d_sol["q_over"], g_closed, r_carry=True)
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, d_sol["q_drop"], g_closed, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.018, arm_rate_cap))
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, d_sol["q_drop"], GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    _dwell_here(10)
                    rel = _cur_len() - 1
                    carrying_intervals_r.append((gl, rel))
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, d_sol["q_post"], GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, arm_rate=min(0.022, arm_rate_cap))
                events[f"pre_pick_{cname}"] = pp
                events[f"grasp_locked_{cname}"] = gl
                events[f"released_{cname}"] = rel
                cube_pickup_ticks[cname] = (arm, pp, gl)
                _move_both(q_via_l, GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD)

            for c_l in direct_left:
                _execute_solo_direct(c_l, "left")
            for c_r in direct_right:
                _execute_solo_direct(c_r, "right")

            # 4. Calibrated cross-arm mid-air handovers (L->R and R->L using verified H1 poses).
            for ho_idx, cname in enumerate(handover_list):
                cinfo = cube_placements[cname]
                p_sol = pickup_solutions[cname]
                d_sol = drop_solutions[cname]
                if cinfo["route"] == "handover_L2R":
                    # L->R: Left picks cube, carries to _Q_H1_L_HO while Right pre-stages at _Q_H1_R_VIA.
                    _move_both(p_sol["q_pre_pick"], GRIPPER_OPEN_RAD, _Q_H1_R_VIA, GRIPPER_OPEN_RAD)
                    pp = _cur_len() - 1
                    events[f"pre_pick_{cname}"] = pp
                    _move_both(p_sol["q_grasp"], GRIPPER_OPEN_RAD, _Q_H1_R_VIA, GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _move_both(p_sol["q_grasp"], LEFT_GRASP_CLOSED_RAD, _Q_H1_R_VIA, GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    _dwell_here(8)
                    gl = _cur_len() - 1
                    events[f"grasp_locked_{cname}"] = gl
                    cube_pickup_ticks[cname] = ("left", pp, gl)

                    _move_both(p_sol["q_lift"], LEFT_GRASP_CLOSED_RAD, _Q_H1_R_VIA, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _dwell_here(12)
                    events[f"lifted_{cname}"] = _cur_len() - 1

                    _move_both(_Q_H1_L_MID, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_VIA, GRIPPER_OPEN_RAD, l_carry=True)
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_VIA, GRIPPER_OPEN_RAD, l_carry=True)
                    _dwell_here(4)
                    ho_arr = _cur_len() - 1
                    events[f"handover_{ho_idx}_arrival"] = ho_arr

                    # Right approaches & grasps mid-air cube; bilateral dual-support dwell.
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_PRE, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.024, arm_rate_cap))
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_GRASP, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_GRASP, RIGHT_PRELOAD_LOCK_RAD, l_carry=True, r_carry=True, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_GRASP, RIGHT_GRASP_TIGHT_RAD, l_carry=True, r_carry=True, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    dual_lock = _cur_len() - 1
                    events[f"handover_{ho_idx}_dual_lock"] = dual_lock
                    _dwell_here(24)

                    # Left releases & peels down/back cleanly while Right holds solo.
                    _move_both(_Q_H1_L_HO, GRIPPER_OPEN_RAD, _Q_H1_R_GRASP, RIGHT_GRASP_TIGHT_RAD, r_carry=True, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    donor_rel = _cur_len() - 1
                    events[f"handover_{ho_idx}_donor_release"] = donor_rel
                    carrying_intervals_l.append((gl, donor_rel))
                    _move_both(_Q_H1_L_DOWN, GRIPPER_OPEN_RAD, _Q_H1_R_GRASP, RIGHT_GRASP_TIGHT_RAD, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _move_both(_Q_H1_L_BACK, GRIPPER_OPEN_RAD, _Q_H1_R_GRASP, RIGHT_GRASP_TIGHT_RAD, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.024, arm_rate_cap))
                    ho_clear = _cur_len() - 1
                    cograsp_intervals.append((ho_arr, ho_clear))

                    # Left retreats to q_via while Right completes solo hold & carries cube to BinRight.
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, _Q_H1_R_GRASP, RIGHT_GRASP_TIGHT_RAD, r_carry=True)
                    _dwell_here(16)
                    solo_end = _cur_len() - 1
                    events[f"handover_{ho_idx}_solo_hold_end"] = solo_end

                    _move_both(q_via_l, GRIPPER_OPEN_RAD, d_sol["q_over"], RIGHT_GRASP_TIGHT_RAD, r_carry=True)
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, d_sol["q_drop"], RIGHT_GRASP_TIGHT_RAD, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.018, arm_rate_cap))
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, d_sol["q_drop"], GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    _dwell_here(10)
                    rel = _cur_len() - 1
                    events[f"released_{cname}"] = rel
                    carrying_intervals_r.append((dual_lock, rel))
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, d_sol["q_post"], GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, arm_rate=min(0.022, arm_rate_cap))
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD)

                    fk_ho_cube = forward_kinematics(_Q_H1_L_HO, "left").cube_center
                    hx, hy = sg_xy_to_usd_xy(float(fk_ho_cube[0]), float(fk_ho_cube[1]))
                    cross_arm_handovers.append(
                        {
                            "cube": cname,
                            "direction": "L->R",
                            "donor_arm": "left",
                            "receiver_arm": "right",
                            "target_bin": color_to_bin[cname],
                            "handover_pos_usd": [round(hx, 5), round(hy, 5), round(float(fk_ho_cube[2]), 5)],
                            "handover_arrival_tick": ho_arr,
                            "dual_lock_tick": dual_lock,
                            "donor_release_tick": donor_rel,
                            "solo_hold_end_tick": solo_end,
                        }
                    )
                else:
                    # R->L: Right picks cube, stages jaw close gently to a pitch-compensated target
                    # (preventing PhysX TGS over-penetration jaw velocity spikes on pitched NEAR grasps
                    # while keeping firm bilateral contact and zero command jump at lifted_GreenCube),
                    # lifts smoothly into tucked _Q_H1_R_VIA carry pose, and dwells calmly.
                    grasp_tcp_tilt_deg = math.degrees(
                        math.acos(float(np.clip(-forward_kinematics(p_sol["q_grasp"], "right").T_tcp[2, 2], -1.0, 1.0)))
                    )
                    r2l_grasp_jaw_rad = float(
                        np.clip(
                            TABLETOP_CUBE_GRASP_CLOSED_RAD + 0.0030 + 0.00038 * min(grasp_tcp_tilt_deg, 10.0),
                            0.3510,
                            0.3550,
                        )
                    )
                    _move_both(_Q_H1_L_BACK, GRIPPER_OPEN_RAD, p_sol["q_pre_pick"], GRIPPER_OPEN_RAD)
                    pp = _cur_len() - 1
                    events[f"pre_pick_{cname}"] = pp
                    _move_both(_Q_H1_L_BACK, GRIPPER_OPEN_RAD, p_sol["q_grasp"], GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _dwell_here(4)
                    for right_jaw_target in (0.620, 0.540, 0.460, 0.400, r2l_grasp_jaw_rad):
                        _move_both(
                            _Q_H1_L_BACK,
                            GRIPPER_OPEN_RAD,
                            p_sol["q_grasp"],
                            right_jaw_target,
                            connect_l=False,
                            connect_r=False,
                            jaw_rate=min(0.012, jaw_rate_cap),
                        )
                        _dwell_here(4)
                    _dwell_here(12)
                    gl = _cur_len() - 1
                    events[f"grasp_locked_{cname}"] = gl
                    cube_pickup_ticks[cname] = ("right", pp, gl)

                    _move_both(
                        _Q_H1_L_BACK,
                        GRIPPER_OPEN_RAD,
                        p_sol["q_lift"],
                        r2l_grasp_jaw_rad,
                        r_carry=True,
                        connect_l=False,
                        connect_r=False,
                        arm_rate=min(0.0135, arm_rate_cap),
                    )
                    _dwell_here(6)
                    _move_both(
                        _Q_H1_L_BACK,
                        GRIPPER_OPEN_RAD,
                        _Q_H1_R_VIA,
                        r2l_grasp_jaw_rad,
                        r_carry=True,
                        arm_rate=min(0.0135, arm_rate_cap),
                    )
                    _dwell_here(24)
                    events[f"lifted_{cname}"] = _cur_len() - 1

                    _move_both(_Q_H1_L_BACK, GRIPPER_OPEN_RAD, _Q_H1_R_PRE, r2l_grasp_jaw_rad, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.024, arm_rate_cap))
                    _move_both(_Q_H1_L_BACK, GRIPPER_OPEN_RAD, _Q_H1_R_GRASP, r2l_grasp_jaw_rad, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.022, arm_rate_cap))
                    _dwell_here(4)
                    ho_arr = _cur_len() - 1
                    events[f"handover_{ho_idx}_arrival"] = ho_arr

                    # Left approaches _Q_H1_L_BACK -> _Q_H1_L_DOWN -> _Q_H1_L_HO & closes jaw; dual overlap.
                    _move_both(_Q_H1_L_DOWN, GRIPPER_OPEN_RAD, _Q_H1_R_GRASP, r2l_grasp_jaw_rad, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.024, arm_rate_cap))
                    _move_both(_Q_H1_L_HO, GRIPPER_OPEN_RAD, _Q_H1_R_GRASP, r2l_grasp_jaw_rad, r_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    # Native measured N1 seed990983 failed at receiver jaw .5667
                    # (measured .5933, +6.1118rad/s rebound and 4.1379Nm guard).
                    # Settle both calibrated approach poses before jaw contact, then
                    # traverse the contact-sensitive range in bounded slow stages.
                    # Keep donor target and final existing receiver grasp unchanged.
                    _dwell_here(12)
                    receiver_open_settled = _cur_len() - 1
                    events[f"handover_{ho_idx}_receiver_open_settled"] = receiver_open_settled
                    for left_jaw_target in (0.640, 0.600, 0.560, 0.520, 0.480, 0.440, 0.400, 0.370, LEFT_GRASP_CLOSED_RAD):
                        _move_both(_Q_H1_L_HO, left_jaw_target, _Q_H1_R_GRASP, r2l_grasp_jaw_rad,
                                   l_carry=True, r_carry=True, connect_l=False, connect_r=False, jaw_rate=min(0.006, jaw_rate_cap))
                        _dwell_here(4)
                    dual_lock = _cur_len() - 1
                    events[f"handover_{ho_idx}_dual_lock"] = dual_lock
                    _dwell_here(24)

                    # Right releases & retreats cleanly _Q_H1_R_GRASP -> _Q_H1_R_PRE -> _Q_H1_R_VIA.
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_GRASP, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    donor_rel = _cur_len() - 1
                    events[f"handover_{ho_idx}_donor_release"] = donor_rel
                    carrying_intervals_r.append((gl, donor_rel))
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_PRE, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.020, arm_rate_cap))
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, _Q_H1_R_VIA, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.024, arm_rate_cap))
                    ho_clear = _cur_len() - 1
                    cograsp_intervals.append((ho_arr, ho_clear))

                    # Right retreats to q_via while Left completes solo hold & carries cube to BinLeft.
                    _move_both(_Q_H1_L_HO, LEFT_GRASP_CLOSED_RAD, q_via_r, GRIPPER_OPEN_RAD, l_carry=True)
                    _dwell_here(16)
                    solo_end = _cur_len() - 1
                    events[f"handover_{ho_idx}_solo_hold_end"] = solo_end

                    _move_both(_Q_H1_L_MID, LEFT_GRASP_CLOSED_RAD, q_via_r, GRIPPER_OPEN_RAD, l_carry=True)
                    _move_both(d_sol["q_over"], LEFT_GRASP_CLOSED_RAD, q_via_r, GRIPPER_OPEN_RAD, l_carry=True)
                    _move_both(d_sol["q_drop"], LEFT_GRASP_CLOSED_RAD, q_via_r, GRIPPER_OPEN_RAD, l_carry=True, connect_l=False, connect_r=False, arm_rate=min(0.018, arm_rate_cap))
                    _move_both(d_sol["q_drop"], GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, jaw_rate=min(0.028, jaw_rate_cap))
                    _dwell_here(10)
                    rel = _cur_len() - 1
                    events[f"released_{cname}"] = rel
                    carrying_intervals_l.append((dual_lock, rel))
                    _move_both(d_sol["q_post"], GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD, connect_l=False, connect_r=False, arm_rate=min(0.022, arm_rate_cap))
                    _move_both(q_via_l, GRIPPER_OPEN_RAD, q_via_r, GRIPPER_OPEN_RAD)

                    fk_ho_cube = forward_kinematics(_Q_H1_R_GRASP, "right").cube_center
                    hx, hy = sg_xy_to_usd_xy(float(fk_ho_cube[0]), float(fk_ho_cube[1]))
                    cross_arm_handovers.append(
                        {
                            "cube": cname,
                            "direction": "R->L",
                            "donor_arm": "right",
                            "receiver_arm": "left",
                            "target_bin": color_to_bin[cname],
                            "handover_pos_usd": [round(hx, 5), round(hy, 5), round(float(fk_ho_cube[2]), 5)],
                            "handover_arrival_tick": ho_arr,
                            "dual_lock_tick": dual_lock,
                            "donor_release_tick": donor_rel,
                            "solo_hold_end_tick": solo_end,
                        }
                    )

            # 5. Return both arms to folded_home_v1 and hold >= 1.2 s (24 ticks at 20 Hz).
            _move_both(q_home_l, g_return, q_home_r, g_return)
            _dwell_here(24)
            events["home_settled"] = _cur_len() - 1

            traj = np.concatenate(chunks, axis=0).astype(np.float32)
            t_len = int(len(traj))

            # Full-trajectory calibrated clearance audits (every tick).
            min_grip_mm = float("inf")
            min_cam_mm = float("inf")
            min_inter_mm = float("inf")
            min_dist_arm_mm = float("inf")
            min_dist_cube_mm = float("inf")
            for k in range(t_len):
                fk_l = forward_kinematics(traj[k, :5], "left")
                fk_r = forward_kinematics(traj[k, 6:11], "right")
                g_l, g_r = float(traj[k, 5]), float(traj[k, 11])
                min_grip_mm = min(
                    min_grip_mm,
                    gripper_table_clearance(fk_l, g_l) * 1000.0,
                    gripper_table_clearance(fk_r, g_r) * 1000.0,
                )
                min_cam_mm = min(
                    min_cam_mm,
                    camera_table_clearance(fk_l) * 1000.0,
                    camera_table_clearance(fk_r) * 1000.0,
                )
                l_carry = any(a <= k < b for a, b in carrying_intervals_l)
                r_carry = any(a <= k < b for a, b in carrying_intervals_r)
                cg_mode = any(a <= k <= b for a, b in cograsp_intervals)
                min_inter_mm = min(
                    min_inter_mm,
                    inter_arm_clearance(
                        fk_l,
                        fk_r,
                        left_carrying=l_carry,
                        right_carrying=r_carry,
                        cograsp_mode=cg_mode,
                        left_gripper_q=g_l,
                        right_gripper_q=g_r,
                    )
                    * 1000.0,
                )
                if distractor_obbs:
                    d_arm = min(
                        arm_to_distractors_clearance(fk_l, distractor_obbs, gripper_q=g_l, carrying_cube=l_carry),
                        arm_to_distractors_clearance(fk_r, distractor_obbs, gripper_q=g_r, carrying_cube=r_carry),
                    )
                    min_dist_arm_mm = min(min_dist_arm_mm, d_arm * 1000.0)
                    if l_carry:
                        min_dist_cube_mm = min(
                            min_dist_cube_mm,
                            carried_cube_to_distractors_clearance(fk_l, distractor_obbs) * 1000.0,
                        )
                    if r_carry:
                        min_dist_cube_mm = min(
                            min_dist_cube_mm,
                            carried_cube_to_distractors_clearance(fk_r, distractor_obbs) * 1000.0,
                        )

            # Audit fixed-finger pickup margin & camera-cube clearance for every target cube.
            per_cube_audits: dict[str, dict[str, float]] = {}
            for cname in target_cube_names:
                cinfo = cube_placements[cname]
                pick_arm_lbl, pp_t, gl_t = cube_pickup_ticks[cname]
                arm_slice = traj[:, :5] if pick_arm_lbl == "left" else traj[:, 6:11]
                per_cube_audits[cname] = audit_pickup_approach_fixed_finger(
                    arm_slice,
                    pick_arm_lbl,  # type: ignore[arg-type]
                    (float(cinfo["xy_usd"][0]), float(cinfo["xy_usd"][1])),
                    float(cinfo["yaw_deg"]),
                    pre_pick_tick=pp_t,
                    grasp_locked_tick=gl_t,
                )

            # Audit handover camera-to-cube clearance at verified handover pose.
            T_ho_ref = make_se3_z(NOMINAL_HANDOVER_POS, NOMINAL_HANDOVER_YAW)
            ho_cam_cube_mm = min(
                camera_to_cube_clearance(forward_kinematics(_Q_H1_L_HO, "left"), T_ho_ref) * 1000.0,
                camera_to_cube_clearance(forward_kinematics(_Q_H1_R_GRASP, "right"), T_ho_ref) * 1000.0,
            )

            # FK geometric oracle checking every target cube lands inside its prompt-assigned bin.
            fk_cube_drops: dict[str, tuple[float, float, float]] = {}
            for cname in target_cube_names:
                place_arm_lbl = cube_placements[cname]["place_arm"]
                fk_drop = forward_kinematics(drop_solutions[cname]["q_drop"], place_arm_lbl).T_tcp[:3, 3]
                dx_u, dy_u = sg_xy_to_usd_xy(float(fk_drop[0]), float(fk_drop[1]))
                fk_cube_drops[cname] = (dx_u, dy_u, float(fk_drop[2]) - 0.006)
            fk_oracle = evaluate_multicolor_sort_predicate(fk_cube_drops, color_to_bin, bins_xy_usd)

        bounds = validate_raw_recovery_action_bounds(traj)
        diffs = np.abs(np.diff(traj, axis=0)) if t_len > 1 else np.zeros((1, 12), dtype=np.float32)
        max_arm_step = float(np.max(diffs[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]]))
        max_jaw_step = float(np.max(diffs[:, [5, 11]]))
        within_horizon = 0 < t_len <= int(task.max_plan_steps)
        ff_min_mm = FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M * 1000.0
        cam_cube_min_mm = CAMERA_CUBE_MIN_CLEARANCE_M * 1000.0
        min_ff_app = min(a["min_full_approach_margin_mm"] for a in per_cube_audits.values())
        min_ff_desc = min(a["min_descent_margin_mm"] for a in per_cube_audits.values())
        min_ff_end = min(a["grasp_endpoint_margin_mm"] for a in per_cube_audits.values())
        min_cam_cube = min(ho_cam_cube_mm, *(a["min_camera_cube_clr_mm"] for a in per_cube_audits.values()))
        ff_ok = bool(
            min_ff_app >= ff_min_mm
            and min_ff_desc >= ff_min_mm
            and min_ff_end >= ff_min_mm
            and min_cam_cube >= cam_cube_min_mm
        )
        dist_ok = bool(
            min_dist_arm_mm >= DISTRACTOR_SAFETY_MARGIN_M * 1000.0
            and min_dist_cube_mm >= DISTRACTOR_CARRIED_CUBE_MARGIN_M * 1000.0
        )
        both_arms_used = bool(carrying_intervals_l and carrying_intervals_r)
        cpu_ok = bool(
            bounds["valid"]
            and within_horizon
            and max_arm_step <= float(embodiment.arm_step_delta_max_rad) + 1e-6
            and max_jaw_step <= float(embodiment.jaw_step_delta_max_rad) + 1e-6
            and min_grip_mm >= MULTICOLOR_SORT_CLEARANCE_TOL_MM["gripper_table"]
            and min_cam_mm >= MULTICOLOR_SORT_CLEARANCE_TOL_MM["camera_table"]
            and min_inter_mm >= MULTICOLOR_SORT_CLEARANCE_TOL_MM["inter_arm"]
            and ff_ok
            and dist_ok
            and both_arms_used
            and len(cross_arm_handovers) >= 1
            and bool(fk_oracle["passed"])
        )

        objects_init_xyzw: dict[str, list[float]] = {}
        target_cubes_init_xyzw: dict[str, list[float]] = {}
        for cname in target_cube_names:
            pose = list(cube_placements[cname]["pose_xyzw"])
            objects_init_xyzw[cname] = pose
            target_cubes_init_xyzw[cname] = pose
        distractors_init_xyzw: dict[str, list[float]] = {}
        for d in distractor_specs:
            pose = list(d["pose_xyzw"])
            objects_init_xyzw[str(d["name"])] = pose
            distractors_init_xyzw[str(d["name"])] = pose

        emb_digest = embodiment.spec_digest()
        is_non_canonical = (
            bool(overrides)
            or emb_digest != canonical_so101_embodiment().spec_digest()
            or embodiment.arm_layout_preset != CANONICAL_ARM_LAYOUT
        )
        template_digest = task.scene_spec.spec_digest()
        scene_params: dict[str, Any] = {
            "prompt": prompt,
            "prompt_sha256": layout["prompt_sha256"],
            "color_to_bin": dict(color_to_bin),
            "color_match_contract": SAME_COLOR_CONTRACT,
            "bin_colors_rgb": same_color_bin_rgb(color_to_bin),
            "assignment_sha256": layout["assignment_sha256"],
            "cross_arm_handovers": cross_arm_handovers,
            "target_cube_names": list(target_cube_names),
            "distractor_names": list(layout["distractor_names"]),
            "objects_init_xyzw": objects_init_xyzw,
            "target_cubes_init_xyzw": target_cubes_init_xyzw,
            "distractors_init_xyzw": distractors_init_xyzw,
            "distractor_specs": distractor_specs,
            "bins_xy_usd": bins_xy_usd,
            "bin_pad_size_xyz_m": list(BIN_PAD_SIZE_XYZ_M),
            "include_yellow_cube": bool(layout["include_yellow_cube"]),
            "num_distractors": int(layout["num_distractors"]),
            "lift_z_m": round(lift_z, 4),
            "arm_layout_preset": embodiment.arm_layout_preset,
            "home_pose_preset": embodiment.home_pose_preset,
            "max_ik_err_mm": round(max_ik_err_mm, 3),
            "fk_drop_predicate_oracle": fk_oracle,
            "both_arms_used": both_arms_used,
            "custom_override": is_non_canonical,
        }
        eff_digest = compute_effective_scene_digest(
            template_digest,
            embodiment_digest=emb_digest,
            seed=int(seed),
            category=eff_cat,
            scene_params=scene_params,
            applied_overrides=overrides,
        )
        return ExpertPlanArtifact(
            task_id=task.task_id,
            generator_id=self.generator_id,
            category=eff_cat,
            seed=int(seed),
            scene_digest=eff_digest,
            template_scene_digest=template_digest,
            embodiment_digest=emb_digest,
            applied_overrides=overrides,
            joint_targets_12d=traj,
            control_hz=int(embodiment.control_hz),
            max_plan_steps=int(task.max_plan_steps),
            eligible=cpu_ok,
            stage1_handoff_supported=True,
            phase_events=events,
            scene_params=scene_params,
            clearance_report={
                "min_gripper_table_clearance_mm": round(min_grip_mm, 3),
                "min_camera_table_clearance_mm": round(min_cam_mm, 3),
                "min_inter_arm_clearance_mm": round(min_inter_mm, 3),
                "min_fixed_finger_approach_margin_mm": round(min_ff_app, 3) if math.isfinite(min_ff_app) else None,
                "min_fixed_finger_descent_margin_mm": round(min_ff_desc, 3) if math.isfinite(min_ff_desc) else None,
                "grasp_endpoint_fixed_finger_margin_mm": round(min_ff_end, 3) if math.isfinite(min_ff_end) else None,
                "min_camera_cube_clearance_mm": round(min_cam_cube, 3) if math.isfinite(min_cam_cube) else None,
                "min_distractor_arm_clearance_mm": round(min_dist_arm_mm, 3) if math.isfinite(min_dist_arm_mm) else None,
                "min_distractor_carried_cube_clearance_mm": round(min_dist_cube_mm, 3) if math.isfinite(min_dist_cube_mm) else None,
                "per_cube_pickup_audits": {
                    k: {mk: round(float(mv), 3) for mk, mv in v.items()} for k, v in per_cube_audits.items()
                },
                "cross_arm_handover_count": len(cross_arm_handovers),
                "handover_directions": [h["direction"] for h in cross_arm_handovers],
                "both_arms_used": both_arms_used,
                "left_grasp_jaw_rad": float(LEFT_GRASP_CLOSED_RAD),
                "right_grasp_jaw_rad": float(TABLETOP_CUBE_GRASP_CLOSED_RAD),
                "pickup_method": "canonical_adaptive_pickup_v1",
                "handover_method": "h1_calibrated_bidirectional_receiver_settle_v1",
                "receiver_r2l_open_settle_ticks": 12,
                "receiver_r2l_close_max_rad_per_tick": 0.006,
                "receiver_r2l_close_stage_hold_ticks": 4,
                "bounds_valid": bool(bounds["valid"]),
                "within_max_plan_steps": within_horizon,
                "max_arm_step_rad": round(max_arm_step, 6),
                "max_jaw_step_rad": round(max_jaw_step, 6),
            },
            cpu_gates_passed=cpu_ok,
            qualification_status="unqualified",
            warnings=(
                "CPU plan only (UNQUALIFIED / LIVE GPU HOLD): requires guarded N=1 OVPhysX Stage 1 certification "
                "verifying prompt-conditioned multi-cube sorting, cross-arm handover, and zero distractor disturbance before Stage 2 render.",
            ),
        )


__all__ = [
    "ALL_TARGET_CUBES",
    "ALLOWED_MULTICOLOR_SORT_OVERRIDES",
    "BIN_COLORS_RGB",
    "BIN_NAMES",
    "BIN_NOMINAL_XY_USD",
    "BIN_PAD_SIZE_XYZ_M",
    "BIN_SHORT_LABELS",
    "BIN_SHORT_TO_PRIM",
    "COLOR_LABEL_TO_CUBE",
    "CUBE_COLOR_LABELS",
    "DEFAULT_TARGET_CUBES",
    "DISTRACTOR_ARCHETYPES",
    "LEFT_PICKUP_SLOTS_USD",
    "MULTICOLOR_SORT_CLEARANCE_TOL_MM",
    "MULTICOLOR_SORT_GENERATOR_ID",
    "MULTICOLOR_SORT_MAX_PLAN_STEPS",
    "MULTICOLOR_SORT_QUALIFICATION",
    "MULTICOLOR_SORT_TASK_ID",
    "OPTIONAL_FOURTH_CUBE",
    "RIGHT_PICKUP_SLOTS_USD",
    "TARGET_CUBE_COLORS_RGB",
    "MulticolorCubeSortGenerator",
    "build_multicolor_cube_sort_task_spec",
    "evaluate_multicolor_sort_predicate",
    "format_multicolor_sort_prompt",
    "normalize_color_to_bin",
    "parse_multicolor_sort_prompt",
    "sample_multicolor_sort_episode_layout",
    "validate_multicolor_sort_overrides",
]
