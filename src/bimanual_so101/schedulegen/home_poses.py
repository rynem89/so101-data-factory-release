"""Separately versioned SO-101 starting/return home-pose registry (ScheduleGen mirror).

Mirrors ``legacy-project/configs/home_pose_presets.json`` with
0.000e+00 floating-point parity. ``home_zero_v1`` (q=0) remains the default
everywhere; ``folded_home_v1`` is strictly opt-in.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

HOME_POSE_PRESET_ZERO: str = "home_zero_v1"
HOME_POSE_PRESET_FOLDED: str = "folded_home_v1"
DEFAULT_HOME_POSE_PRESET: str = HOME_POSE_PRESET_ZERO
VALID_HOME_POSE_PRESETS: tuple[str, ...] = (
    HOME_POSE_PRESET_ZERO,
    HOME_POSE_PRESET_FOLDED,
)

from bimanual_so101.core.paths import HOME_POSE_PRESETS_JSON_PATH as DEFAULT_HOME_POSE_PRESETS_JSON

HOME_POSE_PRESETS: dict[str, dict[str, Any]] = {
    HOME_POSE_PRESET_ZERO: {
        "name": HOME_POSE_PRESET_ZERO,
        "display_name": "Legacy Zero Home (Default)",
        "description": (
            "Legacy q=0 starting and return home pose (default everywhere for "
            "backward compatibility with existing datasets, checkpoints, and baselines)."
        ),
        "q_left_rad": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "q_right_rad": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "return_jaw_rad": 0.7853981633974483,
        "unfold_via_rad": None,
        "timing_profile": {
            "name": "home_zero_v1",
            "max_plan_steps": 850,
            "strict_max_steps": 900,
            "realworld_max_steps": 1500,
        },
    },
    HOME_POSE_PRESET_FOLDED: {
        "name": HOME_POSE_PRESET_FOLDED,
        "display_name": "Compact Folded-Back Home (v1)",
        "description": (
            "Symmetric compact folded-back starting and return home pose clearing "
            "t=0 tabletop sightlines with >= 0.165 rad joint-limit margin, >= 8.8 mm "
            "self clearance, >= 29.4 mm non-wrist camera_mount clearance, and >= 23.3 mm "
            "table clearance."
        ),
        "q_left_rad": (0.0, -1.58, 1.46, 1.1, 0.0, 0.0),
        "q_right_rad": (0.0, -1.58, 1.46, 1.1, 0.0, 0.0),
        "return_jaw_rad": 0.0,
        "unfold_via_rad": (0.0, -0.7, 0.65, 0.35, 0.0, 0.7853981633974483),
        "timing_profile": {
            "name": "folded_v1",
            "max_plan_steps": 1000,
            "strict_max_steps": 1050,
            "realworld_max_steps": 1650,
        },
    },
}


def validate_home_pose_preset(name: str | None) -> str:
    """Validate and return a canonical home-pose preset name (None -> default)."""
    if name is None or not str(name).strip():
        return DEFAULT_HOME_POSE_PRESET
    key = str(name).strip()
    if key not in HOME_POSE_PRESETS:
        raise ValueError(
            f"Unsupported home_pose_preset {key!r}; expected one of {VALID_HOME_POSE_PRESETS}"
        )
    return key


def resolve_home_pose_preset(name: str | None = None) -> dict[str, Any]:
    """Return a deep copy of the named home-pose preset definition."""
    key = validate_home_pose_preset(name)
    return copy.deepcopy(HOME_POSE_PRESETS[key])


def home_pose_q5(name: str | None = None, arm: str = "left") -> np.ndarray:
    """Return 5-DoF arm joint vector (rad) for the requested home-pose preset."""
    spec = resolve_home_pose_preset(name)
    field = "q_left_rad" if arm == "left" else "q_right_rad"
    return np.asarray(spec[field][:5], dtype=np.float64).copy()


def home_pose_unfold_via_q5(name: str | None = None) -> np.ndarray | None:
    """Return optional 5-DoF unfold/refold clearance waypoint (rad), or None."""
    spec = resolve_home_pose_preset(name)
    via = spec.get("unfold_via_rad")
    if via is None:
        return None
    return np.asarray(via[:5], dtype=np.float64).copy()


def home_pose_return_jaw_rad(name: str | None = None) -> float:
    """Return target jaw angle (rad) held during return/dwell at the home pose."""
    spec = resolve_home_pose_preset(name)
    return float(spec["return_jaw_rad"])


def resolve_home_timing_profile(name: str | None = None) -> dict[str, Any]:
    """Return a copy of the timing profile dict for ``name``."""
    spec = resolve_home_pose_preset(name)
    return copy.deepcopy(spec["timing_profile"])


def load_home_pose_presets_library(
    json_path: str | Path | None = None,
    *,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Load ``home_pose_presets.json`` and optionally enforce 0.000e+00 parity."""
    path = DEFAULT_HOME_POSE_PRESETS_JSON if json_path is None else Path(json_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if verify_parity:
        if raw.get("default_home_pose_preset") != DEFAULT_HOME_POSE_PRESET:
            raise AssertionError(
                f"default_home_pose_preset mismatch: {raw.get('default_home_pose_preset')!r} != {DEFAULT_HOME_POSE_PRESET!r}"
            )
        if tuple(raw.get("valid_home_pose_presets", ())) != VALID_HOME_POSE_PRESETS:
            raise AssertionError(
                f"valid_home_pose_presets mismatch: {raw.get('valid_home_pose_presets')!r} != {VALID_HOME_POSE_PRESETS!r}"
            )
        for pname, ref in HOME_POSE_PRESETS.items():
            cur = raw["home_pose_presets"][pname]
            for fk in ("q_left_rad", "q_right_rad"):
                if not np.array_equal(
                    np.asarray(ref[fk], dtype=np.float64),
                    np.asarray(cur[fk], dtype=np.float64),
                ):
                    raise AssertionError(f"Parity drift in {pname}.{fk}: {cur[fk]} != {ref[fk]}")
            if not math.isclose(float(ref["return_jaw_rad"]), float(cur["return_jaw_rad"]), rel_tol=0.0, abs_tol=0.0):
                raise AssertionError(f"Parity drift in {pname}.return_jaw_rad")
            if ref["unfold_via_rad"] is None:
                if cur["unfold_via_rad"] is not None:
                    raise AssertionError(f"Expected None unfold_via_rad in {pname}")
            else:
                if cur["unfold_via_rad"] is None or not np.array_equal(
                    np.asarray(ref["unfold_via_rad"], dtype=np.float64),
                    np.asarray(cur["unfold_via_rad"], dtype=np.float64),
                ):
                    raise AssertionError(f"Parity drift in {pname}.unfold_via_rad")
            if cur["timing_profile"] != ref["timing_profile"]:
                raise AssertionError(
                    f"Parity drift in {pname}.timing_profile: {cur['timing_profile']} != {ref['timing_profile']}"
                )
    return raw


__all__ = [
    "DEFAULT_HOME_POSE_PRESET",
    "DEFAULT_HOME_POSE_PRESETS_JSON",
    "HOME_POSE_PRESETS",
    "HOME_POSE_PRESET_FOLDED",
    "HOME_POSE_PRESET_ZERO",
    "VALID_HOME_POSE_PRESETS",
    "home_pose_q5",
    "home_pose_return_jaw_rad",
    "home_pose_unfold_via_q5",
    "load_home_pose_presets_library",
    "resolve_home_pose_preset",
    "resolve_home_timing_profile",
    "validate_home_pose_preset",
]
