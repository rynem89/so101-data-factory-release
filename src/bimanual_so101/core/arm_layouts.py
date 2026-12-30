"""Shared physics-backed switchable bimanual SO-101 arm layout registry.

All pure-CPU preset definitions, base SE(3) transforms, pedestal obstacle boxes,
and JSON parity validators import cleanly without Kit, Isaac Lab, or PyTorch.
Isaac Lab scene configuration imports stay strictly lazy inside
``apply_arm_layout_preset_to_env_cfg`` so ``scene.py`` remains untouched while
PhysX articulation roots and kinematic shoulder pedestal stands move accurately.
"""
from __future__ import annotations

from .paths import ARM_LAYOUT_PRESETS_JSON_PATH

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

ARM_LAYOUT_PRESET_PARALLEL: str = "tabletop_parallel_v1"
ARM_LAYOUT_PRESET_CONVERGENT: str = "tabletop_convergent_v1"
ARM_LAYOUT_PRESET_ALOHA: str = "side_opposed_aloha_v1"
ARM_LAYOUT_PRESET_HUMANOID: str = "humanoid_shoulder_v1"
DEFAULT_ARM_LAYOUT_PRESET: str = ARM_LAYOUT_PRESET_PARALLEL
VALID_ARM_LAYOUT_PRESETS: tuple[str, ...] = (
    ARM_LAYOUT_PRESET_PARALLEL,
    ARM_LAYOUT_PRESET_CONVERGENT,
    ARM_LAYOUT_PRESET_ALOHA,
    ARM_LAYOUT_PRESET_HUMANOID,
)

DEFAULT_ARM_LAYOUT_PRESETS_JSON: Path = (
    ARM_LAYOUT_PRESETS_JSON_PATH
)

# Canonical USD -> ScheduleGen rigid transform:
# x_sg = y_usd + 0.30, y_sg = -x_usd, z_sg = z_usd (RotZ(-90 deg) + trans(0.30, 0, 0))
T_SG_FROM_USD: np.ndarray = np.array(
    [
        [0.0, 1.0, 0.0, 0.30],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Bit-exact mirror of configs/arm_layout_presets.json (0.000e+00 float diff).
ARM_LAYOUT_PRESETS: dict[str, dict[str, Any]] = {
    ARM_LAYOUT_PRESET_PARALLEL: {
        "name": ARM_LAYOUT_PRESET_PARALLEL,
        "display_name": "Tabletop Parallel (Default)",
        "description": (
            "Exact legacy scene.py bimanual tabletop mounting at x=+-0.25 m, y=-0.30 m "
            "facing +Y with mid-air handover at (0.0, -0.27, 0.18) m."
        ),
        "left_arm": {
            "pos_m": (-0.25, -0.3, -0.030081),
            "quat_wxyz": (0.0, 0.0, 0.0, 1.0),
            "quat_xyzw": (0.0, 0.0, 1.0, 0.0),
            "euler_deg_xyz": (0.0, 0.0, 180.0),
            "base_xy_m": (-0.25, -0.3),
        },
        "right_arm": {
            "pos_m": (0.25, -0.3, -0.030081),
            "quat_wxyz": (0.0, 0.0, 0.0, 1.0),
            "quat_xyzw": (0.0, 0.0, 1.0, 0.0),
            "euler_deg_xyz": (0.0, 0.0, 180.0),
            "base_xy_m": (0.25, -0.3),
        },
        "handover_center_m": (0.0, -0.27, 0.18),
        "handover_pos_sg_m": (0.03, 0.0, 0.18),
        "distractor_exclusion": {
            "left_base_xy_m": (-0.25, -0.3),
            "right_base_xy_m": (0.25, -0.3),
            "handover_xy_m": (0.0, -0.27),
            "base_exclusion_radius_m": 0.15,
            "handover_exclusion_radius_m": 0.11,
        },
        "pedestal_boxes": (),
        "visual_mount_brackets": (),
        "verified_cpu_metrics": {
            "val_random_27_passed": 27,
            "val_random_27_total": 27,
            "pickup_nominal_limit_margin_deg": 10.5,
            "pickup_val27_min_limit_margin_deg": 6.1,
            "handover_limit_margin_deg": 18.2,
            "handover_pregrasp_limit_margin_deg": 5.9,
            "handover_ik_residual_mm": 0.0,
            "bin_drop_limit_margin_deg": 15.7,
            "home_tcp_gap_mm": 500.0,
            "home_min_wrist_cam_z_mm": 212.6,
        },
    },
    ARM_LAYOUT_PRESET_CONVERGENT: {
        "name": ARM_LAYOUT_PRESET_CONVERGENT,
        "display_name": "Tabletop Convergent (Ergonomic +-28 deg)",
        "description": (
            "Ergonomic human-desk bimanual layout with bases widened to x=+-0.33 m, y=-0.26 m "
            "and yawed 28 deg inward toward workspace center, opening the central ego corridor "
            "with 2.6x higher handover margin."
        ),
        "left_arm": {
            "pos_m": (-0.33, -0.26, -0.030081),
            "quat_wxyz": (0.24192189559966767, 0.0, 0.0, 0.9702957262759965),
            "quat_xyzw": (0.0, 0.0, 0.9702957262759965, 0.24192189559966767),
            "euler_deg_xyz": (0.0, 0.0, 152.0),
            "base_xy_m": (-0.33, -0.26),
        },
        "right_arm": {
            "pos_m": (0.33, -0.26, -0.030081),
            "quat_wxyz": (0.24192189559966767, 0.0, 0.0, -0.9702957262759965),
            "quat_xyzw": (0.0, 0.0, -0.9702957262759965, 0.24192189559966767),
            "euler_deg_xyz": (0.0, 0.0, -152.0),
            "base_xy_m": (0.33, -0.26),
        },
        "handover_center_m": (0.0, -0.2402, 0.18),
        "handover_pos_sg_m": (0.0598, 0.0, 0.18),
        "distractor_exclusion": {
            "left_base_xy_m": (-0.33, -0.26),
            "right_base_xy_m": (0.33, -0.26),
            "handover_xy_m": (0.0, -0.2402),
            "base_exclusion_radius_m": 0.15,
            "handover_exclusion_radius_m": 0.11,
        },
        "pedestal_boxes": (),
        "visual_mount_brackets": (),
        "verified_cpu_metrics": {
            "val_random_27_passed": 27,
            "val_random_27_total": 27,
            "pickup_nominal_limit_margin_deg": 15.2,
            "pickup_val27_min_limit_margin_deg": 11.2,
            "handover_limit_margin_deg": 47.9,
            "handover_pregrasp_limit_margin_deg": 29.8,
            "handover_ik_residual_mm": 0.0,
            "bin_drop_limit_margin_deg": 10.4,
            "home_tcp_gap_mm": 316.0,
            "home_min_wrist_cam_z_mm": 212.6,
        },
    },
    ARM_LAYOUT_PRESET_ALOHA: {
        "name": ARM_LAYOUT_PRESET_ALOHA,
        "display_name": "Side-Opposed ALOHA (+-70 deg)",
        "description": (
            "ALOHA / Trossen side-opposed bimanual mounting at x=+-0.42 m, y=-0.22 m "
            "facing 70 deg inward (+X/+Y and -X/+Y) for a wide-open central torso corridor "
            "and 63 deg handover margin."
        ),
        "left_arm": {
            "pos_m": (-0.42, -0.22, -0.030081),
            "quat_wxyz": (0.573576436351046, 0.0, 0.0, 0.8191520442889918),
            "quat_xyzw": (0.0, 0.0, 0.8191520442889918, 0.573576436351046),
            "euler_deg_xyz": (0.0, 0.0, 110.0),
            "base_xy_m": (-0.42, -0.22),
        },
        "right_arm": {
            "pos_m": (0.42, -0.22, -0.030081),
            "quat_wxyz": (0.573576436351046, 0.0, 0.0, -0.8191520442889918),
            "quat_xyzw": (0.0, 0.0, -0.8191520442889918, 0.573576436351046),
            "euler_deg_xyz": (0.0, 0.0, -110.0),
            "base_xy_m": (0.42, -0.22),
        },
        "handover_center_m": (0.0, -0.2125, 0.18),
        "handover_pos_sg_m": (0.0875, 0.0, 0.18),
        "distractor_exclusion": {
            "left_base_xy_m": (-0.42, -0.22),
            "right_base_xy_m": (0.42, -0.22),
            "handover_xy_m": (0.0, -0.2125),
            "base_exclusion_radius_m": 0.15,
            "handover_exclusion_radius_m": 0.11,
        },
        "pedestal_boxes": (),
        "visual_mount_brackets": (),
        "verified_cpu_metrics": {
            "val_random_27_passed": 27,
            "val_random_27_total": 27,
            "pickup_nominal_limit_margin_deg": 16.5,
            "pickup_val27_min_limit_margin_deg": 14.6,
            "handover_limit_margin_deg": 63.4,
            "handover_pregrasp_limit_margin_deg": 59.2,
            "handover_ik_residual_mm": 0.0,
            "bin_drop_limit_margin_deg": 9.1,
            "home_tcp_gap_mm": 154.0,
            "home_min_wrist_cam_z_mm": 212.6,
        },
    },
    ARM_LAYOUT_PRESET_HUMANOID: {
        "name": ARM_LAYOUT_PRESET_HUMANOID,
        "display_name": "Humanoid Shoulder (+25 cm, 35 deg Cant)",
        "description": (
            "Elevated & forward-canted humanoid shoulder mounting at x=+-0.32 m, y=-0.26 m, "
            "z=+0.22 m pitched +35 deg downward on real kinematic studio shoulder pedestal stands "
            "with flush angled mounting brackets and chest-height handover at (0.0, -0.1898, 0.28) m."
        ),
        "left_arm": {
            "pos_m": (-0.32, -0.26, 0.22),
            "quat_wxyz": (0.0, 0.0, 0.3007057995042731, 0.9537169507482269),
            "quat_xyzw": (0.0, 0.3007057995042731, 0.9537169507482269, 0.0),
            "euler_deg_xyz": (35.0, 0.0, 180.0),
            "base_xy_m": (-0.32, -0.26),
        },
        "right_arm": {
            "pos_m": (0.32, -0.26, 0.22),
            "quat_wxyz": (0.0, 0.0, 0.3007057995042731, 0.9537169507482269),
            "quat_xyzw": (0.0, 0.3007057995042731, 0.9537169507482269, 0.0),
            "euler_deg_xyz": (35.0, 0.0, 180.0),
            "base_xy_m": (0.32, -0.26),
        },
        "handover_center_m": (0.0, -0.1898, 0.28),
        "handover_pos_sg_m": (0.1102, 0.0, 0.28),
        "distractor_exclusion": {
            "left_base_xy_m": (-0.34, -0.285),
            "right_base_xy_m": (0.3, -0.285),
            "handover_xy_m": (0.0, -0.1898),
            "base_exclusion_radius_m": 0.16,
            "handover_exclusion_radius_m": 0.11,
        },
        "pedestal_boxes": (
            {
                "name": "left_shoulder_pedestal_column",
                "prim_name": "LeftShoulderPedestalColumn",
                "center_m": (-0.34, -0.285, 0.104),
                "size_m": (0.116, 0.11, 0.208),
                "quat_wxyz": (1.0, 0.0, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "color_rgb": (0.16, 0.17, 0.19),
                "roughness": 0.55,
                "center_sg_m": (0.015, 0.34, 0.104),
                "size_sg_m": (0.11, 0.116, 0.208),
            },
            {
                "name": "left_shoulder_pedestal_foot",
                "prim_name": "LeftShoulderPedestalFoot",
                "center_m": (-0.34, -0.285, 0.009),
                "size_m": (0.146, 0.14, 0.018),
                "quat_wxyz": (1.0, 0.0, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "color_rgb": (0.11, 0.12, 0.14),
                "roughness": 0.45,
                "center_sg_m": (0.015, 0.34, 0.009),
                "size_sg_m": (0.14, 0.146, 0.018),
            },
            {
                "name": "left_shoulder_pedestal_back",
                "prim_name": "LeftShoulderPedestalBack",
                "center_m": (-0.34, -0.322, 0.15),
                "size_m": (0.116, 0.044, 0.3),
                "quat_wxyz": (1.0, 0.0, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "color_rgb": (0.22, 0.23, 0.26),
                "roughness": 0.5,
                "center_sg_m": (-0.022, 0.34, 0.15),
                "size_sg_m": (0.044, 0.116, 0.3),
            },
            {
                "name": "right_shoulder_pedestal_column",
                "prim_name": "RightShoulderPedestalColumn",
                "center_m": (0.3, -0.285, 0.104),
                "size_m": (0.116, 0.11, 0.208),
                "quat_wxyz": (1.0, 0.0, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "color_rgb": (0.16, 0.17, 0.19),
                "roughness": 0.55,
                "center_sg_m": (0.015, -0.3, 0.104),
                "size_sg_m": (0.11, 0.116, 0.208),
            },
            {
                "name": "right_shoulder_pedestal_foot",
                "prim_name": "RightShoulderPedestalFoot",
                "center_m": (0.3, -0.285, 0.009),
                "size_m": (0.146, 0.14, 0.018),
                "quat_wxyz": (1.0, 0.0, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "color_rgb": (0.11, 0.12, 0.14),
                "roughness": 0.45,
                "center_sg_m": (0.015, -0.3, 0.009),
                "size_sg_m": (0.14, 0.146, 0.018),
            },
            {
                "name": "right_shoulder_pedestal_back",
                "prim_name": "RightShoulderPedestalBack",
                "center_m": (0.3, -0.322, 0.15),
                "size_m": (0.116, 0.044, 0.3),
                "quat_wxyz": (1.0, 0.0, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "color_rgb": (0.22, 0.23, 0.26),
                "roughness": 0.5,
                "center_sg_m": (-0.022, -0.3, 0.15),
                "size_sg_m": (0.044, 0.116, 0.3),
            },
        ),
        "visual_mount_brackets": (
            {
                "name": "left_shoulder_mount_cradle",
                "prim_name": "LeftShoulderMountCradle",
                "center_m": (-0.3408, -0.25229793, 0.22925625),
                "size_m": (0.116, 0.106, 0.036),
                "quat_wxyz": (0.0, 0.0, 0.3007057995042731, 0.9537169507482269),
                "quat_xyzw": (0.0, 0.3007057995042731, 0.9537169507482269, 0.0),
                "color_rgb": (0.86, 0.87, 0.89),
                "roughness": 0.42,
            },
            {
                "name": "right_shoulder_mount_cradle",
                "prim_name": "RightShoulderMountCradle",
                "center_m": (0.2992, -0.25229793, 0.22925625),
                "size_m": (0.116, 0.106, 0.036),
                "quat_wxyz": (0.0, 0.0, 0.3007057995042731, 0.9537169507482269),
                "quat_xyzw": (0.0, 0.3007057995042731, 0.9537169507482269, 0.0),
                "color_rgb": (0.86, 0.87, 0.89),
                "roughness": 0.42,
            },
        ),
        "verified_cpu_metrics": {
            "val_random_27_passed": 27,
            "val_random_27_total": 27,
            "pickup_nominal_limit_margin_deg": 49.0,
            "pickup_val27_min_limit_margin_deg": 42.9,
            "handover_limit_margin_deg": 18.2,
            "handover_pregrasp_limit_margin_deg": 17.7,
            "handover_ik_residual_mm": 0.0,
            "bin_drop_limit_margin_deg": 61.4,
            "home_tcp_gap_mm": 640.0,
            "home_min_wrist_cam_z_mm": 224.5,
        },
    },
}


def validate_arm_layout_preset(preset: str | None) -> str:
    """Validate and return canonical arm layout preset name (defaults to tabletop_parallel_v1)."""
    if preset is None:
        return DEFAULT_ARM_LAYOUT_PRESET
    name = str(preset).strip()
    if name not in VALID_ARM_LAYOUT_PRESETS:
        raise ValueError(
            f"Unsupported arm_layout_preset {preset!r}; expected one of {VALID_ARM_LAYOUT_PRESETS}"
        )
    return name


def resolve_arm_layout_preset(preset: str | None = None) -> dict[str, Any]:
    """Return a deep copy of the canonical arm layout preset dictionary."""
    name = validate_arm_layout_preset(preset)
    return copy.deepcopy(ARM_LAYOUT_PRESETS[name])


def _pose_to_se3(pos_m: tuple[float, float, float], quat_xyzw: tuple[float, float, float, float]) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not np.isfinite(q).all() or abs(n - 1.0) > 1e-5:
        raise ValueError(f"Expected unit XYZW quaternion, got {quat_xyzw!r}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat(q / n).as_matrix()
    T[:3, 3] = np.asarray(pos_m, dtype=np.float64).reshape(3)
    return T


def arm_layout_base_matrices(preset: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(T_left_4x4, T_right_4x4)`` in USD env-local world coordinates."""
    spec = ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)]
    t_left = _pose_to_se3(spec["left_arm"]["pos_m"], spec["left_arm"]["quat_xyzw"])
    t_right = _pose_to_se3(spec["right_arm"]["pos_m"], spec["right_arm"]["quat_xyzw"])
    return t_left, t_right


def arm_layout_handover_center_m(preset: str | None = None) -> tuple[float, float, float]:
    """Return the layout's mid-air handover target ``(x, y, z)`` in USD env-local metres."""
    spec = ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)]
    c = spec["handover_center_m"]
    return (float(c[0]), float(c[1]), float(c[2]))


def arm_layout_pedestal_boxes(preset: str | None = None) -> tuple[dict[str, Any], ...]:
    """Return normalized static pedestal obstacle box records for CollisionWorld / planners."""
    spec = ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)]
    out: list[dict[str, Any]] = []
    for box in spec.get("pedestal_boxes", ()):
        sx, sy, sz = (float(v) for v in box["size_m"])
        cx, cy, cz = (float(v) for v in box["center_m"])
        q_xyzw = tuple(float(v) for v in box.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0)))
        rot_3x3 = Rotation.from_quat(q_xyzw).as_matrix()
        out.append(
            {
                "name": str(box["name"]),
                "prim_name": str(box["prim_name"]),
                "center_xyz": [cx, cy, cz],
                "size_xyz": [sx, sy, sz],
                "half_extents_xyz": [0.5 * sx, 0.5 * sy, 0.5 * sz],
                "quat_xyzw": list(q_xyzw),
                "rot_3x3": rot_3x3.tolist(),
                "color_rgb": [float(v) for v in box.get("color_rgb", (0.16, 0.17, 0.19))],
                "roughness": float(box.get("roughness", 0.5)),
            }
        )
    return tuple(out)


def arm_layout_distractor_exclusions(preset: str | None = None) -> dict[str, Any]:
    """Return distractor exclusion centers/radii for the layout."""
    spec = ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)]
    return copy.deepcopy(spec["distractor_exclusion"])


def _assert_exact_parity(obj_a: Any, obj_b: Any, path: str) -> None:
    if isinstance(obj_a, Mapping) and isinstance(obj_b, Mapping):
        if set(obj_a.keys()) != set(obj_b.keys()):
            raise ValueError(
                f"Arm layout parity key mismatch at {path}: {sorted(obj_a.keys())} vs {sorted(obj_b.keys())}"
            )
        for k in obj_a:
            _assert_exact_parity(obj_a[k], obj_b[k], f"{path}.{k}")
        return
    if isinstance(obj_a, (list, tuple)) and isinstance(obj_b, (list, tuple)):
        if len(obj_a) != len(obj_b):
            raise ValueError(f"Arm layout parity length mismatch at {path}: {len(obj_a)} vs {len(obj_b)}")
        for idx, (va, vb) in enumerate(zip(obj_a, obj_b)):
            _assert_exact_parity(va, vb, f"{path}[{idx}]")
        return
    if isinstance(obj_a, (int, float)) and isinstance(obj_b, (int, float)) and not isinstance(obj_a, bool):
        diff = abs(float(obj_a) - float(obj_b))
        if not math.isfinite(diff) or diff != 0.0:
            raise ValueError(
                f"Arm layout float parity mismatch at {path}: {obj_a!r} vs {obj_b!r} (diff={diff:.3e})"
            )
        return
    if obj_a != obj_b:
        raise ValueError(f"Arm layout parity value mismatch at {path}: {obj_a!r} vs {obj_b!r}")


def load_arm_layout_presets_library(
    path: str | Path | None = None,
    *,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Load ``configs/arm_layout_presets.json`` and optionally enforce 0.000e+00 parity."""
    json_path = DEFAULT_ARM_LAYOUT_PRESETS_JSON if path is None else Path(path)
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing arm layout presets library JSON: {json_path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if verify_parity:
        if data.get("default_arm_layout_preset") != DEFAULT_ARM_LAYOUT_PRESET:
            raise ValueError(
                f"Default arm layout mismatch: {data.get('default_arm_layout_preset')!r} vs {DEFAULT_ARM_LAYOUT_PRESET!r}"
            )
        if tuple(data.get("valid_arm_layout_presets", ())) != VALID_ARM_LAYOUT_PRESETS:
            raise ValueError(
                f"Valid arm layout list mismatch: {data.get('valid_arm_layout_presets')!r} vs {VALID_ARM_LAYOUT_PRESETS!r}"
            )
        presets_json = data.get("presets")
        if not isinstance(presets_json, Mapping):
            raise ValueError("Arm layout presets library missing 'presets' mapping")
        _assert_exact_parity(presets_json, ARM_LAYOUT_PRESETS, "presets")
    return data


def configure_model_for_arm_layout(
    model: Any,
    preset: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Configure an ``SO101Model`` instance with the layout's bases, handover target, and pedestals."""
    name = validate_arm_layout_preset(preset)
    t_left, t_right = arm_layout_base_matrices(name)
    if hasattr(model, "set_bimanual_bases"):
        model.set_bimanual_bases(t_left, t_right)
    else:
        model.base = t_left.copy()
        model.right_base = t_right.copy()
        if hasattr(model, "_v2_fast_geom_cache"):
            delattr(model, "_v2_fast_geom_cache")
    model.handover_center_m = arm_layout_handover_center_m(name)
    model.static_obstacles = arm_layout_pedestal_boxes(name)
    model.arm_layout_preset = name
    return t_left, t_right


def configure_verifier_for_arm_layout(
    verifier: Any,
    preset: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Configure a ``CameraClearanceVerifier``'s cloned left/right arm models for ``preset``."""
    name = validate_arm_layout_preset(preset)
    t_left, t_right = arm_layout_base_matrices(name)
    if verifier is None:
        return t_left, t_right
    left_m = getattr(verifier, "left_model", None)
    right_m = getattr(verifier, "right_model", None)
    if left_m is not None:
        configure_model_for_arm_layout(left_m, name)
    if right_m is not None:
        right_m.base = t_right.copy()
        right_m.right_base = t_right.copy()
        right_m.handover_center_m = arm_layout_handover_center_m(name)
        right_m.static_obstacles = arm_layout_pedestal_boxes(name)
        right_m.arm_layout_preset = name
        if hasattr(right_m, "_v2_fast_geom_cache"):
            delattr(right_m, "_v2_fast_geom_cache")
    return t_left, t_right


def configure_env_for_arm_layout(
    base: Any,
    preset: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synchronize ``BimanualHandoverEnv.model`` and ``._right_base`` after ``gym.make``.

    Leaves ``ppo_handover_env.py`` at 0-byte diff while ensuring
    ``base.capture_evaluator_frame()`` matches live PhysX articulation root poses.
    """
    name = validate_arm_layout_preset(preset)
    t_left, t_right = arm_layout_base_matrices(name)
    if base is None:
        return t_left, t_right
    if hasattr(base, "model") and base.model is not None:
        configure_model_for_arm_layout(base.model, name)
    if hasattr(base, "_right_base"):
        base._right_base = t_right.copy()
    return t_left, t_right


def apply_arm_layout_preset_to_env_cfg(
    env_cfg: Any,
    preset: str | None = None,
) -> dict[str, Any]:
    """Apply real physics arm base poses and optional shoulder pedestal stands to ``env_cfg``.

    MUST be called BEFORE ``gym.make`` / ``InteractiveScene`` creation so PhysX spawns
    both fixed-base articulations and kinematic pedestal colliders at their exact poses
    while keeping ``scene.py`` at 0-byte diff.

    When ``preset == "tabletop_parallel_v1"`` (default), leaves
    ``env_cfg.scene.left_arm`` and ``env_cfg.scene.right_arm`` bit-identical to
    ``scene.py`` without mutating any scene fields.
    """
    name = validate_arm_layout_preset(preset)
    spec = ARM_LAYOUT_PRESETS[name]
    setattr(env_cfg, "arm_layout_preset", name)

    if name == ARM_LAYOUT_PRESET_PARALLEL:
        return {
            "arm_layout_preset": name,
            "mutated_scene_cfg": False,
            "left_pos_m": list(spec["left_arm"]["pos_m"]),
            "left_quat_xyzw": list(spec["left_arm"]["quat_xyzw"]),
            "right_pos_m": list(spec["right_arm"]["pos_m"]),
            "right_quat_xyzw": list(spec["right_arm"]["quat_xyzw"]),
            "handover_center_m": list(spec["handover_center_m"]),
            "pedestal_prim_names": [],
            "visual_bracket_prim_names": [],
        }

    scene_cfg = env_cfg.scene
    scene_cfg.left_arm.init_state.pos = tuple(float(v) for v in spec["left_arm"]["pos_m"])
    scene_cfg.left_arm.init_state.rot = tuple(float(v) for v in spec["left_arm"]["quat_xyzw"])
    scene_cfg.right_arm.init_state.pos = tuple(float(v) for v in spec["right_arm"]["pos_m"])
    scene_cfg.right_arm.init_state.rot = tuple(float(v) for v in spec["right_arm"]["quat_xyzw"])

    pedestal_prim_names: list[str] = []
    visual_bracket_prim_names: list[str] = []
    pedestal_boxes = spec.get("pedestal_boxes", ())
    visual_brackets = spec.get("visual_mount_brackets", ())

    if pedestal_boxes or visual_brackets:
        import isaaclab.sim as sim
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
        from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
        from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

        for box in pedestal_boxes:
            prim_name = str(box["prim_name"])
            attr_name = str(box["name"])
            setattr(
                scene_cfg,
                attr_name,
                RigidObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
                    spawn=sim.CuboidCfg(
                        size=tuple(float(v) for v in box["size_m"]),
                        rigid_props=[
                            UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                            PhysxRigidBodyCfg(disable_gravity=True),
                        ],
                        collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
                        visual_material=sim.PreviewSurfaceCfg(
                            diffuse_color=tuple(float(v) for v in box["color_rgb"]),
                            roughness=float(box.get("roughness", 0.5)),
                        ),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=tuple(float(v) for v in box["center_m"]),
                        rot=tuple(float(v) for v in box["quat_xyzw"]),
                    ),
                ),
            )
            pedestal_prim_names.append(prim_name)

        for brk in visual_brackets:
            prim_name = str(brk["prim_name"])
            attr_name = str(brk["name"])
            setattr(
                scene_cfg,
                attr_name,
                AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/ShoulderMounts/{prim_name}",
                    spawn=sim.CuboidCfg(
                        size=tuple(float(v) for v in brk["size_m"]),
                        visual_material=sim.PreviewSurfaceCfg(
                            diffuse_color=tuple(float(v) for v in brk["color_rgb"]),
                            roughness=float(brk.get("roughness", 0.42)),
                        ),
                    ),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=tuple(float(v) for v in brk["center_m"]),
                        rot=tuple(float(v) for v in brk["quat_xyzw"]),
                    ),
                ),
            )
            visual_bracket_prim_names.append(prim_name)

    return {
        "arm_layout_preset": name,
        "mutated_scene_cfg": True,
        "left_pos_m": list(spec["left_arm"]["pos_m"]),
        "left_quat_xyzw": list(spec["left_arm"]["quat_xyzw"]),
        "right_pos_m": list(spec["right_arm"]["pos_m"]),
        "right_quat_xyzw": list(spec["right_arm"]["quat_xyzw"]),
        "handover_center_m": list(spec["handover_center_m"]),
        "pedestal_prim_names": pedestal_prim_names,
        "visual_bracket_prim_names": visual_bracket_prim_names,
    }


__all__ = [
    "ARM_LAYOUT_PRESET_ALOHA",
    "ARM_LAYOUT_PRESET_CONVERGENT",
    "ARM_LAYOUT_PRESET_HUMANOID",
    "ARM_LAYOUT_PRESET_PARALLEL",
    "ARM_LAYOUT_PRESETS",
    "DEFAULT_ARM_LAYOUT_PRESET",
    "DEFAULT_ARM_LAYOUT_PRESETS_JSON",
    "T_SG_FROM_USD",
    "VALID_ARM_LAYOUT_PRESETS",
    "apply_arm_layout_preset_to_env_cfg",
    "arm_layout_base_matrices",
    "arm_layout_distractor_exclusions",
    "arm_layout_handover_center_m",
    "arm_layout_pedestal_boxes",
    "configure_env_for_arm_layout",
    "configure_model_for_arm_layout",
    "configure_verifier_for_arm_layout",
    "load_arm_layout_presets_library",
    "resolve_arm_layout_preset",
    "validate_arm_layout_preset",
]
