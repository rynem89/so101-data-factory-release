"""Bit-exact ScheduleGen mirror of ``configs/arm_layout_presets.json``.

Pure-CPU module (zero Kit/IsaacLab/PyTorch imports) providing:
- Exact 0.000e+00 parity with ``legacy-project/configs/arm_layout_presets.json``
- USD and ScheduleGen 4x4 base matrices (`T_sg_base = T_SG_FROM_USD @ T_usd_base`)
- Layout-specific handover coordinates in ScheduleGen world frame
- Layout-specific static shoulder pedestal OBBs in ScheduleGen world frame
- Distractor exclusion regions for cluttered_room_v1
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_so101.schedulegen.contracts import DistractorOBB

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
ArmLayoutPreset = Literal[
    "tabletop_parallel_v1",
    "tabletop_convergent_v1",
    "side_opposed_aloha_v1",
    "humanoid_shoulder_v1",
]

from bimanual_so101.core.paths import ARM_LAYOUT_PRESETS_JSON_PATH as DEFAULT_ARM_LAYOUT_PRESETS_JSON

# Canonical USD -> ScheduleGen rigid transform:
# x_sg = y_usd + 0.30, y_sg = -x_usd, z_sg = z_usd
T_SG_FROM_USD: np.ndarray = np.array(
    [
        [0.0, 1.0, 0.0, 0.30],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Bit-exact mirror of <upstream-reference>/configs/arm_layout_presets.json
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
    """Validate and return canonical arm layout preset name."""
    if preset is None:
        return DEFAULT_ARM_LAYOUT_PRESET
    name = str(preset).strip()
    if name not in VALID_ARM_LAYOUT_PRESETS:
        raise ValueError(
            f"Unsupported arm_layout_preset {preset!r}; expected one of {VALID_ARM_LAYOUT_PRESETS}"
        )
    return name


def resolve_arm_layout_preset(preset: str | None = None) -> dict[str, Any]:
    """Return a deep copy of the canonical arm layout preset dict."""
    return copy.deepcopy(ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)])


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
    """Return ``(T_usd_left_4x4, T_usd_right_4x4)`` in USD env-local coordinates."""
    spec = ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)]
    return (
        _pose_to_se3(spec["left_arm"]["pos_m"], spec["left_arm"]["quat_xyzw"]),
        _pose_to_se3(spec["right_arm"]["pos_m"], spec["right_arm"]["quat_xyzw"]),
    )


def arm_layout_base_matrices_sg(preset: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(T_sg_left_base, T_sg_right_base) = (T_SG_FROM_USD @ T_usd_left, T_SG_FROM_USD @ T_usd_right)``."""
    t_l_usd, t_r_usd = arm_layout_base_matrices(preset)
    return (T_SG_FROM_USD @ t_l_usd, T_SG_FROM_USD @ t_r_usd)


def usd_point_to_sg(xyz_usd: tuple[float, float, float] | np.ndarray) -> tuple[float, float, float]:
    """Map a 3D point from USD env-local frame to ScheduleGen world frame."""
    p = np.asarray(xyz_usd, dtype=np.float64).reshape(3)
    return (float(p[1]) + 0.30, -float(p[0]), float(p[2]))


def arm_layout_handover_center_m(preset: str | None = None) -> tuple[float, float, float]:
    """Return layout handover target ``(x, y, z)`` in USD env-local metres."""
    spec = ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)]
    c = spec["handover_center_m"]
    return (float(c[0]), float(c[1]), float(c[2]))


def arm_layout_handover_pos_sg(preset: str | None = None) -> tuple[float, float, float]:
    """Return layout handover target ``(x_sg, y_sg, z_sg)`` in ScheduleGen world metres."""
    spec = ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)]
    c = spec["handover_pos_sg_m"]
    return (float(c[0]), float(c[1]), float(c[2]))


def arm_layout_pedestal_obbs_sg(preset: str | None = None) -> tuple[DistractorOBB, ...]:
    """Return static shoulder pedestal obstacles as ScheduleGen ``DistractorOBB`` records."""
    spec = ARM_LAYOUT_PRESETS[validate_arm_layout_preset(preset)]
    out: list[DistractorOBB] = []
    for box in spec.get("pedestal_boxes", ()):
        sx_sg, sy_sg, sz_sg = (float(v) for v in box["size_sg_m"])
        cx_sg, cy_sg, cz_sg = (float(v) for v in box["center_sg_m"])
        cx_u, cy_u, cz_u = (float(v) for v in box["center_m"])
        col = tuple(float(v) for v in box.get("color_rgb", (0.16, 0.17, 0.19)))
        out.append(
            DistractorOBB(
                name=str(box["prim_name"]),
                shape="cuboid",
                center_sg=(cx_sg, cy_sg, cz_sg),
                yaw_sg=0.0,
                half_extents_m=(0.5 * sx_sg, 0.5 * sy_sg, 0.5 * sz_sg),
                center_usd=(cx_u, cy_u, cz_u),
                yaw_usd=0.0,
                color_rgb=(col[0], col[1], col[2]),
            )
        )
    return tuple(out)


def arm_layout_distractor_exclusions(preset: str | None = None) -> dict[str, Any]:
    """Return distractor exclusion centers/radii in USD frame."""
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
    """Load ``configs/arm_layout_presets.json`` and verify 0.000e+00 parity."""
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


__all__ = [
    "ARM_LAYOUT_PRESET_ALOHA",
    "ARM_LAYOUT_PRESET_CONVERGENT",
    "ARM_LAYOUT_PRESET_HUMANOID",
    "ARM_LAYOUT_PRESET_PARALLEL",
    "ARM_LAYOUT_PRESETS",
    "ArmLayoutPreset",
    "DEFAULT_ARM_LAYOUT_PRESET",
    "DEFAULT_ARM_LAYOUT_PRESETS_JSON",
    "T_SG_FROM_USD",
    "VALID_ARM_LAYOUT_PRESETS",
    "arm_layout_base_matrices",
    "arm_layout_base_matrices_sg",
    "arm_layout_distractor_exclusions",
    "arm_layout_handover_center_m",
    "arm_layout_handover_pos_sg",
    "arm_layout_pedestal_obbs_sg",
    "load_arm_layout_presets_library",
    "resolve_arm_layout_preset",
    "usd_point_to_sg",
    "validate_arm_layout_preset",
]
