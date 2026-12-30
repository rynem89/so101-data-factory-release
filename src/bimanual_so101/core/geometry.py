"""Nominal bimanual SO-101 tabletop scene geometry (SI units, XYZW runtime convention).

Combines the canonical table, cube, basket, robot base, and arm-layout definitions
with ``BOXES`` used by the rigid-body contact graph.
"""

from __future__ import annotations

from dataclasses import dataclass

TABLE_SIZE_M: tuple[float, float, float] = (1.20, 0.80, 0.05)
TABLE_POS_M: tuple[float, float, float] = (0.0, 0.0, -0.025)
TABLE_COLOR_RGB: tuple[float, float, float] = (0.35, 0.35, 0.35)

ROBOT_ROOT_Z_M: float = -0.030081
LEFT_BASE_M: tuple[float, float, float] = (-0.25, -0.30, ROBOT_ROOT_Z_M)
RIGHT_BASE_M: tuple[float, float, float] = (0.25, -0.30, ROBOT_ROOT_Z_M)
# 180 deg rotation about +Z: XYZW (0, 0, 1, 0) == WXYZ (0, 0, 0, 1).
BASE_QUAT_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.0)
BASE_QUAT_WXYZ: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

CUBE_EDGE_M: float = 0.04
CUBE_MASS_KG: float = 0.05
CUBE_START_M: tuple[float, float, float] = (-0.34, -0.04, 0.025)
CUBE_COLOR_RGB: tuple[float, float, float] = (0.80, 0.10, 0.10)

HANDOVER_CENTER_M: tuple[float, float, float] = (0.0, -0.27, 0.18)
LAYOUT_CANDIDATE_HANDOVER_M: tuple[float, float, float] = (0.0, 0.015, 0.18)

BASKET_CENTER_XY_M: tuple[float, float] = (0.34, -0.04)
BASKET_COLOR_RGB: tuple[float, float, float] = (0.12, 0.45, 0.65)
BASKET_INNER_HALF_XY_M: float = 0.07
BASKET_WALL_TOP_Z_M: float = 0.085
BASKET_FLOOR_TOP_Z_M: float = 0.010


@dataclass(frozen=True)
class Box:
    """Minimal rigid-body box entry consumed by contact binding definitions."""

    name: str
    size: tuple[float, float, float]
    position: tuple[float, float, float]


@dataclass(frozen=True)
class BoxSpec:
    """Axis-aligned tabletop box specification in meters."""

    attr_name: str
    prim_name: str
    size: tuple[float, float, float]
    position: tuple[float, float, float]
    color_rgb: tuple[float, float, float]


TABLE_BOX = BoxSpec("table", "Table", TABLE_SIZE_M, TABLE_POS_M, TABLE_COLOR_RGB)

BASKET_BOXES: tuple[BoxSpec, ...] = (
    BoxSpec("bin_floor", "BinFloor", (0.16, 0.16, 0.01), (0.34, -0.04, 0.005), BASKET_COLOR_RGB),
    BoxSpec("bin_left_wall", "BinLeftWall", (0.01, 0.16, 0.075), (0.265, -0.04, 0.0475), BASKET_COLOR_RGB),
    BoxSpec("bin_right_wall", "BinRightWall", (0.01, 0.16, 0.075), (0.415, -0.04, 0.0475), BASKET_COLOR_RGB),
    BoxSpec("bin_front_wall", "BinFrontWall", (0.14, 0.01, 0.075), (0.34, -0.115, 0.0475), BASKET_COLOR_RGB),
    BoxSpec("bin_back_wall", "BinBackWall", (0.14, 0.01, 0.075), (0.34, 0.035, 0.0475), BASKET_COLOR_RGB),
)

ALL_BOXES: tuple[BoxSpec, ...] = (TABLE_BOX,) + BASKET_BOXES

BOXES: tuple[Box, ...] = tuple(Box(b.prim_name, b.size, b.position) for b in ALL_BOXES)


@dataclass(frozen=True)
class DistractorPlacementSpec:
    """Non-red rigid-body distractor placed outside pickup/basket/handover zones."""

    attr_name: str
    prim_name: str
    shape: str  # "cuboid" | "cylinder"
    size_xyz_m: tuple[float, float, float]
    position_m: tuple[float, float, float]
    mass_kg: float
    color_rgb: tuple[float, float, float]


DEFAULT_DISTRACTORS: tuple[DistractorPlacementSpec, ...] = (
    DistractorPlacementSpec(
        attr_name="distractor_0",
        prim_name="Distractor_0",
        shape="cuboid",
        size_xyz_m=(0.040, 0.040, 0.040),
        position_m=(-0.48, 0.14, 0.0205),
        mass_kg=0.065,
        color_rgb=(0.12, 0.68, 0.22),
    ),
    DistractorPlacementSpec(
        attr_name="distractor_1",
        prim_name="Distractor_1",
        shape="cuboid",
        size_xyz_m=(0.040, 0.040, 0.040),
        position_m=(-0.16, 0.16, 0.0205),
        mass_kg=0.070,
        color_rgb=(0.14, 0.36, 0.86),
    ),
    DistractorPlacementSpec(
        attr_name="distractor_2",
        prim_name="Distractor_2",
        shape="cylinder",
        size_xyz_m=(0.040, 0.040, 0.048),
        position_m=(0.12, 0.20, 0.0245),
        mass_kg=0.060,
        color_rgb=(0.92, 0.72, 0.10),
    ),
    DistractorPlacementSpec(
        attr_name="distractor_3",
        prim_name="Distractor_3",
        shape="cuboid",
        size_xyz_m=(0.030, 0.030, 0.064),
        position_m=(0.46, 0.20, 0.0325),
        mass_kg=0.085,
        color_rgb=(0.08, 0.64, 0.66),
    ),
)

DEFAULT_ARM_LAYOUT_NAME: str = "tabletop_parallel_v1"
ARM_LAYOUT_NAMES: tuple[str, ...] = (
    "tabletop_parallel_v1",
    "tabletop_convergent_v1",
    "side_opposed_aloha_v1",
    "humanoid_shoulder_v1",
)


@dataclass(frozen=True)
class ArmLayoutSpec:
    """Left/right SO-101 physical mount poses in SI meters and XYZW quaternions."""

    name: str
    description: str
    left_pos_m: tuple[float, float, float]
    left_rot_xyzw: tuple[float, float, float, float]
    right_pos_m: tuple[float, float, float]
    right_rot_xyzw: tuple[float, float, float, float]
    shoulder_pedestal_left_pos_m: tuple[float, float, float] | None = None
    shoulder_pedestal_right_pos_m: tuple[float, float, float] | None = None
    shoulder_pedestal_size_m: tuple[float, float, float] | None = None


ARM_LAYOUTS: dict[str, ArmLayoutSpec] = {
    "tabletop_parallel_v1": ArmLayoutSpec(
        name="tabletop_parallel_v1",
        description="Nominal front-edge parallel tabletop bases facing +Y.",
        left_pos_m=LEFT_BASE_M,
        left_rot_xyzw=BASE_QUAT_XYZW,
        right_pos_m=RIGHT_BASE_M,
        right_rot_xyzw=BASE_QUAT_XYZW,
    ),
    "tabletop_convergent_v1": ArmLayoutSpec(
        name="tabletop_convergent_v1",
        description="Ergonomic front-corner tabletop bases yawed 28 deg inward toward the workspace center.",
        left_pos_m=(-0.34, -0.30, ROBOT_ROOT_Z_M),
        left_rot_xyzw=(0.0, 0.0, 0.970295726276, 0.2419218956),
        right_pos_m=(0.34, -0.30, ROBOT_ROOT_Z_M),
        right_rot_xyzw=(0.0, 0.0, -0.970295726276, 0.2419218956),
    ),
    "side_opposed_aloha_v1": ArmLayoutSpec(
        name="side_opposed_aloha_v1",
        description="ALOHA-style opposed left/right side mounts facing inward across (0.0, -0.04).",
        left_pos_m=(-0.46, -0.04, ROBOT_ROOT_Z_M),
        left_rot_xyzw=(0.0, 0.0, 0.707106781187, 0.707106781187),
        right_pos_m=(0.46, -0.04, ROBOT_ROOT_Z_M),
        right_rot_xyzw=(0.0, 0.0, -0.707106781187, 0.707106781187),
    ),
    "humanoid_shoulder_v1": ArmLayoutSpec(
        name="humanoid_shoulder_v1",
        description="Elevated humanoid shoulder pedestal mounts pitched 38 deg forward/down toward the tabletop.",
        left_pos_m=(-0.24, -0.34, 0.24),
        left_rot_xyzw=(0.0, 0.325568154457, 0.945518575599, 0.0),
        right_pos_m=(0.24, -0.34, 0.24),
        right_rot_xyzw=(0.0, 0.325568154457, 0.945518575599, 0.0),
        shoulder_pedestal_left_pos_m=(-0.260, -0.310, 0.137),
        shoulder_pedestal_right_pos_m=(0.220, -0.310, 0.137),
        shoulder_pedestal_size_m=(0.044, 0.044, 0.274),
    ),
}


def get_arm_layout(name: str) -> ArmLayoutSpec:
    """Return the named :class:`ArmLayoutSpec` (raises ``KeyError`` with valid names if unknown)."""
    if name not in ARM_LAYOUTS:
        raise KeyError(f"Unknown arm layout {name!r}; expected one of {ARM_LAYOUT_NAMES}")
    return ARM_LAYOUTS[name]


__all__ = [
    "ALL_BOXES",
    "ARM_LAYOUTS",
    "ARM_LAYOUT_NAMES",
    "ArmLayoutSpec",
    "BASE_QUAT_WXYZ",
    "BASE_QUAT_XYZW",
    "BASKET_BOXES",
    "BASKET_CENTER_XY_M",
    "BASKET_COLOR_RGB",
    "BASKET_FLOOR_TOP_Z_M",
    "BASKET_INNER_HALF_XY_M",
    "BASKET_WALL_TOP_Z_M",
    "BOXES",
    "Box",
    "BoxSpec",
    "CUBE_COLOR_RGB",
    "CUBE_EDGE_M",
    "CUBE_MASS_KG",
    "CUBE_START_M",
    "DEFAULT_ARM_LAYOUT_NAME",
    "DEFAULT_DISTRACTORS",
    "DistractorPlacementSpec",
    "HANDOVER_CENTER_M",
    "LAYOUT_CANDIDATE_HANDOVER_M",
    "LEFT_BASE_M",
    "RIGHT_BASE_M",
    "ROBOT_ROOT_Z_M",
    "TABLE_BOX",
    "TABLE_COLOR_RGB",
    "TABLE_POS_M",
    "TABLE_SIZE_M",
    "get_arm_layout",
]
