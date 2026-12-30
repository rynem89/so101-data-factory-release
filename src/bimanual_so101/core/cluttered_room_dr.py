"""Opt-in cluttered-room visual DR and 4-distractor rigid-body scene module.

Pure-CPU helpers (prompt resolution, distractor pool, calibrated annulus
sampling, obstacle export, visual DR sampling, and pose-delta safety checking)
import cleanly without Kit, Isaac Lab, or PyTorch so both this repository and
``<schedulegen-upstream>`` can reuse them directly.

All Isaac Lab / USD / PyTorch calls are lazily imported inside runtime helpers.
When ``scene_profile == "clean"`` (the default), nothing in the scene,
lighting, prompts, or physics is mutated.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .geometry import LEFT_BASE_M, RIGHT_BASE_M

DEFAULT_M6_TASK_PROMPT: str = (
    "Pick up the cube with the left arm, hand it over in mid-air to the right arm, "
    "place it in the basket, and return both arms to home."
)

SCENE_PROFILE_CLEAN: str = "clean"
SCENE_PROFILE_CLUTTERED: str = "cluttered_room_v1"
VALID_SCENE_PROFILES: tuple[str, ...] = (
    SCENE_PROFILE_CLEAN,
    SCENE_PROFILE_CLUTTERED,
)

CLUTTERED_TASK_PROMPT: str = (
    "Pick up the red cube with the left arm, hand it over in mid-air to the right arm, "
    "place it in the basket, and return both arms to home."
)

RED_CUBE_DIFFUSE_RGB: tuple[float, float, float] = (0.80, 0.10, 0.10)
DEFAULT_MIN_RED_CONTRAST: float = 0.45
DEFAULT_MIN_CUBE_DIST_M: float = 0.095
DEFAULT_MAX_CUBE_DIST_M: float = 0.185
DEFAULT_MIN_PAIR_DIST_M: float = 0.068
DEFAULT_MAX_DISPLACEMENT_MM: float = 15.0
DEFAULT_MAX_TILT_DEG: float = 20.0
DEFAULT_ENV_SPACING_M: float = 4.0

# Table safe surface bounds (table is 1.20 x 0.80 m centered at (0, 0), top at z=0).
TABLE_SAFE_X_BOUNDS_M: tuple[float, float] = (-0.54, 0.54)
TABLE_SAFE_Y_BOUNDS_M: tuple[float, float] = (-0.34, 0.34)
# Basket footprint exclusion (with distractor radius added during checks).
BASKET_EXCL_X_BOUNDS_M: tuple[float, float] = (0.24, 0.44)
BASKET_EXCL_Y_BOUNDS_M: tuple[float, float] = (-0.14, 0.06)
# Robot base pedestals and handover center exclusions.
BASE_EXCL_RADIUS_M: float = 0.15
HANDOVER_EXCL_XY_M: tuple[float, float] = (0.0, -0.27)
HANDOVER_EXCL_RADIUS_M: float = 0.11
APPROACH_CORRIDOR_HALF_WIDTH_M: float = 0.060

# Off-table kinematic parking pad for the 1 inactive distractor per episode.
PARK_PAD_POS_M: tuple[float, float, float] = (1.45, 1.45, -0.80)
PARK_PAD_SIZE_M: tuple[float, float, float] = (0.40, 0.40, 0.02)
PARK_PAD_NAME: str = "DistractorParkPad"


@dataclass(frozen=True)
class DistractorSpec:
    """Immutable descriptor for one non-red rigid-body distractor archetype."""

    slot_name: str
    archetype_id: str
    shape: str  # "cuboid" | "cylinder" | "hex_prism"
    size_xyz_m: tuple[float, float, float]
    mass_kg: float
    base_color_rgb: tuple[float, float, float]
    radius_m: float | None = None
    height_m: float | None = None

    @property
    def xy_footprint_radius_m(self) -> float:
        if self.shape in ("cylinder", "hex_prism") and self.radius_m is not None:
            return float(self.radius_m)
        return 0.5 * math.hypot(float(self.size_xyz_m[0]), float(self.size_xyz_m[1]))

    @property
    def rest_z_m(self) -> float:
        return 0.5 * float(self.size_xyz_m[2]) + 0.0005

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_name": self.slot_name,
            "archetype_id": self.archetype_id,
            "shape": self.shape,
            "size_xyz_m": [float(v) for v in self.size_xyz_m],
            "mass_kg": float(self.mass_kg),
            "base_color_rgb": [float(v) for v in self.base_color_rgb],
            "radius_m": None if self.radius_m is None else float(self.radius_m),
            "height_m": None if self.height_m is None else float(self.height_m),
            "xy_footprint_radius_m": self.xy_footprint_radius_m,
            "rest_z_m": self.rest_z_m,
        }


# 5 distinct non-red distractor archetypes; max height is 64 mm so a 110 mm lift
# (cube bottom at 90 mm) clears every distractor by >= 26 mm vertically.
DISTRACTOR_POOL: tuple[DistractorSpec, ...] = (
    DistractorSpec(
        slot_name="Distractor_0",
        archetype_id="green_cube_40mm",
        shape="cuboid",
        size_xyz_m=(0.040, 0.040, 0.040),
        mass_kg=0.065,
        base_color_rgb=(0.12, 0.68, 0.22),
    ),
    DistractorSpec(
        slot_name="Distractor_1",
        archetype_id="blue_cube_40mm",
        shape="cuboid",
        size_xyz_m=(0.040, 0.040, 0.040),
        mass_kg=0.070,
        base_color_rgb=(0.14, 0.36, 0.86),
    ),
    DistractorSpec(
        slot_name="Distractor_2",
        archetype_id="yellow_cylinder",
        shape="cylinder",
        size_xyz_m=(0.040, 0.040, 0.048),
        mass_kg=0.060,
        base_color_rgb=(0.92, 0.72, 0.10),
        radius_m=0.020,
        height_m=0.048,
    ),
    DistractorSpec(
        slot_name="Distractor_3",
        archetype_id="purple_hex_prism",
        shape="hex_prism",
        size_xyz_m=(0.042, 0.042, 0.046),
        mass_kg=0.075,
        base_color_rgb=(0.52, 0.22, 0.78),
        radius_m=0.021,
        height_m=0.046,
    ),
    DistractorSpec(
        slot_name="Distractor_4",
        archetype_id="teal_tall_block",
        shape="cuboid",
        size_xyz_m=(0.030, 0.030, 0.064),
        mass_kg=0.085,
        base_color_rgb=(0.08, 0.64, 0.66),
    ),
)

_DISTRACTOR_BY_SLOT: dict[str, DistractorSpec] = {s.slot_name: s for s in DISTRACTOR_POOL}

# Room geometry sized strictly inside env_spacing >= 4.0 m ([-1.85, +1.85] m).
_ROOM_HALF_XY_M: float = 1.85
_ROOM_WALL_SPAN_M: float = 3.70
_ROOM_WALL_THICK_M: float = 0.04
_ROOM_FLOOR_Z_M: float = -0.79
_ROOM_CEIL_Z_M: float = 2.15
_ROOM_WALL_HEIGHT_M: float = 2.94
_ROOM_WALL_CENTER_Z_M: float = 0.68

_TABLE_PALETTE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.46, 0.36, 0.26),  # warm oak
    (0.32, 0.34, 0.38),  # slate grey
    (0.62, 0.57, 0.48),  # light birch / beige
    (0.26, 0.31, 0.34),  # cool charcoal-slate
    (0.36, 0.44, 0.38),  # muted sage
    (0.42, 0.42, 0.44),  # neutral studio grey
    (0.52, 0.46, 0.38),  # walnut taupe
    (0.30, 0.37, 0.46),  # muted steel blue
)

_WALL_PALETTE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.76, 0.74, 0.70),  # warm plaster
    (0.70, 0.74, 0.78),  # cool lab grey-blue
    (0.72, 0.75, 0.70),  # pale sage
    (0.80, 0.76, 0.68),  # soft cream
    (0.66, 0.68, 0.72),  # light concrete
)

_FLOOR_PALETTE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.28, 0.26, 0.24),
    (0.24, 0.27, 0.30),
    (0.34, 0.32, 0.28),
    (0.22, 0.24, 0.26),
)

_ACCENT_PALETTE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.24, 0.36, 0.48),
    (0.30, 0.42, 0.36),
    (0.44, 0.40, 0.32),
    (0.36, 0.34, 0.46),
)

_ROBOT_TINT_PALETTE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.95, 0.95, 0.94),  # clean studio white
    (0.93, 0.94, 0.96),  # cool crisp white
    (0.96, 0.95, 0.92),  # warm matte white
    (0.91, 0.92, 0.94),  # soft porcelain white
    (0.94, 0.94, 0.92),  # neutral ivory white
)

ROBOT_WHITE_MATERIAL_PATHS: tuple[str, ...] = (
    "Looks/material_a_d_printed",
)
ROBOT_SERVO_MATERIAL_PATHS: tuple[str, ...] = (
    "Looks/material_sts3215",
)
# 3D-printed wrist camera bracket materials (tinted WHITE by default to match
# ScheduleGen's 352 training demos; optional charcoal ablation via CLI).
CAMERA_HOUSING_MATERIAL_PATHS: tuple[str, ...] = (
    "CameraLooks/material_a_3d_printed",
    "CameraLooks/material_a_d_printed",
)
# Dark camera module hardware (camera_cover, focus, socket) preserved dark just
# like ScheduleGen's skip_materials = {"lens", "pcb", "silver", "material_sts3215"}.
CAMERA_SERVO_DARK_MATERIAL_PATHS: tuple[str, ...] = (
    "CameraLooks/material_sts3215",
)
CAMERA_PRESERVED_MATERIAL_NAMES: frozenset[str] = frozenset(
    ("lens", "pcb", "silver", "material_sts3215")
)
CAMERA_MOUNT_PRIM_REL_PATH: str = "gripper/visuals/camera_mount/mount"
CAMERA_MOUNT_OVERRIDE_MAT_NAME: str = "ClutteredCameraMountMat"

WRIST_HOUSING_TINT_WHITE: str = "white"
WRIST_HOUSING_TINT_CHARCOAL: str = "charcoal"
VALID_WRIST_HOUSING_TINTS: tuple[str, ...] = (
    WRIST_HOUSING_TINT_WHITE,
    WRIST_HOUSING_TINT_CHARCOAL,
)
DEFAULT_WRIST_HOUSING_TINT: str = WRIST_HOUSING_TINT_WHITE

CAMERA_HOUSING_WHITE_RGB: tuple[float, float, float] = (0.94, 0.94, 0.94)
CAMERA_HOUSING_CHARCOAL_RGB: tuple[float, float, float] = (0.12, 0.12, 0.13)
CAMERA_HOUSING_COLOR_RGB: tuple[float, float, float] = CAMERA_HOUSING_WHITE_RGB
ROBOT_SERVO_COLOR_RGB: tuple[float, float, float] = (0.11, 0.11, 0.12)

# Global DomeLight (/World/Light in scene.py) wave-locking constants.
# In Omniverse USD/RTX, /World/Light is a stage-global DomeLight outside
# /World/envs/env_{i}, so per-env updates in multi-env loops cause the last env
# to clobber envs 0..N-2. Multi-seed waves lock /World/Light once deterministically
# to the midpoint of sample_visual_dr_params's dome range while each env's opaque
# 6-wall ClutteredRoom receives its exact per-seed CeilingLight + FillLight.
GLOBAL_DOME_LIGHT_PATH: str = "/World/Light"
LOCKED_WAVE_DOME_INTENSITY: float = 2400.0
LOCKED_WAVE_DOME_COLOR_RGB: tuple[float, float, float] = (0.96, 0.965, 0.93)
DOME_LIGHT_MODE_AUTO: str = "auto"
DOME_LIGHT_MODE_NEUTRAL: str = "neutral"
VALID_WAVE_DOME_MODES: tuple[str, ...] = (
    DOME_LIGHT_MODE_AUTO,
    DOME_LIGHT_MODE_NEUTRAL,
)

# Runtime overview camera presets (zero USD collider/physics changes).
# ``angled_bimanual_v1`` is a symmetric front-top studio bimanual camera
# (ALOHA / Physical Intelligence / GR00T style) centered at x=0.0 m on the front
# viewer side (y=-0.56 m, z=0.54 m, 48.81 deg elevation looking +Y and down -Z)
# so Left_Robot appears on the LEFT, Right_Robot + blue basket appear on the
# RIGHT, both complete white arms + white camera brackets + basket + handover
# fit cleanly inside 480x480 and the central 16:9 Kit GUI band (v in [139, 315]),
# the full left workspace hull fits inside [10.6, 236.8] px, and the red cube is
# 100% unoccluded at t=0 (live RTX render: red_px=280 at seed 5000).
# ``legacy_overhead_v1`` stays bit-identical to configs/policy_cameras.reference.json
# for lossless old-checkpoint compatibility.
CLUTTERED_GUI_PERSP_EYE_M: tuple[float, float, float] = (0.0, -0.95, 0.74)
CLUTTERED_GUI_PERSP_LOOKAT_M: tuple[float, float, float] = (0.0, -0.10, 0.12)

OVERVIEW_CAMERA_PRESET_ANGLED: str = "angled_bimanual_v1"
OVERVIEW_CAMERA_PRESET_LEGACY: str = "legacy_overhead_v1"
OVERVIEW_CAMERA_PRESET_EGO: str = "ego_human_torso_v1"
OVERVIEW_CAMERA_PRESET_EXO: str = "exo_front_top_v1"
OVERVIEW_CAMERA_PRESET_CORNER_RIGHT: str = "corner_right_45_v1"
OVERVIEW_CAMERA_PRESET_CORNER_LEFT: str = "corner_left_45_v1"
OVERVIEW_CAMERA_PRESET_EGO_V2: str = "ego_human_torso_v2"
OVERVIEW_CAMERA_PRESET_EXO_V2: str = "exo_front_top_v2"
OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2: str = "corner_right_45_v2"
OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2: str = "corner_left_45_v2"
OVERVIEW_CAMERA_PRESET_EGO_V3: str = "ego_human_torso_v3"
OVERVIEW_CAMERA_PRESET_EXO_V3: str = "exo_front_top_v3"
OVERVIEW_CAMERA_PRESET_EGO_V4: str = "ego_human_torso_v4"
OVERVIEW_CAMERA_PRESET_EGO_V4_RIGHT_CENTER: str = "ego_human_torso_v4_right_center"
DEFAULT_OVERVIEW_CAMERA_PRESET: str = OVERVIEW_CAMERA_PRESET_ANGLED
DEFAULT_EGO_CAMERA_PRESET: str = OVERVIEW_CAMERA_PRESET_EGO_V2
DEFAULT_EXO_CAMERA_PRESET: str = OVERVIEW_CAMERA_PRESET_EXO_V2
DEFAULT_CORNER_CAMERA_PRESET: str = OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2
VALID_OVERVIEW_CAMERA_PRESETS: tuple[str, ...] = (
    OVERVIEW_CAMERA_PRESET_ANGLED,
    OVERVIEW_CAMERA_PRESET_LEGACY,
    OVERVIEW_CAMERA_PRESET_EGO,
    OVERVIEW_CAMERA_PRESET_EXO,
    OVERVIEW_CAMERA_PRESET_CORNER_RIGHT,
    OVERVIEW_CAMERA_PRESET_CORNER_LEFT,
    OVERVIEW_CAMERA_PRESET_EGO_V2,
    OVERVIEW_CAMERA_PRESET_EXO_V2,
    OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2,
    OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2,
    OVERVIEW_CAMERA_PRESET_EGO_V3,
    OVERVIEW_CAMERA_PRESET_EXO_V3,
    OVERVIEW_CAMERA_PRESET_EGO_V4,
    OVERVIEW_CAMERA_PRESET_EGO_V4_RIGHT_CENTER,
)
DEFAULT_DUAL_OVERVIEW_PRESETS: tuple[str, str] = (
    OVERVIEW_CAMERA_PRESET_EGO_V2,
    OVERVIEW_CAMERA_PRESET_EXO_V2,
)
DUAL_OVERVIEW_STREAM_NAMES: tuple[str, str] = (
    "overview_ego",
    "overview_exo",
)
DEFAULT_CAMERA_ARM_LAYOUT_PRESET: str = "tabletop_parallel_v1"
VALID_CAMERA_ARM_LAYOUT_PRESETS: tuple[str, ...] = (
    "tabletop_parallel_v1",
    "tabletop_convergent_v1",
    "side_opposed_aloha_v1",
    "humanoid_shoulder_v1",
)
DEFAULT_CAMERA_PRESETS_LIBRARY_JSON: Path = (
    Path(__file__).resolve().parents[3] / "configs" / "camera_presets_library.json"
)

OVERVIEW_CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    OVERVIEW_CAMERA_PRESET_ANGLED: {
        "name": OVERVIEW_CAMERA_PRESET_ANGLED,
        "pos_m": (0.0, -0.56, 0.54),
        "target_m": (0.0, -0.14, 0.06),
        "quat_wxyz": (
            0.35172667320884426,
            -0.9361027440155482,
            0.0,
            0.0,
        ),
        "quat_xyzw": (
            -0.9361027440155482,
            0.0,
            0.0,
            0.35172667320884426,
        ),
        "convention": "ros",
        "focal_length_mm": 9.6,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 48.81407483429036,
    },
    OVERVIEW_CAMERA_PRESET_LEGACY: {
        "name": OVERVIEW_CAMERA_PRESET_LEGACY,
        "pos_m": (0.0, -0.05, 0.90),
        "target_m": (0.0, -0.05, 0.02),
        "quat_wxyz": (0.0, 1.0, 0.0, 0.0),
        "quat_xyzw": (1.0, 0.0, 0.0, 0.0),
        "convention": "ros",
        "focal_length_mm": 16.5,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 90.0,
    },
    OVERVIEW_CAMERA_PRESET_EGO: {
        "name": OVERVIEW_CAMERA_PRESET_EGO,
        "pos_m": (0.0, -0.48, 0.48),
        "target_m": (0.0, -0.11, 0.06),
        "quat_wxyz": (
            0.3532994517154837,
            -0.935510287178895,
            0.0,
            0.0,
        ),
        "quat_xyzw": (
            -0.935510287178895,
            0.0,
            0.0,
            0.3532994517154837,
        ),
        "convention": "ros",
        "focal_length_mm": 7.7,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 48.62148470411734,
    },
    OVERVIEW_CAMERA_PRESET_EXO: {
        "name": OVERVIEW_CAMERA_PRESET_EXO,
        "pos_m": (-0.17, 0.8, 1.3),
        "target_m": (-0.02, -0.11, 0.04),
        "quat_wxyz": (
            0.025350783184635853,
            -0.07755408752281207,
            0.9473385782377511,
            -0.30966485025411866,
        ),
        "quat_xyzw": (
            -0.07755408752281207,
            0.9473385782377511,
            -0.30966485025411866,
            0.025350783184635853,
        ),
        "convention": "ros",
        "focal_length_mm": 24.0,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 53.7970630164919,
    },
    OVERVIEW_CAMERA_PRESET_CORNER_RIGHT: {
        "name": OVERVIEW_CAMERA_PRESET_CORNER_RIGHT,
        "pos_m": (0.6, -0.74, 0.88),
        "target_m": (0.0, -0.14, 0.06),
        "quat_wxyz": (
            0.3608366106453513,
            -0.8505000476256594,
            -0.35228865452551134,
            0.1494634179300444,
        ),
        "quat_xyzw": (
            -0.8505000476256594,
            -0.35228865452551134,
            0.1494634179300444,
            0.3608366106453513,
        ),
        "convention": "ros",
        "focal_length_mm": 18.5,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 44.02046445278229,
    },
    OVERVIEW_CAMERA_PRESET_CORNER_LEFT: {
        "name": OVERVIEW_CAMERA_PRESET_CORNER_LEFT,
        "pos_m": (-0.6, -0.74, 0.88),
        "target_m": (0.0, -0.14, 0.06),
        "quat_wxyz": (
            0.3608366106453513,
            -0.8505000476256594,
            0.35228865452551134,
            -0.1494634179300444,
        ),
        "quat_xyzw": (
            -0.8505000476256594,
            0.35228865452551134,
            -0.1494634179300444,
            0.3608366106453513,
        ),
        "convention": "ros",
        "focal_length_mm": 18.5,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 44.02046445278229,
    },
    OVERVIEW_CAMERA_PRESET_EGO_V2: {
        "name": OVERVIEW_CAMERA_PRESET_EGO_V2,
        "pos_m": (0.0, -0.4, 0.58),
        "target_m": (0.0, -0.02, 0.04),
        "quat_wxyz": (
            0.3018224483858295,
            -0.9533641537473407,
            0.0,
            0.0,
        ),
        "quat_xyzw": (
            -0.9533641537473407,
            0.0,
            0.0,
            0.3018224483858295,
        ),
        "convention": "ros",
        "focal_length_mm": 13.8,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 54.865806943084365,
    },
    OVERVIEW_CAMERA_PRESET_EXO_V2: {
        "name": OVERVIEW_CAMERA_PRESET_EXO_V2,
        "pos_m": (-0.26, 0.48, 0.84),
        "target_m": (0.0, -0.1, 0.04),
        "quat_wxyz": (
            0.06890020065274738,
            -0.197479366245022,
            0.9232995430793846,
            -0.3221375731063912,
        ),
        "quat_xyzw": (
            -0.197479366245022,
            0.9232995430793846,
            -0.3221375731063912,
            0.06890020065274738,
        ),
        "convention": "ros",
        "focal_length_mm": 21.5,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 51.53242185169785,
    },
    OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2: {
        "name": OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2,
        "pos_m": (0.82, -0.82, 1.08),
        "target_m": (0.0, -0.08, 0.06),
        "quat_wxyz": (
            0.36640279252701413,
            -0.837096920305961,
            -0.3721366440110806,
            0.16288664103250355,
        ),
        "quat_xyzw": (
            -0.837096920305961,
            -0.3721366440110806,
            0.16288664103250355,
            0.36640279252701413,
        ),
        "convention": "ros",
        "focal_length_mm": 35.2,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 42.72138113473238,
    },
    OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2: {
        "name": OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2,
        "pos_m": (-0.82, -0.82, 1.08),
        "target_m": (0.0, -0.08, 0.06),
        "quat_wxyz": (
            0.36640279252701413,
            -0.837096920305961,
            0.3721366440110806,
            -0.16288664103250355,
        ),
        "quat_xyzw": (
            -0.837096920305961,
            0.3721366440110806,
            -0.16288664103250355,
            0.36640279252701413,
        ),
        "convention": "ros",
        "focal_length_mm": 35.2,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 42.72138113473238,
    },
    OVERVIEW_CAMERA_PRESET_EGO_V3: {
        "name": OVERVIEW_CAMERA_PRESET_EGO_V3,
        "pos_m": (0.08, -0.72, 0.70),
        "target_m": (0.08, -0.14, 0.04),
        "quat_wxyz": (
            0.3527287212222192,
            -0.93572562710708,
            0.0,
            0.0,
        ),
        "quat_xyzw": (
            -0.93572562710708,
            0.0,
            0.0,
            0.3527287212222192,
        ),
        "convention": "ros",
        "focal_length_mm": 10.0,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 48.69138598645128,
    },
    OVERVIEW_CAMERA_PRESET_EXO_V3: {
        "name": OVERVIEW_CAMERA_PRESET_EXO_V3,
        "pos_m": (-0.46, 0.76, 1.14),
        "target_m": (-0.07, -0.14, 0.04),
        "quat_wxyz": (
            0.07230242865045715,
            -0.18972228692561002,
            0.9149804659224582,
            -0.3486955113494917,
        ),
        "quat_xyzw": (
            -0.18972228692561002,
            0.9149804659224582,
            -0.3486955113494917,
            0.07230242865045715,
        ),
        "convention": "ros",
        "focal_length_mm": 24.6,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 48.27670013030775,
    },
    OVERVIEW_CAMERA_PRESET_EGO_V4: {
        "name": OVERVIEW_CAMERA_PRESET_EGO_V4,
        "pos_m": (-0.1, -0.6, 0.92),
        "target_m": (-0.1, -0.14, 0.06),
        "quat_wxyz": (
            0.2431207087696442,
            -0.9699960417276691,
            0.0,
            0.0,
        ),
        "quat_xyzw": (
            -0.9699960417276691,
            0.0,
            0.0,
            0.2431207087696442,
        ),
        "convention": "ros",
        "focal_length_mm": 16.0,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 61.85839876773829,
    },
    OVERVIEW_CAMERA_PRESET_EGO_V4_RIGHT_CENTER: {
        "name": OVERVIEW_CAMERA_PRESET_EGO_V4_RIGHT_CENTER,
        "pos_m": (-0.05, -0.56, 1.0),
        "target_m": (-0.05, -0.08, 0.06),
        "quat_wxyz": (
            0.23387468342275886,
            -0.9722667496391638,
            0.0,
            0.0,
        ),
        "quat_xyzw": (
            -0.9722667496391638,
            0.0,
            0.0,
            0.23387468342275886,
        ),
        "convention": "ros",
        "focal_length_mm": 15.0,
        "horizontal_aperture_mm": 20.955,
        "vertical_aperture_mm": 20.955,
        "clipping_range": (0.01, 10.0),
        "elevation_deg": 62.949402992913875,
    },
}

# Per-arm-layout camera overrides (bit-exact mirror of configs/camera_presets_library.json
# and schedulegen.contracts.LAYOUT_CAMERA_OVERRIDES). Base OVERVIEW_CAMERA_PRESETS matches
# tabletop_parallel_v1; non-default layouts tune framing for shifted bases, pedestals, and
# handover height (e.g. humanoid_shoulder_v1 handover at z=0.28 m).
LAYOUT_CAMERA_OVERRIDES: dict[str, dict[str, dict[str, Any]]] = {
    "tabletop_parallel_v1": {},
    "tabletop_convergent_v1": {
        OVERVIEW_CAMERA_PRESET_EGO_V2: {
            "name": OVERVIEW_CAMERA_PRESET_EGO_V2,
            "pos_m": (0.0, -0.48, 0.68),
            "target_m": (0.0, 0.01, 0.02),
            "quat_wxyz": (
                0.3139186186372173,
                -0.9494498938189952,
                0.0,
                0.0,
            ),
            "quat_xyzw": (
                -0.9494498938189952,
                0.0,
                0.0,
                0.3139186186372173,
            ),
            "convention": "ros",
            "focal_length_mm": 16.8,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 53.40891173260072,
        },
        OVERVIEW_CAMERA_PRESET_EXO_V2: {
            "name": OVERVIEW_CAMERA_PRESET_EXO_V2,
            "pos_m": (-0.3, 0.5, 0.84),
            "target_m": (-0.05, -0.08, 0.12),
            "quat_wxyz": (
                0.07119615529557087,
                -0.18912711145647335,
                0.9165745175731074,
                -0.3450408626798933,
            ),
            "quat_xyzw": (
                -0.18912711145647335,
                0.9165745175731074,
                -0.3450408626798933,
                0.07119615529557087,
            ),
            "convention": "ros",
            "focal_length_mm": 22.0,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 48.742702288724594,
        },
    },
    "side_opposed_aloha_v1": {
        OVERVIEW_CAMERA_PRESET_EGO_V2: {
            "name": OVERVIEW_CAMERA_PRESET_EGO_V2,
            "pos_m": (0.0, -0.52, 0.64),
            "target_m": (0.0, 0.01, 0.04),
            "quat_wxyz": (
                0.35392569009476726,
                -0.9352735460232705,
                0.0,
                0.0,
            ),
            "quat_xyzw": (
                -0.9352735460232705,
                0.0,
                0.0,
                0.35392569009476726,
            ),
            "convention": "ros",
            "focal_length_mm": 16.4,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 48.544766455594875,
        },
        OVERVIEW_CAMERA_PRESET_EXO_V2: {
            "name": OVERVIEW_CAMERA_PRESET_EXO_V2,
            "pos_m": (0.12, 0.79, 0.94),
            "target_m": (0.02, -0.04, 0.04),
            "quat_wxyz": (
                0.021905187676786505,
                -0.05576827101593275,
                -0.9291007292926938,
                0.3649409507420655,
            ),
            "quat_xyzw": (
                -0.05576827101593275,
                -0.9291007292926938,
                0.3649409507420655,
                0.021905187676786505,
            ),
            "convention": "ros",
            "focal_length_mm": 27.8,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 47.11124886793431,
        },
        OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2: {
            "name": OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2,
            "pos_m": (0.86, -0.86, 1.09),
            "target_m": (0.01, -0.09, 0.05),
            "quat_wxyz": (
                0.3703541321745217,
                -0.8357767168787374,
                -0.3706019693318663,
                0.16422325240963392,
            ),
            "quat_xyzw": (
                -0.8357767168787374,
                -0.3706019693318663,
                0.16422325240963392,
                0.3703541321745217,
            ),
            "convention": "ros",
            "focal_length_mm": 36.6,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 42.20127546837421,
        },
        OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2: {
            "name": OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2,
            "pos_m": (-0.9, -0.6, 0.96),
            "target_m": (-0.03, -0.1, 0.04),
            "quat_wxyz": (
                0.348479248569579,
                -0.7922778245307075,
                0.4584684734639854,
                -0.20165495509129863,
            ),
            "quat_xyzw": (
                -0.7922778245307075,
                0.4584684734639854,
                -0.20165495509129863,
                0.348479248569579,
            ),
            "convention": "ros",
            "focal_length_mm": 32.0,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 42.51591580509913,
        },
    },
    "humanoid_shoulder_v1": {
        OVERVIEW_CAMERA_PRESET_EGO_V2: {
            "name": OVERVIEW_CAMERA_PRESET_EGO_V2,
            "pos_m": (0.0, -0.4, 0.76),
            "target_m": (0.0, 0.01, 0.04),
            "quat_wxyz": (
                0.255944435984311,
                -0.9666914945775995,
                0.0,
                0.0,
            ),
            "quat_xyzw": (
                -0.9666914945775995,
                0.0,
                0.0,
                0.255944435984311,
            ),
            "convention": "ros",
            "focal_length_mm": 17.0,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 60.340890764004904,
        },
        OVERVIEW_CAMERA_PRESET_EXO_V2: {
            "name": OVERVIEW_CAMERA_PRESET_EXO_V2,
            "pos_m": (0.18, 1.65, 1.8),
            "target_m": (0.0, 0.0, 0.08),
            "quat_wxyz": (
                0.020333534401619103,
                -0.05035334224002236,
                -0.9258830303978365,
                0.3738872855892751,
            ),
            "quat_xyzw": (
                -0.05035334224002236,
                -0.9258830303978365,
                0.3738872855892751,
                0.020333534401619103,
            ),
            "convention": "ros",
            "focal_length_mm": 56.8,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 46.02061487734926,
        },
        OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2: {
            "name": OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2,
            "pos_m": (1.35, -1.49, 1.76),
            "target_m": (0.02, -0.12, 0.16),
            "quat_wxyz": (
                0.3919163864313471,
                -0.8397341231644571,
                -0.34056447196513584,
                0.15894649689415563,
            ),
            "quat_xyzw": (
                -0.8397341231644571,
                -0.34056447196513584,
                0.15894649689415563,
                0.3919163864313471,
            ),
            "convention": "ros",
            "focal_length_mm": 55.2,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 39.96167900534896,
        },
        OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2: {
            "name": OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2,
            "pos_m": (-1.35, -1.49, 1.76),
            "target_m": (-0.05, -0.12, 0.16),
            "quat_wxyz": (
                0.3905459368382787,
                -0.8427169301003511,
                0.33619468331544466,
                -0.15580494809786666,
            ),
            "quat_xyzw": (
                -0.8427169301003511,
                0.33619468331544466,
                -0.15580494809786666,
                0.3905459368382787,
            ),
            "convention": "ros",
            "focal_length_mm": 53.0,
            "horizontal_aperture_mm": 20.955,
            "vertical_aperture_mm": 20.955,
            "clipping_range": (0.01, 10.0),
            "elevation_deg": 40.27052715377266,
        },
    },
}

# Deprecated visual-only arm mount preview stub: the Phase 1 collider-mismatch
# ``elevated_shoulder_v1`` visual-only hack has been removed and superseded by
# real physics-backed layouts in ``bimanual_so101.core.visual_data.arm_layouts``
# (``humanoid_shoulder_v1``, ``tabletop_convergent_v1``, ``side_opposed_aloha_v1``).
ARM_MOUNT_PREVIEW_TABLETOP: str = "tabletop_default"
DEFAULT_ARM_MOUNT_PREVIEW_PRESET: str = ARM_MOUNT_PREVIEW_TABLETOP
VALID_ARM_MOUNT_PREVIEW_PRESETS: tuple[str, ...] = (
    ARM_MOUNT_PREVIEW_TABLETOP,
)

ARM_MOUNT_PREVIEW_PRESETS: dict[str, dict[str, Any]] = {
    ARM_MOUNT_PREVIEW_TABLETOP: {
        "name": ARM_MOUNT_PREVIEW_TABLETOP,
        "visual_only": True,
        "benchmark_physics_unchanged": True,
        "left_base_offset_world_m": (0.0, 0.0, 0.0),
        "right_base_offset_world_m": (0.0, 0.0, 0.0),
        "riser_height_m": 0.0,
        "riser_footprint_xy_m": (0.0, 0.0),
        "description": (
            "Standard tabletop SO-101 benchmark mounting (strict no-op; use "
            "bimanual_so101.core.visual_data.arm_layouts for real physics-backed layouts)."
        ),
    },
}


def validate_arm_mount_preview_preset(preset: str) -> str:
    """Validate deprecated arm_mount_preview preset (fail-closed; rejects removed elevated_shoulder_v1)."""
    name = str(preset)
    if name == "elevated_shoulder_v1":
        raise ValueError(
            "Visual-only 'elevated_shoulder_v1' arm-mount preview hack has been removed; "
            "use real physics arm_layout_preset='humanoid_shoulder_v1' from "
            "bimanual_so101.core.visual_data.arm_layouts instead."
        )
    if name not in VALID_ARM_MOUNT_PREVIEW_PRESETS:
        raise ValueError(
            f"Unsupported arm_mount_preview preset {preset!r}; "
            f"expected one of {VALID_ARM_MOUNT_PREVIEW_PRESETS}"
        )
    return name


def resolve_arm_mount_preview_preset(
    preset: str = DEFAULT_ARM_MOUNT_PREVIEW_PRESET,
) -> dict[str, Any]:
    """Return a fresh copy of the no-op tabletop arm mount preview spec (fail-closed)."""
    key = validate_arm_mount_preview_preset(preset)
    src = ARM_MOUNT_PREVIEW_PRESETS[key]
    return {
        "name": str(src["name"]),
        "visual_only": bool(src["visual_only"]),
        "benchmark_physics_unchanged": bool(src["benchmark_physics_unchanged"]),
        "left_base_offset_world_m": tuple(float(v) for v in src["left_base_offset_world_m"]),
        "right_base_offset_world_m": tuple(float(v) for v in src["right_base_offset_world_m"]),
        "riser_height_m": float(src["riser_height_m"]),
        "riser_footprint_xy_m": tuple(float(v) for v in src["riser_footprint_xy_m"]),
        "description": str(src["description"]),
    }


def validate_camera_arm_layout_preset(arm_layout_preset: str) -> str:
    """Validate arm layout preset name for camera preset resolution (fail-closed)."""
    key = str(arm_layout_preset)
    if key not in VALID_CAMERA_ARM_LAYOUT_PRESETS:
        raise ValueError(
            f"Unsupported arm_layout_preset {arm_layout_preset!r}; "
            f"expected one of {VALID_CAMERA_ARM_LAYOUT_PRESETS}"
        )
    return key


def _copy_camera_preset_dict(src: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": str(src["name"]),
        "pos_m": tuple(float(v) for v in src["pos_m"]),
        "target_m": tuple(float(v) for v in src["target_m"]),
        "quat_wxyz": tuple(float(v) for v in src["quat_wxyz"]),
        "quat_xyzw": tuple(float(v) for v in src["quat_xyzw"]),
        "convention": str(src["convention"]),
        "focal_length_mm": float(src["focal_length_mm"]),
        "horizontal_aperture_mm": float(src["horizontal_aperture_mm"]),
        "vertical_aperture_mm": float(src["vertical_aperture_mm"]),
        "clipping_range": tuple(float(v) for v in src["clipping_range"]),
        "elevation_deg": float(src["elevation_deg"]),
    }


def resolve_layout_camera_preset(
    preset_name: str,
    arm_layout_preset: str = DEFAULT_CAMERA_ARM_LAYOUT_PRESET,
) -> dict[str, Any]:
    """Resolve a camera preset with per-arm-layout framing overrides (fail-closed, pure CPU)."""
    cam_key = validate_overview_camera_preset(preset_name)
    layout_key = validate_camera_arm_layout_preset(arm_layout_preset)
    override = LAYOUT_CAMERA_OVERRIDES.get(layout_key, {}).get(cam_key)
    if override is not None:
        return _copy_camera_preset_dict(override)
    return _copy_camera_preset_dict(OVERVIEW_CAMERA_PRESETS[cam_key])


def parse_dual_overview_presets(raw: str | Sequence[str] | None) -> tuple[str, str]:
    """Parse and validate a 2-preset ``(ego_preset, exo_preset)`` pair (fail-closed, pure CPU)."""
    if raw is None:
        raise ValueError(
            "dual_overview_presets cannot be None; expected 'ego_preset,exo_preset' "
            f"from {VALID_OVERVIEW_CAMERA_PRESETS}"
        )
    if isinstance(raw, str):
        parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    elif isinstance(raw, Sequence):
        parts = [str(tok).strip() for tok in raw if str(tok).strip()]
    else:
        raise ValueError(
            f"dual_overview_presets must be a comma-separated string or 2-item sequence, got {raw!r}"
        )
    if len(parts) != 2:
        raise ValueError(
            f"dual_overview_presets must specify exactly 2 presets (ego,exo), got {raw!r}"
        )
    ego_name = validate_overview_camera_preset(parts[0])
    exo_name = validate_overview_camera_preset(parts[1])
    return (ego_name, exo_name)


def resolve_dual_overview_camera_configs(
    raw: str | Sequence[str] = DEFAULT_DUAL_OVERVIEW_PRESETS,
    *,
    ego_camera_json: str | Path | None = None,
    exo_camera_json: str | Path | None = None,
    arm_layout_preset: str = DEFAULT_CAMERA_ARM_LAYOUT_PRESET,
) -> dict[str, dict[str, Any]]:
    """Resolve ``{'overview_ego': cfg_ego, 'overview_exo': cfg_exo}`` configs (pure CPU)."""
    ego_name, exo_name = parse_dual_overview_presets(raw)
    return {
        "overview_ego": resolve_overview_camera_config(
            ego_name,
            overview_camera_json=ego_camera_json,
            arm_layout_preset=arm_layout_preset,
        ),
        "overview_exo": resolve_overview_camera_config(
            exo_name,
            overview_camera_json=exo_camera_json,
            arm_layout_preset=arm_layout_preset,
        ),
    }


def _normalize_json_camera_entry(raw_entry: Mapping[str, Any], label: str) -> dict[str, Any]:
    return {
        "name": str(raw_entry["name"]),
        "pos_m": _validate_finite_floats(raw_entry.get("pos_m"), 3, f"{label}.pos_m"),
        "target_m": _validate_finite_floats(raw_entry.get("target_m"), 3, f"{label}.target_m"),
        "quat_wxyz": _validate_finite_floats(raw_entry.get("quat_wxyz"), 4, f"{label}.quat_wxyz"),
        "quat_xyzw": _validate_finite_floats(raw_entry.get("quat_xyzw"), 4, f"{label}.quat_xyzw"),
        "convention": str(raw_entry["convention"]),
        "focal_length_mm": float(raw_entry["focal_length_mm"]),
        "horizontal_aperture_mm": float(raw_entry["horizontal_aperture_mm"]),
        "vertical_aperture_mm": float(raw_entry["vertical_aperture_mm"]),
        "clipping_range": _validate_finite_floats(
            raw_entry.get("clipping_range"), 2, f"{label}.clipping_range", positive=True
        ),
        "elevation_deg": float(raw_entry["elevation_deg"]),
    }


def load_camera_presets_library(
    path: str | Path | None = None,
    *,
    verify_parity: bool = True,
) -> dict[str, Any]:
    """Load and validate ``configs/camera_presets_library.json`` (pure CPU)."""
    resolved = (
        DEFAULT_CAMERA_PRESETS_LIBRARY_JSON
        if path is None
        else Path(path).expanduser().resolve()
    )
    if not resolved.is_file():
        raise FileNotFoundError(f"Camera presets library JSON not found: {resolved}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Camera presets library JSON must be an object: {resolved}")
    ov_raw = data.get("overview_presets")
    if not isinstance(ov_raw, dict):
        raise ValueError(f"Camera presets library missing 'overview_presets' mapping: {resolved}")
    normalized_overview: dict[str, dict[str, Any]] = {}
    for preset_name, raw_entry in ov_raw.items():
        if not isinstance(raw_entry, dict):
            raise ValueError(f"Invalid overview preset entry for {preset_name!r} in {resolved}")
        normalized_overview[str(preset_name)] = _normalize_json_camera_entry(
            raw_entry, str(preset_name)
        )

    lo_raw = data.get("layout_overrides") or {}
    if not isinstance(lo_raw, dict):
        raise ValueError(f"Camera presets library 'layout_overrides' must be a mapping: {resolved}")
    normalized_overrides: dict[str, dict[str, dict[str, Any]]] = {}
    for layout_name, cam_map in lo_raw.items():
        if not isinstance(cam_map, dict):
            raise ValueError(f"Invalid layout_overrides mapping for {layout_name!r} in {resolved}")
        normalized_overrides[str(layout_name)] = {}
        for cam_name, raw_entry in cam_map.items():
            if not isinstance(raw_entry, dict):
                raise ValueError(
                    f"Invalid layout_overrides entry for {layout_name!r}/{cam_name!r} in {resolved}"
                )
            normalized_overrides[str(layout_name)][str(cam_name)] = _normalize_json_camera_entry(
                raw_entry, f"{layout_name}.{cam_name}"
            )

    if verify_parity:
        if set(normalized_overview.keys()) != set(OVERVIEW_CAMERA_PRESETS.keys()):
            raise ValueError(
                f"Camera presets library keys mismatch: JSON={sorted(normalized_overview.keys())} "
                f"vs code={sorted(OVERVIEW_CAMERA_PRESETS.keys())}"
            )
        for key, code_entry in OVERVIEW_CAMERA_PRESETS.items():
            json_entry = normalized_overview[key]
            if json_entry != code_entry:
                raise ValueError(
                    f"Camera presets library drift on {key!r}: JSON={json_entry!r} vs code={code_entry!r}"
                )
        if set(normalized_overrides.keys()) != set(LAYOUT_CAMERA_OVERRIDES.keys()):
            raise ValueError(
                f"Camera presets library layout_overrides keys mismatch: "
                f"JSON={sorted(normalized_overrides.keys())} vs code={sorted(LAYOUT_CAMERA_OVERRIDES.keys())}"
            )
        for layout_key, code_map in LAYOUT_CAMERA_OVERRIDES.items():
            json_map = normalized_overrides[layout_key]
            if set(json_map.keys()) != set(code_map.keys()):
                raise ValueError(
                    f"Camera presets library layout_overrides[{layout_key!r}] keys mismatch: "
                    f"JSON={sorted(json_map.keys())} vs code={sorted(code_map.keys())}"
                )
            for cam_key, code_entry in code_map.items():
                if json_map[cam_key] != code_entry:
                    raise ValueError(
                        f"Camera presets library drift on layout_overrides[{layout_key!r}][{cam_key!r}]: "
                        f"JSON={json_map[cam_key]!r} vs code={code_entry!r}"
                    )
    return {
        "schema_version": str(data.get("schema_version", "")),
        "path": str(resolved),
        "default_overview_camera_preset": str(
            data.get("default_overview_camera_preset", DEFAULT_OVERVIEW_CAMERA_PRESET)
        ),
        "default_ego_camera_preset": str(
            data.get("default_ego_camera_preset", DEFAULT_EGO_CAMERA_PRESET)
        ),
        "default_exo_camera_preset": str(
            data.get("default_exo_camera_preset", DEFAULT_EXO_CAMERA_PRESET)
        ),
        "default_corner_camera_preset": str(
            data.get("default_corner_camera_preset", DEFAULT_CORNER_CAMERA_PRESET)
        ),
        "default_dual_overview_presets": tuple(
            str(v) for v in data.get("default_dual_overview_presets", DEFAULT_DUAL_OVERVIEW_PRESETS)
        ),
        "default_arm_layout_preset": str(
            data.get("default_arm_layout_preset", DEFAULT_CAMERA_ARM_LAYOUT_PRESET)
        ),
        "valid_arm_layout_presets": tuple(
            str(v) for v in data.get("valid_arm_layout_presets", VALID_CAMERA_ARM_LAYOUT_PRESETS)
        ),
        "valid_overview_camera_presets": tuple(
            str(v) for v in data.get("valid_overview_camera_presets", VALID_OVERVIEW_CAMERA_PRESETS)
        ),
        "overview_presets": normalized_overview,
        "layout_overrides": normalized_overrides,
        "overview_preset_metadata": dict(data.get("overview_preset_metadata") or {}),
        "wrist_optics_presets": dict(data.get("wrist_optics_presets") or {}),
        "workspace_geometry_summary": dict(data.get("workspace_geometry_summary") or {}),
    }


def validate_overview_camera_preset(preset: str) -> str:
    """Validate overview camera preset name (fail-closed on unknown names)."""
    name = str(preset)
    if name not in VALID_OVERVIEW_CAMERA_PRESETS:
        raise ValueError(
            f"Unsupported overview_camera_preset {preset!r}; "
            f"expected one of {VALID_OVERVIEW_CAMERA_PRESETS}"
        )
    return name


def resolve_overview_camera_preset(
    name: str = DEFAULT_OVERVIEW_CAMERA_PRESET,
) -> dict[str, Any]:
    """Return a fresh copy of the canonical overview camera preset dict (fail-closed)."""
    key = validate_overview_camera_preset(name)
    return _copy_camera_preset_dict(OVERVIEW_CAMERA_PRESETS[key])


def _validate_finite_floats(raw: Any, count: int, field_name: str, *, positive: bool = False) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) != count:
        raise ValueError(f"{field_name} must be a sequence of {count} finite floats, got {raw!r}")
    vals = tuple(float(v) for v in raw)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{field_name} contains non-finite value: {raw!r}")
    if positive and not all(v > 0.0 for v in vals):
        raise ValueError(f"{field_name} values must be > 0, got {raw!r}")
    return vals


def _quat_wxyz_to_rotmat_np(q_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def load_overview_camera_json(path: str | Path) -> dict[str, Any]:
    """Load and validate a custom ROS-convention overview camera JSON file (pure CPU)."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Custom overview camera JSON not found: {resolved}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Custom overview camera JSON must be an object: {resolved}")

    convention = str(data.get("convention", "ros"))
    if convention != "ros":
        raise ValueError(f"Custom overview camera convention must be 'ros', got {convention!r}")

    pos_m = _validate_finite_floats(data.get("pos_m"), 3, "pos_m")
    raw_f = data.get("focal_length_mm")
    if raw_f is None:
        raise ValueError("Custom overview camera JSON missing required 'focal_length_mm'")
    focal_length_mm = float(raw_f)
    if not math.isfinite(focal_length_mm) or focal_length_mm <= 0.0:
        raise ValueError(f"focal_length_mm must be positive finite, got {raw_f!r}")

    ha_raw = data.get("horizontal_aperture_mm", 20.955)
    horizontal_aperture_mm = float(ha_raw)
    if not math.isfinite(horizontal_aperture_mm) or horizontal_aperture_mm <= 0.0:
        raise ValueError(f"horizontal_aperture_mm must be positive finite, got {ha_raw!r}")

    va_raw = data.get("vertical_aperture_mm", horizontal_aperture_mm)
    vertical_aperture_mm = float(va_raw)
    if not math.isfinite(vertical_aperture_mm) or vertical_aperture_mm <= 0.0:
        raise ValueError(f"vertical_aperture_mm must be positive finite, got {va_raw!r}")

    clip_raw = data.get("clipping_range", data.get("clipping_range_m", (0.01, 10.0)))
    clipping_range = _validate_finite_floats(clip_raw, 2, "clipping_range", positive=True)
    if clipping_range[0] >= clipping_range[1]:
        raise ValueError(f"clipping_range requires near < far, got {clipping_range!r}")

    has_wxyz = data.get("quat_wxyz") is not None
    has_xyzw = data.get("quat_xyzw") is not None
    if not has_wxyz and not has_xyzw:
        raise ValueError("Custom overview camera JSON must provide 'quat_wxyz' or 'quat_xyzw'")

    q_wxyz_arr: np.ndarray | None = None
    q_xyzw_arr: np.ndarray | None = None
    if has_wxyz:
        raw_wxyz = np.asarray(_validate_finite_floats(data["quat_wxyz"], 4, "quat_wxyz"), dtype=np.float64)
        n_w = float(np.linalg.norm(raw_wxyz))
        if n_w <= 1e-9:
            raise ValueError(f"quat_wxyz norm must be > 1e-9, got {raw_wxyz.tolist()}")
        q_wxyz_arr = raw_wxyz / n_w
    if has_xyzw:
        raw_xyzw = np.asarray(_validate_finite_floats(data["quat_xyzw"], 4, "quat_xyzw"), dtype=np.float64)
        n_x = float(np.linalg.norm(raw_xyzw))
        if n_x <= 1e-9:
            raise ValueError(f"quat_xyzw norm must be > 1e-9, got {raw_xyzw.tolist()}")
        q_xyzw_arr = raw_xyzw / n_x

    if q_wxyz_arr is not None and q_xyzw_arr is not None:
        q_xyzw_from_wxyz = np.array(
            [q_wxyz_arr[1], q_wxyz_arr[2], q_wxyz_arr[3], q_wxyz_arr[0]], dtype=np.float64
        )
        if abs(float(np.dot(q_xyzw_from_wxyz, q_xyzw_arr))) < 0.999:
            raise ValueError(
                "Custom overview camera JSON has inconsistent quat_wxyz and quat_xyzw "
                f"(|dot|={abs(float(np.dot(q_xyzw_from_wxyz, q_xyzw_arr))):.6f} < 0.999)"
            )
    elif q_wxyz_arr is not None:
        q_xyzw_arr = np.array(
            [q_wxyz_arr[1], q_wxyz_arr[2], q_wxyz_arr[3], q_wxyz_arr[0]], dtype=np.float64
        )
    else:
        assert q_xyzw_arr is not None
        q_wxyz_arr = np.array(
            [q_xyzw_arr[3], q_xyzw_arr[0], q_xyzw_arr[1], q_xyzw_arr[2]], dtype=np.float64
        )

    quat_wxyz = tuple(float(v) for v in q_wxyz_arr.tolist())
    quat_xyzw = tuple(float(v) for v in q_xyzw_arr.tolist())
    r_ros = _quat_wxyz_to_rotmat_np(quat_wxyz)
    fwd = r_ros[:, 2]

    if data.get("elevation_deg") is not None:
        elevation_deg = float(data["elevation_deg"])
        if not math.isfinite(elevation_deg):
            raise ValueError(f"elevation_deg must be finite, got {data['elevation_deg']!r}")
    else:
        elevation_deg = float(math.degrees(math.asin(max(-1.0, min(1.0, -float(fwd[2]))))))

    if data.get("target_m") is not None:
        target_m = _validate_finite_floats(data["target_m"], 3, "target_m")
    else:
        pos_arr = np.asarray(pos_m, dtype=np.float64)
        if float(fwd[2]) < -1e-6:
            t_hit = (0.03 - float(pos_arr[2])) / float(fwd[2])
            if t_hit > 0.05:
                tgt = pos_arr + t_hit * fwd
            else:
                tgt = pos_arr + 0.65 * fwd
        else:
            tgt = pos_arr + 0.65 * fwd
        target_m = tuple(float(v) for v in tgt.tolist())

    name = str(data.get("name") or f"custom_json:{resolved.stem}")
    return {
        "name": name,
        "pos_m": pos_m,
        "target_m": target_m,
        "quat_wxyz": quat_wxyz,
        "quat_xyzw": quat_xyzw,
        "convention": "ros",
        "focal_length_mm": focal_length_mm,
        "horizontal_aperture_mm": horizontal_aperture_mm,
        "vertical_aperture_mm": vertical_aperture_mm,
        "clipping_range": clipping_range,
        "elevation_deg": elevation_deg,
        "custom_json_path": str(resolved),
    }


def resolve_overview_camera_config(
    name: str = DEFAULT_OVERVIEW_CAMERA_PRESET,
    *,
    overview_camera_json: str | Path | None = None,
    arm_layout_preset: str = DEFAULT_CAMERA_ARM_LAYOUT_PRESET,
) -> dict[str, Any]:
    """Resolve either a custom overview camera JSON file or a layout-aware canonical preset (pure CPU)."""
    if overview_camera_json is not None and str(overview_camera_json).strip():
        return load_overview_camera_json(overview_camera_json)
    return resolve_layout_camera_preset(name, arm_layout_preset=arm_layout_preset)


def build_overview_camera_metadata(
    preset_name: str = DEFAULT_OVERVIEW_CAMERA_PRESET,
    *,
    width: int = 480,
    height: int = 480,
    focal_length_mm: float | None = None,
    overview_camera_json: str | Path | None = None,
    arm_layout_preset: str = DEFAULT_CAMERA_ARM_LAYOUT_PRESET,
) -> dict[str, Any]:
    """Build JSON-serializable overview extrinsics and intrinsics metadata (pure CPU)."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"width and height must be positive, got ({width!r}, {height!r})")
    preset = resolve_overview_camera_config(
        preset_name,
        overview_camera_json=overview_camera_json,
        arm_layout_preset=arm_layout_preset,
    )
    f_mm = float(preset["focal_length_mm"] if focal_length_mm is None else focal_length_mm)
    if not math.isfinite(f_mm) or f_mm <= 0.0:
        raise ValueError(f"focal_length_mm must be positive finite, got {focal_length_mm!r}")
    ha_mm = float(preset["horizontal_aperture_mm"])
    va_mm = ha_mm * float(h) / float(w)
    fx = float(w) * f_mm / ha_mm
    hfov_deg = math.degrees(2.0 * math.atan(ha_mm / (2.0 * f_mm)))
    vfov_deg = math.degrees(2.0 * math.atan(va_mm / (2.0 * f_mm)))
    out: dict[str, Any] = {
        "preset": preset["name"],
        "pos_m": list(preset["pos_m"]),
        "target_m": list(preset["target_m"]),
        "quat_wxyz": list(preset["quat_wxyz"]),
        "quat_xyzw": list(preset["quat_xyzw"]),
        "convention": preset["convention"],
        "elevation_deg": float(preset["elevation_deg"]),
        "focal_length_mm": f_mm,
        "horizontal_aperture_mm": ha_mm,
        "vertical_aperture_mm": va_mm,
        "clipping_range_m": list(preset["clipping_range"]),
        "width": w,
        "height": h,
        "hfov_deg": hfov_deg,
        "vfov_deg": vfov_deg,
        "intrinsic_3x3": [[fx, 0.0, w * 0.5], [0.0, fx, h * 0.5], [0.0, 0.0, 1.0]],
    }
    if "custom_json_path" in preset:
        out["custom_json_path"] = preset["custom_json_path"]
    return out


def validate_wrist_housing_tint(wrist_housing_tint: str) -> str:
    tint = str(wrist_housing_tint)
    if tint not in VALID_WRIST_HOUSING_TINTS:
        raise ValueError(
            f"Unsupported wrist_housing_tint {wrist_housing_tint!r}; "
            f"expected one of {VALID_WRIST_HOUSING_TINTS}"
        )
    return tint


def resolve_camera_housing_color_rgb(
    robot_tint_rgb: Sequence[float] = CAMERA_HOUSING_WHITE_RGB,
    *,
    wrist_housing_tint: str = DEFAULT_WRIST_HOUSING_TINT,
) -> tuple[float, float, float]:
    """Resolve 3D-printed wrist camera bracket RGB for ``white`` or ``charcoal`` mode."""
    tint = validate_wrist_housing_tint(wrist_housing_tint)
    if tint == WRIST_HOUSING_TINT_CHARCOAL:
        return CAMERA_HOUSING_CHARCOAL_RGB
    vals = tuple(float(v) for v in robot_tint_rgb)
    if len(vals) != 3:
        raise ValueError(f"robot_tint_rgb must have length 3, got {robot_tint_rgb!r}")
    return vals  # type: ignore[return-value]


def validate_wave_dome_mode(mode: str) -> str:
    m = str(mode)
    if m not in VALID_WAVE_DOME_MODES:
        raise ValueError(
            f"Unsupported wave dome_light_mode {mode!r}; expected one of {VALID_WAVE_DOME_MODES}"
        )
    return m


def validate_scene_profile(scene_profile: str) -> str:
    prof = str(scene_profile)
    if prof not in VALID_SCENE_PROFILES:
        raise ValueError(
            f"Unsupported scene_profile {scene_profile!r}; expected one of {VALID_SCENE_PROFILES}"
        )
    return prof


def resolve_task_prompt(task_prompt: str | None, scene_profile: str = SCENE_PROFILE_CLEAN) -> str:
    """Resolve canonical task prompt while keeping ``total_tasks == 1`` per profile."""
    prof = validate_scene_profile(scene_profile)
    raw = "" if task_prompt is None else str(task_prompt).strip()
    if prof == SCENE_PROFILE_CLUTTERED:
        if not raw or raw == DEFAULT_M6_TASK_PROMPT:
            return CLUTTERED_TASK_PROMPT
        return raw
    if not raw:
        return DEFAULT_M6_TASK_PROMPT
    return raw


def _color_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _point_to_segment_dist_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    vx = bx - ax
    vy = by - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    proj_x = ax + t * vx
    proj_y = ay + t * vy
    return math.hypot(px - proj_x, py - proj_y)


@dataclass(frozen=True)
class DistractorPlacement:
    """Concrete local-frame pose of one distractor for a single episode."""

    slot_name: str
    archetype_id: str
    shape: str
    size_xyz_m: tuple[float, float, float]
    pos_local_xyz_m: tuple[float, float, float]
    yaw_rad: float
    color_rgb: tuple[float, float, float]
    active: bool

    @property
    def quat_xyzw(self) -> tuple[float, float, float, float]:
        half = 0.5 * float(self.yaw_rad)
        return (0.0, 0.0, math.sin(half), math.cos(half))

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_name": self.slot_name,
            "archetype_id": self.archetype_id,
            "shape": self.shape,
            "size_xyz_m": [float(v) for v in self.size_xyz_m],
            "pos_local_xyz_m": [float(v) for v in self.pos_local_xyz_m],
            "yaw_rad": float(self.yaw_rad),
            "quat_xyzw": [float(v) for v in self.quat_xyzw],
            "color_rgb": [float(v) for v in self.color_rgb],
            "active": bool(self.active),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DistractorPlacement":
        return cls(
            slot_name=str(data["slot_name"]),
            archetype_id=str(data["archetype_id"]),
            shape=str(data["shape"]),
            size_xyz_m=tuple(float(v) for v in data["size_xyz_m"]),  # type: ignore[arg-type]
            pos_local_xyz_m=tuple(float(v) for v in data["pos_local_xyz_m"]),  # type: ignore[arg-type]
            yaw_rad=float(data["yaw_rad"]),
            color_rgb=tuple(float(v) for v in data["color_rgb"]),  # type: ignore[arg-type]
            active=bool(data["active"]),
        )


@dataclass(frozen=True)
class DistractorLayout:
    """Complete deterministic per-episode layout for all 5 slots (4 active, 1 parked)."""

    seed: int
    cube_xy_m: tuple[float, float]
    placements: tuple[DistractorPlacement, ...]
    annulus_max_used_m: float

    @property
    def active_placements(self) -> tuple[DistractorPlacement, ...]:
        return tuple(p for p in self.placements if p.active)

    @property
    def inactive_placements(self) -> tuple[DistractorPlacement, ...]:
        return tuple(p for p in self.placements if not p.active)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "cube_xy_m": [float(self.cube_xy_m[0]), float(self.cube_xy_m[1])],
            "annulus_max_used_m": float(self.annulus_max_used_m),
            "active_count": len(self.active_placements),
            "placements": [p.to_dict() for p in self.placements],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DistractorLayout":
        return cls(
            seed=int(data["seed"]),
            cube_xy_m=(float(data["cube_xy_m"][0]), float(data["cube_xy_m"][1])),
            placements=tuple(DistractorPlacement.from_dict(p) for p in data["placements"]),
            annulus_max_used_m=float(data["annulus_max_used_m"]),
        )


def _is_valid_distractor_xy(
    x: float,
    y: float,
    radius_m: float,
    cube_xy: tuple[float, float],
    placed_xyr: Sequence[tuple[float, float, float]],
    *,
    min_cube_dist_m: float,
    max_cube_dist_m: float,
    min_pair_dist_m: float,
    left_base_xy: Sequence[float] | None = None,
    right_base_xy: Sequence[float] | None = None,
    handover_xy: Sequence[float] | None = None,
    base_excl_radius_m: float | None = None,
    handover_excl_radius_m: float | None = None,
) -> bool:
    l_xy = (
        (float(LEFT_BASE_M[0]), float(LEFT_BASE_M[1]))
        if left_base_xy is None
        else (float(left_base_xy[0]), float(left_base_xy[1]))
    )
    r_xy = (
        (float(RIGHT_BASE_M[0]), float(RIGHT_BASE_M[1]))
        if right_base_xy is None
        else (float(right_base_xy[0]), float(right_base_xy[1]))
    )
    ho_xy = (
        (float(HANDOVER_EXCL_XY_M[0]), float(HANDOVER_EXCL_XY_M[1]))
        if handover_xy is None
        else (float(handover_xy[0]), float(handover_xy[1]))
    )
    base_rad = float(BASE_EXCL_RADIUS_M if base_excl_radius_m is None else base_excl_radius_m)
    ho_rad = float(HANDOVER_EXCL_RADIUS_M if handover_excl_radius_m is None else handover_excl_radius_m)

    # Inside safe table bounds with full footprint margin.
    if (
        x - radius_m < TABLE_SAFE_X_BOUNDS_M[0]
        or x + radius_m > TABLE_SAFE_X_BOUNDS_M[1]
        or y - radius_m < TABLE_SAFE_Y_BOUNDS_M[0]
        or y + radius_m > TABLE_SAFE_Y_BOUNDS_M[1]
    ):
        return False

    # Annulus around red target cube.
    dc = math.hypot(x - cube_xy[0], y - cube_xy[1])
    if dc < min_cube_dist_m - 1e-9 or dc > max_cube_dist_m + 1e-9:
        return False

    # Strictly outside left/right robot base pedestals.
    if math.hypot(x - l_xy[0], y - l_xy[1]) < base_rad + radius_m:
        return False
    if math.hypot(x - r_xy[0], y - r_xy[1]) < base_rad + radius_m:
        return False

    # Strictly outside basket footprint [0.24..0.44, -0.14..0.06] m.
    if (
        BASKET_EXCL_X_BOUNDS_M[0] - radius_m <= x <= BASKET_EXCL_X_BOUNDS_M[1] + radius_m
        and BASKET_EXCL_Y_BOUNDS_M[0] - radius_m <= y <= BASKET_EXCL_Y_BOUNDS_M[1] + radius_m
    ):
        return False

    # Strictly outside mid-air handover presentation zone.
    if math.hypot(x - ho_xy[0], y - ho_xy[1]) < ho_rad + radius_m:
        return False

    # Strictly outside left gripper approach corridor (left base -> cube).
    d_corr = _point_to_segment_dist_2d(
        x, y, l_xy[0], l_xy[1], cube_xy[0], cube_xy[1]
    )
    if d_corr < APPROACH_CORRIDOR_HALF_WIDTH_M + radius_m:
        return False

    # Pairwise separation from already placed distractors.
    for ox, oy, orad in placed_xyr:
        min_sep = max(float(min_pair_dist_m), float(radius_m) + float(orad) + 0.012)
        if math.hypot(x - ox, y - oy) < min_sep:
            return False

    return True


def _jitter_distractor_color(
    rng: np.random.Generator,
    base_rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Slightly jitter distractor RGB while guaranteeing non-red high contrast."""
    for _ in range(16):
        cand = tuple(
            round(float(np.clip(c + rng.uniform(-0.08, 0.08), 0.05, 0.96)), 4)
            for c in base_rgb
        )
        # Keep strictly non-red: avoid strong red dominance and keep distance from target cube.
        if _color_distance(cand, RED_CUBE_DIFFUSE_RGB) >= 0.42 and not (
            cand[0] > 0.55 and cand[0] > cand[1] + 0.20 and cand[0] > cand[2] + 0.20
        ):
            return cand  # type: ignore[return-value]
    return base_rgb


def sample_distractor_layout(
    seed: int,
    cube_xy: Sequence[float],
    *,
    num_active: int = 4,
    min_cube_dist_m: float = DEFAULT_MIN_CUBE_DIST_M,
    max_cube_dist_m: float = DEFAULT_MAX_CUBE_DIST_M,
    min_pair_dist_m: float = DEFAULT_MIN_PAIR_DIST_M,
    left_base_xy: Sequence[float] | None = None,
    right_base_xy: Sequence[float] | None = None,
    handover_xy: Sequence[float] | None = None,
    base_excl_radius_m: float | None = None,
    handover_excl_radius_m: float | None = None,
    arm_layout_preset: str | None = None,
) -> DistractorLayout:
    """Sample a deterministic collision-free annulus of ``num_active`` non-red distractors.

    Optionally accepts explicit ``left_base_xy`` / ``right_base_xy`` / ``handover_xy``
    (or ``arm_layout_preset``) so shifted arm pedestals and handover corridors are
    excluded cleanly across all 4 physics-backed arm layouts.
    """
    n_active = int(num_active)
    if n_active < 1 or n_active > len(DISTRACTOR_POOL):
        raise ValueError(f"num_active must be in 1..{len(DISTRACTOR_POOL)}, got {num_active!r}")
    if float(min_cube_dist_m) <= 0.0 or float(max_cube_dist_m) < float(min_cube_dist_m):
        raise ValueError("Invalid cube annulus distance bounds")
    if float(min_pair_dist_m) < 0.065:
        raise ValueError(f"min_pair_dist_m must be >= 0.065 m, got {min_pair_dist_m!r}")

    eff_left_xy = left_base_xy
    eff_right_xy = right_base_xy
    eff_ho_xy = handover_xy
    eff_base_rad = base_excl_radius_m
    eff_ho_rad = handover_excl_radius_m
    if arm_layout_preset is not None:
        from .arm_layouts import arm_layout_distractor_exclusions

        excl = arm_layout_distractor_exclusions(arm_layout_preset)
        if eff_left_xy is None:
            eff_left_xy = excl["left_base_xy_m"]
        if eff_right_xy is None:
            eff_right_xy = excl["right_base_xy_m"]
        if eff_ho_xy is None:
            eff_ho_xy = excl["handover_xy_m"]
        if eff_base_rad is None:
            eff_base_rad = float(excl["base_exclusion_radius_m"])
        if eff_ho_rad is None:
            eff_ho_rad = float(excl["handover_exclusion_radius_m"])

    c_xy = (float(cube_xy[0]), float(cube_xy[1]))
    seq = np.random.SeedSequence([abs(int(seed)) % (1 << 31), 0xD157A4C7])
    rng = np.random.default_rng(seq)

    order = rng.permutation(len(DISTRACTOR_POOL)).tolist()
    active_specs = [DISTRACTOR_POOL[i] for i in order[:n_active]]
    inactive_specs = [DISTRACTOR_POOL[i] for i in order[n_active:]]

    # Try calibrated annulus first; widen gently only for extreme corner cube poses.
    radius_tiers = (
        float(max_cube_dist_m),
        max(float(max_cube_dist_m), 0.205),
        max(float(max_cube_dist_m), 0.230),
        max(float(max_cube_dist_m), 0.280),
    )
    chosen_xy_yaw: list[tuple[float, float, float]] | None = None
    used_max_r = float(max_cube_dist_m)

    for max_r in radius_tiers:
        for _restart in range(24):
            placed_xyr: list[tuple[float, float, float]] = []
            cur_sol: list[tuple[float, float, float]] = []
            # Angular sector jitter promotes visual spread around the target cube.
            base_ang = float(rng.uniform(-math.pi, math.pi))
            sector_step = (2.0 * math.pi) / float(n_active)
            ok = True
            for k, spec in enumerate(active_specs):
                rad_k = spec.xy_footprint_radius_m
                found = False
                for attempt in range(90):
                    if attempt < 45:
                        ang = base_ang + k * sector_step + float(rng.uniform(-0.75 * sector_step, 0.75 * sector_step))
                    else:
                        ang = float(rng.uniform(-math.pi, math.pi))
                    dist = float(rng.uniform(float(min_cube_dist_m), max_r))
                    x = c_xy[0] + dist * math.cos(ang)
                    y = c_xy[1] + dist * math.sin(ang)
                    if _is_valid_distractor_xy(
                        x,
                        y,
                        rad_k,
                        c_xy,
                        placed_xyr,
                        min_cube_dist_m=float(min_cube_dist_m),
                        max_cube_dist_m=max_r,
                        min_pair_dist_m=float(min_pair_dist_m),
                        left_base_xy=eff_left_xy,
                        right_base_xy=eff_right_xy,
                        handover_xy=eff_ho_xy,
                        base_excl_radius_m=eff_base_rad,
                        handover_excl_radius_m=eff_ho_rad,
                    ):
                        yaw = float(rng.uniform(-math.pi, math.pi))
                        placed_xyr.append((x, y, rad_k))
                        cur_sol.append((x, y, yaw))
                        found = True
                        break
                if not found:
                    ok = False
                    break
            if ok:
                chosen_xy_yaw = cur_sol
                used_max_r = max_r
                break
        if chosen_xy_yaw is not None:
            break

    if chosen_xy_yaw is None:
        raise RuntimeError(
            f"Unable to place {n_active} distractors around cube_xy={c_xy} (seed={seed}) "
            "while respecting base, basket, and approach corridor exclusions"
        )

    placements_by_slot: dict[str, DistractorPlacement] = {}
    for spec, (x, y, yaw) in zip(active_specs, chosen_xy_yaw):
        color = _jitter_distractor_color(rng, spec.base_color_rgb)
        placements_by_slot[spec.slot_name] = DistractorPlacement(
            slot_name=spec.slot_name,
            archetype_id=spec.archetype_id,
            shape=spec.shape,
            size_xyz_m=spec.size_xyz_m,
            pos_local_xyz_m=(float(x), float(y), spec.rest_z_m),
            yaw_rad=float(yaw),
            color_rgb=color,
            active=True,
        )

    park_top_z = PARK_PAD_POS_M[2] + 0.5 * PARK_PAD_SIZE_M[2]
    for idx_inact, spec in enumerate(inactive_specs):
        px = PARK_PAD_POS_M[0] + (idx_inact - 0.5 * (len(inactive_specs) - 1)) * 0.12
        py = PARK_PAD_POS_M[1]
        pz = park_top_z + spec.rest_z_m
        placements_by_slot[spec.slot_name] = DistractorPlacement(
            slot_name=spec.slot_name,
            archetype_id=spec.archetype_id,
            shape=spec.shape,
            size_xyz_m=spec.size_xyz_m,
            pos_local_xyz_m=(float(px), float(py), float(pz)),
            yaw_rad=0.0,
            color_rgb=spec.base_color_rgb,
            active=False,
        )

    ordered = tuple(placements_by_slot[s.slot_name] for s in DISTRACTOR_POOL)
    return DistractorLayout(
        seed=int(seed),
        cube_xy_m=c_xy,
        placements=ordered,
        annulus_max_used_m=used_max_r,
    )


def get_cpu_distractor_obstacles(
    layout: DistractorLayout | Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return pure-CPU OBB/AABB obstacle records for planners and ScheduleGen."""
    parsed = layout if isinstance(layout, DistractorLayout) else DistractorLayout.from_dict(layout)
    obstacles: list[dict[str, Any]] = []
    for p in parsed.active_placements:
        cx, cy, cz = p.pos_local_xyz_m
        hx, hy, hz = (0.5 * p.size_xyz_m[0], 0.5 * p.size_xyz_m[1], 0.5 * p.size_xyz_m[2])
        c = math.cos(p.yaw_rad)
        s = math.sin(p.yaw_rad)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        ahx = abs(c) * hx + abs(s) * hy
        ahy = abs(s) * hx + abs(c) * hy
        obstacles.append(
            {
                "name": p.slot_name,
                "archetype_id": p.archetype_id,
                "shape": p.shape,
                "center_xyz": [float(cx), float(cy), float(cz)],
                "half_extents_xyz": [float(hx), float(hy), float(hz)],
                "yaw_rad": float(p.yaw_rad),
                "rot_3x3": rot.tolist(),
                "aabb_min_xyz": [float(cx - ahx), float(cy - ahy), float(cz - hz)],
                "aabb_max_xyz": [float(cx + ahx), float(cy + ahy), float(cz + hz)],
                "xy_radius_m": float(math.hypot(hx, hy)),
                "top_z_m": float(cz + hz),
            }
        )
    return obstacles


def sample_visual_dr_params(
    seed: int,
    *,
    wrist_housing_tint: str = DEFAULT_WRIST_HOUSING_TINT,
) -> dict[str, Any]:
    """Deterministically sample per-episode lighting, table, room, and subtle robot DR."""
    tint_mode = validate_wrist_housing_tint(wrist_housing_tint)
    seq = np.random.SeedSequence([abs(int(seed)) % (1 << 31), 0x7150A1DF])
    rng = np.random.default_rng(seq)

    # Lighting intensity & color temperature tint (warm ~3600K to cool ~6500K).
    temp_t = float(rng.uniform(0.0, 1.0))
    light_rgb = (
        round(1.00 - 0.08 * temp_t, 4),
        round(0.95 + 0.03 * temp_t, 4),
        round(0.86 + 0.14 * temp_t, 4),
    )

    # Pick a table color strictly high-contrast against the red target cube.
    table_candidates = list(_TABLE_PALETTE_RGB)
    rng.shuffle(table_candidates)
    table_rgb = (0.35, 0.35, 0.35)
    for base_t in table_candidates:
        cand = tuple(
            round(float(np.clip(c + rng.uniform(-0.04, 0.04), 0.12, 0.78)), 4)
            for c in base_t
        )
        if _color_distance(cand, RED_CUBE_DIFFUSE_RGB) >= DEFAULT_MIN_RED_CONTRAST:
            table_rgb = cand  # type: ignore[assignment]
            break

    wall_base = _WALL_PALETTE_RGB[int(rng.integers(0, len(_WALL_PALETTE_RGB)))]
    wall_rgb = tuple(round(float(np.clip(c + rng.uniform(-0.04, 0.04), 0.45, 0.90)), 4) for c in wall_base)

    floor_base = _FLOOR_PALETTE_RGB[int(rng.integers(0, len(_FLOOR_PALETTE_RGB)))]
    floor_rgb = tuple(round(float(np.clip(c + rng.uniform(-0.03, 0.03), 0.12, 0.48)), 4) for c in floor_base)

    accent_base = _ACCENT_PALETTE_RGB[int(rng.integers(0, len(_ACCENT_PALETTE_RGB)))]
    accent_rgb = tuple(round(float(np.clip(c + rng.uniform(-0.04, 0.04), 0.15, 0.65)), 4) for c in accent_base)

    robot_tint = _ROBOT_TINT_PALETTE_RGB[int(rng.integers(0, len(_ROBOT_TINT_PALETTE_RGB)))]
    ceil_val = round(float(rng.uniform(0.84, 0.94)), 4)
    cam_housing_rgb = resolve_camera_housing_color_rgb(
        robot_tint, wrist_housing_tint=tint_mode
    )

    return {
        "seed": int(seed),
        "ceiling_intensity": round(float(rng.uniform(2600.0, 4400.0)), 2),
        "fill_intensity": round(float(rng.uniform(1200.0, 2400.0)), 2),
        "dome_intensity": round(float(rng.uniform(1800.0, 3000.0)), 2),
        "light_color_rgb": list(light_rgb),
        "table_color_rgb": list(table_rgb),
        "table_roughness": round(float(rng.uniform(0.38, 0.82)), 3),
        "table_red_contrast": round(_color_distance(table_rgb, RED_CUBE_DIFFUSE_RGB), 4),
        "wall_color_rgb": list(wall_rgb),
        "floor_color_rgb": list(floor_rgb),
        "ceiling_color_rgb": [ceil_val, ceil_val, round(min(0.96, ceil_val + 0.01), 4)],
        "accent_color_rgb": list(accent_rgb),
        "robot_tint_rgb": [float(v) for v in robot_tint],
        "servo_color_rgb": [float(v) for v in ROBOT_SERVO_COLOR_RGB],
        "wrist_housing_tint": tint_mode,
        "camera_housing_color_rgb": [float(v) for v in cam_housing_rgb],
    }


def resolve_wave_dome_light_params(
    wave_seeds: Sequence[int],
    *,
    mode: str = DOME_LIGHT_MODE_AUTO,
) -> dict[str, Any]:
    """Deterministically resolve the stage-global ``/World/Light`` DomeLight for a wave.

    In Omniverse USD/RTX, ``/World/Light`` is a single stage-global ``UsdLux.DomeLight``
    outside ``/World/envs/env_{i}`` (and RTX light linking is disabled by default).
    - When ``mode == "auto"`` and all active lanes in the wave share one seed
      (e.g. ``num_envs == 1`` or same-seed G=8 waves), uses that seed's exact
      ``sample_visual_dr_params(seed)`` dome intensity & color for 100% single-env parity.
    - When a wave has multiple distinct seeds (or ``mode == "neutral"``), locks
      ``/World/Light`` deterministically to the canonical midpoint
      (``LOCKED_WAVE_DOME_INTENSITY=2400.0``, ``LOCKED_WAVE_DOME_COLOR_RGB=(0.96, 0.965, 0.93)``)
      so env 7 never clobbers envs 0..6 and results are invariant to wave ordering/size,
      while each env's sealed 6-wall ``ClutteredRoom`` still gets its exact per-seed
      local ``CeilingLight`` and ``FillLight``.
    """
    m = validate_wave_dome_mode(mode)
    seeds_int = [int(s) for s in wave_seeds]
    if not seeds_int:
        raise ValueError("wave_seeds must be non-empty")
    unique_seeds = sorted(set(seeds_int))
    if m == DOME_LIGHT_MODE_AUTO and len(unique_seeds) == 1:
        dr = sample_visual_dr_params(unique_seeds[0])
        return {
            "mode_requested": m,
            "resolved_mode": "single_seed_exact",
            "dome_light_path": GLOBAL_DOME_LIGHT_PATH,
            "seed": int(unique_seeds[0]),
            "wave_seeds": seeds_int,
            "dome_intensity": float(dr["dome_intensity"]),
            "light_color_rgb": [float(v) for v in dr["light_color_rgb"]],
        }
    return {
        "mode_requested": m,
        "resolved_mode": "wave_locked_neutral",
        "dome_light_path": GLOBAL_DOME_LIGHT_PATH,
        "seed": None,
        "wave_seeds": seeds_int,
        "dome_intensity": float(LOCKED_WAVE_DOME_INTENSITY),
        "light_color_rgb": [float(v) for v in LOCKED_WAVE_DOME_COLOR_RGB],
    }


def _quat_xyzw_to_rotmat(q_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3]))
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _read_body_local_pos_quat(base: Any, slot_name: str, env_idx: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Read local-frame ``(pos_3, quat_xyzw_4)`` from an Isaac Lab RigidObject."""
    obj = base.scene[slot_name]
    data = obj.data
    state = data.root_pose_w.torch if hasattr(data, "root_pose_w") else data.root_state_w.torch
    row = state[int(env_idx)].detach().cpu().numpy().astype(np.float64)
    origin = base.scene.env_origins[int(env_idx)].detach().cpu().numpy().astype(np.float64)
    pos_local = row[:3] - origin
    # Isaac Lab 3.0 root_pose_w/root_state_w uses XYZW quaternion in [3:7].
    quat_xyzw = row[3:7].copy()
    return pos_local, quat_xyzw


class DistractorSafetyMonitor:
    """Tracks active distractor poses and flags displacement > 15 mm or knockover."""

    def __init__(
        self,
        *,
        max_displacement_mm: float = DEFAULT_MAX_DISPLACEMENT_MM,
        max_tilt_deg: float = DEFAULT_MAX_TILT_DEG,
    ) -> None:
        self.max_displacement_mm = float(max_displacement_mm)
        self.max_tilt_deg = float(max_tilt_deg)
        self._active_slots: list[str] = []
        self._init_pos: dict[str, np.ndarray] = {}
        self._init_up: dict[str, np.ndarray] = {}
        self._max_disp_mm: dict[str, float] = {}
        self._max_tilt_deg: dict[str, float] = {}
        self._first_violation_step: int | None = None
        self._violated: set[str] = set()
        self._displaced: set[str] = set()
        self._knocked_over: set[str] = set()
        self._snapshot_taken = False

    def reset(self) -> None:
        self._active_slots.clear()
        self._init_pos.clear()
        self._init_up.clear()
        self._max_disp_mm.clear()
        self._max_tilt_deg.clear()
        self._first_violation_step = None
        self._violated.clear()
        self._displaced.clear()
        self._knocked_over.clear()
        self._snapshot_taken = False

    def snapshot_initial_poses(
        self,
        base: Any,
        active_slots: Sequence[str],
        *,
        env_idx: int = 0,
    ) -> None:
        self.reset()
        for slot in active_slots:
            pos, quat_xyzw = _read_body_local_pos_quat(base, str(slot), env_idx=env_idx)
            self.snapshot_pose_dict(str(slot), pos, quat_xyzw)
        self._snapshot_taken = True

    def snapshot_pose_dict(self, slot: str, pos_3: Sequence[float], quat_xyzw_4: Sequence[float]) -> None:
        pos = np.asarray(pos_3, dtype=np.float64).reshape(3).copy()
        up = _quat_xyzw_to_rotmat(quat_xyzw_4)[:, 2].copy()
        if slot not in self._active_slots:
            self._active_slots.append(slot)
        self._init_pos[slot] = pos
        self._init_up[slot] = up
        self._max_disp_mm[slot] = 0.0
        self._max_tilt_deg[slot] = 0.0
        self._snapshot_taken = True

    def check_pose(self, slot: str, pos_3: Sequence[float], quat_xyzw_4: Sequence[float], step_idx: int) -> dict[str, Any]:
        if slot not in self._init_pos:
            raise RuntimeError(f"DistractorSafetyMonitor has no baseline snapshot for {slot!r}")
        pos = np.asarray(pos_3, dtype=np.float64).reshape(3)
        up = _quat_xyzw_to_rotmat(quat_xyzw_4)[:, 2]
        disp_mm = float(np.linalg.norm(pos - self._init_pos[slot]) * 1000.0)
        cos_t = max(-1.0, min(1.0, float(np.dot(up, self._init_up[slot]))))
        tilt_deg = math.degrees(math.acos(cos_t))

        self._max_disp_mm[slot] = max(self._max_disp_mm[slot], disp_mm)
        self._max_tilt_deg[slot] = max(self._max_tilt_deg[slot], tilt_deg)

        is_disp = disp_mm > self.max_displacement_mm
        is_tilt = tilt_deg > self.max_tilt_deg
        if is_disp:
            self._displaced.add(slot)
        if is_tilt:
            self._knocked_over.add(slot)
        if is_disp or is_tilt:
            self._violated.add(slot)
            if self._first_violation_step is None:
                self._first_violation_step = int(step_idx)
        return {
            "slot_name": slot,
            "disp_mm": disp_mm,
            "tilt_deg": tilt_deg,
            "displaced": is_disp,
            "knocked_over": is_tilt,
        }

    def check_step(self, base: Any, step_idx: int, *, env_idx: int = 0) -> dict[str, Any]:
        if not self._snapshot_taken:
            raise RuntimeError("DistractorSafetyMonitor.snapshot_initial_poses must be called before check_step")
        per_slot: dict[str, dict[str, Any]] = {}
        any_violation = False
        for slot in self._active_slots:
            pos, quat_xyzw = _read_body_local_pos_quat(base, slot, env_idx=env_idx)
            res = self.check_pose(slot, pos, quat_xyzw, step_idx)
            per_slot[slot] = res
            if res["displaced"] or res["knocked_over"]:
                any_violation = True
        return {
            "step": int(step_idx),
            "passed": not any_violation,
            "per_slot": per_slot,
        }

    def summary(self) -> dict[str, Any]:
        max_disp = max(self._max_disp_mm.values(), default=0.0)
        max_tilt = max(self._max_tilt_deg.values(), default=0.0)
        return {
            "passed": bool(self._snapshot_taken and len(self._violated) == 0),
            "snapshot_taken": bool(self._snapshot_taken),
            "active_count": len(self._active_slots),
            "max_displacement_mm": round(float(max_disp), 4),
            "max_tilt_deg": round(float(max_tilt), 4),
            "displacement_threshold_mm": self.max_displacement_mm,
            "tilt_threshold_deg": self.max_tilt_deg,
            "displaced_count": len(self._displaced),
            "knocked_over_count": len(self._knocked_over),
            "violated_distractors": sorted(self._violated),
            "first_violation_step": self._first_violation_step,
            "per_distractor": {
                slot: {
                    "max_displacement_mm": round(float(self._max_disp_mm[slot]), 4),
                    "max_tilt_deg": round(float(self._max_tilt_deg[slot]), 4),
                    "displaced": slot in self._displaced,
                    "knocked_over": slot in self._knocked_over,
                }
                for slot in self._active_slots
            },
        }


# ---------------------------------------------------------------------------
# Lazy Isaac Lab / USD / PyTorch helpers (zero Kit imports at module import)
# ---------------------------------------------------------------------------


def _hex_prism_mesh_data(radius_m: float, height_m: float) -> tuple[list[tuple[float, float, float]], list[int], list[int]]:
    """Return vertices, face vertex counts, and triangle indices for a Z-axis hex prism."""
    hz = 0.5 * float(height_m)
    verts: list[tuple[float, float, float]] = []
    for z in (-hz, hz):
        for k in range(6):
            ang = k * (math.pi / 3.0)
            verts.append((float(radius_m) * math.cos(ang), float(radius_m) * math.sin(ang), z))
    # 6 bottom (0..5), 6 top (6..11) + center points (12 bottom, 13 top)
    verts.append((0.0, 0.0, -hz))
    verts.append((0.0, 0.0, hz))
    counts: list[int] = []
    indices: list[int] = []
    for k in range(6):
        kn = (k + 1) % 6
        # Bottom cap (outward normal -Z)
        counts.append(3)
        indices.extend((12, kn, k))
        # Top cap (outward normal +Z)
        counts.append(3)
        indices.extend((13, 6 + k, 6 + kn))
        # Side quad split into 2 triangles
        counts.append(3)
        indices.extend((k, kn, 6 + kn))
        counts.append(3)
        indices.extend((k, 6 + kn, 6 + k))
    return verts, counts, indices


def _spawn_hex_prism_usd(
    prim_path: str,
    cfg: Any,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Spawn a rigid convex-hull hexagonal prism USD prim for Isaac Lab ``RigidObjectCfg``."""
    del kwargs
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    from isaaclab.sim.utils import get_current_stage

    stage = get_current_stage()
    root_xform = UsdGeom.Xform.Define(stage, prim_path)
    prim = root_xform.GetPrim()

    t_xyz = (0.0, 0.0, 0.0) if translation is None else tuple(float(v) for v in translation)
    root_xform.AddTranslateOp().Set(Gf.Vec3d(*t_xyz))
    if orientation is not None:
        # Isaac Lab spawner passes WXYZ orientation tuple.
        w, x, y, z = (float(orientation[0]), float(orientation[1]), float(orientation[2]), float(orientation[3]))
        root_xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))

    mesh_prim = UsdGeom.Mesh.Define(stage, f"{prim_path}/hex_mesh")
    verts, counts, indices = _hex_prism_mesh_data(float(cfg.radius), float(cfg.height))
    mesh_prim.GetPointsAttr().Set([Gf.Vec3f(*v) for v in verts])
    mesh_prim.GetFaceVertexCountsAttr().Set(counts)
    mesh_prim.GetFaceVertexIndicesAttr().Set(indices)
    mesh_prim.GetSubdivisionSchemeAttr().Set("none")

    # Apply RigidBodyAPI + MassAPI on root prim, convexHull CollisionAPI on mesh prim.
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(float(cfg.mass_kg))
    UsdPhysics.CollisionAPI.Apply(mesh_prim.GetPrim())
    mesh_col_api = UsdPhysics.MeshCollisionAPI.Apply(mesh_prim.GetPrim())
    mesh_col_api.CreateApproximationAttr("convexHull")

    # Author dedicated PreviewSurface material for deterministic per-episode DR updates.
    mat_path = f"{prim_path}/Looks/PreviewSurface"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    r, g, b = (float(cfg.diffuse_color[0]), float(cfg.diffuse_color[1]), float(cfg.diffuse_color[2]))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(r, g, b))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh_prim.GetPrim()).Bind(mat)
    return prim


def attach_cluttered_room_to_env_cfg(
    env_cfg: Any,
    *,
    scene_profile: str = SCENE_PROFILE_CLUTTERED,
) -> dict[str, Any]:
    """Attach visual-only room enclosure, interior lights, and 5 distractor rigid bodies.

    Returns immediately without mutating ``env_cfg`` when ``scene_profile == "clean"``.
    Zero room colliders and zero extra ``ContactSensor`` entries are added.
    """
    prof = validate_scene_profile(scene_profile)
    if prof == SCENE_PROFILE_CLEAN:
        return {"scene_profile": SCENE_PROFILE_CLEAN, "enabled": False}

    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.sim.schemas import MassCfg, UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
    from isaaclab.sim.spawners import SpawnerCfg
    from isaaclab.utils import configclass
    from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

    @configclass
    class _HexPrismRigidCfg(SpawnerCfg):
        func = _spawn_hex_prism_usd
        radius: float = 0.021
        height: float = 0.046
        mass_kg: float = 0.075
        diffuse_color: tuple[float, float, float] = (0.52, 0.22, 0.78)

    env_cfg.scene.env_spacing = max(float(getattr(env_cfg.scene, "env_spacing", 2.0)), DEFAULT_ENV_SPACING_M)
    # Place default Kit GUI Perspective camera inside the ClutteredRoom enclosure
    # instead of ViewerCfg's default (7.5, 7.5, 7.5) outside the 6-wall box.
    viewer_cfg = getattr(env_cfg, "viewer", None)
    if viewer_cfg is not None:
        if hasattr(viewer_cfg, "eye"):
            viewer_cfg.eye = tuple(float(v) for v in CLUTTERED_GUI_PERSP_EYE_M)
        if hasattr(viewer_cfg, "lookat"):
            viewer_cfg.lookat = tuple(float(v) for v in CLUTTERED_GUI_PERSP_LOOKAT_M)

    # Visual-only room enclosure (zero rigid_props, zero collision_props).
    visual_panels = (
        ("room_floor", (0.0, 0.0, _ROOM_FLOOR_Z_M), (_ROOM_WALL_SPAN_M, _ROOM_WALL_SPAN_M, 0.02), (0.28, 0.26, 0.24)),
        ("room_ceiling", (0.0, 0.0, _ROOM_CEIL_Z_M), (_ROOM_WALL_SPAN_M, _ROOM_WALL_SPAN_M, 0.02), (0.88, 0.88, 0.90)),
        ("room_wall_north", (0.0, _ROOM_HALF_XY_M, _ROOM_WALL_CENTER_Z_M), (_ROOM_WALL_SPAN_M, _ROOM_WALL_THICK_M, _ROOM_WALL_HEIGHT_M), (0.76, 0.74, 0.70)),
        ("room_wall_south", (0.0, -_ROOM_HALF_XY_M, _ROOM_WALL_CENTER_Z_M), (_ROOM_WALL_SPAN_M, _ROOM_WALL_THICK_M, _ROOM_WALL_HEIGHT_M), (0.76, 0.74, 0.70)),
        ("room_wall_west", (-_ROOM_HALF_XY_M, 0.0, _ROOM_WALL_CENTER_Z_M), (_ROOM_WALL_THICK_M, _ROOM_WALL_SPAN_M, _ROOM_WALL_HEIGHT_M), (0.76, 0.74, 0.70)),
        ("room_wall_east", (_ROOM_HALF_XY_M, 0.0, _ROOM_WALL_CENTER_Z_M), (_ROOM_WALL_THICK_M, _ROOM_WALL_SPAN_M, _ROOM_WALL_HEIGHT_M), (0.76, 0.74, 0.70)),
        # Visual backdrop / wall accent bands for texture & depth cues.
        ("room_band_north", (0.0, _ROOM_HALF_XY_M - 0.03, 0.25), (3.10, 0.02, 0.42), (0.24, 0.36, 0.48)),
        ("room_band_west", (-_ROOM_HALF_XY_M + 0.03, 0.0, 0.25), (0.02, 3.10, 0.42), (0.24, 0.36, 0.48)),
        ("room_band_east", (_ROOM_HALF_XY_M - 0.03, 0.0, 0.25), (0.02, 3.10, 0.42), (0.24, 0.36, 0.48)),
        # Visual-only table legs under the 1.20 x 0.80 m tabletop.
        ("table_leg_fl", (-0.52, -0.32, -0.415), (0.055, 0.055, 0.73), (0.22, 0.22, 0.24)),
        ("table_leg_fr", (0.52, -0.32, -0.415), (0.055, 0.055, 0.73), (0.22, 0.22, 0.24)),
        ("table_leg_bl", (-0.52, 0.32, -0.415), (0.055, 0.055, 0.73), (0.22, 0.22, 0.24)),
        ("table_leg_br", (0.52, 0.32, -0.415), (0.055, 0.055, 0.73), (0.22, 0.22, 0.24)),
    )
    for name, pos, size, rgb in visual_panels:
        setattr(
            env_cfg.scene,
            name,
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/ClutteredRoom/{name}",
                spawn=sim.CuboidCfg(
                    size=size,
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=rgb, roughness=0.82),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
            ),
        )

    # Interior lights so opaque ceiling/walls never darken the workspace.
    setattr(
        env_cfg.scene,
        "room_ceiling_light",
        AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/ClutteredRoom/CeilingLight",
            spawn=sim.DiskLightCfg(
                intensity=3600.0,
                radius=1.0,
                color=(1.0, 0.98, 0.95),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 1.98)),
        ),
    )
    setattr(
        env_cfg.scene,
        "room_fill_light",
        AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/ClutteredRoom/FillLight",
            spawn=sim.SphereLightCfg(
                intensity=1800.0,
                radius=0.35,
                color=(0.94, 0.97, 1.0),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.75, 0.65, 1.45)),
        ),
    )

    # Kinematic parking pad far outside camera FOV for the 1 inactive distractor.
    setattr(
        env_cfg.scene,
        PARK_PAD_NAME,
        RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{PARK_PAD_NAME}",
            spawn=sim.CuboidCfg(
                size=PARK_PAD_SIZE_M,
                rigid_props=[
                    UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                    PhysxRigidBodyCfg(disable_gravity=True),
                ],
                collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.18, 0.18, 0.18)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=PARK_PAD_POS_M),
        ),
    )

    # 5 real-collider rigid-body distractors (4 placed on table annulus per episode).
    park_top_z = PARK_PAD_POS_M[2] + 0.5 * PARK_PAD_SIZE_M[2]
    for idx, spec in enumerate(DISTRACTOR_POOL):
        init_pos = (
            PARK_PAD_POS_M[0] + (idx - 2.0) * 0.08,
            PARK_PAD_POS_M[1],
            park_top_z + spec.rest_z_m,
        )
        if spec.shape == "cuboid":
            spawner = sim.CuboidCfg(
                size=spec.size_xyz_m,
                rigid_props=UsdPhysicsRigidBodyCfg(),
                mass_props=MassCfg(mass=spec.mass_kg),
                collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=spec.base_color_rgb, roughness=0.45),
            )
        elif spec.shape == "cylinder":
            assert spec.radius_m is not None and spec.height_m is not None
            spawner = sim.CylinderCfg(
                radius=spec.radius_m,
                height=spec.height_m,
                axis="Z",
                rigid_props=UsdPhysicsRigidBodyCfg(),
                mass_props=MassCfg(mass=spec.mass_kg),
                collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=spec.base_color_rgb, roughness=0.45),
            )
        elif spec.shape == "hex_prism":
            assert spec.radius_m is not None and spec.height_m is not None
            spawner = _HexPrismRigidCfg(
                radius=spec.radius_m,
                height=spec.height_m,
                mass_kg=spec.mass_kg,
                diffuse_color=spec.base_color_rgb,
            )
        else:
            raise ValueError(f"Unsupported distractor shape: {spec.shape!r}")

        setattr(
            env_cfg.scene,
            spec.slot_name,
            RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{spec.slot_name}",
                spawn=spawner,
                init_state=RigidObjectCfg.InitialStateCfg(pos=init_pos),
            ),
        )

    return {
        "scene_profile": SCENE_PROFILE_CLUTTERED,
        "enabled": True,
        "env_spacing_m": float(env_cfg.scene.env_spacing),
        "distractor_slots": [s.slot_name for s in DISTRACTOR_POOL],
        "room_panel_count": len(visual_panels),
    }


def _set_shader_color_roughness(
    stage: Any,
    root_prim_path: str,
    rgb: Sequence[float],
    roughness: float | None = None,
) -> int:
    """Author ``inputs:diffuseColor`` (and optional ``roughness``) in session layer."""
    from pxr import Gf, Sdf, Usd, UsdShade

    root = stage.GetPrimAtPath(root_prim_path)
    if not root or not root.IsValid():
        return 0
    color_val = Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    updated = 0
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        if root.IsInstance() and not root.IsInstanceProxy():
            root.SetInstanceable(False)
            root = stage.GetPrimAtPath(root_prim_path)
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsInstanceProxy():
                continue
            if prim.GetTypeName() != "Shader":
                continue
            shader = UsdShade.Shader(prim)
            for inp_name in ("diffuseColor", "diffuse_color_constant"):
                inp = shader.GetInput(inp_name)
                if inp and inp.GetAttr().IsValid():
                    inp.Set(color_val)
                    updated += 1
            if roughness is not None:
                r_inp = shader.GetInput("roughness")
                if r_inp and r_inp.GetAttr().IsValid():
                    r_inp.Set(float(roughness))
            # Also handle UsdPreviewSurface with no explicit diffuseColor input yet.
            sid = shader.GetIdAttr().Get()
            if sid == "UsdPreviewSurface" and updated == 0:
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color_val)
                if roughness is not None:
                    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
                updated += 1
    return updated


def _is_yellow_rgb_vec(val: Any) -> bool:
    try:
        r, g, b = float(val[0]), float(val[1]), float(val[2])
    except Exception:
        return False
    return r > 0.75 and g > 0.55 and b < 0.30


def apply_wrist_camera_housing_tint(
    stage: Any,
    env_prim_path: str,
    housing_rgb: Sequence[float] = CAMERA_HOUSING_WHITE_RGB,
    *,
    roughness: float = 0.45,
) -> dict[str, int]:
    """Tint 3D-printed wrist camera mount brackets in the USD session layer.

    Matches ScheduleGen's 352-demo training appearance exactly:
    1. Un-instances & updates ``CameraLooks/material_a_3d_printed`` and
       ``CameraLooks/material_a_d_printed`` shaders to ``housing_rgb``.
    2. Defines a dedicated ``UsdPreviewSurface`` material at
       ``{arm_root}/ClutteredCameraMountMat`` and binds it with
       ``UsdShade.Tokens.strongerThanDescendants`` on
       ``{arm_root}/gripper/visuals/camera_mount/mount`` (un-instancing ``mount``
       if needed) so RTX always renders the exact bracket tint.
    3. Sweeps any remaining ``CameraLooks/*`` children for residual yellow shaders
       while strictly skipping ``CameraLooks/{Lens,PCB,Silver,material_sts3215}``
       so optical lens, metallic hardware, PCB, and dark ``camera_cover`` /
       ``focus`` / ``socket`` remain untouched.
    """
    from pxr import Gf, Sdf, Usd, UsdShade

    rgb_vec = Gf.Vec3f(float(housing_rgb[0]), float(housing_rgb[1]), float(housing_rgb[2]))
    shaders_updated = 0
    mounts_bound = 0

    def _update_material_shaders(mat_prim: Any) -> int:
        nonlocal shaders_updated
        if not mat_prim or not mat_prim.IsValid():
            return 0
        mat_path = str(mat_prim.GetPath())
        if (mat_prim.IsInstanceable() or mat_prim.IsInstance()) and not mat_prim.IsInstanceProxy():
            mat_prim.SetInstanceable(False)
            mat_prim = stage.GetPrimAtPath(mat_path)
        local_count = 0
        for p in Usd.PrimRange(mat_prim, Usd.TraverseInstanceProxies()):
            if p.IsInstanceProxy() or p.GetTypeName() != "Shader":
                continue
            shader = UsdShade.Shader(p)
            for inp_name in ("diffuse_color_constant", "diffuseColor"):
                inp = shader.GetInput(inp_name)
                if inp and inp.GetAttr().IsValid():
                    inp.Set(rgb_vec)
                    local_count += 1
                    shaders_updated += 1
            r_inp = shader.GetInput("roughness")
            if r_inp and r_inp.GetAttr().IsValid():
                r_inp.Set(float(roughness))
            if local_count == 0 and shader.GetIdAttr().Get() == "UsdPreviewSurface":
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb_vec)
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
                local_count += 1
                shaders_updated += 1
        return local_count

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for arm_name in ("Left_Robot", "Right_Robot"):
            arm_root = f"{env_prim_path}/{arm_name}"
            arm_prim = stage.GetPrimAtPath(arm_root)
            if not arm_prim or not arm_prim.IsValid():
                continue

            # 1. Override 3D-printed bracket materials in CameraLooks (never material_sts3215).
            for rel_path in CAMERA_HOUSING_MATERIAL_PATHS:
                mat_prim = stage.GetPrimAtPath(f"{arm_root}/{rel_path}")
                if mat_prim and mat_prim.IsValid():
                    _update_material_shaders(mat_prim)

            # 2. Bind dedicated strongerThanDescendants PreviewSurface material on mount.
            mount_path = f"{arm_root}/{CAMERA_MOUNT_PRIM_REL_PATH}"
            mount_prim = stage.GetPrimAtPath(mount_path)
            if mount_prim and mount_prim.IsValid():
                mat_path = f"{arm_root}/{CAMERA_MOUNT_OVERRIDE_MAT_NAME}"
                mat = UsdShade.Material.Define(stage, mat_path)
                shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb_vec)
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
                mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                if (mount_prim.IsInstanceable() or mount_prim.IsInstance()) and not mount_prim.IsInstanceProxy():
                    mount_prim.SetInstanceable(False)
                    mount_prim = stage.GetPrimAtPath(mount_path)
                UsdShade.MaterialBindingAPI.Apply(mount_prim).Bind(
                    mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                )
                mounts_bound += 1

            # 3. Sweep remaining CameraLooks materials (skipping Lens/PCB/Silver/material_sts3215)
            #    for any residual yellow diffuse shader.
            cam_looks = stage.GetPrimAtPath(f"{arm_root}/CameraLooks")
            if cam_looks and cam_looks.IsValid():
                for child in cam_looks.GetChildren():
                    if str(child.GetName()).lower() in CAMERA_PRESERVED_MATERIAL_NAMES:
                        continue
                    has_yellow = False
                    for p in Usd.PrimRange(child, Usd.TraverseInstanceProxies()):
                        if p.GetTypeName() != "Shader":
                            continue
                        shader = UsdShade.Shader(p)
                        for inp_name in ("diffuse_color_constant", "diffuseColor"):
                            inp = shader.GetInput(inp_name)
                            if inp and inp.GetAttr().IsValid() and _is_yellow_rgb_vec(inp.Get()):
                                has_yellow = True
                                break
                        if has_yellow:
                            break
                    if has_yellow:
                        _update_material_shaders(child)

    return {"shaders_updated": shaders_updated, "mounts_bound": mounts_bound}


def _scope_local_room_light_link(stage: Any, light_prim_path: str, env_prim_path: str) -> bool:
    """Scope a local interior light's USD ``collection:lightLink`` to ``env_prim_path``.

    Note: In Isaac Sim 6.2 RTX, light linking is gated by
    ``/rtx-transient/sceneDb/lightLink/enabled`` (disabled by default); runtime
    isolation of per-env ``CeilingLight`` / ``FillLight`` comes from each env's
    sealed 6-wall opaque ``ClutteredRoom`` enclosure (``env_spacing >= 4.0 m``)
    plus ``IsaacRtxRenderer``'s inherited ``primvars:omni:scenePartition``.
    Authoring ``collection:lightLink`` keeps the USD stage strictly scoped if
    light linking is ever enabled.
    """
    from pxr import Sdf, Usd, UsdLux

    lprim = stage.GetPrimAtPath(light_prim_path)
    if not lprim or not lprim.IsValid():
        return False
    env_prim = stage.GetPrimAtPath(env_prim_path)
    if not env_prim or not env_prim.IsValid():
        return False
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        light_api = UsdLux.LightAPI(lprim)
        if not light_api:
            light_api = UsdLux.LightAPI.Apply(lprim)
        ll_coll = light_api.GetLightLinkCollectionAPI()
        ll_coll.CreateIncludeRootAttr().Set(False)
        ll_coll.CreateExpansionRuleAttr().Set(Usd.Tokens.expandPrims)
        inc_rel = ll_coll.CreateIncludesRel()
        inc_rel.SetTargets([Sdf.Path(env_prim_path)])
    return True


def apply_wave_dome_light_session(
    stage: Any,
    dome_params: Mapping[str, Any],
    *,
    dome_light_path: str = GLOBAL_DOME_LIGHT_PATH,
) -> dict[str, Any]:
    """Author the stage-global ``/World/Light`` DomeLight once per wave in session layer."""
    from pxr import Gf, Usd

    intensity = float(dome_params["dome_intensity"])
    rgb = dome_params["light_color_rgb"]
    col = Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    updated = False
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        lprim = stage.GetPrimAtPath(dome_light_path)
        if lprim and lprim.IsValid():
            int_attr = lprim.GetAttribute("inputs:intensity")
            if int_attr and int_attr.IsValid():
                int_attr.Set(intensity)
                updated = True
            col_attr = lprim.GetAttribute("inputs:color")
            if col_attr and col_attr.IsValid():
                col_attr.Set(col)
                updated = True
    return {
        "updated": updated,
        "dome_light_path": str(dome_light_path),
        "dome_intensity": intensity,
        "light_color_rgb": [float(rgb[0]), float(rgb[1]), float(rgb[2])],
        "resolved_mode": str(dome_params.get("resolved_mode", "explicit")),
        "seed": dome_params.get("seed"),
    }


def _apply_visual_dr_session(
    stage: Any,
    env_prim_path: str,
    dr_params: Mapping[str, Any],
    *,
    wrist_housing_tint: str | None = None,
    update_global_dome_light: bool = True,
) -> dict[str, Any]:
    """Apply per-episode lighting, table, room, distractor, and white/charcoal robot DR.

    Set ``update_global_dome_light=False`` in multi-env tiled waves so per-lane resets
    never overwrite stage-global ``/World/Light``; instead lock ``/World/Light`` once
    per wave via :func:`apply_wave_dome_light_session`.
    """
    from pxr import Gf, Usd

    room_root = f"{env_prim_path}/ClutteredRoom"
    _set_shader_color_roughness(
        stage,
        f"{env_prim_path}/Table",
        dr_params["table_color_rgb"],
        roughness=float(dr_params["table_roughness"]),
    )
    for wall_name in ("room_wall_north", "room_wall_south", "room_wall_west", "room_wall_east"):
        _set_shader_color_roughness(stage, f"{room_root}/{wall_name}", dr_params["wall_color_rgb"], roughness=0.88)
    _set_shader_color_roughness(stage, f"{room_root}/room_floor", dr_params["floor_color_rgb"], roughness=0.85)
    _set_shader_color_roughness(stage, f"{room_root}/room_ceiling", dr_params["ceiling_color_rgb"], roughness=0.90)
    for band_name in ("room_band_north", "room_band_west", "room_band_east"):
        _set_shader_color_roughness(stage, f"{room_root}/{band_name}", dr_params["accent_color_rgb"], roughness=0.75)

    # Per-env interior lights inside the opaque 6-wall room enclosure.
    light_rgb = dr_params["light_color_rgb"]
    light_col = Gf.Vec3f(float(light_rgb[0]), float(light_rgb[1]), float(light_rgb[2]))
    light_targets: list[tuple[str, float]] = [
        (f"{room_root}/CeilingLight", float(dr_params["ceiling_intensity"])),
        (f"{room_root}/FillLight", float(dr_params["fill_intensity"])),
    ]
    if update_global_dome_light:
        light_targets.append((GLOBAL_DOME_LIGHT_PATH, float(dr_params["dome_intensity"])))
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for lp, intensity in light_targets:
            lprim = stage.GetPrimAtPath(lp)
            if not lprim or not lprim.IsValid():
                continue
            int_attr = lprim.GetAttribute("inputs:intensity")
            if int_attr and int_attr.IsValid():
                int_attr.Set(intensity)
            col_attr = lprim.GetAttribute("inputs:color")
            if col_attr and col_attr.IsValid():
                col_attr.Set(light_col)
    for local_lp in (f"{room_root}/CeilingLight", f"{room_root}/FillLight"):
        _scope_local_room_light_link(stage, local_lp, env_prim_path)

    # Clean white 3D-printed arm links + dark matte charcoal servos + ScheduleGen-parity
    # white (default) or charcoal (ablation) 3D-printed wrist camera brackets.
    # Preserves CameraLooks/{Lens,Silver,PCB,material_sts3215} untouched.
    robot_tint = dr_params["robot_tint_rgb"]
    servo_rgb = dr_params.get("servo_color_rgb", ROBOT_SERVO_COLOR_RGB)
    if wrist_housing_tint is not None:
        resolved_tint = validate_wrist_housing_tint(wrist_housing_tint)
        cam_housing_rgb: Sequence[float] = resolve_camera_housing_color_rgb(
            robot_tint, wrist_housing_tint=resolved_tint
        )
    else:
        resolved_tint = validate_wrist_housing_tint(
            str(dr_params.get("wrist_housing_tint", DEFAULT_WRIST_HOUSING_TINT))
        )
        cam_housing_rgb = dr_params.get(
            "camera_housing_color_rgb",
            resolve_camera_housing_color_rgb(robot_tint, wrist_housing_tint=resolved_tint),
        )
    housing_roughness = 0.58 if resolved_tint == WRIST_HOUSING_TINT_CHARCOAL else 0.45

    for arm_name in ("Left_Robot", "Right_Robot"):
        arm_root = f"{env_prim_path}/{arm_name}"
        arm_prim = stage.GetPrimAtPath(arm_root)
        if not arm_prim or not arm_prim.IsValid():
            continue
        for rel_path in ROBOT_WHITE_MATERIAL_PATHS:
            _set_shader_color_roughness(stage, f"{arm_root}/{rel_path}", robot_tint, roughness=0.42)
        for rel_path in ROBOT_SERVO_MATERIAL_PATHS:
            _set_shader_color_roughness(stage, f"{arm_root}/{rel_path}", servo_rgb, roughness=0.55)

    housing_audit = apply_wrist_camera_housing_tint(
        stage,
        env_prim_path,
        cam_housing_rgb,
        roughness=housing_roughness,
    )
    return {
        "wrist_housing_tint": resolved_tint,
        "camera_housing_color_rgb": [float(v) for v in cam_housing_rgb],
        "update_global_dome_light": bool(update_global_dome_light),
        "housing_tint_audit": housing_audit,
    }


def apply_arm_mount_preview_in_session_layer(
    stage: Any,
    env_prim_path: str,
    preset: str = DEFAULT_ARM_MOUNT_PREVIEW_PRESET,
) -> dict[str, Any]:
    """Deprecated no-op wrapper (the visual-only ``elevated_shoulder_v1`` hack has been removed).

    Use real physics-backed layouts in ``bimanual_so101.core.visual_data.arm_layouts``
    (``humanoid_shoulder_v1``, ``tabletop_convergent_v1``, ``side_opposed_aloha_v1``).
    """
    del stage, env_prim_path
    spec = resolve_arm_mount_preview_preset(preset)
    return {
        "preset": spec["name"],
        "applied": False,
        "visual_only": True,
        "benchmark_physics_unchanged": True,
        "modified_prims": [],
        "riser_prims": [],
    }


def configure_cluttered_gui_perspective_camera(
    sim: Any,
    *,
    eye: Sequence[float] = CLUTTERED_GUI_PERSP_EYE_M,
    target: Sequence[float] = CLUTTERED_GUI_PERSP_LOOKAT_M,
) -> bool:
    """Place Kit's default Perspective camera inside the ``ClutteredRoom`` studio enclosure."""
    eye_t = tuple(float(v) for v in eye)
    tgt_t = tuple(float(v) for v in target)
    try:
        if hasattr(sim, "set_camera_view"):
            sim.set_camera_view(eye=eye_t, target=tgt_t)
            return True
    except Exception:
        pass
    try:
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(
            eye=np.asarray(eye_t, dtype=np.float64),
            target=np.asarray(tgt_t, dtype=np.float64),
            camera_prim_path="/OmniverseKit_Persp",
        )
        return True
    except Exception:
        return False


def apply_cluttered_episode_reset(
    base: Any,
    *,
    seed: int,
    cube_xy: Sequence[float],
    env_idx: int = 0,
    wrist_housing_tint: str = DEFAULT_WRIST_HOUSING_TINT,
    update_global_dome_light: bool = True,
    left_base_xy: Sequence[float] | None = None,
    right_base_xy: Sequence[float] | None = None,
    handover_xy: Sequence[float] | None = None,
    base_excl_radius_m: float | None = None,
    handover_excl_radius_m: float | None = None,
    arm_layout_preset: str | None = None,
) -> dict[str, Any]:
    """Place 4 active distractors (park 1) and apply per-episode visual DR."""
    import torch
    from isaaclab.sim.utils import get_current_stage

    tint_mode = validate_wrist_housing_tint(wrist_housing_tint)
    layout = sample_distractor_layout(
        seed,
        cube_xy,
        left_base_xy=left_base_xy,
        right_base_xy=right_base_xy,
        handover_xy=handover_xy,
        base_excl_radius_m=base_excl_radius_m,
        handover_excl_radius_m=handover_excl_radius_m,
        arm_layout_preset=arm_layout_preset,
    )
    dr_params = sample_visual_dr_params(seed, wrist_housing_tint=tint_mode)

    ids = torch.tensor([int(env_idx)], dtype=torch.int64, device=base.device)
    origin = base.scene.env_origins[int(env_idx)].to(dtype=torch.float32, device=base.device)
    zero_vel = torch.zeros((1, 6), dtype=torch.float32, device=base.device)

    stage = get_current_stage()
    env_prim_path = str(base.scene.env_prim_paths[int(env_idx)])

    for p in layout.placements:
        obj = base.scene[p.slot_name]
        pos_w = origin + torch.tensor(p.pos_local_xyz_m, dtype=torch.float32, device=base.device)
        quat_xyzw = torch.tensor(p.quat_xyzw, dtype=torch.float32, device=base.device)
        pose_w = torch.cat([pos_w, quat_xyzw], dim=0).unsqueeze(0)
        obj.write_root_pose_to_sim_index(root_pose=pose_w, env_ids=ids)
        obj.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)
        _set_shader_color_roughness(stage, f"{env_prim_path}/{p.slot_name}", p.color_rgb, roughness=0.45)

    base.scene.write_data_to_sim()
    base.sim.forward()
    session_audit = _apply_visual_dr_session(
        stage,
        env_prim_path,
        dr_params,
        wrist_housing_tint=tint_mode,
        update_global_dome_light=update_global_dome_light,
    )

    return {
        "layout": layout,
        "obstacles": get_cpu_distractor_obstacles(layout),
        "visual_dr": dr_params,
        "active_slots": [p.slot_name for p in layout.active_placements],
        "wrist_housing_tint": tint_mode,
        "update_global_dome_light": bool(update_global_dome_light),
        "session_audit": session_audit,
    }


__all__ = [
    "APPROACH_CORRIDOR_HALF_WIDTH_M",
    "ARM_MOUNT_PREVIEW_PRESETS",
    "ARM_MOUNT_PREVIEW_TABLETOP",
    "BASE_EXCL_RADIUS_M",
    "BASKET_EXCL_X_BOUNDS_M",
    "BASKET_EXCL_Y_BOUNDS_M",
    "CAMERA_HOUSING_CHARCOAL_RGB",
    "CAMERA_HOUSING_COLOR_RGB",
    "CAMERA_HOUSING_MATERIAL_PATHS",
    "CAMERA_HOUSING_WHITE_RGB",
    "CAMERA_MOUNT_OVERRIDE_MAT_NAME",
    "CAMERA_MOUNT_PRIM_REL_PATH",
    "CAMERA_PRESERVED_MATERIAL_NAMES",
    "CAMERA_SERVO_DARK_MATERIAL_PATHS",
    "CLUTTERED_GUI_PERSP_EYE_M",
    "CLUTTERED_GUI_PERSP_LOOKAT_M",
    "CLUTTERED_TASK_PROMPT",
    "DEFAULT_ARM_MOUNT_PREVIEW_PRESET",
    "DEFAULT_CAMERA_ARM_LAYOUT_PRESET",
    "DEFAULT_CAMERA_PRESETS_LIBRARY_JSON",
    "DEFAULT_CORNER_CAMERA_PRESET",
    "DEFAULT_DUAL_OVERVIEW_PRESETS",
    "DEFAULT_EGO_CAMERA_PRESET",
    "DEFAULT_ENV_SPACING_M",
    "DEFAULT_EXO_CAMERA_PRESET",
    "DEFAULT_MAX_CUBE_DIST_M",
    "DEFAULT_MAX_DISPLACEMENT_MM",
    "DEFAULT_MAX_TILT_DEG",
    "DEFAULT_MIN_CUBE_DIST_M",
    "DEFAULT_MIN_PAIR_DIST_M",
    "DEFAULT_MIN_RED_CONTRAST",
    "DEFAULT_OVERVIEW_CAMERA_PRESET",
    "DEFAULT_WRIST_HOUSING_TINT",
    "DISTRACTOR_POOL",
    "DOME_LIGHT_MODE_AUTO",
    "DOME_LIGHT_MODE_NEUTRAL",
    "DUAL_OVERVIEW_STREAM_NAMES",
    "DistractorLayout",
    "DistractorPlacement",
    "DistractorSafetyMonitor",
    "DistractorSpec",
    "GLOBAL_DOME_LIGHT_PATH",
    "HANDOVER_EXCL_RADIUS_M",
    "HANDOVER_EXCL_XY_M",
    "LAYOUT_CAMERA_OVERRIDES",
    "LOCKED_WAVE_DOME_COLOR_RGB",
    "LOCKED_WAVE_DOME_INTENSITY",
    "OVERVIEW_CAMERA_PRESETS",
    "OVERVIEW_CAMERA_PRESET_ANGLED",
    "OVERVIEW_CAMERA_PRESET_CORNER_LEFT",
    "OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2",
    "OVERVIEW_CAMERA_PRESET_CORNER_RIGHT",
    "OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2",
    "OVERVIEW_CAMERA_PRESET_EGO",
    "OVERVIEW_CAMERA_PRESET_EGO_V2",
    "OVERVIEW_CAMERA_PRESET_EGO_V3",
    "OVERVIEW_CAMERA_PRESET_EGO_V4",
    "OVERVIEW_CAMERA_PRESET_EGO_V4_RIGHT_CENTER",
    "OVERVIEW_CAMERA_PRESET_EXO",
    "OVERVIEW_CAMERA_PRESET_EXO_V2",
    "OVERVIEW_CAMERA_PRESET_EXO_V3",
    "OVERVIEW_CAMERA_PRESET_LEGACY",
    "PARK_PAD_NAME",
    "PARK_PAD_POS_M",
    "PARK_PAD_SIZE_M",
    "RED_CUBE_DIFFUSE_RGB",
    "ROBOT_SERVO_COLOR_RGB",
    "ROBOT_SERVO_MATERIAL_PATHS",
    "ROBOT_WHITE_MATERIAL_PATHS",
    "SCENE_PROFILE_CLEAN",
    "SCENE_PROFILE_CLUTTERED",
    "TABLE_SAFE_X_BOUNDS_M",
    "TABLE_SAFE_Y_BOUNDS_M",
    "VALID_ARM_MOUNT_PREVIEW_PRESETS",
    "VALID_CAMERA_ARM_LAYOUT_PRESETS",
    "VALID_OVERVIEW_CAMERA_PRESETS",
    "VALID_SCENE_PROFILES",
    "VALID_WAVE_DOME_MODES",
    "VALID_WRIST_HOUSING_TINTS",
    "WRIST_HOUSING_TINT_CHARCOAL",
    "WRIST_HOUSING_TINT_WHITE",
    "apply_arm_mount_preview_in_session_layer",
    "apply_cluttered_episode_reset",
    "apply_wave_dome_light_session",
    "apply_wrist_camera_housing_tint",
    "attach_cluttered_room_to_env_cfg",
    "build_overview_camera_metadata",
    "configure_cluttered_gui_perspective_camera",
    "get_cpu_distractor_obstacles",
    "load_camera_presets_library",
    "load_overview_camera_json",
    "parse_dual_overview_presets",
    "resolve_arm_mount_preview_preset",
    "resolve_camera_housing_color_rgb",
    "resolve_dual_overview_camera_configs",
    "resolve_layout_camera_preset",
    "resolve_overview_camera_config",
    "resolve_overview_camera_preset",
    "resolve_task_prompt",
    "resolve_wave_dome_light_params",
    "sample_distractor_layout",
    "sample_visual_dr_params",
    "validate_arm_mount_preview_preset",
    "validate_camera_arm_layout_preset",
    "validate_overview_camera_preset",
    "validate_scene_profile",
    "validate_wave_dome_mode",
    "validate_wrist_housing_tint",
]
