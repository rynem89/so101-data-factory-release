"""SO-101 physical contracts, constants, and shared ScheduleGen data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

# Timing & Control Contract (from m6_camera_and_action_contract.json & so101_contract.json)
CONTROL_FPS: int = 20
DT_S: float = 1.0 / CONTROL_FPS
PHYSICS_HZ: int = 60

JOINT_ORDER: tuple[str, ...] = (
    "left_joint_0",
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_gripper_0",
    "right_joint_0",
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_gripper_0",
)

SINGLE_ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

SINGLE_ARM_LIMITS_RAD: np.ndarray = np.array(
    [
        [-1.919862, 1.919862],
        [-1.745329, 1.745329],
        [-1.689999, 1.689999],
        [-1.658063, 1.658063],
        [-2.743850, 2.841210],
    ],
    dtype=np.float64,
)

GRIPPER_LIMITS_RAD: np.ndarray = np.array([-0.174533, 1.745329], dtype=np.float64)

JOINT_LIMITS_12D_RAD: np.ndarray = np.vstack(
    [
        SINGLE_ARM_LIMITS_RAD,
        GRIPPER_LIMITS_RAD[None, :],
        SINGLE_ARM_LIMITS_RAD,
        GRIPPER_LIMITS_RAD[None, :],
    ]
)

SOFT_LIMIT_MARGIN_RAD: float = 0.02
SINGLE_ARM_SOFT_MIN_RAD: np.ndarray = SINGLE_ARM_LIMITS_RAD[:, 0] + SOFT_LIMIT_MARGIN_RAD
SINGLE_ARM_SOFT_MAX_RAD: np.ndarray = SINGLE_ARM_LIMITS_RAD[:, 1] - SOFT_LIMIT_MARGIN_RAD

ARM_STEP_DELTA_MAX_RAD: float = 0.035
GRIPPER_STEP_DELTA_MAX_RAD: float = 0.040
PER_STEP_DELTA_12D_RAD: np.ndarray = np.array(
    [ARM_STEP_DELTA_MAX_RAD] * 5
    + [GRIPPER_STEP_DELTA_MAX_RAD]
    + [ARM_STEP_DELTA_MAX_RAD] * 5
    + [GRIPPER_STEP_DELTA_MAX_RAD],
    dtype=np.float64,
)

NOMINAL_PINCH_PRELOAD_RAD: float = 0.005

# Canonical Gripper Positions (rad) anchored to m6_v2_camera_and_recovery_contract (closed_deg=20.0)
# and m6_v2 Ep 0 equilibrium so parallel-axis TGS reaction torque stays well below 0.035 rad step-box
GRIPPER_HOME_CLOSED_RAD: float = 0.0
GRIPPER_OPEN_RAD: float = 0.7854
LEFT_GRASP_CLOSED_RAD: float = 0.3480
RIGHT_PRELOAD_LOCK_RAD: float = 0.3770
RIGHT_GRASP_TIGHT_RAD: float = 0.3710
# Live OVPhysX p2c/p2d proved 0.3710 rad is tuned for mid-air lateral H1 handover
# (cube_handover_v1) and collapses on top-down tabletop pickups (mu_eff~0.70, 4x weaker
# jaw torque); both arms must command 0.3480 rad for top-down 40 mm tabletop pickups.
TABLETOP_CUBE_GRASP_CLOSED_RAD: float = LEFT_GRASP_CLOSED_RAD

# Dual SO-101 Table Layout (both bases mounted on z=0 table facing +X)
LEFT_BASE_XYZ: np.ndarray = np.array([0.0, 0.25, 0.0], dtype=np.float64)
RIGHT_BASE_XYZ: np.ndarray = np.array([0.0, -0.25, 0.0], dtype=np.float64)

# Cube Geometry (40 mm cube; calibrated USD TCP is 4.5 mm above table-cube center along -Z_tcp)
CUBE_SIDE_M: float = 0.040
CUBE_HALF_EXTENT_M: float = 0.020
CUBE_OFFSET_IN_TCP_Z_M: float = -0.0085

# v2_clearance Safety & Clearance Requirements (+0.5 mm planning margin over verifier gates)
GRIPPER_TABLE_MIN_Z_M: float = 0.0085
WRIST_CAMERA_TABLE_MIN_Z_M: float = 0.015
CAMERA_CUBE_MIN_CLEARANCE_M: float = 0.0125
INTER_ARM_SAFETY_MARGIN_M: float = 0.0105
DISTRACTOR_SAFETY_MARGIN_M: float = 0.010
DISTRACTOR_CARRIED_CUBE_MARGIN_M: float = 0.022
DEFAULT_LIFT_TARGET_Z_M: float = 0.115
DEFAULT_MAX_STEPS: int = 1200

SPAWN_MODES: tuple[str, ...] = ("box_jitter", "workspace_envelope")
SpawnMode = Literal["box_jitter", "workspace_envelope"]
DEFAULT_SPAWN_MODE: SpawnMode = "workspace_envelope"

DEMO_CATEGORIES: tuple[str, ...] = (
    "cat1_normal",
    "cat2_pickup_corr",
    "cat3_handover_corr",
    "cat4_dual_corr",
)
DemoCategory = Literal[
    "cat1_normal",
    "cat2_pickup_corr",
    "cat3_handover_corr",
    "cat4_dual_corr",
]
DEFAULT_DEMO_CATEGORY: DemoCategory = "cat1_normal"

RIGHT_PRESTAGE_MODES: tuple[str, ...] = (
    "after_left_pickup",
    "concurrent_from_start",
)
RightPrestageMode = Literal["after_left_pickup", "concurrent_from_start"]
DEFAULT_RIGHT_PRESTAGE_MODE: RightPrestageMode = "after_left_pickup"

SPATIAL_MIX_PRESETS: tuple[str, ...] = (
    "legacy_workspace_envelope",
    "balanced_cluttered_v2",
)
SpatialMixPreset = Literal["legacy_workspace_envelope", "balanced_cluttered_v2"]
DEFAULT_SPATIAL_MIX_PRESET: SpatialMixPreset = "legacy_workspace_envelope"

COLLECTION_PRESETS: tuple[str, ...] = (
    "custom",
    "unimodal_cluttered_v2",
    "canonical_4cat_v1",
)
CollectionPreset = Literal["custom", "unimodal_cluttered_v2", "canonical_4cat_v1"]
DEFAULT_COLLECTION_PRESET: CollectionPreset = "custom"

# Canonical Overview Camera Presets (bit-exact parity with bimanual_so101.core.visual_data.cluttered_room_dr
# and configs/camera_presets_library.json)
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
OverviewCameraPreset = Literal[
    "angled_bimanual_v1",
    "legacy_overhead_v1",
    "ego_human_torso_v1",
    "exo_front_top_v1",
    "corner_right_45_v1",
    "corner_left_45_v1",
    "ego_human_torso_v2",
    "exo_front_top_v2",
    "corner_right_45_v2",
    "corner_left_45_v2",
    "ego_human_torso_v3",
    "exo_front_top_v3",
    "ego_human_torso_v4",
    "ego_human_torso_v4_right_center",
]

OVERVIEW_CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "angled_bimanual_v1": {
        "name": "angled_bimanual_v1",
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
    "legacy_overhead_v1": {
        "name": "legacy_overhead_v1",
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
    "ego_human_torso_v1": {
        "name": "ego_human_torso_v1",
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
    "exo_front_top_v1": {
        "name": "exo_front_top_v1",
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
    "corner_right_45_v1": {
        "name": "corner_right_45_v1",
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
    "corner_left_45_v1": {
        "name": "corner_left_45_v1",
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
    "ego_human_torso_v2": {
        "name": "ego_human_torso_v2",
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
    "exo_front_top_v2": {
        "name": "exo_front_top_v2",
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
    "corner_right_45_v2": {
        "name": "corner_right_45_v2",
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
    "corner_left_45_v2": {
        "name": "corner_left_45_v2",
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
    "ego_human_torso_v3": {
        "name": "ego_human_torso_v3",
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
    "exo_front_top_v3": {
        "name": "exo_front_top_v3",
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
    "ego_human_torso_v4": {
        "name": "ego_human_torso_v4",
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
    "ego_human_torso_v4_right_center": {
        "name": "ego_human_torso_v4_right_center",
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

LAYOUT_CAMERA_OVERRIDES: dict[str, dict[str, dict[str, Any]]] = {
    "tabletop_parallel_v1": {},
    "tabletop_convergent_v1": {
        "ego_human_torso_v2": {
            "name": "ego_human_torso_v2",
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
        "exo_front_top_v2": {
            "name": "exo_front_top_v2",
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
        "ego_human_torso_v2": {
            "name": "ego_human_torso_v2",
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
        "exo_front_top_v2": {
            "name": "exo_front_top_v2",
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
        "corner_right_45_v2": {
            "name": "corner_right_45_v2",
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
        "corner_left_45_v2": {
            "name": "corner_left_45_v2",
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
        "ego_human_torso_v2": {
            "name": "ego_human_torso_v2",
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
        "exo_front_top_v2": {
            "name": "exo_front_top_v2",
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
        "corner_right_45_v2": {
            "name": "corner_right_45_v2",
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
        "corner_left_45_v2": {
            "name": "corner_left_45_v2",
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


def validate_overview_camera_preset(preset: str) -> str:
    """Validate overview camera preset name (fail-closed on unknown names)."""
    key = str(preset)
    if key not in OVERVIEW_CAMERA_PRESETS:
        raise ValueError(
            f"Unsupported overview_camera_preset {preset!r}; expected one of {VALID_OVERVIEW_CAMERA_PRESETS}"
        )
    return key


def resolve_overview_camera_preset(
    preset: str = DEFAULT_OVERVIEW_CAMERA_PRESET,
) -> dict[str, Any]:
    """Resolve and return a fresh copy of a canonical overview camera preset (fail-closed)."""
    key = validate_overview_camera_preset(preset)
    return _copy_camera_preset_dict(OVERVIEW_CAMERA_PRESETS[key])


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
    arm_layout_preset: str = DEFAULT_CAMERA_ARM_LAYOUT_PRESET,
) -> dict[str, dict[str, Any]]:
    """Resolve ``{'overview_ego': cfg_ego, 'overview_exo': cfg_exo}`` configs (pure CPU)."""
    ego_name, exo_name = parse_dual_overview_presets(raw)
    return {
        "overview_ego": resolve_layout_camera_preset(ego_name, arm_layout_preset=arm_layout_preset),
        "overview_exo": resolve_layout_camera_preset(exo_name, arm_layout_preset=arm_layout_preset),
    }

# Scene-independent initial left-arm clearance/gaze arc to unmask the red cube in overview at t=0..10
Q_LEFT_UNMASK_RAD: np.ndarray = np.array([-0.25, -0.25, 0.25, 0.25, 0.0], dtype=np.float64)
LEFT_UNMASK_GRIPPER_RAD: float = 0.35

# Canonical 5-phase subtask metadata for future GR00T-2 / WAM relabeling
CANONICAL_PHASE_NAMES: tuple[str, ...] = (
    "approach_grasp",
    "lift_to_handover",
    "dual_handover",
    "place_in_basket",
    "retreat_home_dwell",
)
PHASE_SUBTASK_PROMPTS: dict[str, str] = {
    "approach_grasp": "Approach and grasp the red cube with the left arm.",
    "lift_to_handover": "Lift the red cube with the left arm and present it at mid-air handover.",
    "dual_handover": "Transfer the red cube in mid-air from the left arm to the right arm.",
    "place_in_basket": "Carry the red cube with the right arm and place it in the basket.",
    "retreat_home_dwell": "Retreat both arms to home and hold steady.",
}


def compute_phase_boundaries(
    sync_events: Mapping[str, int],
    num_steps: int,
    *,
    fps: int = CONTROL_FPS,
) -> dict[str, Any]:
    """Compute monotonic clamped 5-phase subtask frame boundaries covering ``[0, num_steps)``."""
    n = max(0, int(num_steps))
    fps_i = max(1, int(fps))

    def _clamp(val: int, lo: int, hi: int) -> int:
        return max(lo, min(hi, int(val)))

    t0 = 0
    raw_t1 = sync_events.get("left_lift_start", int(sync_events.get("left_grasp_locked", 0)) + 1)
    t1 = _clamp(int(raw_t1), t0, n)
    t2 = _clamp(int(sync_events.get("handover_arrival", t1)), t1, n)
    t3 = _clamp(int(sync_events.get("right_handover_hold_end", t2)), t2, n)
    t4 = _clamp(int(sync_events.get("right_basket_release", t3)), t3, n)
    t5 = n

    bounds = (
        ("approach_grasp", t0, t1),
        ("lift_to_handover", t1, t2),
        ("dual_handover", t2, t3),
        ("place_in_basket", t3, t4),
        ("retreat_home_dwell", t4, t5),
    )
    phases: dict[str, dict[str, Any]] = {}
    for name, s, e in bounds:
        phases[name] = {
            "start_frame": int(s),
            "end_frame": int(e),
            "duration_frames": int(e - s),
            "start_s": round(float(s) / float(fps_i), 4),
            "end_s": round(float(e) / float(fps_i), 4),
            "subtask_prompt": PHASE_SUBTASK_PROMPTS[name],
        }
    return {
        "schema_version": "schedulegen_phase_boundaries_v1",
        "fps": fps_i,
        "num_frames": n,
        "phase_order": list(CANONICAL_PHASE_NAMES),
        "phases": phases,
    }

# Exact v2_clearance wrist-camera housing half-extents & transform (m6_v2_camera_and_recovery_contract.json)
CAMERA_HOUSING_HALF_EXTENTS_M: tuple[float, float, float] = (0.014, 0.014, 0.011)
T_GRIPPER_TO_CAM_V2: np.ndarray = np.array(
    [
        [0.9848077530122082, -3.4812427225322167e-16, 0.17364817766692964, -0.0018862803672875517],
        [0.09960050292505043, -0.8191520442889922, -0.564862521463623, 0.057264490464201505],
        [0.14224425972292376, 0.5735764363510455, -0.8067072841115993, -0.05253182757774217],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Exact Calibrated USD Nominal Object Anchors in ScheduleGen World Frame (T_sg_from_usd @ p_usd)
NOMINAL_CUBE_XY: tuple[float, float] = (0.2600, 0.3400)
NOMINAL_CUBE_YAW: float = 0.0
NOMINAL_HANDOVER_POS: tuple[float, float, float] = (0.0300, 0.0000, 0.1800)
NOMINAL_HANDOVER_YAW: float = 0.0
NOMINAL_BASKET_XY: tuple[float, float] = (0.2600, -0.3400)

DEFAULT_SEED_PARQUET: str = ""  # Optional; set SO101_SEED_PARQUET or pass --source-parquets


def make_se3_z(xyz: tuple[float, float, float] | np.ndarray, yaw_rad: float = 0.0) -> np.ndarray:
    """Create a 4x4 SE(3) matrix with translation `xyz` and rotation `yaw_rad` around Z."""
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


@dataclass(frozen=True)
class DistractorOBB:
    """Oriented bounding box specification for one physical tabletop distractor."""

    name: str
    shape: Literal["cuboid", "cylinder"]
    center_sg: tuple[float, float, float]
    yaw_sg: float
    half_extents_m: tuple[float, float, float]
    center_usd: tuple[float, float, float]
    yaw_usd: float
    color_rgb: tuple[float, float, float] = (0.2, 0.4, 0.8)

    def T_world_sg(self) -> np.ndarray:
        """Return 4x4 SE(3) pose of the distractor center in ScheduleGen world frame."""
        return make_se3_z(self.center_sg, self.yaw_sg)


@dataclass(frozen=True)
class SceneConfig:
    """Task workspace poses for a bimanual handover demonstration."""

    cube_xy: tuple[float, float] = NOMINAL_CUBE_XY
    cube_yaw: float = NOMINAL_CUBE_YAW
    handover_pos: tuple[float, float, float] = NOMINAL_HANDOVER_POS
    handover_yaw: float = NOMINAL_HANDOVER_YAW
    basket_xy: tuple[float, float] = NOMINAL_BASKET_XY
    distractors: tuple[DistractorOBB, ...] = ()
    lift_target_z_m: float | None = None
    template_style: str = "nominal"
    demo_category: DemoCategory = "cat1_normal"
    correction_seed: int = 0

    def T_world_cube(self) -> np.ndarray:
        """Return 4x4 world pose of the cube center resting on the z=0 table."""
        return make_se3_z((self.cube_xy[0], self.cube_xy[1], CUBE_HALF_EXTENT_M), self.cube_yaw)

    def T_world_handover_cube(self) -> np.ndarray:
        """Return 4x4 world pose of the cube center at mid-air handover."""
        return make_se3_z(self.handover_pos, self.handover_yaw)

    def T_world_basket(self) -> np.ndarray:
        """Return 4x4 world pose of the basket base on the z=0 table."""
        return make_se3_z((self.basket_xy[0], self.basket_xy[1], 0.0), 0.0)


@dataclass
class TypedSkillTemplate:
    """Object-relative contact skill template extracted from seed demonstrations."""

    name: str
    arm: Literal["left", "right"]
    anchor_type: Literal["cube", "handover_cube", "basket", "home"]
    T_anchor_to_tcp_seq: np.ndarray  # (K, 4, 4)
    seed_q_seq: np.ndarray  # (K, 5)
    gripper_seq: np.ndarray  # (K,)
    dwell_ticks_seq: np.ndarray  # (K,)
    carrying_cube_seq: np.ndarray  # (K,) bool
    handover_roles: tuple[str, ...]
    event_tags: tuple[str, ...]


@dataclass
class AdaptedSkill:
    """Adapted skill instantiated in joint space for a target SceneConfig."""

    name: str
    arm: Literal["left", "right"]
    q_waypoints: np.ndarray  # (K, 5)
    gripper_waypoints: np.ndarray  # (K,)
    dwell_ticks: np.ndarray  # (K,)
    carrying_cube: np.ndarray  # (K,) bool
    handover_roles: tuple[str, ...]
    event_tags: tuple[str, ...]


@dataclass
class WaypointNode:
    """Single discrete node along an arm's composite path for MILP scheduling."""

    q_arm: np.ndarray  # (5,)
    gripper: float
    skill_name: str
    min_dwell_ticks: float = 0.0
    max_wait_ticks: float | None = None
    carrying_cube: bool = False
    handover_role: str = "none"
    event_tag: str = ""


@dataclass
class ArmCompositePath:
    """Time-parameterizable waypoint sequence for one arm."""

    arm: Literal["left", "right"]
    nodes: list[WaypointNode]
    min_edge_ticks: np.ndarray  # (N-1,) float64
    event_indices: dict[str, int] = field(default_factory=dict)


@dataclass
class EpisodeMetrics:
    """Quantitative ScheduleGen quality, concurrency, and clearance metrics."""

    scheduled_ticks: int
    sequential_baseline_ticks: int
    makespan_reduction_pct: float
    concurrency_ratio_pct: float
    active_concurrency_ratio_pct: float
    min_inter_arm_clearance_mm: float
    min_camera_cube_clearance_mm: float
    min_gripper_table_clearance_mm: float
    min_camera_table_clearance_mm: float
    max_arm_step_delta_rad: float
    max_gripper_step_delta_rad: float
    milp_solve_time_ms: float
    milp_num_binary_vars: int
    milp_num_conflict_zones: int
    objective: str
    zero_conflict_violations: bool
    min_distractor_clearance_mm: float = 999.0
    min_carried_cube_distractor_clearance_mm: float = 999.0
    max_abs_left_wrist_roll_rad: float = 0.0
    demo_category: str = "cat1_normal"
    right_prestage_mode: str = "after_left_pickup"
    left_lift_start_step: int = 0
    right_motion_start_step: int = 0
    pickup_offset_xy_mm: float = 0.0
    pickup_retract_mm: float = 0.0
    handover_offset_lat_mm: float = 0.0
    handover_entry_z_mm: float = 0.0
    handover_backoff_mm: float = 0.0
    right_twist_deg: float = 0.0


@dataclass
class ScheduledDemonstration:
    """Complete scheduled dual-arm 20 Hz trajectory and verification bundle."""

    scene: SceneConfig
    objective: str
    joint_targets_12d: np.ndarray  # (T, 12)
    observation_state_12d: np.ndarray  # (T, 12)
    action_delta_norm_12d: np.ndarray  # (T, 12)
    timestamps_s: np.ndarray  # (T,)
    left_skill_trace: list[str]
    right_skill_trace: list[str]
    sync_events: dict[str, int]
    t_left_arr: np.ndarray
    t_left_dep: np.ndarray
    t_right_arr: np.ndarray
    t_right_dep: np.ndarray
    conflict_matrix: np.ndarray
    metrics: EpisodeMetrics
    phase_boundaries: dict[str, Any] = field(default_factory=dict)
