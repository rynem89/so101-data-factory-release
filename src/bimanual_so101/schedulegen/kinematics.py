"""Analytical calibrated-USD SO-101 3D kinematics, 5-DoF DLS IK, and v2_clearance geometry."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from bimanual_so101.schedulegen.arm_layouts import (
    DEFAULT_ARM_LAYOUT_PRESET,
    arm_layout_base_matrices_sg,
    validate_arm_layout_preset,
)
from bimanual_so101.schedulegen.contracts import (
    CAMERA_CUBE_MIN_CLEARANCE_M,
    CAMERA_HOUSING_HALF_EXTENTS_M,
    CUBE_HALF_EXTENT_M,
    CUBE_OFFSET_IN_TCP_Z_M,
    DistractorOBB,
    GRIPPER_OPEN_RAD,
    GRIPPER_TABLE_MIN_Z_M,
    INTER_ARM_SAFETY_MARGIN_M,
    LEFT_BASE_XYZ,
    LEFT_GRASP_CLOSED_RAD,
    RIGHT_BASE_XYZ,
    RIGHT_GRASP_TIGHT_RAD,
    SINGLE_ARM_SOFT_MAX_RAD,
    SINGLE_ARM_SOFT_MIN_RAD,
    T_GRIPPER_TO_CAM_V2,
    WRIST_CAMERA_TABLE_MIN_Z_M,
)


def _make_tf(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def _rotz(q: float) -> np.ndarray:
    c = float(np.cos(q))
    s = float(np.sin(q))
    return np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# USD base-to-ScheduleGen base alignment:
# T_sg_from_usd @ T_usd_base == trans(base_xyz_sg) @ _T_USD_BASE_ROT
_T_USD_BASE_ROT: np.ndarray = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -0.030081],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Exact so101_new_calib.usd (SO101Model) joint parent_frame matrices (axis = [0, 0, 1])
_J0_USD_PARENT: np.ndarray = np.array(
    [
        [-3.624628881155e-06, 9.999999999902e-01, -2.535181734720e-06, 2.079089917243e-02],
        [9.999999999934e-01, 3.624628881143e-06, -9.176704184057e-12, -2.307450026274e-02],
        [1.238875068511e-14, -2.535181734737e-06, -9.999999999968e-01, 9.488169848919e-02],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_J_ORIGINS: tuple[np.ndarray, ...] = (
    _T_USD_BASE_ROT @ _J0_USD_PARENT,
    np.array(
        [
            [-3.635883331299e-06, 9.999999999868e-01, 3.635883114583e-06, -3.039919957519e-02],
            [-5.959803317523e-08, -3.635883331299e-06, 9.999999999934e-01, -1.827779971063e-02],
            [9.999999999934e-01, 3.635883114583e-06, 5.961125282283e-08, -5.420000106096e-02],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
    np.array(
        [
            [-3.624628881149e-06, -9.999999999934e-01, -1.228182104212e-15, -1.125700026751e-01],
            [9.999999999934e-01, -3.624628881149e-06, 5.759235428635e-16, -2.800000086427e-02],
            [-5.759279945641e-16, -1.228180016695e-15, 1.000000000000e+00, 2.463309982865e-16],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
    np.array(
        [
            [-3.624628881149e-06, 9.999999999934e-01, -3.247410506683e-15, -1.349000036716e-01],
            [-9.999999999934e-01, -3.624628881149e-06, -2.862178339585e-15, 5.200000014156e-03],
            [-2.862190110224e-15, 3.247400132327e-15, 1.000000000000e+00, 1.652320008052e-16],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
    np.array(
        [
            [-9.999999999968e-01, 9.381752114207e-08, 2.535181403932e-06, 0.000000000000e+00],
            [2.535181743969e-06, 3.624628762209e-06, 9.999999999902e-01, -6.109999865294e-02],
            [9.380833204972e-08, 9.999999999934e-01, -3.624629000090e-06, 1.810000091791e-02],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
)

# Exact J5 moving-jaw joint origin in gripper frame
_J_JAW_ORIGIN: np.ndarray = np.array(
    [
        [1.0, -5.146113206072e-17, -1.386550005359e-14, 2.019999921322e-02],
        [-1.386550024002e-14, -3.624628881149e-06, -9.999999999934e-01, 1.879999972880e-02],
        [5.141087476843e-17, 9.999999999934e-01, -3.624628881149e-06, -2.339999936521e-02],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Exact calibrated USD TCP offset (+0.0141, 0.0, -0.0900) in gripper frame (+Z_tcp = -Z_gripper)
T_GRIPPER_TO_TCP: np.ndarray = _make_tf((0.014100000381469786, 0.0, -0.0900), (0.0, np.pi, 0.0))

# Support-function extreme vertices of USD gripper (meshes 14, 15) & jaw (mesh 16) within 0.45 mm
_SUPPORT_APPROX_PAD_M: float = 0.00045
_GRIPPER_SUPPORT_VERTS_M: np.ndarray = np.array(
    [
        [-0.010799, -0.000218, -0.104425],
        [0.011989, 0.000516, 0.001000],
        [-0.034961, -0.013873, -0.007464],
        [0.030048, 0.018800, -0.025137],
        [0.030048, -0.017600, -0.025136],
        [-0.033316, 0.015443, -0.007561],
        [0.011605, -0.027988, -0.005000],
        [0.021615, 0.023157, -0.006072],
        [0.029157, -0.015615, -0.006072],
        [-0.035136, 0.009796, -0.043305],
        [-0.013734, 0.023406, -0.030526],
        [-0.034784, -0.011096, -0.043593],
        [0.029571, 0.015688, -0.006732],
        [-0.015481, -0.022427, -0.034181],
        [-0.012055, 0.023728, -0.007047],
        [-0.012860, -0.020843, -0.001700],
        [-0.003077, 0.011599, 0.001000],
        [0.030400, -0.014300, -0.032800],
        [0.030400, 0.014500, -0.032800],
        [-0.014104, -0.005581, -0.096049],
        [-0.014104, 0.005145, -0.096049],
        [-0.033650, 0.015297, -0.037050],
        [-0.033395, -0.015881, -0.037050],
        [0.025710, -0.022154, -0.007479],
        [-0.008533, -0.004023, -0.101184],
        [-0.008513, 0.003580, -0.101180],
        [0.002834, -0.028000, -0.005000],
        [0.002881, 0.023953, -0.028458],
        [-0.032968, 0.012520, -0.005108],
        [-0.008094, -0.000218, -0.104016],
        [0.027039, 0.021039, -0.007479],
        [-0.013570, -0.000218, -0.102573],
        [0.003822, -0.011375, 0.001000],
        [-0.035174, 0.012389, -0.007641],
        [0.011580, -0.027988, -0.011000],
        [-0.033078, -0.013271, -0.005164],
        [-0.012055, 0.002592, -0.102595],
        [-0.012231, -0.002936, -0.102594],
        [-0.013416, -0.023530, -0.007252],
        [0.026148, 0.019159, -0.005181],
        [-0.033327, -0.015897, -0.007707],
        [0.025464, -0.020511, -0.005402],
        [0.006597, 0.010024, 0.001000],
        [0.028650, -0.018994, -0.007739],
        [0.026628, 0.018800, -0.031061],
        [0.021734, 0.023837, -0.008261],
        [-0.008748, 0.001815, -0.103640],
        [-0.012884, 0.022057, -0.005366],
        [0.027271, -0.017600, -0.030471],
        [-0.034931, -0.014107, -0.037050],
        [-0.008778, -0.002061, -0.103787],
        [-0.003077, -0.011599, 0.001000],
        [-0.017006, 0.004176, -0.092585],
        [-0.015614, -0.004066, -0.096270],
        [-0.034983, 0.013530, -0.037050],
        [-0.034122, 0.014018, -0.006249],
        [0.028236, 0.014721, -0.005281],
        [0.030400, -0.014300, -0.014000],
        [0.002834, -0.028000, -0.011000],
        [-0.033085, -0.015113, -0.005962],
        [-0.012363, 0.000705, -0.103800],
        [0.025333, 0.021617, -0.006072],
        [0.028190, 0.018729, -0.006279],
        [0.009590, -0.007213, 0.001000],
        [0.029954, -0.014000, -0.007479],
        [-0.014068, 0.002920, -0.100010],
        [-0.012363, -0.001140, -0.103800],
        [-0.015559, 0.022288, -0.034700],
        [0.027617, -0.019333, -0.006072],
        [0.025000, 0.022660, -0.008000],
        [-0.034507, -0.012875, -0.006096],
        [-0.034597, 0.014321, -0.007817],
    ],
    dtype=np.float64,
)

_JAW_SUPPORT_VERTS_M: np.ndarray = np.array(
    [
        [-0.009000, -0.007772, -0.005100],
        [-0.011331, -0.081804, 0.019906],
        [0.009852, 0.001715, 0.042900],
        [0.006716, 0.007409, -0.003500],
        [-0.009830, 0.001473, 0.042242],
        [0.003719, -0.059319, 0.014262],
        [-0.006566, 0.007543, -0.003500],
        [-0.000327, 0.009995, 0.039900],
        [0.008618, -0.006703, -0.005100],
        [0.003096, -0.059596, 0.024944],
        [-0.006199, -0.075424, 0.013937],
        [-0.011887, -0.075900, 0.014168],
        [-0.006660, -0.080587, 0.019319],
        [-0.009044, -0.007772, 0.042899],
        [0.009852, 0.001715, -0.005100],
        [0.000528, 0.009986, -0.003500],
        [-0.006316, -0.075374, 0.023909],
        [0.006059, 0.007955, 0.039900],
        [-0.009886, 0.001481, -0.004187],
        [-0.006566, 0.007543, 0.039900],
        [0.007765, -0.007607, 0.042900],
        [-0.011743, -0.075925, 0.023715],
        [-0.008730, -0.080927, 0.016564],
        [-0.001317, 0.006725, 0.042900],
        [-0.011835, -0.080838, 0.016670],
        [0.007997, -0.019419, 0.038975],
        [-0.001484, 0.006681, -0.005100],
        [-0.008115, -0.080358, 0.021631],
        [0.002541, -0.059521, 0.012256],
        [0.009550, -0.004773, 0.042900],
        [-0.008460, -0.081906, 0.018772],
        [-0.008939, 0.002657, -0.005046],
        [-0.012272, -0.080394, 0.020712],
        [-0.004593, -0.075815, 0.015412],
        [-0.009096, 0.002674, 0.042777],
        [-0.002850, 0.009585, -0.003500],
        [0.008009, -0.019316, -0.001203],
        [-0.004735, -0.075806, 0.022632],
        [-0.011512, -0.079784, 0.022151],
        [0.008375, 0.005464, 0.039900],
        [-0.009940, -0.007679, 0.042242],
        [0.009550, -0.004772, -0.005100],
        [-0.008714, 0.004905, -0.003500],
        [-0.009906, -0.007690, -0.004523],
        [-0.006912, -0.080297, 0.017072],
        [-0.008714, 0.004905, 0.039900],
        [0.003042, 0.009526, 0.039900],
        [0.003844, 0.009232, -0.003500],
        [-0.003658, 0.009307, 0.039900],
        [-0.012135, -0.081550, 0.018900],
        [0.008811, 0.004729, -0.003500],
        [-0.011422, -0.081832, 0.017997],
        [0.003778, -0.059065, 0.023538],
        [-0.011359, -0.078801, 0.015071],
    ],
    dtype=np.float64,
)

# Capsule radii along the 5 moving arm link segments [base->shoulder, shoulder->upper, upper->elbow, elbow->wrist, wrist->gripper]
LINK_RADII_M: np.ndarray = np.array([0.020, 0.018, 0.017, 0.016, 0.015], dtype=np.float64)
_PALM_CAPSULE_RADIUS_M: float = 0.0215
_FIXED_FINGER_RADIUS_M: float = 0.0056
_MOVING_JAW_RADIUS_M: float = 0.0060
CAM_HOUSING_RADIUS_M: float = 0.0175
CARRIED_CUBE_RADIUS_M: float = 0.021
_CAM_HALF_EXTENTS_ARR: np.ndarray = np.asarray(CAMERA_HOUSING_HALF_EXTENTS_M, dtype=np.float64)
_CUBE_HALF_EXTENTS_ARR: np.ndarray = np.array(
    [CUBE_HALF_EXTENT_M, CUBE_HALF_EXTENT_M, CUBE_HALF_EXTENT_M], dtype=np.float64
)


@dataclass(frozen=True)
class ArmFKResult:
    """Forward kinematics result for one 5-DoF SO-101 arm."""

    T_links: tuple[np.ndarray, ...]
    T_gripper: np.ndarray
    T_tcp: np.ndarray
    T_cam_v2: np.ndarray
    link_points: np.ndarray  # (7, 3)
    cube_center: np.ndarray  # (3,)


_ACTIVE_ARM_LAYOUT_PRESET: ContextVar[str] = ContextVar(
    "schedulegen_active_arm_layout_preset", default=DEFAULT_ARM_LAYOUT_PRESET
)


def get_active_arm_layout() -> str:
    """Return the active arm layout preset for ScheduleGen kinematics."""
    return _ACTIVE_ARM_LAYOUT_PRESET.get()


def set_active_arm_layout(preset: str | None = None) -> str:
    """Set the active arm layout preset for ScheduleGen kinematics (defaults to tabletop_parallel_v1)."""
    name = validate_arm_layout_preset(preset)
    _ACTIVE_ARM_LAYOUT_PRESET.set(name)
    return name


@contextmanager
def use_arm_layout(preset: str | None = None) -> Iterator[str]:
    """Context manager activating ``preset`` across ScheduleGen FK/IK/scheduling calls."""
    name = validate_arm_layout_preset(preset)
    token = _ACTIVE_ARM_LAYOUT_PRESET.set(name)
    try:
        yield name
    finally:
        _ACTIVE_ARM_LAYOUT_PRESET.reset(token)


def _resolve_layout_name(arm_layout_preset: str | None) -> str:
    if arm_layout_preset is None:
        return _ACTIVE_ARM_LAYOUT_PRESET.get()
    return validate_arm_layout_preset(arm_layout_preset)


def get_arm_base_tf(
    arm: Literal["left", "right"],
    arm_layout_preset: str | None = None,
) -> np.ndarray:
    """Return 4x4 SE(3) USD-base transform in ScheduleGen world coordinates (`T_sg_from_usd @ T_usd_base`)."""
    name = _resolve_layout_name(arm_layout_preset)
    t_left, t_right = arm_layout_base_matrices_sg(name)
    if arm == "left":
        return t_left
    if arm == "right":
        return t_right
    raise ValueError(f"Unknown arm: {arm!r}")


def get_arm_base_xyz(
    arm: Literal["left", "right"],
    arm_layout_preset: str | None = None,
) -> np.ndarray:
    """Return base translation in ScheduleGen world coordinates for the named arm."""
    name = _resolve_layout_name(arm_layout_preset)
    if name == DEFAULT_ARM_LAYOUT_PRESET:
        if arm == "left":
            return LEFT_BASE_XYZ
        if arm == "right":
            return RIGHT_BASE_XYZ
        raise ValueError(f"Unknown arm: {arm!r}")
    t_base = get_arm_base_tf(arm, name)
    return t_base[:3, 3].copy()


def forward_kinematics(
    q_arm: np.ndarray,
    arm: Literal["left", "right"] = "left",
    arm_layout_preset: str | None = None,
) -> ArmFKResult:
    """Compute full 3D link transforms, calibrated USD TCP, v2 wrist-camera frame, and link points."""
    q = np.asarray(q_arm, dtype=np.float64)
    if q.shape != (5,):
        raise ValueError(f"Expected q_arm shape (5,), got {q.shape}")

    layout_name = _resolve_layout_name(arm_layout_preset)
    if layout_name == DEFAULT_ARM_LAYOUT_PRESET:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = get_arm_base_xyz(arm, layout_name)
        links: list[np.ndarray] = [T.copy()]
        pts: list[np.ndarray] = [T[:3, 3].copy()]
        for i in range(5):
            T = T @ _J_ORIGINS[i] @ _rotz(float(q[i]))
            links.append(T.copy())
            pts.append(T[:3, 3].copy())
    else:
        T = get_arm_base_tf(arm, layout_name).copy()
        links = [T.copy()]
        pts = [T[:3, 3].copy()]
        T = T @ _J0_USD_PARENT @ _rotz(float(q[0]))
        links.append(T.copy())
        pts.append(T[:3, 3].copy())
        for i in range(1, 5):
            T = T @ _J_ORIGINS[i] @ _rotz(float(q[i]))
            links.append(T.copy())
            pts.append(T[:3, 3].copy())

    T_gripper = T
    T_tcp = T_gripper @ T_GRIPPER_TO_TCP
    T_cam_v2 = T_gripper @ T_GRIPPER_TO_CAM_V2
    pts.append(T_tcp[:3, 3].copy())
    cube_center = T_tcp[:3, 3] + T_tcp[:3, 2] * CUBE_OFFSET_IN_TCP_Z_M

    return ArmFKResult(
        T_links=tuple(links),
        T_gripper=T_gripper,
        T_tcp=T_tcp,
        T_cam_v2=T_cam_v2,
        link_points=np.asarray(pts, dtype=np.float64),
        cube_center=cube_center,
    )


def analytical_jacobian_tcp(
    q_arm: np.ndarray,
    arm: Literal["left", "right"] = "left",
    arm_layout_preset: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(T_tcp (4,4), J_tcp (6,5))` geometric Jacobian in world frame."""
    q = np.asarray(q_arm, dtype=np.float64)
    layout_name = _resolve_layout_name(arm_layout_preset)

    z_axes = np.empty((5, 3), dtype=np.float64)
    p_origins = np.empty((5, 3), dtype=np.float64)
    if layout_name == DEFAULT_ARM_LAYOUT_PRESET:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = get_arm_base_xyz(arm, layout_name)
        for i in range(5):
            T = T @ _J_ORIGINS[i]
            z_axes[i] = T[:3, 2]
            p_origins[i] = T[:3, 3]
            T = T @ _rotz(float(q[i]))
    else:
        T = get_arm_base_tf(arm, layout_name).copy()
        T = T @ _J0_USD_PARENT
        z_axes[0] = T[:3, 2]
        p_origins[0] = T[:3, 3]
        T = T @ _rotz(float(q[0]))
        for i in range(1, 5):
            T = T @ _J_ORIGINS[i]
            z_axes[i] = T[:3, 2]
            p_origins[i] = T[:3, 3]
            T = T @ _rotz(float(q[i]))

    T_tcp = T @ T_GRIPPER_TO_TCP
    p_tcp = T_tcp[:3, 3]

    J = np.empty((6, 5), dtype=np.float64)
    J[:3, :] = np.cross(z_axes, p_tcp - p_origins).T
    J[3:, :] = z_axes.T
    return T_tcp, J


def _segment_segment_distance(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> float:
    """Exact 3D Euclidean distance between two line segments [p1, p2] and [q1, q2]."""
    u = p2 - p1
    v = q2 - q1
    w = p1 - q1
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b

    sD = D
    tD = D
    if D < 1e-12:
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a

    sc = 0.0 if abs(sN) < 1e-12 else sN / sD
    tc = 0.0 if abs(tN) < 1e-12 else tN / tD
    diff = w + (sc * u) - (tc * v)
    return float(np.linalg.norm(diff))


def _point_segment_distance(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Exact 3D Euclidean distance from `pt` to segment [a, b]."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(pt - (a + t * ab)))


def point_to_obb_distance(
    point: np.ndarray,
    T_cube: np.ndarray,
    half_extents: tuple[float, float, float] = (CUBE_HALF_EXTENT_M, CUBE_HALF_EXTENT_M, CUBE_HALF_EXTENT_M),
) -> float:
    """Exact Euclidean distance from a 3D world point to an oriented bounding box."""
    rel = T_cube[:3, :3].T @ (point - T_cube[:3, 3])
    q = np.abs(rel) - np.asarray(half_extents, dtype=np.float64)
    return float(np.linalg.norm(np.maximum(q, 0.0)))


def _sat_obb_max_gap_m(
    pa: np.ndarray,
    Ra: np.ndarray,
    ha: np.ndarray,
    pb: np.ndarray,
    Rb: np.ndarray,
    hb: np.ndarray,
) -> float:
    """Return exact 3D SAT maximum separating gap (m) across all 15 OBB candidate axes."""
    delta = pb - pa
    axes: list[np.ndarray] = [Ra[:, 0], Ra[:, 1], Ra[:, 2], Rb[:, 0], Rb[:, 1], Rb[:, 2]]
    for i in range(3):
        ai = Ra[:, i]
        for j in range(3):
            cr = np.cross(ai, Rb[:, j])
            nrm = float(np.linalg.norm(cr))
            if nrm > 1e-9:
                axes.append(cr / nrm)

    L = np.asarray(axes, dtype=np.float64)  # (K, 3)
    proj_dist = np.abs(L @ delta)
    rad_a = np.abs(L @ Ra) @ ha
    rad_b = np.abs(L @ Rb) @ hb
    return float(np.max(proj_dist - (rad_a + rad_b)))


def obb_distance_m(
    T_a: np.ndarray,
    half_extents_a_m: np.ndarray | tuple[float, float, float],
    T_b: np.ndarray,
    half_extents_b_m: np.ndarray | tuple[float, float, float],
) -> float:
    """Exact signed clearance (m) between two 3D OBBs, matching CameraClearanceVerifier."""
    pa, Ra = T_a[:3, 3], T_a[:3, :3]
    pb, Rb = T_b[:3, 3], T_b[:3, :3]
    ha = np.asarray(half_extents_a_m, dtype=np.float64)
    hb = np.asarray(half_extents_b_m, dtype=np.float64)

    max_gap = _sat_obb_max_gap_m(pa, Ra, ha, pb, Rb, hb)
    if max_gap <= 0.0:
        return max_gap

    u = np.clip(Ra.T @ (pb - pa), -ha, ha)
    v = np.clip(Rb.T @ ((pa + Ra @ u) - pb), -hb, hb)
    for _ in range(28):
        x = pa + Ra @ u
        v = np.clip(Rb.T @ (x - pb), -hb, hb)
        y = pb + Rb @ v
        u_next = np.clip(Ra.T @ (y - pa), -ha, ha)
        if float(np.max(np.abs(u_next - u))) < 1e-11:
            u = u_next
            break
        u = u_next

    x = pa + Ra @ u
    y = pb + Rb @ v
    diff = x - y
    g_u = Ra.T @ diff
    g_v = -Rb.T @ diff
    pg_u = np.where(
        (u <= -ha + 1e-11) & (g_u >= 0.0),
        0.0,
        np.where((u >= ha - 1e-11) & (g_u <= 0.0), 0.0, g_u),
    )
    pg_v = np.where(
        (v <= -hb + 1e-11) & (g_v >= 0.0),
        0.0,
        np.where((v >= hb - 1e-11) & (g_v <= 0.0), 0.0, g_v),
    )

    if max(float(np.max(np.abs(pg_u))), float(np.max(np.abs(pg_v)))) > 1e-7:
        bounds = [(-float(ha[i]), float(ha[i])) for i in range(3)] + [
            (-float(hb[i]), float(hb[i])) for i in range(3)
        ]

        def _obj_and_grad(uv: np.ndarray) -> tuple[float, np.ndarray]:
            uu = uv[:3]
            vv = uv[3:]
            d = (pa + Ra @ uu) - (pb + Rb @ vv)
            val = 0.5 * float(d @ d)
            grad = np.empty(6, dtype=np.float64)
            grad[:3] = Ra.T @ d
            grad[3:] = -(Rb.T @ d)
            return val, grad

        res = minimize(
            _obj_and_grad,
            np.concatenate([u, v]),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 100},
        )
        u = np.clip(res.x[:3], -ha, ha)
        v = np.clip(res.x[3:], -hb, hb)
        diff = (pa + Ra @ u) - (pb + Rb @ v)

    return max(float(np.linalg.norm(diff)), max_gap)


def camera_to_cube_clearance(fk_arm: ArmFKResult, T_cube: np.ndarray) -> float:
    """Return exact 3D OBB-to-OBB surface clearance (m) from the v2 wrist camera to the 40 mm cube."""
    return obb_distance_m(fk_arm.T_cam_v2, _CAM_HALF_EXTENTS_ARR, T_cube, _CUBE_HALF_EXTENTS_ARR)


def jaw_table_clearance(fk_arm: ArmFKResult, gripper_q: float = LEFT_GRASP_CLOSED_RAD) -> float:
    """Return conservative minimum clearance (m) of the USD moving-jaw mesh above z=0 table."""
    T_jaw = fk_arm.T_gripper @ _J_JAW_ORIGIN @ _rotz(float(gripper_q))
    min_jaw_z = float(T_jaw[2, 3]) + float(np.min(_JAW_SUPPORT_VERTS_M @ T_jaw[2, :3])) - _SUPPORT_APPROX_PAD_M
    return min_jaw_z


def gripper_table_clearance(fk_arm: ArmFKResult, gripper_q: float | None = None) -> float:
    """Return conservative minimum clearance (m) above z=0 table across USD gripper, jaw, and wrist."""
    T_grip = fk_arm.T_gripper
    min_grip_z = (
        float(T_grip[2, 3])
        + float(np.min(_GRIPPER_SUPPORT_VERTS_M @ T_grip[2, :3]))
        - _SUPPORT_APPROX_PAD_M
    )
    clr = min(
        min_grip_z,
        float(fk_arm.T_tcp[2, 3]),
        float(fk_arm.link_points[4, 2] - 0.018),
    )
    if gripper_q is not None:
        clr = min(clr, jaw_table_clearance(fk_arm, gripper_q))
    return float(clr)


def camera_table_clearance(fk_arm: ArmFKResult) -> float:
    """Return exact minimum clearance (m) of the v2 wrist camera housing OBB above the z=0 table."""
    z_extent = float(np.sum(np.abs(fk_arm.T_cam_v2[2, :3]) * _CAM_HALF_EXTENTS_ARR))
    return float(fk_arm.T_cam_v2[2, 3] - z_extent)


def _arm_moving_capsules(
    fk_arm: ArmFKResult, gripper_q: float = 0.3854
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Return conservative 3D capsules `(p_a, p_b, radius)` for moving links + palm + fingers."""
    pts = fk_arm.link_points
    caps: list[tuple[np.ndarray, np.ndarray, float]] = [
        (pts[i], pts[i + 1], float(LINK_RADII_M[i])) for i in range(1, 5)
    ]
    Tg = fk_arm.T_gripper
    Rg, pg = Tg[:3, :3], Tg[:3, 3]
    Tj = Tg @ _J_JAW_ORIGIN @ _rotz(float(gripper_q))
    Rj, pj = Tj[:3, :3], Tj[:3, 3]

    caps.append((pg, Rg @ np.array([0.0, 0.0, -0.033]) + pg, _PALM_CAPSULE_RADIUS_M))
    caps.append(
        (
            Rg @ np.array([-0.0115, 0.0, -0.033]) + pg,
            Rg @ np.array([-0.0115, 0.0, -0.095]) + pg,
            _FIXED_FINGER_RADIUS_M,
        )
    )
    caps.append(
        (
            Rj @ np.array([-0.006, -0.008, 0.019]) + pj,
            Rj @ np.array([-0.0085, -0.075, 0.019]) + pj,
            _MOVING_JAW_RADIUS_M,
        )
    )
    return caps


def inter_arm_clearance(
    fk_left: ArmFKResult,
    fk_right: ArmFKResult,
    left_carrying: bool = False,
    right_carrying: bool = False,
    cograsp_mode: bool = False,
    left_gripper_q: float | None = None,
    right_gripper_q: float | None = None,
) -> float:
    """Minimum 3D surface clearance (m) between left and right moving links/fingers/cameras/cube."""
    g_left = float(
        left_gripper_q
        if left_gripper_q is not None
        else (LEFT_GRASP_CLOSED_RAD if left_carrying else GRIPPER_OPEN_RAD)
    )
    g_right = float(
        right_gripper_q
        if right_gripper_q is not None
        else (RIGHT_GRASP_TIGHT_RAD if right_carrying else GRIPPER_OPEN_RAD)
    )
    capsL = _arm_moving_capsules(fk_left, g_left)
    capsR = _arm_moving_capsules(fk_right, g_right)
    min_clr = obb_distance_m(
        fk_left.T_cam_v2, _CAM_HALF_EXTENTS_ARR, fk_right.T_cam_v2, _CAM_HALF_EXTENTS_ARR
    )

    for a1, b1, r1 in capsL:
        for a2, b2, r2 in capsR:
            clr = _segment_segment_distance(a1, b1, a2, b2) - (r1 + r2)
            if clr < min_clr:
                min_clr = clr

    # Wrist-camera sphere vs opposite moving capsules
    camL = fk_left.T_cam_v2[:3, 3]
    camR = fk_right.T_cam_v2[:3, 3]
    for a2, b2, r2 in capsR:
        d_cL = _point_segment_distance(camL, a2, b2) - (CAM_HOUSING_RADIUS_M + r2)
        if d_cL < min_clr:
            min_clr = d_cL
    for a1, b1, r1 in capsL:
        d_cR = _point_segment_distance(camR, a1, b1) - (CAM_HOUSING_RADIUS_M + r1)
        if d_cR < min_clr:
            min_clr = d_cR

    # Carried cube sphere against the non-grasping arm (outside cograsp_mode)
    if not cograsp_mode:
        if left_carrying:
            cL = fk_left.cube_center
            for a2, b2, r2 in capsR:
                d_link = _point_segment_distance(cL, a2, b2) - (CARRIED_CUBE_RADIUS_M + r2)
                if d_link < min_clr:
                    min_clr = d_link
            d_cam = float(np.linalg.norm(cL - camR)) - (CARRIED_CUBE_RADIUS_M + CAM_HOUSING_RADIUS_M)
            min_clr = min(min_clr, d_cam)
        if right_carrying:
            cR = fk_right.cube_center
            for a1, b1, r1 in capsL:
                d_link = _point_segment_distance(cR, a1, b1) - (CARRIED_CUBE_RADIUS_M + r1)
                if d_link < min_clr:
                    min_clr = d_link
            d_cam = float(np.linalg.norm(cR - camL)) - (CARRIED_CUBE_RADIUS_M + CAM_HOUSING_RADIUS_M)
            min_clr = min(min_clr, d_cam)

    return float(min_clr)


def solve_ik_5dof(
    T_target: np.ndarray,
    q_seed: np.ndarray,
    arm: Literal["left", "right"] = "left",
    min_tcp_z: float = 0.009,
    handover_cube_T: np.ndarray | None = None,
    min_cam_cube_clearance: float = 0.014,
    max_iters: int = 60,
    arm_layout_preset: str | None = None,
) -> np.ndarray:
    """5-DoF damped-least-squares IK with soft limit projection and v2_clearance guards."""
    layout_name = _resolve_layout_name(arm_layout_preset)
    T_tgt = np.array(T_target, dtype=np.float64, copy=True)
    if T_tgt[2, 3] < min_tcp_z:
        T_tgt[2, 3] = min_tcp_z

    q_ref = np.clip(np.asarray(q_seed, dtype=np.float64), SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)
    q = q_ref.copy()

    weights = np.array([100.0, 100.0, 100.0, 0.5, 0.5, 2.0], dtype=np.float64)
    lam2 = 0.045**2
    eye5 = np.eye(5, dtype=np.float64)

    for _ in range(max_iters):
        T_cur, J = analytical_jacobian_tcp(q, arm, arm_layout_preset=layout_name)
        e_pos = T_tgt[:3, 3] - T_cur[:3, 3]
        R_err = T_cur[:3, :3].T @ T_tgt[:3, :3]
        e_rot = T_cur[:3, :3] @ Rotation.from_matrix(R_err).as_rotvec()
        err = np.concatenate([e_pos, e_rot])

        if np.linalg.norm(e_pos) < 3e-5 and np.linalg.norm(e_rot) < 1.5e-3:
            break

        JW = J.T * weights
        dq = np.linalg.solve(JW @ J + lam2 * eye5, JW @ err + 1e-3 * (q_ref - q))
        dq = np.clip(dq, -0.20, 0.20)
        q = np.clip(q + dq, SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)

    # Guard 1: USD gripper + jaw table floor clearance (>= max(min_tcp_z, 8.7 mm)) & wrist camera (>= 16.0 mm)
    req_tbl = max(float(min_tcp_z), GRIPPER_TABLE_MIN_Z_M + 0.0002)
    eps = 1e-3
    for _ in range(30):
        fk = forward_kinematics(q, arm, arm_layout_preset=layout_name)
        g_clr = gripper_table_clearance(fk, LEFT_GRASP_CLOSED_RAD)
        c_clr = camera_table_clearance(fk)
        val_0 = min(g_clr - req_tbl, c_clr - 0.016)
        if val_0 >= 0.0:
            break
        grad_z = np.zeros(5, dtype=np.float64)
        for j in range(5):
            qp = q.copy()
            qp[j] = min(qp[j] + eps, SINGLE_ARM_SOFT_MAX_RAD[j])
            fkp = forward_kinematics(qp, arm, arm_layout_preset=layout_name)
            val_p = min(
                gripper_table_clearance(fkp, LEFT_GRASP_CLOSED_RAD) - req_tbl,
                camera_table_clearance(fkp) - 0.016,
            )
            grad_z[j] = (val_p - val_0) / eps
        norm_g = float(np.linalg.norm(grad_z))
        if norm_g < 1e-6:
            break
        step_mag = min(0.012, max(0.0005, 1.15 * (-val_0) / norm_g))
        q = np.clip(q + step_mag * (grad_z / norm_g), SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)

    # Guard 2: v2 wrist-camera-to-cube OBB clearance (>= 14.0 mm > 12.5 mm spec)
    if handover_cube_T is not None:
        for _ in range(25):
            fk = forward_kinematics(q, arm, arm_layout_preset=layout_name)
            clr = camera_to_cube_clearance(fk, handover_cube_T)
            if clr >= min_cam_cube_clearance:
                break
            grad_c = np.zeros(5, dtype=np.float64)
            for j in range(5):
                qp = q.copy()
                qp[j] = min(qp[j] + eps, SINGLE_ARM_SOFT_MAX_RAD[j])
                fkp = forward_kinematics(qp, arm, arm_layout_preset=layout_name)
                grad_c[j] = (camera_to_cube_clearance(fkp, handover_cube_T) - clr) / eps
            _, J = analytical_jacobian_tcp(q, arm, arm_layout_preset=layout_name)
            J_pos = J[:3, :]
            pinv_pos = np.linalg.pinv(J_pos, rcond=1e-4)
            null_proj = np.eye(5) - pinv_pos @ J_pos
            step_dir = null_proj @ grad_c
            if float(np.linalg.norm(step_dir)) < 1e-3:
                step_dir = grad_c
            norm_s = float(np.linalg.norm(step_dir))
            if norm_s < 1e-6:
                break
            q = np.clip(q + 0.02 * (step_dir / norm_s), SINGLE_ARM_SOFT_MIN_RAD, SINGLE_ARM_SOFT_MAX_RAD)

    return q


def carried_cube_to_distractors_clearance(
    fk_arm: ArmFKResult,
    distractors: Sequence[DistractorOBB],
) -> float:
    """Return conservative 3D clearance (m) between the carried 40 mm cube and all distractor OBBs."""
    if not distractors:
        return float("inf")
    T_cube = np.eye(4, dtype=np.float64)
    T_cube[:3, :3] = fk_arm.T_tcp[:3, :3]
    T_cube[:3, 3] = fk_arm.cube_center
    min_clr = float("inf")
    for obs in distractors:
        T_obs = obs.T_world_sg()
        h_obs = np.asarray(obs.half_extents_m, dtype=np.float64)
        d_obb = obb_distance_m(T_cube, _CUBE_HALF_EXTENTS_ARR, T_obs, h_obs)
        d_sph = point_to_obb_distance(fk_arm.cube_center, T_obs, obs.half_extents_m) - CARRIED_CUBE_RADIUS_M
        d = min(d_obb, d_sph)
        if d < min_clr:
            min_clr = d
    return float(min_clr)


def fixed_finger_cube_top_margin_m(
    fk_arm: ArmFKResult,
    cube_xy: tuple[float, float],
    cube_yaw: float,
) -> float:
    """Return signed XY clearance (m) of low fixed-finger vertices outside the 40 mm cube footprint.

    Positive means strictly outside the cube (`> 0` avoids landing on top of the cube
    during open-jaw vertical descent); negative means overlapping the cube top.
    """
    T_grip = fk_arm.T_gripper
    g_pts_w = (_GRIPPER_SUPPORT_VERTS_M @ T_grip[:3, :3].T) + T_grip[:3, 3]
    g_low = g_pts_w[g_pts_w[:, 2] < 0.045]
    if len(g_low) == 0:
        return float("inf")
    c_c = float(np.cos(-float(cube_yaw)))
    s_c = float(np.sin(-float(cube_yaw)))
    R_inv = np.array([[c_c, -s_c], [s_c, c_c]], dtype=np.float64)
    g_in_c = (g_low[:, :2] - np.array([float(cube_xy[0]), float(cube_xy[1])], dtype=np.float64)) @ R_inv.T
    dx = np.abs(g_in_c[:, 0]) - CUBE_HALF_EXTENT_M
    dy = np.abs(g_in_c[:, 1]) - CUBE_HALF_EXTENT_M
    return float(np.min(np.maximum(dx, dy)))


def arm_to_distractors_clearance(
    fk_arm: ArmFKResult,
    distractors: Sequence[DistractorOBB],
    gripper_q: float | None = None,
    carrying_cube: bool = False,
) -> float:
    """Return conservative minimum 3D surface clearance (m) from one arm to all distractor OBBs."""
    if not distractors:
        return float("inf")

    g_val = float(
        gripper_q
        if gripper_q is not None
        else (LEFT_GRASP_CLOSED_RAD if carrying_cube else GRIPPER_OPEN_RAD)
    )
    caps = _arm_moving_capsules(fk_arm, g_val)
    cam_pos = fk_arm.T_cam_v2[:3, 3]
    cam_bound = float(np.linalg.norm(_CAM_HALF_EXTENTS_ARR))
    min_clr = float("inf")

    for obs in distractors:
        T_obs = obs.T_world_sg()
        p_obs = T_obs[:3, 3]
        h_obs = np.asarray(obs.half_extents_m, dtype=np.float64)
        r_obs = float(np.linalg.norm(h_obs))

        # Wrist camera housing OBB vs distractor OBB
        if float(np.linalg.norm(cam_pos - p_obs)) - (cam_bound + r_obs) < min_clr:
            d_cam = obb_distance_m(fk_arm.T_cam_v2, _CAM_HALF_EXTENTS_ARR, T_obs, h_obs)
            if d_cam < min_clr:
                min_clr = d_cam

        # Moving arm, palm, fixed-finger, and moving-jaw capsules vs distractor OBB
        for a, b, rad in caps:
            mid = 0.5 * (a + b)
            seg_half = 0.5 * float(np.linalg.norm(b - a))
            if float(np.linalg.norm(mid - p_obs)) - (seg_half + rad + r_obs) >= min_clr:
                continue
            for alpha in (0.0, 0.33, 0.67, 1.0):
                pt = a + alpha * (b - a)
                d_pt = point_to_obb_distance(pt, T_obs, obs.half_extents_m) - rad
                if d_pt < min_clr:
                    min_clr = d_pt

        # Carried 40 mm cube sphere vs distractor OBB
        if carrying_cube:
            d_cube = point_to_obb_distance(fk_arm.cube_center, T_obs, obs.half_extents_m) - CARRIED_CUBE_RADIUS_M
            if d_cube < min_clr:
                min_clr = d_cube

    return float(min_clr)


def evaluate_trajectory_clearances(
    joint_targets_12d: np.ndarray,
    sync_events: dict[str, int],
    handover_cube_T: np.ndarray | None = None,
    table_cube_T: np.ndarray | None = None,
    distractors: Sequence[DistractorOBB] = (),
    arm_layout_preset: str | None = None,
) -> dict[str, float | int | bool]:
    """Audit full 12-DoF trajectory for inter-arm, camera-cube, distractor, and table clearances."""
    layout_name = _resolve_layout_name(arm_layout_preset)
    traj = np.asarray(joint_targets_12d, dtype=np.float64)
    T_len = len(traj)

    t_l_grasp = int(sync_events.get("left_grasp_locked", 0))
    t_ho_arr = int(sync_events.get("handover_arrival", 0))
    t_r_lock = int(sync_events.get("right_grasp_preload_locked", T_len))
    t_l_rel = int(sync_events.get("left_release_done", t_r_lock))
    t_l_clr = int(sync_events.get("left_retreat_clear", t_l_rel))
    t_r_end = int(sync_events.get("right_handover_hold_end", t_l_clr))
    t_r_bask = int(sync_events.get("right_basket_release", T_len))

    if handover_cube_T is None and 0 <= t_ho_arr < T_len:
        fk_ho = forward_kinematics(traj[t_ho_arr, :5], "left", arm_layout_preset=layout_name)
        handover_cube_T = np.eye(4, dtype=np.float64)
        handover_cube_T[:3, 3] = fk_ho.cube_center

    attach_L: np.ndarray | None = None
    if table_cube_T is not None and T_len > 0:
        idx_lg = int(np.clip(t_l_grasp, 0, T_len - 1))
        attach_L = (
            np.linalg.inv(forward_kinematics(traj[idx_lg, :5], "left", arm_layout_preset=layout_name).T_tcp)
            @ table_cube_T
        )
    elif handover_cube_T is not None and 0 <= t_ho_arr < T_len:
        attach_L = (
            np.linalg.inv(forward_kinematics(traj[t_ho_arr, :5], "left", arm_layout_preset=layout_name).T_tcp)
            @ handover_cube_T
        )

    attach_R: np.ndarray | None = None
    if handover_cube_T is not None and 0 <= t_r_lock < T_len:
        ho_ref_T = (
            forward_kinematics(traj[t_ho_arr, :5], "left", arm_layout_preset=layout_name).T_tcp @ attach_L
            if (attach_L is not None and 0 <= t_ho_arr < T_len)
            else handover_cube_T
        )
        attach_R = (
            np.linalg.inv(forward_kinematics(traj[t_r_lock, 6:11], "right", arm_layout_preset=layout_name).T_tcp)
            @ ho_ref_T
        )

    bin_cube_T: np.ndarray | None = None
    if attach_R is not None and 0 <= t_r_bask < T_len:
        bin_cube_T = (
            forward_kinematics(traj[t_r_bask, 6:11], "right", arm_layout_preset=layout_name).T_tcp @ attach_R
        ).copy()
        bin_cube_T[2, 3] = 0.030

    cam_cube_bound_radius_m = float(
        np.linalg.norm(_CAM_HALF_EXTENTS_ARR) + np.linalg.norm(_CUBE_HALF_EXTENTS_ARR)
    )

    min_inter_arm = float("inf")
    min_cam_cube = float("inf")
    min_grip_tbl = float("inf")
    min_cam_tbl = float("inf")
    min_distractor = float("inf")
    min_carried_cube_distractor = float("inf")
    conflict_violations = 0
    distractor_violations = 0

    for k in range(T_len):
        fkL = forward_kinematics(traj[k, :5], "left", arm_layout_preset=layout_name)
        fkR = forward_kinematics(traj[k, 6:11], "right", arm_layout_preset=layout_name)
        gL = float(traj[k, 5])
        gR = float(traj[k, 11])

        min_grip_tbl = min(
            min_grip_tbl,
            gripper_table_clearance(fkL, gL),
            gripper_table_clearance(fkR, gR),
        )
        min_cam_tbl = min(min_cam_tbl, camera_table_clearance(fkL), camera_table_clearance(fkR))

        cograsp = t_ho_arr <= k <= t_l_clr
        l_carry = t_l_grasp <= k < t_l_rel
        r_carry = t_r_lock <= k < t_r_bask

        if distractors:
            d_l_obs = arm_to_distractors_clearance(
                fkL, distractors, gripper_q=gL, carrying_cube=l_carry
            )
            d_r_obs = arm_to_distractors_clearance(
                fkR, distractors, gripper_q=gR, carrying_cube=r_carry
            )
            d_obs_k = min(d_l_obs, d_r_obs)
            min_distractor = min(min_distractor, d_obs_k)
            d_cube_obs_k = float("inf")
            if l_carry:
                d_cube_obs_k = min(d_cube_obs_k, carried_cube_to_distractors_clearance(fkL, distractors))
            if r_carry:
                d_cube_obs_k = min(d_cube_obs_k, carried_cube_to_distractors_clearance(fkR, distractors))
            if d_cube_obs_k < min_carried_cube_distractor:
                min_carried_cube_distractor = d_cube_obs_k
            if d_obs_k < 0.005 or (d_cube_obs_k < 0.012):
                distractor_violations += 1

        d_arms = inter_arm_clearance(
            fkL,
            fkR,
            left_carrying=l_carry,
            right_carrying=r_carry,
            cograsp_mode=cograsp,
            left_gripper_q=gL,
            right_gripper_q=gR,
        )
        min_inter_arm = min(min_inter_arm, d_arms)
        if d_arms < INTER_ARM_SAFETY_MARGIN_M:
            conflict_violations += 1

        cube_T_k: np.ndarray | None = None
        if k < t_l_grasp:
            cube_T_k = table_cube_T
        elif k < t_ho_arr:
            if attach_L is not None:
                cube_T_k = fkL.T_tcp @ attach_L
        elif k <= t_r_end:
            cube_T_k = handover_cube_T
        elif k < t_r_bask:
            if attach_R is not None:
                cube_T_k = fkR.T_tcp @ attach_R
        else:
            cube_T_k = bin_cube_T

        if cube_T_k is not None:
            cube_pos = cube_T_k[:3, 3]
            for fk_cam in (fkL, fkR):
                sphere_lb = float(np.linalg.norm(fk_cam.T_cam_v2[:3, 3] - cube_pos)) - cam_cube_bound_radius_m
                if sphere_lb < min_cam_cube:
                    min_cam_cube = min(min_cam_cube, camera_to_cube_clearance(fk_cam, cube_T_k))

    if min_cam_cube == float("inf"):
        min_cam_cube = 0.0
    if not distractors or min_distractor == float("inf"):
        min_distractor_mm = 999.0
    else:
        min_distractor_mm = round(min_distractor * 1000.0, 3)
    if not distractors or min_carried_cube_distractor == float("inf"):
        min_carried_cube_distractor_mm = 999.0
    else:
        min_carried_cube_distractor_mm = round(min_carried_cube_distractor * 1000.0, 3)

    ok = (
        conflict_violations == 0
        and distractor_violations == 0
        and min_cam_cube >= CAMERA_CUBE_MIN_CLEARANCE_M
        and min_grip_tbl >= GRIPPER_TABLE_MIN_Z_M
        and min_cam_tbl >= WRIST_CAMERA_TABLE_MIN_Z_M
    )

    return {
        "min_inter_arm_clearance_mm": round(min_inter_arm * 1000.0, 3),
        "min_camera_cube_clearance_mm": round(min_cam_cube * 1000.0, 3),
        "min_gripper_table_clearance_mm": round(min_grip_tbl * 1000.0, 3),
        "min_camera_table_clearance_mm": round(min_cam_tbl * 1000.0, 3),
        "min_distractor_clearance_mm": float(min_distractor_mm),
        "min_carried_cube_distractor_clearance_mm": float(min_carried_cube_distractor_mm),
        "conflict_violations": int(conflict_violations),
        "distractor_violations": int(distractor_violations),
        "all_clearances_passed": bool(ok),
    }
