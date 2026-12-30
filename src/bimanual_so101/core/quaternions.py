"""Strict Lab 3.1 XYZW quaternion utilities and shared camera preset loader.

All runtime rotations in ``bimanual_so101`` follow Isaac Lab 3.1 / Newton's
``XYZW`` quaternion convention: ``QUAT_IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)``.
Explicit ``wxyz_to_xyzw`` / ``xyzw_to_wxyz`` helpers guard every boundary
against USD ``Gf.Quatd/Quatf`` and legacy v1 JSON specs stored in ``WXYZ``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

QUAT_IDENTITY_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
# 180 deg rotation about +X maps OpenGL camera frame (+X right, +Y up, -Z forward)
# to/from ROS optical camera frame (+X right, +Y down, +Z forward): diag(1, -1, -1).
ROS_TO_OPENGL_QUAT_XYZW: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


def _as_quat_array(q: Sequence[float] | np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape[-1:] != (4,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite quaternion ({label}) with trailing dim 4, got shape {arr.shape}")
    return arr


def _canonicalize_sign_xyzw(q: np.ndarray) -> np.ndarray:
    """Flip q -> -q so scalar w (or first significant component) is non-negative."""
    out = np.array(q, dtype=np.float64, copy=True)
    flat = out.reshape(-1, 4)
    for row in flat:
        if row[3] < -1e-12:
            row[:] = -row
        elif abs(row[3]) <= 1e-12:
            for c in row:
                if abs(c) > 1e-12:
                    if c < 0.0:
                        row[:] = -row
                    break
    return out


def normalize_quat_xyzw(q: Sequence[float] | np.ndarray, *, canonical: bool = False) -> np.ndarray:
    """Return unit-length quaternion(s) in ``XYZW`` order."""
    arr = _as_quat_array(q, "XYZW")
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("Cannot normalize near-zero quaternion")
    out = arr / norm
    if canonical:
        out = _canonicalize_sign_xyzw(out)
    return out


def wxyz_to_xyzw(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) from ``WXYZ`` (USD / legacy v1 JSON) to Lab 3.1 ``XYZW``."""
    arr = _as_quat_array(q, "WXYZ")
    norms = np.linalg.norm(arr, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-4, rtol=0.0):
        raise ValueError(f"Expected unit quaternion in WXYZ, got norm(s) {norms}")
    return np.ascontiguousarray(arr[..., [1, 2, 3, 0]], dtype=np.float64)


def xyzw_to_wxyz(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) from Lab 3.1 ``XYZW`` to ``WXYZ`` (USD / legacy v1 JSON)."""
    arr = _as_quat_array(q, "XYZW")
    norms = np.linalg.norm(arr, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-4, rtol=0.0):
        raise ValueError(f"Expected unit quaternion in XYZW, got norm(s) {norms}")
    return np.ascontiguousarray(arr[..., [3, 0, 1, 2]], dtype=np.float64)


def quat_conj_xyzw(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternion) in ``XYZW`` order."""
    arr = _as_quat_array(q, "XYZW")
    out = np.empty_like(arr, dtype=np.float64)
    out[..., :3] = -arr[..., :3]
    out[..., 3] = arr[..., 3]
    return out


def quat_mul_xyzw(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` in ``XYZW`` order (supports broadcasting)."""
    qa = _as_quat_array(a, "XYZW")
    qb = _as_quat_array(b, "XYZW")
    ax, ay, az, aw = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    bx, by, bz, bw = qb[..., 0], qb[..., 1], qb[..., 2], qb[..., 3]
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    ow = aw * bw - ax * bx - ay * by - az * bz
    return np.stack((ox, oy, oz, ow), axis=-1).astype(np.float64, copy=False)


def quat_rotate_xyzw(q: Sequence[float] | np.ndarray, v: Sequence[float] | np.ndarray) -> np.ndarray:
    """Rotate 3-vector(s) ``v`` by unit quaternion(s) ``q`` in ``XYZW`` order."""
    qn = normalize_quat_xyzw(q)
    vec = np.asarray(v, dtype=np.float64)
    if vec.shape[-1:] != (3,) or not np.isfinite(vec).all():
        raise ValueError(f"Expected finite 3-vector(s), got shape {vec.shape}")
    qv = qn[..., :3]
    qw = qn[..., 3:4]
    t = 2.0 * np.cross(qv, vec)
    return vec + qw * t + np.cross(qv, t)


def quat_xyzw_to_rotmat(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) in ``XYZW`` order to ``(..., 3, 3)`` rotation matrices."""
    qn = normalize_quat_xyzw(q)
    x, y, z, w = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    rot = np.empty(qn.shape[:-1] + (3, 3), dtype=np.float64)
    rot[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    rot[..., 0, 1] = 2.0 * (xy - wz)
    rot[..., 0, 2] = 2.0 * (xz + wy)
    rot[..., 1, 0] = 2.0 * (xy + wz)
    rot[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    rot[..., 1, 2] = 2.0 * (yz - wx)
    rot[..., 2, 0] = 2.0 * (xz - wy)
    rot[..., 2, 1] = 2.0 * (yz + wx)
    rot[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return rot


def _rotmat_single_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Shepperd's numerically stable SO(3) -> unit XYZW quaternion conversion."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + float(R[0, 0] - R[1, 1] - R[2, 2]))) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + float(R[1, 1] - R[0, 0] - R[2, 2]))) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + float(R[2, 2] - R[0, 0] - R[1, 1]))) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return normalize_quat_xyzw((x, y, z, w), canonical=True)


def rotmat_to_quat_xyzw(R: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Convert rotation matrix(es) ``(..., 3, 3)`` to canonical unit ``XYZW`` quaternion(s)."""
    arr = np.asarray(R, dtype=np.float64)
    if arr.shape[-2:] != (3, 3) or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite rotation matrix (..., 3, 3), got shape {arr.shape}")
    if arr.ndim == 2:
        return _rotmat_single_to_quat_xyzw(arr)
    flat = arr.reshape(-1, 3, 3)
    out = np.stack([_rotmat_single_to_quat_xyzw(mat) for mat in flat], axis=0)
    return out.reshape(arr.shape[:-2] + (4,))


def quat_angle_err_rad(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> np.ndarray:
    """Geodesic angular error in radians between unit ``XYZW`` quaternion(s) ``a`` and ``b``."""
    qa = normalize_quat_xyzw(a)
    qb = normalize_quat_xyzw(b)
    dot = np.clip(np.abs(np.sum(qa * qb, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def look_at_ros_quat_wxyz(
    eye: Sequence[float] | np.ndarray,
    target: Sequence[float] | np.ndarray,
    up: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Compute a ROS optical camera orientation in ``WXYZ`` looking from ``eye`` to ``target``.

    ROS optical frame axes: ``+X`` right, ``+Y`` down, ``+Z`` forward (toward ``target``).
    When ``target - eye`` is nearly collinear with ``up`` (e.g. straight overhead view),
    falls back deterministically to ``(0.0, 1.0, 0.0)`` so ``+X_cam`` aligns with ``+X_world``.
    """
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)
    if eye_v.shape != (3,) or tgt_v.shape != (3,) or up_v.shape != (3,):
        raise ValueError("eye, target, and up must be 3-vectors")
    forward = tgt_v - eye_v
    fwd_norm = float(np.linalg.norm(forward))
    if fwd_norm < 1e-12:
        raise ValueError("eye and target must be distinct")
    z_cam = forward / fwd_norm
    right = np.cross(z_cam, up_v)
    if float(np.linalg.norm(right)) < 1e-8:
        right = np.cross(z_cam, np.array((0.0, 1.0, 0.0), dtype=np.float64))
    x_cam = right / float(np.linalg.norm(right))
    y_cam = np.cross(z_cam, x_cam)
    y_cam = y_cam / float(np.linalg.norm(y_cam))
    rot = np.column_stack((x_cam, y_cam, z_cam))
    q_xyzw = rotmat_to_quat_xyzw(rot)
    return xyzw_to_wxyz(q_xyzw)


def ros_to_opengl_xyzw(q_ros_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert ROS optical camera rotation ``XYZW`` to OpenGL/USD camera rotation ``XYZW``."""
    q_ros = normalize_quat_xyzw(q_ros_xyzw)
    q_gl = quat_mul_xyzw(q_ros, np.asarray(ROS_TO_OPENGL_QUAT_XYZW, dtype=np.float64))
    return normalize_quat_xyzw(q_gl, canonical=True)


def _build_camera_entry(
    *,
    name: str,
    pos_m: Sequence[float],
    rot_ros_xyzw: Sequence[float] | np.ndarray,
    convention: str,
    focal_length_mm: float,
    horizontal_aperture_mm: float,
    vertical_aperture_mm: float,
    resolution_wh: Sequence[int],
    clipping_range_m: Sequence[float],
    target_m: Sequence[float] | None = None,
    parent: str | None = None,
    camera_relative_path: str | None = None,
    fps: int = 20,
    source_quat_wxyz: Sequence[float] | None = None,
) -> dict[str, Any]:
    q_ros_xyzw = normalize_quat_xyzw(rot_ros_xyzw)
    q_gl_xyzw = ros_to_opengl_xyzw(q_ros_xyzw)
    rotmat = quat_xyzw_to_rotmat(q_ros_xyzw)
    q_wxyz = xyzw_to_wxyz(q_ros_xyzw) if source_quat_wxyz is None else np.asarray(source_quat_wxyz, dtype=np.float64)
    if convention not in ("ros", "opengl"):
        raise ValueError(f"Unsupported camera convention {convention!r} for preset {name!r}")
    pos = tuple(float(v) for v in pos_m)
    if len(pos) != 3 or not all(math.isfinite(v) for v in pos):
        raise ValueError(f"Invalid pos_m for camera {name!r}: {pos_m!r}")
    res = (int(resolution_wh[0]), int(resolution_wh[1]))
    clip = (float(clipping_range_m[0]), float(clipping_range_m[1]))
    return {
        "name": str(name),
        "pos_m": pos,
        "target_m": None if target_m is None else tuple(float(v) for v in target_m),
        "parent": parent,
        "camera_relative_path": camera_relative_path,
        "convention": str(convention),
        "quat_ros_wxyz": tuple(float(v) for v in q_wxyz),
        "rot_xyzw": tuple(float(v) for v in q_ros_xyzw),
        "rot_opengl_xyzw": tuple(float(v) for v in q_gl_xyzw),
        "rotmat_3x3": rotmat,
        "focal_length_mm": float(focal_length_mm),
        "horizontal_aperture_mm": float(horizontal_aperture_mm),
        "vertical_aperture_mm": float(vertical_aperture_mm),
        "clipping_range_m": clip,
        "resolution_wh": res,
        "fps": int(fps),
    }


def _parse_presets_library(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_presets = data["presets"] if isinstance(data.get("presets"), dict) else data["camera_presets"]
    result: dict[str, dict[str, Any]] = {}
    for key, spec in raw_presets.items():
        conv = str(spec.get("convention", "ros"))
        if "quat_ros_wxyz" in spec:
            q_wxyz = np.asarray(spec["quat_ros_wxyz"], dtype=np.float64)
            q_ros_xyzw = wxyz_to_xyzw(q_wxyz)
        elif "quat_wxyz" in spec:
            q_wxyz = np.asarray(spec["quat_wxyz"], dtype=np.float64)
            q_ros_xyzw = wxyz_to_xyzw(q_wxyz)
        elif "gripper_to_camera_ros_4x4" in spec:
            mat = np.asarray(spec["gripper_to_camera_ros_4x4"], dtype=np.float64)
            q_ros_xyzw = rotmat_to_quat_xyzw(mat[:3, :3])
            q_wxyz = xyzw_to_wxyz(q_ros_xyzw)
        elif "rot_xyzw" in spec:
            q_ros_xyzw = normalize_quat_xyzw(spec["rot_xyzw"])
            q_wxyz = xyzw_to_wxyz(q_ros_xyzw)
        else:
            raise ValueError(f"Camera preset {key!r} missing quaternion or transform matrix")

        res = spec.get("resolution_wh", [480, 480])
        h_ap = float(spec.get("horizontal_aperture_mm", 20.955))
        v_ap = float(spec.get("vertical_aperture_mm", h_ap * float(res[1]) / float(res[0])))
        result[str(key)] = _build_camera_entry(
            name=str(key),
            pos_m=spec["pos_m"],
            rot_ros_xyzw=q_ros_xyzw,
            convention=conv,
            focal_length_mm=float(spec["focal_length_mm"]),
            horizontal_aperture_mm=h_ap,
            vertical_aperture_mm=v_ap,
            resolution_wh=res,
            clipping_range_m=spec.get("clipping_range_m", [0.01, 10.0]),
            target_m=spec.get("target_m"),
            parent=spec.get("parent"),
            camera_relative_path=spec.get("camera_relative_path"),
            fps=int(spec.get("fps", 20)),
            source_quat_wxyz=q_wxyz,
        )
    return result


def _parse_policy_cameras_reference(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    res = [int(v) for v in data["resolution_wh"]]
    focal = float(data["focal_length_mm"])
    h_ap = float(data["horizontal_aperture_mm"])
    v_ap = h_ap * float(res[1]) / float(res[0])
    clip = [float(v) for v in data.get("clipping_range_m", [0.01, 10.0])]
    fps = int(data.get("fps", 20))

    q_ov_wxyz = np.asarray(data["overview_quaternion_ros_wxyz"], dtype=np.float64)
    q_wr_wxyz = np.asarray(data["wrist_quaternion_ros_wxyz"], dtype=np.float64)
    return {
        "overview": _build_camera_entry(
            name="overview",
            pos_m=data["overview_eye_world_m"],
            rot_ros_xyzw=wxyz_to_xyzw(q_ov_wxyz),
            convention="ros",
            focal_length_mm=focal,
            horizontal_aperture_mm=h_ap,
            vertical_aperture_mm=v_ap,
            resolution_wh=res,
            clipping_range_m=clip,
            target_m=data.get("overview_target_world_m"),
            parent=None,
            camera_relative_path="overview",
            fps=fps,
            source_quat_wxyz=q_ov_wxyz,
        ),
        "wrist": _build_camera_entry(
            name="wrist",
            pos_m=data["wrist_position_parent_m"],
            rot_ros_xyzw=wxyz_to_xyzw(q_wr_wxyz),
            convention="ros",
            focal_length_mm=focal,
            horizontal_aperture_mm=h_ap,
            vertical_aperture_mm=v_ap,
            resolution_wh=res,
            clipping_range_m=clip,
            target_m=data.get("wrist_target_parent_m"),
            parent="gripper",
            camera_relative_path="gripper/wrist",
            fps=fps,
            source_quat_wxyz=q_wr_wxyz,
        ),
    }


def _parse_m6_v2_contract(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    ext = data["camera_extrinsics_v2"]
    width = int(ext.get("width", 480))
    height = int(ext.get("height", 480))
    focal = float(ext["wrist_focal_mm"])
    # Back-solve horizontal aperture from intrinsic matrix so fx matches legacy v1 exactly.
    intr = np.asarray(ext["wrist_intrinsic_3x3"], dtype=np.float64)
    fx = float(intr[0, 0])
    h_ap = float(width) * focal / fx
    v_ap = h_ap * float(height) / float(width)
    clip = [0.001, 10.0]

    result: dict[str, dict[str, Any]] = {}
    for side, mat_key, parent in (
        ("left", "left_effective_gripper_to_camera_ros", "Left_Robot/gripper"),
        ("right", "right_effective_gripper_to_camera_ros", "Right_Robot/gripper"),
    ):
        mat = np.asarray(ext[mat_key], dtype=np.float64)
        if mat.shape != (4, 4) or not np.isfinite(mat).all():
            raise ValueError(f"Expected finite 4x4 transform for {mat_key}, got shape {mat.shape}")
        q_ros_xyzw = rotmat_to_quat_xyzw(mat[:3, :3])
        key = f"{side}_wrist_wide_v2"
        result[key] = _build_camera_entry(
            name=key,
            pos_m=mat[:3, 3],
            rot_ros_xyzw=q_ros_xyzw,
            convention="ros",
            focal_length_mm=focal,
            horizontal_aperture_mm=h_ap,
            vertical_aperture_mm=v_ap,
            resolution_wh=(width, height),
            clipping_range_m=clip,
            target_m=None,
            parent=parent,
            camera_relative_path="gripper/wowrobo_2MP_camera/pinhole",
            fps=20,
        )
    return result


def _parse_single_camera_spec(key: str, spec: dict[str, Any]) -> dict[str, Any]:
    return _parse_presets_library({"presets": {key: spec}})[key]


def load_shared_camera_presets(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load camera presets from Lab 3.1 library JSON or legacy v1 reference/contract/locked JSONs.

    Supported schemas:
    1. ``configs/camera_presets_library.json`` (top-level ``"presets"`` dict).
    2. Locked camera/layout JSON using ``"camera_presets"`` and/or ``"overview_camera_preset"``.
    3. legacy v1 ``configs/policy_cameras.reference.json`` (``"overview_quaternion_ros_wxyz"``).
    4. legacy v1 ``configs/m6_v2_camera_and_recovery_contract.json`` (``"camera_extrinsics_v2"``).

    Every returned entry exposes ``rot_xyzw``, ``rot_opengl_xyzw``, ``rotmat_3x3``,
    ``pos_m``, ``convention``, ``focal_length_mm``, ``horizontal_aperture_mm``,
    and ``resolution_wh`` with round-trip rotation matrix error ``< 1e-7``.
    """
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {src}, got {type(data).__name__}")
    result: dict[str, dict[str, Any]] = {}
    if "presets" in data and isinstance(data["presets"], dict):
        result.update(_parse_presets_library(data))
    elif "camera_presets" in data and isinstance(data["camera_presets"], dict):
        result.update(_parse_presets_library(data))
    elif "overview_quaternion_ros_wxyz" in data and "wrist_quaternion_ros_wxyz" in data:
        result.update(_parse_policy_cameras_reference(data))
    elif "camera_extrinsics_v2" in data and isinstance(data["camera_extrinsics_v2"], dict):
        result.update(_parse_m6_v2_contract(data))

    overview_spec = data.get("overview_camera_preset")
    if isinstance(overview_spec, dict):
        ov_key = str(overview_spec.get("name", "overview"))
        result[ov_key] = _parse_single_camera_spec(ov_key, overview_spec)
    elif isinstance(overview_spec, str) and overview_spec in result and "overview" not in result:
        # Leave explicit preset names intact without polluting library keys unless absent.
        pass

    if not result:
        raise ValueError(f"Unrecognized camera preset schema in {src}")
    return result


def load_shared_scene_bundle(path: str | Path) -> dict[str, Any]:
    """Load camera presets plus optional ``overview_camera_preset`` and ``arm_layout`` metadata."""
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {src}, got {type(data).__name__}")
    cameras = load_shared_camera_presets(src)
    overview_raw = data.get("overview_camera_preset")
    if isinstance(overview_raw, dict):
        overview_name: str | None = str(overview_raw.get("name", "overview"))
    elif isinstance(overview_raw, str):
        overview_name = overview_raw
    else:
        overview_name = None
    return {
        "camera_presets": cameras,
        "overview_camera_preset": overview_name,
        "arm_layout": data.get("arm_layout"),
    }


__all__ = [
    "QUAT_IDENTITY_XYZW",
    "ROS_TO_OPENGL_QUAT_XYZW",
    "load_shared_camera_presets",
    "load_shared_scene_bundle",
    "look_at_ros_quat_wxyz",
    "normalize_quat_xyzw",
    "quat_angle_err_rad",
    "quat_conj_xyzw",
    "quat_mul_xyzw",
    "quat_rotate_xyzw",
    "quat_xyzw_to_rotmat",
    "ros_to_opengl_xyzw",
    "rotmat_to_quat_xyzw",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
]
