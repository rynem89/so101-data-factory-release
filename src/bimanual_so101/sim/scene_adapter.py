"""Multi-backend M16 scene config builder (Newton MJWarp / Steel / OVPhysX + OVRTX / OptiX).

Constructs a backend-neutral descriptor and Lab 3.1 ``CameraCfg`` wiring using the
exact ROS ``effective_gripper_to_camera_ros`` extrinsics from
``configs/camera_specs.json`` (matching ``configs/optical_geometry.py``
and ``configs/scene_cfg.py``) without touching the GPU or launching Kit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

import isaaclab.sim as sim
from isaaclab.renderers.rtx_renderer_cfg import RtxRenderMode
from isaaclab.sensors import CameraCfg

from .presets import (
    SUPPORTED_PHYSICS_BACKENDS,
    build_ovrtx_renderer_cfg,
    build_physics_cfg,
    build_renderer_cfg,
    configure_ovrtx_camera,
    describe_visualizer_policy,
)

from bimanual_so101.core.task_contract import (
    M16_CAMERA_KEYS,
    WIDE_BIMANUAL_V1_FOCAL_MM,
    WIDE_BIMANUAL_V1_PAN_RIGHT_DEG,
    WIDE_BIMANUAL_V1_PITCH_DEG,
    BimanualM16TaskContract,
    CameraRigContract,
    build_default_m16_contract,
)

from bimanual_so101.core.paths import CAMERA_SPECS_JSON_PATH as M16_CAMERA_SPECS_JSON
from bimanual_so101.core.paths import CLUTTER_GEOMETRY_JSON_PATH as CLUTTER_GEOMETRY_JSON


def _ros_pitch_matrix_4x4(pitch_deg: float) -> np.ndarray:
    theta = np.deg2rad(float(pitch_deg))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    return mat


def _ros_pan_right_matrix_4x4(pan_right_deg: float) -> np.ndarray:
    theta = np.deg2rad(float(pan_right_deg))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return mat


def _m16_wrist_ros_pose(
    side: str,
    advance_m: float = 0.0,
    *,
    wrist_optics_preset: str = "wide_bimanual_v2",
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float, float],
    dict[str, Any],
]:
    """Compute exact gripper-to-camera ROS pose matching ``camera_recorder.py``."""
    if side not in ("left", "right"):
        raise ValueError(f"Expected 'left' or 'right', got {side!r}")
    if not np.isfinite(advance_m) or not (0.0 <= float(advance_m) <= 0.025):
        raise ValueError(f"Wrist optical forward shift must be in [0, 0.025] m, got {advance_m}")
    specs = json.loads(M16_CAMERA_SPECS_JSON.read_text(encoding="utf-8"))
    spec = dict(specs[f"{side}_wrist"])
    if wrist_optics_preset == "wide_bimanual_v2":
        mat = np.array(spec["effective_gripper_to_camera_ros"], dtype=np.float64)
    elif wrist_optics_preset == "wide_bimanual_v1":
        # authored_gripper_to_camera_ros already includes v2_clearance mount_offset [0, 0.005, 0.006].
        base = np.array(spec["authored_gripper_to_camera_ros"], dtype=np.float64)
        mat = base @ _ros_pitch_matrix_4x4(WIDE_BIMANUAL_V1_PITCH_DEG) @ _ros_pan_right_matrix_4x4(
            WIDE_BIMANUAL_V1_PAN_RIGHT_DEG
        )
        spec["optics_preset"] = "wide_bimanual_v1"
        spec["focal_length_mm"] = float(WIDE_BIMANUAL_V1_FOCAL_MM)
        spec["wrist_pan_right_deg"] = float(WIDE_BIMANUAL_V1_PAN_RIGHT_DEG)
        spec["wrist_pitch_deg"] = float(WIDE_BIMANUAL_V1_PITCH_DEG)
        spec["effective_gripper_to_camera_ros"] = mat.tolist()
    else:
        raise ValueError(
            f"Unsupported wrist_optics_preset {wrist_optics_preset!r}; "
            "expected 'wide_bimanual_v2' or 'wide_bimanual_v1'"
        )
    # Shift strictly along ROS camera +Z optical forward axis (0.0 m in production).
    mat[:3, 3] += float(advance_m) * mat[:3, 2]
    pos = tuple(float(v) for v in mat[:3, 3])
    rot_xyzw = tuple(float(v) for v in Rotation.from_matrix(mat[:3, :3]).as_quat())
    return pos, rot_xyzw, spec

CAMERA_SENSOR_VS_VISUALIZER_CONTRACT: dict[str, Any] = {
    "policy_image_source": "Camera/TiledCamera sensor render product (not visualizer window)",
    "visualizer_role": "Interactive human inspection only (--viz newton or --viz viser)",
    "deprecated_visualizers": ["kit", "rerun"],
    "production_wrist_optical_shift_m": 0.0,
    "diagnostic_wrist_optical_shift_m": 0.018,
    "diagnostic_shift_rule": "Strictly opt-in via diagnostic_only=True; never mixed into datasets or evals.",
}


def _resolve_renderer_for_variant(
    renderer_variant: str,
    *,
    enable_shadows: bool = True,
    async_rendering: bool = False,
) -> tuple[Any, str | None, str]:
    if renderer_variant == "ovrtx_pathtraced":
        return (
            build_ovrtx_renderer_cfg(enable_shadows=enable_shadows, async_rendering=async_rendering),
            RtxRenderMode.REAL_TIME_PATH_TRACING.value,
            "FULL_MDL",
        )
    if renderer_variant in ("ovrtx_minimal", "ovrtx_minimal_full_mdl"):
        return (
            build_ovrtx_renderer_cfg(enable_shadows=enable_shadows, async_rendering=async_rendering),
            RtxRenderMode.MINIMAL.value,
            "FULL_MDL",
        )
    if renderer_variant == "ovrtx_minimal_diffuse_mdl":
        return (
            build_ovrtx_renderer_cfg(enable_shadows=enable_shadows, async_rendering=async_rendering),
            RtxRenderMode.MINIMAL.value,
            "DIFFUSE_MDL",
        )
    if renderer_variant == "newton_optix":
        return build_renderer_cfg(enable_shadows=enable_shadows).newton_optix, None, "FULL_MDL"
    if renderer_variant == "newton_warp":
        return build_renderer_cfg(enable_shadows=enable_shadows).newton_warp, None, "FULL_MDL"
    if renderer_variant == "none":
        return None, None, "FULL_MDL"
    raise ValueError(
        f"Unsupported renderer_variant {renderer_variant!r}; "
        "expected one of ('ovrtx_pathtraced', 'ovrtx_minimal', 'ovrtx_minimal_full_mdl', "
        "'ovrtx_minimal_diffuse_mdl', 'newton_optix', 'newton_warp', 'none')"
    )


def build_m16_camera_cfgs(
    rig: CameraRigContract,
    *,
    renderer_variant: str = "ovrtx_pathtraced",
    enable_shadows: bool = True,
    async_rendering: bool = False,
) -> dict[str, CameraCfg]:
    """Build exact 3-camera ``CameraCfg`` dictionary (``overview``, ``left_wrist``, ``right_wrist``)."""
    rig.validate()
    renderer_cfg, rtx_mode, minimal_shading = _resolve_renderer_for_variant(
        renderer_variant,
        enable_shadows=enable_shadows,
        async_rendering=async_rendering,
    )
    if renderer_cfg is None:
        return {}

    overview_cfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/overview",
        offset=CameraCfg.OffsetCfg(
            pos=rig.overview.pos_m,
            rot=rig.overview.rot_xyzw,
            convention=rig.overview.convention,
        ),
        spawn=sim.PinholeCameraCfg(
            focal_length=rig.overview.focal_length_mm,
            horizontal_aperture=rig.overview.horizontal_aperture_mm,
            vertical_aperture=rig.overview.vertical_aperture_mm,
            clipping_range=rig.overview.clipping_range_m,
        ),
        width=rig.overview.resolution_wh[0],
        height=rig.overview.resolution_wh[1],
        data_types=["rgb"],
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=renderer_cfg,
    )
    l_pos, l_rot, l_spec = _m16_wrist_ros_pose(
        "left", rig.left_wrist.wrist_optical_shift_m, wrist_optics_preset=rig.wrist_optics_preset
    )
    r_pos, r_rot, r_spec = _m16_wrist_ros_pose(
        "right", rig.right_wrist.wrist_optical_shift_m, wrist_optics_preset=rig.wrist_optics_preset
    )

    left_wrist_cfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Left_Robot/gripper/m16_optical",
        offset=CameraCfg.OffsetCfg(
            pos=l_pos,
            rot=l_rot,
            convention="ros",
        ),
        spawn=sim.PinholeCameraCfg(
            focal_length=float(l_spec["focal_length_mm"]),
            horizontal_aperture=float(l_spec["horizontal_aperture_mm"]),
            vertical_aperture=float(l_spec["vertical_aperture_mm"]),
            clipping_range=(0.001, 10.0),
        ),
        width=rig.left_wrist.resolution_wh[0],
        height=rig.left_wrist.resolution_wh[1],
        data_types=["rgb"],
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=renderer_cfg,
    )
    right_wrist_cfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Right_Robot/gripper/m16_optical",
        offset=CameraCfg.OffsetCfg(
            pos=r_pos,
            rot=r_rot,
            convention="ros",
        ),
        spawn=sim.PinholeCameraCfg(
            focal_length=float(r_spec["focal_length_mm"]),
            horizontal_aperture=float(r_spec["horizontal_aperture_mm"]),
            vertical_aperture=float(r_spec["vertical_aperture_mm"]),
            clipping_range=(0.001, 10.0),
        ),
        width=rig.right_wrist.resolution_wh[0],
        height=rig.right_wrist.resolution_wh[1],
        data_types=["rgb"],
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=renderer_cfg,
    )

    cams = {
        "overview": overview_cfg,
        "left_wrist": left_wrist_cfg,
        "right_wrist": right_wrist_cfg,
    }
    if rtx_mode is not None:
        for cam in cams.values():
            configure_ovrtx_camera(
                cam,
                mode=rtx_mode,
                minimal_shading=minimal_shading,
                async_rendering=async_rendering,
                enable_shadows=enable_shadows,
            )
    return cams


def load_clutter_geometry_summary() -> dict[str, Any]:
    """Load CPU-only room/panel/5-slot distractor inventory from ``configs/clutter_geometry.json``."""
    if not CLUTTER_GEOMETRY_JSON.is_file():
        return {"exists": False, "panels": 0, "distractors": 0}
    data = json.loads(CLUTTER_GEOMETRY_JSON.read_text(encoding="utf-8"))
    return {
        "exists": True,
        "path": str(CLUTTER_GEOMETRY_JSON),
        "panel_count": len(data.get("panels", [])),
        "distractor_slots": [d["slot_name"] for d in data.get("distractors", [])],
        "dome_light_intensity": data.get("dome_light_intensity"),
    }


def build_m16_migration_scene_cfg(
    *,
    contract: BimanualM16TaskContract | None = None,
    physics_backend: str = "newton_mjwarp",
    renderer_variant: str = "ovrtx_pathtraced",
    num_envs: int = 1,
    enable_shadows: bool = True,
    async_rendering: bool = False,
) -> dict[str, Any]:
    """Return a validated, backend-neutral M16 migration scene specification (CPU-safe)."""
    if physics_backend not in SUPPORTED_PHYSICS_BACKENDS:
        raise ValueError(
            f"Unsupported physics backend {physics_backend!r}; expected one of {SUPPORTED_PHYSICS_BACKENDS}"
        )
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    c = build_default_m16_contract() if contract is None else contract
    c.validate()
    physics_cfg = build_physics_cfg(physics_backend)
    camera_cfgs = build_m16_camera_cfgs(
        c.camera_rig,
        renderer_variant=renderer_variant,
        enable_shadows=enable_shadows,
        async_rendering=async_rendering,
    )
    return {
        "physics_backend": physics_backend,
        "physics_cfg_type": type(physics_cfg).__name__,
        "renderer_variant": renderer_variant,
        "async_rendering": bool(async_rendering),
        "num_envs": int(num_envs),
        "camera_order": list(M16_CAMERA_KEYS),
        "camera_cfgs": camera_cfgs,
        "clutter_geometry": load_clutter_geometry_summary(),
        "visualizer_policy": describe_visualizer_policy(),
        "sensor_vs_visualizer_contract": dict(CAMERA_SENSOR_VS_VISUALIZER_CONTRACT),
        "contract": c.as_dict(),
    }


def get_m16_camera_cfg_summary(camera_cfgs: dict[str, CameraCfg]) -> dict[str, Any]:
    """Serialize key sensor & RTX render-mode attributes for audit receipts."""
    summary: dict[str, Any] = {}
    for name, cfg in camera_cfgs.items():
        settings = getattr(cfg, "render_settings", {}) or {}
        summary[name] = {
            "prim_path": cfg.prim_path,
            "resolution_wh": [int(cfg.width), int(cfg.height)],
            "convention": cfg.offset.convention,
            "pos_m": [float(v) for v in cfg.offset.pos],
            "rot_xyzw": [float(v) for v in cfg.offset.rot],
            "renderer_cfg_type": type(cfg.renderer_cfg).__name__,
            "rtx_render_mode": settings.get("omni:rtx:rendermode"),
            "rtx_minimal_mode": settings.get("omni:rtx:minimal:mode"),
            "async_rendering": bool(getattr(cfg.renderer_cfg, "async_rendering", False)),
            "update_period": float(cfg.update_period),
        }
    return summary


__all__ = [
    "CAMERA_SENSOR_VS_VISUALIZER_CONTRACT",
    "CLUTTER_GEOMETRY_JSON",
    "build_m16_camera_cfgs",
    "build_m16_migration_scene_cfg",
    "get_m16_camera_cfg_summary",
    "load_clutter_geometry_summary",
]
