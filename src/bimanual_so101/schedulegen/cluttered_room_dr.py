"""Cluttered-room visual DR and 4-distractor adapter aligned to the main repo.

Reuses the pure-CPU API in ``bimanual_so101.core.visual_data.cluttered_room_dr``
(read-only import from ``<upstream-reference>/src``)
so ScheduleGen's distractor placements, shapes, heights (up to 64 mm), annulus
bounds, visual DR palettes, and task prompt match the main repo identically.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Sequence

import numpy as np

from bimanual_so101.schedulegen import contracts as _contracts
from bimanual_so101.schedulegen.contracts import DistractorOBB

from bimanual_so101.core import cluttered_room_dr as _DR
CLUTTERED_TASK_PROMPT = _DR.CLUTTERED_TASK_PROMPT
DEFAULT_ENV_SPACING_M = _DR.DEFAULT_ENV_SPACING_M
DEFAULT_MAX_CUBE_DIST_M = _DR.DEFAULT_MAX_CUBE_DIST_M
DEFAULT_MAX_DISPLACEMENT_MM = _DR.DEFAULT_MAX_DISPLACEMENT_MM
DEFAULT_MAX_TILT_DEG = _DR.DEFAULT_MAX_TILT_DEG
DEFAULT_MIN_CUBE_DIST_M = _DR.DEFAULT_MIN_CUBE_DIST_M
DEFAULT_MIN_PAIR_DIST_M = _DR.DEFAULT_MIN_PAIR_DIST_M
DISTRACTOR_POOL = _DR.DISTRACTOR_POOL
SCENE_PROFILE_CLEAN = _DR.SCENE_PROFILE_CLEAN
SCENE_PROFILE_CLUTTERED = _DR.SCENE_PROFILE_CLUTTERED
VALID_SCENE_PROFILES = _DR.VALID_SCENE_PROFILES
DistractorLayout = _DR.DistractorLayout
get_cpu_distractor_obstacles = _DR.get_cpu_distractor_obstacles
resolve_task_prompt = _DR.resolve_task_prompt
sample_distractor_layout = _DR.sample_distractor_layout
sample_visual_dr_params = _DR.sample_visual_dr_params
validate_scene_profile = _DR.validate_scene_profile

SCENE_PROFILES: tuple[str, ...] = VALID_SCENE_PROFILES
DEFAULT_DISTRACTOR_MAX_DISP_MM: float = DEFAULT_MAX_DISPLACEMENT_MM
OVERVIEW_CAMERA_PRESET_ANGLED: str = _contracts.OVERVIEW_CAMERA_PRESET_ANGLED
OVERVIEW_CAMERA_PRESET_LEGACY: str = _contracts.OVERVIEW_CAMERA_PRESET_LEGACY
OVERVIEW_CAMERA_PRESET_EGO: str = _contracts.OVERVIEW_CAMERA_PRESET_EGO
OVERVIEW_CAMERA_PRESET_EXO: str = _contracts.OVERVIEW_CAMERA_PRESET_EXO
OVERVIEW_CAMERA_PRESET_CORNER_RIGHT: str = _contracts.OVERVIEW_CAMERA_PRESET_CORNER_RIGHT
OVERVIEW_CAMERA_PRESET_CORNER_LEFT: str = _contracts.OVERVIEW_CAMERA_PRESET_CORNER_LEFT
OVERVIEW_CAMERA_PRESET_EGO_V2: str = _contracts.OVERVIEW_CAMERA_PRESET_EGO_V2
OVERVIEW_CAMERA_PRESET_EXO_V2: str = _contracts.OVERVIEW_CAMERA_PRESET_EXO_V2
OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2: str = _contracts.OVERVIEW_CAMERA_PRESET_CORNER_RIGHT_V2
OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2: str = _contracts.OVERVIEW_CAMERA_PRESET_CORNER_LEFT_V2
OVERVIEW_CAMERA_PRESET_EGO_V3: str = _contracts.OVERVIEW_CAMERA_PRESET_EGO_V3
OVERVIEW_CAMERA_PRESET_EXO_V3: str = _contracts.OVERVIEW_CAMERA_PRESET_EXO_V3
OVERVIEW_CAMERA_PRESET_EGO_V4: str = _contracts.OVERVIEW_CAMERA_PRESET_EGO_V4
OVERVIEW_CAMERA_PRESET_EGO_V4_RIGHT_CENTER: str = _contracts.OVERVIEW_CAMERA_PRESET_EGO_V4_RIGHT_CENTER
DEFAULT_OVERVIEW_CAMERA_PRESET: str = _contracts.DEFAULT_OVERVIEW_CAMERA_PRESET
DEFAULT_EGO_CAMERA_PRESET: str = _contracts.DEFAULT_EGO_CAMERA_PRESET
DEFAULT_EXO_CAMERA_PRESET: str = _contracts.DEFAULT_EXO_CAMERA_PRESET
DEFAULT_CORNER_CAMERA_PRESET: str = _contracts.DEFAULT_CORNER_CAMERA_PRESET
VALID_OVERVIEW_CAMERA_PRESETS: tuple[str, ...] = _contracts.VALID_OVERVIEW_CAMERA_PRESETS
DEFAULT_DUAL_OVERVIEW_PRESETS: tuple[str, str] = _contracts.DEFAULT_DUAL_OVERVIEW_PRESETS
DUAL_OVERVIEW_STREAM_NAMES: tuple[str, str] = _contracts.DUAL_OVERVIEW_STREAM_NAMES
DEFAULT_CAMERA_ARM_LAYOUT_PRESET: str = _contracts.DEFAULT_CAMERA_ARM_LAYOUT_PRESET
VALID_CAMERA_ARM_LAYOUT_PRESETS: tuple[str, ...] = _contracts.VALID_CAMERA_ARM_LAYOUT_PRESETS
OVERVIEW_CAMERA_PRESETS: dict[str, dict[str, Any]] = _contracts.OVERVIEW_CAMERA_PRESETS
LAYOUT_CAMERA_OVERRIDES: dict[str, dict[str, dict[str, Any]]] = _contracts.LAYOUT_CAMERA_OVERRIDES
validate_overview_camera_preset = _contracts.validate_overview_camera_preset
validate_camera_arm_layout_preset = _contracts.validate_camera_arm_layout_preset
resolve_overview_camera_preset = _contracts.resolve_overview_camera_preset
resolve_layout_camera_preset = _contracts.resolve_layout_camera_preset
parse_dual_overview_presets = _contracts.parse_dual_overview_presets
resolve_dual_overview_camera_configs = _contracts.resolve_dual_overview_camera_configs
WRIST_HOUSING_TINT_WHITE: str = getattr(_DR, "WRIST_HOUSING_TINT_WHITE", "white")
WRIST_HOUSING_TINT_CHARCOAL: str = getattr(_DR, "WRIST_HOUSING_TINT_CHARCOAL", "charcoal")
VALID_WRIST_HOUSING_TINTS: tuple[str, ...] = getattr(
    _DR, "VALID_WRIST_HOUSING_TINTS", ("white", "charcoal")
)
DEFAULT_WRIST_HOUSING_TINT: str = getattr(_DR, "DEFAULT_WRIST_HOUSING_TINT", "white")
resolve_camera_housing_color_rgb = getattr(_DR, "resolve_camera_housing_color_rgb", None)
validate_wrist_housing_tint = getattr(_DR, "validate_wrist_housing_tint", None)


def usd_xy_to_sg_xy(x_usd: float, y_usd: float) -> tuple[float, float]:
    """Map Isaac Lab USD env-local XY `(x, y)` to ScheduleGen world XY `(x_sg, y_sg)`."""
    return (float(y_usd) + 0.30, -float(x_usd))


def sg_xy_to_usd_xy(x_sg: float, y_sg: float) -> tuple[float, float]:
    """Map ScheduleGen world XY `(x_sg, y_sg)` to Isaac Lab USD env-local XY `(x, y)`."""
    return (-float(y_sg), float(x_sg) - 0.30)


def usd_pose_to_sg_pose(
    xyz_usd: tuple[float, float, float], yaw_usd: float
) -> tuple[tuple[float, float, float], float]:
    """Map USD env-local `(xyz, yaw)` to ScheduleGen world `(xyz_sg, yaw_sg)` via RotZ(-pi/2)."""
    x_sg, y_sg = usd_xy_to_sg_xy(xyz_usd[0], xyz_usd[1])
    yaw_sg = float(yaw_usd) - 0.5 * math.pi
    return (x_sg, y_sg, float(xyz_usd[2])), yaw_sg


def sample_cluttered_room_dr(
    seed: int,
    cube_xy_usd: Sequence[float],
    scene_profile: str = SCENE_PROFILE_CLUTTERED,
    *,
    num_active: int = 4,
    left_base_xy: Sequence[float] | None = None,
    right_base_xy: Sequence[float] | None = None,
    handover_xy: Sequence[float] | None = None,
    base_excl_radius_m: float | None = None,
    handover_excl_radius_m: float | None = None,
    arm_layout_preset: str | None = None,
) -> dict[str, Any]:
    """Deterministically sample 4 active distractors (+ 1 parked) and visual DR matching main repo."""
    profile = validate_scene_profile(scene_profile)
    if profile == SCENE_PROFILE_CLEAN:
        return {
            "scene_profile": SCENE_PROFILE_CLEAN,
            "seed": int(seed),
            "task_prompt": resolve_task_prompt(None, profile),
            "distractor_layout": None,
            "distractors": [],
            "visual_dr": None,
        }

    eff_left_xy = left_base_xy
    eff_right_xy = right_base_xy
    eff_ho_xy = handover_xy
    eff_base_rad = base_excl_radius_m
    eff_ho_rad = handover_excl_radius_m
    if arm_layout_preset is not None:
        from bimanual_so101.schedulegen.arm_layouts import arm_layout_distractor_exclusions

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

    layout = sample_distractor_layout(
        int(seed),
        (float(cube_xy_usd[0]), float(cube_xy_usd[1])),
        num_active=int(num_active),
        left_base_xy=eff_left_xy,
        right_base_xy=eff_right_xy,
        handover_xy=eff_ho_xy,
        base_excl_radius_m=eff_base_rad,
        handover_excl_radius_m=eff_ho_rad,
    )
    visual_dr = sample_visual_dr_params(int(seed))
    obstacles_usd = get_cpu_distractor_obstacles(layout)

    distractors: list[dict[str, Any]] = []
    for placement, obs in zip(layout.active_placements, obstacles_usd):
        center_usd = tuple(float(v) for v in placement.pos_local_xyz_m)
        yaw_usd = float(placement.yaw_rad)
        center_sg, yaw_sg = usd_pose_to_sg_pose(center_usd, yaw_usd)
        sx, sy, sz = (float(v) for v in placement.size_xyz_m)
        distractors.append(
            {
                "name": str(placement.slot_name),
                "archetype_id": str(placement.archetype_id),
                "shape": str(placement.shape),
                "size_xyz_m": [sx, sy, sz],
                "half_extents_m": [0.5 * sx, 0.5 * sy, 0.5 * sz],
                "center_usd": [round(v, 6) for v in center_usd],
                "yaw_usd": round(yaw_usd, 6),
                "quat_usd_xyzw": [float(v) for v in placement.quat_xyzw],
                "center_sg": [round(v, 6) for v in center_sg],
                "yaw_sg": round(yaw_sg, 6),
                "color_rgb": [float(v) for v in placement.color_rgb],
                "top_z_m": float(obs["top_z_m"]),
                "active": True,
            }
        )

    return {
        "scene_profile": profile,
        "seed": int(seed),
        "task_prompt": resolve_task_prompt(None, profile),
        "distractor_layout": layout.to_dict(),
        "distractors": distractors,
        "visual_dr": visual_dr,
    }


def distractor_obbs_from_dr(dr_spec: Mapping[str, Any] | None) -> tuple[DistractorOBB, ...]:
    """Convert a ``sample_cluttered_room_dr`` dict into immutable ``DistractorOBB`` objects."""
    if not dr_spec:
        return ()
    items = dr_spec.get("distractors") or ()
    out: list[DistractorOBB] = []
    for d in items:
        if d.get("active", True) is False:
            continue
        if "center_sg" in d and "yaw_sg" in d:
            center_sg = tuple(float(v) for v in d["center_sg"])
            yaw_sg = float(d["yaw_sg"])
        else:
            center_usd = tuple(float(v) for v in d["pos_local_xyz_m"])
            center_sg, yaw_sg = usd_pose_to_sg_pose(center_usd, float(d["yaw_rad"]))
        if "half_extents_m" in d:
            half_extents = tuple(float(v) for v in d["half_extents_m"])
        else:
            sx, sy, sz = (float(v) for v in d["size_xyz_m"])
            half_extents = (0.5 * sx, 0.5 * sy, 0.5 * sz)
        shape_raw = str(d["shape"])
        shape_lit = "cylinder" if shape_raw in ("cylinder", "hex_prism") else "cuboid"
        out.append(
            DistractorOBB(
                name=str(d.get("name", d.get("slot_name", "distractor"))),
                shape=shape_lit,
                center_sg=center_sg,  # type: ignore[arg-type]
                yaw_sg=yaw_sg,
                half_extents_m=half_extents,  # type: ignore[arg-type]
                center_usd=tuple(float(v) for v in d.get("center_usd", d.get("pos_local_xyz_m", (0.0, 0.0, 0.0)))),  # type: ignore[arg-type]
                yaw_usd=float(d.get("yaw_usd", d.get("yaw_rad", 0.0))),
                color_rgb=tuple(float(v) for v in d.get("color_rgb", (0.2, 0.4, 0.8))),  # type: ignore[arg-type]
            )
        )
    return tuple(out)


def verify_layout_non_red_and_keepout(dr_spec: Mapping[str, Any], cube_xy_usd: Sequence[float]) -> bool:
    """Assert 4 active distractors, non-red hues, and cube keep-out clearance."""
    distractors = dr_spec.get("distractors") or []
    if len(distractors) != 4:
        return False
    cx, cy = float(cube_xy_usd[0]), float(cube_xy_usd[1])
    for d in distractors:
        dx, dy = float(d["center_usd"][0]), float(d["center_usd"][1])
        if math.hypot(dx - cx, dy - cy) < DEFAULT_MIN_CUBE_DIST_M - 1e-6:
            return False
        rgb = np.asarray(d["color_rgb"], dtype=np.float64)
        # Reject bright red distractors near the red cube hue
        if float(rgb[0] - max(rgb[1], rgb[2])) > 0.35:
            return False
    return True


DEFAULT_WHITE_HOUSING_RGB: tuple[float, float, float] = (0.94, 0.94, 0.92)


def apply_wrist_camera_housing_tint(
    stage: Any,
    env_prim_path: str,
    housing_rgb: Sequence[float] = DEFAULT_WHITE_HOUSING_RGB,
    *,
    roughness: float = 0.45,
) -> dict[str, int]:
    """Override yellow 3D-printed wrist camera mount housings in the USD session layer.

    In ``robotstudio_camera.usda``, ``gripper/visuals/camera_mount/mount`` binds the
    instanceable OmniPBR material ``CameraLooks/material_a_3d_printed`` (yellow
    ``(1, 0.82, 0.12)``). Dark parts (``camera_cover``, ``focus``, ``socket``),
    ``Lens``, ``PCB``, and ``Silver`` are left untouched so the robots match the
    clean white/dark main-repo appearance with zero yellow housings.
    """
    from pxr import Gf, Sdf, Usd, UsdShade

    rgb_vec = Gf.Vec3f(float(housing_rgb[0]), float(housing_rgb[1]), float(housing_rgb[2]))
    skip_materials = {"lens", "pcb", "silver", "material_sts3215"}
    shaders_updated = 0
    mounts_bound = 0

    def _is_yellow_vec(val: Any) -> bool:
        try:
            r, g, b = float(val[0]), float(val[1]), float(val[2])
        except Exception:
            return False
        return r > 0.75 and g > 0.55 and b < 0.30

    def _update_material_shaders(mat_prim: Any) -> int:
        nonlocal shaders_updated
        if not mat_prim or not mat_prim.IsValid():
            return 0
        if mat_prim.IsInstanceable():
            mat_prim.SetInstanceable(False)
        local_count = 0
        for p in Usd.PrimRange(mat_prim, Usd.TraverseInstanceProxies()):
            if p.GetTypeName() != "Shader":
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
            if not stage.GetPrimAtPath(arm_root).IsValid():
                continue

            # 1. Override both CameraLooks/material_a_3d_printed and material_a_d_printed directly
            #    (un-instancing if needed) so no dark-charcoal override survives on 3D-printed brackets.
            for mat_rel in ("CameraLooks/material_a_3d_printed", "CameraLooks/material_a_d_printed"):
                mat_3dp = stage.GetPrimAtPath(f"{arm_root}/{mat_rel}")
                if mat_3dp and mat_3dp.IsValid():
                    _update_material_shaders(mat_3dp)

            # 2. Bind a dedicated strongerThanDescendants neutral PreviewSurface material on mount.
            mount_prim = stage.GetPrimAtPath(f"{arm_root}/gripper/visuals/camera_mount/mount")
            if mount_prim and mount_prim.IsValid():
                mat_path = f"{arm_root}/ClutteredCameraMountMat"
                mat = UsdShade.Material.Define(stage, mat_path)
                shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb_vec)
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
                mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                if mount_prim.IsInstanceable():
                    mount_prim.SetInstanceable(False)
                UsdShade.MaterialBindingAPI.Apply(mount_prim).Bind(
                    mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                )
                mounts_bound += 1

            # 3. Sweep remaining CameraLooks materials (skipping Lens/PCB/Silver/material_sts3215)
            #    for any residual yellow diffuse shader.
            cam_looks = stage.GetPrimAtPath(f"{arm_root}/CameraLooks")
            if cam_looks and cam_looks.IsValid():
                for child in cam_looks.GetChildren():
                    if str(child.GetName()).lower() in skip_materials:
                        continue
                    has_yellow = False
                    for p in Usd.PrimRange(child, Usd.TraverseInstanceProxies()):
                        if p.GetTypeName() != "Shader":
                            continue
                        shader = UsdShade.Shader(p)
                        for inp_name in ("diffuse_color_constant", "diffuseColor"):
                            inp = shader.GetInput(inp_name)
                            if inp and inp.GetAttr().IsValid() and _is_yellow_vec(inp.Get()):
                                has_yellow = True
                                break
                        if has_yellow:
                            break
                    if has_yellow:
                        _update_material_shaders(child)

    return {"shaders_updated": shaders_updated, "mounts_bound": mounts_bound}


__all__ = [
    "CLUTTERED_TASK_PROMPT",
    "DEFAULT_CAMERA_ARM_LAYOUT_PRESET",
    "DEFAULT_CORNER_CAMERA_PRESET",
    "DEFAULT_DISTRACTOR_MAX_DISP_MM",
    "DEFAULT_DUAL_OVERVIEW_PRESETS",
    "DEFAULT_EGO_CAMERA_PRESET",
    "DEFAULT_ENV_SPACING_M",
    "DEFAULT_EXO_CAMERA_PRESET",
    "DEFAULT_MAX_CUBE_DIST_M",
    "DEFAULT_MAX_DISPLACEMENT_MM",
    "DEFAULT_MAX_TILT_DEG",
    "DEFAULT_MIN_CUBE_DIST_M",
    "DEFAULT_MIN_PAIR_DIST_M",
    "DEFAULT_OVERVIEW_CAMERA_PRESET",
    "DEFAULT_WHITE_HOUSING_RGB",
    "DEFAULT_WRIST_HOUSING_TINT",
    "DISTRACTOR_POOL",
    "DUAL_OVERVIEW_STREAM_NAMES",
    "DistractorLayout",
    "LAYOUT_CAMERA_OVERRIDES",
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
    "SCENE_PROFILES",
    "SCENE_PROFILE_CLEAN",
    "SCENE_PROFILE_CLUTTERED",
    "VALID_CAMERA_ARM_LAYOUT_PRESETS",
    "VALID_OVERVIEW_CAMERA_PRESETS",
    "VALID_WRIST_HOUSING_TINTS",
    "WRIST_HOUSING_TINT_CHARCOAL",
    "WRIST_HOUSING_TINT_WHITE",
    "apply_wrist_camera_housing_tint",
    "distractor_obbs_from_dr",
    "parse_dual_overview_presets",
    "resolve_camera_housing_color_rgb",
    "resolve_dual_overview_camera_configs",
    "resolve_layout_camera_preset",
    "resolve_overview_camera_preset",
    "resolve_task_prompt",
    "sample_cluttered_room_dr",
    "sg_xy_to_usd_xy",
    "usd_pose_to_sg_pose",
    "usd_xy_to_sg_xy",
    "validate_camera_arm_layout_preset",
    "validate_overview_camera_preset",
    "validate_wrist_housing_tint",
    "verify_layout_non_red_and_keepout",
]
