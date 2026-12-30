"""Multi-physics bimanual SO-101 tabletop scene configs for Isaac Lab v3.1.0.

Replicates Project 1's exact tabletop, red cube, blue basket, and robot base
geometry in Lab 3.1 ``XYZW`` quaternion convention, with optional 4 non-red
distractors enabled via Lab 3.1's declarative :func:`preset` mechanism,
explicit contact sensors, and 4-camera multi-backend rendering support.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.sim.schemas import MassCfg, UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
from isaaclab.utils import configclass
from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg

from isaaclab_tasks.utils import preset

from .so101_articulation import build_so101_articulation_cfg
from .presets import build_renderer_cfg
from bimanual_so101.core.quaternions import QUAT_IDENTITY_XYZW, load_shared_camera_presets

from bimanual_so101.core.geometry import (
    ARM_LAYOUTS,
    BASKET_BOXES,
    CUBE_COLOR_RGB,
    CUBE_EDGE_M,
    CUBE_MASS_KG,
    CUBE_START_M,
    DEFAULT_DISTRACTORS,
    TABLE_BOX,
    ArmLayoutSpec,
    BoxSpec,
    DistractorPlacementSpec,
)

from bimanual_so101.core.paths import CAMERA_PRESETS_LIBRARY_PATH
# DistantLight ray direction (+0.35, +0.45, -0.82) from above-front-left (XYZW).
KEY_LIGHT_QUAT_XYZW: tuple[float, float, float, float] = (0.282918814353, -0.097071637865, -0.30967884725, 0.902570248331)


def _make_static_box_cfg(spec: BoxSpec) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{spec.prim_name}",
        spawn=sim.CuboidCfg(
            size=spec.size,
            rigid_props=[
                UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                PhysxRigidBodyCfg(disable_gravity=True),
            ],
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=spec.color_rgb, roughness=0.6),
            physics_material=sim.RigidBodyMaterialBaseCfg(
                static_friction=0.7,
                dynamic_friction=0.6,
                restitution=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=spec.position,
            rot=QUAT_IDENTITY_XYZW,
        ),
    )


def _make_cube_cfg() -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim.CuboidCfg(
            size=(CUBE_EDGE_M, CUBE_EDGE_M, CUBE_EDGE_M),
            activate_contact_sensors=True,
            rigid_props=[
                UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                PhysxRigidBodyCfg(disable_gravity=False),
            ],
            mass_props=MassCfg(mass=CUBE_MASS_KG),
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=CUBE_COLOR_RGB, roughness=0.35),
            physics_material=sim.RigidBodyMaterialBaseCfg(
                static_friction=0.9,
                dynamic_friction=0.9,
                restitution=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=CUBE_START_M,
            rot=QUAT_IDENTITY_XYZW,
        ),
    )


def _make_distractor_cfg(spec: DistractorPlacementSpec) -> RigidObjectCfg:
    dynamic_rigid_props = [
        UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
        PhysxRigidBodyCfg(disable_gravity=False),
    ]
    if spec.shape == "cylinder":
        spawn: Any = sim.CylinderCfg(
            radius=0.5 * spec.size_xyz_m[0],
            height=spec.size_xyz_m[2],
            axis="Z",
            activate_contact_sensors=True,
            rigid_props=dynamic_rigid_props,
            mass_props=MassCfg(mass=spec.mass_kg),
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=spec.color_rgb, roughness=0.5),
            physics_material=sim.RigidBodyMaterialBaseCfg(
                static_friction=0.7,
                dynamic_friction=0.6,
                restitution=0.0,
            ),
        )
    else:
        spawn = sim.CuboidCfg(
            size=spec.size_xyz_m,
            activate_contact_sensors=True,
            rigid_props=dynamic_rigid_props,
            mass_props=MassCfg(mass=spec.mass_kg),
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=spec.color_rgb, roughness=0.5),
            physics_material=sim.RigidBodyMaterialBaseCfg(
                static_friction=0.7,
                dynamic_friction=0.6,
                restitution=0.0,
            ),
        )
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{spec.prim_name}",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=spec.position_m,
            rot=QUAT_IDENTITY_XYZW,
        ),
    )


def _make_world_camera_cfg(
    prim_name: str,
    preset_cfg: dict[str, Any],
    renderer_cfg: Any,
    *,
    update_period: float = 0.0,
) -> CameraCfg:
    width, height = preset_cfg["resolution_wh"]
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        offset=CameraCfg.OffsetCfg(
            pos=preset_cfg["pos_m"],
            rot=preset_cfg["rot_xyzw"],
            convention="ros",
        ),
        spawn=sim.PinholeCameraCfg(
            focal_length=preset_cfg["focal_length_mm"],
            horizontal_aperture=preset_cfg["horizontal_aperture_mm"],
            vertical_aperture=preset_cfg["vertical_aperture_mm"],
            clipping_range=preset_cfg["clipping_range_m"],
        ),
        width=int(width),
        height=int(height),
        data_types=["rgb"],
        # MDP2 requires update_period=0.0 (renders once per control step).
        update_period=float(update_period),
        update_latest_camera_pose=True,
        renderer_cfg=renderer_cfg,
    )


def _make_wrist_camera_cfg(
    robot_prim: str,
    preset_cfg: dict[str, Any],
    renderer_cfg: Any,
    *,
    update_period: float = 0.0,
) -> CameraCfg:
    width, height = preset_cfg["resolution_wh"]
    rel_path = preset_cfg["camera_relative_path"] or "gripper/wowrobo_2MP_camera/pinhole"
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{robot_prim}/{rel_path}",
        # USD wrist pinhole prim is already authored in OpenGL frame at the v2 clearance pose.
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=QUAT_IDENTITY_XYZW, convention="opengl"),
        spawn=None,
        width=int(width),
        height=int(height),
        data_types=["rgb"],
        # MDP2 requires update_period=0.0 (renders once per control step).
        update_period=float(update_period),
        update_latest_camera_pose=True,
        renderer_cfg=renderer_cfg,
    )


def _make_arm_cfg(prim_name: str, pos: tuple[float, float, float], rot_xyzw: tuple[float, float, float, float]) -> ArticulationCfg:
    return build_so101_articulation_cfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        pos=pos,
        rot_xyzw=rot_xyzw,
        ordering=None,
    )


def _make_pedestal_cfg(prim_name: str, pos: tuple[float, float, float], size: tuple[float, float, float]) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        spawn=sim.CuboidCfg(
            size=size,
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.14, 0.14, 0.16), roughness=0.45),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=pos,
            rot=QUAT_IDENTITY_XYZW,
        ),
    )


def _arm_layout_presets(side: str) -> Any:
    prim_name = "Left_Robot" if side == "left" else "Right_Robot"
    entries: dict[str, ArticulationCfg] = {}
    for layout_name, spec in ARM_LAYOUTS.items():
        pos = spec.left_pos_m if side == "left" else spec.right_pos_m
        rot = spec.left_rot_xyzw if side == "left" else spec.right_rot_xyzw
        entries[layout_name] = _make_arm_cfg(prim_name, pos, rot)
    entries["default"] = entries["tabletop_parallel_v1"]
    return preset(**entries)


def _pedestal_presets(side: str) -> Any:
    spec: ArmLayoutSpec = ARM_LAYOUTS["humanoid_shoulder_v1"]
    pos = spec.shoulder_pedestal_left_pos_m if side == "left" else spec.shoulder_pedestal_right_pos_m
    prim_name = "ShoulderPedestalLeft" if side == "left" else "ShoulderPedestalRight"
    assert pos is not None and spec.shoulder_pedestal_size_m is not None
    return preset(
        default=None,
        tabletop_parallel_v1=None,
        tabletop_convergent_v1=None,
        side_opposed_aloha_v1=None,
        humanoid_shoulder_v1=_make_pedestal_cfg(prim_name, pos, spec.shoulder_pedestal_size_m),
    )


def _load_presets_safe() -> dict[str, dict[str, Any]]:
    if CAMERA_PRESETS_LIBRARY_PATH.is_file():
        return load_shared_camera_presets(CAMERA_PRESETS_LIBRARY_PATH)
    return {}


@configclass
class SO101BimanualSceneCfg(InteractiveSceneCfg):
    """Dual SO-101 tabletop manipulation scene (shared by MDP2, DirectRLEnv, and cameras).

    Default articulation ordering is ``None`` so experimental ``MDP2`` tasks can use
    solver-native ordering directly; pass explicit ordering via
    :func:`~bimanual_so101.assets.build_so101_articulation_cfg` for DirectRLEnv or
    cross-backend ordering parity tests.

    Physical arm layout presets (composable with ``explore``/``cluttered``/``certify``):
    ``tabletop_parallel_v1`` (default), ``tabletop_convergent_v1``,
    ``side_opposed_aloha_v1``, ``humanoid_shoulder_v1``.
    """

    num_envs: int = 1
    env_spacing: float = 4.0

    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim.DomeLightCfg(intensity=220.0, color=(0.86, 0.90, 0.96)),
    )
    key_light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim.DistantLightCfg(intensity=800.0, color=(1.0, 0.97, 0.93), angle=2.0),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0), rot=KEY_LIGHT_QUAT_XYZW),
    )

    left_arm: ArticulationCfg = _arm_layout_presets("left")
    right_arm: ArticulationCfg = _arm_layout_presets("right")

    # Visual-only dark mounting columns enabled solely under presets=humanoid_shoulder_v1.
    shoulder_pedestal_left: AssetBaseCfg | None = _pedestal_presets("left")
    shoulder_pedestal_right: AssetBaseCfg | None = _pedestal_presets("right")

    table: RigidObjectCfg = _make_static_box_cfg(TABLE_BOX)
    cube: RigidObjectCfg = _make_cube_cfg()

    bin_floor: RigidObjectCfg = _make_static_box_cfg(BASKET_BOXES[0])
    bin_left_wall: RigidObjectCfg = _make_static_box_cfg(BASKET_BOXES[1])
    bin_right_wall: RigidObjectCfg = _make_static_box_cfg(BASKET_BOXES[2])
    bin_front_wall: RigidObjectCfg = _make_static_box_cfg(BASKET_BOXES[3])
    bin_back_wall: RigidObjectCfg = _make_static_box_cfg(BASKET_BOXES[4])

    # Optional 4 non-red distractors (active under cluttered and certify presets).
    distractor_0: RigidObjectCfg | None = preset(
        default=None,
        cluttered=_make_distractor_cfg(DEFAULT_DISTRACTORS[0]),
        certify=_make_distractor_cfg(DEFAULT_DISTRACTORS[0]),
    )
    distractor_1: RigidObjectCfg | None = preset(
        default=None,
        cluttered=_make_distractor_cfg(DEFAULT_DISTRACTORS[1]),
        certify=_make_distractor_cfg(DEFAULT_DISTRACTORS[1]),
    )
    distractor_2: RigidObjectCfg | None = preset(
        default=None,
        cluttered=_make_distractor_cfg(DEFAULT_DISTRACTORS[2]),
        certify=_make_distractor_cfg(DEFAULT_DISTRACTORS[2]),
    )
    distractor_3: RigidObjectCfg | None = preset(
        default=None,
        cluttered=_make_distractor_cfg(DEFAULT_DISTRACTORS[3]),
        certify=_make_distractor_cfg(DEFAULT_DISTRACTORS[3]),
    )

    # Explicit pairwise contact sensors for bilateral grasp, basket place, and safety checks.
    left_fixed_jaw_cube_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Left_Robot/gripper",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Cube"],
        update_period=0.0,
        max_contact_data_count_per_prim=64,
    )
    left_moving_jaw_cube_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Left_Robot/moving_jaw_so101_v1",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Cube"],
        update_period=0.0,
        max_contact_data_count_per_prim=64,
    )
    right_fixed_jaw_cube_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Right_Robot/gripper",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Cube"],
        update_period=0.0,
        max_contact_data_count_per_prim=64,
    )
    right_moving_jaw_cube_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Right_Robot/moving_jaw_so101_v1",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Cube"],
        update_period=0.0,
        max_contact_data_count_per_prim=64,
    )
    cube_table_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Table"],
        update_period=0.0,
        max_contact_data_count_per_prim=64,
    )
    cube_bin_floor_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/BinFloor"],
        update_period=0.0,
        max_contact_data_count_per_prim=64,
    )
    robot_table_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/(Left_Robot|Right_Robot)/(shoulder|upper_arm|lower_arm|wrist|gripper|moving_jaw_so101_v1)",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Table"],
        update_period=0.0,
        max_contact_data_count_per_prim=64,
    )


_CAM_PRESETS = _load_presets_safe()
_DEFAULT_RENDERER_CFG = build_renderer_cfg()


@configclass
class SO101BimanualCameraSceneCfg(SO101BimanualSceneCfg):
    """Dual SO-101 scene extended with 4 multi-backend cameras from the shared library.

    Defaults to tight natural-lens v2 cameras (``ego_human_torso_v2`` and
    ``exo_front_top_v2``). Switch ``overview_exo`` to 3/4 corner views via
    ``presets=corner_right_45_v2`` or ``presets=corner_left_45_v2``.
    """

    overview_ego: CameraCfg = _make_world_camera_cfg(
        "overview_ego",
        _CAM_PRESETS["ego_human_torso_v2"],
        _DEFAULT_RENDERER_CFG,
    )
    overview_exo: CameraCfg = preset(
        default=_make_world_camera_cfg(
            "overview_exo",
            _CAM_PRESETS["exo_front_top_v2"],
            _DEFAULT_RENDERER_CFG,
        ),
        exo_front_top_v2=_make_world_camera_cfg(
            "overview_exo",
            _CAM_PRESETS["exo_front_top_v2"],
            _DEFAULT_RENDERER_CFG,
        ),
        corner_right_45_v2=_make_world_camera_cfg(
            "overview_exo",
            _CAM_PRESETS["corner_right_45_v2"],
            _DEFAULT_RENDERER_CFG,
        ),
        corner_left_45_v2=_make_world_camera_cfg(
            "overview_exo",
            _CAM_PRESETS["corner_left_45_v2"],
            _DEFAULT_RENDERER_CFG,
        ),
    )
    left_wrist: CameraCfg = _make_wrist_camera_cfg(
        "Left_Robot",
        _CAM_PRESETS["left_wrist_wide_v2"],
        _DEFAULT_RENDERER_CFG,
    )
    right_wrist: CameraCfg = _make_wrist_camera_cfg(
        "Right_Robot",
        _CAM_PRESETS["right_wrist_wide_v2"],
        _DEFAULT_RENDERER_CFG,
    )


def build_world_camera_cfg(
    prim_name: str,
    preset_cfg: dict[str, Any],
    renderer_cfg: Any | None = None,
    *,
    update_period: float = 0.0,
) -> CameraCfg:
    """Public helper to build a world-frame :class:`CameraCfg` from a shared preset dict."""
    return _make_world_camera_cfg(
        prim_name,
        preset_cfg,
        _DEFAULT_RENDERER_CFG if renderer_cfg is None else renderer_cfg,
        update_period=update_period,
    )


__all__ = [
    "CAMERA_PRESETS_LIBRARY_PATH",
    "KEY_LIGHT_QUAT_XYZW",
    "SO101BimanualCameraSceneCfg",
    "SO101BimanualSceneCfg",
    "build_world_camera_cfg",
]
