"""Newton-ready SO-101 articulation constants and builder for Isaac Lab v3.1.0."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import isaaclab.sim as sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import (
    ArticulationCfg,
    ArticulationOrderingConvention,
    apply_articulation_ordering_preset,
)
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.sim.schemas.schemas import create_world_fixed_joint
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import clone as clone_spawner, get_current_stage
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from bimanual_so101.core.paths import LOCAL_ASSETS_DIR, DEFAULT_ROBOT_USD_FILENAME, resolve_robot_usd_path

SO101_NEWTON_USD_PATH: Path = LOCAL_ASSETS_DIR / DEFAULT_ROBOT_USD_FILENAME

SINGLE_ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

BIMANUAL_JOINT_ORDER: tuple[str, ...] = (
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

LEFT_BIMANUAL_JOINT_MAP: dict[str, str] = dict(zip(BIMANUAL_JOINT_ORDER[:6], SINGLE_ARM_JOINT_NAMES, strict=True))
RIGHT_BIMANUAL_JOINT_MAP: dict[str, str] = dict(zip(BIMANUAL_JOINT_ORDER[6:], SINGLE_ARM_JOINT_NAMES, strict=True))

# Calibrated positive rotor armature (kg*m^2) matching Project 1 SysID camera asset.
STS3215_ARMATURE: dict[str, float] = {
    "shoulder_pan": 0.06762,
    "shoulder_lift": 0.027645,
    "elbow_flex": 0.03772,
    "wrist_flex": 0.050714,
    "wrist_roll": 0.054898,
    "gripper": 0.077625,
}
STS3215_STIFFNESS: float = 17.8
STS3215_DAMPING: float = 0.60
SO101_SOFT_JOINT_LIMIT_FACTOR: float = 0.98

# Map SO-101 physics preset aliases onto Isaac Lab 3.1 ordering conventions.
_BACKEND_ORDERING_ALIASES: dict[str, str] = {
    "newton_steel": "mjwarp",
    "newton_mjwarp": "mjwarp",
    "ov_physx": "physx",
    "isaacsim_physx": "physx",
}


@clone_spawner
def spawn_so101_usd(
    prim_path: str,
    cfg: sim.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the floating-clean SO-101 USD and anchor ``{prim_path}/base`` to the world.

    ``assets/so101_camera_newton_ready.usd`` keeps ``PhysicsArticulationRootAPI`` on
    the non-rigid root Xform ``/so101_new_calib`` and intentionally omits any world
    ``PhysicsFixedJoint`` (verified by ``test_newton_usd_asset.py``). Isaac Lab 3.1's
    ``PhysicsManager.fix_articulation_root`` refuses to fix a non-rigid root, so we
    spawn with ``fix_root_link=None`` and author a standard ``UsdPhysics.FixedJoint``
    from world (empty ``body0``) to ``{prim_path}/base`` (``body1``) when requested.
    """
    want_fixed = bool(cfg.fix_root_link)
    inner_cfg = replace(cfg, fix_root_link=None) if cfg.fix_root_link is not None else cfg
    prim = spawn_from_usd_file(prim_path, inner_cfg.usd_path, inner_cfg, translation, orientation)
    if want_fixed:
        stage = get_current_stage()
        base_prim = stage.GetPrimAtPath(f"{prim_path}/base")
        if not base_prim.IsValid():
            raise RuntimeError(f"Expected rigid base link at '{prim_path}/base' for fixed-base anchoring.")
        create_world_fixed_joint(base_prim, stage)
    return prim


def build_so101_articulation_cfg(
    prim_path: str,
    pos: tuple[float, float, float],
    rot_xyzw: tuple[float, float, float, float],
    ordering: str | ArticulationOrderingConvention | Sequence[str] | None = "mjwarp",
    *,
    usd_path: str | Path | None = None,
    init_joint_pos: dict[str, float] | None = None,
    enabled_self_collisions: bool = True,
    fix_root_link: bool = True,
    activate_contact_sensors: bool = True,
    solver_position_iteration_count: int = 8,
    solver_velocity_iteration_count: int = 1,
    joint_effort_limit: float = 3.35,
    joint_velocity_limit: float = 10.0,
    lock_explicit_joint_ordering: bool = True,
) -> ArticulationCfg:
    """Build an :class:`ArticulationCfg` for one SO-101 arm in Lab 3.1 ``XYZW`` convention.

    Pass ``ordering=None`` for experimental ``MDP2`` tasks (which require solver-native
    ordering per ``mdp2_scene_data.py``). When ``ordering`` is a backend preset alias
    (``"newton_steel"``, ``"newton_mjwarp"``, ``"ov_physx"``, ``"isaacsim_physx"``) or
    a Lab 3.1 ordering convention (``"mjwarp"``, ``"physx"``, ``"robot_schema"``),
    :func:`apply_articulation_ordering_preset` sets body/joint ordering and (when
    ``lock_explicit_joint_ordering=True``) pins ``joint_ordering`` to
    :data:`SINGLE_ARM_JOINT_NAMES` so left+right concatenate to the identical 12D
    :data:`BIMANUAL_JOINT_ORDER` across every physics backend.
    """
    asset_path = resolve_robot_usd_path(usd_path, must_exist=False)
    joint_pos = dict(init_joint_pos) if init_joint_pos is not None else {n: 0.0 for n in SINGLE_ARM_JOINT_NAMES}

    cfg = ArticulationCfg(
        prim_path=prim_path,
        spawn=sim.UsdFileCfg(
            func="bimanual_so101.sim.so101_articulation:spawn_so101_usd",
            usd_path=str(asset_path),
            activate_contact_sensors=activate_contact_sensors,
            fix_root_link=fix_root_link,
            rigid_props=[
                UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                PhysxRigidBodyCfg(disable_gravity=False),
            ],
            articulation_props=[
                NewtonArticulationCfg(self_collision_enabled=enabled_self_collisions),
                PhysxArticulationCfg(
                    enabled_self_collisions=enabled_self_collisions,
                    solver_position_iteration_count=solver_position_iteration_count,
                    solver_velocity_iteration_count=solver_velocity_iteration_count,
                ),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(float(v) for v in pos),
            rot=tuple(float(v) for v in rot_xyzw),
            joint_pos=joint_pos,
            joint_vel={".*": 0.0},
        ),
        actuators={
            "servos": ImplicitActuatorCfg(
                joint_names_expr=list(SINGLE_ARM_JOINT_NAMES),
                joint_effort_limit=float(joint_effort_limit),
                joint_velocity_limit=float(joint_velocity_limit),
                stiffness=STS3215_STIFFNESS,
                damping=STS3215_DAMPING,
                armature=dict(STS3215_ARMATURE),
            )
        },
        soft_joint_pos_limit_factor=SO101_SOFT_JOINT_LIMIT_FACTOR,
    )

    if ordering is None:
        return cfg

    if isinstance(ordering, (list, tuple)):
        return replace(cfg, joint_ordering=tuple(ordering))

    conv = _BACKEND_ORDERING_ALIASES.get(ordering.lower(), ordering) if isinstance(ordering, str) else ordering
    cfg = apply_articulation_ordering_preset(cfg, conv)
    if lock_explicit_joint_ordering:
        cfg = replace(cfg, joint_ordering=SINGLE_ARM_JOINT_NAMES)
    return cfg


__all__ = [
    "BIMANUAL_JOINT_ORDER",
    "LEFT_BIMANUAL_JOINT_MAP",
    "RIGHT_BIMANUAL_JOINT_MAP",
    "SINGLE_ARM_JOINT_NAMES",
    "SO101_NEWTON_USD_PATH",
    "SO101_SOFT_JOINT_LIMIT_FACTOR",
    "STS3215_ARMATURE",
    "STS3215_DAMPING",
    "STS3215_STIFFNESS",
    "build_so101_articulation_cfg",
    "spawn_so101_usd",
]
