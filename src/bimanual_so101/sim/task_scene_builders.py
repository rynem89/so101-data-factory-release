"""Reusable task-aware Isaac Lab 3.1 native scene builders and contact graph.

Constructs concrete CPU-safe ``SimulationCfg`` + ``InteractiveSceneCfg`` objects
for ``cube_stack_v1``, ``bimanual_cube_sort_v1``, and customized
``cube_handover_v1`` runs while keeping the canonical ``cube_handover_v1`` builder
(``build_m16_closed_loop_scene_cfg``) and ``core.contact_bindings.BINDINGS``
completely untouched.

Also provides an isolated, explicitly unqualified conditional cloth blueprint
(``build_cloth_conditional_scene_blueprint``) using ``DeformableObjectCfg`` +
``CouplerProxyCfg`` (MJWarp rigid arms + Newton VBD deformable cloth). It fails
closed on rigid-only backends (``ov_physx``, ``newton_steel``) and never alters
any rigid solver preset or guard.

Never launches Kit, allocates CUDA memory, or steps physics.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from bimanual_so101.core.contact_bindings import ROBOT_PATHS, contact_label
from bimanual_so101.core.geometry import (
    CUBE_EDGE_M,
    CUBE_MASS_KG,
    TABLE_BOX,
    get_arm_layout,
)
from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.core.paths import CAMERA_PRESETS_LIBRARY_PATH, resolve_robot_usd_path
from bimanual_so101.core.quaternions import QUAT_IDENTITY_XYZW, wxyz_to_xyzw
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    HISTORICAL_M8B_DOME_COLOR_RGB,
    HISTORICAL_M8B_DOME_INTENSITY,
    M16_CAMERA_KEYS,
    M16_DECIMATION,
    M16_IMAGE_HW,
    M16_PHYSICS_HZ,
    MOTOR_EQUIVALENCE_PROFILES,
    build_contract_for_profile,
)

CUBE_STACK_DYNAMIC_PRIMS: tuple[str, ...] = ("RedCube", "BlueBaseBlock")
CUBE_STACK_STATIC_PRIMS: tuple[str, ...] = ("Table",)
CUBE_STACK_OBJECT_ATTR_MAP: dict[str, str] = {
    "RedCube": "red_cube",
    "BlueBaseBlock": "blue_base_block",
}

COOPERATIVE_STACK_DYNAMIC_PRIMS: tuple[str, ...] = ("RedCube", "BlueBaseBlock")
COOPERATIVE_STACK_STATIC_PRIMS: tuple[str, ...] = ("Table",)
COOPERATIVE_STACK_OBJECT_ATTR_MAP: dict[str, str] = {
    "RedCube": "red_cube",
    "BlueBaseBlock": "blue_base_block",
}

BIMANUAL_SORT_DYNAMIC_PRIMS: tuple[str, ...] = ("RedCubeLeft", "BlueCubeRight")
BIMANUAL_SORT_STATIC_PRIMS: tuple[str, ...] = ("Table", "LeftTargetPad", "RightTargetPad")
BIMANUAL_SORT_OBJECT_ATTR_MAP: dict[str, str] = {
    "RedCubeLeft": "red_cube_left",
    "BlueCubeRight": "blue_cube_right",
}
BIMANUAL_SORT_PAD_SIZE_XYZ_M: tuple[float, float, float] = (0.12, 0.12, 0.006)
BIMANUAL_SORT_LEFT_PAD_NOMINAL_XY: tuple[float, float] = (-0.17, -0.02)
BIMANUAL_SORT_RIGHT_PAD_NOMINAL_XY: tuple[float, float] = (0.17, -0.02)
BIMANUAL_SORT_LEFT_CUBE_NOMINAL_XY: tuple[float, float] = (-0.34, -0.04)
BIMANUAL_SORT_RIGHT_CUBE_NOMINAL_XY: tuple[float, float] = (0.34, -0.04)

_VALID_CAMERA_CONVENTIONS: frozenset[str] = frozenset({"ros", "world", "opengl"})


def _safe_sensor_slug(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def _task_partner_expression(path: str, allowed_paths: frozenset[str]) -> str:
    if path not in allowed_paths:
        raise ValueError(f"Unknown task contact partner: {path!r}")
    parent, _, leaf = path.rpartition("/")
    return "{ENV_REGEX_NS}/" + (parent + "/" if parent else "") + f"({leaf})"


def _task_contact_label(path: str, dynamic_set: frozenset[str], static_set: frozenset[str]) -> str:
    if path in ROBOT_PATHS:
        return contact_label(path)
    if path in dynamic_set or path in static_set:
        return path
    raise ValueError(f"Unknown task contact body: {path!r}")


@dataclass(frozen=True)
class TaskContactBinding:
    """Task-scoped rigid-body contact sensor binding (separate from handover BINDINGS)."""

    name: str
    source: str
    partners: tuple[str, ...]
    allowed_paths: frozenset[str] = frozenset()

    @property
    def source_expression(self) -> str:
        return "{ENV_REGEX_NS}/" + self.source

    @property
    def filters(self) -> tuple[str, ...]:
        scope = self.allowed_paths or (frozenset((self.source,)) | frozenset(self.partners))
        return tuple(_task_partner_expression(p, scope) for p in self.partners)


def build_task_contact_bindings(
    dynamic_prims: Sequence[str],
    static_prims: Sequence[str],
) -> tuple[TaskContactBinding, ...]:
    """Build complete duplicate-free contact sensor bindings for a rigid task scene."""
    dyn = tuple(str(p) for p in dynamic_prims)
    stat = tuple(str(p) for p in static_prims)
    if not dyn:
        raise ValueError("dynamic_prims must be non-empty")
    if not stat:
        raise ValueError("static_prims must be non-empty")
    if len(set(dyn)) != len(dyn) or len(set(stat)) != len(stat):
        raise ValueError(f"Duplicate prim names in dynamic={dyn} / static={stat}")
    if set(dyn) & set(stat) or set(dyn) & set(ROBOT_PATHS) or set(stat) & set(ROBOT_PATHS):
        raise ValueError("dynamic_prims, static_prims, and ROBOT_PATHS must be pairwise disjoint")

    all_paths = frozenset(ROBOT_PATHS) | frozenset(dyn) | frozenset(stat)
    out: list[TaskContactBinding] = []
    for idx, source in enumerate(ROBOT_PATHS):
        side = "left" if source.startswith("Left_Robot/") else "right"
        body = contact_label(source).split("/")[1]
        partners = dyn + stat + ROBOT_PATHS[idx + 1 :]
        out.append(
            TaskContactBinding(
                name=f"contact_{side}_{body}",
                source=source,
                partners=partners,
                allowed_paths=all_paths,
            )
        )
    for idx, dyn_prim in enumerate(dyn):
        partners = stat + dyn[idx + 1 :]
        out.append(
            TaskContactBinding(
                name=f"obj_contacts_{_safe_sensor_slug(dyn_prim)}",
                source=dyn_prim,
                partners=partners,
                allowed_paths=all_paths,
            )
        )
    result = tuple(out)
    validate_task_contact_graph(result, dyn, stat)
    return result


def validate_task_contact_graph(
    bindings: Sequence[TaskContactBinding],
    dynamic_prims: Sequence[str],
    static_prims: Sequence[str],
) -> int:
    """Fail-closed completeness and uniqueness check over task contact bindings."""
    dyn = tuple(str(p) for p in dynamic_prims)
    stat = tuple(str(p) for p in static_prims)
    all_paths = frozenset(ROBOT_PATHS) | frozenset(dyn) | frozenset(stat)
    names: set[str] = set()
    pairs: set[frozenset[str]] = set()
    for b in bindings:
        if b.name in names or b.source not in all_paths or not b.partners:
            raise ValueError(f"Invalid/duplicate task contact binding: {b.name!r} / {b.source!r}")
        names.add(b.name)
        for partner in b.partners:
            if partner not in all_paths or partner == b.source:
                raise ValueError(f"Self/unresolved task contact pair: {b.source!r} <-> {partner!r}")
            pair = frozenset((b.source, partner))
            if pair in pairs:
                raise ValueError(f"Duplicate physical task contact pair: {sorted(pair)}")
            pairs.add(pair)

    required: set[frozenset[str]] = {
        frozenset((a, b)) for a in ROBOT_PATHS for b in all_paths if a != b
    }
    for i, d_a in enumerate(dyn):
        for s_p in stat:
            required.add(frozenset((d_a, s_p)))
        for d_b in dyn[i + 1 :]:
            required.add(frozenset((d_a, d_b)))
    if pairs != required:
        missing = sorted(sorted(p) for p in (required - pairs))
        extra = sorted(sorted(p) for p in (pairs - required))
        raise ValueError(f"Task contact graph mismatch: missing={missing[:5]}, extra={extra[:5]}")
    return len(pairs)


def decode_task_forces(
    bindings: Sequence[TaskContactBinding],
    matrices: Mapping[str, Any],
    net_forces: Mapping[str, Any],
    *,
    dynamic_prims: Sequence[str],
    static_prims: Sequence[str],
    contact_threshold_n: float = 0.05,
) -> tuple[dict[str, np.ndarray], dict[tuple[str, str], float], tuple[tuple[str, str, float], ...], dict[str, float]]:
    """Decode validated normal-force matrices with strict 3D closure checking.

    Returns ``(object_pad_forces, pair_forces, contacts, residuals)``.
    """
    dyn = tuple(str(p) for p in dynamic_prims)
    stat = tuple(str(p) for p in static_prims)
    validate_task_contact_graph(bindings, dyn, stat)
    expected_names = {b.name for b in bindings}
    if set(matrices.keys()) != expected_names or set(net_forces.keys()) != expected_names:
        raise RuntimeError(
            "Incomplete task contact sensor inventory; missing channels cannot be zero-filled"
        )

    dyn_set = frozenset(dyn)
    stat_set = frozenset(stat)
    sums: dict[str, np.ndarray] = {p: np.zeros(3, dtype=np.float64) for p in ROBOT_PATHS + dyn}
    scales: dict[str, float] = {p: 0.0 for p in sums}
    pad_map: dict[str, dict[str, float]] = {d: {} for d in dyn}
    pair_forces: dict[tuple[str, str], float] = {}
    contacts: list[tuple[str, str, float]] = []

    for b in bindings:
        mat = np.asarray(matrices[b.name], dtype=np.float64)
        exp_shape = (1, 1, len(b.partners), 3)
        if mat.shape != exp_shape or not np.isfinite(mat).all():
            raise RuntimeError(
                f"Invalid task contact matrix {b.name}: expected {exp_shape}, got {mat.shape}"
            )
        forces = mat[0, 0]
        for partner, vec in zip(b.partners, forces, strict=True):
            mag = float(np.linalg.norm(vec))
            sums[b.source] += vec
            scales[b.source] += mag
            if partner in sums:
                sums[partner] -= vec
                scales[partner] += mag
            if b.source in ROBOT_PATHS and partner in dyn_set:
                pad_map[partner][contact_label(b.source)] = mag
            if b.source in dyn_set and (partner in stat_set or partner in dyn_set):
                pair_forces[(b.source, partner)] = mag
            if mag >= float(contact_threshold_n):
                src_lbl = _task_contact_label(b.source, dyn_set, stat_set)
                dst_lbl = _task_contact_label(partner, dyn_set, stat_set)
                if b.source in ROBOT_PATHS:
                    contacts.append((src_lbl, dst_lbl, mag))
                if partner in ROBOT_PATHS:
                    contacts.append((dst_lbl, src_lbl, mag))
                if b.source in dyn_set and (partner in dyn_set or partner in stat_set):
                    contacts.append((src_lbl, dst_lbl, mag))

    residuals: dict[str, float] = {}
    for b in bindings:
        net = np.asarray(net_forces[b.name], dtype=np.float64)
        if net.shape != (1, 1, 3) or not np.isfinite(net).all():
            raise RuntimeError(f"Invalid net normal force channel: {b.name}")
        res = float(np.linalg.norm(net[0, 0] - sums[b.source]))
        residuals[b.source] = res
        tol = 1e-4 + 1e-5 * scales[b.source]
        if res > tol:
            raise RuntimeError(
                f"Uncovered/inconsistent task contact force on {b.source}: "
                f"residual={res:.6e} N > tolerance={tol:.6e} N"
            )

    object_pad_forces = {
        d: np.array(
            [
                [pad_map[d]["left/gripper"], pad_map[d]["left/jaw"]],
                [pad_map[d]["right/gripper"], pad_map[d]["right/jaw"]],
            ],
            dtype=np.float64,
        )
        for d in dyn
    }
    return object_pad_forces, pair_forces, tuple(contacts), residuals


def exact_task_contact_frames_batched_ov_physx(
    scene: Any,
    active_indices: Sequence[int],
    bindings: Sequence[TaskContactBinding],
    *,
    dynamic_prims: Sequence[str],
    static_prims: Sequence[str],
    num_envs: int | None = None,
) -> dict[int, tuple[dict[str, np.ndarray], dict[tuple[str, str], float], tuple[tuple[str, str, float], ...], dict[str, float]]]:
    """Decode batched OVPhysX contact force matrices for multi-object rigid tasks."""
    from bimanual_so101.sim import contact_bridge

    if not active_indices:
        return {}
    n_envs = int(num_envs if num_envs is not None else len(scene.env_prim_paths))
    env_paths = [str(p) for p in scene.env_prim_paths]
    if len(env_paths) != n_envs:
        raise RuntimeError(f"Expected {n_envs} env_prim_paths, got {len(env_paths)}")

    per_binding: dict[str, tuple[TaskContactBinding, np.ndarray, np.ndarray, list[str], list[list[str]]]] = {}
    for b in bindings:
        sensor = scene[b.name]
        cv = sensor.contact_view
        if cv is None:
            raise RuntimeError(f"Missing OVPhysX contact_view for {b.name}")
        if hasattr(cv, "sensing_type"):
            raise RuntimeError(f"Expected OVPhysX contact view for {b.name}, got Newton ContactView")
        if int(sensor.num_sensors) != 1:
            raise RuntimeError(f"Unexpected sensor cardinality for {b.name}: {sensor.num_sensors} != 1")
        sensor_paths = [str(p) for p in list(cv.sensor_paths)]
        if len(sensor_paths) != n_envs:
            raise RuntimeError(f"Unexpected sensor_paths length for {b.name}: {len(sensor_paths)} != {n_envs}")
        raw_filters = list(cv.filter_paths)
        if raw_filters and isinstance(raw_filters[0], (list, tuple)):
            filter_paths_per_env = [[str(x) for x in list(row)] for row in raw_filters]
            if len(filter_paths_per_env) != n_envs:
                raise RuntimeError(f"Unexpected filter_paths len for {b.name}: {len(filter_paths_per_env)} != {n_envs}")
        else:
            flat_filters = [str(x) for x in raw_filters]
            filter_paths_per_env = [flat_filters] * n_envs

        sd = sensor.data
        mat_all = np.asarray(contact_bridge.native_numpy(sd.normal_force_matrix_w))
        net_all = np.asarray(contact_bridge.native_numpy(sd.net_normal_forces_w))
        n_partners = len(b.partners)
        if mat_all.ndim == 3 and mat_all.shape == (n_envs, n_partners, 3):
            mat_all = mat_all[:, None, :, :]
        if mat_all.shape != (n_envs, 1, n_partners, 3) or not np.isfinite(mat_all).all():
            raise RuntimeError(f"Invalid batched normal_force_matrix_w for {b.name}: {mat_all.shape}")
        if net_all.ndim == 2 and net_all.shape == (n_envs, 3):
            net_all = net_all[:, None, :]
        if net_all.shape != (n_envs, 1, 3) or not np.isfinite(net_all).all():
            raise RuntimeError(f"Invalid batched net_normal_forces_w for {b.name}: {net_all.shape}")
        per_binding[b.name] = (b, mat_all, net_all, sensor_paths, filter_paths_per_env)

    out = {}
    for env_i in active_indices:
        ei = int(env_i)
        env_path = env_paths[ei]
        matrices: dict[str, Any] = {}
        net: dict[str, Any] = {}
        for b in bindings:
            _, mat_all, net_all, sensor_paths, filter_paths_per_env = per_binding[b.name]
            expected_src = f"{env_path}/{b.source}"
            if sensor_paths[ei] != expected_src:
                raise RuntimeError(
                    f"Unexpected OVPhysX source identity for {b.name} env={ei}: {sensor_paths[ei]!r} != {expected_src!r}"
                )
            matrices[b.name] = contact_bridge.reorder_matrix(b, mat_all[ei : ei + 1], filter_paths_per_env[ei], env_path)
            net[b.name] = net_all[ei : ei + 1]
        out[ei] = decode_task_forces(
            bindings,
            matrices,
            net,
            dynamic_prims=dynamic_prims,
            static_prims=static_prims,
        )
    return out


# ---------------------------------------------------------------------------
# Camera preset & custom-pose validation helpers (pure CPU)
# ---------------------------------------------------------------------------


def load_camera_presets_library(path: Path | None = None) -> dict[str, Any]:
    """Load shared camera presets from ``configs/camera_presets_library.json``."""
    target = CAMERA_PRESETS_LIBRARY_PATH if path is None else Path(path)
    doc = json.loads(target.read_text(encoding="utf-8"))
    presets = doc.get("presets")
    if not isinstance(presets, Mapping) or not presets:
        raise ValueError(f"Camera presets library missing non-empty 'presets': {target}")
    return dict(presets)


def validate_camera_customization(
    *,
    resolution_hw: Sequence[int],
    overview_camera_preset: str | None = None,
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[tuple[int, int], dict[str, Any] | None, dict[str, dict[str, Any]]]:
    """Validate camera resolution, preset name, and optional custom pose overrides."""
    if len(resolution_hw) != 2:
        raise ValueError(f"resolution_hw must have 2 elements (H, W), got {resolution_hw!r}")
    h, w = resolution_hw[0], resolution_hw[1]
    if type(h) is not int or type(w) is not int:
        raise ValueError(f"resolution_hw entries must be strict ints, got {resolution_hw!r}")
    if not (32 <= h <= 1024 and 32 <= w <= 1024 and h % 2 == 0 and w % 2 == 0):
        raise ValueError(f"resolution_hw must be even ints in [32, 1024], got {(h, w)!r}")

    ov_preset_spec: dict[str, Any] | None = None
    if overview_camera_preset is not None:
        lib = load_camera_presets_library()
        if overview_camera_preset not in lib:
            raise ValueError(
                f"Unknown overview_camera_preset {overview_camera_preset!r}; expected one of {sorted(lib)}"
            )
        ov_preset_spec = dict(lib[overview_camera_preset])
        if ov_preset_spec.get("parent") is not None:
            raise ValueError(
                f"overview_camera_preset {overview_camera_preset!r} is wrist-attached (parent={ov_preset_spec['parent']!r})"
            )

    clean_poses: dict[str, dict[str, Any]] = {}
    for cam_name, spec in (custom_camera_poses or {}).items():
        if cam_name not in M16_CAMERA_KEYS:
            raise ValueError(f"Unknown custom camera {cam_name!r}; expected subset of {M16_CAMERA_KEYS}")
        if not isinstance(spec, Mapping):
            raise ValueError(f"custom_camera_poses[{cam_name!r}] must be a mapping")
        allowed_keys = {"pos_m", "rot_xyzw", "convention", "focal_length_mm"}
        unknown = sorted(set(spec.keys()) - allowed_keys)
        if unknown:
            raise ValueError(f"Unknown keys in custom_camera_poses[{cam_name!r}]: {unknown}")
        entry: dict[str, Any] = {}
        if "pos_m" in spec:
            pos = spec["pos_m"]
            if not isinstance(pos, (list, tuple)) or len(pos) != 3 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in pos
            ):
                raise ValueError(f"custom_camera_poses[{cam_name!r}].pos_m must be 3 finite numbers")
            entry["pos_m"] = tuple(float(v) for v in pos)
        if "rot_xyzw" in spec:
            rot = spec["rot_xyzw"]
            if not isinstance(rot, (list, tuple)) or len(rot) != 4 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in rot
            ):
                raise ValueError(f"custom_camera_poses[{cam_name!r}].rot_xyzw must be 4 finite numbers")
            arr = np.asarray(rot, dtype=np.float64)
            norm = float(np.linalg.norm(arr))
            if not math.isclose(norm, 1.0, abs_tol=1e-3):
                raise ValueError(f"custom_camera_poses[{cam_name!r}].rot_xyzw must be unit norm, got {norm:.6f}")
            entry["rot_xyzw"] = tuple(float(v / norm) for v in arr)
        if "convention" in spec:
            conv = str(spec["convention"])
            if conv not in _VALID_CAMERA_CONVENTIONS:
                raise ValueError(f"custom_camera_poses[{cam_name!r}].convention invalid: {conv!r}")
            entry["convention"] = conv
        if "focal_length_mm" in spec:
            fl = spec["focal_length_mm"]
            if isinstance(fl, bool) or not isinstance(fl, (int, float)) or not math.isfinite(float(fl)) or float(fl) <= 0.0:
                raise ValueError(f"custom_camera_poses[{cam_name!r}].focal_length_mm must be positive finite")
            entry["focal_length_mm"] = float(fl)
        clean_poses[cam_name] = entry
    return (h, w), ov_preset_spec, clean_poses


# ---------------------------------------------------------------------------
# Internal Isaac Lab 3.1 scene construction helpers (CPU-safe)
# ---------------------------------------------------------------------------


def _build_task_arm_cfg(
    side: str,
    *,
    motor_profile_name: str,
    arm_layout_preset: str,
    home_pose_preset: str,
    robot_usd_path: str | Path | None = None,
    allow_cond_m_hazard: bool = False,
) -> Any:
    from bimanual_so101.sim.so101_articulation import SINGLE_ARM_JOINT_NAMES, build_so101_articulation_cfg

    if motor_profile_name not in MOTOR_EQUIVALENCE_PROFILES:
        raise ValueError(f"Unknown motor_profile_name {motor_profile_name!r}")
    profile = MOTOR_EQUIVALENCE_PROFILES[motor_profile_name]
    profile.validate_allowed(allow_cond_m_hazard=allow_cond_m_hazard)
    layout = get_arm_layout(arm_layout_preset)
    q_home_2x6 = home_pose_q_2x6(home_pose_preset)
    q_home = q_home_2x6[0] if side == "left" else q_home_2x6[1]
    pos = layout.left_pos_m if side == "left" else layout.right_pos_m
    rot = layout.left_rot_xyzw if side == "left" else layout.right_rot_xyzw
    prim_name = "Left_Robot" if side == "left" else "Right_Robot"
    usd_path = resolve_robot_usd_path(robot_usd_path, must_exist=False)
    arm_cfg = build_so101_articulation_cfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        pos=pos,
        rot_xyzw=rot,
        ordering="mjwarp" if profile.physics_backend != "ov_physx" else "physx",
        init_joint_pos=dict(zip(SINGLE_ARM_JOINT_NAMES, [float(v) for v in q_home], strict=True)),
        usd_path=usd_path,
    )
    arm_cfg.spawn.func = "bimanual_so101.sim.newton_runtime:spawn_m16_so101_usd"
    actuator = arm_cfg.actuators.get("servos")
    if actuator is not None:
        if profile.dry_friction_override is not None:
            actuator.friction = float(profile.dry_friction_override)
            actuator.dynamic_friction = float(profile.dry_friction_override)
        if profile.viscous_damping_override is not None:
            actuator.viscous_friction = float(profile.viscous_damping_override)
        if profile.armature_override is not None:
            actuator.armature = float(profile.armature_override)
    return arm_cfg


def _make_kinematic_cuboid_cfg(
    prim_path: str,
    size_xyz: tuple[float, float, float],
    pos_xyz: tuple[float, float, float],
    rgb: tuple[float, float, float],
    *,
    roughness: float = 0.6,
    static_friction: float = 0.7,
    dynamic_friction: float = 0.6,
) -> Any:
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
    from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg

    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim.CuboidCfg(
            size=tuple(float(v) for v in size_xyz),
            rigid_props=[
                UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                PhysxRigidBodyCfg(disable_gravity=True),
            ],
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            physics_material=sim.RigidBodyMaterialBaseCfg(
                static_friction=float(static_friction),
                dynamic_friction=float(dynamic_friction),
                restitution=0.0,
            ),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=tuple(float(v) for v in rgb), roughness=float(roughness)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(float(v) for v in pos_xyz),
            rot=QUAT_IDENTITY_XYZW,
        ),
    )


def _make_dynamic_cube_cfg(
    prim_path: str,
    edge_m: float,
    mass_kg: float,
    pos_xyz: tuple[float, float, float],
    rgb: tuple[float, float, float],
    *,
    rot_xyzw: tuple[float, float, float, float] = QUAT_IDENTITY_XYZW,
    roughness: float = 0.35,
    friction: float = 0.9,
) -> Any:
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim.schemas import MassCfg, UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
    from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg

    e = float(edge_m)
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim.CuboidCfg(
            size=(e, e, e),
            activate_contact_sensors=True,
            rigid_props=[
                UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                PhysxRigidBodyCfg(disable_gravity=False),
            ],
            mass_props=MassCfg(mass=float(mass_kg)),
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            physics_material=sim.RigidBodyMaterialBaseCfg(
                static_friction=float(friction),
                dynamic_friction=float(friction),
                restitution=0.0,
            ),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=tuple(float(v) for v in rgb), roughness=float(roughness)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(float(v) for v in pos_xyz),
            rot=tuple(float(v) for v in rot_xyzw),
        ),
    )


def _attach_lighting_and_layout(fields: dict[str, Any], *, environment_profile: str, arm_layout_preset: str) -> None:
    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg
    from bimanual_so101.sim.newton_runtime import _load_clutter_data, _make_panel_cfg

    if environment_profile == ENV_PROFILE_HYBRID_LEGACY_OVERHEAD:
        fields["light"] = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim.DomeLightCfg(
                intensity=float(HISTORICAL_M8B_DOME_INTENSITY),
                color=tuple(float(v) for v in HISTORICAL_M8B_DOME_COLOR_RGB),
            ),
        )
    else:
        data = _load_clutter_data()
        fields["room_ceiling_light"] = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/ClutteredRoom/CeilingLight",
            spawn=sim.DiskLightCfg(intensity=3600.0, radius=1.0, color=(1.0, 0.98, 0.95)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 1.98), rot=QUAT_IDENTITY_XYZW),
        )
        fields["room_fill_light"] = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/ClutteredRoom/FillLight",
            spawn=sim.SphereLightCfg(intensity=1800.0, radius=0.35, color=(0.94, 0.97, 1.0)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.75, 0.65, 1.45), rot=QUAT_IDENTITY_XYZW),
        )
        fields["light"] = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim.DomeLightCfg(
                intensity=float(data["dome_light_intensity"]),
                color=tuple(float(v) for v in data["dome_light_mode_neutral_rgb"]),
            ),
        )
        for panel_name, pos, size, rgb in data.get("panels", []):
            fields[str(panel_name)] = _make_panel_cfg(str(panel_name), pos, size, rgb)

    layout = get_arm_layout(arm_layout_preset)
    if layout.shoulder_pedestal_left_pos_m is not None and layout.shoulder_pedestal_size_m is not None:
        fields["shoulder_pedestal_left"] = _make_kinematic_cuboid_cfg(
            "{ENV_REGEX_NS}/ShoulderPedestalLeft",
            layout.shoulder_pedestal_size_m,
            layout.shoulder_pedestal_left_pos_m,
            (0.25, 0.25, 0.25),
        )
    if layout.shoulder_pedestal_right_pos_m is not None and layout.shoulder_pedestal_size_m is not None:
        fields["shoulder_pedestal_right"] = _make_kinematic_cuboid_cfg(
            "{ENV_REGEX_NS}/ShoulderPedestalRight",
            layout.shoulder_pedestal_size_m,
            layout.shoulder_pedestal_right_pos_m,
            (0.25, 0.25, 0.25),
        )


def _apply_camera_cfgs(
    fields: dict[str, Any],
    *,
    contract: Any,
    renderer_variant: str,
    resolution_hw: tuple[int, int],
    ov_preset_spec: dict[str, Any] | None,
    clean_poses: dict[str, dict[str, Any]],
    enable_cameras: bool,
    enable_shadows: bool,
    async_rendering: bool,
) -> dict[str, Any]:
    from bimanual_so101.sim.scene_adapter import build_m16_camera_cfgs

    if not enable_cameras or renderer_variant == "none":
        return {}
    cams = build_m16_camera_cfgs(
        contract.camera_rig,
        renderer_variant=renderer_variant,
        enable_shadows=enable_shadows,
        async_rendering=async_rendering,
    )
    h_out, w_out = int(resolution_hw[0]), int(resolution_hw[1])
    for cam_name, cam_cfg in cams.items():
        cam_cfg.height = h_out
        cam_cfg.width = w_out
        if cam_name == "overview" and ov_preset_spec is not None:
            cam_cfg.offset.pos = tuple(float(v) for v in ov_preset_spec["pos_m"])
            cam_cfg.offset.rot = tuple(
                float(v) for v in wxyz_to_xyzw(tuple(float(x) for x in ov_preset_spec["quat_ros_wxyz"]))
            )
            cam_cfg.offset.convention = str(ov_preset_spec.get("convention", "ros"))
            cam_cfg.spawn.focal_length = float(ov_preset_spec["focal_length_mm"])
            cam_cfg.spawn.horizontal_aperture = float(ov_preset_spec["horizontal_aperture_mm"])
            cam_cfg.spawn.vertical_aperture = float(ov_preset_spec["vertical_aperture_mm"])
            cam_cfg.spawn.clipping_range = tuple(float(v) for v in ov_preset_spec["clipping_range_m"])
        pose_ov = clean_poses.get(cam_name)
        if pose_ov:
            if "pos_m" in pose_ov:
                cam_cfg.offset.pos = pose_ov["pos_m"]
            if "rot_xyzw" in pose_ov:
                cam_cfg.offset.rot = pose_ov["rot_xyzw"]
            if "convention" in pose_ov:
                cam_cfg.offset.convention = pose_ov["convention"]
            if "focal_length_mm" in pose_ov:
                cam_cfg.spawn.focal_length = float(pose_ov["focal_length_mm"])
        fields[cam_name] = cam_cfg
    return cams


def _attach_contact_sensors(fields: dict[str, Any], bindings: Sequence[TaskContactBinding]) -> None:
    from isaaclab.sensors import ContactSensorCfg

    track_pts_names = {
        "contact_left_gripper",
        "contact_left_jaw",
        "contact_right_gripper",
        "contact_right_jaw",
    }
    for b in bindings:
        fields[b.name] = ContactSensorCfg(
            prim_path=b.source_expression,
            filter_prim_paths_expr=list(b.filters),
            update_period=0.0,
            force_threshold=0.0,
            max_contact_data_count_per_prim=256,
            track_friction_forces=True,
            track_contact_points=(b.name in track_pts_names),
        )


def _yaw_deg_to_xyzw(yaw_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return (0.0, 0.0, math.sin(half), math.cos(half))


def build_task_native_scene_cfg(
    task_id: str,
    *,
    physics_backend: str = "ov_physx",
    renderer_variant: str = "ovrtx_pathtraced",
    motor_profile_name: str = "ov_physx_fallback",
    num_envs: int = 1,
    enable_cameras: bool = True,
    enable_contacts: bool = True,
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    arm_layout_preset: str = "tabletop_parallel_v1",
    home_pose_preset: str = "folded_home_v1",
    resolution_hw: tuple[int, int] = M16_IMAGE_HW,
    overview_camera_preset: str | None = None,
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
    scene_overrides: Mapping[str, Any] | None = None,
    robot_usd_path: str | Path | None = None,
    enable_shadows: bool = True,
    async_rendering: bool = False,
    allow_cond_m_hazard: bool = False,
    contact_capacity: int | None = None,
    constraint_capacity: int | None = None,
    asset_cache_dir: str | Path | None = None,
) -> SimpleNamespace:
    """Build real Isaac Lab 3.1 ``SimulationCfg`` + ``InteractiveSceneCfg`` for rigid tasks (CPU-safe)."""
    if task_id == "cloth_half_fold_v0":
        raise ValueError(
            "Task 'cloth_half_fold_v0' requires deformable cloth physics and CANNOT use rigid "
            "build_task_native_scene_cfg(). Call build_cloth_conditional_scene_blueprint() explicitly."
        )
    if task_id == "bimanual_cloth_fold_v1":
        raise ValueError(
            "Task 'bimanual_cloth_fold_v1' requires deformable cloth physics and CANNOT use rigid "
            "build_task_native_scene_cfg(). Call build_bimanual_cloth_deformable_scene_blueprint() explicitly."
        )
    if task_id == "multicolor_cube_sort_v1":
        from bimanual_so101.sim.scene_multicolor_sort import build_multicolor_sort_native_scene_cfg

        return build_multicolor_sort_native_scene_cfg(
            physics_backend=physics_backend,
            renderer_variant=renderer_variant,
            motor_profile_name=motor_profile_name,
            num_envs=num_envs,
            enable_cameras=enable_cameras,
            enable_contacts=enable_contacts,
            environment_profile=environment_profile,
            arm_layout_preset=arm_layout_preset,
            home_pose_preset=home_pose_preset,
            resolution_hw=resolution_hw,
            overview_camera_preset=overview_camera_preset,
            custom_camera_poses=custom_camera_poses,
            scene_overrides=scene_overrides,
            robot_usd_path=robot_usd_path,
            enable_shadows=enable_shadows,
            async_rendering=async_rendering,
            allow_cond_m_hazard=allow_cond_m_hazard,
            contact_capacity=contact_capacity,
            constraint_capacity=constraint_capacity,
        )
    if task_id == "cooperative_stack_bimanual_supported_v0":
        from bimanual_so101.sim.scene_cooperative_bimanual import build_cooperative_bimanual_stack_native_scene_cfg
        # Physical scene same three objects; distinct task id retained in config.
        cfg = build_cooperative_bimanual_stack_native_scene_cfg(physics_backend=physics_backend,renderer_variant=renderer_variant,motor_profile_name=motor_profile_name,num_envs=num_envs,enable_cameras=enable_cameras,enable_contacts=enable_contacts,environment_profile=environment_profile,arm_layout_preset=arm_layout_preset,home_pose_preset=home_pose_preset,resolution_hw=resolution_hw,overview_camera_preset=overview_camera_preset,custom_camera_poses=custom_camera_poses,scene_overrides=scene_overrides,robot_usd_path=robot_usd_path,enable_shadows=enable_shadows,async_rendering=async_rendering,allow_cond_m_hazard=allow_cond_m_hazard,contact_capacity=contact_capacity,constraint_capacity=constraint_capacity)
        cfg.task_id = task_id
        return cfg
    if task_id == "cooperative_stack_bimanual_v1":
        from bimanual_so101.sim.scene_cooperative_bimanual import (
            build_cooperative_bimanual_stack_native_scene_cfg,
        )

        return build_cooperative_bimanual_stack_native_scene_cfg(
            physics_backend=physics_backend,
            renderer_variant=renderer_variant,
            motor_profile_name=motor_profile_name,
            num_envs=num_envs,
            enable_cameras=enable_cameras,
            enable_contacts=enable_contacts,
            environment_profile=environment_profile,
            arm_layout_preset=arm_layout_preset,
            home_pose_preset=home_pose_preset,
            resolution_hw=resolution_hw,
            overview_camera_preset=overview_camera_preset,
            custom_camera_poses=custom_camera_poses,
            scene_overrides=scene_overrides,
            robot_usd_path=robot_usd_path,
            enable_shadows=enable_shadows,
            async_rendering=async_rendering,
            allow_cond_m_hazard=allow_cond_m_hazard,
            contact_capacity=contact_capacity,
            constraint_capacity=constraint_capacity,
        )
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    res_hw, ov_preset_spec, clean_poses = validate_camera_customization(
        resolution_hw=resolution_hw,
        overview_camera_preset=overview_camera_preset,
        custom_camera_poses=custom_camera_poses,
    )
    if motor_profile_name not in MOTOR_EQUIVALENCE_PROFILES:
        raise ValueError(f"Unknown motor_profile_name {motor_profile_name!r}")
    profile = MOTOR_EQUIVALENCE_PROFILES[motor_profile_name]
    profile.validate_allowed(allow_cond_m_hazard=allow_cond_m_hazard)
    if profile.physics_backend != physics_backend:
        raise ValueError(
            f"motor_profile_name={motor_profile_name!r} targets backend {profile.physics_backend!r}, "
            f"got physics_backend={physics_backend!r}"
        )

    if task_id == "cube_handover_v1":
        from bimanual_so101.factory.tasks.cube_handover import validate_cube_handover_overrides
        from bimanual_so101.sim.newton_runtime import build_m16_closed_loop_scene_cfg

        clean_ov = validate_cube_handover_overrides(scene_overrides)
        is_canon = (
            arm_layout_preset == "tabletop_parallel_v1"
            and home_pose_preset == "folded_home_v1"
            and res_hw == M16_IMAGE_HW
            and ov_preset_spec is None
            and not clean_poses
            and not clean_ov
            and environment_profile == ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
        )
        ns = build_m16_closed_loop_scene_cfg(
            physics_backend=physics_backend,
            renderer_variant=renderer_variant,
            motor_profile_name=motor_profile_name,
            num_envs=int(num_envs),
            enable_cameras=enable_cameras,
            enable_contacts=enable_contacts,
            environment_profile=environment_profile,
            robot_usd_path=robot_usd_path,
            async_rendering=async_rendering,
            allow_cond_m_hazard=allow_cond_m_hazard,
        )
        if not is_canon:
            # Apply validated customizations cleanly onto a non-canonical scene clone.
            h_out, w_out = res_hw
            for cam_name in M16_CAMERA_KEYS:
                cam_cfg = getattr(ns.scene, cam_name, None)
                if cam_cfg is None:
                    continue
                cam_cfg.height = h_out
                cam_cfg.width = w_out
                if cam_name == "overview" and ov_preset_spec is not None:
                    cam_cfg.offset.pos = tuple(float(v) for v in ov_preset_spec["pos_m"])
                    cam_cfg.offset.rot = tuple(
                        float(v) for v in wxyz_to_xyzw(tuple(float(x) for x in ov_preset_spec["quat_ros_wxyz"]))
                    )
                    cam_cfg.offset.convention = str(ov_preset_spec.get("convention", "ros"))
                    cam_cfg.spawn.focal_length = float(ov_preset_spec["focal_length_mm"])
                    cam_cfg.spawn.horizontal_aperture = float(ov_preset_spec["horizontal_aperture_mm"])
                    cam_cfg.spawn.vertical_aperture = float(ov_preset_spec["vertical_aperture_mm"])
                    cam_cfg.spawn.clipping_range = tuple(float(v) for v in ov_preset_spec["clipping_range_m"])
                pose_ov = clean_poses.get(cam_name)
                if pose_ov:
                    if "pos_m" in pose_ov:
                        cam_cfg.offset.pos = pose_ov["pos_m"]
                    if "rot_xyzw" in pose_ov:
                        cam_cfg.offset.rot = pose_ov["rot_xyzw"]
                    if "convention" in pose_ov:
                        cam_cfg.offset.convention = pose_ov["convention"]
                    if "focal_length_mm" in pose_ov:
                        cam_cfg.spawn.focal_length = float(pose_ov["focal_length_mm"])
            from bimanual_so101.sim.so101_articulation import SINGLE_ARM_JOINT_NAMES

            layout = get_arm_layout(arm_layout_preset)
            ns.scene.left_arm.init_state.pos = layout.left_pos_m
            ns.scene.left_arm.init_state.rot = layout.left_rot_xyzw
            ns.scene.right_arm.init_state.pos = layout.right_pos_m
            ns.scene.right_arm.init_state.rot = layout.right_rot_xyzw
            q_hp = home_pose_q_2x6(home_pose_preset)
            ns.scene.left_arm.init_state.joint_pos = dict(zip(SINGLE_ARM_JOINT_NAMES, [float(v) for v in q_hp[0]], strict=True))
            ns.scene.right_arm.init_state.joint_pos = dict(zip(SINGLE_ARM_JOINT_NAMES, [float(v) for v in q_hp[1]], strict=True))
            if "cube_xy_usd" in clean_ov:
                cx, cy = clean_ov["cube_xy_usd"]
                ns.scene.cube.init_state.pos = (float(cx), float(cy), 0.025)
            if "cube_yaw_deg" in clean_ov:
                ns.scene.cube.init_state.rot = _yaw_deg_to_xyzw(clean_ov["cube_yaw_deg"])
        ns.task_id = "cube_handover_v1"
        ns.canonical_qualified = bool(is_canon)
        ns.arm_layout_preset = arm_layout_preset
        ns.home_pose_preset = home_pose_preset
        ns.resolution_hw = res_hw
        ns.overview_camera_preset = overview_camera_preset
        ns.applied_overrides = clean_ov
        ns.dynamic_prims = ("Cube",)
        ns.static_prims = ("Table", "BinFloor", "BinLeftWall", "BinRightWall", "BinFrontWall", "BinBackWall")
        ns.object_attr_map = {"Cube": "cube"}
        return ns

    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.utils import configclass
    from bimanual_so101.sim.presets import build_physics_cfg
    from bimanual_so101.sim.solver_guards import DEFAULT_CONSTRAINT_CAPACITY, DEFAULT_CONTACT_CAPACITY

    contract = build_contract_for_profile(environment_profile)
    fields: dict[str, Any] = {
        "__annotations__": {},
        "left_arm": _build_task_arm_cfg(
            "left",
            motor_profile_name=motor_profile_name,
            arm_layout_preset=arm_layout_preset,
            home_pose_preset=home_pose_preset,
            robot_usd_path=robot_usd_path,
            allow_cond_m_hazard=allow_cond_m_hazard,
        ),
        "right_arm": _build_task_arm_cfg(
            "right",
            motor_profile_name=motor_profile_name,
            arm_layout_preset=arm_layout_preset,
            home_pose_preset=home_pose_preset,
            robot_usd_path=robot_usd_path,
            allow_cond_m_hazard=allow_cond_m_hazard,
        ),
        "table": _make_kinematic_cuboid_cfg(
            "{ENV_REGEX_NS}/Table",
            TABLE_BOX.size,
            TABLE_BOX.position,
            TABLE_BOX.color_rgb,
            roughness=0.6,
        ),
    }
    _attach_lighting_and_layout(fields, environment_profile=environment_profile, arm_layout_preset=arm_layout_preset)

    if task_id == "cube_stack_v1":
        from bimanual_so101.factory.tasks.cube_stack import (
            NOMINAL_BASE_BLOCK_XY_USD,
            NOMINAL_TOP_CUBE_XY_USD,
            validate_cube_stack_overrides,
        )

        clean_ov = validate_cube_stack_overrides(scene_overrides)
        top_xy = tuple(clean_ov.get("cube_xy_usd", NOMINAL_TOP_CUBE_XY_USD))
        base_xy = tuple(clean_ov.get("base_block_xy_usd", NOMINAL_BASE_BLOCK_XY_USD))
        yaw_deg = float(clean_ov.get("cube_yaw_deg", 0.0))
        fields["red_cube"] = _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/RedCube",
            CUBE_EDGE_M,
            CUBE_MASS_KG,
            (float(top_xy[0]), float(top_xy[1]), 0.020),
            (0.80, 0.10, 0.10),
            rot_xyzw=_yaw_deg_to_xyzw(yaw_deg),
        )
        fields["blue_base_block"] = _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/BlueBaseBlock",
            CUBE_EDGE_M,
            0.070,
            (float(base_xy[0]), float(base_xy[1]), 0.020),
            (0.14, 0.36, 0.86),
        )
        dynamic_prims = CUBE_STACK_DYNAMIC_PRIMS
        static_prims = CUBE_STACK_STATIC_PRIMS
        object_attr_map = dict(CUBE_STACK_OBJECT_ATTR_MAP)
        cls_name = "CubeStackSceneCfg"
    elif task_id == "cooperative_stack_native_v0":
        from bimanual_so101.factory.tasks.cooperative_stack_native import (
            COOPERATIVE_STACK_NOMINAL_LEFT_CUBE_XY_USD,
            COOPERATIVE_STACK_NOMINAL_RIGHT_CUBE_XY_USD,
            COOPERATIVE_STACK_NOMINAL_TARGET_XY_USD,
            validate_cooperative_overrides,
        )

        clean_ov = validate_cooperative_overrides(scene_overrides)
        left_xy = tuple(clean_ov.get("left_cube_xy_usd", COOPERATIVE_STACK_NOMINAL_LEFT_CUBE_XY_USD))
        right_xy = tuple(clean_ov.get("right_cube_xy_usd", COOPERATIVE_STACK_NOMINAL_RIGHT_CUBE_XY_USD))
        left_yaw_deg = float(clean_ov.get("left_cube_yaw_deg", 0.0))
        right_yaw_deg = float(clean_ov.get("right_cube_yaw_deg", 0.0))
        stack_target_xy = tuple(clean_ov.get("stack_target_xy_usd", COOPERATIVE_STACK_NOMINAL_TARGET_XY_USD))
        fields["red_cube"] = _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/RedCube",
            CUBE_EDGE_M,
            CUBE_MASS_KG,
            (float(left_xy[0]), float(left_xy[1]), 0.020),
            (0.80, 0.10, 0.10),
            rot_xyzw=_yaw_deg_to_xyzw(left_yaw_deg),
        )
        fields["blue_base_block"] = _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/BlueBaseBlock",
            CUBE_EDGE_M,
            0.070,
            (float(right_xy[0]), float(right_xy[1]), 0.020),
            (0.14, 0.36, 0.86),
            rot_xyzw=_yaw_deg_to_xyzw(right_yaw_deg),
        )
        dynamic_prims = COOPERATIVE_STACK_DYNAMIC_PRIMS
        static_prims = COOPERATIVE_STACK_STATIC_PRIMS
        object_attr_map = dict(COOPERATIVE_STACK_OBJECT_ATTR_MAP)
        cls_name = "CooperativeStackSceneCfg"
    elif task_id == "bimanual_cube_sort_v1":
        from bimanual_so101.factory.tasks.bimanual_cube_sort import validate_bimanual_sort_overrides

        clean_ov = validate_bimanual_sort_overrides(scene_overrides)
        l_cube_xy = tuple(clean_ov.get("left_cube_xy_usd", BIMANUAL_SORT_LEFT_CUBE_NOMINAL_XY))
        r_cube_xy = tuple(clean_ov.get("right_cube_xy_usd", BIMANUAL_SORT_RIGHT_CUBE_NOMINAL_XY))
        l_pad_xy = tuple(clean_ov.get("left_pad_xy_usd", BIMANUAL_SORT_LEFT_PAD_NOMINAL_XY))
        r_pad_xy = tuple(clean_ov.get("right_pad_xy_usd", BIMANUAL_SORT_RIGHT_PAD_NOMINAL_XY))
        l_yaw = float(clean_ov.get("left_cube_yaw_deg", 0.0))
        r_yaw = float(clean_ov.get("right_cube_yaw_deg", 0.0))
        pad_hz = 0.5 * BIMANUAL_SORT_PAD_SIZE_XYZ_M[2]
        fields["left_target_pad"] = _make_kinematic_cuboid_cfg(
            "{ENV_REGEX_NS}/LeftTargetPad",
            BIMANUAL_SORT_PAD_SIZE_XYZ_M,
            (float(l_pad_xy[0]), float(l_pad_xy[1]), pad_hz),
            (0.65, 0.22, 0.22),
            roughness=0.65,
            static_friction=0.9,
            dynamic_friction=0.9,
        )
        fields["right_target_pad"] = _make_kinematic_cuboid_cfg(
            "{ENV_REGEX_NS}/RightTargetPad",
            BIMANUAL_SORT_PAD_SIZE_XYZ_M,
            (float(r_pad_xy[0]), float(r_pad_xy[1]), pad_hz),
            (0.20, 0.38, 0.68),
            roughness=0.65,
            static_friction=0.9,
            dynamic_friction=0.9,
        )
        fields["red_cube_left"] = _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/RedCubeLeft",
            CUBE_EDGE_M,
            CUBE_MASS_KG,
            (float(l_cube_xy[0]), float(l_cube_xy[1]), 0.020),
            (0.80, 0.10, 0.10),
            rot_xyzw=_yaw_deg_to_xyzw(l_yaw),
        )
        fields["blue_cube_right"] = _make_dynamic_cube_cfg(
            "{ENV_REGEX_NS}/BlueCubeRight",
            CUBE_EDGE_M,
            CUBE_MASS_KG,
            (float(r_cube_xy[0]), float(r_cube_xy[1]), 0.020),
            (0.14, 0.36, 0.86),
            rot_xyzw=_yaw_deg_to_xyzw(r_yaw),
        )
        dynamic_prims = BIMANUAL_SORT_DYNAMIC_PRIMS
        static_prims = BIMANUAL_SORT_STATIC_PRIMS
        object_attr_map = dict(BIMANUAL_SORT_OBJECT_ATTR_MAP)
        cls_name = "BimanualCubeSortSceneCfg"
    else:
        raise ValueError(
            f"Unsupported task_id {task_id!r} for rigid native scene builder; "
            "expected one of ('cube_handover_v1', 'cube_stack_v1', 'cooperative_stack_native_v0', "
            "'bimanual_cube_sort_v1', 'multicolor_cube_sort_v1', "
            "'cooperative_stack_bimanual_v1')"
        )

    _apply_camera_cfgs(
        fields,
        contract=contract,
        renderer_variant=renderer_variant,
        resolution_hw=res_hw,
        ov_preset_spec=ov_preset_spec,
        clean_poses=clean_poses,
        enable_cameras=enable_cameras,
        enable_shadows=enable_shadows,
        async_rendering=async_rendering,
    )
    bindings = build_task_contact_bindings(dynamic_prims, static_prims)
    if enable_contacts:
        _attach_contact_sensors(fields, bindings)

    fields["__annotations__"] = {
        k: (type(v) if v is not None else Any) for k, v in fields.items() if k != "__annotations__"
    }
    scene_cls = configclass(type(cls_name, (InteractiveSceneCfg,), fields))
    scene_cfg = scene_cls(num_envs=int(num_envs), env_spacing=4.0)
    physics_cfg = build_physics_cfg(physics_backend)
    if physics_backend == "newton_mjwarp":
        physics_cfg.solver_cfg.nconmax = int(contact_capacity or DEFAULT_CONTACT_CAPACITY)
        physics_cfg.solver_cfg.njmax = int(constraint_capacity or DEFAULT_CONSTRAINT_CAPACITY)
        physics_cfg.debug_mode = True
    sim_cfg = SimulationCfg(
        dt=1.0 / float(M16_PHYSICS_HZ),
        render_interval=M16_DECIMATION if enable_cameras else 1,
        physics=physics_cfg,
    )
    return SimpleNamespace(
        sim=sim_cfg,
        scene=scene_cfg,
        contract=contract,
        motor_profile=profile,
        physics_backend=physics_backend,
        renderer_variant=renderer_variant,
        environment_profile=environment_profile,
        task_id=task_id,
        canonical_qualified=False,
        arm_layout_preset=arm_layout_preset,
        home_pose_preset=home_pose_preset,
        resolution_hw=res_hw,
        overview_camera_preset=overview_camera_preset,
        applied_overrides=clean_ov,
        stack_target_xy_usd=(
            tuple(
                float(v)
                for v in clean_ov.get("stack_target_xy_usd", (-0.04, -0.23))
            )
            if task_id == "cooperative_stack_native_v0"
            else None
        ),
        dynamic_prims=dynamic_prims,
        static_prims=static_prims,
        contact_bindings=bindings,
        object_attr_map=object_attr_map,
    )


# ---------------------------------------------------------------------------
# Isolated conditional cloth CPU-native blueprint (UNQUALIFIED / HOLD)
# ---------------------------------------------------------------------------


def build_cloth_conditional_scene_blueprint(**kwargs) -> SimpleNamespace:
    """Unavailable legacy cloth API: retain rejection, never construct physics or a scene."""
    raise NotImplementedError("EXCLUDED FROM PUBLIC RELEASE: legacy cloth blueprint unavailable")


__all__ = [
    "BIMANUAL_SORT_DYNAMIC_PRIMS",
    "BIMANUAL_SORT_LEFT_CUBE_NOMINAL_XY",
    "BIMANUAL_SORT_LEFT_PAD_NOMINAL_XY",
    "BIMANUAL_SORT_OBJECT_ATTR_MAP",
    "BIMANUAL_SORT_PAD_SIZE_XYZ_M",
    "BIMANUAL_SORT_RIGHT_CUBE_NOMINAL_XY",
    "BIMANUAL_SORT_RIGHT_PAD_NOMINAL_XY",
    "BIMANUAL_SORT_STATIC_PRIMS",
    "CUBE_STACK_DYNAMIC_PRIMS",
    "CUBE_STACK_OBJECT_ATTR_MAP",
    "CUBE_STACK_STATIC_PRIMS",
    "TaskContactBinding",
    "build_cloth_conditional_scene_blueprint",
    "build_task_contact_bindings",
    "build_task_native_scene_cfg",
    "decode_task_forces",
    "exact_task_contact_frames_batched_ov_physx",
    "load_camera_presets_library",
    "validate_camera_customization",
    "validate_task_contact_graph",
]
