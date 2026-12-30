"""Real Isaac Lab 3.1 Newton / OVPhysX / OVRTX closed-loop M16 runtime driver.

Never runs CUDA or initializes Kit at import time. All simulator execution
occurs strictly inside explicit ``launch_simulation(...)`` context managers
invoked behind ``enforce_live_gpu_guards`` + ``acquire_gpu_lock``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.schemas import MassCfg, UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
from isaaclab.sim.utils import clone as clone_spawner
from isaaclab.sim.utils import get_current_stage
from isaaclab.utils import configclass

from .so101_articulation import (
    SINGLE_ARM_JOINT_NAMES,
    build_so101_articulation_cfg,
    spawn_so101_usd,
)
from .presets import build_physics_cfg
from .bimanual_scene_cfg import SO101BimanualSceneCfg
from bimanual_so101.core.geometry import ARM_LAYOUTS
from bimanual_so101.core.quaternions import QUAT_IDENTITY_XYZW, xyzw_to_wxyz

from .scene_adapter import build_m16_camera_cfgs
from .solver_guards import (
    DEFAULT_CONSTRAINT_CAPACITY,
    DEFAULT_CONTACT_CAPACITY,
    EXPECTED_KD,
    EXPECTED_KP,
    GuardViolation,
    UnmaskedSubstepTelemetry,
    check_computed_vs_applied_guard,
    check_contact_closure_and_retention_guard,
    check_prestep_total_torque_guard,
)
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    ENV_PROFILE_M16_EGO,
    FOLDED_HOME_Q_6,
    HISTORICAL_M8B_DOME_COLOR_RGB,
    HISTORICAL_M8B_DOME_INTENSITY,
    M16_CAMERA_KEYS,
    M16_DECIMATION,
    M16_PHYSICS_HZ,
    MOTOR_EQUIVALENCE_PROFILES,
    STRICT_EFFORT_LIMIT_NM,
    build_contract_for_profile,
    from_native_arm_state,
    to_native_arm_targets,
)

from bimanual_so101.core.paths import (
    CLUTTER_GEOMETRY_JSON_PATH as CLUTTER_GEOMETRY_JSON,
    CONFIGS_DIR,
    DEFAULT_ROBOT_USD_FILENAME,
    HEX_PRISM_USDA_PATH as HEX_PRISM_USDA,
    LOCAL_ASSETS_DIR,
    REPO_ROOT,
    resolve_robot_usd_path,
)

MIGRATION_M16_DIR = CONFIGS_DIR
SOURCE_NATIVE_HULLS_USD = LOCAL_ASSETS_DIR / DEFAULT_ROBOT_USD_FILENAME

RENDERER_MODE_LABELS: dict[str, str] = {
    "ovrtx_pathtraced": "RealTimePathTracing",
    "ovrtx_minimal": "Minimal",
    "ovrtx_minimal_full_mdl": "MinimalFullMDL",
    "ovrtx_minimal_diffuse_mdl": "MinimalDiffuseMDL",
    "newton_optix": "NewtonOptix",
    "newton_warp": "NewtonWarp",
}

VALID_RENDER_MODES: tuple[str, ...] = tuple(RENDERER_MODE_LABELS.values())


@dataclass(frozen=True)
class ImageFrameRecord:
    """Single camera frame tagged with mandatory provenance metadata."""

    camera_name: str
    backend: str
    render_mode: str
    rgb_hwc_uint8: np.ndarray
    source_kind: str = "camera_sensor"
    wrist_optical_shift_m: float = 0.0
    diagnostic_only: bool = False

    def validate(self) -> None:
        if self.camera_name not in M16_CAMERA_KEYS:
            raise ValueError(f"Unknown camera {self.camera_name!r}; expected one of {M16_CAMERA_KEYS}")
        if self.source_kind != "camera_sensor":
            raise ValueError(
                f"Parity grading requires source_kind='camera_sensor', got {self.source_kind!r} "
                "(visualizer viewport captures are NOT valid camera sensor parity inputs)."
            )
        if self.render_mode not in VALID_RENDER_MODES:
            raise ValueError(f"Invalid render_mode {self.render_mode!r}; expected one of {VALID_RENDER_MODES}")
        if not self.diagnostic_only and abs(self.wrist_optical_shift_m) > 0.0:
            raise ValueError(
                f"Non-zero wrist_optical_shift_m={self.wrist_optical_shift_m} forbidden outside diagnostic_only=True"
            )


def _ensure_import_path(path: Path) -> None:
    s = str(path)
    if path.is_dir() and s not in sys.path:
        sys.path.insert(0, s)


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "torch"):
        return val.torch.detach().cpu().numpy()
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    if hasattr(val, "numpy"):
        return val.numpy()
    return np.asarray(val)


def _load_clutter_data() -> dict[str, Any]:
    return json.loads(CLUTTER_GEOMETRY_JSON.read_text(encoding="utf-8"))


def _make_panel_cfg(name: str, pos: Sequence[float], size: Sequence[float], rgb: Sequence[float]) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/ClutteredRoom/{name}",
        spawn=sim.CuboidCfg(
            size=tuple(float(v) for v in size),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=tuple(float(v) for v in rgb), roughness=0.82),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(float(v) for v in pos), rot=QUAT_IDENTITY_XYZW),
    )


def _make_parked_distractor_cfg(spec: Mapping[str, Any], idx: int, data: Mapping[str, Any]) -> RigidObjectCfg:
    base = data["park_pad_position"]
    size = data["park_pad_size"]
    pos = (
        float(base[0]) + (idx - 2.0) * 0.08,
        float(base[1]),
        float(base[2]) + 0.5 * float(size[2]) + float(spec["rest_z_m"]),
    )
    common = {
        "rigid_props": UsdPhysicsRigidBodyCfg(),
        "mass_props": MassCfg(mass=float(spec["mass_kg"])),
        "collision_props": UsdPhysicsCollisionCfg(collision_enabled=True),
        "visual_material": sim.PreviewSurfaceCfg(
            diffuse_color=tuple(float(v) for v in spec["base_color_rgb"]),
            roughness=0.45,
        ),
    }
    shape = spec["shape"]
    if shape == "cuboid":
        spawn: Any = sim.CuboidCfg(size=tuple(float(v) for v in spec["size_xyz_m"]), **common)
    elif shape == "cylinder":
        spawn = sim.CylinderCfg(radius=float(spec["radius_m"]), height=float(spec["height_m"]), axis="Z", **common)
    elif shape == "hex_prism":
        spawn = sim.UsdFileCfg(usd_path=str(HEX_PRISM_USDA))
    else:
        raise ValueError(f"Unsupported distractor shape: {shape!r}")
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{spec['slot_name']}",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=QUAT_IDENTITY_XYZW),
    )


M16_CAMERA_SPECS_JSON = MIGRATION_M16_DIR / "camera_specs.json"
_BASE_CAMERA_MOUNT_TRANSLATE_M = (-0.0039141791838348955, 0.025696293891666135, -0.029035789536837282)


@clone_spawner
def spawn_m16_so101_usd(
    prim_path: str,
    cfg: sim.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Spawn M16 SO-101 USD and shift visual-only ``camera_mount`` by ``mount_offset_gripper_m``.

    Matches Project 1 ``camera_recorder.py:1228`` (purely visual prim; zero collision schemas,
    zero optical camera shift at ``0.0 m``). Idempotent via non-session base check.
    """
    prim = spawn_so101_usd(prim_path, cfg, translation, orientation, **kwargs)
    if M16_CAMERA_SPECS_JSON.is_file():
        specs = json.loads(M16_CAMERA_SPECS_JSON.read_text(encoding="utf-8"))
        side_key = "right_wrist" if "Right_Robot" in prim_path else "left_wrist"
        mount_off = specs.get(side_key, {}).get("mount_offset_gripper_m")
        if mount_off is not None and any(abs(float(v)) > 1e-12 for v in mount_off):
            from pxr import Gf, Usd

            stage = get_current_stage()
            cm_prim = stage.GetPrimAtPath(f"{prim_path}/gripper/visuals/camera_mount")
            if cm_prim and cm_prim.IsValid():
                t_attr = cm_prim.GetAttribute("xformOp:translate")
                if t_attr and t_attr.IsValid():
                    cur_t = t_attr.Get(Usd.TimeCode.Default())
                    if cur_t is not None:
                        base_arr = np.asarray(_BASE_CAMERA_MOUNT_TRANSLATE_M, dtype=np.float64)
                        cur_arr = np.asarray([float(cur_t[0]), float(cur_t[1]), float(cur_t[2])], dtype=np.float64)
                        off_arr = np.asarray([float(v) for v in mount_off], dtype=np.float64)
                        # Only shift if still near unshifted base (avoid double-shifting).
                        if float(np.linalg.norm(cur_arr - base_arr)) < 1e-5:
                            new_arr = base_arr + off_arr
                            t_attr.Set(Gf.Vec3d(float(new_arr[0]), float(new_arr[1]), float(new_arr[2])))
    return prim


def _exact_contact_frames_any_backend(scene: Any) -> tuple[Any, Any, Any, Any]:
    """Decode full-path contact force matrices on Newton ContactView or OVPhysX ContactBinding."""
    from . import contact_bridge
    from bimanual_so101.core.contact_bindings import BINDINGS, decode_forces

    first_cv = scene[BINDINGS[0].name].contact_view
    if hasattr(first_cv, "sensing_type"):
        return contact_bridge.exact_contact_frames(scene)

    matrices: dict[str, Any] = {}
    net: dict[str, Any] = {}
    env_path = str(scene.env_prim_paths[0])
    for b in BINDINGS:
        sensor = scene[b.name]
        cv = sensor.contact_view
        if cv is None or sensor.num_sensors != 1:
            raise RuntimeError(f"Unexpected OVPhysX contact binding/cardinality for {b.name}")
        sensor_paths = list(cv.sensor_paths)
        if sensor_paths != [f"{env_path}/{b.source}"]:
            raise RuntimeError(f"Unexpected OVPhysX source identity for {b.name}: {sensor_paths}")
        raw_filters = list(cv.filter_paths)
        actual_paths = (
            list(raw_filters[0]) if raw_filters and isinstance(raw_filters[0], (list, tuple)) else raw_filters
        )
        sd = sensor.data
        matrices[b.name] = contact_bridge.reorder_matrix(
            b, contact_bridge.native_numpy(sd.normal_force_matrix_w), actual_paths, env_path
        )
        net[b.name] = contact_bridge.native_numpy(sd.net_normal_forces_w)
    return decode_forces(matrices, net)


def _build_m16_arm_cfg(
    side: str,
    motor_profile_name: str,
    *,
    allow_cond_m_hazard: bool = False,
    robot_usd_path: str | Path | None = None,
) -> ArticulationCfg:
    profile = MOTOR_EQUIVALENCE_PROFILES[motor_profile_name]
    profile.validate_allowed(allow_cond_m_hazard=allow_cond_m_hazard)
    layout = ARM_LAYOUTS["tabletop_parallel_v1"]
    pos = layout.left_pos_m if side == "left" else layout.right_pos_m
    rot = layout.left_rot_xyzw if side == "left" else layout.right_rot_xyzw
    prim_name = "Left_Robot" if side == "left" else "Right_Robot"
    usd_path = resolve_robot_usd_path(robot_usd_path, must_exist=False)
    arm_cfg = build_so101_articulation_cfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        pos=pos,
        rot_xyzw=rot,
        ordering="mjwarp" if profile.physics_backend != "ov_physx" else "physx",
        init_joint_pos=dict(zip(SINGLE_ARM_JOINT_NAMES, FOLDED_HOME_Q_6, strict=True)),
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


def build_m16_closed_loop_scene_cfg(
    *,
    physics_backend: str = "newton_mjwarp",
    renderer_variant: str = "ovrtx_pathtraced",
    motor_profile_name: str = "m3_no_passive_damping",
    num_envs: int = 1,
    enable_cameras: bool = True,
    enable_contacts: bool = True,
    diagnostic_only: bool = False,
    diagnostic_wrist_shift_m: float = 0.0,
    async_rendering: bool = False,
    track_contact_points: bool = True,
    allow_cond_m_hazard: bool = False,
    contact_capacity: int = DEFAULT_CONTACT_CAPACITY,
    constraint_capacity: int = DEFAULT_CONSTRAINT_CAPACITY,
    debug_mode: bool = True,
    source_receipt_path: str | Path | None = None,
    environment_profile: str = ENV_PROFILE_M16_EGO,
    robot_usd_path: str | Path | None = None,
) -> SimpleNamespace:
    """Build concrete Lab 3.1 ``SimulationCfg`` + ``InteractiveSceneCfg`` for M16 / hybrid closed-loop runs."""
    if motor_profile_name not in MOTOR_EQUIVALENCE_PROFILES:
        raise ValueError(f"Unknown motor_profile_name {motor_profile_name!r}")
    profile = MOTOR_EQUIVALENCE_PROFILES[motor_profile_name]
    profile.validate_allowed(allow_cond_m_hazard=allow_cond_m_hazard)

    contract = build_contract_for_profile(
        environment_profile,
        diagnostic_only=diagnostic_only,
        diagnostic_wrist_shift_m=diagnostic_wrist_shift_m,
    )
    is_hybrid = environment_profile == ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
    data = _load_clutter_data()

    if is_hybrid:
        # Exact historical M8B open-sky lighting (bimanual_so101.core/scene.py:24-25).
        # Omitting ClutteredRoom ceiling/walls preserves open sky DomeLight illumination.
        fields: dict[str, Any] = {
            "__annotations__": {},
            "left_arm": _build_m16_arm_cfg(
                "left", motor_profile_name, allow_cond_m_hazard=allow_cond_m_hazard, robot_usd_path=robot_usd_path
            ),
            "right_arm": _build_m16_arm_cfg(
                "right", motor_profile_name, allow_cond_m_hazard=allow_cond_m_hazard, robot_usd_path=robot_usd_path
            ),
            "key_light": None,
            "room_ceiling_light": None,
            "room_fill_light": None,
            "light": AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim.DomeLightCfg(
                    intensity=float(HISTORICAL_M8B_DOME_INTENSITY),
                    color=tuple(float(v) for v in HISTORICAL_M8B_DOME_COLOR_RGB),
                ),
            ),
        }
    else:
        fields = {
            "__annotations__": {},
            "left_arm": _build_m16_arm_cfg(
                "left", motor_profile_name, allow_cond_m_hazard=allow_cond_m_hazard, robot_usd_path=robot_usd_path
            ),
            "right_arm": _build_m16_arm_cfg(
                "right", motor_profile_name, allow_cond_m_hazard=allow_cond_m_hazard, robot_usd_path=robot_usd_path
            ),
            "key_light": None,
            "room_ceiling_light": AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/ClutteredRoom/CeilingLight",
                spawn=sim.DiskLightCfg(intensity=3600.0, radius=1.0, color=(1.0, 0.98, 0.95)),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 1.98), rot=QUAT_IDENTITY_XYZW),
            ),
            "room_fill_light": AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/ClutteredRoom/FillLight",
                spawn=sim.SphereLightCfg(intensity=1800.0, radius=0.35, color=(0.94, 0.97, 1.0)),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.75, 0.65, 1.45), rot=QUAT_IDENTITY_XYZW),
            ),
            "light": AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim.DomeLightCfg(
                    intensity=float(data["dome_light_intensity"]),
                    color=tuple(float(v) for v in data["dome_light_mode_neutral_rgb"]),
                ),
            ),
        }
        for panel_name, pos, size, rgb in data.get("panels", []):
            fields[str(panel_name)] = _make_panel_cfg(str(panel_name), pos, size, rgb)

    park_name = str(data["park_pad_name"])
    fields[park_name] = RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{park_name}",
        spawn=sim.CuboidCfg(
            size=tuple(float(v) for v in data["park_pad_size"]),
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.18, 0.18, 0.18)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(float(v) for v in data["park_pad_position"]),
            rot=QUAT_IDENTITY_XYZW,
        ),
    )

    for idx, spec in enumerate(data.get("distractors", [])):
        fields[str(spec["slot_name"])] = _make_parked_distractor_cfg(spec, idx, data)
    if source_receipt_path is not None:
        src_rec = json.loads(Path(source_receipt_path).read_text(encoding="utf-8"))
        if not is_hybrid:
            svdr = src_rec.get("source_visual_dr") or {}
            if "ceiling_intensity" in svdr and fields.get("room_ceiling_light") is not None:
                fields["room_ceiling_light"].spawn.intensity = float(svdr["ceiling_intensity"])
            if "fill_intensity" in svdr and fields.get("room_fill_light") is not None:
                fields["room_fill_light"].spawn.intensity = float(svdr["fill_intensity"])
            if "dome_intensity" in svdr:
                fields["light"].spawn.intensity = float(svdr["dome_intensity"])
            if "light_color_rgb" in svdr:
                fields["light"].spawn.color = tuple(float(v) for v in svdr["light_color_rgb"])
            for panel_key, dr_key in (
                ("room_wall_north", "wall_color_rgb"),
                ("room_wall_south", "wall_color_rgb"),
                ("room_wall_west", "wall_color_rgb"),
                ("room_wall_east", "wall_color_rgb"),
                ("room_floor", "floor_color_rgb"),
                ("room_ceiling", "ceiling_color_rgb"),
                ("room_band_north", "accent_color_rgb"),
                ("room_band_west", "accent_color_rgb"),
                ("room_band_east", "accent_color_rgb"),
            ):
                if panel_key in fields and dr_key in svdr:
                    fields[panel_key].spawn.visual_material.diffuse_color = tuple(float(v) for v in svdr[dr_key])
        placements = (src_rec.get("source_distractor_layout") or {}).get("placements") or []
        for pl in placements:
            slot = str(pl.get("slot_name", ""))
            if slot in fields and isinstance(fields[slot], RigidObjectCfg):
                fields[slot].init_state.pos = tuple(float(v) for v in pl["pos_local_xyz_m"])
                fields[slot].init_state.rot = tuple(float(v) for v in pl["quat_xyzw"])
                if (not is_hybrid) and pl.get("color_rgb") and getattr(
                    fields[slot].spawn, "visual_material", None
                ) is not None:
                    fields[slot].spawn.visual_material.diffuse_color = tuple(float(v) for v in pl["color_rgb"])
    for i in range(4):
        fields[f"distractor_{i}"] = None
    # Match configs/run_parity.py: null shoulder pedestals and legacy contact sensors.
    for legacy_field in (
        "shoulder_pedestal_left",
        "shoulder_pedestal_right",
        "left_fixed_jaw_cube_contact",
        "left_moving_jaw_cube_contact",
        "right_fixed_jaw_cube_contact",
        "right_moving_jaw_cube_contact",
        "cube_table_contact",
        "cube_bin_floor_contact",
        "robot_table_contact",
    ):
        fields[legacy_field] = None

    if enable_cameras and renderer_variant != "none":
        cams = build_m16_camera_cfgs(
            contract.camera_rig,
            renderer_variant=renderer_variant,
            enable_shadows=True,
            async_rendering=async_rendering,
        )
        for cam_name, cam_cfg in cams.items():
            fields[cam_name] = cam_cfg

    if enable_contacts:
        pass
        pass
        from bimanual_so101.core.contact_bindings import BINDINGS

        for b in BINDINGS:
            fields[b.name] = ContactSensorCfg(
                prim_path=b.source_expression,
                filter_prim_paths_expr=list(b.filters),
                update_period=0.0,
                force_threshold=0.0,
                max_contact_data_count_per_prim=256,
                track_friction_forces=True,
                track_contact_points=bool(
                    track_contact_points
                    and b.name
                    in (
                        "contact_left_gripper",
                        "contact_left_jaw",
                        "contact_right_gripper",
                        "contact_right_jaw",
                    )
                ),
            )

    fields["__annotations__"] = {
        k: (type(v) if v is not None else Any) for k, v in fields.items() if k != "__annotations__"
    }
    scene_cls = configclass(type("M16ClosedLoopSceneCfg", (SO101BimanualSceneCfg,), fields))
    scene_cfg = scene_cls(num_envs=int(num_envs), env_spacing=4.0)
    physics_cfg = build_physics_cfg(physics_backend)
    if physics_backend == "newton_mjwarp":
        physics_cfg.solver_cfg.nconmax = int(contact_capacity)
        physics_cfg.solver_cfg.njmax = int(constraint_capacity)
        physics_cfg.debug_mode = bool(debug_mode)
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
        diagnostic_only=bool(diagnostic_only),
    )


def _load_realworld_evaluator_cls() -> Any:
    """Return in-repo ``RealWorldTaskEvaluator`` implementing ``real_world_v1``."""
    from bimanual_so101.core.realworld_eval import RealWorldTaskEvaluator

    return RealWorldTaskEvaluator


class NewtonM16ClosedLoopRunner:
    """Context-managed real Isaac Lab 3.1 Newton/OVPhysX closed-loop runner.

    Exposes the exact duck-type contract consumed by ``bimanual_so101.core.expert.Episode``
    (``limits``, ``frame``, ``evaluator``, ``reset()``, ``advance(held_2x6)``) plus
    ``set_exact_state(...)`` and ``capture_three_cameras_rgb()`` for RGB parity.
    """

    def __init__(
        self,
        cfg: SimpleNamespace,
        *,
        device: str = "cuda:0",
        headless: bool = True,
        visualizer: str = "none",
        enable_cameras: bool = True,
        robot_usd_path: str | Path | None = None,
        dual_asset_contract: Mapping[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = str(device)
        self.headless = bool(headless)
        self.visualizer = str(visualizer)
        self.enable_cameras = bool(enable_cameras)
        self.robot_usd_path = Path(robot_usd_path).expanduser().resolve() if robot_usd_path is not None else None
        self.dual_asset_contract = dual_asset_contract
        self.analytical_calibration_proof: dict[str, Any] | None = None
        self._launch_ctx: Any = None
        self.sim: Any = None
        self.scene: Any = None
        self.frame: Any = None
        self.evaluator: Any = None
        self.relaxed_evaluator: Any = None
        self.model: Any = None
        self.limits: np.ndarray | None = None
        self._arms: tuple[Any, Any] | None = None
        self._gripper_body_idx: tuple[int, int] = (0, 0)
        self._right_base: np.ndarray | None = None
        self._tick: int = 0
        self._prev_bilateral: tuple[bool, bool] = (False, False)
        self._prev_cube_z_m: float | None = None
        self.last_reset_frame_diag: dict[str, Any] | None = None
        num_substeps = int(getattr(cfg.sim.physics, "num_substeps", 1) or 1)
        self.telemetry = UnmaskedSubstepTelemetry(num_substeps=max(1, num_substeps))
        self.stats: dict[str, Any] = {
            "total_torque_guard_limit_nm": STRICT_EFFORT_LIMIT_NM,
            "max_prestep_total_torque_nm": 0.0,
            "max_solver_total_torque_nm": 0.0,
            "max_computed_minus_applied_torque_nm": 0.0,
            "max_qfrc_applied_minus_sent_gravity_nm": 0.0,
            "max_contact_residual_n": 0.0,
            "torque_guard_rejected": False,
            "overflow_guard_rejected": False,
            "contact_guard_rejected": False,
            "guard_failure": None,
            "guard_detail": None,
            "unmasked_overflow_bits_or_all": 0,
            "capacity_overflow_bits_or": 0,
            "iterations_overflow_substeps": [],
            "ls_iterations_overflow_substeps": [],
            "badqacc_overflow_substeps": [],
            "solver_niter_max": 0,
            "steps_executed": 0,
            "telemetry_attached": False,
        }

    def __enter__(self) -> NewtonM16ClosedLoopRunner:
        from isaaclab.app import launch_simulation
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        pass
        from bimanual_so101.core.dual_assets import make_calibrated_model

        self.model, self.analytical_calibration_proof = make_calibrated_model(
            self.dual_asset_contract,
            resolve_robot_usd_path(self.robot_usd_path, must_exist=True),
        )
        self.limits = np.asarray(self.model.limits, dtype=np.float64)
        self._right_base = self.model.base.copy()
        self._right_base[0, 3] = 0.25

        launch_args = {
            "headless": self.headless,
            "visualizer": self.visualizer,
            "device": self.device,
            "enable_cameras": self.enable_cameras,
        }
        self._launch_ctx = launch_simulation(self.cfg, launch_args)
        self._launch_ctx.__enter__()
        self.sim = SimulationContext(self.cfg.sim)
        self.scene = InteractiveScene(self.cfg.scene)
        self.sim.reset()
        backend = getattr(getattr(self.sim, "backend_manager", None), "backend", None)
        if (
            backend is not None
            and hasattr(backend, "post_solver_substep_callbacks")
            and hasattr(getattr(backend, "solver", None), "mjw_data")
        ):
            self.telemetry.attach_to_mjwarp_backend(backend)
            self.stats["telemetry_attached"] = True
        self._arms = (self.scene["left_arm"], self.scene["right_arm"])
        self._gripper_body_idx = (
            self._arms[0].body_names.index("gripper"),
            self._arms[1].body_names.index("gripper"),
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.telemetry.detach()
        if self._launch_ctx is not None:
            self._launch_ctx.__exit__(exc_type, exc, tb)
            self._launch_ctx = None

    def _build_frame(self, held_12: np.ndarray) -> Any:
        pass
        pass
        from .evaluator_bridge import make_frame

        assert self._arms is not None and self.model is not None and self._right_base is not None
        cube = self.scene["cube"]
        cube_state = _to_numpy(cube.data.root_state_w)[0].astype(np.float64)
        cube_state[:3] -= _to_numpy(self.scene.env_origins)[0]
        left_d = {
            "q": _to_numpy(self._arms[0].data.joint_pos)[0],
            "qd": _to_numpy(self._arms[0].data.joint_vel)[0],
            "target": to_native_arm_targets(held_12, self._arms[0].joint_names, self._arms[1].joint_names)[0],
            "effort": _to_numpy(self._arms[0].data.applied_torque)[0],
            "gravity": _to_numpy(self._arms[0].data.gravity_compensation_forces)[0],
        }
        right_d = {
            "q": _to_numpy(self._arms[1].data.joint_pos)[0],
            "qd": _to_numpy(self._arms[1].data.joint_vel)[0],
            "target": to_native_arm_targets(held_12, self._arms[0].joint_names, self._arms[1].joint_names)[1],
            "effort": _to_numpy(self._arms[1].data.applied_torque)[0],
            "gravity": _to_numpy(self._arms[1].data.gravity_compensation_forces)[0],
        }
        q_c = from_native_arm_state(left_d["q"], right_d["q"], self._arms[0].joint_names, self._arms[1].joint_names)
        t_c = from_native_arm_state(
            left_d["target"], right_d["target"], self._arms[0].joint_names, self._arms[1].joint_names
        )
        left_tcp = self.model.tcp_pose(q_c[:6])
        right_tcp = self.model.tcp_pose(q_c[6:], self._right_base)
        left_des = self.model.tcp_pose(t_c[:6])
        right_des = self.model.tcp_pose(t_c[6:], self._right_base)
        tcp = np.stack((left_tcp, right_tcp), axis=0)
        des = np.stack((left_des, right_des), axis=0)
        wrist = np.stack(
            (
                self.model.fk(q_c[:6])["wrist"][:3, 3],
                self.model.fk(q_c[6:], self._right_base)["wrist"][:3, 3],
            ),
            axis=0,
        )
        pads, env_load, contacts, residuals = _exact_contact_frames_any_backend(self.scene)
        cube_z_m = float(cube_state[2])
        try:
            c_audit = check_contact_closure_and_retention_guard(
                pads,
                env_load,
                residuals,
                prev_bilateral=self._prev_bilateral,
                cube_z_m=cube_z_m,
                prev_cube_z_m=self._prev_cube_z_m,
                substep_label=self._tick,
            )
        except GuardViolation as exc:
            self.stats["contact_guard_rejected"] = True
            self.stats["guard_failure"] = exc.failure_key
            self.stats["guard_detail"] = exc.detail
            raise
        self._prev_bilateral = (bool(c_audit["left_bilateral"]), bool(c_audit["right_bilateral"]))
        self._prev_cube_z_m = cube_z_m
        self.stats["max_contact_residual_n"] = max(
            float(self.stats["max_contact_residual_n"]), float(c_audit["max_residual_n"])
        )
        return make_frame(
            t_s=float(self._tick) / float(M16_PHYSICS_HZ),
            cube_xyzw_state=cube_state,
            left_names=self._arms[0].joint_names,
            right_names=self._arms[1].joint_names,
            left=left_d,
            right=right_d,
            tcp=tcp,
            desired_tcp=des,
            wrist=wrist,
            pads=pads,
            environment=env_load,
            contacts=contacts,
        )

    def reset(
        self,
        *,
        cube_pose_xyz_xyzw: Sequence[float] | None = None,
        distractor_placements: Sequence[Mapping[str, Any]] | None = None,
        settle_ticks: int = 12,
    ) -> Any:
        """Reset arms to ``folded_home_v1``, place cube & distractors, settle ``12`` ticks with gravcomp."""
        import torch

        pass
        from bimanual_so101.core.home_poses import HomePoseTaskEvaluator

        assert self._arms is not None and self.model is not None
        home_12 = np.asarray(FOLDED_HOME_Q_6 + FOLDED_HOME_Q_6, dtype=np.float32)
        native = to_native_arm_targets(home_12, self._arms[0].joint_names, self._arms[1].joint_names)
        for arm, q_np in zip(self._arms, native, strict=True):
            qt = torch.as_tensor(q_np, dtype=torch.float32, device=self.scene.device).unsqueeze(0)
            arm.write_joint_state_to_sim(qt, torch.zeros_like(qt))
            arm.actuators.target_command.set_position_index(value=qt)

        origins = self.scene.env_origins.to(device=self.scene.device, dtype=torch.float32)
        if distractor_placements is not None:
            clutter_data = _load_clutter_data()
            park_base = clutter_data["park_pad_position"]
            park_size = clutter_data["park_pad_size"]
            specs_by_slot = {str(s["slot_name"]): (i, s) for i, s in enumerate(clutter_data.get("distractors", []))}
            for pl in distractor_placements:
                slot = str(pl.get("slot_name", ""))
                if slot not in self.scene.keys() or slot not in specs_by_slot:  # noqa: SIM118
                    continue
                idx_s, spec_s = specs_by_slot[slot]
                if bool(pl.get("active", True)):
                    d_pos = [float(v) for v in pl["pos_local_xyz_m"]]
                    d_quat = [float(v) for v in pl["quat_xyzw"]]
                else:
                    d_pos = [
                        float(park_base[0]) + (idx_s - 2.0) * 0.08,
                        float(park_base[1]),
                        float(park_base[2]) + 0.5 * float(park_size[2]) + float(spec_s["rest_z_m"]),
                    ]
                    d_quat = list(QUAT_IDENTITY_XYZW)
                dp = torch.as_tensor(d_pos + d_quat, dtype=torch.float32, device=self.scene.device).unsqueeze(0)
                dp[:, :3] += origins
                obj = self.scene[slot]
                obj.write_root_link_pose_to_sim(dp)
                obj.write_root_com_velocity_to_sim(torch.zeros((1, 6), device=self.scene.device))

        cube_xyzw = (
            np.asarray(cube_pose_xyz_xyzw, dtype=np.float32)
            if cube_pose_xyz_xyzw is not None
            else np.asarray([-0.34, -0.04, 0.025, *QUAT_IDENTITY_XYZW], dtype=np.float32)
        )
        cp = torch.as_tensor(cube_xyzw, dtype=torch.float32, device=self.scene.device).unsqueeze(0)
        cp[:, :3] += origins
        self.scene["cube"].write_root_link_pose_to_sim(cp)
        self.scene["cube"].write_root_com_velocity_to_sim(torch.zeros((1, 6), device=self.scene.device))
        self.scene.write_data_to_sim()
        self.sim.forward()

        self._tick = 0
        self._prev_bilateral = (False, False)
        self._prev_cube_z_m = None
        for _ in range(int(settle_ticks)):
            self._step_physics_tick(home_12, update_evaluators=False)

        self.frame = self._build_frame(home_12)
        expected_wxyz = tuple(float(v) for v in xyzw_to_wxyz(tuple(float(x) for x in cube_xyzw[3:7])))
        q_arr = np.asarray(self.frame.q, dtype=np.float64)[:, :5]
        home_err_rad = float(np.max(np.abs(q_arr - np.asarray(FOLDED_HOME_Q_6[:5]))))
        self.last_reset_frame_diag = {
            "cube_pos_m": [float(v) for v in self.frame.cube[:3]],
            "cube_quat_wxyz": [float(v) for v in self.frame.cube[3:7]],
            "cube_lin_vel": [float(v) for v in self.frame.cube[7:10]],
            "cube_ang_vel": [float(v) for v in self.frame.cube[10:13]],
            "expected_cube_xy": [float(cube_xyzw[0]), float(cube_xyzw[1])],
            "expected_quat_wxyz": list(expected_wxyz),
            "home_err_deg": float(np.degrees(home_err_rad)),
            "q_2x6": np.asarray(self.frame.q, dtype=np.float64).tolist(),
            "qd_max_abs": float(np.max(np.abs(self.frame.qd))),
            "pads_2x2_n": np.asarray(self.frame.pads, dtype=np.float64).tolist(),
            "environment_6_n": np.asarray(self.frame.environment, dtype=np.float64).tolist(),
            "max_contact_residual_n": float(self.stats.get("max_contact_residual_n", 0.0)),
        }
        self.evaluator = HomePoseTaskEvaluator(
            self.model.limits, self.model.adjacent, home_pose_preset="folded_home_v1"
        )
        self.evaluator.reset(self.frame, (float(cube_xyzw[0]), float(cube_xyzw[1])), expected_quaternion=expected_wxyz)
        rw_cls = _load_realworld_evaluator_cls()
        if rw_cls is not None:
            self.relaxed_evaluator = rw_cls(self.model.limits, self.model.adjacent, home_pose_preset="folded_home_v1")
            self.relaxed_evaluator.reset(
                self.frame, (float(cube_xyzw[0]), float(cube_xyzw[1])), expected_quaternion=expected_wxyz
            )
        return self.frame

    def _sync_telemetry_stats(self) -> None:
        ts = self.telemetry.stats
        self.stats["unmasked_overflow_bits_or_all"] = int(ts["unmasked_overflow_bits_or_all"])
        self.stats["capacity_overflow_bits_or"] = int(ts["capacity_overflow_bits_or"])
        self.stats["iterations_overflow_substeps"] = list(ts["iterations_overflow_substeps"])
        self.stats["ls_iterations_overflow_substeps"] = list(ts["ls_iterations_overflow_substeps"])
        self.stats["badqacc_overflow_substeps"] = list(ts["badqacc_overflow_substeps"])
        self.stats["solver_niter_max"] = int(ts["solver_niter_max"])
        self.stats["max_solver_total_torque_nm"] = float(ts["max_solver_total_torque_nm"])
        self.stats["max_qfrc_applied_minus_sent_gravity_nm"] = float(ts["max_qfrc_applied_minus_sent_gravity_nm"])

    def _step_physics_tick(self, held_12: np.ndarray, *, update_evaluators: bool = True) -> Any:
        import torch

        assert self._arms is not None
        native = to_native_arm_targets(held_12, self._arms[0].joint_names, self._arms[1].joint_names)
        sent_grav_native: list[np.ndarray] = []
        apply_grav = bool(self.cfg.motor_profile.apply_live_gravity_comp)
        for arm_i, (arm, q_np) in enumerate(zip(self._arms, native, strict=True)):
            qt = torch.as_tensor(q_np, dtype=torch.float32, device=self.scene.device).unsqueeze(0)
            arm.actuators.target_command.set_position_index(value=qt)
            if apply_grav:
                grav_t = arm.data.gravity_compensation_forces.torch.clone()
                q_pre = arm.data.joint_pos.torch[0].detach().cpu().numpy().astype(np.float64)
                qd_pre = arm.data.joint_vel.torch[0].detach().cpu().numpy().astype(np.float64)
                grav_np = grav_t[0].detach().cpu().numpy().astype(np.float64)
                try:
                    tau_pre = check_prestep_total_torque_guard(
                        q_np,
                        q_pre,
                        qd_pre,
                        grav_np,
                        limit_nm=STRICT_EFFORT_LIMIT_NM,
                        kp=EXPECTED_KP,
                        kd=EXPECTED_KD,
                        substep_label=self._tick,
                        arm_idx=arm_i,
                    )
                except GuardViolation as exc:
                    self.stats["torque_guard_rejected"] = True
                    self.stats["guard_failure"] = exc.failure_key
                    self.stats["guard_detail"] = exc.detail
                    raise
                self.stats["max_prestep_total_torque_nm"] = max(
                    self.stats["max_prestep_total_torque_nm"], float(np.max(np.abs(tau_pre)))
                )
                sent_grav_native.append(grav_np)
                arm.actuators.target_command.set_effort_index(value=grav_t)

        self.scene.write_data_to_sim()
        for arm_i, arm in enumerate(self._arms):
            if hasattr(arm.data, "computed_torque") and hasattr(arm.data, "applied_torque"):
                ct = _to_numpy(arm.data.computed_torque)[0]
                ap = _to_numpy(arm.data.applied_torque)[0]
                try:
                    _, ca_diff = check_computed_vs_applied_guard(
                        ct,
                        ap,
                        limit_nm=STRICT_EFFORT_LIMIT_NM,
                        substep_label=self._tick,
                        arm_idx=arm_i,
                    )
                except GuardViolation as exc:
                    self.stats["torque_guard_rejected"] = True
                    self.stats["guard_failure"] = exc.failure_key
                    self.stats["guard_detail"] = exc.detail
                    raise
                self.stats["max_computed_minus_applied_torque_nm"] = max(
                    self.stats["max_computed_minus_applied_torque_nm"], ca_diff
                )

        sent_grav_12 = (
            from_native_arm_state(
                sent_grav_native[0], sent_grav_native[1], self._arms[0].joint_names, self._arms[1].joint_names
            )
            if apply_grav and len(sent_grav_native) == 2
            else None
        )
        self.telemetry.reset_step_buffers()
        self.sim.step(render=bool(self.enable_cameras and (self._tick % M16_DECIMATION == 0)))
        self.scene.update(1.0 / float(M16_PHYSICS_HZ))
        try:
            self.telemetry.harvest_and_enforce(
                self._tick,
                sent_gravity_12=sent_grav_12,
                limit_nm=STRICT_EFFORT_LIMIT_NM,
                check_gravity_match=apply_grav,
                fail_on_overflow=True,
            )
        except GuardViolation as exc:
            self._sync_telemetry_stats()
            if exc.failure_key == "unmasked_solver_overflow":
                self.stats["overflow_guard_rejected"] = True
            else:
                self.stats["torque_guard_rejected"] = True
            self.stats["guard_failure"] = exc.failure_key
            self.stats["guard_detail"] = exc.detail
            raise
        self._sync_telemetry_stats()
        self._tick += 1
        self.stats["steps_executed"] += 1
        self.frame = self._build_frame(held_12)
        if update_evaluators:
            if self.evaluator is not None:
                self.evaluator.update(self.frame)
            if self.relaxed_evaluator is not None:
                self.relaxed_evaluator.update(self.frame)
        return self.frame

    def advance(self, held_action_2x6: np.ndarray) -> Any:
        """Advance one 60 Hz physics tick (duck-type entrypoint for ``expert.Episode``)."""
        held_12 = np.asarray(held_action_2x6, dtype=np.float64).reshape(12)
        return self._step_physics_tick(held_12, update_evaluators=True)

    def set_exact_state(
        self,
        q_12: Sequence[float],
        qd_12: Sequence[float],
        cube_13_xyzw: Sequence[float],
        *,
        render_warmup_frames: int = 0,
    ) -> None:
        """Set exact state for identical-state 3-view RGB parity capture (no stepping)."""
        import torch

        assert self._arms is not None
        q_nat = to_native_arm_targets(q_12, self._arms[0].joint_names, self._arms[1].joint_names)
        qd_nat = to_native_arm_targets(qd_12, self._arms[0].joint_names, self._arms[1].joint_names)
        for arm, q_np, qd_np in zip(self._arms, q_nat, qd_nat, strict=True):
            qt = torch.as_tensor(q_np, dtype=torch.float32, device=self.scene.device).unsqueeze(0)
            qdt = torch.as_tensor(qd_np, dtype=torch.float32, device=self.scene.device).unsqueeze(0)
            arm.write_joint_state_to_sim(qt, qdt)
        c = np.asarray(cube_13_xyzw, dtype=np.float32)
        origins = self.scene.env_origins.to(device=self.scene.device, dtype=torch.float32)
        cp = torch.as_tensor(c[:7], dtype=torch.float32, device=self.scene.device).unsqueeze(0)
        cp[:, :3] += origins
        cv = torch.as_tensor(c[7:13], dtype=torch.float32, device=self.scene.device).unsqueeze(0)
        self.scene["cube"].write_root_link_pose_to_sim(cp)
        self.scene["cube"].write_root_com_velocity_to_sim(cv)
        self.scene.write_data_to_sim()
        self.sim.forward()
        if self.enable_cameras:
            dt_cam = float(M16_DECIMATION) / float(M16_PHYSICS_HZ)
            n_renders = 1 + max(0, int(render_warmup_frames))
            for _ in range(n_renders):
                self.sim.render()
                for cam_name in M16_CAMERA_KEYS:
                    cam = self.scene[cam_name]
                    if hasattr(cam, "update"):
                        cam.update(dt=dt_cam, force_recompute=True)
        self.scene.update(dt=0.0)

    def fk_errors(self) -> list[dict[str, Any]]:
        """Compare live simulated body poses (XYZW in Lab 3.1) against calibrated SO101Model FK."""
        from scipy.spatial.transform import Rotation

        pass
        from bimanual_so101.core.so101_model import LINK_NAMES

        assert self._arms is not None and self.model is not None and self._right_base is not None
        origin = _to_numpy(self.scene.env_origins)[0].astype(np.float64)
        rows: list[dict[str, Any]] = []
        for side_idx, (side_name, arm) in enumerate(zip(("left", "right"), self._arms, strict=True)):
            q_nat = _to_numpy(arm.data.joint_pos)[0].astype(np.float64)
            q_ord = np.array([q_nat[arm.joint_names.index(n)] for n in SINGLE_ARM_JOINT_NAMES], dtype=np.float64)
            pose_src = getattr(arm.data, "body_link_pose_w", None)
            if pose_src is None:
                pose_src = arm.data.body_pose_w
            measured = _to_numpy(pose_src)[0].astype(np.float64)
            base = self.model.base.copy() if side_idx == 0 else self._right_base.copy()
            predicted = self.model.fk(q_ord, base)
            for name in LINK_NAMES:
                b_idx = arm.body_names.index(name)
                p = measured[b_idx]
                act_pos = p[:3] - origin
                act_rot = Rotation.from_quat(p[3:7]).as_matrix()
                pred = predicted[name]
                rows.append(
                    {
                        "side": side_name,
                        "body": name,
                        "translation_error_m": float(np.linalg.norm(act_pos - pred[:3, 3])),
                        "rotation_error_deg": float(
                            np.rad2deg(Rotation.from_matrix(pred[:3, :3].T @ act_rot).magnitude())
                        ),
                    }
                )
        return rows

    def capture_three_cameras_rgb(self) -> dict[str, ImageFrameRecord]:
        """Read real ``Camera`` sensor RGB tensors for ``overview``, ``left_wrist``, ``right_wrist``."""
        if not self.enable_cameras:
            raise RuntimeError("capture_three_cameras_rgb requires enable_cameras=True")
        render_mode = RENDERER_MODE_LABELS[self.cfg.renderer_variant]
        shift_m = float(self.cfg.contract.camera_rig.wrist_optical_shift_m)
        out: dict[str, ImageFrameRecord] = {}
        for cam_name in M16_CAMERA_KEYS:
            rgb_raw = self.scene[cam_name].data.output["rgb"][0, ..., :3]
            arr = _to_numpy(rgb_raw)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            out[cam_name] = ImageFrameRecord(
                camera_name=cam_name,
                backend=self.cfg.renderer_variant,
                render_mode=render_mode,
                rgb_hwc_uint8=np.ascontiguousarray(arr),
                source_kind="camera_sensor",
                wrist_optical_shift_m=shift_m if "wrist" in cam_name else 0.0,
                diagnostic_only=bool(self.cfg.diagnostic_only),
            )
        return out


def run_schedulegen_episode(
    runner: NewtonM16ClosedLoopRunner,
    *,
    joint_targets_12d: np.ndarray,
    cube_pose_xyz_xyzw: Sequence[float] | None = None,
    distractor_placements: Sequence[Mapping[str, Any]] | None = None,
    dart_enabled: bool = False,
    parked_r_dart_rad: float = 0.022,
    seed: int = 0,
    capture_rgb: bool = False,
    require_rgb: bool = False,
    max_control_steps: int = 1050,
    relaxed_max_control_steps: int = 1650,
    right_arm_launch_step: int | None = None,
) -> dict[str, Any]:
    """Execute a real planned 20 Hz trajectory closed-loop @ 60 Hz (decimation=3).

    Applies exact velocity-clamped parked-R restoring DART trace to the *executed*
    command only while recording clean restorative ``joint_targets_12d`` labels.
    Refuses empty trajectories, silent truncation, and incomplete RGB capture.
    """
    from bimanual_so101.schedulegen.bridge import (
        build_parked_r_dart_trace,
        detect_right_arm_launch_step,
    )

    targets = np.asarray(joint_targets_12d, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 12 or targets.shape[0] == 0:
        raise ValueError(f"Expected non-empty (T, 12) planned trajectory, got {targets.shape}")
    if targets.shape[0] > int(max_control_steps):
        raise ValueError(
            f"Planned trajectory length {targets.shape[0]} exceeds max_control_steps={max_control_steps}; "
            "refusing silent truncation."
        )
    if require_rgb and not capture_rgb:
        raise ValueError("require_rgb=True requires capture_rgb=True")

    r_start = (
        int(right_arm_launch_step)
        if right_arm_launch_step is not None
        else detect_right_arm_launch_step(targets)
    )
    dart_trace = (
        build_parked_r_dart_trace(r_start, int(seed), float(parked_r_dart_rad))
        if dart_enabled and float(parked_r_dart_rad) > 0.0
        else np.zeros((0, 6), dtype=np.float64)
    )

    if distractor_placements is not None:
        runner.reset(cube_pose_xyz_xyzw=cube_pose_xyz_xyzw, distractor_placements=distractor_placements)
    else:
        runner.reset(cube_pose_xyz_xyzw=cube_pose_xyz_xyzw)
    states_12: list[np.ndarray] = []
    states_36: list[np.ndarray] = []
    actions_12: list[np.ndarray] = []
    actions_delta_12: list[np.ndarray] = []
    frames_rgb: list[dict[str, np.ndarray]] = []
    dart_applied_ticks = 0
    capture_error: str | None = None
    prev_q = np.asarray(runner.frame.q, dtype=np.float64).reshape(12).copy()
    prev_cmd = np.asarray(runner.frame.q, dtype=np.float64).reshape(12).copy()

    for step_idx in range(targets.shape[0]):
        cmd_clean = targets[step_idx].copy()
        cmd_exec = cmd_clean.copy()
        if step_idx < len(dart_trace):
            cmd_exec[6:12] = cmd_exec[6:12] + dart_trace[step_idx]
            if float(np.max(np.abs(dart_trace[step_idx]))) > 0.0:
                dart_applied_ticks += 1

        if capture_rgb:
            rgb_rec = runner.capture_three_cameras_rgb()
            if not isinstance(rgb_rec, Mapping) or set(rgb_rec.keys()) != set(M16_CAMERA_KEYS):
                got_desc = sorted(rgb_rec.keys()) if isinstance(rgb_rec, Mapping) else type(rgb_rec).__name__
                capture_error = f"tick={step_idx}: missing cameras got={got_desc}"
                break
            step_imgs: dict[str, np.ndarray] = {}
            for cam_k in M16_CAMERA_KEYS:
                arr = np.asarray(rgb_rec[cam_k].rgb_hwc_uint8)
                bad_shape = (
                    arr.dtype != np.uint8
                    or arr.ndim != 3
                    or arr.shape[2] != 3
                    or arr.shape[0] <= 0
                    or arr.shape[1] <= 0
                )
                if bad_shape:
                    capture_error = (
                        f"tick={step_idx}: invalid RGB frame for {cam_k}: shape={arr.shape} dtype={arr.dtype}"
                    )
                    break
                step_imgs[cam_k] = arr
            if capture_error is not None:
                break
            frames_rgb.append(step_imgs)

        q_meas = np.asarray(runner.frame.q, dtype=np.float64).reshape(12).copy()
        qd_meas = np.asarray(runner.frame.qd, dtype=np.float64).reshape(12).copy()
        states_12.append(q_meas.astype(np.float32))
        states_36.append(np.concatenate((q_meas, qd_meas, prev_cmd)).astype(np.float32))
        actions_12.append(cmd_clean.astype(np.float32))
        actions_delta_12.append((cmd_clean - prev_q).astype(np.float32))
        prev_q = q_meas
        prev_cmd = cmd_clean.copy()
        for _ in range(M16_DECIMATION):
            runner.advance(cmd_exec.reshape(2, 6))
            if runner.evaluator is not None and runner.evaluator.failure is not None:
                break
        if runner.evaluator is not None and runner.evaluator.failure is not None:
            break

    steps_executed = len(actions_12)
    rgb_ok = (not require_rgb) or (len(frames_rgb) == steps_executed and steps_executed > 0)
    guard_ok = runner.stats.get("guard_failure") is None
    strict_passed = bool(
        steps_executed > 0
        and capture_error is None
        and rgb_ok
        and steps_executed <= int(max_control_steps)
        and guard_ok
        and runner.evaluator is not None
        and runner.evaluator.success
        and runner.evaluator.failure is None
    )
    relaxed_passed = bool(
        steps_executed > 0
        and capture_error is None
        and steps_executed <= int(relaxed_max_control_steps)
        and guard_ok
        and runner.relaxed_evaluator is not None
        and runner.relaxed_evaluator.flags.get("basket_settled", False)
        and runner.relaxed_evaluator.failure is None
    )
    return {
        "accepted": strict_passed,
        "strict_passed": strict_passed,
        "relaxed_passed": relaxed_passed,
        "strict_failure": None if runner.evaluator is None else runner.evaluator.failure,
        "relaxed_failure": None if runner.relaxed_evaluator is None else runner.relaxed_evaluator.failure,
        "steps_executed": steps_executed,
        "planned_steps": int(targets.shape[0]),
        "strict_max_steps": int(max_control_steps),
        "relaxed_max_steps": int(relaxed_max_control_steps),
        "dart_enabled": bool(dart_enabled),
        "dart_applied_ticks": int(dart_applied_ticks),
        "right_arm_launch_step": int(r_start),
        "rgb_frames_captured": len(frames_rgb),
        "capture_error": capture_error,
        "states_12": np.asarray(states_12, dtype=np.float32).reshape(steps_executed, 12),
        "states_36": np.asarray(states_36, dtype=np.float32).reshape(steps_executed, 36),
        "actions_12": np.asarray(actions_12, dtype=np.float32).reshape(steps_executed, 12),
        "actions_delta_12": np.asarray(actions_delta_12, dtype=np.float32).reshape(steps_executed, 12),
        "frames": frames_rgb if capture_rgb else None,
        "runner_stats": dict(runner.stats),
    }


__all__ = [
    "ImageFrameRecord",
    "NewtonM16ClosedLoopRunner",
    "build_m16_closed_loop_scene_cfg",
    "run_schedulegen_episode",
]
