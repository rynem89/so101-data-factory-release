"""CPU-safe native scene builder, contact bindings, and Stage 1/2 hooks for ``multicolor_cube_sort_v1``.

Reuses ``bimanual_so101.sim.task_scene_builders`` helpers directly without modifying
any shared registry or canonical handover scene contract. Never launches Kit,
allocates CUDA memory, or steps physics. Strictly ``unqualified`` (live GPU ``HOLD``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from bimanual_so101.core.geometry import CUBE_EDGE_M, CUBE_MASS_KG, TABLE_BOX
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    M16_CAMERA_KEYS,
    M16_CONTROL_HZ,
    M16_DECIMATION,
    M16_IMAGE_HW,
    M16_PHYSICS_HZ,
    MOTOR_EQUIVALENCE_PROFILES,
    STRICT_WRIST_CAM_CLEARANCE_M,
    build_contract_for_profile,
)
from bimanual_so101.data.clean100_manifest import sha256_file
from bimanual_so101.factory.contracts import check_seed_pool_conflicts
from bimanual_so101.factory.tasks.multicolor_cube_sort import (
    ALL_TARGET_CUBES,
    BIN_COLORS_RGB,
    DEFAULT_SAME_COLOR_ASSIGNMENT, SAME_COLOR_CONTRACT, same_color_bin_rgb,
    BIN_NAMES,
    BIN_NOMINAL_XY_USD,
    BIN_PAD_SIZE_XYZ_M,
    DEFAULT_TARGET_CUBES,
    DISTRACTOR_ARCHETYPES,
    LEFT_PICKUP_SLOTS_USD,
    MULTICOLOR_SORT_TASK_ID,
    RIGHT_PICKUP_SLOTS_USD,
    TARGET_CUBE_COLORS_RGB,
    format_multicolor_sort_prompt,
    normalize_color_to_bin,
    parse_multicolor_sort_prompt,
    validate_multicolor_sort_overrides,
)
from bimanual_so101.sim.task_scene_builders import (
    TaskContactBinding,
    _apply_camera_cfgs,
    _attach_contact_sensors,
    _attach_lighting_and_layout,
    _build_task_arm_cfg,
    _make_dynamic_cube_cfg,
    _make_kinematic_cuboid_cfg,
    _yaw_deg_to_xyzw,
    build_task_contact_bindings,
    validate_camera_customization,
    validate_task_contact_graph,
)

MULTICOLOR_SORT_STATIC_PRIMS: tuple[str, ...] = ("Table",) + BIN_NAMES
MULTICOLOR_SORT_CUBE_ATTR_MAP: dict[str, str] = {
    "RedCube": "red_cube",
    "BlueCube": "blue_cube",
    "GreenCube": "green_cube",
    "YellowCube": "yellow_cube",
}
MULTICOLOR_SORT_DISTRACTOR_ATTR_MAP: dict[str, str] = {
    "Distractor0": "distractor_0",
    "Distractor1": "distractor_1",
    "Distractor2": "distractor_2",
}
MULTICOLOR_SORT_BIN_ATTR_MAP: dict[str, str] = {
    "BinLeft": "bin_left",
    "BinCenter": "bin_center",
    "BinRight": "bin_right",
}


def _make_dynamic_box_cfg(
    prim_path: str,
    size_xyz: tuple[float, float, float],
    mass_kg: float,
    pos_xyz: tuple[float, float, float],
    rgb: tuple[float, float, float],
    *,
    rot_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    roughness: float = 0.45,
    friction: float = 0.85,
) -> Any:
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim.schemas import MassCfg, UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg
    from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg

    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim.CuboidCfg(
            size=tuple(float(v) for v in size_xyz),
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
            visual_material=sim.PreviewSurfaceCfg(
                diffuse_color=tuple(float(v) for v in rgb),
                roughness=float(roughness),
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(float(v) for v in pos_xyz),
            rot=tuple(float(v) for v in rot_xyzw),
        ),
    )


def build_multicolor_sort_contact_bindings(
    *,
    include_yellow_cube: bool = False,
    num_distractors: int = 3,
) -> tuple[TaskContactBinding, ...]:
    """Build and validate complete contact bindings for ``multicolor_cube_sort_v1``."""
    if type(include_yellow_cube) is not bool:
        raise ValueError(f"include_yellow_cube must be strict bool, got {include_yellow_cube!r}")
    if type(num_distractors) is not int or num_distractors not in (2, 3):
        raise ValueError(f"num_distractors must be strict int 2 or 3, got {num_distractors!r}")
    cubes = ALL_TARGET_CUBES if include_yellow_cube else DEFAULT_TARGET_CUBES
    dists = tuple(str(d["name"]) for d in DISTRACTOR_ARCHETYPES[:num_distractors])
    return build_task_contact_bindings(cubes + dists, MULTICOLOR_SORT_STATIC_PRIMS)


def build_multicolor_sort_native_scene_cfg(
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
) -> SimpleNamespace:
    """Build concrete CPU-safe Isaac Lab 3.1 ``SimulationCfg`` + ``InteractiveSceneCfg`` for multicolor sort."""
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

    clean_ov = validate_multicolor_sort_overrides(scene_overrides)
    include_yellow = bool(clean_ov.get("include_yellow_cube", False))
    num_distractors = int(clean_ov.get("num_distractors", 3))
    bins_xy: dict[str, tuple[float, float]] = {
        bn: tuple(float(v) for v in clean_ov.get("bins_xy_usd", {}).get(bn, BIN_NOMINAL_XY_USD[bn]))
        for bn in BIN_NAMES
    }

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

    bin_rgb = same_color_bin_rgb(clean_ov.get("color_to_bin", DEFAULT_SAME_COLOR_ASSIGNMENT))
    pad_hz = 0.5 * BIN_PAD_SIZE_XYZ_M[2]
    for bn in BIN_NAMES:
        bx, by = bins_xy[bn]
        fields[MULTICOLOR_SORT_BIN_ATTR_MAP[bn]] = _make_kinematic_cuboid_cfg(
            f"{{ENV_REGEX_NS}}/{bn}",
            BIN_PAD_SIZE_XYZ_M,
            (bx, by, pad_hz),
            tuple(bin_rgb[bn]),
            roughness=0.65,
            static_friction=0.9,
            dynamic_friction=0.9,
        )

    nominal_cube_xy = {
        "RedCube": LEFT_PICKUP_SLOTS_USD[0],
        "BlueCube": LEFT_PICKUP_SLOTS_USD[1],
        "GreenCube": RIGHT_PICKUP_SLOTS_USD[0],
        "YellowCube": RIGHT_PICKUP_SLOTS_USD[1],
    }
    target_cube_prims = ALL_TARGET_CUBES if include_yellow else DEFAULT_TARGET_CUBES
    object_attr_map: dict[str, str] = {}
    for cname in target_cube_prims:
        cx, cy = nominal_cube_xy[cname]
        attr = MULTICOLOR_SORT_CUBE_ATTR_MAP[cname]
        fields[attr] = _make_dynamic_cube_cfg(
            f"{{ENV_REGEX_NS}}/{cname}",
            CUBE_EDGE_M,
            CUBE_MASS_KG,
            (float(cx), float(cy), 0.020),
            TARGET_CUBE_COLORS_RGB[cname],
            rot_xyzw=_yaw_deg_to_xyzw(0.0),
        )
        object_attr_map[cname] = attr

    active_distractors = DISTRACTOR_ARCHETYPES[:num_distractors]
    distractor_prims = tuple(str(d["name"]) for d in active_distractors)
    for d in active_distractors:
        dname = str(d["name"])
        nx, ny = d["nominal_xy_usd"]
        sz = tuple(float(v) for v in d["size_xyz_m"])
        attr = MULTICOLOR_SORT_DISTRACTOR_ATTR_MAP[dname]
        fields[attr] = _make_dynamic_box_cfg(
            f"{{ENV_REGEX_NS}}/{dname}",
            sz,  # type: ignore[arg-type]
            float(d["mass_kg"]),
            (float(nx), float(ny), 0.5 * sz[2] + 0.0005),
            tuple(float(v) for v in d["color_rgb"]),  # type: ignore[arg-type]
        )
        object_attr_map[dname] = attr

    dynamic_prims = target_cube_prims + distractor_prims
    static_prims = MULTICOLOR_SORT_STATIC_PRIMS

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
    validate_task_contact_graph(bindings, dynamic_prims, static_prims)
    if enable_contacts:
        _attach_contact_sensors(fields, bindings)

    fields["__annotations__"] = {
        k: (type(v) if v is not None else Any) for k, v in fields.items() if k != "__annotations__"
    }
    scene_cls = configclass(type("MulticolorCubeSortSceneCfg", (InteractiveSceneCfg,), fields))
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
        task_id=MULTICOLOR_SORT_TASK_ID,
        canonical_qualified=False,
        qualification_status="unqualified",
        arm_layout_preset=arm_layout_preset,
        home_pose_preset=home_pose_preset,
        resolution_hw=res_hw,
        overview_camera_preset=overview_camera_preset,
        applied_overrides=clean_ov,
        dynamic_prims=dynamic_prims,
        static_prims=static_prims,
        target_cube_prims=target_cube_prims,
        distractor_prims=distractor_prims,
        bin_prims=BIN_NAMES,
        color_match_contract=SAME_COLOR_CONTRACT,
        bin_colors_rgb=bin_rgb,
        bins_xy_usd={bn: [bins_xy[bn][0], bins_xy[bn][1]] for bn in BIN_NAMES},
        contact_bindings=bindings,
        object_attr_map=object_attr_map,
    )


def verify_native_same_color_materials(stage, env_paths, bin_colors_rgb):
    """Read bound native USD shader colors for all target cubes and platforms.
    This is material identity proof, not rendered pixel proof.
    """
    from pxr import Usd, UsdGeom, UsdShade
    expected={**{k:list(TARGET_CUBE_COLORS_RGB[k]) for k in DEFAULT_TARGET_CUBES}, **bin_colors_rgb}
    proof={}
    for base in env_paths:
        lane={}
        for name,rgb in expected.items():
            root=stage.GetPrimAtPath(str(base)+"/"+name)
            if not root.IsValid():
                raise RuntimeError("same-color native material prim missing: "+str(base)+"/"+name)
            read=[]
            for prim in Usd.PrimRange(root):
                if not prim.IsA(UsdGeom.Gprim):
                    continue
                mat,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if not mat or not mat.GetPrim().IsValid():
                    continue
                src=mat.ComputeSurfaceSource()
                shader=src[0]
                v=shader.GetInput("diffuseColor").Get() if shader and shader.GetPrim().IsValid() else None
                if v is not None:read.append([float(x) for x in v])
            if not read or any(not np.allclose(v,rgb,atol=1e-6,rtol=0) for v in read):
                raise RuntimeError("native shader color mismatch "+name+": "+str(read)+" expected "+str(rgb))
            lane[name]=read
        proof[str(base)]=lane
    return proof


def validate_multicolor_sort_stage1_record(
    record: Mapping[str, Any],
    *,
    expected_prompt: str | None = None,
    expected_color_to_bin: Mapping[str, str] | None = None,
    seed_purpose: str = "fresh_generation",
    allow_seed_pools: Sequence[str] | None = None,
    verify_npz_bytes: bool = True,
) -> dict[str, Any]:
    """Fail-closed Stage 1 receipt/episode record validator for ``multicolor_cube_sort_v1``.

    Verifies prompt <-> color_to_bin integrity, bilateral grasps on both arms,
    >= 1 verified cross-arm handover, zero wrong-bin placement, distractor cleanliness,
    camera/guard integrity, seed pool disjointness, and optional cert NPZ SHA-256 bytes.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"Stage 1 record must be a mapping, got {type(record).__name__}")

    task_id = record.get("task_id", MULTICOLOR_SORT_TASK_ID)
    if task_id != MULTICOLOR_SORT_TASK_ID:
        raise ValueError(f"Stage 1 record task_id {task_id!r} != expected {MULTICOLOR_SORT_TASK_ID!r}")

    if record.get("accepted") is not True or record.get("strict_passed") is not True:
        raise ValueError(
            f"Stage 1 record not strictly accepted (accepted={record.get('accepted')!r}, "
            f"strict_passed={record.get('strict_passed')!r}, failure={record.get('strict_failure')!r})"
        )
    if record.get("strict_failure") is not None or record.get("guard_failure") is not None:
        raise ValueError(
            f"Stage 1 record contains failures (strict={record.get('strict_failure')!r}, "
            f"guard={record.get('guard_failure')!r})"
        )
    if record.get("row_guard_outcome") != "pass" or record.get("contact_closure_verified") is not True:
        raise ValueError("Stage 1 record failed row_guard_outcome / contact_closure_verified checks")

    ev_sum = record.get("evaluator_summary")
    if not isinstance(ev_sum, Mapping):
        raise ValueError("Stage 1 record missing required 'evaluator_summary' object")

    prompt = ev_sum.get("prompt")
    raw_c2b = ev_sum.get("color_to_bin")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Stage 1 evaluator_summary missing non-empty 'prompt'")
    if not isinstance(raw_c2b, Mapping):
        raise ValueError("Stage 1 evaluator_summary missing 'color_to_bin' mapping")

    norm_c2b = normalize_color_to_bin(raw_c2b)
    expected_rgb = same_color_bin_rgb(norm_c2b)
    if ev_sum.get("color_match_contract") != SAME_COLOR_CONTRACT or ev_sum.get("bin_colors_rgb") != expected_rgb:
        raise ValueError("Stage 1 missing same-color material identity")
    expected_shader={**{k:list(TARGET_CUBE_COLORS_RGB[k]) for k in DEFAULT_TARGET_CUBES},**expected_rgb}
    proof=ev_sum.get("native_shader_color_proof")
    if not isinstance(proof,Mapping) or set(proof)!=set(expected_shader) or any(
        not proof[k] or any(not np.allclose(v,rgb,atol=1e-6,rtol=0) for v in proof[k])
        for k,rgb in expected_shader.items()
    ):
        raise ValueError("Stage 1 native shader material proof invalid")
    parsed_prompt = parse_multicolor_sort_prompt(prompt)
    canon_prompt = format_multicolor_sort_prompt(norm_c2b)
    if parsed_prompt != norm_c2b or prompt.strip() != canon_prompt:
        raise ValueError(
            f"Tampered prompt or color_to_bin mismatch: prompt={prompt!r} vs canonical={canon_prompt!r}"
        )
    if expected_prompt is not None and prompt.strip() != expected_prompt.strip():
        raise ValueError(f"Stage 1 prompt mismatch: got {prompt!r}, expected {expected_prompt!r}")
    if expected_color_to_bin is not None:
        exp_norm = normalize_color_to_bin(expected_color_to_bin)
        if norm_c2b != exp_norm:
            raise ValueError(f"Stage 1 color_to_bin mismatch: got {norm_c2b}, expected {exp_norm}")

    if "prompt" in record and record.get("prompt") is not None:
        top_prompt = record.get("prompt")
        if not isinstance(top_prompt, str) or top_prompt.strip() != prompt.strip():
            raise ValueError(
                f"Stage 1 top-level prompt {top_prompt!r} != evaluator_summary.prompt {prompt!r}"
            )
    if "color_to_bin" in record and record.get("color_to_bin") is not None:
        top_c2b = record.get("color_to_bin")
        if not isinstance(top_c2b, Mapping) or normalize_color_to_bin(top_c2b) != norm_c2b:
            raise ValueError(
                f"Stage 1 top-level color_to_bin {top_c2b!r} != evaluator_summary.color_to_bin {norm_c2b!r}"
            )

    if ev_sum.get("left_bilateral_grasp_verified") is not True or ev_sum.get("right_bilateral_grasp_verified") is not True:
        raise ValueError("Stage 1 record failed bilateral both-arms grasp requirement (single-arm trajectory rejected)")

    ho_list = ev_sum.get("verified_handovers")
    ho_count = ev_sum.get("cross_arm_handover_count")
    if ev_sum.get("route_contract") == "supported_table_relay_dynamic_retention_edge_v8":
        if (
            ev_sum.get("supported_cross_arm_relay_verified") is not True
            or ev_sum.get("cross_arm_handover_verified") is not False
        ):
            raise ValueError(
                "Stage 1 supported-relay record must set supported_cross_arm_relay_verified=True "
                "and cross_arm_handover_verified=False"
            )
        if not isinstance(ho_list, list) or type(ho_count) is not int or len(ho_list) != ho_count:
            raise ValueError(
                f"Stage 1 supported-relay record has inconsistent verified_handovers (count={ho_count!r}, list={ho_list!r})"
            )
    else:
        if (
            ev_sum.get("cross_arm_handover_verified") is not True
            or not isinstance(ho_list, list)
            or type(ho_count) is not int
            or ho_count < 1
            or len(ho_list) != ho_count
        ):
            raise ValueError(
                f"Stage 1 record failed cross-arm handover requirement (count={ho_count!r}, list={ho_list!r})"
            )
        for ho in ho_list:
            if not isinstance(ho, Mapping) or ho.get("direction") not in ("L->R", "R->L") or ho.get("cube") not in norm_c2b:
                raise ValueError(f"Invalid verified_handovers entry: {ho!r}")

    if ev_sum.get("wrong_bin_violations", 1) != 0:
        raise ValueError(f"Stage 1 record has wrong_bin_violations={ev_sum.get('wrong_bin_violations')!r}")
    if ev_sum.get("distractor_contact_violations", 1) != 0 or ev_sum.get("collision_violations", 1) != 0:
        raise ValueError("Stage 1 record has distractor or collision contact violations")
    d_disp = ev_sum.get("distractor_max_disp_mm")
    d_ang = ev_sum.get("distractor_max_ang_deg")
    if not isinstance(d_disp, (int, float)) or isinstance(d_disp, bool) or float(d_disp) > 15.0:
        raise ValueError(f"Stage 1 distractor displacement exceeded 15.0 mm: {d_disp!r}")
    if not isinstance(d_ang, (int, float)) or isinstance(d_ang, bool) or float(d_ang) > 20.0:
        raise ValueError(f"Stage 1 distractor rotation exceeded 20.0 deg: {d_ang!r}")

    cam_clr = ev_sum.get("min_wrist_cam_clearance_m")
    if (
        ev_sum.get("camera_clearance_verified") is not True
        or not isinstance(cam_clr, (int, float))
        or isinstance(cam_clr, bool)
        or float(cam_clr) < STRICT_WRIST_CAM_CLEARANCE_M
    ):
        raise ValueError(f"Stage 1 camera clearance check failed: {cam_clr!r}")

    per_cube_final = ev_sum.get("per_cube_final_bin")
    if not isinstance(per_cube_final, Mapping) or dict(per_cube_final) != norm_c2b:
        raise ValueError(
            f"Stage 1 per_cube_final_bin {per_cube_final!r} does not match prompt assignment {norm_c2b!r}"
        )

    seed = record.get("seed")
    if seed is not None:
        if type(seed) is not int or seed < 0:
            raise ValueError(f"Stage 1 record seed must be strict non-negative int, got {seed!r}")
        seed_check = check_seed_pool_conflicts([seed], purpose=seed_purpose, allowed_pools=allow_seed_pools)
        if not seed_check["ok"]:
            raise ValueError(f"Stage 1 record seed {seed} conflicts with reserved pools: {seed_check['conflicts']}")

    npz_sha_verified = False
    npz_path_raw = record.get("cert_npz_path")
    npz_sha_recorded = record.get("cert_npz_sha256")
    if verify_npz_bytes and npz_path_raw is not None:
        np_p = Path(str(npz_path_raw)).expanduser().resolve()
        if not np_p.is_file() or np_p.stat().st_size <= 0:
            raise FileNotFoundError(f"Stage 1 cert_npz_path missing or empty: {np_p}")
        actual_sha = sha256_file(np_p)
        if not isinstance(npz_sha_recorded, str) or actual_sha != npz_sha_recorded:
            raise ValueError(
                f"Stage 1 cert NPZ bytes tampered: actual={actual_sha} != recorded={npz_sha_recorded!r}"
            )
        with np.load(np_p, allow_pickle=False) as arc:
            if "actions_12" in arc.files:
                act = np.asarray(arc["actions_12"], dtype=np.float64)
                if act.ndim != 2 or act.shape[1] != 12 or act.shape[0] == 0 or not np.isfinite(act).all():
                    raise ValueError(f"Invalid actions_12 array in {np_p.name}: shape={act.shape}")
        npz_sha_verified = True

    return {
        "ok": True,
        "task_id": MULTICOLOR_SORT_TASK_ID,
        "seed": seed,
        "prompt": canon_prompt,
        "color_to_bin": norm_c2b,
        "cross_arm_handover_count": ho_count,
        "handover_directions": [str(h["direction"]) for h in ho_list],
        "npz_sha_verified": npz_sha_verified,
        "qualification_status": "unqualified",
    }


def extract_multicolor_sort_stage2_metadata(
    stage1_record: Mapping[str, Any],
    *,
    seed_purpose: str = "fresh_generation",
    allow_seed_pools: Sequence[str] | None = None,
    verify_npz_bytes: bool = True,
) -> dict[str, Any]:
    """Validate Stage 1 record and extract Stage 2 prompt & LeRobot v3 export metadata."""
    val = validate_multicolor_sort_stage1_record(
        stage1_record,
        seed_purpose=seed_purpose,
        allow_seed_pools=allow_seed_pools,
        verify_npz_bytes=verify_npz_bytes,
    )
    ev_sum = stage1_record["evaluator_summary"]
    prompt = val["prompt"]
    c2b = val["color_to_bin"]
    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    assign_sha = hashlib.sha256(
        json.dumps(c2b, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": "so101_multicolor_sort_stage2_metadata_v1",
        "task_id": MULTICOLOR_SORT_TASK_ID,
        "seed": stage1_record.get("seed"),
        "category": stage1_record.get("category", "randomized"),
        "task_prompt": prompt,
        "prompt_sha256": prompt_sha,
        "color_to_bin": c2b,
        "color_match_contract": SAME_COLOR_CONTRACT,
        "bin_colors_rgb": same_color_bin_rgb(c2b),
        "assignment_sha256": assign_sha,
        "cross_arm_handovers": list(ev_sum.get("verified_handovers", [])),
        "cross_arm_handover_count": int(val["cross_arm_handover_count"]),
        "target_cubes": list(ev_sum.get("target_cubes", sorted(c2b.keys()))),
        "distractors": list(ev_sum.get("distractors", [])),
        "bins_xy_usd": dict(ev_sum.get("bins_xy_usd", {})),
        "camera_keys": list(M16_CAMERA_KEYS),
        "control_hz": int(M16_CONTROL_HZ),
        "qualification_status": "unqualified",
        "live_gpu_qualified": False,
        "cert_npz_sha256": stage1_record.get("cert_npz_sha256"),
    }


__all__ = [
    "MULTICOLOR_SORT_BIN_ATTR_MAP",
    "MULTICOLOR_SORT_CUBE_ATTR_MAP",
    "MULTICOLOR_SORT_DISTRACTOR_ATTR_MAP",
    "MULTICOLOR_SORT_STATIC_PRIMS",
    "TaskContactBinding",
    "build_multicolor_sort_contact_bindings",
    "build_multicolor_sort_native_scene_cfg",
    "build_task_contact_bindings",
    "extract_multicolor_sort_stage2_metadata",
    "validate_multicolor_sort_stage1_record",
    "validate_task_contact_graph",
]
