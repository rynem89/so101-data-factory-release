"""Isolated deformable physics scene blueprint and Stage 1/2 HOLD gate for ``bimanual_cloth_fold_v1``.

Clean-room original module for ``bimanual_cloth_fold_v1``:
  - ``build_bimanual_cloth_deformable_scene_blueprint`` builds an explicit Isaac Lab 3.1
    ``DeformableObjectCfg`` + ``CouplerProxyCfg`` blueprint coupling MJWarp rigid SO-101
    arms + table with Newton VBD deformable cloth. Hard-refuses rigid-only backends
    (``ov_physx``, ``newton_steel``) and ``newton_optix`` (when cameras are enabled).
  - ``validate_bimanual_cloth_stage1_hold`` provides a fail-closed Stage 1/2 gate hook
    explicitly refusing live Stage 1/2 dispatch while SO-101 ``pinch_feasibility_hold``
    (``pinch_physically_possible=False``) or Newton 1.9 ``CouplerSolver`` parity remains
    unresolved.

Never launches Kit, allocates CUDA memory, or steps physics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from bimanual_so101.core.geometry import TABLE_BOX
from bimanual_so101.core.quaternions import QUAT_IDENTITY_XYZW
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    M16_DECIMATION,
    M16_PHYSICS_HZ,
    build_contract_for_profile,
)
from bimanual_so101.factory.tasks.bimanual_cloth_fold import (
    BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M,
    BIMANUAL_CLOTH_DEFAULT_DEPTH_Y_M,
    BIMANUAL_CLOTH_DEFAULT_WIDTH_X_M,
    BIMANUAL_CLOTH_MIN_PINCH_SPAN_M,
    BIMANUAL_CLOTH_OWNERSHIP_METADATA,
    BIMANUAL_CLOTH_PINCH_JAW_RAD,
    BIMANUAL_CLOTH_PRIM_NAME,
    BIMANUAL_CLOTH_TASK_ID,
    build_deformable_solver_hold,
    build_pinch_feasibility_hold,
)
from bimanual_so101.sim.task_scene_builders import (
    _apply_camera_cfgs,
    _build_task_arm_cfg,
    _make_kinematic_cuboid_cfg,
    validate_camera_customization,
)

BIMANUAL_CLOTH_SUPPORTED_DEFORMABLE_BACKENDS: frozenset[str] = frozenset(
    {"mjwarp_vbd", "newton_vbd_coupler", "newton_mjwarp"}
)
BIMANUAL_CLOTH_FORBIDDEN_RIGID_BACKENDS: frozenset[str] = frozenset({"ov_physx", "newton_steel"})


def build_bimanual_cloth_deformable_scene_blueprint(
    *,
    physics_backend: str = "mjwarp_vbd",
    renderer_variant: str = "newton_warp",
    num_envs: int = 1,
    cloth_width_x_m: float = BIMANUAL_CLOTH_DEFAULT_WIDTH_X_M,
    cloth_depth_y_m: float = BIMANUAL_CLOTH_DEFAULT_DEPTH_Y_M,
    cloth_center_xy_m: tuple[float, float] = BIMANUAL_CLOTH_DEFAULT_CENTER_XY_M,
    edge_refinement_m: float = 0.0125,
    particle_radius_m: float = 0.002,
    shape_margin_m: float = 0.0,
    areal_density_kg_m2: float = 0.22,
    soft_contact_gap_m: float = 0.004,
    jaw_pinch_rad: float = BIMANUAL_CLOTH_PINCH_JAW_RAD,
    arm_layout_preset: str = "tabletop_parallel_v1",
    home_pose_preset: str = "folded_home_v1",
    resolution_hw: tuple[int, int] = (480, 480),
    enable_cameras: bool = False,
    overview_camera_preset: str | None = None,
    custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
    robot_usd_path: str | Path | None = None,
) -> SimpleNamespace:
    """Build an isolated, unqualified native deformable blueprint (MJWarp rigid + Newton VBD cloth).

    Hard-refuses rigid-only backends (``ov_physx``, ``newton_steel``) and ``newton_optix``
    when cameras are enabled. Never alters any rigid scene preset or guard.
    """
    backend = str(physics_backend)
    if backend in BIMANUAL_CLOTH_FORBIDDEN_RIGID_BACKENDS:
        raise ValueError(
            f"bimanual_cloth_fold_v1 hard-refuses rigid-only physics_backend={backend!r}; "
            f"deformable cloth requires one of {sorted(BIMANUAL_CLOTH_SUPPORTED_DEFORMABLE_BACKENDS)} "
            "(MJWarp rigid arms + Newton VBD deformable cloth)."
        )
    if backend not in BIMANUAL_CLOTH_SUPPORTED_DEFORMABLE_BACKENDS:
        raise ValueError(
            f"Unsupported physics_backend={backend!r} for bimanual_cloth_fold_v1; "
            f"expected one of {sorted(BIMANUAL_CLOTH_SUPPORTED_DEFORMABLE_BACKENDS)}."
        )
    if enable_cameras and str(renderer_variant) == "newton_optix":
        raise ValueError(
            "Renderer 'newton_optix' does NOT support deformable cloth surfaces in Isaac Lab 3.1; "
            "use 'newton_warp' or disable cameras."
        )
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError(f"num_envs must be strict int >= 1, got {num_envs!r}")
    if (
        not math.isfinite(float(cloth_width_x_m))
        or not math.isfinite(float(cloth_depth_y_m))
        or float(cloth_width_x_m) < BIMANUAL_CLOTH_MIN_PINCH_SPAN_M + 0.02
        or float(cloth_depth_y_m) < 0.08
    ):
        raise ValueError(
            f"Invalid cloth dimensions ({cloth_width_x_m}, {cloth_depth_y_m}); width must support >= 0.10 m pinch span."
        )
    if float(particle_radius_m) <= 0.0 or float(areal_density_kg_m2) <= 0.0 or float(edge_refinement_m) <= 0.0:
        raise ValueError("particle_radius_m, areal_density_kg_m2, and edge_refinement_m must be positive")

    res_hw, ov_preset_spec, clean_poses = validate_camera_customization(
        resolution_hw=resolution_hw,
        overview_camera_preset=overview_camera_preset,
        custom_camera_poses=custom_camera_poses,
    )

    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.sim.schemas.schemas_cfg import OmniPhysicsDeformableBodyCfg
    from isaaclab.sim.spawners.meshes import MeshRectangleCfg
    from isaaclab.utils import configclass
    from isaaclab_newton.physics import (
        MJWarpSolverCfg,
        NewtonCfg,
        NewtonCollisionPipelineCfg,
        NewtonShapeCfg,
        VBDSolverCfg,
    )
    from isaaclab_newton.physics.coupling import (
        CouplerEntryCfg,
        CouplerProxyCfg,
        CouplerProxyMappingCfg,
    )
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.materials import NewtonSurfaceDeformableMaterialCfg

    cloth_cfg = DeformableObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{BIMANUAL_CLOTH_PRIM_NAME}",
        spawn=MeshRectangleCfg(
            size=(float(cloth_width_x_m), float(cloth_depth_y_m)),
            edge_refinement=float(edge_refinement_m),
            surface_deformable_props=[OmniPhysicsDeformableBodyCfg(deformable_body_enabled=True)],
            collision_props=[
                NewtonCollisionCfg(contact_margin=float(shape_margin_m), contact_gap=float(soft_contact_gap_m))
            ],
            physics_material=NewtonSurfaceDeformableMaterialCfg(
                density=float(areal_density_kg_m2),
                particle_radius=float(particle_radius_m),
                tri_ke=1.0e4,
                tri_ka=1.0e4,
                tri_kd=1.5e-6,
                edge_ke=5.0,
                edge_kd=1.0e-2,
            ),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.24, 0.46, 0.68), roughness=0.82),
        ),
        init_state=DeformableObjectCfg.InitialStateCfg(
            pos=(float(cloth_center_xy_m[0]), float(cloth_center_xy_m[1]), float(particle_radius_m)),
            rot=QUAT_IDENTITY_XYZW,
        ),
    )

    fields: dict[str, Any] = {
        "__annotations__": {},
        "left_arm": _build_task_arm_cfg(
            "left",
            motor_profile_name="m3_no_passive_damping",
            arm_layout_preset=arm_layout_preset,
            home_pose_preset=home_pose_preset,
            robot_usd_path=robot_usd_path,
        ),
        "right_arm": _build_task_arm_cfg(
            "right",
            motor_profile_name="m3_no_passive_damping",
            arm_layout_preset=arm_layout_preset,
            home_pose_preset=home_pose_preset,
            robot_usd_path=robot_usd_path,
        ),
        "table": _make_kinematic_cuboid_cfg(
            "{ENV_REGEX_NS}/Table",
            TABLE_BOX.size,
            TABLE_BOX.position,
            TABLE_BOX.color_rgb,
        ),
        "fold_cloth": cloth_cfg,
        "light": AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim.DomeLightCfg(intensity=2500.0, color=(0.75, 0.75, 0.75)),
        ),
    }

    if enable_cameras and str(renderer_variant) != "none":
        contract = build_contract_for_profile(ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)
        _apply_camera_cfgs(
            fields,
            contract=contract,
            renderer_variant=str(renderer_variant),
            resolution_hw=res_hw,
            ov_preset_spec=ov_preset_spec,
            clean_poses=clean_poses,
            enable_cameras=True,
            enable_shadows=True,
            async_rendering=False,
        )

    fields["__annotations__"] = {
        k: (type(v) if v is not None else Any) for k, v in fields.items() if k != "__annotations__"
    }
    scene_cls = configclass(type("BimanualClothFoldBlueprintSceneCfg", (InteractiveSceneCfg,), fields))
    scene_cfg = scene_cls(num_envs=int(num_envs), env_spacing=4.0)

    coupler_cfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name="rigid_so101_arms",
                solver_cfg=MJWarpSolverCfg(
                    solver="newton",
                    integrator="implicitfast",
                    njmax=600,
                    nconmax=600,
                    iterations=100,
                    ls_iterations=15,
                    use_mujoco_contacts=False,
                ),
                bodies=[
                    "{ENV_REGEX_NS}/Left_Robot",
                    "{ENV_REGEX_NS}/Right_Robot",
                    "{ENV_REGEX_NS}/Table",
                ],
                include_child_joints=True,
                include_body_shapes=True,
                substeps=1,
            ),
            CouplerEntryCfg(
                name="deformable_cloth_vbd",
                solver_cfg=VBDSolverCfg(
                    iterations=10,
                    integrate_with_external_rigid_solver=True,
                    update_joint_state=False,
                    particle_enable_self_contact=True,
                    particle_self_contact_radius=float(particle_radius_m),
                    particle_self_contact_margin=float(particle_radius_m),
                ),
                all_particles=True,
                substeps=2,
            ),
        ],
        proxies=[
            CouplerProxyMappingCfg(
                source="rigid_so101_arms",
                destination="deformable_cloth_vbd",
                bodies=[
                    "{ENV_REGEX_NS}/Left_Robot",
                    "{ENV_REGEX_NS}/Right_Robot",
                    "{ENV_REGEX_NS}/Table",
                ],
                mode="lagged",
                proxy_relaxation=1.0,
            ),
        ],
        iterations=1,
    )

    physics_cfg = NewtonCfg(
        solver_cfg=coupler_cfg,
        collision_cfg=NewtonCollisionPipelineCfg(
            soft_contact_gap=float(soft_contact_gap_m),
            enable_rigid_soft_full_surface_contact=True,
        ),
        default_shape_cfg=NewtonShapeCfg(margin=float(shape_margin_m), gap=0.002),
        num_substeps=2,
        debug_mode=True,
    )
    sim_cfg = SimulationCfg(
        dt=1.0 / float(M16_PHYSICS_HZ),
        render_interval=M16_DECIMATION if enable_cameras else 1,
        physics=physics_cfg,
    )

    pinch_hold = build_pinch_feasibility_hold(
        jaw_pinch_rad=jaw_pinch_rad,
        particle_radius_m=particle_radius_m,
        shape_margin_m=shape_margin_m,
    )
    solver_hold = build_deformable_solver_hold()

    return SimpleNamespace(
        sim=sim_cfg,
        scene=scene_cfg,
        coupler_cfg=coupler_cfg,
        cloth_cfg=cloth_cfg,
        task_id=BIMANUAL_CLOTH_TASK_ID,
        cloth_prim_name=BIMANUAL_CLOTH_PRIM_NAME,
        physics_backend=backend,
        canonical_deformable_backend="newton_mjwarp",
        renderer_variant=str(renderer_variant),
        contact_sensors_enabled=False,
        contact_sensors_disabled_reason="CouplerSolver.contact_sensors is False in isaaclab==3.1.0",
        qualification_status="unqualified",
        gpu_physics_qualified=False,
        gpu_render_qualified=False,
        sim2real_qualified=False,
        live_gpu_qualified=False,
        live_authorized=False,
        clean_room_original=True,
        public_release_excluded=False,
        ownership_and_license=dict(BIMANUAL_CLOTH_OWNERSHIP_METADATA),
        pinch_feasibility_hold=pinch_hold,
        deformable_solver_hold=solver_hold,
        known_runtime_blockers=solver_hold["blocking_reasons"] + pinch_hold["blocking_reasons"],
        material_density_units="kg/m^2 (areal; newton.ModelBuilder.add_cloth_mesh)",
    )


def validate_bimanual_cloth_stage1_hold(
    *,
    task_id: str = BIMANUAL_CLOTH_TASK_ID,
    physics_backend: str = "mjwarp_vbd",
    stage: str = "stage1",
    jaw_pinch_rad: float = BIMANUAL_CLOTH_PINCH_JAW_RAD,
    particle_radius_m: float = 0.002,
    shape_margin_m: float = 0.0,
    pinch_feasibility_hold: Mapping[str, Any] | None = None,
    deformable_solver_hold: Mapping[str, Any] | None = None,
    request_live_dispatch: bool = True,
    raise_on_hold: bool = True,
) -> dict[str, Any]:
    """Fail-closed Stage 1/2 gate hook refusing live rigid or unqualified deformable dispatch.

    Always evaluates calibrated SO-101 pinch feasibility and Newton 1.9 ``CouplerSolver``
    parity independently of caller hints so HOLDs cannot be silently bypassed.
    """
    eff_stage = str(stage).strip().lower()
    if eff_stage not in ("stage1", "stage2", "stage1_and_stage2"):
        raise ValueError(f"Unsupported stage {stage!r}; expected 'stage1', 'stage2', or 'stage1_and_stage2'")

    backend = str(physics_backend)
    verified_pinch = build_pinch_feasibility_hold(
        jaw_pinch_rad=jaw_pinch_rad,
        particle_radius_m=particle_radius_m,
        shape_margin_m=shape_margin_m,
    )
    verified_solver = build_deformable_solver_hold()

    hold_reasons: list[str] = []
    if str(task_id) != BIMANUAL_CLOTH_TASK_ID:
        hold_reasons.append(f"Unexpected task_id={task_id!r}; expected {BIMANUAL_CLOTH_TASK_ID!r}.")

    if backend in BIMANUAL_CLOTH_FORBIDDEN_RIGID_BACKENDS:
        hold_reasons.append(
            f"Rigid-only backend {backend!r} is hard-refused for live {eff_stage} deformable cloth dispatch."
        )
    elif backend not in BIMANUAL_CLOTH_SUPPORTED_DEFORMABLE_BACKENDS:
        hold_reasons.append(
            f"Backend {backend!r} is not a supported deformable cloth backend "
            f"({sorted(BIMANUAL_CLOTH_SUPPORTED_DEFORMABLE_BACKENDS)})."
        )

    if verified_pinch["hold_active"] or not verified_pinch["pinch_physically_possible"]:
        hold_reasons.append(
            "pinch_feasibility_hold active: pinch_physically_possible=False on calibrated SO-101 USD jaws "
            f"(native={verified_pinch['native_physx_hull_gap_mm']} mm / "
            f"newton={verified_pinch['newton_ready_hull_gap_mm']} mm vs "
            f"2*(r+margin)={verified_pinch['effective_bilateral_contact_thickness_mm']} mm)."
        )
    if pinch_feasibility_hold is not None and (
        pinch_feasibility_hold.get("hold_active", True)
        or not bool(pinch_feasibility_hold.get("pinch_physically_possible", False))
    ):
        if not any("pinch_feasibility_hold" in r for r in hold_reasons):
            hold_reasons.append("Caller pinch_feasibility_hold is active.")

    if verified_solver["hold_active"] or not verified_solver["coupler_solver_parity_verified"]:
        hold_reasons.append(
            "deformable_solver_hold active: Isaac Lab 3.1 CouplerSolver parity unresolved "
            "(CouplerSolver.contact_sensors=False; VBDSolverCfg lacks Newton 1.9 DAT and particle_self_contact_gap)."
        )
    if deformable_solver_hold is not None and (
        deformable_solver_hold.get("hold_active", True)
        or not bool(deformable_solver_hold.get("coupler_solver_parity_verified", False))
    ):
        if not any("deformable_solver_hold" in r for r in hold_reasons):
            hold_reasons.append("Caller deformable_solver_hold is active.")

    if request_live_dispatch:
        hold_reasons.append(
            f"Live {eff_stage} dispatch is refused while bimanual_cloth_fold_v1 remains qualification_status='unqualified'."
        )

    report: dict[str, Any] = {
        "status": "HOLD",
        "task_id": str(task_id),
        "stage": eff_stage,
        "physics_backend": backend,
        "request_live_dispatch": bool(request_live_dispatch),
        "stage1_dispatch_allowed": False,
        "stage2_dispatch_allowed": False,
        "live_authorized": False,
        "qualification_status": "unqualified",
        "gpu_physics_qualified": False,
        "gpu_render_qualified": False,
        "sim2real_qualified": False,
        "pinch_feasibility_hold": verified_pinch,
        "deformable_solver_hold": verified_solver,
        "ownership_and_license": dict(BIMANUAL_CLOTH_OWNERSHIP_METADATA),
        "hold_reasons": hold_reasons,
        "gpu_touched": False,
    }
    if raise_on_hold:
        raise ValueError(
            f"HOLD: {BIMANUAL_CLOTH_TASK_ID} {eff_stage} dispatch refused (backend={backend!r}): "
            + " | ".join(hold_reasons)
        )
    return report


__all__ = [
    "BIMANUAL_CLOTH_FORBIDDEN_RIGID_BACKENDS",
    "BIMANUAL_CLOTH_SUPPORTED_DEFORMABLE_BACKENDS",
    "build_bimanual_cloth_deformable_scene_blueprint",
    "validate_bimanual_cloth_stage1_hold",
]
