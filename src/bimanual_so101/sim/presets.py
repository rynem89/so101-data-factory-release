"""Backend presets for SO-101 manipulation on Isaac Lab v3.1.0 + Newton 1.9.0.

Exposes declarative :class:`PresetCfg` groups for physics engines, renderers,
and visualizers using only fields verified on the installed v3.1.0 config classes.

Visualizer note (Isaac Lab v3.1.0):
    Supported interactive visualizers are ``--viz newton`` (``newton_gl``) and
    ``viser`` (replacing deprecated ``kit`` and ``rerun``, scheduled for removal
    in v3.2). Camera sensor outputs (``Camera`` / ``TiledCamera``) render via the
    configured renderer backend (``ovrtx``, ``newton_optix``, ``newton_warp``) and
    are strictly distinct from the interactive visualizer viewport.
"""

from __future__ import annotations

from typing import Any

from isaaclab.renderers.rtx_renderer_cfg import (
    RtxMinimalShadingMode,
    RtxRenderMode,
    apply_minimal_shading_mode,
    apply_render_mode,
)
from isaaclab.utils import configclass
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
    SteelSolverCfg,
)
from isaaclab_newton.renderers import NewtonOptixRendererCfg, NewtonWarpRendererCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab_tasks.utils.presets import (
    VISUALIZER_PRESET_FIELDS,
    MultiBackendRendererCfg,
    MultiBackendVisualizerCfg,
    PresetCfg,
    set_isaac_rtx_global_settings,
)

SUPPORTED_PHYSICS_BACKENDS: tuple[str, ...] = (
    "newton_mjwarp",
    "newton_steel",
    "ov_physx",
    "isaacsim_physx",
)
SUPPORTED_RENDERER_VARIANTS: tuple[str, ...] = (
    "ovrtx_pathtraced",
    "ovrtx_minimal",
    "ovrtx_minimal_full_mdl",
    "ovrtx_minimal_diffuse_mdl",
    "newton_optix",
    "newton_warp",
    "ovrtx",
    "rtx",
    "isaacsim_rtx",
)
SUPPORTED_VISUALIZERS_V31: tuple[str, ...] = ("none", "newton", "viser")
DEPRECATED_VISUALIZERS_V31: tuple[str, ...] = ("kit", "rerun")

_MINIMAL_SHADING_MAP: dict[str, RtxMinimalShadingMode] = {
    "CONSTANT_DIFFUSE": RtxMinimalShadingMode.CONSTANT_DIFFUSE,
    "DIFFUSE_MDL": RtxMinimalShadingMode.DIFFUSE_MDL,
    "FULL_MDL": RtxMinimalShadingMode.FULL_MDL,
}
_RTX_MODE_MAP: dict[str, RtxRenderMode] = {
    "RealTimePathTracing": RtxRenderMode.REAL_TIME_PATH_TRACING,
    "REAL_TIME_PATH_TRACING": RtxRenderMode.REAL_TIME_PATH_TRACING,
    "Minimal": RtxRenderMode.MINIMAL,
    "MINIMAL": RtxRenderMode.MINIMAL,
}


@configclass
class SO101PhysicsCfg(PresetCfg):
    """Physics backend presets for SO-101 tasks.

    Variants: ``newton_mjwarp`` (default), ``newton_steel``, ``ov_physx``,
    and ``isaacsim_physx``.
    """

    newton_steel: NewtonCfg = NewtonCfg(
        solver_cfg=SteelSolverCfg(
            update_mass_matrix_interval=2,
            use_parallel_streams=True,
            enable_joint_limits=True,
            joint_limit_activation_gap=0.1,
            articulation_constraint_max=1024,
            free_body_constraint_max=64,
            parallel_tree=True,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(),
        default_shape_cfg=NewtonShapeCfg(gap=0.002),
        num_substeps=2,
        debug_mode=False,
    )
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            njmax=600,
            nconmax=600,
            impratio=1.0,
            cone="pyramidal",
            iterations=100,
            ls_iterations=15,
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(),
        default_shape_cfg=NewtonShapeCfg(),
        num_substeps=2,
        debug_mode=False,
    )
    ov_physx: OvPhysxCfg = OvPhysxCfg(
        bounce_threshold_velocity=0.01,
        gpu_max_rigid_patch_count=4 * 5 * 2**15,
        gpu_found_lost_pairs_capacity=2**26,
    )
    isaacsim_physx: PhysxCfg = PhysxCfg(
        bounce_threshold_velocity=0.01,
        gpu_max_rigid_patch_count=4 * 5 * 2**15,
        gpu_found_lost_pairs_capacity=2**26,
        gpu_total_aggregate_pairs_capacity=2**26,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class SO101RendererCfg(MultiBackendRendererCfg):
    """Multi-backend renderer presets defaulting to ``newton_optix``.

    Inherits ``rtx``, ``ovrtx``, ``isaacsim_rtx``, ``newton_warp``, and
    ``newton_optix`` from :class:`MultiBackendRendererCfg`.
    """

    newton_optix: NewtonOptixRendererCfg = NewtonOptixRendererCfg(enable_shadows=True)
    default: NewtonOptixRendererCfg = NewtonOptixRendererCfg(enable_shadows=True)


def build_renderer_cfg(enable_shadows: bool = True) -> SO101RendererCfg:
    """Build a :class:`SO101RendererCfg` with ``enable_shadows`` applied across variants."""
    cfg = SO101RendererCfg()
    cfg.newton_optix.enable_shadows = enable_shadows
    cfg.newton_warp.enable_shadows = enable_shadows
    cfg.ovrtx.enable_shadows = enable_shadows
    cfg.default.enable_shadows = enable_shadows
    set_isaac_rtx_global_settings(cfg, enable_shadows=enable_shadows)
    set_isaac_rtx_global_settings(cfg.rtx, enable_shadows=enable_shadows)
    return cfg


def build_ovrtx_renderer_cfg(
    *,
    enable_shadows: bool = True,
    async_rendering: bool = False,
    log_level: str = "error",
) -> OVRTXRendererCfg:
    """Build an isolated :class:`OVRTXRendererCfg` (kit-less RTX renderer for Newton/OVPhysX)."""
    return OVRTXRendererCfg(
        enable_shadows=bool(enable_shadows),
        async_rendering=bool(async_rendering),
        log_level=str(log_level),
    )


def configure_ovrtx_camera(
    camera_cfg: Any,
    *,
    mode: str = "RealTimePathTracing",
    minimal_shading: str = "FULL_MDL",
    async_rendering: bool = False,
    enable_shadows: bool = True,
) -> Any:
    """Attach OVRTX renderer settings and explicit RTX render mode to a camera config.

    ``RealTimePathTracing`` is the priority default for realistic RGB parity;
    ``Minimal`` is kept strictly separate for throughput ablation benchmarks.
    """
    if mode not in _RTX_MODE_MAP:
        raise ValueError(f"Unsupported OVRTX render mode {mode!r}; expected one of {tuple(_RTX_MODE_MAP)}")
    if minimal_shading not in _MINIMAL_SHADING_MAP:
        raise ValueError(
            f"Unsupported Minimal shading mode {minimal_shading!r}; expected one of {tuple(_MINIMAL_SHADING_MAP)}"
        )
    rtx_mode = _RTX_MODE_MAP[mode]
    shading_enum = _MINIMAL_SHADING_MAP[minimal_shading]
    camera_cfg.renderer_cfg = build_ovrtx_renderer_cfg(
        enable_shadows=enable_shadows,
        async_rendering=async_rendering,
    )
    if not hasattr(camera_cfg, "render_settings") or camera_cfg.render_settings is None:
        camera_cfg.render_settings = {}
    apply_render_mode(camera_cfg, rtx_mode)
    if rtx_mode == RtxRenderMode.MINIMAL:
        apply_minimal_shading_mode(camera_cfg, shading_enum)
    return camera_cfg


def build_physics_cfg(backend: str = "newton_mjwarp") -> NewtonCfg | OvPhysxCfg | PhysxCfg:
    """Return a concrete physics config for ``backend``."""
    presets = SO101PhysicsCfg()
    mapping: dict[str, NewtonCfg | OvPhysxCfg | PhysxCfg] = {
        "newton_mjwarp": presets.newton_mjwarp,
        "newton_steel": presets.newton_steel,
        "ov_physx": presets.ov_physx,
        "isaacsim_physx": presets.isaacsim_physx,
    }
    if backend not in mapping:
        raise ValueError(f"Unsupported physics backend {backend!r}; expected one of {tuple(mapping)}")
    return mapping[backend]


def describe_visualizer_policy() -> dict[str, Any]:
    """Document Isaac Lab v3.1.0 visualizer support vs camera sensor output separation."""
    return {
        "supported_visualizers": list(SUPPORTED_VISUALIZERS_V31),
        "deprecated_visualizers_removed_in_3_2": list(DEPRECATED_VISUALIZERS_V31),
        "camera_output_source": "Camera / TiledCamera sensor buffers (ovrtx | newton_optix | newton_warp)",
        "visualizer_viewport_distinct_from_camera_output": True,
    }


@configclass
class SO101VisualizerCfg(MultiBackendVisualizerCfg):
    """Visualizer presets supporting ``--viz newton`` (``newton_gl``), ``--viz viser``, and ``--viz none``.

    ``--viz kit`` and ``--viz rerun`` are deprecated in Isaac Lab v3.1.0 and removed in v3.2.
    """


__all__ = [
    "DEPRECATED_VISUALIZERS_V31",
    "MultiBackendRendererCfg",
    "MultiBackendVisualizerCfg",
    "NewtonCfg",
    "NewtonCollisionPipelineCfg",
    "NewtonOptixRendererCfg",
    "NewtonWarpRendererCfg",
    "OVRTXRendererCfg",
    "OvPhysxCfg",
    "PhysxCfg",
    "PresetCfg",
    "RtxMinimalShadingMode",
    "RtxRenderMode",
    "SO101PhysicsCfg",
    "SO101RendererCfg",
    "SO101VisualizerCfg",
    "SUPPORTED_PHYSICS_BACKENDS",
    "SUPPORTED_RENDERER_VARIANTS",
    "SUPPORTED_VISUALIZERS_V31",
    "SteelSolverCfg",
    "MJWarpSolverCfg",
    "VISUALIZER_PRESET_FIELDS",
    "apply_minimal_shading_mode",
    "apply_render_mode",
    "build_ovrtx_renderer_cfg",
    "build_physics_cfg",
    "build_renderer_cfg",
    "configure_ovrtx_camera",
    "describe_visualizer_policy",
]
