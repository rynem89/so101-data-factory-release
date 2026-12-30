"""Strict YAML/JSON user-facing configuration loader for SO-101 Data Factory.

Validates task, generator, hardware profile, physics backend, renderer, resolution,
arm layout, home pose, camera presets/poses, demo count, seed range, parallelism,
and task-specific scene overrides fail-closed with duplicate-key and unknown-key
rejection. Never runs GPU simulation or claims qualification.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bimanual_so101.core.task_contract import ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
from bimanual_so101.sim.task_scene_builders import (
    build_cloth_conditional_scene_blueprint,
    build_task_native_scene_cfg,
    validate_camera_customization,
)

from .contracts import (
    canonical_so101_embodiment,
    check_seed_pool_conflicts,
    compute_factory_scene_identity,
    compute_run_request_digest,
    normalize_custom_camera_poses,
    validate_factory_combination,
)
from .generators import validate_task_scene_overrides
from .profiles import get_hardware_profile, resolve_render_config
from .tasks import get_task_spec

FACTORY_CONFIG_SCHEMA_VERSION = "so101_factory_config_v1"
MAX_BEGINNER_PLAN_COUNT: int = 20

_ALLOWED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "task_id",
        "generator_id",
        "profile_id",
        "environment_profile",
        "physics_backend",
        "renderer_variant",
        "resolution_hw",
        "arm_layout_preset",
        "home_pose_preset",
        "overview_camera_preset",
        "custom_camera_poses",
        "category",
        "count",
        "seed_base",
        "seed_purpose",
        "cpu_workers",
        "num_cert_envs",
        "num_render_envs",
        "scene_overrides",
        "allow_unqualified",
        "allow_clean100_repro",
        "quota_tight",
        "notes",
    }
)


def _load_structured_strict(path: Path) -> Mapping[str, Any]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Factory config file missing or empty: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            obj: dict[str, Any] = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
                obj[k] = v
            return obj

        doc = json.loads(text, object_pairs_hook=_no_dups)
    elif suffix in (".yaml", ".yml"):
        import yaml

        class _StrictSafeLoader(yaml.SafeLoader):
            pass

        def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
            mapping: dict[Any, Any] = {}
            for key_node, value_node in node.value:
                key = loader.construct_object(key_node, deep=deep)
                if key in mapping:
                    raise ValueError(f"Duplicate YAML key {key!r} in {path.name}")
                mapping[key] = loader.construct_object(value_node, deep=deep)
            return mapping

        _StrictSafeLoader.add_constructor(
            yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
            _construct_mapping,
        )
        doc = yaml.load(text, Loader=_StrictSafeLoader)
    else:
        raise ValueError(f"Unsupported config file extension {suffix!r}; expected .yaml, .yml, or .json")
    if not isinstance(doc, Mapping):
        raise ValueError(f"Factory config root must be a mapping/object in {path.name}")
    return doc


def _strict_int(name: str, val: Any, *, min_val: int = 0, max_val: int | None = None) -> int:
    if type(val) is not int:
        raise ValueError(f"Config {name!r} must be strict int, got {val!r}")
    if val < min_val or (max_val is not None and val > max_val):
        raise ValueError(f"Config {name!r}={val} out of bounds [{min_val}, {max_val}]")
    return val


def _strict_bool(name: str, val: Any) -> bool:
    if type(val) is not bool:
        raise ValueError(f"Config {name!r} must be strict bool, got {val!r}")
    return val


@dataclass(frozen=True)
class FactoryRunConfig:
    """Validated user-facing SO-101 Data Factory run configuration."""

    schema_version: str
    task_id: str
    profile_id: str = "cpu_dev_only"
    generator_id: str | None = None
    environment_profile: str = ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
    physics_backend: str | None = None
    renderer_variant: str | None = None
    resolution_hw: tuple[int, int] | None = None
    arm_layout_preset: str = "tabletop_parallel_v1"
    home_pose_preset: str = "folded_home_v1"
    overview_camera_preset: str | None = None
    custom_camera_poses: dict[str, dict[str, Any]] = field(default_factory=dict)
    category: str | None = None
    count: int = 1
    seed_base: int = 985100
    seed_purpose: str = "fresh_generation"
    cpu_workers: int = 2
    num_cert_envs: int | None = None
    num_render_envs: int | None = None
    scene_overrides: dict[str, Any] = field(default_factory=dict)
    allow_unqualified: bool = False
    allow_clean100_repro: bool = False
    quota_tight: bool = False
    notes: str = ""
    source_path: str | None = None

    def config_digest(self) -> str:
        """Deterministic SHA-256 over semantic config fields (excludes ``source_path`` and ``notes``)."""
        import hashlib

        semantic = self.to_dict()
        semantic.pop("source_path", None)
        semantic.pop("notes", None)
        encoded = json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "generator_id": self.generator_id,
            "profile_id": self.profile_id,
            "environment_profile": self.environment_profile,
            "physics_backend": self.physics_backend,
            "renderer_variant": self.renderer_variant,
            "resolution_hw": list(self.resolution_hw) if self.resolution_hw is not None else None,
            "arm_layout_preset": self.arm_layout_preset,
            "home_pose_preset": self.home_pose_preset,
            "overview_camera_preset": self.overview_camera_preset,
            "custom_camera_poses": {k: dict(v) for k, v in self.custom_camera_poses.items()},
            "category": self.category,
            "count": int(self.count),
            "seed_base": int(self.seed_base),
            "seed_purpose": self.seed_purpose,
            "cpu_workers": int(self.cpu_workers),
            "num_cert_envs": self.num_cert_envs,
            "num_render_envs": self.num_render_envs,
            "scene_overrides": dict(self.scene_overrides),
            "allow_unqualified": bool(self.allow_unqualified),
            "allow_clean100_repro": bool(self.allow_clean100_repro),
            "quota_tight": bool(self.quota_tight),
            "notes": self.notes,
            "source_path": self.source_path,
        }


def load_factory_config(path: str | Path) -> FactoryRunConfig:
    """Load and strictly validate a YAML/JSON ``so101_factory_config_v1`` file."""
    p = Path(path).expanduser().resolve()
    raw = _load_structured_strict(p)
    unknown = sorted(set(str(k) for k in raw.keys()) - _ALLOWED_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown config key(s) in {p.name}: {unknown}")
    schema = raw.get("schema_version")
    if schema != FACTORY_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            f"Config schema_version {schema!r} != expected {FACTORY_CONFIG_SCHEMA_VERSION!r} in {p.name}"
        )
    task_id = raw.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"Config 'task_id' must be non-empty string in {p.name}")

    res_hw: tuple[int, int] | None = None
    if raw.get("resolution_hw") is not None:
        r_raw = raw["resolution_hw"]
        if not isinstance(r_raw, (list, tuple)) or len(r_raw) != 2:
            raise ValueError(f"Config 'resolution_hw' must be [H, W], got {r_raw!r}")
        res_hw = (_strict_int("resolution_hw[0]", r_raw[0], min_val=32, max_val=1024), _strict_int("resolution_hw[1]", r_raw[1], min_val=32, max_val=1024))

    raw_poses = raw.get("custom_camera_poses")
    clean_raw_poses: dict[str, dict[str, Any]] = {}
    if raw_poses is not None:
        if not isinstance(raw_poses, Mapping):
            raise ValueError("Config 'custom_camera_poses' must be a mapping")
        for ck, cv in raw_poses.items():
            if not isinstance(cv, Mapping):
                raise ValueError(f"Config 'custom_camera_poses[{ck!r}]' must be a mapping, got {type(cv).__name__}")
            clean_raw_poses[str(ck)] = dict(cv)
        clean_raw_poses = normalize_custom_camera_poses(clean_raw_poses)
    raw_ov = raw.get("scene_overrides")
    if raw_ov is not None and not isinstance(raw_ov, Mapping):
        raise ValueError("Config 'scene_overrides' must be a mapping")

    seed_purpose = str(raw.get("seed_purpose", "fresh_generation"))
    if seed_purpose not in ("fresh_generation", "clean100_repro"):
        raise ValueError(f"Invalid seed_purpose {seed_purpose!r}; expected 'fresh_generation' or 'clean100_repro'")

    def _opt_str(key: str, default: str | None = None) -> str | None:
        if key not in raw or raw[key] is None:
            return default
        val = raw[key]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Config {key!r} must be a non-empty string or null")
        return val.strip()

    num_cert = None if raw.get("num_cert_envs") is None else _strict_int("num_cert_envs", raw["num_cert_envs"], min_val=1, max_val=256)
    num_render = None if raw.get("num_render_envs") is None else _strict_int("num_render_envs", raw["num_render_envs"], min_val=1, max_val=256)

    return FactoryRunConfig(
        schema_version=FACTORY_CONFIG_SCHEMA_VERSION,
        task_id=task_id.strip(),
        generator_id=_opt_str("generator_id"),
        profile_id=_opt_str("profile_id", "cpu_dev_only") or "cpu_dev_only",
        environment_profile=_opt_str("environment_profile", ENV_PROFILE_HYBRID_LEGACY_OVERHEAD) or ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        physics_backend=_opt_str("physics_backend"),
        renderer_variant=_opt_str("renderer_variant"),
        resolution_hw=res_hw,
        arm_layout_preset=_opt_str("arm_layout_preset", "tabletop_parallel_v1") or "tabletop_parallel_v1",
        home_pose_preset=_opt_str("home_pose_preset", "folded_home_v1") or "folded_home_v1",
        overview_camera_preset=_opt_str("overview_camera_preset"),
        custom_camera_poses=clean_raw_poses,
        category=_opt_str("category"),
        count=_strict_int("count", raw.get("count", 1), min_val=1, max_val=MAX_BEGINNER_PLAN_COUNT),
        seed_base=_strict_int("seed_base", raw.get("seed_base", 985100), min_val=0),
        seed_purpose=seed_purpose,
        cpu_workers=_strict_int("cpu_workers", raw.get("cpu_workers", 2), min_val=1, max_val=2),
        num_cert_envs=num_cert,
        num_render_envs=num_render,
        scene_overrides=dict(raw_ov or {}),
        allow_unqualified=_strict_bool("allow_unqualified", raw.get("allow_unqualified", False)),
        allow_clean100_repro=_strict_bool("allow_clean100_repro", raw.get("allow_clean100_repro", False)),
        quota_tight=_strict_bool("quota_tight", raw.get("quota_tight", False)),
        notes=str(raw.get("notes", "")),
        source_path=str(p),
    )


def evaluate_factory_config(
    cfg: FactoryRunConfig,
    *,
    allow_unqualified_override: bool = False,
    check_native_scene: bool = False,
) -> dict[str, Any]:
    """Validate a :class:`FactoryRunConfig` against registries, cameras, seeds, and native scenes."""
    task = get_task_spec(cfg.task_id)
    profile = get_hardware_profile(cfg.profile_id)
    emb = canonical_so101_embodiment(
        arm_layout_preset=cfg.arm_layout_preset,
        home_pose_preset=cfg.home_pose_preset,
    )
    overrides = validate_task_scene_overrides(task.task_id, cfg.scene_overrides)
    physics = cfg.physics_backend or ("none" if profile.profile_id == "cpu_dev_only" else profile.default_physics_backend)
    render_cfg = resolve_render_config(
        profile,
        renderer_variant=cfg.renderer_variant,
        resolution_hw=cfg.resolution_hw,
        environment_profile=cfg.environment_profile,
    )
    res_hw, ov_preset_spec, clean_poses = validate_camera_customization(
        resolution_hw=render_cfg.resolution_hw,
        overview_camera_preset=cfg.overview_camera_preset,
        custom_camera_poses=cfg.custom_camera_poses,
    )
    clean_poses_json = normalize_custom_camera_poses(clean_poses)
    allow_unq = bool(cfg.allow_unqualified or allow_unqualified_override)
    gen_id = cfg.generator_id or task.default_generator_id
    gate = validate_factory_combination(
        task,
        emb,
        profile,
        physics,
        render_cfg,
        generator_id=gen_id,
        scene_overrides=overrides,
        overview_camera_preset=cfg.overview_camera_preset,
        custom_camera_poses=clean_poses_json,
        num_cert_envs=cfg.num_cert_envs,
        num_render_envs=cfg.num_render_envs,
        allow_unqualified=allow_unq,
    )
    if cfg.category is not None and cfg.category not in task.categories:
        raise ValueError(f"Invalid category {cfg.category!r} for {task.task_id!r}; expected one of {task.categories}")

    seeds = [int(cfg.seed_base) + i for i in range(int(cfg.count))]
    seed_purpose = "clean100_repro" if cfg.allow_clean100_repro else cfg.seed_purpose
    seed_check = check_seed_pool_conflicts(seeds, purpose=seed_purpose)

    native_check: dict[str, Any] = {"checked": bool(check_native_scene), "ok": None}
    if check_native_scene:
        if task.task_id == "cloth_half_fold_v0":
            try:
                bp = build_cloth_conditional_scene_blueprint(
                    physics_backend=physics,
                    renderer_variant=render_cfg.renderer_variant,
                    num_envs=max(1, int(cfg.num_cert_envs or profile.num_cert_envs or 1)),
                    arm_layout_preset=cfg.arm_layout_preset,
                    home_pose_preset=cfg.home_pose_preset,
                    resolution_hw=res_hw,
                    enable_cameras=(render_cfg.renderer_variant != "none"),
                )
                native_check = {
                    "checked": True,
                    "ok": True,
                    "builder": "build_cloth_conditional_scene_blueprint",
                    "scene_cls": type(bp.scene).__name__,
                    "contact_sensors_enabled": bool(bp.contact_sensors_enabled),
                    "qualification_status": bp.qualification_status,
                    "public_release_excluded": bool(bp.public_release_excluded),
                    "known_runtime_blockers": list(bp.known_runtime_blockers),
                }
            except Exception as exc:  # noqa: BLE001
                native_check = {
                    "checked": True,
                    "ok": False,
                    "builder": "build_cloth_conditional_scene_blueprint",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        elif task.task_id == "bimanual_cloth_fold_v1":
            if physics == "none":
                native_check = {
                    "checked": True,
                    "ok": True,
                    "builder": "build_bimanual_cloth_deformable_scene_blueprint",
                    "skipped_reason": "physics_backend='none' (CPU-only hover-surrogate preview profile)",
                }
            else:
                try:
                    from bimanual_so101.sim.scene_bimanual_cloth import (
                        build_bimanual_cloth_deformable_scene_blueprint,
                    )

                    bp_kwargs: dict[str, Any] = {
                        "physics_backend": physics,
                        "renderer_variant": render_cfg.renderer_variant,
                        "num_envs": max(1, int(cfg.num_cert_envs or profile.num_cert_envs or 1)),
                        "arm_layout_preset": cfg.arm_layout_preset,
                        "home_pose_preset": cfg.home_pose_preset,
                        "resolution_hw": res_hw,
                        "enable_cameras": (render_cfg.renderer_variant != "none"),
                        "overview_camera_preset": cfg.overview_camera_preset,
                        "custom_camera_poses": clean_poses or None,
                    }
                    if "cloth_width_x_m" in overrides:
                        bp_kwargs["cloth_width_x_m"] = float(overrides["cloth_width_x_m"])
                    if "cloth_depth_y_m" in overrides:
                        bp_kwargs["cloth_depth_y_m"] = float(overrides["cloth_depth_y_m"])
                    if "cloth_center_xy_m" in overrides:
                        cxy = overrides["cloth_center_xy_m"]
                        bp_kwargs["cloth_center_xy_m"] = (float(cxy[0]), float(cxy[1]))
                    bp = build_bimanual_cloth_deformable_scene_blueprint(**bp_kwargs)
                    native_check = {
                        "checked": True,
                        "ok": True,
                        "builder": "build_bimanual_cloth_deformable_scene_blueprint",
                        "scene_cls": type(bp.scene).__name__,
                        "contact_sensors_enabled": bool(bp.contact_sensors_enabled),
                        "qualification_status": bp.qualification_status,
                        "public_release_excluded": bool(bp.public_release_excluded),
                        "pinch_physically_possible": bool(bp.pinch_feasibility_hold["pinch_physically_possible"]),
                        "known_runtime_blockers": list(bp.known_runtime_blockers),
                    }
                except Exception as exc:  # noqa: BLE001
                    native_check = {
                        "checked": True,
                        "ok": False,
                        "builder": "build_bimanual_cloth_deformable_scene_blueprint",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
        elif task.task_id == "cooperative_stack_cpu_v0":
            if physics == "none":
                native_check = {
                    "checked": True,
                    "ok": True,
                    "native_scene_implemented": False,
                    "skipped_reason": "cooperative_stack_cpu_v0 is CPU-only research HOLD (no native scene/evaluator/Stage1/Stage2 implemented)",
                }
            else:
                native_check = {
                    "checked": True,
                    "ok": False,
                    "native_scene_implemented": False,
                    "error": "cooperative_stack_cpu_v0 has no native scene; physics_backend must be 'none'",
                }
        else:
            if physics == "none":
                native_check = {
                    "checked": True,
                    "ok": True,
                    "skipped_reason": "physics_backend='none' (CPU-only profile)",
                }
            else:
                try:
                    ns = build_task_native_scene_cfg(
                        task.task_id,
                        physics_backend=physics,
                        renderer_variant=render_cfg.renderer_variant,
                        motor_profile_name=("ov_physx_fallback" if physics == "ov_physx" else "m3_no_passive_damping"),
                        num_envs=max(1, int(cfg.num_cert_envs or profile.num_cert_envs or 1)),
                        enable_cameras=(render_cfg.renderer_variant != "none"),
                        enable_contacts=True,
                        environment_profile=cfg.environment_profile,
                        arm_layout_preset=cfg.arm_layout_preset,
                        home_pose_preset=cfg.home_pose_preset,
                        resolution_hw=res_hw,
                        overview_camera_preset=cfg.overview_camera_preset,
                        custom_camera_poses=clean_poses or None,
                        scene_overrides=overrides or None,
                    )
                    native_check = {
                        "checked": True,
                        "ok": True,
                        "builder": "build_task_native_scene_cfg",
                        "scene_cls": type(ns.scene).__name__,
                        "dynamic_prims": list(ns.dynamic_prims),
                        "static_prims": list(ns.static_prims),
                        "canonical_qualified": bool(ns.canonical_qualified),
                        "contact_binding_count": len(getattr(ns, "contact_bindings", ())),
                    }
                except Exception as exc:  # noqa: BLE001
                    native_check = {
                        "checked": True,
                        "ok": False,
                        "builder": "build_task_native_scene_cfg",
                        "error": f"{type(exc).__name__}: {exc}",
                    }

    cfg_digest = cfg.config_digest()
    effective_scene_digest = compute_factory_scene_identity(
        task_id=task.task_id,
        template_scene_digest=task.scene_spec.spec_digest(),
        embodiment_digest=emb.spec_digest(),
        environment_profile=cfg.environment_profile,
        arm_layout_preset=cfg.arm_layout_preset,
        home_pose_preset=cfg.home_pose_preset,
        applied_overrides=overrides,
        renderer_variant=render_cfg.renderer_variant,
        resolution_hw=res_hw,
        overview_camera_preset=cfg.overview_camera_preset,
        custom_camera_poses=clean_poses_json,
    )
    run_request_digest = compute_run_request_digest(
        {
            "config_digest": cfg_digest,
            "effective_scene_digest": effective_scene_digest,
            "task_id": task.task_id,
            "generator_id": gen_id,
            "profile_id": profile.profile_id,
            "effective_physics_backend": physics,
            "effective_renderer_variant": render_cfg.renderer_variant,
            "effective_resolution_hw": list(res_hw),
            "seeds": seeds,
            "seed_purpose": seed_purpose,
            "quota_tight": bool(cfg.quota_tight),
            "allow_unqualified": allow_unq,
        }
    )
    native_ok = (native_check["ok"] is not False) if check_native_scene else True
    gate_ok = gate["status"] in ("qualified_for_live_gpu", "cpu_plan_candidate_only")
    overall_ok = bool(gate_ok and seed_check["ok"] and native_ok)
    return {
        "ok": overall_ok,
        "status": gate["status"] if (seed_check["ok"] and native_ok) else "HOLD",
        "config": cfg.to_dict(),
        "config_digest": cfg_digest,
        "effective_scene_digest": effective_scene_digest,
        "run_request_digest": run_request_digest,
        "effective_physics_backend": physics,
        "effective_renderer_variant": render_cfg.renderer_variant,
        "effective_resolution_hw": list(res_hw),
        "overview_camera_preset_resolved": bool(ov_preset_spec is not None),
        "custom_camera_poses": clean_poses_json,
        "applied_overrides": overrides,
        "gate": gate,
        "seed_check": seed_check,
        "scaled_camera_intrinsics": render_cfg.scaled_camera_intrinsics(),
        "native_scene_check": native_check,
        "embodiment_digest": emb.spec_digest(),
        "scene_digest": task.scene_spec.spec_digest(),
        "gpu_touched": False,
    }


__all__ = [
    "FACTORY_CONFIG_SCHEMA_VERSION",
    "MAX_BEGINNER_PLAN_COUNT",
    "FactoryRunConfig",
    "evaluate_factory_config",
    "load_factory_config",
]
