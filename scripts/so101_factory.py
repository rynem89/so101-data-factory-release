#!/usr/bin/env python3
"""Beginner-friendly CPU-first CLI for the SO-101 Data Factory (planning & inspection).

Provides one guided entry point across tasks, replaceable trajectory generators,
hardware/render profiles, strict Stage 1 certification gating, downstream model
data-contract adapters (ACT/Diffusion worked examples; Pi0.5/GR00T N1.7/Cosmos3 WAM
experimental CPU contracts ONLY), matched generator benchmarking, and pending
DAgger/recovery checks.

IMPORTANT SCOPE:
  - ``plan`` is strictly **CPU planning and inspection only** (NOT directly bridged
    to Stage 1 live certification). Canonical live Stage 1+2 runs use
    ``scripts/run_two_stage_factory.py`` with explicit owner ``--execute --explicit-go``.
  - Never touches GPUs, downloads weights, or runs live simulation.
  - Pass ``--json`` on any subcommand for machine-readable output.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shlex
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_factory_globals() -> None:
    """Lazy-import heavy/non-stdlib factory dependencies only for non-``doctor`` subcommands."""
    if globals().get("_FACTORY_GLOBALS_LOADED"):
        return
    from bimanual_so101.core.arm_layouts import VALID_ARM_LAYOUT_PRESETS
    from bimanual_so101.core.home_poses import VALID_HOME_POSE_PRESETS
    from bimanual_so101.core.paths import (
        ASSET_MANIFEST_JSON_PATH,
        CAMERA_PRESETS_LIBRARY_PATH,
        resolve_robot_usd_path,
    )
    from bimanual_so101.core.task_contract import (
        ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        SUPPORTED_ENV_PROFILES,
    )
    from bimanual_so101.data.clean100_manifest import sha256_file, verify_seed_splits_disjoint
    from bimanual_so101.factory import (
        MAX_BEGINNER_PLAN_COUNT,
        PHYSICS_BACKEND_CAPABILITIES,
        SUPPORTED_RENDERER_VARIANTS,
        RecoveryStageSpec,
        build_factory_job_spec,
        canonical_so101_embodiment,
        check_seed_pool_conflicts,
        compare_generator_receipts,
        compute_factory_scene_identity,
        evaluate_factory_config,
        export_cosmos3_wam_manifest,
        export_groot_v21_dataset,
        export_pi05_rel_cs50_view,
        get_hardware_profile,
        get_model_adapter,
        get_task_allowed_override_keys,
        get_task_spec,
        historical_schedulegen_receipt,
        list_generators,
        list_hardware_profiles,
        list_model_adapters,
        list_tasks,
        load_and_verify_plan_bundles,
        load_factory_config,
        normalize_custom_camera_poses,
        plan_recovery_round,
        plan_task_episodes,
        resolve_render_config,
        validate_act_dataset,
        validate_diffusion_dataset,
        validate_factory_combination,
        validate_stage1_cert_gate,
        validate_task_scene_overrides,
        verify_cosmos3_wam_manifest,
        verify_groot_v21_dataset,
        verify_pi05_rel_cs50_view,
    )

    globals().update(locals())
    globals()["_FACTORY_GLOBALS_LOADED"] = True


def _badge(status: str) -> str:
    return {
        "gpu_qualified": "GPU_QUALIFIED",
        "cpu_verified_only": "CPU_VERIFIED_ONLY",
        "experimental_cpu_contract_only": "EXPERIMENTAL_CPU_CONTRACT_ONLY",
        "unqualified": "UNQUALIFIED",
        "blocked": "BLOCKED",
    }.get(status, status.upper())


def _parse_resolution(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    parts = raw.lower().replace(",", "x").split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected resolution HxW (e.g. 480x480 or 256x256), got {raw!r}")
    return int(parts[0]), int(parts[1])


def _parse_overrides(items: Sequence[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Invalid --override {item!r}; expected key=<JSON value>")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty override key in {item!r}")
        if k in out:
            raise ValueError(f"Duplicate --override key {k!r}")
        v_str = v.strip()
        if not v_str:
            raise ValueError(f"Empty override value for key {k!r}")
        try:
            out[k] = json.loads(v_str)
        except json.JSONDecodeError as exc:
            # Allow bare workspace_mode strings (identifier-like), reject malformed JSON tuples/brackets.
            if all(ch.isalnum() or ch in ("_", "-") for ch in v_str):
                out[k] = v_str
            else:
                raise ValueError(f"Invalid JSON override value for {k!r}: {v_str!r} ({exc})") from exc
    return out


def _parse_custom_camera_poses(items: Sequence[str] | None) -> dict[str, dict[str, Any]]:
    raw: dict[str, Any] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Invalid --custom-camera-pose {item!r}; expected cam=<JSON object>")
        ck, cv = item.split("=", 1)
        ck = ck.strip()
        if not ck:
            raise ValueError(f"Empty camera name in --custom-camera-pose {item!r}")
        if ck in raw:
            raise ValueError(f"Duplicate --custom-camera-pose camera key {ck!r}")
        try:
            decoded = json.loads(cv.strip())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in --custom-camera-pose {ck!r}: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError(f"--custom-camera-pose {ck!r} must decode to a JSON object")
        raw[ck] = decoded
    return normalize_custom_camera_poses(raw)


def _format_custom_camera_pose_flags(custom_camera_poses: Mapping[str, Mapping[str, Any]] | None) -> str:
    norm = normalize_custom_camera_poses(custom_camera_poses)
    if not norm:
        return ""
    parts: list[str] = []
    for cam_name, spec in norm.items():
        compact = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        parts.append(f" --custom-camera-pose {shlex.quote(f'{cam_name}={compact}')}")
    return "".join(parts)


def _print_result(payload: Mapping[str, Any], *, as_json: bool, lines: Sequence[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        for line in lines:
            print(line)


def _cmd_doctor(args: argparse.Namespace) -> int:
    from bimanual_so101.core.doctor_bootstrap import run_stdlib_doctor

    payload = run_stdlib_doctor(
        REPO_ROOT,
        robot_usd_path=args.robot_usd_path,
        analytical_usd_path=args.analytical_usd_path,
        analytical_manifest_path=args.analytical_manifest_path,
        analytical_manifest_sha256=args.analytical_manifest_sha256,
    )
    deps = payload["cpu_dependencies"]
    bins = payload["media_binaries"]
    bundled_ok = all(row["ok"] for row in payload["bundled_assets"])
    dual_st = payload["dual_asset_status"]
    cpu_ready = bool(payload["ok"])
    lines = [
        f"SO-101 Data Factory Doctor (stdlib bootstrap) — Python {payload['python']} | CPU ready: {'YES' if cpu_ready else 'NO'}",
        f"  Packages : {', '.join(f'{k}={v}' for k, v in deps.items())}",
        f"  Media    : {', '.join(f'{k}={v}' for k, v in bins.items())}",
        f"  Assets   : bundled_ok={bundled_ok} | external_robot_usd_present={payload['external_robot_usd_present']} | dual_asset={dual_st['status']}",
        f"  Splits   : disjoint={payload['seed_splits_disjoint']} ({len(payload['seed_split_pool_counts'])} pools)",
        "Next steps:",
        *[f"  $ {cmd}" for cmd in payload["next_steps"]],
    ]
    _print_result(payload, as_json=args.json, lines=lines)
    return 0 if cpu_ready else 1


def _cmd_pose_pack(args: argparse.Namespace) -> int:
    from bimanual_so101.core.pose_pack import (
        build_cpu_equivalent_pose_pack,
        verify_pose_pack_against_calibrated_model,
    )

    try:
        pack = build_cpu_equivalent_pose_pack(
            arm_layout_preset=args.arm_layout,
            home_pose_preset=args.home_pose,
            task_id=args.task,
        )
        parity_report: dict[str, Any] | None = None
        dual_args = [
            args.analytical_usd_path is not None,
            args.analytical_manifest_path is not None,
            bool(args.analytical_manifest_sha256),
        ]
        if any(dual_args) or args.robot_usd_path is not None:
            if not all(dual_args) or args.robot_usd_path is None:
                raise ValueError(
                    "Parity check against calibrated USD requires --robot-usd-path, "
                    "--analytical-usd-path, --analytical-manifest-path, and --analytical-manifest-sha256."
                )
            from bimanual_so101.core.dual_assets import build_asset_contract, make_calibrated_model

            contract = build_asset_contract(
                args.robot_usd_path,
                args.analytical_usd_path,
                args.analytical_manifest_path,
                args.analytical_manifest_sha256,
            )
            model, _ = make_calibrated_model(contract, args.robot_usd_path)
            parity_report = verify_pose_pack_against_calibrated_model(
                pack, model, arm_layout_preset=args.arm_layout
            )
        pack_out = {**pack, "calibrated_model_parity": parity_report}
        if args.out is not None:
            out_p = Path(args.out).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(pack_out, indent=2) + "\n", encoding="utf-8")
            pack_out["written_to"] = str(out_p)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, OSError) as exc:
        payload = {"ok": False, "status": "POSE_PACK_FAILED", "error": f"{type(exc).__name__}: {exc}", "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"POSE PACK FAILED: {type(exc).__name__}: {exc}"])
        return 4

    lines = [
        f"CPU Equivalent Pose-Pack: task={pack['task_id']} | layout={pack['arm_layout_preset']} | home={pack['home_pose_preset']}",
        f"  Poses={len(pack['poses'])} | sha256={pack['pose_pack_sha256'][:16]}... | evidence_tier={pack['evidence_tier']}",
        f"  Calibrated USD parity={parity_report['verified'] if parity_report else 'not_requested'} | gpu_touched=False",
    ]
    _print_result(pack_out, as_json=args.json, lines=lines)
    return 0


def _load_overview_camera_presets_cpu() -> dict[str, Any]:
    data = json.loads(CAMERA_PRESETS_LIBRARY_PATH.read_text(encoding="utf-8"))
    presets = data.get("presets", {})
    return presets if isinstance(presets, dict) else {}


def _cmd_list(args: argparse.Namespace) -> int:
    # Owner-approved catalogue: internal development variants remain available
    # for historical regressions, but are not discoverable/default tasks.
    families = [
        {"family": "cube_handover", "task_id": "cube_handover_v1", "status": "historical_native_verified"},
        {"family": "cooperative_three_cube_stack", "task_id": "cooperative_stack_bimanual_v1", "status": "historical_native_verified_two_exact_sources", "qualification_scope": "nominal and opt-in measured-grasp corrected randomized; no generalization"},
        {"family": "color_sorting", "task_id": "multicolor_cube_sort_v1", "status": "multi_seed_supported_relay_ready", "qualification_scope": "same-color R->L Green relay; multi-seed ScheduleGen/IK planning unlocked", "guide": "docs/SUPPORTED_COLOR_RELAY.md"},
        {"family": "loaded_box_transfer", "task_id": "handled_loaded_box_source_v1", "status": "multi_seed_ready", "qualification_scope": "centered-forward loaded box with bounded multi-seed randomization", "guide": "docs/HANDLED_BOX_SOURCE.md"},
    ]
    selected = {f["task_id"] for f in families if f["task_id"] is not None}
    tasks = [t for t in list_tasks() if t.task_id in selected]
    gens = [g for g in list_generators() if selected.intersection(g.supported_tasks)]
    profiles = list_hardware_profiles()
    adapters = list_model_adapters()
    cam_presets = sorted(_load_overview_camera_presets_cpu().keys())
    task_override_keys = {t.task_id: list(get_task_allowed_override_keys(t.task_id)) for t in tasks}
    examples_dir = REPO_ROOT / "configs" / "factory" / "examples"
    example_configs = sorted(p.name for p in examples_dir.glob("*.yaml") if any(f"task_id: {name}\n" in p.read_text() for name in selected)) if examples_dir.is_dir() else []
    payload = {
        "task_families": families,
        "legacy_compatibility": {"bimanual_cube_sort_v1": "historical position-based regression only; not the approved same-color task"},
        "tasks": [t.to_dict() for t in tasks],
        "generators": [
            {
                "generator_id": g.generator_id,
                "generator_family": g.generator_family,
                "supported_tasks": sorted(selected.intersection(g.supported_tasks)),
                "qualification": g.qualification.to_dict(),
            }
            for g in gens
        ],
        "hardware_profiles": [p.to_dict() for p in profiles],
        "physics_backends": {k: sorted(v) for k, v in sorted(PHYSICS_BACKEND_CAPABILITIES.items())},
        "renderer_variants": list(SUPPORTED_RENDERER_VARIANTS),
        "environment_profiles": list(SUPPORTED_ENV_PROFILES),
        "arm_layout_presets": list(VALID_ARM_LAYOUT_PRESETS),
        "home_pose_presets": list(VALID_HOME_POSE_PRESETS),
        "overview_camera_presets": cam_presets,
        "task_override_keys": task_override_keys,
        "example_configs": example_configs,
        "model_adapters": [a.to_dict() for a in adapters],
    }
    lines = [
        "=== Owner-approved task families (HOLD is not runnable) ===",
        *[f"  - {f['family']}: {f['status']}" + (f" — {f['qualification_scope']}" if f.get("qualification_scope") else "") + (f" (see {f['guide']})" if f.get("guide") else "") for f in families],
        "  Legacy positional sorting is a historical compatibility API, not approved same-color generation.",
        "=== Registered catalogue templates ===",
        *[f"  - {t.task_id:<24} [{_badge(t.qualification.status)}]  ({t.arm_mode}) {t.display_name}" for t in tasks],
        "=== Trajectory Generators ===",
        *[f"  - {g.generator_id:<34} [{_badge(g.qualification.status)}]  tasks={sorted(selected.intersection(g.supported_tasks))}" for g in gens],
        "=== Hardware Profiles ===",
        *[f"  - {p.profile_id:<26} [{_badge(p.qualification.status)}]  cpu={p.cpu_workers} cert_N={p.num_cert_envs} render_N={p.num_render_envs}" for p in profiles],
        "=== Physics Backends (Capabilities) ===",
        *[f"  - {k:<16} caps={sorted(v)}" for k, v in sorted(PHYSICS_BACKEND_CAPABILITIES.items())],
        "=== Environment / Arm / Home / Camera Presets ===",
        f"  - environment_profiles   : {list(SUPPORTED_ENV_PROFILES)}",
        f"  - arm_layout_presets     : {list(VALID_ARM_LAYOUT_PRESETS)}",
        f"  - home_pose_presets      : {list(VALID_HOME_POSE_PRESETS)}",
        f"  - overview_camera_presets: {cam_presets}",
        "=== Task Scene Override Keys ===",
        *[f"  - {tid:<24} {keys}" for tid, keys in task_override_keys.items()],
        "=== Example Configs (configs/factory/examples/) ===",
        f"  - {example_configs}",
        "=== Model Data-Contract Adapters ===",
        *[f"  - {a.adapter_id:<24} [{_badge(a.qualification.status)}]  H={a.action_horizon}/exec={a.exec_horizon} trainer_bundled={a.bundles_training_stack}" for a in adapters],
    ]
    _print_result(payload, as_json=args.json, lines=lines)
    return 0


def _apply_config_defaults(args: argparse.Namespace) -> dict[str, Any]:
    """Merge optional YAML/JSON ``--config`` beneath explicitly supplied CLI args."""
    if getattr(args, "config", None) is None:
        return {}
    cfg = load_factory_config(args.config)
    provided = set(getattr(args, "_provided_flags", ()))
    if "task" not in provided:
        args.task = cfg.task_id
    if "generator" not in provided and cfg.generator_id is not None:
        args.generator = cfg.generator_id
    if "profile" not in provided:
        args.profile = cfg.profile_id
    if hasattr(args, "environment_profile") and "environment_profile" not in provided:
        args.environment_profile = cfg.environment_profile
    if "physics_backend" not in provided and cfg.physics_backend is not None:
        args.physics_backend = cfg.physics_backend
    if "renderer" not in provided and cfg.renderer_variant is not None:
        args.renderer = cfg.renderer_variant
    if "resolution" not in provided and cfg.resolution_hw is not None:
        args.resolution = f"{cfg.resolution_hw[0]}x{cfg.resolution_hw[1]}"
    if "arm_layout" not in provided:
        args.arm_layout = cfg.arm_layout_preset
    if "home_pose" not in provided:
        args.home_pose = cfg.home_pose_preset
    if hasattr(args, "overview_camera_preset") and "overview_camera_preset" not in provided and cfg.overview_camera_preset is not None:
        args.overview_camera_preset = cfg.overview_camera_preset
    args._config_custom_camera_poses = normalize_custom_camera_poses(cfg.custom_camera_poses)
    if hasattr(args, "num_cert_envs") and "num_cert_envs" not in provided and cfg.num_cert_envs is not None:
        args.num_cert_envs = int(cfg.num_cert_envs)
    if hasattr(args, "num_render_envs") and "num_render_envs" not in provided and cfg.num_render_envs is not None:
        args.num_render_envs = int(cfg.num_render_envs)
    if hasattr(args, "quota_tight") and "quota_tight" not in provided and cfg.quota_tight:
        args.quota_tight = True
    if hasattr(args, "category") and "category" not in provided and cfg.category is not None:
        args.category = cfg.category
    if hasattr(args, "count") and "count" not in provided:
        args.count = int(cfg.count)
    if hasattr(args, "seed_base") and "seed_base" not in provided:
        args.seed_base = int(cfg.seed_base)
    if hasattr(args, "seed_purpose") and "seed_purpose" not in provided:
        args.seed_purpose = cfg.seed_purpose
    if hasattr(args, "cpu_workers") and "cpu_workers" not in provided:
        args.cpu_workers = int(cfg.cpu_workers)
    if not args.allow_unqualified and cfg.allow_unqualified:
        args.allow_unqualified = True
    if hasattr(args, "allow_clean100_repro") and not args.allow_clean100_repro and cfg.allow_clean100_repro:
        args.allow_clean100_repro = True
    return dict(cfg.scene_overrides)


def _cmd_validate_config(args: argparse.Namespace) -> int:
    try:
        cfg = load_factory_config(args.config)
        with contextlib.redirect_stdout(sys.stderr):
            report = evaluate_factory_config(
                cfg,
                allow_unqualified_override=bool(args.allow_unqualified),
                check_native_scene=bool(args.check_native_scene),
            )
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, OSError) as exc:
        payload = {"ok": False, "status": "INVALID_CONFIG", "error": f"{type(exc).__name__}: {exc}", "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"INVALID CONFIG: {type(exc).__name__}: {exc}"])
        return 4
    lines = [
        f"Config Validation: ok={report['ok']} | status={report['status']} | task={cfg.task_id} | gen={cfg.generator_id or '<default>'}",
        f"  Profile/Backend/Render: {cfg.profile_id} / {report['effective_physics_backend']} / {report['effective_renderer_variant']} @ {report['effective_resolution_hw']}",
        f"  Seeds ok={report['seed_check']['ok']} | native_scene_check={report['native_scene_check'].get('ok')}",
    ]
    if report["gate"]["hard_blockers"]:
        lines.extend(f"  ! {b}" for b in report["gate"]["hard_blockers"])
    if report["native_scene_check"].get("error"):
        lines.append(f"  ! native_scene: {report['native_scene_check']['error']}")
    _print_result(report, as_json=args.json, lines=lines)
    return 0 if report["ok"] else 4


def _cmd_select_profile(args: argparse.Namespace) -> int:
    from bimanual_so101.factory.adaptive_ceiling import discover_host_hardware
    from bimanual_so101.factory.profiles import select_hardware_profile

    try:
        hw = discover_host_hardware(allow_gpu_probe=bool(args.allow_gpu_probe))
        res = select_hardware_profile(
            profile_id=args.profile,
            host_hardware=hw,
            target_gpu_vram_gib=args.target_gpu_vram_gib,
            target_gpu_count=args.target_gpu_count,
            target_gpu_name=args.target_gpu_name,
            preference=args.preference,
            prefer_qualified=bool(args.prefer_qualified),
        )
    except (KeyError, ValueError) as exc:
        payload = {"ok": False, "status": "SELECT_PROFILE_FAILED", "error": f"{type(exc).__name__}: {exc}", "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"SELECT-PROFILE FAILED: {type(exc).__name__}: {exc}"])
        return 4
    if getattr(args, "out", None) is not None:
        out_p = Path(args.out).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("x", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
            fh.write("\n")
        res = {**res, "written_to": str(out_p)}
    lines = [
        f"Selected Profile: {res['selected_profile_id']} (mode={res['selection_mode']}, preference={res['preference']})",
        f"  Stack / Status  : {res['simulator_stack']} | status={res['qualification_status']} | forced_downgrade={res['forced_downgrade']}",
        f"  Effective GPU   : count={res['effective_gpu_count']} vram_gib={res['effective_gpu_vram_gib']} name={res['effective_gpu_name'] or '<unspecified>'}",
        f"  Rationale       : {res['rationale']}",
    ]
    _print_result(res, as_json=args.json, lines=lines)
    return 0


def _cmd_stage1_bridge(args: argparse.Namespace) -> int:
    dual_verified = False
    dual_contract_digest: str | None = None
    dual_calibration_proof: dict[str, Any] | None = None
    try:
        provided = set(getattr(args, "_provided_flags", ()))
        analytical_flags = [
            args.analytical_usd_path is not None,
            args.analytical_manifest_path is not None,
            bool(args.analytical_manifest_sha256 and str(args.analytical_manifest_sha256).strip()),
        ]
        if any(analytical_flags) and (not all(analytical_flags) or args.robot_usd_path is None):
            raise ValueError(
                "Partial dual-asset flags are refused: supply all four of --robot-usd-path, "
                "--analytical-usd-path, --analytical-manifest-path, and --analytical-manifest-sha256 "
                "(or omit all analytical flags for placeholder mode)."
            )
        if all(analytical_flags) and args.robot_usd_path is not None:
            from bimanual_so101.core.dual_assets import (
                build_asset_contract,
                dual_asset_contract_digest,
                make_calibrated_model,
            )

            dual_c = build_asset_contract(
                args.robot_usd_path,
                args.analytical_usd_path,
                args.analytical_manifest_path,
                args.analytical_manifest_sha256,
            )
            # Hash validity alone cannot detect an absolute wrapper composing outside a relocated tree.
            # Verify calibrated analytical composition on CPU BEFORE emitting a ready live command.
            _model, dual_calibration_proof = make_calibrated_model(dual_c, args.robot_usd_path)
            dual_contract_digest = dual_asset_contract_digest(dual_c)
            dual_verified = True
        bridge = load_and_verify_plan_bundles(
            args.bundle_dir,
            expected_task_id=args.task,
            expected_embodiment=canonical_so101_embodiment(
                arm_layout_preset=args.arm_layout,
                home_pose_preset=args.home_pose,
            ),
            expected_bundle_manifest_sha256=args.expected_bundle_manifest_sha256,
            seed_purpose="clean100_repro" if args.allow_clean100_repro else "fresh_generation",
            allow_seed_pools=("clean100_train",) if args.allow_clean100_repro else None,
        )
        js = dict(bridge["job_spec"])
        js_profile_id = str(js.get("profile_id", "cpu_dev_only"))
        if "profile" in provided:
            eff_profile_id = str(args.profile)
            if js_profile_id != "cpu_dev_only" and eff_profile_id != js_profile_id:
                raise ValueError(
                    f"Bridge profile mismatch: requested --profile {eff_profile_id!r} != bundle JobSpec {js_profile_id!r}"
                )
        else:
            eff_profile_id = js_profile_id if js_profile_id != "cpu_dev_only" else "canonical_n1"
        profile = get_hardware_profile(eff_profile_id)
        if profile.max_custom_envs is not None:
            max_e = int(profile.max_custom_envs)
            if not (1 <= int(js["num_cert_envs"]) <= max_e) or not (1 <= int(js["num_render_envs"]) <= max_e):
                raise ValueError(
                    f"Bridge env-count invalid for {eff_profile_id}: "
                    f"num_cert_envs={js['num_cert_envs']}, num_render_envs={js['num_render_envs']} (expected 1..{max_e})"
                )
        else:
            if int(profile.num_cert_envs) != int(js["num_cert_envs"]):
                raise ValueError(
                    f"Bridge env-count mismatch: profile {eff_profile_id!r} has num_cert_envs={profile.num_cert_envs} "
                    f"!= bundle JobSpec num_cert_envs={js['num_cert_envs']}"
                )
            if int(profile.num_render_envs) != int(js["num_render_envs"]):
                raise ValueError(
                    f"Bridge env-count mismatch: profile {eff_profile_id!r} has num_render_envs={profile.num_render_envs} "
                    f"!= bundle JobSpec num_render_envs={js['num_render_envs']}"
                )
        from bimanual_so101.sim.task_scene_builders import (
            build_task_native_scene_cfg,
            validate_camera_customization,
        )

        eff_ov = dict(bridge.get("applied_overrides") or {})
        eff_res_hw = (int(js["resolution_hw"][0]), int(js["resolution_hw"][1]))
        eff_custom_cams = normalize_custom_camera_poses(js.get("custom_camera_poses"))
        # Always validate camera customization on pure CPU first so invalid inputs refuse cleanly.
        validate_camera_customization(
            resolution_hw=eff_res_hw,
            overview_camera_preset=js.get("overview_camera_preset"),
            custom_camera_poses=eff_custom_cams or None,
        )
        _sim_dep_roots = frozenset(
            {
                "isaaclab",
                "isaaclab_isaacsim",
                "isaaclab_newton",
                "isaaclab_ov",
                "isaaclab_tasks",
                "isaacsim",
                "omni",
                "pxr",
                "ovphysx",
                "ovrtx",
                "warp",
                "newton",
                "torch",
            }
        )
        try:
            with contextlib.redirect_stdout(sys.stderr):
                ns = build_task_native_scene_cfg(
                    str(bridge["task_id"]),
                    physics_backend="ov_physx",
                    renderer_variant="none",
                    motor_profile_name="ov_physx_fallback",
                    num_envs=max(1, int(js["num_cert_envs"])),
                    enable_cameras=False,
                    enable_contacts=True,
                    environment_profile=str(js["environment_profile"]),
                    arm_layout_preset=args.arm_layout,
                    home_pose_preset=args.home_pose,
                    resolution_hw=eff_res_hw,
                    overview_camera_preset=js.get("overview_camera_preset"),
                    custom_camera_poses=eff_custom_cams or None,
                    scene_overrides=eff_ov or None,
                    robot_usd_path=args.robot_usd_path,
                )
        except ModuleNotFoundError as exc:
            miss_root = (getattr(exc, "name", "") or "").split(".", 1)[0]
            if miss_root not in _sim_dep_roots:
                raise
            canonical_qualified = bool(
                str(bridge["task_id"]) == "cube_handover_v1"
                and str(js["environment_profile"]) == ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
                and args.arm_layout == "tabletop_parallel_v1"
                and args.home_pose == "folded_home_v1"
                and eff_res_hw == (480, 480)
                and js.get("overview_camera_preset") is None
                and not eff_custom_cams
                and not eff_ov
            )
            native_scene_cls: str | None = None
            contact_binding_count: int | None = None
            native_scene_checked = False
            native_scene_skipped_reason: str | None = f"missing_sim_deps:{exc.name}"
        else:
            canonical_qualified = bool(ns.canonical_qualified)
            native_scene_cls = type(ns.scene).__name__
            contact_binding_count = len(getattr(ns, "contact_bindings", ()))
            native_scene_checked = True
            native_scene_skipped_reason = None
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, OSError) as exc:
        payload = {
            "ok": False,
            "status": "BRIDGE_REFUSED",
            "error": f"{type(exc).__name__}: {exc}",
            "gpu_touched": False,
        }
        _print_result(
            payload,
            as_json=args.json,
            lines=[
                f"Stage 0 -> Stage 1 Bridge: REFUSED — {type(exc).__name__}: {exc}",
                "  No live Stage 1 command emitted.",
            ],
        )
        return 4

    if not dual_verified and bool(args.require_dual_assets):
        payload = {
            "ok": False,
            "status": "HOLD_DUAL_ASSETS_REQUIRED",
            "dual_asset_verified": False,
            "dual_asset_flags_status": "HOLD_MISSING_DUAL_ASSETS",
            "dual_asset_contract_digest": None,
            "live_dispatch_ready": False,
            "gpu_touched": False,
            "error": (
                "Dual-asset verification required (--require-dual-assets); supply all four of "
                "--robot-usd-path, --analytical-usd-path, --analytical-manifest-path, and "
                "--analytical-manifest-sha256."
            ),
        }
        _print_result(
            payload,
            as_json=args.json,
            lines=[
                "Stage 0 -> Stage 1 Bridge: HOLD (HOLD_DUAL_ASSETS_REQUIRED)",
                "  Supply --robot-usd-path, --analytical-usd-path, --analytical-manifest-path, and --analytical-manifest-sha256; no live command emitted.",
            ],
        )
        return 4

    task_id = str(bridge["task_id"])
    if dual_verified:
        usd_flag = f" --robot-usd-path {args.robot_usd_path}"
        dual_flags = (
            f" --analytical-usd-path {args.analytical_usd_path}"
            f" --analytical-manifest-path {args.analytical_manifest_path}"
            f" --analytical-manifest-sha256 {args.analytical_manifest_sha256}"
        )
        dual_flags_status = "VERIFIED"
        live_dispatch_ready = True
    else:
        usd_flag = f" --robot-usd-path {args.robot_usd_path}" if args.robot_usd_path else " --robot-usd-path <local_robot.usd>"
        dual_flags = (
            " --analytical-usd-path <local_analytical_camera.usda>"
            " --analytical-manifest-path <local_analytical_manifest.json>"
            " --analytical-manifest-sha256 <manifest_sha256>"
        )
        dual_flags_status = "PLACEHOLDERS_REQUIRED"
        live_dispatch_ready = False
    needs_unq = (
        task_id != "cube_handover_v1"
        or not canonical_qualified
        or profile.max_custom_envs is not None
        or profile.qualification.status == "unqualified"
        or eff_res_hw != (480, 480)
        or bool(eff_custom_cams)
        or js.get("overview_camera_preset") is not None
    )
    unq_flag = " --allow-unqualified-task" if needs_unq else ""
    lay_flag = f" --arm-layout {args.arm_layout}" if args.arm_layout != "tabletop_parallel_v1" else ""
    hp_flag = f" --home-pose {args.home_pose}" if args.home_pose != "folded_home_v1" else ""
    cl_flag = " --clean100-manifest" if args.allow_clean100_repro else ""
    ren_flag = (
        f" --renderer-variant {js['renderer_variant']}"
        if str(js.get("renderer_variant", "none")) != "none"
        else ""
    )
    cam_flag = (
        f" --overview-camera-preset {js['overview_camera_preset']}"
        if js.get("overview_camera_preset") is not None
        else ""
    )
    custom_cam_flags = _format_custom_camera_pose_flags(eff_custom_cams)
    res_flag = f" --resolution {eff_res_hw[0]}x{eff_res_hw[1]}"
    next_cmd = (
        f"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/run_two_stage_factory.py "
        f"--mode stage1_only --task {task_id} --plan-bundle-dir {bridge['bundle_dir']} "
        f"--expected-bundle-manifest-sha256 {bridge['bundle_manifest_sha256']}"
        f"{lay_flag}{hp_flag}{cl_flag}{ren_flag}{cam_flag}{custom_cam_flags}{res_flag} "
        f"--num-cert-envs {int(js['num_cert_envs'])} --num-render-envs {int(js['num_render_envs'])} "
        f"--max-total-vram-mib <measured_gpu_cap_mib>"
        f"{unq_flag}{usd_flag}{dual_flags} --out-dir <fresh_stage1_out> --execute --explicit-go"
    )
    payload = {
        **bridge,
        "status": "BRIDGE_VERIFIED_CPU_ONLY",
        "effective_profile_id": eff_profile_id,
        "effective_scene_digest": str(js["effective_scene_digest"]),
        "overview_camera_preset": js.get("overview_camera_preset"),
        "custom_camera_poses": eff_custom_cams,
        "canonical_qualified": canonical_qualified,
        "native_scene_checked": native_scene_checked,
        "native_scene_skipped_reason": native_scene_skipped_reason,
        "native_scene_cls": native_scene_cls,
        "contact_binding_count": contact_binding_count,
        "dual_asset_verified": dual_verified,
        "dual_asset_flags_status": dual_flags_status,
        "dual_asset_contract_digest": dual_contract_digest,
        "dual_asset_calibration_verified": dual_calibration_proof is not None,
        "dual_asset_calibration_proof": dual_calibration_proof,
        "live_dispatch_ready": live_dispatch_ready,
        "next_guarded_stage1_command": next_cmd,
    }
    lines = [
        f"Stage 0 -> Stage 1 Bridge: VERIFIED (CPU ONLY) | task={task_id} | cases={bridge['case_count']}",
        f"  manifest_sha256={bridge['bundle_manifest_sha256']} | native_scene={payload['native_scene_cls']}",
        f"  dual_asset_flags_status={dual_flags_status} | live_dispatch_ready={live_dispatch_ready}",
        f"  physical_certification=False | gpu_touched=False",
        f"  Next guarded Stage 1 command: {next_cmd}",
    ]
    _print_result(payload, as_json=args.json, lines=lines)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        cfg_ov = _apply_config_defaults(args)
        task = get_task_spec(args.task)
        profile = get_hardware_profile(args.profile)
        emb = canonical_so101_embodiment(arm_layout_preset=args.arm_layout, home_pose_preset=args.home_pose)
        raw_overrides = {**cfg_ov, **_parse_overrides(args.override)}
        overrides = validate_task_scene_overrides(task.task_id, raw_overrides)
        env_prof = str(getattr(args, "environment_profile", None) or ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)
        ov_cam = getattr(args, "overview_camera_preset", None)
        if ov_cam is not None:
            presets = _load_overview_camera_presets_cpu()
            if ov_cam not in presets:
                raise ValueError(
                    f"Unknown --overview-camera-preset {ov_cam!r}; expected one of {sorted(presets)}"
                )
        custom_cams = normalize_custom_camera_poses(
            {
                **dict(getattr(args, "_config_custom_camera_poses", {}) or {}),
                **_parse_custom_camera_poses(getattr(args, "custom_camera_pose", None)),
            }
        )
        physics = args.physics_backend or ("none" if profile.profile_id == "cpu_dev_only" else profile.default_physics_backend)
        render_cfg = resolve_render_config(
            profile,
            renderer_variant=args.renderer,
            resolution_hw=_parse_resolution(args.resolution),
            environment_profile=env_prof,
        )
        gate = validate_factory_combination(
            task,
            emb,
            profile,
            physics,
            render_cfg,
            generator_id=args.generator or task.default_generator_id,
            scene_overrides=overrides,
            overview_camera_preset=ov_cam,
            custom_camera_poses=custom_cams,
            num_cert_envs=getattr(args, "num_cert_envs", None),
            num_render_envs=getattr(args, "num_render_envs", None),
            allow_unqualified=bool(args.allow_unqualified),
        )
    except (KeyError, ValueError) as exc:
        payload = {"ok": False, "status": "INVALID_INPUT", "error": str(exc), "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"INVALID INPUT: {exc}"])
        return 4

    intrinsics = render_cfg.scaled_camera_intrinsics()
    eff_scene_digest = compute_factory_scene_identity(
        task_id=task.task_id,
        template_scene_digest=task.scene_spec.spec_digest(),
        embodiment_digest=emb.spec_digest(),
        environment_profile=env_prof,
        arm_layout_preset=emb.arm_layout_preset,
        home_pose_preset=emb.home_pose_preset,
        applied_overrides=overrides,
        renderer_variant=render_cfg.renderer_variant,
        resolution_hw=render_cfg.resolution_hw,
        overview_camera_preset=ov_cam,
        custom_camera_poses=custom_cams,
    )
    allowed_override_keys = list(get_task_allowed_override_keys(task.task_id))
    compatible_generators = [g.generator_id for g in list_generators() if task.task_id in g.supported_tasks]
    payload = {
        "gate": gate,
        "task": task.to_dict(),
        "environment_profile": env_prof,
        "overview_camera_preset": ov_cam,
        "custom_camera_poses": custom_cams,
        "effective_scene_digest": eff_scene_digest,
        "allowed_override_keys": allowed_override_keys,
        "compatible_generators": compatible_generators,
        "embodiment_digest": emb.spec_digest(),
        "applied_overrides": overrides,
        "hardware_profile": profile.to_dict(),
        "scaled_camera_intrinsics": intrinsics,
        "execution_scope": "cpu_planning_and_inspection_only",
    }
    lines = [
        f"Inspect: task={task.task_id} | generator={gate['generator_id']} | profile={profile.profile_id}",
        f"  Env / Camera     : {env_prof} | overview_preset={ov_cam or '<default>'}",
        f"  Physics / Render : {physics} / {render_cfg.renderer_variant} @ {render_cfg.resolution_hw[0]}x{render_cfg.resolution_hw[1]}@{render_cfg.fps}Hz",
        f"  Gate Status      : {gate['status']} | live_gpu_qualified={gate['live_gpu_qualified']} | live_authorized={gate['live_authorized']}",
        f"  Compatible Gens  : {compatible_generators}",
        f"  Allowed Overrides: {allowed_override_keys}",
        f"  Scene Digest     : {task.scene_spec.spec_digest()[:16]}... | Embodiment Digest: {emb.spec_digest()[:16]}...",
    ]
    if gate["hard_blockers"]:
        lines.append("  HARD BLOCKERS:")
        lines.extend(f"    ! {b}" for b in gate["hard_blockers"])
    if gate["unqualified_reasons"]:
        lines.append("  Unqualified reasons:")
        lines.extend(f"    * {r}" for r in gate["unqualified_reasons"])
    _print_result(payload, as_json=args.json, lines=lines)
    return 0 if gate["status"] in ("qualified_for_live_gpu", "cpu_plan_candidate_only") else 4


def _cmd_init_config(args: argparse.Namespace) -> int:
    import tempfile

    import yaml

    try:
        task = get_task_spec(args.task)
        gen_id = args.generator or task.default_generator_id
        default_profile = (
            "cpu_dev_only"
            if task.task_id in ("cooperative_stack_cpu_v0",)
            else "canonical_n1"
        )
        profile_id = args.profile or default_profile
        profile = get_hardware_profile(profile_id)
        if profile_id == "cpu_dev_only":
            physics = args.physics_backend or "none"
            renderer = args.renderer or "none"
            res_hw = _parse_resolution(args.resolution) or (256, 256)
        else:
            physics = args.physics_backend or profile.default_physics_backend
            renderer = args.renderer or profile.default_renderer_variant
            res_hw = _parse_resolution(args.resolution) or tuple(profile.default_resolution_hw)
        category = args.category or ("cat1_normal" if task.task_id == "cube_handover_v1" else task.categories[0])
        overrides = validate_task_scene_overrides(task.task_id, _parse_overrides(args.override))
        if args.overview_camera_preset is not None:
            presets = _load_overview_camera_presets_cpu()
            if args.overview_camera_preset not in presets:
                raise ValueError(
                    f"Unknown --overview-camera-preset {args.overview_camera_preset!r}; expected one of {sorted(presets)}"
                )
        custom_cams = _parse_custom_camera_poses(getattr(args, "custom_camera_pose", None))
        out_path: Path | None = Path(args.out).expanduser().resolve() if args.out is not None else None
        out_suffix = out_path.suffix.lower() if out_path is not None else ".yaml"
        if out_suffix not in (".yaml", ".yml", ".json"):
            raise ValueError(f"Unsupported --out extension {out_suffix!r}; expected .yaml, .yml, or .json")
        if out_path is not None and out_path.exists() and not args.force:
            raise FileExistsError(f"Refusing to overwrite existing config without --force: {out_path}")

        cfg_dict: dict[str, Any] = {
            "schema_version": "so101_factory_config_v1",
            "task_id": task.task_id,
            "generator_id": gen_id,
            "profile_id": profile_id,
            "environment_profile": str(args.environment_profile),
            "physics_backend": physics,
            "renderer_variant": renderer,
            "resolution_hw": [int(res_hw[0]), int(res_hw[1])],
            "arm_layout_preset": str(args.arm_layout),
            "home_pose_preset": str(args.home_pose),
            "category": category,
            "count": int(args.count),
            "seed_base": int(args.seed_base),
            "seed_purpose": "fresh_generation",
            "cpu_workers": int(args.cpu_workers),
            "allow_unqualified": bool(args.allow_unqualified),
            "quota_tight": bool(args.quota_tight),
        }
        if args.overview_camera_preset is not None:
            cfg_dict["overview_camera_preset"] = str(args.overview_camera_preset)
        if custom_cams:
            cfg_dict["custom_camera_poses"] = custom_cams
        if args.num_cert_envs is not None:
            cfg_dict["num_cert_envs"] = int(args.num_cert_envs)
        if args.num_render_envs is not None:
            cfg_dict["num_render_envs"] = int(args.num_render_envs)
        if overrides:
            cfg_dict["scene_overrides"] = overrides
        if args.notes:
            cfg_dict["notes"] = str(args.notes)

        rendered = (
            json.dumps(cfg_dict, indent=2) + "\n"
            if out_suffix == ".json"
            else yaml.safe_dump(cfg_dict, sort_keys=False)
        )
        with tempfile.TemporaryDirectory(prefix="so101_init_cfg_") as td:
            tmp_cfg_path = Path(td) / f"candidate{out_suffix}"
            tmp_cfg_path.write_text(rendered, encoding="utf-8")
            parsed_cfg = load_factory_config(tmp_cfg_path)
            report = evaluate_factory_config(parsed_cfg, check_native_scene=False)
    except (FileExistsError, KeyError, ValueError, RuntimeError, OSError) as exc:
        payload = {"ok": False, "status": "INVALID_INPUT", "error": f"{type(exc).__name__}: {exc}", "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"INIT-CONFIG REFUSED: {type(exc).__name__}: {exc}"])
        return 4

    if not report["ok"]:
        payload = {
            "ok": False,
            "status": "HOLD",
            "written_to": None,
            "gate": report["gate"],
            "seed_check": report["seed_check"],
            "gpu_touched": False,
        }
        lines = [
            f"INIT-CONFIG HOLD — refused to write config for {parsed_cfg.task_id}:",
            *[f"  ! {b}" for b in report["gate"]["hard_blockers"]],
            *[f"  * {r}" for r in report["gate"]["unqualified_reasons"]],
        ]
        if not report["seed_check"]["ok"]:
            lines.append(f"  ! seed_conflicts={report['seed_check']['conflicts']}")
        if not report["gate"]["hard_blockers"] and report["seed_check"]["ok"] and not args.allow_unqualified:
            lines.append("  Pass --allow-unqualified to author a CPU-only candidate config.")
        _print_result(payload, as_json=args.json, lines=lines)
        return 4

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        load_factory_config(out_path)
    cfg_arg = str(out_path) if out_path is not None else "<config.yaml>"
    next_steps = [
        f"python3 scripts/so101_factory.py validate-config --config {cfg_arg} --check-native-scene --json",
        f"python3 scripts/so101_factory.py plan --config {cfg_arg} --out-dir outputs/my_plan --json",
    ]
    payload = {
        "ok": True,
        "status": report["status"],
        "written_to": str(out_path) if out_path is not None else None,
        "config": cfg_dict,
        "rendered_config": rendered,
        "config_digest": report["config_digest"],
        "effective_scene_digest": report["effective_scene_digest"],
        "gate": report["gate"],
        "next_steps": next_steps,
        "gpu_touched": False,
    }
    lines = [
        f"Config Initialized: status={report['status']} | task={parsed_cfg.task_id} | gen={parsed_cfg.generator_id}",
        f"  Written to: {out_path if out_path is not None else '<stdout only (pass --out path.yaml)>'}",
        "  Next CPU-only steps:",
        *[f"    $ {cmd}" for cmd in next_steps],
    ]
    if out_path is None and not args.json:
        lines.extend(["---", rendered.rstrip()])
    _print_result(payload, as_json=args.json, lines=lines)
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    try:
        cfg_ov = _apply_config_defaults(args)
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        payload = {"ok": False, "status": "INVALID_CONFIG", "error": str(exc), "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"INVALID CONFIG: {exc}"])
        return 4
    if args.cpu_workers < 1 or args.cpu_workers > 2:
        payload = {"ok": False, "status": "INVALID_INPUT", "error": "Bounded local CPU policy: --cpu-workers must be 1 or 2."}
        _print_result(payload, as_json=args.json, lines=[payload["error"]])
        return 4
    if args.count < 1 or args.count > MAX_BEGINNER_PLAN_COUNT:
        payload = {
            "ok": False,
            "status": "INVALID_INPUT",
            "error": f"Beginner CLI --count must be 1..{MAX_BEGINNER_PLAN_COUNT} (use batch factory for larger runs).",
        }
        _print_result(payload, as_json=args.json, lines=[payload["error"]])
        return 4

    try:
        task = get_task_spec(args.task)
        profile = get_hardware_profile(args.profile)
        emb = canonical_so101_embodiment(arm_layout_preset=args.arm_layout, home_pose_preset=args.home_pose)
        gen_id = args.generator or task.default_generator_id
        # Parse & validate ALL overrides BEFORE gating!
        raw_overrides = {**cfg_ov, **_parse_overrides(args.override)}
        overrides = validate_task_scene_overrides(task.task_id, raw_overrides)
        env_prof = str(getattr(args, "environment_profile", None) or ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)
        custom_cams = normalize_custom_camera_poses(
            {
                **dict(getattr(args, "_config_custom_camera_poses", {}) or {}),
                **_parse_custom_camera_poses(getattr(args, "custom_camera_pose", None)),
            }
        )
        physics = args.physics_backend or ("none" if profile.profile_id == "cpu_dev_only" else profile.default_physics_backend)
        render_cfg = resolve_render_config(
            profile,
            renderer_variant=args.renderer,
            resolution_hw=_parse_resolution(args.resolution),
            environment_profile=env_prof,
        )
        gate = validate_factory_combination(
            task,
            emb,
            profile,
            physics,
            render_cfg,
            generator_id=gen_id,
            scene_overrides=overrides,
            overview_camera_preset=getattr(args, "overview_camera_preset", None),
            custom_camera_poses=custom_cams,
            num_cert_envs=args.num_cert_envs,
            num_render_envs=args.num_render_envs,
            allow_unqualified=bool(args.allow_unqualified),
        )
    except (KeyError, ValueError) as exc:
        payload = {"ok": False, "status": "INVALID_INPUT", "error": str(exc), "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"INVALID INPUT: {exc}"])
        return 4

    if gate["status"] == "HOLD":
        payload = {"ok": False, "status": "HOLD", "gate": gate, "gpu_touched": False}
        lines = [
            f"HOLD — refused to plan {task.task_id} with {gen_id} ({profile.profile_id}/{physics}/{render_cfg.renderer_variant}):",
            *[f"  ! {b}" for b in gate["hard_blockers"]],
            *[f"  * {r}" for r in gate["unqualified_reasons"]],
        ]
        if not gate["hard_blockers"]:
            lines.append("Pass --allow-unqualified to generate CPU-only candidate plans (still NEVER live GPU authorized).")
        _print_result(payload, as_json=args.json, lines=lines)
        return 4

    seeds = [int(args.seed_base) + i for i in range(int(args.count))]
    seed_purpose = "clean100_repro" if args.allow_clean100_repro else str(args.seed_purpose)
    try:
        seed_check = check_seed_pool_conflicts(seeds, purpose=seed_purpose)
    except ValueError as exc:
        payload = {"ok": False, "status": "INVALID_SEED", "error": str(exc), "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"INVALID SEED: {exc}"])
        return 4
    if not seed_check["ok"]:
        payload = {"ok": False, "status": "SEED_CONFLICT", "seed_check": seed_check, "gpu_touched": False}
        lines = [f"SEED CONFLICT ({seed_purpose}) — refusing reserved/protected seeds: {seed_check['conflicts']}"]
        _print_result(payload, as_json=args.json, lines=lines)
        return 4

    out_dir = Path(args.out_dir) if args.out_dir is not None else None
    if out_dir is not None and out_dir.exists() and any(out_dir.iterdir()):
        payload = {"ok": False, "status": "INVALID_OUT_DIR", "error": f"--out-dir must be fresh/empty: {out_dir}"}
        _print_result(payload, as_json=args.json, lines=[payload["error"]])
        return 4

    category = args.category or ("cat1_normal" if task.task_id == "cube_handover_v1" else task.categories[0])
    eff_cert_envs = int(args.num_cert_envs) if args.num_cert_envs is not None else int(profile.num_cert_envs)
    eff_render_envs = int(args.num_render_envs) if args.num_render_envs is not None else int(profile.num_render_envs)
    job_spec = build_factory_job_spec(
        task_id=task.task_id,
        generator_id=gen_id,
        category=category,
        seeds=seeds,
        profile_id=profile.profile_id,
        environment_profile=env_prof,
        physics_backend=physics,
        renderer_variant=render_cfg.renderer_variant,
        resolution_hw=render_cfg.resolution_hw,
        arm_layout_preset=emb.arm_layout_preset,
        home_pose_preset=emb.home_pose_preset,
        overview_camera_preset=getattr(args, "overview_camera_preset", None),
        custom_camera_poses=custom_cams,
        num_cert_envs=eff_cert_envs,
        num_render_envs=eff_render_envs,
        cpu_workers=int(args.cpu_workers),
        quota_tight=bool(getattr(args, "quota_tight", False)),
        template_scene_digest=task.scene_spec.spec_digest(),
        embodiment_digest=emb.spec_digest(),
        scene_overrides=overrides,
    )
    try:
        res = plan_task_episodes(
            task,
            emb,
            seeds,
            generator_id=gen_id,
            category=category,
            scene_overrides=overrides,
            out_dir=out_dir,
            cpu_workers=int(args.cpu_workers),
            job_spec=job_spec,
        )
    except (ValueError, NotImplementedError) as exc:
        payload = {"ok": False, "status": "PLAN_REFUSED", "error": str(exc), "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"PLAN REFUSED: {exc}"])
        return 4

    res["gate_status"] = gate["status"]
    res["effective_scene_digest"] = str(job_spec["effective_scene_digest"])
    res["custom_camera_poses"] = custom_cams
    res["seed_check"] = seed_check
    res["cpu_workers_limit"] = int(args.cpu_workers)
    lines = [
        f"CPU Plan Result (planning/inspection ONLY): task={task.task_id} | generator={gen_id} | ok={res['ok']}",
        f"  Mode={res['execution_mode']} (workers={res['effective_cpu_workers']}) | stage1_handoff_supported={res['stage1_handoff_supported']} | gpu_touched=False",
        f"  Planned={res['planned_count']} Failed={res['failed_count']} | physical_certification=False",
        *[
            f"  - seed={ep['seed']} steps={ep['num_steps']}/{ep['max_plan_steps']} gates={ep['cpu_gates_passed']} eligible={ep['eligible']} qual={_badge(ep['qualification_status'])}"
            for ep in res["episodes"]
        ],
        *[f"  ! FAILED seed={f['seed']}: {f['error']}" for f in res["failures"]],
    ]
    if res["saved_bundles"]:
        lines.append(f"  Saved {len(res['saved_bundles'])} eligible bundle(s) under {out_dir}")
    _print_result(res, as_json=args.json, lines=lines)
    return 0 if res["ok"] else 1


def _cmd_certify_gate(args: argparse.Namespace) -> int:
    try:
        report = validate_stage1_cert_gate(
            args.stage1_receipt,
            expected_task_id=args.task,
            expected_receipt_sha256=args.expected_receipt_sha256,
            expected_job_identity_digest=args.expected_job_identity_digest,
            robot_usd_path=args.robot_usd_path,
            owner_receipt_path=args.owner_receipt,
            analytical_usd_path=args.analytical_usd_path,
            analytical_manifest_path=args.analytical_manifest_path,
            analytical_manifest_sha256=args.analytical_manifest_sha256,
            allow_seed_pools=("clean100_train",) if args.allow_clean100_repro else None,
            allow_noncanonical_robot_usd=bool(args.allow_noncanonical_robot_usd),
        )
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
        payload = {
            "ok": False,
            "status": "HOLD",
            "gate_status": "HOLD_VALIDATION_FAILED",
            "ready_for_stage2_render": False,
            "physical_certification_proven": False,
            "error": f"{type(exc).__name__}: {exc}",
            "gpu_touched": False,
        }
        lines = [
            f"Stage 1 Certification Gate: FAIL (HOLD) — {type(exc).__name__}: {exc}",
            "  Refusing Stage 2 render dispatch; no live command emitted.",
        ]
        _print_result(payload, as_json=args.json, lines=lines)
        return 4

    if not report.get("ready_for_stage2_render"):
        report["status"] = "HOLD"
        report["dual_asset_flags_status"] = "HOLD_UNPROVEN_PHYSICAL_CERT"
        report["live_dispatch_ready"] = False
        lines = [
            f"Stage 1 Certification Gate: HOLD ({report['gate_status']})",
            f"  Schema checks passed ({report['certified_count']} ep), but physical_certification_proven=False "
            f"(robot_usd_file_verified={report['robot_usd_file_verified']}, owner_provenance_verified={report['owner_provenance_verified']}).",
            "  Supply actual canonical --robot-usd-path and --owner-receipt; no live Stage 2 command emitted.",
        ]
        _print_result(report, as_json=args.json, lines=lines)
        return 4

    if not report.get("ready_for_live_dual_asset_stage2"):
        report["status"] = "HOLD"
        report["gate_status"] = "HOLD_MISSING_DUAL_ASSET_EVIDENCE"
        report["dual_asset_flags_status"] = "HOLD_MISSING_DUAL_ASSETS"
        report["live_dispatch_ready"] = False
        lines = [
            "Stage 1 Certification Gate: HOLD (HOLD_MISSING_DUAL_ASSET_EVIDENCE)",
            f"  Physical/owner checks passed ({report['certified_count']} ep), but dual_asset_evidence_verified=False.",
            "  Supply --analytical-usd-path, --analytical-manifest-path, and --analytical-manifest-sha256; no live Stage 2 command emitted.",
        ]
        _print_result(report, as_json=args.json, lines=lines)
        return 4

    prov_tid = str(report["provenance"]["task_id"])
    prov_js = report["provenance"].get("job_spec") if isinstance(report["provenance"].get("job_spec"), Mapping) else {}
    prov_cams = normalize_custom_camera_poses(
        report["provenance"].get("custom_camera_poses")
        if report["provenance"].get("custom_camera_poses") is not None
        else prov_js.get("custom_camera_poses")
    )
    prov_ov_cam = prov_js.get("overview_camera_preset")
    prov_res = prov_js.get("resolution_hw")
    prov_ren = prov_js.get("renderer_variant")
    prov_n_render = int(prov_js["num_render_envs"]) if prov_js.get("num_render_envs") is not None else None
    prov_pid = str(prov_js.get("profile_id") or report["provenance"].get("profile_id") or "")
    prov_unq_profile = False
    if prov_pid:
        try:
            _pp = get_hardware_profile(prov_pid)
            prov_unq_profile = (
                _pp.max_custom_envs is not None
                or (_pp.profile_id != "canonical_n1" and _pp.qualification.status != "gpu_qualified")
            )
            if prov_n_render is None:
                prov_n_render = int(_pp.num_render_envs)
        except KeyError:
            prov_unq_profile = True
    if prov_n_render is None:
        prov_n_render = 1
    prov_res_non_canonical = (
        isinstance(prov_res, list) and len(prov_res) == 2 and (int(prov_res[0]), int(prov_res[1])) != (480, 480)
    )
    needs_unq = (
        prov_tid != "cube_handover_v1"
        or bool(prov_cams)
        or prov_ov_cam is not None
        or prov_res_non_canonical
        or prov_unq_profile
    )
    task_flag = f" --task {prov_tid}"
    clean_flag = " --clean100-manifest" if args.allow_clean100_repro else ""
    unq_flag = " --allow-unqualified-task" if needs_unq else ""
    nc_flag = " --allow-noncanonical-robot-usd" if args.allow_noncanonical_robot_usd else ""
    usd_flag = f" --robot-usd-path {args.robot_usd_path}"
    dual_flags = (
        f" --analytical-usd-path {args.analytical_usd_path}"
        f" --analytical-manifest-path {args.analytical_manifest_path}"
        f" --analytical-manifest-sha256 {args.analytical_manifest_sha256}"
    )
    ren_flag = f" --renderer-variant {prov_ren}" if (prov_ren and str(prov_ren) != "none") else ""
    res_flag = f" --resolution {int(prov_res[0])}x{int(prov_res[1])}" if (isinstance(prov_res, list) and len(prov_res) == 2) else ""
    cam_flag = f" --overview-camera-preset {prov_ov_cam}" if prov_ov_cam is not None else ""
    custom_cam_flags = _format_custom_camera_pose_flags(prov_cams)
    own_flag = f" --stage1-owner-receipt {args.owner_receipt}"
    s1_sha_flag = f" --expected-stage1-receipt-sha256 {report['receipt_sha256']}" if report.get("receipt_sha256") else ""
    s1_rr = report["provenance"].get("run_request_digest")
    s1_rr_flag = f" --expected-stage1-run-request-digest {s1_rr}" if s1_rr else ""
    next_cmd = (
        f"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/run_two_stage_factory.py "
        f"--mode stage2_only{task_flag} --stage1-receipt {args.stage1_receipt}{own_flag}{s1_sha_flag}{s1_rr_flag}{clean_flag}{unq_flag}{nc_flag}{ren_flag}{res_flag}{cam_flag}{custom_cam_flags} "
        f"--num-render-envs {prov_n_render} --max-total-vram-mib <measured_gpu_cap_mib>"
        f"{usd_flag}{dual_flags} --out-dir <fresh_stage2_out> --execute --explicit-go"
    )
    report["status"] = "PASS"
    report["dual_asset_flags_status"] = "VERIFIED"
    report["live_dispatch_ready"] = True
    report["next_guarded_stage2_command"] = next_cmd
    lines = [
        f"Stage 1 Certification Gate: PASS ({report['gate_status']}, {report['certified_count']} certified episode(s))",
        f"  Ledger attempts={report['ledger_total_attempts']} rejected={report['ledger_rejected_count']} | gpu_touched=False",
        f"  Next guarded command (requires live GPU & owner approval): {next_cmd}",
    ]
    _print_result(report, as_json=args.json, lines=lines)
    return 0


def _cmd_export_adapter(args: argparse.Namespace) -> int:
    try:
        spec = get_model_adapter(args.adapter)
        ds = Path(args.dataset_dir)
        allow_pools = ("clean100_train",) if args.allow_clean100_repro else None
        if args.adapter == "act_lerobot_v3":
            res = validate_act_dataset(
                ds,
                require_causal_36d=not args.skip_causal_check,
                legacy_clean100_36d_mode=bool(args.legacy_clean100_36d_mode),
                allow_seed_pools=allow_pools,
            )
            res["verified"] = res["ok"]
        elif args.adapter == "diffusion_lerobot_v3":
            res = validate_diffusion_dataset(
                ds,
                require_causal_36d=not args.skip_causal_check,
                legacy_clean100_36d_mode=bool(args.legacy_clean100_36d_mode),
                allow_seed_pools=allow_pools,
            )
            res["verified"] = res["ok"]
        elif args.adapter == "pi05_rel_cs50_vla":
            if args.out_dir is None:
                raise ValueError("--out-dir is required for pi05_rel_cs50_vla export.")
            cs = 50 if args.chunk_size is None else int(args.chunk_size)
            exp = export_pi05_rel_cs50_view(
                ds,
                args.out_dir,
                chunk_size=cs,
                link_mode=args.link_mode,
                legacy_clean100_36d_mode=bool(args.legacy_clean100_36d_mode),
                allow_seed_pools=allow_pools,
            )
            ver = verify_pi05_rel_cs50_view(args.out_dir, source_dir=ds)
            res = {"ok": bool(exp["ok"] and ver["ok"]), "adapter": spec.adapter_id, "export": exp, "verification": ver}
        elif args.adapter == "groot_n17_v21_vla":
            if args.out_dir is None:
                raise ValueError("--out-dir is required for groot_n17_v21_vla export.")
            exp = export_groot_v21_dataset(
                ds,
                args.out_dir,
                video_mode=args.video_mode,
                rel_horizon=args.rel_horizon,
                legacy_clean100_36d_mode=bool(args.legacy_clean100_36d_mode),
                allow_seed_pools=allow_pools,
            )
            ver = verify_groot_v21_dataset(args.out_dir)
            res = {"ok": bool(exp["ok"] and ver["ok"]), "adapter": spec.adapter_id, "export": exp, "verification": ver}
        elif args.adapter == "cosmos3_wam_contract":
            if args.out_dir is None:
                raise ValueError("--out-dir is required for cosmos3_wam_contract export.")
            vw = _parse_resolution(args.view_size) or (256, 256)
            cs = 16 if args.chunk_size is None else int(args.chunk_size)
            exp = export_cosmos3_wam_manifest(
                ds,
                args.out_dir,
                view_size=vw,
                chunk_size=cs,
                task_prompt_override=args.task_prompt_override,
                legacy_clean100_36d_mode=bool(args.legacy_clean100_36d_mode),
                allow_seed_pools=allow_pools,
            )
            ver = verify_cosmos3_wam_manifest(args.out_dir, source_dir=ds)
            res = {"ok": bool(exp["ok"] and ver["ok"]), "adapter": spec.adapter_id, "export": exp, "verification": ver}
        else:
            raise ValueError(f"Unsupported adapter: {args.adapter}")
    except (KeyError, FileNotFoundError, FileExistsError, ValueError, RuntimeError, OSError) as exc:
        payload = {"ok": False, "status": "ADAPTER_REJECTED", "error": f"{type(exc).__name__}: {exc}", "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"ADAPTER REJECTED: {type(exc).__name__}: {exc}"])
        return 4

    lines = [
        f"Adapter {spec.adapter_id} [{_badge(spec.qualification.status)}]: ok={res['ok']}",
        f"  Output format={spec.output_format} | trainer_bundled={spec.bundles_training_stack} | lora_guidance_only={spec.lora_guidance_only}",
    ]
    _print_result(res, as_json=args.json, lines=lines)
    return 0 if res["ok"] else 1


def _cmd_compare_generators(args: argparse.Namespace) -> int:
    if args.show_historical:
        rec = historical_schedulegen_receipt().to_dict()
        lines = [
            f"Historical Composite Generator Receipt: {rec['generator_id']} ({rec['evidence_status']})",
            f"  Hardware/Solver/Render: {rec['hardware_gpu']} | {rec['physics_backend']} | {rec['renderer_variant']} @ {rec['resolution_hw']}",
            f"  Metrics: {rec['metrics']}",
            "  Note: Composite historical artifact; NOT eligible for matched live ranking. Published Mimic/SkillGen figures excluded.",
        ]
        _print_result(rec, as_json=args.json, lines=lines)
        return 0
    if not args.receipts:
        payload = {"ok": False, "comparable": False, "ranking_allowed": False, "reason": "Provide --show-historical or --receipts."}
        _print_result(payload, as_json=args.json, lines=[payload["reason"]])
        return 4
    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in receipt")
            obj[k] = v
        return obj

    try:
        resolved_paths = [Path(p).expanduser().resolve() for p in args.receipts]
        loaded = [json.loads(rp.read_text(encoding="utf-8"), object_pairs_hook=_no_dup_pairs) for rp in resolved_paths]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "comparable": False, "ranking_allowed": False, "official_ranking_allowed": False, "comparison_status": "LOAD_FAILED", "reason": f"Failed to load receipt: {exc}"}
        _print_result(payload, as_json=args.json, lines=[payload["reason"]])
        return 4
    comp = compare_generator_receipts(loaded, receipt_base_dirs=[rp.parent for rp in resolved_paths])
    lines = [
        f"Generator Comparison [{comp['comparison_status']}]: comparable={comp['comparable']} | ranking_allowed={comp['ranking_allowed']}",
        f"  Reason: {comp['reason']}",
    ]
    if comp.get("validation_errors"):
        lines.extend(f"  ! {e}" for e in comp["validation_errors"][:8])
    if comp["mismatched_fields"]:
        lines.append(f"  Mismatched fields: {[m['field'] for m in comp['mismatched_fields']]}")
    _print_result(comp, as_json=args.json, lines=lines)
    return 0 if comp["ranking_allowed"] else 4


def _cmd_recovery_plan(args: argparse.Namespace) -> int:
    spec = RecoveryStageSpec(
        stage_id=args.stage_id,
        base_task_id=args.task,
        base_policy_type=args.policy_type,
        base_checkpoint_id=args.checkpoint_id,
        freeze_batchnorm_on_finetune=not args.allow_unfrozen_bn,
    )
    seeds = [int(s) for s in args.seeds] if args.seeds else [998300, 998301]
    try:
        plan = plan_recovery_round(spec, seeds)
    except ValueError as exc:
        payload = {"ok": False, "status": "INVALID_INPUT", "error": str(exc), "gpu_touched": False}
        _print_result(payload, as_json=args.json, lines=[f"INVALID INPUT: {exc}"])
        return 4
    lines = [
        f"Recovery / DAgger Stage Plan: status={plan['status']}",
        f"  Seed audit ok={plan['seed_audit']['ok']} | BN audit passed={plan['batchnorm_audit']['passed']}",
        f"  synthetic_labels_generated={plan['synthetic_labels_generated']} | live_authorized={plan['live_authorized']}",
        "  Blockers:",
        *[f"    - {b}" for b in plan["blockers"]],
    ]
    _print_result(plan, as_json=args.json, lines=lines)
    return 4


def _cmd_quality_report(args: argparse.Namespace) -> int:
    from bimanual_so101.factory.quality_report import run_args
    return run_args(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp_doc = sub.add_parser("doctor", help="Stdlib-only check of CPU packages, assets, media tools, seed splits, and optional dual assets.")
    sp_doc.add_argument("--robot-usd-path", type=Path, default=None)
    sp_doc.add_argument("--analytical-usd-path", type=Path, default=None)
    sp_doc.add_argument("--analytical-manifest-path", type=Path, default=None)
    sp_doc.add_argument("--analytical-manifest-sha256", default=None)
    sp_doc.add_argument("--json", action="store_true")
    sp_doc.set_defaults(func=_cmd_doctor)

    sp_pp = sub.add_parser("pose-pack", help="Generate deterministic pure-CPU equivalent pose-pack (optional calibrated USD parity check).")
    sp_pp.add_argument(
        "--task",
        choices=(
            "cube_handover_v1",
            "cube_stack_v1",
            "cooperative_stack_native_v0",
            "bimanual_cube_sort_v1",
            "multicolor_cube_sort_v1",
            "cooperative_stack_bimanual_v1",
            "cooperative_stack_bimanual_supported_v0",
        ),
        default="cube_handover_v1",
        metavar="{cube_handover_v1,bimanual_cube_sort_v1,cooperative_stack_bimanual_v1}",
    )
    sp_pp.add_argument("--arm-layout", default="tabletop_parallel_v1")
    sp_pp.add_argument("--home-pose", default="folded_home_v1")
    sp_pp.add_argument("--out", type=Path, default=None)
    sp_pp.add_argument("--robot-usd-path", type=Path, default=None)
    sp_pp.add_argument("--analytical-usd-path", type=Path, default=None)
    sp_pp.add_argument("--analytical-manifest-path", type=Path, default=None)
    sp_pp.add_argument("--analytical-manifest-sha256", default=None)
    sp_pp.add_argument("--json", action="store_true")
    sp_pp.set_defaults(func=_cmd_pose_pack)

    sp_list = sub.add_parser("list", help="List tasks, generators, hardware profiles, backends, and adapters.")
    sp_list.add_argument("--json", action="store_true")
    sp_list.set_defaults(func=_cmd_list)

    sp_ins = sub.add_parser("inspect", help="Inspect a factory combination and scaled camera intrinsics.")
    sp_ins.add_argument("--config", type=Path, default=None, help="Optional YAML/JSON factory config file.")
    sp_ins.add_argument("--task", default="cube_handover_v1")
    sp_ins.add_argument("--generator", default=None)
    sp_ins.add_argument("--profile", default="canonical_n16_32g")
    sp_ins.add_argument("--physics-backend", default=None)
    sp_ins.add_argument("--renderer", default=None)
    sp_ins.add_argument("--resolution", default=None, help="HxW, e.g. 480x480 or 256x256")
    sp_ins.add_argument("--arm-layout", default="tabletop_parallel_v1")
    sp_ins.add_argument("--home-pose", default="folded_home_v1")
    sp_ins.add_argument("--environment-profile", default="m16_hybrid_legacy_overhead_v1")
    sp_ins.add_argument("--overview-camera-preset", default=None)
    sp_ins.add_argument("--custom-camera-pose", action="append", default=[], help="Custom camera pose override cam=<JSON object>.")
    sp_ins.add_argument("--num-cert-envs", type=int, default=None)
    sp_ins.add_argument("--num-render-envs", type=int, default=None)
    sp_ins.add_argument("--override", action="append", default=[], help="Scene override key=<JSON value>.")
    sp_ins.add_argument("--allow-unqualified", action="store_true")
    sp_ins.add_argument("--json", action="store_true")
    sp_ins.set_defaults(func=_cmd_inspect)

    sp_init = sub.add_parser("init-config", help="Generate and validate a YAML/JSON so101_factory_config_v1 file (CPU-only).")
    sp_init.add_argument("--task", default="cube_handover_v1")
    sp_init.add_argument("--generator", default=None)
    sp_init.add_argument("--profile", default=None)
    sp_init.add_argument("--environment-profile", default="m16_hybrid_legacy_overhead_v1")
    sp_init.add_argument("--physics-backend", default=None)
    sp_init.add_argument("--renderer", default=None)
    sp_init.add_argument("--resolution", default=None, help="HxW, e.g. 480x480 or 256x256")
    sp_init.add_argument("--arm-layout", default="tabletop_parallel_v1")
    sp_init.add_argument("--home-pose", default="folded_home_v1")
    sp_init.add_argument("--overview-camera-preset", default=None)
    sp_init.add_argument("--custom-camera-pose", action="append", default=[], help="Custom camera pose override cam=<JSON object>.")
    sp_init.add_argument("--category", default=None)
    sp_init.add_argument("--count", type=int, default=1)
    sp_init.add_argument("--seed-base", type=int, default=990000)
    sp_init.add_argument("--cpu-workers", type=int, default=1)
    sp_init.add_argument("--num-cert-envs", type=int, default=None)
    sp_init.add_argument("--num-render-envs", type=int, default=None)
    sp_init.add_argument("--override", action="append", default=[], help="Scene override key=<JSON value>.")
    sp_init.add_argument("--quota-tight", action="store_true", default=False)
    sp_init.add_argument("--allow-unqualified", action="store_true", default=False)
    sp_init.add_argument("--notes", default="")
    sp_init.add_argument("--out", type=Path, default=None, help="Output .yaml/.yml/.json config path.")
    sp_init.add_argument("--force", action="store_true", default=False, help="Allow overwriting an existing --out file.")
    sp_init.add_argument("--json", action="store_true")
    sp_init.set_defaults(func=_cmd_init_config)

    sp_plan = sub.add_parser("plan", help="CPU planning & inspection (max 2 workers; export Stage 0 bundles for stage1-bridge).")
    sp_plan.add_argument("--config", type=Path, default=None, help="Optional YAML/JSON factory config file.")
    sp_plan.add_argument("--task", default="cube_handover_v1")
    sp_plan.add_argument("--generator", default=None)
    sp_plan.add_argument("--profile", default="cpu_dev_only")
    sp_plan.add_argument("--physics-backend", default=None)
    sp_plan.add_argument("--renderer", default=None)
    sp_plan.add_argument("--resolution", default=None)
    sp_plan.add_argument("--arm-layout", default="tabletop_parallel_v1")
    sp_plan.add_argument("--home-pose", default="folded_home_v1")
    sp_plan.add_argument("--environment-profile", default="m16_hybrid_legacy_overhead_v1")
    sp_plan.add_argument("--overview-camera-preset", default=None)
    sp_plan.add_argument("--custom-camera-pose", action="append", default=[], help="Custom camera pose override cam=<JSON object>.")
    sp_plan.add_argument("--num-cert-envs", type=int, default=None)
    sp_plan.add_argument("--num-render-envs", type=int, default=None)
    sp_plan.add_argument("--quota-tight", action="store_true", default=False)
    sp_plan.add_argument("--category", default=None)
    sp_plan.add_argument("--count", type=int, default=1)
    sp_plan.add_argument("--seed-base", type=int, default=985100, help="Fresh non-reserved seed base (default: 985100).")
    sp_plan.add_argument("--seed-purpose", choices=("fresh_generation", "clean100_repro"), default="fresh_generation")
    sp_plan.add_argument("--cpu-workers", type=int, default=2, help="Bounded 1..2 CPU workers (uses ProcessPoolExecutor when >1 and count>1).")
    sp_plan.add_argument("--override", action="append", default=[], help="Scene override key=<JSON value>.")
    sp_plan.add_argument("--out-dir", type=Path, default=None, help="Fresh output dir for eligible NPZ+JSON plan bundles.")
    sp_plan.add_argument("--allow-unqualified", action="store_true")
    sp_plan.add_argument("--allow-clean100-repro", action="store_true")
    sp_plan.add_argument("--json", action="store_true")
    sp_plan.set_defaults(func=_cmd_plan)

    sp_val = sub.add_parser("validate-config", help="Validate a YAML/JSON factory config and optional native scene blueprint.")
    sp_val.add_argument("--config", type=Path, required=True)
    sp_val.add_argument("--check-native-scene", action="store_true")
    sp_val.add_argument("--allow-unqualified", action="store_true")
    sp_val.add_argument("--json", action="store_true")
    sp_val.set_defaults(func=_cmd_validate_config)

    sp_report = sub.add_parser("report", help="Read-only CPU report for an existing owner-verified Stage1+2 export.")
    sp_report.add_argument("--stage1-receipt", type=Path, required=True)
    sp_report.add_argument("--stage1-owner", type=Path, required=True)
    sp_report.add_argument("--stage2-dir", type=Path, required=True)
    sp_report.add_argument("--robot-usd", type=Path)
    sp_report.add_argument("--hard3-source-proof", type=Path)
    sp_report.add_argument("--hard3-source-proof-sha256")
    sp_report.add_argument("--container-only", action="store_true", help="Skip RGB decode; always reports HOLD, never a complete quality pass.")
    sp_report.add_argument("--out", type=Path, required=True, help="Fresh output JSON outside all source evidence trees.")
    sp_report.set_defaults(func=_cmd_quality_report)

    sp_br = sub.add_parser("stage1-bridge", help="Verify exported Stage 0 plan bundles and emit owner-gated Stage 1 command.")
    sp_br.add_argument("--bundle-dir", type=Path, required=True)
    sp_br.add_argument("--expected-bundle-manifest-sha256", default=None)
    sp_br.add_argument("--task", default=None)
    sp_br.add_argument("--profile", default="canonical_n1")
    sp_br.add_argument("--arm-layout", default="tabletop_parallel_v1")
    sp_br.add_argument("--home-pose", default="folded_home_v1")
    sp_br.add_argument("--robot-usd-path", type=Path, default=None)
    sp_br.add_argument("--analytical-usd-path", type=Path, default=None)
    sp_br.add_argument("--analytical-manifest-path", type=Path, default=None)
    sp_br.add_argument("--analytical-manifest-sha256", default=None)
    sp_br.add_argument("--require-dual-assets", action="store_true", default=False, help="Fail closed (HOLD) instead of emitting placeholders when dual-asset flags are omitted.")
    sp_br.add_argument("--allow-clean100-repro", action="store_true")
    sp_br.add_argument("--json", action="store_true")
    sp_br.set_defaults(func=_cmd_stage1_bridge)

    sp_cert = sub.add_parser("certify-gate", help="Strictly validate Stage 1 physical certification receipt before Stage 2 render.")
    sp_cert.add_argument("--stage1-receipt", type=Path, required=True)
    sp_cert.add_argument("--task", default=None, help="Optional expected task_id to enforce.")
    sp_cert.add_argument("--expected-receipt-sha256", default=None, help="Optional pinned Stage 1 receipt SHA-256.")
    sp_cert.add_argument("--expected-job-identity-digest", default=None, help="Optional pinned stage-invariant job_identity_digest.")
    sp_cert.add_argument("--robot-usd-path", type=Path, default=None, help="Actual local robot USD file to rehash against receipt.")
    sp_cert.add_argument("--owner-receipt", type=Path, default=None, help="Owner-produced Stage 1 provenance receipt to rehash.")
    sp_cert.add_argument("--analytical-usd-path", type=Path, default=None)
    sp_cert.add_argument("--analytical-manifest-path", type=Path, default=None)
    sp_cert.add_argument("--analytical-manifest-sha256", default=None)
    sp_cert.add_argument("--allow-noncanonical-robot-usd", action="store_true", default=False)
    sp_cert.add_argument("--allow-clean100-repro", action="store_true")
    sp_cert.add_argument("--json", action="store_true")
    sp_cert.set_defaults(func=_cmd_certify_gate)

    sp_exp = sub.add_parser("export-adapter", help="Validate (ACT/Diffusion) or export experimental CPU contract (Pi0.5/GR00T/Cosmos3).")
    sp_exp.add_argument("--adapter", required=True)
    sp_exp.add_argument("--dataset-dir", type=Path, required=True)
    sp_exp.add_argument("--out-dir", type=Path, default=None)
    sp_exp.add_argument("--chunk-size", type=int, default=None, help="Defaults to 50 for Pi0.5, 16 for Cosmos3.")
    sp_exp.add_argument("--rel-horizon", type=int, default=40)
    sp_exp.add_argument("--view-size", default="256x256")
    sp_exp.add_argument("--link-mode", choices=("copy", "symlink"), default="copy")
    sp_exp.add_argument("--video-mode", choices=("copy", "symlink", "hardlink"), default="copy")
    sp_exp.add_argument("--task-prompt-override", default=None)
    sp_exp.add_argument("--legacy-clean100-36d-mode", action="store_true", help="Explicitly allow archived clean100 legacy 36D same-tick aux leak for ACT/Diffusion.")
    sp_exp.add_argument("--allow-clean100-repro", action="store_true")
    sp_exp.add_argument("--skip-causal-check", action="store_true")
    sp_exp.add_argument("--json", action="store_true")
    sp_exp.set_defaults(func=_cmd_export_adapter)

    sp_cmp = sub.add_parser("compare-generators", help="Show historical composite receipt or strictly compare matched v2 receipts.")
    sp_cmp.add_argument("--show-historical", action="store_true")
    sp_cmp.add_argument("--receipts", nargs="+", default=[])
    sp_cmp.add_argument("--json", action="store_true")
    sp_cmp.set_defaults(func=_cmd_compare_generators)

    sp_rec = sub.add_parser("recovery-plan", help="Audit pending post-eval DAgger/recovery stage (always HOLD until qualified).")
    sp_rec.add_argument("--stage-id", default="diffusion_dagger_round1")
    sp_rec.add_argument("--task", default="cube_handover_v1")
    sp_rec.add_argument("--policy-type", default="diffusion")
    sp_rec.add_argument("--checkpoint-id", default="diffusion_028000_ema")
    sp_rec.add_argument("--seeds", nargs="+", type=int, default=[])
    sp_rec.add_argument("--allow-unfrozen-bn", action="store_true")
    sp_rec.add_argument("--json", action="store_true")
    sp_rec.set_defaults(func=_cmd_recovery_plan)

    sp_sel = sub.add_parser("select-profile", help="Select hardware profile manually or automatically across entry-level to datacenter/multi-GPU.")
    sp_sel.add_argument("--profile", default="auto", help="Explicit profile ID or 'auto' (default).")
    sp_sel.add_argument("--target-gpu-vram-gib", type=float, default=None)
    sp_sel.add_argument("--target-gpu-count", type=int, default=None)
    sp_sel.add_argument("--target-gpu-name", default=None)
    sp_sel.add_argument("--preference", choices=("balanced", "max_throughput", "max_fidelity", "canonical_qualified_only"), default="balanced")
    sp_sel.add_argument("--prefer-qualified", action="store_true", default=False)
    sp_sel.add_argument("--allow-gpu-probe", action="store_true", default=False)
    sp_sel.add_argument("--out", type=Path, default=None)
    sp_sel.add_argument("--json", action="store_true")
    sp_sel.set_defaults(func=_cmd_select_profile)

    sub.add_parser("autotune", help="Forward to scripts/autotune_ceilings.py for adaptive hardware ceiling sweeps.")
    sub.add_parser("ledger", help="Forward to scripts/experiment_ledger.py for signed experiment ledger & reports.")
    return p


def _extract_provided_flags(raw_argv: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for tok in raw_argv:
        if tok.startswith("--") and len(tok) > 2:
            name = tok[2:].split("=", 1)[0].replace("-", "_")
            out.add(name)
    return out


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    if raw and raw[0] in ("autotune", "ledger"):
        import importlib.util

        target_script = "autotune_ceilings.py" if raw[0] == "autotune" else "experiment_ledger.py"
        mod_name = f"_so101_{raw[0]}_forwarder"
        script_path = Path(__file__).resolve().parent / target_script
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sub_argv = raw[2:] if (len(raw) > 1 and raw[1] == "--") else raw[1:]
        return int(mod.main(sub_argv))
    args = build_parser().parse_args(raw)
    args._provided_flags = _extract_provided_flags(raw)
    if args.command not in ("doctor", "pose-pack", "select-profile", "report"):
        _load_factory_globals()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
