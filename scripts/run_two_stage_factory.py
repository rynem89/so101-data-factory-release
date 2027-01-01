#!/usr/bin/env python3
"""Two-stage batched OVPhysX + OVRTX RTPT dataset factory CLI (owner-locked GPU dispatch).

Default ``--mode plan_only`` is strictly CPU-only (zero GPU allocation, zero simulator launch).
Live ``--mode stage1_only|stage2_only|full`` requires:
  - ``--execute --explicit-go``
  - ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1``
  - non-empty ``CUDA_VISIBLE_DEVICES``
  - verified local robot USD (``--robot-usd-path`` or ``SO101_ROBOT_USD_PATH``), explicitly
    propagated to every isolated child worker
  - fresh ``--out-dir`` (refuses to overwrite an existing ``owner_receipt.json``)
Each GPU stage runs in its own session process group via ``run_owned_gpu_subprocess`` under
exclusive ``fcntl.flock``, idle VRAM/RAM admission, continuous VRAM/RAM/wall monitoring,
and verified PGID reaping. Remote distributed factory workers are NOT implemented.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from bimanual_so101.core.dual_assets import (
    build_asset_contract,
    check_stage1_dual_evidence,
    dual_asset_contract_digest,
    verify_asset_contract,
)
from bimanual_so101.core.paths import resolve_robot_usd_path
from bimanual_so101.core.task_contract import (
    ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
    build_contract_for_profile,
)
from bimanual_so101.data.batched_factory import (
    DEFAULT_MAX_TOTAL_VRAM_MIB,
    WORKSPACE_MODES,
    load_stage1_cert_receipt,
    sha256_file,
)
from bimanual_so101.data.clean100_manifest import load_clean100_manifest
from bimanual_so101.sim.gpu_guard import (
    DEFAULT_GPU_LOCK_PATH,
    DEFAULT_HARD_MIN_RAM_GIB,
    DEFAULT_MAX_IDLE_VRAM_MIB,
    DEFAULT_MIN_ADMISSION_RAM_GIB,
    enforce_live_gpu_guards,
    run_owned_gpu_subprocess,
)


def _save_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def _parse_resolution_hw(raw: str | None) -> tuple[int, int]:
    if not raw:
        return (480, 480)
    parts = str(raw).lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"--resolution must be formatted as HxW (e.g. 480x480), got {raw!r}")
    h, w = int(parts[0]), int(parts[1])
    if h < 32 or w < 32 or h > 1024 or w > 1024 or h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"--resolution HxW entries must be even ints in [32, 1024], got {(h, w)!r}")
    return (h, w)


def _run_stage_worker(stage: str, spec_path: Path, result_path: Path) -> int:
    from bimanual_so101.core.ownership import verify_canonical_owner_pid

    verify_canonical_owner_pid("SO101_OWNER_PID", message="Stage worker must be invoked strictly by the owning factory process")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    robot_usd = resolve_robot_usd_path(spec["robot_usd_path"], must_exist=True)
    task_id = str(spec.get("task_id", "cube_handover_v1"))

    if task_id not in (
        "cube_handover_v1",
        "cube_stack_v1",
        "cooperative_stack_native_v0",
        "bimanual_cube_sort_v1",
        "multicolor_cube_sort_v1",
        "cooperative_stack_bimanual_v1",
        "cooperative_stack_bimanual_supported_v0",
    ):
        raise ValueError(f"Unsupported task_id in stage worker: {task_id!r}")

    from bimanual_so101.data.batched_factory import (
        run_stage1_batched_certification,
        run_stage1_task_batched_certification,
        run_stage2_batched_render_and_export,
        run_stage2_task_batched_render_and_export,
    )

    if stage == "stage1":
        dual_assets = verify_asset_contract(spec.get("dual_asset_contract"), robot_usd)
        stop_q = spec.get("stop_after_quotas")
        if task_id == "cube_handover_v1":
            res = run_stage1_batched_certification(
                spec["planned_cases"],
                cert_dir=Path(spec["cert_dir"]),
                num_envs=int(spec["num_envs"]),
                environment_profile=str(spec["environment_profile"]),
                device=str(spec["device"]),
                max_total_vram_mib=float(spec["max_total_vram_mib"]),
                stop_after_quotas=stop_q,
                quota_tight=bool(spec.get("quota_tight", False)),
                robot_usd_path=robot_usd,
                dual_asset_contract=dual_assets,
                effective_scene_digest=spec.get("effective_scene_digest"),
                job_identity_digest=spec.get("job_identity_digest"),
                run_request_digest=spec.get("run_request_digest"),
                profile_id=str(spec.get("profile_id", "canonical_n1")),
                source=str(spec.get("source", "built_in_synthetic_templates")),
                owner_id=str(spec.get("owner_id", "two_stage_factory_owner_v1")),
            )
        else:
            res = run_stage1_task_batched_certification(
                spec["planned_cases"],
                task_id=task_id,
                cert_dir=Path(spec["cert_dir"]),
                num_envs=int(spec["num_envs"]),
                environment_profile=str(spec["environment_profile"]),
                device=str(spec["device"]),
                max_total_vram_mib=float(spec["max_total_vram_mib"]),
                stop_after_quotas=stop_q,
                quota_tight=bool(spec.get("quota_tight", False)),
                robot_usd_path=robot_usd,
                dual_asset_contract=dual_assets,
                effective_scene_digest=spec.get("effective_scene_digest"),
                job_identity_digest=spec.get("job_identity_digest"),
                run_request_digest=spec.get("run_request_digest"),
                profile_id=str(spec.get("profile_id", "canonical_n1")),
                source=str(spec.get("source", "plan_bundle_bridge")),
                owner_id=str(spec.get("owner_id", "two_stage_factory_owner_v1")),
                plan_bundle_manifest_sha256=spec.get("plan_bundle_manifest_sha256"),
                plan_bundle_dir=Path(spec["plan_bundle_dir"]) if spec.get("plan_bundle_dir") else None,
                job_spec=spec.get("job_spec"),
                arm_layout_preset=str(spec.get("arm_layout_preset", "tabletop_parallel_v1")),
                home_pose_preset=str(spec.get("home_pose_preset", "folded_home_v1")),
                capture_simscale_source_boundary=bool(spec.get("capture_simscale_source_boundary",False)),
                enable_simscale_grasp_correction=bool(spec.get("enable_simscale_grasp_correction",False)),
                simscale_source_cert_npz=spec.get("simscale_source_cert_npz"),
                simscale_source_cert_sha256=spec.get("simscale_source_cert_sha256"),
                supported_sort_reference_cert=spec.get("supported_sort_reference_cert"),
            )
    elif stage == "stage2":
        from bimanual_so101.factory.contracts import canonical_so101_embodiment
        from bimanual_so101.factory.profiles import CANONICAL_CALIBRATION_ID, validate_stage1_cert_gate
        from bimanual_so101.factory.tasks import TASK_REGISTRY

        allow_pools = spec.get("allow_seed_pools")
        arm_layout = str(spec.get("arm_layout_preset", "tabletop_parallel_v1"))
        home_preset = str(spec.get("home_pose_preset", "folded_home_v1"))
        exp_scene_digest = TASK_REGISTRY[task_id].scene_spec.spec_digest()
        exp_emb_digest = canonical_so101_embodiment(arm_layout_preset=arm_layout, home_pose_preset=home_preset).spec_digest()
        owner_p = spec.get("owner_receipt_path")
        if not owner_p:
            raise ValueError("Stage 2 worker spec missing required 'owner_receipt_path'")
        s1_rp = Path(spec["stage1_receipt"]).expanduser().resolve()
        gate_res = validate_stage1_cert_gate(
            s1_rp,
            expected_task_id=task_id,
            expected_scene_digest=exp_scene_digest,
            expected_embodiment_digest=exp_emb_digest,
            expected_calibration_id=CANONICAL_CALIBRATION_ID,
            expected_motor_profile="ov_physx_fallback",
            expected_profile_id=spec.get("expected_profile_id"),
            expected_environment_profile=str(spec["environment_profile"]),
            expected_receipt_sha256=spec.get("stage1_receipt_sha256"),
            supported_source_proof=spec.get("supported_source_proof"),
            expected_job_identity_digest=spec.get("expected_job_identity_digest"),
            expected_run_request_digest=spec.get("expected_stage1_run_request_digest"),
            robot_usd_path=robot_usd,
            owner_receipt_path=owner_p,
            allow_seed_pools=allow_pools,
            require_robot_usd_sha=True,
            require_owner_provenance=True,
            allow_noncanonical_robot_usd=bool(spec.get("allow_noncanonical_robot_usd", False)),
        )
        if gate_res.get("ready_for_stage2_render") is not True:
            raise ValueError(
                f"Stage 2 worker refused unverified Stage 1 receipt (gate_status={gate_res.get('gate_status')!r})"
            )
        dual_assets = verify_asset_contract(spec.get("dual_asset_contract"), robot_usd)
        check_stage1_dual_evidence(s1_rp, owner_p, dual_assets, robot_usd)
        norm_certified: list[dict[str, Any]] = []
        for rec in gate_res["certified_records"]:
            raw_p = Path(str(rec["cert_npz_path"]))
            res_p = (raw_p if raw_p.is_absolute() else (s1_rp.parent / raw_p)).resolve()
            norm_certified.append({**rec, "cert_npz_path": str(res_p)})
        raw_qd = spec.get("encode_queue_depth", 0)
        if type(raw_qd) is not int or not (0 <= raw_qd <= 64):
            raise ValueError(f"Stage 2 worker spec encode_queue_depth must be strict int in [0, 64], got {raw_qd!r}")
        raw_ft = spec.get("ffmpeg_threads")
        if raw_ft is not None and (type(raw_ft) is not int or raw_ft < 1):
            raise ValueError(f"Stage 2 worker spec ffmpeg_threads must be strict int >= 1 or None, got {raw_ft!r}")
        if task_id == "cube_handover_v1":
            res = run_stage2_batched_render_and_export(
                norm_certified,
                out_dir=Path(spec["out_dir"]),
                num_envs=int(spec["num_envs"]),
                render_warmup_frames=int(spec["render_warmup_frames"]),
                environment_profile=str(spec["environment_profile"]),
                device=str(spec["device"]),
                max_total_vram_mib=float(spec["max_total_vram_mib"]),
                seed_ledger=gate_res["ledger"],
                robot_usd_path=robot_usd,
                dual_asset_contract=dual_assets,
                stage1_receipt_path=s1_rp,
                owner_receipt_path=owner_p,
                expected_profile_id=spec.get("expected_profile_id"),
                expected_effective_scene_digest=spec.get("effective_scene_digest"),
                expected_job_identity_digest=spec.get("expected_job_identity_digest"),
                expected_stage1_receipt_sha256=spec.get("stage1_receipt_sha256"),
                expected_stage1_run_request_digest=spec.get("expected_stage1_run_request_digest"),
                stage2_run_request_digest=spec.get("stage2_run_request_digest"),
                allow_noncanonical_robot_usd=bool(spec.get("allow_noncanonical_robot_usd", False)),
                allow_seed_pools=allow_pools,
                vectorized_pose_pack=bool(spec.get("vectorized_pose_pack", False)),
                pack_waves_by_length=bool(spec.get("pack_waves_by_length", False)),
                encode_queue_depth=raw_qd,
                ffmpeg_threads=raw_ft,
            )
        else:
            raw_res_hw = spec.get("resolution_hw", [480, 480])
            res = run_stage2_task_batched_render_and_export(
                norm_certified,
                task_id=task_id,
                out_dir=Path(spec["out_dir"]),
                num_envs=int(spec["num_envs"]),
                render_warmup_frames=int(spec["render_warmup_frames"]),
                environment_profile=str(spec["environment_profile"]),
                device=str(spec["device"]),
                max_total_vram_mib=float(spec["max_total_vram_mib"]),
                seed_ledger=gate_res["ledger"],
                robot_usd_path=robot_usd,
                dual_asset_contract=dual_assets,
                stage1_receipt_path=s1_rp,
                owner_receipt_path=owner_p,
                expected_profile_id=spec.get("expected_profile_id"),
                expected_effective_scene_digest=spec.get("effective_scene_digest"),
                expected_job_identity_digest=spec.get("expected_job_identity_digest"),
                expected_stage1_receipt_sha256=spec.get("stage1_receipt_sha256"),
                supported_source_proof=spec.get("supported_source_proof"),
                expected_stage1_run_request_digest=spec.get("expected_stage1_run_request_digest"),
                stage2_run_request_digest=spec.get("stage2_run_request_digest"),
                expected_job_spec_digest=spec.get("job_spec_digest"),
                scene_overrides=spec.get("scene_overrides"),
                allow_noncanonical_robot_usd=bool(spec.get("allow_noncanonical_robot_usd", False)),
                allow_seed_pools=allow_pools,
                renderer_variant=str(spec.get("renderer_variant", "ovrtx_pathtraced")),
                resolution_hw=(int(raw_res_hw[0]), int(raw_res_hw[1])),
                arm_layout_preset=str(spec.get("arm_layout_preset", "tabletop_parallel_v1")),
                home_pose_preset=home_preset,
                overview_camera_preset=spec.get("overview_camera_preset"),
                custom_camera_poses=spec.get("custom_camera_poses"),
                vectorized_pose_pack=bool(spec.get("vectorized_pose_pack", False)),
                pack_waves_by_length=bool(spec.get("pack_waves_by_length", False)),
                encode_queue_depth=raw_qd,
                ffmpeg_threads=raw_ft,
            )
    else:
        raise ValueError(f"Unknown stage worker: {stage!r}")

    _save_json_exclusive(result_path, res)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("plan_only", "stage1_only", "stage2_only", "stage2_render_only", "full"), default="plan_only")
    p.add_argument(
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
        help="Rigid task ID (cube_handover_v1, cooperative_stack_bimanual_v1, multicolor_cube_sort_v1, etc.).",
    )
    p.add_argument("--plan-bundle-dir", type=Path, default=None, help="Optional verified Stage 0 ExpertPlanArtifact bundle directory (from so101_factory.py plan).")
    p.add_argument("--expected-bundle-manifest-sha256", default=None, help="Pinned planner bundle_manifest_sha256 (REQUIRED for live --execute with --plan-bundle-dir).")
    p.add_argument("--arm-layout", default="tabletop_parallel_v1")
    p.add_argument("--home-pose", default="folded_home_v1")
    p.add_argument("--renderer-variant", default="ovrtx_pathtraced")
    p.add_argument("--resolution", default="480x480", help="Stage 2 render resolution as HxW (even ints in [32, 1024]).")
    p.add_argument("--overview-camera-preset", default=None)
    p.add_argument(
        "--custom-camera-pose",
        action="append",
        default=[],
        help="Custom camera pose override cam=<JSON object>, e.g. overview='{\"pos_m\":[0.05,0,0.65],\"focal_length_mm\":27.0}'.",
    )
    p.add_argument("--capture-simscale-source-boundary",action="store_true",default=False)
    p.add_argument("--enable-simscale-grasp-correction",action="store_true",default=False)
    p.add_argument("--simscale-source-cert-npz",type=Path,default=None)
    p.add_argument("--supported-sort-relay-reference-cert",type=Path,default=None,help="Opt-in explicitly reviewed N1 measured supported relay Stage1-only; supply authorized reference cert externally.")
    p.add_argument("--simscale-source-cert-sha256",default=None)
    p.add_argument("--allow-unqualified-task", action="store_true", default=False, help="Explicitly authorize live Stage 1/2 execution for GPU-unqualified rigid tasks.")
    p.add_argument("--clean100-manifest", action="store_true", help="Target the exact 100 seeds from manifests/clean100_manifest.json.")
    p.add_argument("--categories", nargs="+", default=["cat1_normal", "cat2_pickup_corr", "cat3_handover_corr", "cat4_dual_corr"])
    p.add_argument("--count-per-category", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=990000, help="Fresh non-reserved base seed for generation (990000..993999 clear across 4 categories); ignored only for --clean100-manifest.")
    p.add_argument("--quota-tight", action="store_true", default=False, help="Opt-in: cap per-batch category scheduling to remaining quota.")
    p.add_argument("--quota-per-category", type=int, default=None, help="Optional per-category accepted demo quota target.")
    p.add_argument("--source-parquet", type=Path, help="Optional compatible local action parquet for expert skill extraction.")
    p.add_argument("--workspace-mode", choices=tuple(sorted(WORKSPACE_MODES)), default="coverage_20mm_15deg")
    p.add_argument("--cpu-workers", type=int, default=2, help="Local CPU planning workers (default: 2).")
    p.add_argument("--num-cert-envs", type=int, default=16, help="Batched headless OVPhysX certification envs.")
    p.add_argument("--num-render-envs", type=int, default=16, help="Batched OVRTX RTPT render/export envs.")
    p.add_argument("--render-warmup-frames", type=int, default=8)
    p.add_argument("--vectorized-pose-pack", action="store_true", default=False, help="Opt-in: precompute contiguous Stage 2 pose batches with bit-exact parity.")
    p.add_argument("--pack-waves-by-length", action="store_true", default=False, help="Opt-in: stably bucket Stage 2 execution waves by descending episode length while preserving published episode indices.")
    p.add_argument("--encode-queue-depth", type=int, default=0, help="Opt-in: bounded async feeder queue depth per StreamingMP4Writer (0 preserves synchronous write).")
    p.add_argument("--ffmpeg-threads", type=int, default=None, help="Opt-in: explicit ffmpeg -threads per StreamingMP4Writer (None preserves default 1 if N>=4 else auto).")
    p.add_argument("--stage1-receipt", type=Path, default=None, help="Path to stage1_cert_receipt.json (required for --mode stage2_only).")
    p.add_argument("--supported-source-proof", type=Path, default=None, help="External reviewed hard3 source proof JSON (no raw files bundled).")
    p.add_argument("--expected-supported-source-proof-sha256", default=None, help="Externally reviewed exact hard3 source proof SHA-256.")
    p.add_argument("--stage1-owner-receipt", type=Path, default=None, help="Path to owner_receipt.json / stage1_owner_provenance.json (required for live stage2_only).")
    p.add_argument("--expected-stage1-receipt-sha256", default=None, help="Optional pinned Stage 1 receipt SHA-256 enforced on stage2_only.")
    p.add_argument("--expected-stage1-run-request-digest", default=None, help="Optional pinned original Stage 1 run_request_digest enforced on stage2_only.")
    p.add_argument("--allow-noncanonical-robot-usd", action="store_true", default=False, help="Explicitly allow non-canonical USD bytes matching receipt SHA (marks run unqualified).")
    p.add_argument("--max-total-vram-mib", type=float, default=DEFAULT_MAX_TOTAL_VRAM_MIB)
    p.add_argument("--max-idle-vram-mib", type=float, default=DEFAULT_MAX_IDLE_VRAM_MIB)
    p.add_argument("--min-admission-ram-gib", type=float, default=DEFAULT_MIN_ADMISSION_RAM_GIB)
    p.add_argument("--hard-min-ram-gib", type=float, default=DEFAULT_HARD_MIN_RAM_GIB)
    p.add_argument("--wall-s", type=float, default=3600.0)
    p.add_argument("--lock-timeout-s", type=float, default=120.0)
    p.add_argument("--environment-profile", default=ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)
    p.add_argument("--robot-usd-path", type=Path, default=None)
    p.add_argument("--analytical-usd-path", type=Path, default=None)
    p.add_argument("--analytical-manifest-path", type=Path, default=None)
    p.add_argument("--analytical-manifest-sha256", default=None)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/factory_run"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p.add_argument("--execute", action="store_true", default=False)
    p.add_argument("--explicit-go", action="store_true", default=False)
    p.add_argument("--_stage-worker", choices=("stage1", "stage2"), default=None, help=argparse.SUPPRESS)
    p.add_argument("--_stage-spec", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--_stage-result", type=Path, default=None, help=argparse.SUPPRESS)
    return p


def _dispatch_stage_owned(
    *,
    stage: str,
    spec: dict[str, Any],
    spec_path: Path,
    result_path: Path,
    log_path: Path,
    robot_usd: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _save_json_exclusive(spec_path, spec)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_stage-worker",
        stage,
        "--_stage-spec",
        str(spec_path),
        "--_stage-result",
        str(result_path),
        "--robot-usd-path",
        str(robot_usd),
    ]
    owner_res = run_owned_gpu_subprocess(
        cmd,
        lock_path=args.lock_path,
        lock_timeout_s=float(args.lock_timeout_s),
        wall_s=float(args.wall_s),
        cap_vram_mib=float(args.max_total_vram_mib),
        max_idle_vram_mib=float(args.max_idle_vram_mib),
        min_admission_ram_gib=float(args.min_admission_ram_gib),
        hard_min_ram_gib=float(args.hard_min_ram_gib),
        env={
            "SO101_ROBOT_USD_PATH": str(robot_usd),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
        },
        log_path=log_path,
        require_offline=True,
        require_idle_release=True,
        device=args.device,
    )
    if owner_res["status"] != "pass":
        return owner_res, {}
    return owner_res, json.loads(result_path.read_text(encoding="utf-8"))


def _extract_provided_flags(raw_argv: list[str]) -> set[str]:
    out: set[str] = set()
    for tok in raw_argv:
        if tok.startswith("--") and len(tok) > 2:
            out.add(tok[2:].split("=", 1)[0].replace("-", "_"))
    return out


def _build_stage_run_request_payload(
    *,
    job_identity_digest: str,
    mode: str,
    task_id: str,
    environment_profile: str,
    effective_scene_digest: str,
    embodiment_digest: str,
    dual_asset_contract_digest: str | None,
    target_summary: dict[str, Any],
    args: argparse.Namespace,
    res_hw: tuple[int, int],
    custom_camera_poses: dict[str, dict[str, Any]] | None,
    skill_source: str,
    source_parquet_sha256: str | None,
    stop_after_quotas: dict[str, int] | None,
    expected_stage1_receipt_sha256: str | None,
    expected_stage1_run_request_digest: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "so101_stage_run_request_v2",
        "job_identity_digest": str(job_identity_digest),
        "mode": str(mode),
        "task_id": str(task_id),
        "environment_profile": str(environment_profile),
        "effective_scene_digest": str(effective_scene_digest),
        "embodiment_digest": str(embodiment_digest),
        "dual_asset_contract_digest": dual_asset_contract_digest,
        "target": target_summary,
        "workspace_mode": str(args.workspace_mode),
        "wall_s": float(args.wall_s),
        "max_total_vram_mib": float(args.max_total_vram_mib),
        "max_idle_vram_mib": float(args.max_idle_vram_mib),
        "min_admission_ram_gib": float(args.min_admission_ram_gib),
        "hard_min_ram_gib": float(args.hard_min_ram_gib),
        "cpu_workers": int(args.cpu_workers),
        "num_cert_envs": int(args.num_cert_envs),
        "num_render_envs": int(args.num_render_envs),
        "render_warmup_frames": int(args.render_warmup_frames),
        "renderer_variant": str(args.renderer_variant),
        "resolution_hw": [int(res_hw[0]), int(res_hw[1])],
        "overview_camera_preset": args.overview_camera_preset,
        "custom_camera_poses": dict(custom_camera_poses or {}),
        "arm_layout_preset": str(args.arm_layout),
        "home_pose_preset": str(args.home_pose),
        "quota_tight": bool(args.quota_tight),
        "stop_after_quotas": stop_after_quotas,
        "clean100_manifest": bool(args.clean100_manifest),
        "skill_source": str(skill_source),
        "source_parquet_sha256": source_parquet_sha256,
        "device": str(args.device),
        "allow_noncanonical_robot_usd": bool(args.allow_noncanonical_robot_usd),
        "allow_unqualified_task": bool(args.allow_unqualified_task),
        "expected_stage1_receipt_sha256": expected_stage1_receipt_sha256,
        "expected_stage1_run_request_digest": expected_stage1_run_request_digest,
        "expected_bundle_manifest_sha256": args.expected_bundle_manifest_sha256,
    }
    if bool(getattr(args, "vectorized_pose_pack", False)) or bool(getattr(args, "pack_waves_by_length", False)):
        payload["vectorized_pose_pack"] = bool(getattr(args, "vectorized_pose_pack", False))
        payload["pack_waves_by_length"] = bool(getattr(args, "pack_waves_by_length", False))
    enc_qd = int(getattr(args, "encode_queue_depth", 0))
    ff_thr = getattr(args, "ffmpeg_threads", None)
    if enc_qd > 0 or ff_thr is not None:
        payload["encode_queue_depth"] = enc_qd
        payload["ffmpeg_threads"] = int(ff_thr) if ff_thr is not None else None
    if getattr(args,"supported_source_proof_ref",None) is not None:
        payload["supported_source_proof_sha256"]=args.supported_source_proof_ref["sha256"]
    if getattr(args,"supported_sort_relay_reference_cert",None) is not None:
        payload["supported_sort_route"]="supported_table_relay_dynamic_retention_edge_v8"
        payload["supported_sort_reference_sha256"]=sha256_file(args.supported_sort_relay_reference_cert)
    if getattr(args,"capture_simscale_source_boundary",False) or getattr(args,"enable_simscale_grasp_correction",False):
        payload["hard3_grasp_mode"]="capture" if args.capture_simscale_source_boundary else "corrected"
        if getattr(args,"enable_simscale_grasp_correction",False): payload["hard3_grasp_source_sha256"]=args.simscale_source_cert_sha256
    return payload


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    provided = _extract_provided_flags(raw_argv)
    args = build_parser().parse_args(raw_argv)
    if args.mode == "stage2_render_only":
        args.mode = "stage2_only"
    if args.task == "cooperative_stack_bimanual_supported_v0" and args.mode != "stage2_only" and args.mode != "plan_only":
        raise ValueError("this isolated supported-three candidate is Stage2-only; original Stage1 remains frozen")
    if args._stage_worker is not None:
        if args._stage_spec is None or args._stage_result is None:
            raise SystemExit("Internal worker flags --_stage-spec and --_stage-result are required.")
        return _run_stage_worker(args._stage_worker, args._stage_spec, args._stage_result)

    if args.supported_sort_relay_reference_cert is not None:
        from bimanual_so101.data.multicolor_relay_runtime import HARD3_CERT_SHA
        if args.task!="multicolor_cube_sort_v1" or args.mode not in ("stage1_only","plan_only") or str(args.lock_path)!=DEFAULT_GPU_LOCK_PATH or sha256_file(args.supported_sort_relay_reference_cert)!=HARD3_CERT_SHA:
            raise ValueError("supported color relay reference certificate mismatch")
    if args.capture_simscale_source_boundary or args.enable_simscale_grasp_correction:
        from bimanual_so101.factory.hard3_grasp_correction import TASK_EVENTS,load_rigid_event_reference
        if args.task!="cooperative_stack_bimanual_v1" or args.mode not in ("stage1_only","plan_only") or str(args.lock_path)!=DEFAULT_GPU_LOCK_PATH:
            raise ValueError("Hard3 capture/correction requires concurrent hard3 Stage1 and canonical lock")
        if args.capture_simscale_source_boundary and args.enable_simscale_grasp_correction:
            raise ValueError("Hard3 capture and correction mutually exclusive")
        if args.enable_simscale_grasp_correction:
            if args.simscale_source_cert_npz is None or not args.simscale_source_cert_sha256:
                raise ValueError("Actual hard3 source path and SHA required")
            for es in TASK_EVENTS[args.task]:
                load_rigid_event_reference(args.simscale_source_cert_npz,args.simscale_source_cert_sha256,args.task,es)
    elif args.simscale_source_cert_npz is not None or args.simscale_source_cert_sha256 is not None:
        raise ValueError("Hard3 source requires explicit opt-in")
    args.supported_source_proof_ref = None
    if args.task == "cooperative_stack_bimanual_supported_v0" and args.mode == "stage2_only":
        from bimanual_so101.factory.tasks.supported_three.stage2_admission import load_proof
        if args.supported_source_proof is None or args.expected_supported_source_proof_sha256 is None or args.expected_stage1_receipt_sha256 is None or args.stage1_owner_receipt is None:
            raise ValueError("Hard3 Stage2 requires explicit reviewed proof plus exact source receipt SHA and owner path")
        args.supported_source_proof_ref = load_proof(args.supported_source_proof,args.expected_supported_source_proof_sha256)
    elif args.task == "multicolor_cube_sort_v1" and args.mode == "stage2_only":
        if args.supported_source_proof is not None or args.expected_supported_source_proof_sha256 is not None:
            from bimanual_so101.factory.tasks.multicolor_stage2_admission import load_proof
            if args.supported_source_proof is None or args.expected_supported_source_proof_sha256 is None or args.expected_stage1_receipt_sha256 is None or args.expected_stage1_run_request_digest is None or args.stage1_owner_receipt is None or args.num_render_envs != 1 or str(args.lock_path)!=DEFAULT_GPU_LOCK_PATH:
                raise ValueError("Supported color Stage2 with explicit proof requires receipt/request SHA, owner and N1 canonical lock")
            args.supported_source_proof_ref = load_proof(args.supported_source_proof,args.expected_supported_source_proof_sha256)
    elif args.supported_source_proof is not None or args.expected_supported_source_proof_sha256 is not None:
        raise ValueError("Supported source proof only valid for distinct hard3 or same-color Stage2")

    if args.seed_base < 0 or not 1 <= args.count_per_category <= 1000 or args.cpu_workers < 1:
        raise SystemExit("Require nonnegative seed base, 1..1000 count/category, and positive workers")
    if not (0 <= args.encode_queue_depth <= 64):
        raise SystemExit("--encode-queue-depth must be in [0, 64]")
    if args.ffmpeg_threads is not None and args.ffmpeg_threads < 1:
        raise SystemExit("--ffmpeg-threads must be >= 1 when supplied")
    if len(set(args.categories)) != len(args.categories) or any(x not in ("cat1_normal","cat2_pickup_corr","cat3_handover_corr","cat4_dual_corr") for x in args.categories):
        raise SystemExit("Unsupported or duplicate categories")
    source = args.source_parquet or (Path(os.environ["SO101_SEED_PARQUET"]) if os.environ.get("SO101_SEED_PARQUET") else None)
    if source is not None and (not source.is_file() or source.suffix != ".parquet"):
        raise SystemExit("Explicit skill source must be an existing local .parquet file")
    if args.quota_per_category is not None and int(args.quota_per_category) < 1:
        raise SystemExit("--quota-per-category must be >= 1 when supplied.")
    dual_supplied = [
        args.analytical_usd_path is not None,
        args.analytical_manifest_path is not None,
        bool(args.analytical_manifest_sha256),
    ]
    if any(dual_supplied) and not all(dual_supplied):
        raise SystemExit(
            "Provide all three analytical dual-asset args together: "
            "--analytical-usd-path, --analytical-manifest-path, --analytical-manifest-sha256."
        )
    contract = build_contract_for_profile(args.environment_profile)
    robot_usd = resolve_robot_usd_path(args.robot_usd_path, must_exist=False)
    res_hw = _parse_resolution_hw(args.resolution)
    if args.clean100_manifest and args.plan_bundle_dir is not None and args.task != "cube_handover_v1":
        raise SystemExit("--clean100-manifest cannot be combined with --plan-bundle-dir for non-handover tasks.")

    from bimanual_so101.factory.contracts import (
        canonical_so101_embodiment,
        check_seed_pool_conflicts,
        compute_factory_job_identity,
        compute_factory_scene_identity,
        compute_run_request_digest,
        normalize_custom_camera_poses,
    )
    from bimanual_so101.factory.tasks import TASK_REGISTRY

    emb_spec = canonical_so101_embodiment(arm_layout_preset=args.arm_layout, home_pose_preset=args.home_pose)
    emb_digest = emb_spec.spec_digest()
    template_scene_digest = TASK_REGISTRY[args.task].scene_spec.spec_digest()

    # Dry-run seed guard: reject reserved/protected seeds in fresh generation even in plan_only!
    plan_seed_check: dict[str, Any] | None = None
    if args.mode != "stage2_only" and not args.clean100_manifest and args.plan_bundle_dir is None:
        all_plan_seeds = [
            int(args.seed_base) + ci * 1000 + k
            for ci in range(len(args.categories))
            for k in range(int(args.count_per_category))
        ]
        plan_seed_check = check_seed_pool_conflicts(all_plan_seeds, purpose="fresh_generation")
        if not plan_seed_check["ok"]:
            raise SystemExit(
                f"Fresh generation refuses reserved/protected seeds even in plan_only: "
                f"{plan_seed_check['conflicts']}. Use a fresh unused --seed-base "
                "(or --clean100-manifest strictly for clean100 reproduction)."
            )

    raw_cli_cams: dict[str, Any] = {}
    for item in args.custom_camera_pose or ():
        if "=" not in item:
            raise SystemExit(f"Invalid --custom-camera-pose {item!r}; expected cam=<JSON object>")
        ck, cv = item.split("=", 1)
        ck = ck.strip()
        if not ck or ck in raw_cli_cams:
            raise SystemExit(f"Empty or duplicate --custom-camera-pose camera key {ck!r}")
        try:
            parsed_cam = json.loads(cv.strip())
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON for --custom-camera-pose {ck!r}: {exc}") from exc
        if not isinstance(parsed_cam, dict):
            raise SystemExit(f"--custom-camera-pose {ck!r} must decode to a JSON object")
        raw_cli_cams[ck] = parsed_cam
    try:
        cli_custom_cams = normalize_custom_camera_poses(raw_cli_cams)
    except ValueError as exc:
        raise SystemExit(f"Invalid --custom-camera-pose: {exc}") from exc
    eff_custom_cams: dict[str, dict[str, Any]] = dict(cli_custom_cams)

    bundle_preview: dict[str, Any] | None = None
    if args.plan_bundle_dir is not None:
        from bimanual_so101.factory.stage_bridge import load_and_verify_plan_bundles

        if args.execute and args.mode in ("stage1_only", "full") and not args.expected_bundle_manifest_sha256:
            raise SystemExit(
                "Live Stage 1 with --plan-bundle-dir requires --expected-bundle-manifest-sha256 "
                "(pinned planner manifest hash; arbitrarily re-signed bundle bytes are refused)."
            )
        bundle_preview = load_and_verify_plan_bundles(
            args.plan_bundle_dir,
            expected_task_id=args.task,
            expected_embodiment=emb_spec if ("arm_layout" in provided or "home_pose" in provided) else None,
            expected_bundle_manifest_sha256=args.expected_bundle_manifest_sha256,
            seed_purpose="clean100_repro" if args.clean100_manifest else "fresh_generation",
            allow_seed_pools=("clean100_train",) if args.clean100_manifest else None,
        )
        if args.supported_sort_relay_reference_cert is not None:
            from bimanual_so101.data.multicolor_relay_runtime import verify_reviewed_prefix
            if len(bundle_preview["planned_cases"])!=1:
                raise ValueError("supported relay admission requires one reviewed prefix")
            verify_reviewed_prefix(bundle_preview["planned_cases"][0],manifest_sha=bundle_preview["bundle_manifest_sha256"])
        js = dict(bundle_preview["job_spec"])
        # Reconcile JobSpec parameters: inherit unspecified CLI defaults, FAIL CLOSED on explicit mismatches.
        if "arm_layout" in provided and str(args.arm_layout) != str(js["arm_layout_preset"]):
            raise SystemExit(f"JobSpec arm_layout_preset mismatch: --arm-layout {args.arm_layout!r} != bundle {js['arm_layout_preset']!r}")
        args.arm_layout = str(js["arm_layout_preset"])
        if "home_pose" in provided and str(args.home_pose) != str(js["home_pose_preset"]):
            raise SystemExit(f"JobSpec home_pose_preset mismatch: --home-pose {args.home_pose!r} != bundle {js['home_pose_preset']!r}")
        args.home_pose = str(js["home_pose_preset"])
        if "environment_profile" in provided and str(args.environment_profile) != str(js["environment_profile"]):
            raise SystemExit(f"JobSpec environment_profile mismatch: --environment-profile {args.environment_profile!r} != bundle {js['environment_profile']!r}")
        args.environment_profile = str(js["environment_profile"])
        if "num_cert_envs" in provided and int(args.num_cert_envs) != int(js["num_cert_envs"]):
            raise SystemExit(f"JobSpec num_cert_envs mismatch: --num-cert-envs {args.num_cert_envs} != bundle {js['num_cert_envs']}")
        args.num_cert_envs = int(js["num_cert_envs"])
        if "num_render_envs" in provided and int(args.num_render_envs) != int(js["num_render_envs"]):
            raise SystemExit(f"JobSpec num_render_envs mismatch: --num-render-envs {args.num_render_envs} != bundle {js['num_render_envs']}")
        args.num_render_envs = int(js["num_render_envs"])
        js_res = (int(js["resolution_hw"][0]), int(js["resolution_hw"][1]))
        if "resolution" in provided and res_hw != js_res:
            raise SystemExit(f"JobSpec resolution_hw mismatch: --resolution {list(res_hw)} != bundle {list(js_res)}")
        res_hw = js_res
        args.resolution = f"{res_hw[0]}x{res_hw[1]}"
        if str(js.get("renderer_variant", "none")) != "none":
            if "renderer_variant" in provided and str(args.renderer_variant) != str(js["renderer_variant"]):
                raise SystemExit(f"JobSpec renderer_variant mismatch: --renderer-variant {args.renderer_variant!r} != bundle {js['renderer_variant']!r}")
            args.renderer_variant = str(js["renderer_variant"])
        if js.get("overview_camera_preset") is not None:
            if "overview_camera_preset" in provided and args.overview_camera_preset != js["overview_camera_preset"]:
                raise SystemExit(f"JobSpec overview_camera_preset mismatch: {args.overview_camera_preset!r} != bundle {js['overview_camera_preset']!r}")
            args.overview_camera_preset = str(js["overview_camera_preset"])
        js_custom_cams = normalize_custom_camera_poses(js.get("custom_camera_poses"))
        if "custom_camera_pose" in provided and cli_custom_cams != js_custom_cams:
            raise SystemExit(
                f"JobSpec custom_camera_poses mismatch: --custom-camera-pose {cli_custom_cams} != bundle {js_custom_cams}"
            )
        eff_custom_cams = js_custom_cams
        emb_spec = canonical_so101_embodiment(arm_layout_preset=args.arm_layout, home_pose_preset=args.home_pose)
        emb_digest = emb_spec.spec_digest()
        contract = build_contract_for_profile(args.environment_profile)

    stage1_preview: dict[str, Any] | None = None
    gate_prev: dict[str, Any] | None = None
    preview_s1_receipt_sha: str | None = None
    preview_s1_owner_path: Path | None = None
    if args.mode == "stage2_only":
        if args.stage1_receipt is None:
            raise SystemExit("--stage1-receipt is required when --mode stage2_only.")
        s1_rp_prev = args.stage1_receipt.expanduser().resolve()
        if s1_rp_prev.is_file():
            preview_s1_receipt_sha = sha256_file(s1_rp_prev)
        if args.stage1_owner_receipt is not None:
            preview_s1_owner_path = args.stage1_owner_receipt.expanduser().resolve()
        else:
            cand_prov = s1_rp_prev.parent.parent / "stage1_owner_provenance.json"
            cand_own = s1_rp_prev.parent.parent / "owner_receipt.json"
            if cand_prov.is_file():
                preview_s1_owner_path = cand_prov
            elif cand_own.is_file():
                preview_s1_owner_path = cand_own
        preview_s1_owner_sha = (
            sha256_file(preview_s1_owner_path)
            if (preview_s1_owner_path is not None and preview_s1_owner_path.is_file())
            else None
        )
        certified_preview, ledger_preview = load_stage1_cert_receipt(args.stage1_receipt)
        strict_ok = False
        ready_s2 = False
        dual_ok = False
        strict_err: str | None = None
        try:
            from bimanual_so101.factory.profiles import validate_stage1_cert_gate

            gate_prev = validate_stage1_cert_gate(
                args.stage1_receipt,
                expected_task_id=args.task,
                expected_environment_profile=args.environment_profile,
                expected_receipt_sha256=args.expected_stage1_receipt_sha256,
                supported_source_proof=args.supported_source_proof_ref,
                expected_run_request_digest=args.expected_stage1_run_request_digest,
                robot_usd_path=robot_usd if robot_usd.is_file() else None,
                owner_receipt_path=preview_s1_owner_path,
                allow_seed_pools=("clean100_train",) if args.clean100_manifest else None,
                allow_noncanonical_robot_usd=bool(args.allow_noncanonical_robot_usd),
            )
            strict_ok = True
            ready_s2 = bool(gate_prev.get("ready_for_stage2_render"))
            if ready_s2 and all(dual_supplied) and robot_usd.is_file() and preview_s1_owner_path is not None:
                preview_dual = build_asset_contract(
                    robot_usd,
                    args.analytical_usd_path,
                    args.analytical_manifest_path,
                    args.analytical_manifest_sha256,
                )
                check_stage1_dual_evidence(args.stage1_receipt, preview_s1_owner_path, preview_dual, robot_usd)
                dual_ok = True
        except Exception as exc:
            ready_s2 = False
            strict_err = f"{type(exc).__name__}: {exc}"
        s1_prev_prov = gate_prev["provenance"] if gate_prev is not None else {}
        if gate_prev is not None:
            s1_raw_cams = s1_prev_prov.get("custom_camera_poses")
            if s1_raw_cams is None and isinstance(s1_prev_prov.get("job_spec"), dict):
                s1_raw_cams = s1_prev_prov["job_spec"].get("custom_camera_poses")
            s1_cams = normalize_custom_camera_poses(s1_raw_cams)
            if "custom_camera_pose" in provided and cli_custom_cams != s1_cams:
                raise SystemExit(f"Stage 1 custom_camera_poses mismatch: {cli_custom_cams} != Stage 1 {s1_cams}")
            eff_custom_cams = s1_cams
        stage1_preview = {
            "receipt_path": str(s1_rp_prev),
            "stage1_receipt_sha256": preview_s1_receipt_sha,
            "stage1_owner_receipt_path": str(preview_s1_owner_path) if preview_s1_owner_path is not None else None,
            "stage1_owner_receipt_sha256": preview_s1_owner_sha,
            "stage1_run_request_digest": s1_prev_prov.get("run_request_digest"),
            "stage1_job_identity_digest": s1_prev_prov.get("job_identity_digest"),
            "certified_count": len(certified_preview),
            "ledger_count": len(ledger_preview),
            "strict_cert_gate_ok": strict_ok,
            "dual_asset_evidence_verified": dual_ok,
            "ready_for_stage2_render": ready_s2,
            "live_stage2_dispatch_status": "PASS" if (strict_ok and ready_s2) else "HOLD",
            "strict_cert_gate_error": strict_err,
        }

    eff_overrides: dict[str, Any] = (
        dict(bundle_preview.get("applied_overrides") or {})
        if bundle_preview is not None
        else {}
    )
    digest_scene_ov: dict[str, Any] = dict(eff_overrides)
    if args.mode == "stage2_only" and gate_prev is not None and args.task != "cube_handover_v1":
        from bimanual_so101.data.batched_factory import _resolve_stage2_task_scene_overrides

        eff_overrides = _resolve_stage2_task_scene_overrides(args.task, gate_prev["provenance"])
        if "scene_overrides" in gate_prev["provenance"] and isinstance(gate_prev["provenance"]["scene_overrides"], dict):
            digest_scene_ov = dict(gate_prev["provenance"]["scene_overrides"])
        else:
            digest_scene_ov = dict(eff_overrides)

    native_scene_validated: dict[str, Any] | None = None
    missing_sim_exc: ModuleNotFoundError | None = None
    if (
        args.task != "cube_handover_v1"
        or args.overview_camera_preset is not None
        or bool(eff_custom_cams)
        or res_hw != (480, 480)
        or args.arm_layout != "tabletop_parallel_v1"
        or args.home_pose != "folded_home_v1"
    ):
        from bimanual_so101.sim.task_scene_builders import (
            build_task_native_scene_cfg,
            validate_camera_customization,
        )

        # Always validate camera customization on pure CPU first so invalid inputs fail closed.
        validate_camera_customization(
            resolution_hw=res_hw,
            overview_camera_preset=args.overview_camera_preset,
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
                ns_chk = build_task_native_scene_cfg(
                    args.task,
                    physics_backend="ov_physx",
                    renderer_variant=args.renderer_variant,
                    motor_profile_name="ov_physx_fallback",
                    num_envs=max(1, int(args.num_cert_envs)),
                    enable_cameras=True,
                    enable_contacts=True,
                    environment_profile=args.environment_profile,
                    arm_layout_preset=args.arm_layout,
                    home_pose_preset=args.home_pose,
                    resolution_hw=res_hw,
                    overview_camera_preset=args.overview_camera_preset,
                    custom_camera_poses=eff_custom_cams or None,
                    scene_overrides=eff_overrides or None,
                    robot_usd_path=robot_usd if robot_usd.is_file() else None,
                )
        except ModuleNotFoundError as exc:
            miss_root = (getattr(exc, "name", "") or "").split(".", 1)[0]
            if miss_root not in _sim_dep_roots:
                raise
            missing_sim_exc = exc
            native_scene_validated = {
                "validated": False,
                "skipped_missing_sim_deps": True,
                "missing_module": getattr(exc, "name", None),
                "canonical_qualified": False,
                "custom_camera_poses": eff_custom_cams,
            }
        else:
            ov_cam_obj = getattr(ns_chk.scene, "overview", None)
            native_scene_validated = {
                "validated": True,
                "scene_cls": type(ns_chk.scene).__name__,
                "dynamic_prims": list(getattr(ns_chk, "dynamic_prims", ())),
                "static_prims": list(getattr(ns_chk, "static_prims", ())),
                "contact_binding_count": len(getattr(ns_chk, "contact_bindings", ())),
                "canonical_qualified": bool(getattr(ns_chk, "canonical_qualified", False)),
                "custom_camera_poses": eff_custom_cams,
                "overview_pos_m": (
                    [float(v) for v in ov_cam_obj.offset.pos]
                    if (ov_cam_obj is not None and getattr(ov_cam_obj, "offset", None) is not None)
                    else None
                ),
                "overview_focal_length_mm": (
                    float(ov_cam_obj.spawn.focal_length)
                    if (ov_cam_obj is not None and getattr(ov_cam_obj, "spawn", None) is not None)
                    else None
                ),
            }

    if bundle_preview is not None:
        target_summary: dict[str, Any] = {
            "source": "plan_bundle_bridge",
            "bundle_dir": bundle_preview["bundle_dir"],
            "task_id": bundle_preview["task_id"],
            "generator_ids": bundle_preview["generator_ids"],
            "case_count": bundle_preview["case_count"],
            "seeds": bundle_preview["seeds"],
            "bundle_manifest_sha256": bundle_preview["bundle_manifest_sha256"],
        }
    elif args.clean100_manifest:
        m = load_clean100_manifest()
        seeds = [int(e["seed"]) for e in m["episode_provenance"]]
        target_summary = {
            "source": "manifests/clean100_manifest.json",
            "total_episodes": len(seeds),
            "seed_ranges_summary": [min(seeds), max(seeds)],
            "excluded_gap": [940080, 940099],
        }
    elif args.mode == "stage2_only":
        target_summary = {"source": "stage1_receipt", **(stage1_preview or {})}
    else:
        target_summary = {
            "source": "cli_categories",
            "categories": list(args.categories),
            "count_per_category": int(args.count_per_category),
            "seed_base": int(args.seed_base),
            "category_seeds": {cat:[int(args.seed_base)+i*1000+k for k in range(int(args.count_per_category))] for i,cat in enumerate(args.categories)},
        }

    dual_preview_digest: str | None = None
    if all(dual_supplied) and robot_usd.is_file():
        dual_preview_digest = dual_asset_contract_digest(
            build_asset_contract(
                robot_usd,
                args.analytical_usd_path,
                args.analytical_manifest_path,
                args.analytical_manifest_sha256,
            )
        )

    effective_scene_digest = compute_factory_scene_identity(
        task_id=args.task,
        template_scene_digest=template_scene_digest,
        embodiment_digest=emb_digest,
        environment_profile=contract.environment_profile,
        arm_layout_preset=args.arm_layout,
        home_pose_preset=args.home_pose,
        applied_overrides=digest_scene_ov,
        renderer_variant=args.renderer_variant,
        resolution_hw=res_hw,
        overview_camera_preset=args.overview_camera_preset,
        custom_camera_poses=eff_custom_cams,
    )
    id_bundle_sha = (
        bundle_preview["bundle_manifest_sha256"]
        if bundle_preview is not None
        else (gate_prev["provenance"].get("plan_bundle_manifest_sha256") if gate_prev is not None else None)
    )
    id_job_spec_digest = (
        bundle_preview.get("job_spec_digest")
        if bundle_preview is not None
        else (gate_prev["provenance"].get("job_spec_digest") if gate_prev is not None else None)
    )
    job_identity_digest = compute_factory_job_identity(
        task_id=args.task,
        environment_profile=contract.environment_profile,
        template_scene_digest=template_scene_digest,
        effective_scene_digest=effective_scene_digest,
        embodiment_digest=emb_digest,
        arm_layout_preset=args.arm_layout,
        home_pose_preset=args.home_pose,
        dual_asset_contract_digest=dual_preview_digest,
        clean100_manifest=bool(args.clean100_manifest),
        plan_bundle_manifest_sha256=id_bundle_sha,
        job_spec_digest=id_job_spec_digest,
    )
    if stage1_preview is not None:
        s1_jid = stage1_preview.get("stage1_job_identity_digest")
        stage1_preview["job_identity_matches_stage1"] = (s1_jid == job_identity_digest) if s1_jid is not None else None
        if args.mode == "stage2_only" and target_summary.get("source") == "stage1_receipt":
            target_summary["job_identity_matches_stage1"] = stage1_preview["job_identity_matches_stage1"]
    stop_after_quotas: dict[str, int] | None = (
        {str(c): int(args.quota_per_category) for c in args.categories}
        if args.quota_per_category is not None
        else None
    )
    skill_source_lbl = (
        "plan_bundle_bridge"
        if bundle_preview is not None
        else ("explicit_local_parquet" if source else "built_in_synthetic_templates")
    )
    source_parquet_sha = sha256_file(source) if source is not None else None
    run_request_digest = compute_run_request_digest(
        _build_stage_run_request_payload(
            job_identity_digest=job_identity_digest,
            mode=args.mode,
            task_id=args.task,
            environment_profile=contract.environment_profile,
            effective_scene_digest=effective_scene_digest,
            embodiment_digest=emb_digest,
            dual_asset_contract_digest=dual_preview_digest,
            target_summary=target_summary,
            args=args,
            res_hw=res_hw,
            custom_camera_poses=eff_custom_cams,
            skill_source=skill_source_lbl,
            source_parquet_sha256=source_parquet_sha,
            stop_after_quotas=stop_after_quotas,
            expected_stage1_receipt_sha256=(args.expected_stage1_receipt_sha256 or preview_s1_receipt_sha),
            expected_stage1_run_request_digest=(
                args.expected_stage1_run_request_digest
                or (stage1_preview.get("stage1_run_request_digest") if stage1_preview is not None else None)
            ),
        )
    )

    def _infer_profile_id(env_pair: tuple[int, int], resolution_hw: tuple[int, int]) -> str:
        if resolution_hw == (256, 256) and env_pair == (1, 1):
            return "budget_8g_256_candidate"
        if resolution_hw == (720, 720) and env_pair == (16, 8):
            return "rtx5090_32g_high_fidelity_720_candidate"
        if resolution_hw == (1024, 1024) and env_pair == (32, 16):
            return "datacenter_80g_high_fidelity_1024_candidate"
        if resolution_hw == (480, 480):
            matched = {
                (16, 16): "canonical_n16_32g",
                (1, 1): "canonical_n1",
                (4, 2): "midrange_16g_candidate",
                (4, 4): "cloud_l4_24g_candidate",
                (8, 8): "workstation_24g_candidate",
                (2, 1): "entry_12g_candidate",
                (32, 16): "rtx5090_32g_high_throughput_candidate",
                (32, 24): "pro_48g_high_throughput_candidate",
                (64, 32): "datacenter_80g_high_throughput_candidate",
            }.get(env_pair)
            if matched is not None:
                return matched
        return "adaptive_high_end_custom_candidate" if max(env_pair) > 16 else "custom_gpu_candidate"

    env_pair_prev = (int(args.num_cert_envs), int(args.num_render_envs))
    preview_profile_id = (
        str(bundle_preview["job_spec"]["profile_id"])
        if bundle_preview is not None
        else (
            str(gate_prev["provenance"]["profile_id"])
            if (args.mode == "stage2_only" and gate_prev is not None and gate_prev["provenance"].get("profile_id"))
            else _infer_profile_id(env_pair_prev, res_hw)
        )
    )
    plan = {
        "schema_version": "two_stage_factory_plan_v3",
        "mode": args.mode,
        "task_id": args.task,
        "profile_id": preview_profile_id,
        "environment_profile": contract.environment_profile,
        "arm_layout_preset": args.arm_layout,
        "home_pose_preset": args.home_pose,
        "template_scene_digest": template_scene_digest,
        "effective_scene_digest": effective_scene_digest,
        "embodiment_digest": emb_digest,
        "job_identity_digest": job_identity_digest,
        "run_request_digest": run_request_digest,
        "dual_asset_inputs_provided": all(dual_supplied),
        "dual_asset_contract_digest": dual_preview_digest,
        "quota_tight": bool(args.quota_tight),
        "vectorized_pose_pack": bool(args.vectorized_pose_pack),
        "capture_simscale_source_boundary":bool(args.capture_simscale_source_boundary),
        "enable_simscale_grasp_correction":bool(args.enable_simscale_grasp_correction),
        "pack_waves_by_length": bool(args.pack_waves_by_length),
        "encode_queue_depth": int(args.encode_queue_depth),
        "ffmpeg_threads": int(args.ffmpeg_threads) if args.ffmpeg_threads is not None else None,
        "stop_after_quotas": stop_after_quotas,
        "seed_check": plan_seed_check,
        "physics_backend": "ov_physx",
        "renderer_variant": args.renderer_variant,
        "resolution_hw": list(res_hw),
        "overview_camera_preset": args.overview_camera_preset,
        "custom_camera_poses": eff_custom_cams,
        "control_hz": contract.control_hz,
        "physics_hz": contract.physics_hz,
        "wrist_optical_shift_m": contract.camera_rig.wrist_optical_shift_m,
        "causal_36d_prev_cmd_fix": True,
        "remote_workers_supported": False,
        "owner_flock_and_pgid_cleanup": True,
        "lock_path": str(args.lock_path),
        "workspace_mode": args.workspace_mode,
        "cpu_workers": int(args.cpu_workers),
        "skill_source": skill_source_lbl,
        "source_parquet_sha256": source_parquet_sha,
        "native_scene_validated": native_scene_validated,
        "num_cert_envs": int(args.num_cert_envs),
        "num_render_envs": int(args.num_render_envs),
        "render_warmup_frames": int(args.render_warmup_frames),
        "max_total_vram_mib": float(args.max_total_vram_mib),
        "wall_s": float(args.wall_s),
        "robot_usd_resolved": str(robot_usd) if robot_usd.is_file() else None,
        "robot_usd_present": robot_usd.is_file(),
        "out_dir": str(args.out_dir),
        "target": target_summary,
    }

    if args.mode == "plan_only" or not args.execute:
        print(json.dumps(plan, indent=2))
        return 0

    if args.task == "cube_handover_v1" and args.plan_bundle_dir is not None and args.mode in ("stage1_only", "full"):
        raise SystemExit(
            "Live Stage 1 with --plan-bundle-dir is supported for non-handover rigid tasks only; "
            "cube_handover_v1 uses the canonical ScheduleGen path directly without --plan-bundle-dir."
        )
    if args.task != "cube_handover_v1" and not args.allow_unqualified_task:
        raise SystemExit(
            f"Refusing live GPU execution for GPU-unqualified task {args.task!r} without --allow-unqualified-task."
        )
    from bimanual_so101.factory.profiles import load_hardware_profiles

    _profs_live = load_hardware_profiles()
    if preview_profile_id in _profs_live:
        _lp = _profs_live[preview_profile_id]
        live_unq_profile = _lp.max_custom_envs is not None or _lp.qualification.status == "unqualified"
    else:
        live_unq_profile = True
    if (
        eff_custom_cams
        or args.overview_camera_preset is not None
        or res_hw != (480, 480)
        or args.renderer_variant != "ovrtx_pathtraced"
        or live_unq_profile
        or (args.mode == "stage2_only" and preview_profile_id == "canonical_n16_32g" and int(args.num_render_envs) != 16)
    ) and not args.allow_unqualified_task:
        raise SystemExit(
            f"Refusing live GPU execution for profile={preview_profile_id!r}, resolution={list(res_hw)}, "
            f"renderer={args.renderer_variant!r}, or custom camera poses/presets "
            "without --allow-unqualified-task (native live qualification HOLD)."
        )
    if (
        args.task == "cube_handover_v1"
        and (eff_custom_cams or args.overview_camera_preset is not None)
        and args.mode in ("stage2_only", "full")
    ):
        raise SystemExit(
            "Custom camera poses/presets on cube_handover_v1 live Stage 2 are not supported by canonical "
            "run_stage2_batched_render_and_export (HOLD)."
        )
    if args.task != "cube_handover_v1" and args.mode in ("stage1_only", "full") and bundle_preview is None and args.task not in ("cooperative_stack_bimanual_v1", "multicolor_cube_sort_v1"):
        raise SystemExit(
            f"Live Stage 1 for non-handover task {args.task!r} requires --plan-bundle-dir from so101_factory.py plan."
        )
    if missing_sim_exc is not None:
        raise SystemExit(
            f"Live GPU execution requires simulator dependency {missing_sim_exc.name!r}: {missing_sim_exc}"
        )

    enforce_live_gpu_guards(
        execute=True,
        explicit_go=bool(args.explicit_go),
        device=args.device,
        lock_path=args.lock_path,
        require_offline=True,
    )
    resolved_usd = resolve_robot_usd_path(args.robot_usd_path, must_exist=True)
    dual_assets = build_asset_contract(
        resolved_usd,
        args.analytical_usd_path,
        args.analytical_manifest_path,
        args.analytical_manifest_sha256,
    )
    dual_digest = dual_asset_contract_digest(dual_assets)
    job_identity_digest = compute_factory_job_identity(
        task_id=args.task,
        environment_profile=contract.environment_profile,
        template_scene_digest=template_scene_digest,
        effective_scene_digest=effective_scene_digest,
        embodiment_digest=emb_digest,
        arm_layout_preset=args.arm_layout,
        home_pose_preset=args.home_pose,
        dual_asset_contract_digest=dual_digest,
        clean100_manifest=bool(args.clean100_manifest),
        plan_bundle_manifest_sha256=id_bundle_sha,
        job_spec_digest=id_job_spec_digest,
    )
    run_request_digest = compute_run_request_digest(
        _build_stage_run_request_payload(
            job_identity_digest=job_identity_digest,
            mode=args.mode,
            task_id=args.task,
            environment_profile=contract.environment_profile,
            effective_scene_digest=effective_scene_digest,
            embodiment_digest=emb_digest,
            dual_asset_contract_digest=dual_digest,
            target_summary=target_summary,
            args=args,
            res_hw=res_hw,
            custom_camera_poses=eff_custom_cams,
            skill_source=skill_source_lbl,
            source_parquet_sha256=source_parquet_sha,
            stop_after_quotas=stop_after_quotas,
            expected_stage1_receipt_sha256=(args.expected_stage1_receipt_sha256 or preview_s1_receipt_sha),
            expected_stage1_run_request_digest=(
                args.expected_stage1_run_request_digest
                or (stage1_preview.get("stage1_run_request_digest") if stage1_preview is not None else None)
            ),
        )
    )
    out_dir = Path(args.out_dir).expanduser().resolve()
    owner_receipt_path = out_dir / "owner_receipt.json"
    if owner_receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing owner receipt: {owner_receipt_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    owner_receipt: dict[str, Any] = {
        "schema_version": "two_stage_factory_owner_v1",
        "status": "hold",
        "mode": args.mode,
        "robot_usd_path": str(resolved_usd),
        "robot_usd_sha256": sha256_file(resolved_usd),
        "dual_asset_contract": dual_assets,
        "dual_asset_contract_digest": dual_digest,
        "effective_scene_digest": effective_scene_digest,
        "embodiment_digest": emb_digest,
        "job_identity_digest": job_identity_digest,
        "run_request_digest": run_request_digest,
        "quota_tight": bool(args.quota_tight),
        "stop_after_quotas": stop_after_quotas,
        "lock_path": str(args.lock_path),
        "stages": {},
        "artifacts": {},
    }

    try:
        stage1_receipt_path: Path | None = (
            args.stage1_receipt.expanduser().resolve() if args.stage1_receipt is not None else None
        )
        stage1_owner_receipt_path: Path | None = (
            args.stage1_owner_receipt.expanduser().resolve() if args.stage1_owner_receipt is not None else None
        )
        inferred_profile_id: str | None = None
        if args.mode in ("stage1_only", "full"):
            if bundle_preview is not None:
                planned_cases_for_s1 = list(bundle_preview["planned_cases"])
                s1_source = "plan_bundle_bridge"
                plan_bundle_manifest_sha = str(bundle_preview["bundle_manifest_sha256"])
            elif args.task in ("cooperative_stack_bimanual_v1", "multicolor_cube_sort_v1"):
                from bimanual_so101.factory.contracts import build_factory_job_spec, check_seed_pool_conflicts
                from bimanual_so101.factory.generators import plan_task_episodes
                from bimanual_so101.factory.stage_bridge import load_and_verify_plan_bundles
                from bimanual_so101.factory.tasks import get_task_spec

                base = int(args.seed_base)
                s_list = [base + k for k in range(int(args.count_per_category))]
                seed_chk = check_seed_pool_conflicts(s_list, purpose="fresh_generation")
                if not seed_chk["ok"]:
                    raise ValueError(
                        f"Live Stage 1 fresh generation refuses reserved/protected seeds: {seed_chk['conflicts']}. "
                        "Use a fresh unused --seed-base."
                    )
                scene_ov = (
                    {
                        "color_to_bin": {"RedCube": "BinCenter", "BlueCube": "BinRight", "GreenCube": "BinLeft"},
                        "relay_direction": "R->L",
                    }
                    if args.task == "multicolor_cube_sort_v1"
                    else {}
                )
                task_spec = get_task_spec(args.task)
                auto_bundle_dir = out_dir / "stage0_plans"
                env_pair_s0 = (int(args.num_cert_envs), int(args.num_render_envs))
                auto_job_spec = build_factory_job_spec(
                    task_id=task_spec.task_id,
                    generator_id=task_spec.default_generator_id,
                    category="randomized",
                    seeds=s_list,
                    profile_id=_infer_profile_id(env_pair_s0, res_hw),
                    environment_profile=args.environment_profile,
                    physics_backend="ov_physx",
                    renderer_variant=args.renderer_variant,
                    resolution_hw=res_hw,
                    arm_layout_preset=args.arm_layout,
                    home_pose_preset=args.home_pose,
                    overview_camera_preset=args.overview_camera_preset,
                    custom_camera_poses=eff_custom_cams or None,
                    num_cert_envs=int(args.num_cert_envs),
                    num_render_envs=int(args.num_render_envs),
                    cpu_workers=int(args.cpu_workers),
                    quota_tight=bool(args.quota_tight),
                    template_scene_digest=template_scene_digest,
                    embodiment_digest=emb_digest,
                    scene_overrides=scene_ov or None,
                )
                plan_task_episodes(
                    task_spec,
                    emb_spec,
                    s_list,
                    category="randomized",
                    scene_overrides=scene_ov,
                    out_dir=auto_bundle_dir,
                    cpu_workers=int(args.cpu_workers),
                    job_spec=auto_job_spec,
                )
                bundle_preview = load_and_verify_plan_bundles(
                    auto_bundle_dir,
                    expected_task_id=args.task,
                    expected_embodiment=emb_spec,
                    expected_num_cert_envs=int(args.num_cert_envs),
                    expected_environment_profile=args.environment_profile,
                    seed_purpose="fresh_generation",
                )
                planned_cases_for_s1 = list(bundle_preview["planned_cases"])
                s1_source = "plan_bundle_bridge"
                skill_source_lbl = "plan_bundle_bridge"
                plan_bundle_manifest_sha = str(bundle_preview["bundle_manifest_sha256"])
                auto_eff_ov = dict(bundle_preview.get("applied_overrides") or {})
                effective_scene_digest = compute_factory_scene_identity(
                    task_id=args.task,
                    template_scene_digest=template_scene_digest,
                    embodiment_digest=emb_digest,
                    environment_profile=contract.environment_profile,
                    arm_layout_preset=args.arm_layout,
                    home_pose_preset=args.home_pose,
                    applied_overrides=auto_eff_ov,
                    renderer_variant=args.renderer_variant,
                    resolution_hw=res_hw,
                    overview_camera_preset=args.overview_camera_preset,
                    custom_camera_poses=eff_custom_cams,
                )
                job_identity_digest = compute_factory_job_identity(
                    task_id=args.task,
                    environment_profile=contract.environment_profile,
                    template_scene_digest=template_scene_digest,
                    effective_scene_digest=effective_scene_digest,
                    embodiment_digest=emb_digest,
                    arm_layout_preset=args.arm_layout,
                    home_pose_preset=args.home_pose,
                    dual_asset_contract_digest=dual_digest,
                    clean100_manifest=bool(args.clean100_manifest),
                    plan_bundle_manifest_sha256=plan_bundle_manifest_sha,
                    job_spec_digest=bundle_preview.get("job_spec_digest"),
                )
                target_summary = {
                    "source": "plan_bundle_bridge",
                    "bundle_dir": bundle_preview["bundle_dir"],
                    "task_id": bundle_preview["task_id"],
                    "generator_ids": bundle_preview["generator_ids"],
                    "case_count": bundle_preview["case_count"],
                    "seeds": bundle_preview["seeds"],
                    "bundle_manifest_sha256": plan_bundle_manifest_sha,
                }
                run_request_digest = compute_run_request_digest(
                    _build_stage_run_request_payload(
                        job_identity_digest=job_identity_digest,
                        mode=args.mode,
                        task_id=args.task,
                        environment_profile=contract.environment_profile,
                        effective_scene_digest=effective_scene_digest,
                        embodiment_digest=emb_digest,
                        dual_asset_contract_digest=dual_digest,
                        target_summary=target_summary,
                        args=args,
                        res_hw=res_hw,
                        custom_camera_poses=eff_custom_cams,
                        skill_source=skill_source_lbl,
                        source_parquet_sha256=source_parquet_sha,
                        stop_after_quotas=stop_after_quotas,
                        expected_stage1_receipt_sha256=(args.expected_stage1_receipt_sha256 or preview_s1_receipt_sha),
                        expected_stage1_run_request_digest=(
                            args.expected_stage1_run_request_digest
                            or (stage1_preview.get("stage1_run_request_digest") if stage1_preview is not None else None)
                        ),
                    )
                )
                owner_receipt["effective_scene_digest"] = effective_scene_digest
                owner_receipt["job_identity_digest"] = job_identity_digest
                owner_receipt["run_request_digest"] = run_request_digest
            else:
                from bimanual_so101.data.batched_factory import plan_schedulegen_cases_parallel

                if args.clean100_manifest:
                    m = load_clean100_manifest()
                    category_seeds = {"cat1_normal": [int(e["seed"]) for e in m["episode_provenance"]]}
                else:
                    from bimanual_so101.factory.contracts import check_seed_pool_conflicts

                    category_seeds = {}
                    base = int(args.seed_base)
                    all_live_seeds: list[int] = []
                    for ci, cat in enumerate(args.categories):
                        s_list = [base + ci * 1000 + k for k in range(int(args.count_per_category))]
                        category_seeds[cat] = s_list
                        all_live_seeds.extend(s_list)
                    seed_chk = check_seed_pool_conflicts(all_live_seeds, purpose="fresh_generation")
                    if not seed_chk["ok"]:
                        raise ValueError(
                            f"Live Stage 1 fresh generation refuses reserved/protected seeds: {seed_chk['conflicts']}. "
                            "Use a fresh unused --seed-base (or --clean100-manifest strictly for clean100 reproduction)."
                        )

                planned = plan_schedulegen_cases_parallel(
                    category_seeds,
                    workspace_mode=args.workspace_mode,
                    max_workers=int(args.cpu_workers),
                    save_dir=out_dir / "stage0_plans",
                    source_parquet=source,
                )
                planned_cases_for_s1 = planned["planned_cases"]
                s1_source = "explicit_local_parquet" if source is not None else "built_in_synthetic_templates"
                plan_bundle_manifest_sha = None
            cert_dir = out_dir / "stage1_cert"
            env_pair = (int(args.num_cert_envs), int(args.num_render_envs))
            inferred_profile_id = (
                str(bundle_preview["job_spec"]["profile_id"])
                if bundle_preview is not None
                else _infer_profile_id(env_pair, res_hw)
            )
            s1_spec_path = out_dir / "stage1_worker_spec.json"
            s1_result_path = out_dir / "stage1_worker_result.json"
            s1_owner, s1_res = _dispatch_stage_owned(
                stage="stage1",
                spec={
                    "task_id": args.task,
                    "planned_cases": planned_cases_for_s1,
                    "cert_dir": str(cert_dir),
                    "num_envs": int(args.num_cert_envs),
                    "environment_profile": args.environment_profile,
                    "device": args.device,
                    "max_total_vram_mib": float(args.max_total_vram_mib),
                    "robot_usd_path": str(resolved_usd),
                    "dual_asset_contract": dual_assets,
                    "dual_asset_contract_digest": dual_digest,
                    "effective_scene_digest": effective_scene_digest,
                    "job_identity_digest": job_identity_digest,
                    "run_request_digest": run_request_digest,
                    "quota_tight": bool(args.quota_tight),
                    "stop_after_quotas": stop_after_quotas,
                    "profile_id": inferred_profile_id,
                    "source": s1_source,
                    "plan_bundle_manifest_sha256": plan_bundle_manifest_sha,
                    "plan_bundle_dir": str(bundle_preview.get("bundle_dir") or args.plan_bundle_dir.expanduser().resolve()) if (bundle_preview is not None and (bundle_preview.get("bundle_dir") or args.plan_bundle_dir is not None)) else None,
                    "job_spec": bundle_preview.get("job_spec") if bundle_preview is not None else None,
                    "job_spec_digest": bundle_preview.get("job_spec_digest") if bundle_preview is not None else None,
                    "arm_layout_preset": args.arm_layout,
                    "home_pose_preset": args.home_pose,
                    "owner_id": "two_stage_factory_owner_v1",
                    "capture_simscale_source_boundary":bool(args.capture_simscale_source_boundary),
                    "enable_simscale_grasp_correction":bool(args.enable_simscale_grasp_correction),
                    "simscale_source_cert_npz":str(args.simscale_source_cert_npz.expanduser().resolve()) if args.simscale_source_cert_npz else None,
                    "simscale_source_cert_sha256":args.simscale_source_cert_sha256,
                    "supported_sort_reference_cert": str(args.supported_sort_relay_reference_cert.resolve()) if args.supported_sort_relay_reference_cert is not None else None,
                },
                spec_path=s1_spec_path,
                result_path=s1_result_path,
                log_path=out_dir / "stage1_worker.log",
                robot_usd=resolved_usd,
                args=args,
            )
            owner_receipt["stages"]["stage1"] = s1_owner
            if s1_owner["status"] != "pass":
                _save_json_exclusive(owner_receipt_path, owner_receipt)
                return 4
            if s1_res.get("provenance", {}).get("dual_asset_contract") != verify_asset_contract(dual_assets, resolved_usd):
                raise RuntimeError("Stage1 worker dual asset proof missing/mismatch")
            stage1_receipt_path = cert_dir / "stage1_cert_receipt.json"
            s1_npz_hashes = {
                f"{r['category']}:seed{r['seed']}": str(r["cert_npz_sha256"])
                for r in s1_res.get("certified_records", [])
                if isinstance(r, dict) and r.get("cert_npz_sha256")
            }
            s1_artifacts = {
                "stage1_receipt_path": str(stage1_receipt_path),
                "stage1_receipt_sha256": sha256_file(stage1_receipt_path),
                "stage1_worker_spec_path": str(s1_spec_path),
                "stage1_worker_spec_sha256": sha256_file(s1_spec_path),
                "stage1_worker_result_path": str(s1_result_path),
                "stage1_worker_result_sha256": sha256_file(s1_result_path),
                "certified_npz_sha256s": s1_npz_hashes,
            }
            if args.task == "cooperative_stack_native_v0":
                s1_artifacts["cooperative_replan_meta"] = {
                    f"{r['category']}:seed{r['seed']}": {
                        "replan_boundary_tick": int(r["replan_boundary_tick"]),
                        "phase2_ticks": int(r["phase2_ticks"]),
                        "phase2_motion_sha256": str(r["phase2_motion_sha256"]),
                    }
                    for r in s1_res.get("certified_records", [])
                    if isinstance(r, dict)
                    and "replan_boundary_tick" in r
                    and "phase2_ticks" in r
                    and "phase2_motion_sha256" in r
                }
            owner_receipt["artifacts"].update(s1_artifacts)
            if args.mode == "stage1_only":
                owner_receipt["status"] = "pass"
                _save_json_exclusive(owner_receipt_path, owner_receipt)
                print(json.dumps(owner_receipt, indent=2))
                return 0
            stage1_owner_receipt_path = out_dir / "stage1_owner_provenance.json"
            _save_json_exclusive(
                stage1_owner_receipt_path,
                {
                    "schema_version": "stage1_owner_provenance_v1",
                    "status": "pass",
                    "robot_usd_path": str(resolved_usd),
                    "robot_usd_sha256": owner_receipt["robot_usd_sha256"],
                    "dual_asset_contract": dual_assets,
                    "dual_asset_contract_digest": dual_digest,
                    "effective_scene_digest": effective_scene_digest,
                    "job_identity_digest": job_identity_digest,
                    "run_request_digest": run_request_digest,
                    "stages": {"stage1": s1_owner},
                    "artifacts": s1_artifacts,
                },
            )

        assert stage1_receipt_path is not None
        if stage1_owner_receipt_path is None:
            cand_prov = stage1_receipt_path.parent.parent / "stage1_owner_provenance.json"
            cand_own = stage1_receipt_path.parent.parent / "owner_receipt.json"
            if cand_prov.is_file():
                stage1_owner_receipt_path = cand_prov
            elif cand_own.is_file():
                stage1_owner_receipt_path = cand_own
            else:
                raise ValueError(
                    "Live Stage 2 dispatch requires --stage1-owner-receipt (no stage1_owner_provenance.json or owner_receipt.json found)"
                )

        from bimanual_so101.factory.contracts import canonical_so101_embodiment
        from bimanual_so101.factory.profiles import CANONICAL_CALIBRATION_ID, validate_stage1_cert_gate
        from bimanual_so101.factory.tasks import TASK_REGISTRY

        allow_pools = ["clean100_train"] if args.clean100_manifest else None
        actual_s1_sha = sha256_file(stage1_receipt_path)
        if args.expected_stage1_receipt_sha256 is not None and actual_s1_sha != args.expected_stage1_receipt_sha256:
            raise ValueError(
                f"Stage 1 receipt SHA-256 mismatch: actual={actual_s1_sha} != expected={args.expected_stage1_receipt_sha256}"
            )
        check_stage1_dual_evidence(stage1_receipt_path, stage1_owner_receipt_path, dual_assets, resolved_usd)
        gate_s2 = validate_stage1_cert_gate(
            stage1_receipt_path,
            expected_task_id=args.task,
            expected_scene_digest=TASK_REGISTRY[args.task].scene_spec.spec_digest(),
            expected_embodiment_digest=canonical_so101_embodiment(arm_layout_preset=args.arm_layout, home_pose_preset=args.home_pose).spec_digest(),
            expected_calibration_id=CANONICAL_CALIBRATION_ID,
            expected_motor_profile="ov_physx_fallback",
            expected_profile_id=inferred_profile_id,
            expected_environment_profile=args.environment_profile,
            expected_receipt_sha256=actual_s1_sha,
            supported_source_proof=args.supported_source_proof_ref,
            expected_run_request_digest=args.expected_stage1_run_request_digest,
            robot_usd_path=resolved_usd,
            owner_receipt_path=stage1_owner_receipt_path,
            allow_seed_pools=allow_pools,
            require_robot_usd_sha=True,
            require_owner_provenance=True,
            allow_noncanonical_robot_usd=bool(args.allow_noncanonical_robot_usd),
        )
        if gate_s2.get("ready_for_stage2_render") is not True:
            raise ValueError(
                f"Stage 1 gate refused live Stage 2 dispatch (gate_status={gate_s2.get('gate_status')!r})"
            )
        s2_prov = gate_s2["provenance"]
        s2_digest_ov: dict[str, Any] = (
            dict(s2_prov["scene_overrides"])
            if "scene_overrides" in s2_prov and isinstance(s2_prov["scene_overrides"], dict)
            else {}
        )
        s2_effective_scene_digest = compute_factory_scene_identity(
            task_id=args.task,
            template_scene_digest=template_scene_digest,
            embodiment_digest=emb_digest,
            environment_profile=contract.environment_profile,
            arm_layout_preset=args.arm_layout,
            home_pose_preset=args.home_pose,
            applied_overrides=s2_digest_ov,
            renderer_variant=args.renderer_variant,
            resolution_hw=res_hw,
            overview_camera_preset=args.overview_camera_preset,
            custom_camera_poses=eff_custom_cams,
        )
        if s2_prov.get("effective_scene_digest") is not None and s2_prov.get("effective_scene_digest") != s2_effective_scene_digest:
            raise ValueError(
                f"Stage 1 provenance effective_scene_digest mismatch against Stage 2: "
                f"{s2_prov.get('effective_scene_digest')!r} != {s2_effective_scene_digest}"
            )
        s2_job_identity_digest = compute_factory_job_identity(
            task_id=args.task,
            environment_profile=contract.environment_profile,
            template_scene_digest=template_scene_digest,
            effective_scene_digest=s2_effective_scene_digest,
            embodiment_digest=emb_digest,
            arm_layout_preset=args.arm_layout,
            home_pose_preset=args.home_pose,
            dual_asset_contract_digest=dual_digest,
            clean100_manifest=bool(args.clean100_manifest),
            plan_bundle_manifest_sha256=s2_prov.get("plan_bundle_manifest_sha256"),
            job_spec_digest=s2_prov.get("job_spec_digest"),
        )
        s1_recorded_jid = s2_prov.get("job_identity_digest")
        if s1_recorded_jid is not None and s1_recorded_jid != s2_job_identity_digest:
            raise ValueError(
                f"Stage 1 provenance job_identity_digest mismatch against Stage 2: "
                f"{s1_recorded_jid!r} != {s2_job_identity_digest}"
            )
        orig_s1_rr = s2_prov.get("run_request_digest")
        stage2_run_request_digest = compute_run_request_digest(
            _build_stage_run_request_payload(
                job_identity_digest=s2_job_identity_digest,
                mode=args.mode,
                task_id=args.task,
                environment_profile=contract.environment_profile,
                effective_scene_digest=s2_effective_scene_digest,
                embodiment_digest=emb_digest,
                dual_asset_contract_digest=dual_digest,
                target_summary={
                    "source": "stage1_receipt",
                    "receipt_path": str(stage1_receipt_path),
                    "stage1_receipt_sha256": actual_s1_sha,
                    "stage1_run_request_digest": orig_s1_rr,
                    "stage1_job_identity_digest": s1_recorded_jid,
                },
                args=args,
                res_hw=res_hw,
                custom_camera_poses=eff_custom_cams,
                skill_source=skill_source_lbl,
                source_parquet_sha256=source_parquet_sha,
                stop_after_quotas=stop_after_quotas,
                expected_stage1_receipt_sha256=actual_s1_sha,
                expected_stage1_run_request_digest=orig_s1_rr,
            )
        )
        owner_receipt["job_identity_digest"] = s2_job_identity_digest
        owner_receipt["stage1_receipt_sha256"] = actual_s1_sha
        if args.supported_source_proof_ref is not None:
            owner_receipt["supported_source_proof_sha256"] = args.supported_source_proof_ref["sha256"]
        owner_receipt["stage1_run_request_digest"] = orig_s1_rr
        owner_receipt["stage2_run_request_digest"] = stage2_run_request_digest
        owner_receipt["run_request_digest"] = stage2_run_request_digest

        s2_spec_path = out_dir / "stage2_worker_spec.json"
        s2_result_path = out_dir / "stage2_worker_result.json"
        s2_owner, _s2_res = _dispatch_stage_owned(
            stage="stage2",
            spec={
                "task_id": args.task,
                "stage1_receipt": str(stage1_receipt_path),
                "stage1_receipt_sha256": actual_s1_sha,
                "supported_source_proof": args.supported_source_proof_ref,
                "owner_receipt_path": str(stage1_owner_receipt_path),
                "expected_profile_id": inferred_profile_id,
                "allow_noncanonical_robot_usd": bool(args.allow_noncanonical_robot_usd),
                "out_dir": str(out_dir / "dataset"),
                "num_envs": int(args.num_render_envs),
                "render_warmup_frames": int(args.render_warmup_frames),
                "environment_profile": args.environment_profile,
                "renderer_variant": args.renderer_variant,
                "resolution_hw": list(res_hw),
                "arm_layout_preset": args.arm_layout,
                "home_pose_preset": args.home_pose,
                "overview_camera_preset": args.overview_camera_preset,
                "custom_camera_poses": eff_custom_cams,
                "device": args.device,
                "max_total_vram_mib": float(args.max_total_vram_mib),
                "robot_usd_path": str(resolved_usd),
                "dual_asset_contract": dual_assets,
                "dual_asset_contract_digest": dual_digest,
                "effective_scene_digest": s2_effective_scene_digest,
                "job_identity_digest": s2_job_identity_digest,
                "expected_job_identity_digest": (s2_job_identity_digest if s1_recorded_jid is not None else None),
                "expected_stage1_run_request_digest": orig_s1_rr,
                "stage2_run_request_digest": stage2_run_request_digest,
                "run_request_digest": stage2_run_request_digest,
                "job_spec_digest": s2_prov.get("job_spec_digest"),
                "scene_overrides": s2_prov.get("scene_overrides"),
                "allow_seed_pools": allow_pools,
                "vectorized_pose_pack": bool(args.vectorized_pose_pack),
                "pack_waves_by_length": bool(args.pack_waves_by_length),
                "encode_queue_depth": int(args.encode_queue_depth),
                "ffmpeg_threads": int(args.ffmpeg_threads) if args.ffmpeg_threads is not None else None,
            },
            spec_path=s2_spec_path,
            result_path=s2_result_path,
            log_path=out_dir / "stage2_worker.log",
            robot_usd=resolved_usd,
            args=args,
        )
        owner_receipt["stages"]["stage2"] = s2_owner
        if s2_owner["status"] == "pass":
            if _s2_res.get("dual_asset_contract") != verify_asset_contract(dual_assets, resolved_usd):
                raise RuntimeError("Stage2 worker dual asset proof missing/mismatch")
            s2_manifest_p = out_dir / "dataset" / "dataset_manifest.json"
            s2_sha_p = out_dir / "dataset" / "sha256_manifest.json"
            owner_receipt["artifacts"].update(
                {
                    "stage2_worker_spec_path": str(s2_spec_path),
                    "stage2_worker_spec_sha256": sha256_file(s2_spec_path),
                    "stage2_worker_result_path": str(s2_result_path),
                    "stage2_worker_result_sha256": sha256_file(s2_result_path),
                    "stage2_receipt_path": str(s2_manifest_p) if s2_manifest_p.is_file() else None,
                    "stage2_receipt_sha256": sha256_file(s2_manifest_p) if s2_manifest_p.is_file() else None,
                    "dataset_sha256_manifest_sha256": sha256_file(s2_sha_p) if s2_sha_p.is_file() else None,
                }
            )
        owner_receipt["status"] = "pass" if s2_owner["status"] == "pass" else "hold"
        if s2_owner["status"] != "pass" and stage1_receipt_path is not None and stage1_owner_receipt_path is not None:
            owner_receipt["stage1_preserved"] = True
            owner_receipt["stage1_receipt_path"] = str(stage1_receipt_path)
            owner_receipt["stage1_owner_provenance_path"] = str(stage1_owner_receipt_path)
            owner_receipt["stage2_retry_hint"] = (
                f"python scripts/factory.py generate --task <task> --resume-stage2 {stage1_receipt_path.parent.parent} --out <fresh_stage2_out> --check"
            )
        _save_json_exclusive(owner_receipt_path, owner_receipt)
        print(json.dumps(owner_receipt, indent=2))
        return 0 if owner_receipt["status"] == "pass" else 4
    except Exception as exc:
        owner_receipt["error"] = f"{type(exc).__name__}: {exc}"
        if not owner_receipt_path.exists():
            _save_json_exclusive(owner_receipt_path, owner_receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
