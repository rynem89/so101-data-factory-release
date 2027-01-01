#!/usr/bin/env python3
"""Guarded native LeRobot v0.7.1 ACT milestone owner & worker CLI (clean100, H30/H8, 51.57M).

Ports the verified native ACT milestone workflow:
  - Full 306-file clean100 dataset SHA-256 verification + cached ResNet18 SHA-256 check
  - Exact deterministic multi-epoch permutation over 79,627 complete H30 windows
  - Atomic no-overwrite checkpoint saving model + preprocessor + postprocessor + optimizer
    + full Python/NumPy/PyTorch/CUDA RNG + cursor + strict bitwise reload equality
  - External owner ``fcntl.flock`` lock, idle VRAM/RAM admission, continuous VRAM/RAM/wall
    caps, dedicated-session PGID reaping, and exclusive ``owner_receipt.json``

Default ``--dry-run`` (or omitted ``--execute``) is strictly CPU-only (zero GPU, zero downloads).

Why ``adaptive_1792k`` uses ``bf16_fp32loss``:
  - Pure BF16 caused negative KL loss cancellation and collapsed legacy ACT to 0/40.
  - Computing KL (weight 10.0) and L1 strictly in FP32 with draw-indexed WSD LR scaling
    (B24×4=96, torchcodec, EMA decay=0.9985) restored reliable learning (20/40 RW, 18/40 strict).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import CLEAN100_SHA256_MANIFEST_JSON_PATH
from bimanual_so101.policies.act_adaptive import (
    ACT_ADAPTIVE_TARGET_DRAWS_DEFAULT,
    ACT_ADAPTIVE_VALID_EFF_BATCHES,
    ACT_ADAPTIVE_VALID_KERNEL_MODES,
    ACT_ADAPTIVE_VALID_LR_SCALE_MODES,
    ACT_ADAPTIVE_VALID_PHYS_BATCHES,
    ACT_ADAPTIVE_VALID_PRECISIONS,
    ACT_ADAPTIVE_VALID_VIDEO_BACKENDS,
    DrawWSDScheduler,
    compute_adaptive_hyperparams,
    plan_training_steps,
    resolve_milestone_plan,
    run_act_adaptive_worker,
    verify_act_adaptive_checkpoint,
    verify_act_adaptive_resume_state_cpu,
)
from bimanual_so101.policies.act_milestone import (
    ACT_EXPECTED_ADAM_PARAM_STATES,
    ACT_MILESTONE_STAGES,
    ACT_SELECTION_MILESTONES,
    CLEAN100_FILE_COUNT,
    CLEAN100_H30_WINDOW_COUNT,
    CLEAN100_SHA256_MANIFEST_SHA256,
    RESNET18_SHA256,
    run_act_milestone_worker,
    save_json_exclusive,
    sha256_file,
    verify_act_checkpoint,
    verify_act_checkpoint_resume_state_cpu,
    verify_native_resnet18_backbone_cache,
)
from bimanual_so101.policies.act_recipe import (
    ACTION_FEATURE_KEY,
    FORBIDDEN_LEAK_FEATURES,
    IMAGE_FEATURE_KEYS,
    STATE_FEATURE_KEY,
    ACTAdaptive1792kRecipe,
    ACTClean100Recipe,
    compute_adaptive_step_count,
    compute_draw_indexed_wsd_lr,
)
from bimanual_so101.policies.policy_inputs import validate_policy_input_allowlist
from bimanual_so101.sim.gpu_guard import (
    DEFAULT_GPU_LOCK_PATH,
    DEFAULT_HARD_MIN_RAM_GIB,
    DEFAULT_MAX_IDLE_VRAM_MIB,
    DEFAULT_MAX_TOTAL_VRAM_MIB,
    DEFAULT_MIN_ADMISSION_RAM_GIB,
    enforce_live_gpu_guards,
    run_owned_gpu_subprocess,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets/clean100/lerobot_v3_dataset"))
    p.add_argument("--sha256-manifest", type=Path, default=CLEAN100_SHA256_MANIFEST_JSON_PATH)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/train/act_clean100_b8_1k"))
    p.add_argument("--batch-size", type=int, choices=(8, 16), default=8)
    p.add_argument("--workers", type=int, choices=(2, 4, 6, 8, 12), default=8)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--target", type=int, default=1000)
    p.add_argument("--resume", type=Path, default=None, help="Prior verified checkpoint directory (when --start > 0).")
    p.add_argument("--backbone-path", type=Path, default=None, help="Optional explicit path to resnet18-f37072fd.pth.")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--wall-s", type=float, default=3600.0)
    p.add_argument("--max-total-vram-mib", type=float, default=DEFAULT_MAX_TOTAL_VRAM_MIB)
    p.add_argument("--max-idle-vram-mib", type=float, default=DEFAULT_MAX_IDLE_VRAM_MIB)
    p.add_argument("--min-admission-ram-gib", type=float, default=DEFAULT_MIN_ADMISSION_RAM_GIB)
    p.add_argument("--hard-min-ram-gib", type=float, default=DEFAULT_HARD_MIN_RAM_GIB)
    p.add_argument("--lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p.add_argument("--lock-timeout-s", type=float, default=120.0)
    p.add_argument("--allow-custom-steps", action="store_true", default=False)
    p.add_argument(
        "--custom-ablation",
        action="store_true",
        default=False,
        help="Explicit opt-in for non-canonical manifests or custom step schedules (non-comparable to exact clean100).",
    )
    p.add_argument("--dry-run", action="store_true", help="Print resolved native ACT milestone plan without GPU.")
    p.add_argument(
        "--recipe",
        choices=("legacy_32k", "adaptive_1792k"),
        default="legacy_32k",
        help="ACT recipe preset: legacy_32k (default, historical B8) or adaptive_1792k (24x4=96, bf16_fp32loss, WSD+EMA).",
    )
    p.add_argument(
        "--cpu-proof-adaptive-wsd",
        action="store_true",
        default=False,
        help="Pure-CPU verification of ACT Adaptive v2 1.792M draw-indexed WSD schedule, step math, sqrt LR scaling, and SHA pins.",
    )
    p.add_argument("--phys-batch", type=int, choices=ACT_ADAPTIVE_VALID_PHYS_BATCHES, default=24, help="Adaptive ACT physical microbatch size.")
    p.add_argument("--eff-batch", type=int, choices=ACT_ADAPTIVE_VALID_EFF_BATCHES, default=96, help="Adaptive ACT effective batch size.")
    p.add_argument("--start-draws", type=int, default=0, help="Adaptive ACT resume draw cursor (0 for fresh run).")
    p.add_argument("--target-draws", type=int, default=ACT_ADAPTIVE_TARGET_DRAWS_DEFAULT, help="Adaptive ACT cumulative target draws.")
    p.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Optional bounded optimizer-update cap for qualification probes (sets target_draws = start_draws + max_updates * eff_batch).",
    )
    p.add_argument(
        "--profile",
        choices=("laptop_8gb", "canonical_n1", "canonical_n16_32g"),
        default=None,
        help="Optional hardware preset (laptop_8gb enforces 7168 MiB VRAM cap, 2048 MiB idle cap, 12/6 GiB host RAM).",
    )
    p.add_argument("--milestone-draws", default=None, help="Comma-separated adaptive ACT draw milestones (e.g. 1536000,1792000).")
    p.add_argument("--precision", choices=ACT_ADAPTIVE_VALID_PRECISIONS, default="bf16_fp32loss")
    p.add_argument("--kernel-mode", choices=ACT_ADAPTIVE_VALID_KERNEL_MODES, default="fast_equiv")
    p.add_argument("--video-backend", choices=ACT_ADAPTIVE_VALID_VIDEO_BACKENDS, default="torchcodec")
    p.add_argument("--lr-scale-mode", choices=ACT_ADAPTIVE_VALID_LR_SCALE_MODES, default="sqrt")
    p.add_argument("--prefetch", type=int, default=2)
    p.add_argument("--execute", action="store_true", default=False)
    p.add_argument("--explicit-go", action="store_true", default=False)
    p.add_argument("--_worker", action="store_true", default=False, help=argparse.SUPPRESS)
    p.add_argument("--_idle-mib", type=float, default=0.0, help=argparse.SUPPRESS)
    return p


def _run_cpu_proof_adaptive_wsd() -> dict[str, Any]:
    import math

    rec = ACTAdaptive1792kRecipe()
    steps, final_draws = compute_adaptive_step_count(rec.target_draws, rec.effective_batch_size)
    assert steps == rec.optimizer_steps == 18_667
    assert final_draws == rec.partial_final_step_draws == 64
    assert (steps - 1) * rec.effective_batch_size + final_draws == rec.target_draws == 1_792_000
    assert rec.physical_batch_size * rec.grad_accum_steps == rec.effective_batch_size == 96
    assert abs(math.sqrt(96.0 / 64.0) * 5e-5 - rec.lr_main_peak) < 1e-12
    assert abs(math.sqrt(96.0 / 64.0) * 1e-5 - rec.lr_backbone_peak) < 1e-12
    probes = {}
    for d in (0, 16_000, 32_000, 1_536_000, 1_792_000, 2_048_000):
        probes[str(d)] = compute_draw_indexed_wsd_lr(
            d,
            peak_lr=rec.lr_main_peak,
            warmup_draws=rec.warmup_draws,
            stable_draws=rec.stable_draws,
            decay_draws=rec.decay_draws,
            min_lr_ratio=rec.min_lr_ratio,
        )
    assert abs(probes["0"] - 0.10 * rec.lr_main_peak) < 1e-12
    assert abs(probes["16000"] - 0.55 * rec.lr_main_peak) < 1e-12
    assert abs(probes["32000"] - rec.lr_main_peak) < 1e-12
    assert abs(probes["1536000"] - rec.lr_main_peak) < 1e-12
    assert abs(probes["1792000"] - 0.55 * rec.lr_main_peak) < 1e-12
    assert abs(probes["2048000"] - 0.10 * rec.lr_main_peak) < 1e-12
    planned = plan_training_steps(0, rec.target_draws, rec.physical_batch_size, rec.effective_batch_size)
    assert len(planned) == 18_667 and planned[-1]["micro_sizes"] == [24, 24, 16] and planned[-1]["draws_after"] == 1_792_000
    class _FakeOpt:
        def __init__(self, lrs: list[float]) -> None:
            self.param_groups = [{"lr": v} for v in lrs]
    fo = _FakeOpt([rec.lr_main_peak, rec.lr_backbone_peak])
    sched = DrawWSDScheduler(fo, warmup_draws=rec.warmup_draws, stable_draws=rec.stable_draws, decay_draws=rec.decay_draws, min_lr_ratio=rec.min_lr_ratio)
    assert abs(fo.param_groups[0]["lr"] - 0.10 * rec.lr_main_peak) < 1e-12
    sched.step(16_000)
    assert abs(fo.param_groups[0]["lr"] - 0.55 * rec.lr_main_peak) < 1e-12
    sd = sched.state_dict()
    fo2 = _FakeOpt([rec.lr_main_peak, rec.lr_backbone_peak])
    sched2 = DrawWSDScheduler(fo2, warmup_draws=rec.warmup_draws, stable_draws=rec.stable_draws, decay_draws=rec.decay_draws, min_lr_ratio=rec.min_lr_ratio)
    sched2.load_state_dict(sd)
    assert sched2.draws_completed == 16_000 and abs(fo2.param_groups[0]["lr"] - fo.param_groups[0]["lr"]) < 1e-12
    half_life_draws = (-math.log(2.0) / math.log(rec.ema_decay)) * rec.effective_batch_size
    assert abs(half_life_draws - rec.ema_half_life_draws) < 1e-2
    return {
        "schema": "act_adaptive_1792k_cpu_wsd_proof_v1",
        "ok": True,
        "gpu_touched": False,
        "portable_worker_integrated": True,
        "recipe_id": rec.recipe_id,
        "physical_batch_size": rec.physical_batch_size,
        "grad_accum_steps": rec.grad_accum_steps,
        "effective_batch_size": rec.effective_batch_size,
        "target_draws": rec.target_draws,
        "optimizer_steps": steps,
        "partial_final_step_draws": final_draws,
        "final_micro_sizes": planned[-1]["micro_sizes"],
        "window_equivalent_epochs": round(float(rec.target_draws) / float(rec.expected_complete_windows_clean100), 6),
        "ema_half_life_draws_verified": round(half_life_draws, 4),
        "lr_probes_main": probes,
        "canonical_manifest_expected_sha256": CLEAN100_SHA256_MANIFEST_SHA256,
        "resnet18_expected_sha256": RESNET18_SHA256,
    }


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)
    provided = {tok.split("=", 1)[0] for tok in raw_argv if tok.startswith("--")}
    if args.profile:
        from bimanual_so101.core.paths import REPO_ROOT as _REPO_ROOT

        prof_fp = _REPO_ROOT / "configs/data_factory_profiles" / f"{args.profile}.json"
        if prof_fp.is_file():
            prof = json.loads(prof_fp.read_text(encoding="utf-8"))
            if "--max-total-vram-mib" not in provided:
                args.max_total_vram_mib = float(prof["max_total_vram_mib"])
            if "--max-idle-vram-mib" not in provided:
                args.max_idle_vram_mib = float(prof["max_idle_vram_mib"])
            if "--min-admission-ram-gib" not in provided:
                args.min_admission_ram_gib = float(prof["min_admission_ram_gib"])
            if "--hard-min-ram-gib" not in provided:
                args.hard_min_ram_gib = float(prof["hard_min_ram_gib"])
            if args.profile == "laptop_8gb" and "--phys-batch" not in provided and args.recipe == "adaptive_1792k":
                args.phys_batch = 8
            if args.profile == "laptop_8gb" and "--workers" not in provided:
                args.workers = 2
    if args.max_updates is not None:
        if int(args.max_updates) <= 0:
            raise SystemExit("--max-updates must be positive.")
        if args.recipe == "adaptive_1792k":
            args.target_draws = int(args.start_draws) + int(args.max_updates) * int(args.eff_batch)
        else:
            args.target = int(args.start) + int(args.max_updates)
    if args.cpu_proof_adaptive_wsd:
        print(json.dumps(_run_cpu_proof_adaptive_wsd(), indent=2))
        return 0
    if args.recipe == "adaptive_1792k":
        ms_parsed = (
            [int(tok.strip()) for tok in str(args.milestone_draws).split(",") if tok.strip()]
            if args.milestone_draws
            else None
        )
        if args._worker:
            run_act_adaptive_worker(
                dataset_dir=args.dataset_dir,
                output_dir=args.output_dir,
                sha256_manifest_path=args.sha256_manifest,
                phys_batch=int(args.phys_batch),
                eff_batch=int(args.eff_batch),
                workers=int(args.workers),
                prefetch=int(args.prefetch),
                start_draws=int(args.start_draws),
                target_draws=int(args.target_draws),
                milestone_draws=ms_parsed,
                resume_dir=args.resume,
                precision=args.precision,
                kernel_mode=args.kernel_mode,
                video_backend=args.video_backend,
                lr_scale_mode=args.lr_scale_mode,
                seed=int(args.seed),
                idle_mib=float(os.environ.get("SO101_IDLE_MIB", str(args._idle_mib))),
                max_total_vram_mib=float(args.max_total_vram_mib),
                backbone_path=args.backbone_path,
                exact_benchmark=not bool(args.custom_ablation),
            )
            return 0

        exact_a = not bool(args.custom_ablation)
        manifest_a = args.sha256_manifest.expanduser()
        if exact_a and manifest_a.is_file():
            actual_ms = sha256_file(manifest_a)
            if actual_ms != CLEAN100_SHA256_MANIFEST_SHA256:
                raise SystemExit(
                    f"Non-canonical --sha256-manifest in exact clean100 benchmark mode: "
                    f"{actual_ms} != {CLEAN100_SHA256_MANIFEST_SHA256} (or pass --custom-ablation)."
                )
        if (int(args.start_draws) == 0) != (args.resume is None):
            raise SystemExit("--start-draws > 0 requires --resume; --start-draws == 0 forbids --resume.")
        rec_a = ACTAdaptive1792kRecipe()
        hparams_a = compute_adaptive_hyperparams(
            int(args.eff_batch),
            lr_scale_mode=args.lr_scale_mode,
            target_draws=int(args.target_draws),
        )
        steps_plan = plan_training_steps(
            int(args.start_draws),
            int(args.target_draws),
            int(args.phys_batch),
            int(args.eff_batch),
        )
        _, ms_sched = resolve_milestone_plan(steps_plan, ms_parsed, int(args.start_draws), int(args.target_draws))
        steps_a, rem_a = compute_adaptive_step_count(int(args.target_draws), int(args.eff_batch))
        plan_a = {
            "schema": "act_adaptive_1792k_owner_plan_v1",
            "status": "cpu_plan_only",
            "portable_worker_integrated": True,
            "gpu_touched": False,
            "benchmark_mode": "exact_clean100" if exact_a else "custom_ablation",
            "recipe": rec_a.to_dict(),
            "phys_batch": int(args.phys_batch),
            "eff_batch": int(args.eff_batch),
            "grad_accum": int(args.eff_batch) // int(args.phys_batch),
            "precision": args.precision,
            "kernel_mode": args.kernel_mode,
            "video_backend": args.video_backend,
            "workers": int(args.workers),
            "prefetch": int(args.prefetch),
            "lr_scale_mode": args.lr_scale_mode,
            "start_draws": int(args.start_draws),
            "target_draws": int(args.target_draws),
            "adaptive_hyperparams": hparams_a,
            "milestone_schedule": ms_sched,
            "final_micro_sizes": steps_plan[-1]["micro_sizes"],
            "step_draw_breakdown": f"{steps_a - 1} * {int(args.eff_batch)} + {rem_a} = {int(args.target_draws)}",
            "window_equivalent_epochs": round(float(args.target_draws) / float(rec_a.expected_complete_windows_clean100), 6),
            "canonical_manifest_expected_sha256": CLEAN100_SHA256_MANIFEST_SHA256,
            "resnet18_expected_sha256": RESNET18_SHA256,
            "whitelisted_inputs": validate_policy_input_allowlist([*IMAGE_FEATURE_KEYS, STATE_FEATURE_KEY], policy_type="act"),
            "input_allowlist_verified": True,
            "whitelisted_output": ACTION_FEATURE_KEY,
            "excluded_features": list(FORBIDDEN_LEAK_FEATURES),
            "dataset_batch_projection": "explicit_12d_whitelist_drop_aux",
            "dataset_dir": str(args.dataset_dir),
            "output_dir": str(args.output_dir),
            "max_total_vram_mib": float(args.max_total_vram_mib),
            "wall_s": float(args.wall_s),
            "dry_run": bool(args.dry_run or not args.execute),
        }
        if args.dry_run or not args.execute:
            print(json.dumps(plan_a, indent=2))
            return 0

        enforce_live_gpu_guards(
            execute=True,
            explicit_go=bool(args.explicit_go),
            device="cuda:0",
            lock_path=args.lock_path,
            require_offline=True,
        )
        out_dir = Path(args.output_dir).expanduser().resolve()
        if out_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing ACT adaptive output dir: {out_dir}")
        if int(args.start_draws) > 0:
            assert args.resume is not None
            verify_act_adaptive_resume_state_cpu(
                args.resume,
                start_draws=int(args.start_draws),
                phys_batch=int(args.phys_batch),
                eff_batch=int(args.eff_batch),
                precision=args.precision,
                kernel_mode=args.kernel_mode,
                lr_scale_mode=args.lr_scale_mode,
                seed=int(args.seed),
            )
        verify_native_resnet18_backbone_cache(args.backbone_path)
        out_dir.mkdir(parents=True)
        cmd_a = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker",
            "--recipe",
            "adaptive_1792k",
            "--dataset-dir",
            str(args.dataset_dir.expanduser().resolve()),
            "--sha256-manifest",
            str(args.sha256_manifest.expanduser().resolve()),
            "--output-dir",
            str(out_dir),
            "--phys-batch",
            str(int(args.phys_batch)),
            "--eff-batch",
            str(int(args.eff_batch)),
            "--workers",
            str(int(args.workers)),
            "--prefetch",
            str(int(args.prefetch)),
            "--start-draws",
            str(int(args.start_draws)),
            "--target-draws",
            str(int(args.target_draws)),
            "--precision",
            args.precision,
            "--kernel-mode",
            args.kernel_mode,
            "--video-backend",
            args.video_backend,
            "--lr-scale-mode",
            args.lr_scale_mode,
            "--seed",
            str(int(args.seed)),
            "--max-total-vram-mib",
            str(float(args.max_total_vram_mib)),
        ]
        if args.milestone_draws:
            cmd_a.extend(["--milestone-draws", str(args.milestone_draws)])
        if args.resume is not None:
            cmd_a.extend(["--resume", str(args.resume.expanduser().resolve())])
        if args.backbone_path is not None:
            cmd_a.extend(["--backbone-path", str(args.backbone_path.expanduser().resolve())])
        if args.custom_ablation:
            cmd_a.append("--custom-ablation")

        owner_res_a = run_owned_gpu_subprocess(
            cmd_a,
            lock_path=args.lock_path,
            lock_timeout_s=float(args.lock_timeout_s),
            wall_s=float(args.wall_s),
            cap_vram_mib=float(args.max_total_vram_mib),
            max_idle_vram_mib=float(args.max_idle_vram_mib),
            min_admission_ram_gib=float(args.min_admission_ram_gib),
            hard_min_ram_gib=float(args.hard_min_ram_gib),
            env={
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "LEROBOT_VIDEO_DECODER_CACHE_SIZE": "16",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
            log_path=out_dir / "worker.log",
            require_offline=True,
            require_idle_release=True,
            device="cuda:0",
            owner_pid_env_key="ACT_OWNER_PID",
        )
        owner_receipt_a: dict[str, Any] = {**plan_a, "dry_run": False, "owner": owner_res_a, "status": "hold"}
        if owner_res_a["status"] == "pass":
            phase_path = out_dir / "phase_receipt.json"
            phase = json.loads(phase_path.read_text(encoding="utf-8"))
            ckpt_dir = Path(phase["checkpoint"])
            verify_act_adaptive_checkpoint(
                ckpt_dir,
                expected_draws=int(args.target_draws),
                expected_eff_batch=int(args.eff_batch),
                expected_kernel_mode=args.kernel_mode,
                expected_seed=int(args.seed),
                verify_files=True,
            )
            owner_receipt_a.update(
                status="pass",
                phase_receipt_sha256=sha256_file(phase_path),
                checkpoint=str(ckpt_dir),
                checkpoint_receipt_sha256=sha256_file(ckpt_dir / "checkpoint_receipt.json"),
            )
        save_json_exclusive(out_dir / "owner_receipt.json", owner_receipt_a)
        print(json.dumps({k: v for k, v in owner_receipt_a.items() if k != "recipe"}, indent=2))
        return 0 if owner_receipt_a["status"] == "pass" else 4
    if args._worker:
        run_act_milestone_worker(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            sha256_manifest_path=args.sha256_manifest,
            batch_size=int(args.batch_size),
            workers=int(args.workers),
            start_step=int(args.start),
            target_step=int(args.target),
            resume_dir=args.resume,
            seed=int(args.seed),
            idle_mib=float(os.environ.get("SO101_IDLE_MIB", str(args._idle_mib))),
            max_total_vram_mib=float(args.max_total_vram_mib),
            allow_custom_steps=bool(args.allow_custom_steps),
            backbone_path=args.backbone_path,
            exact_benchmark=not bool(args.custom_ablation),
        )
        return 0

    recipe = ACTClean100Recipe()
    exact_mode = not bool(args.custom_ablation)
    if exact_mode and args.allow_custom_steps:
        raise SystemExit(
            "--allow-custom-steps is forbidden in exact clean100 benchmark mode; "
            "pass --custom-ablation to run a non-comparable ablation."
        )
    manifest_resolved = args.sha256_manifest.expanduser()
    if exact_mode and manifest_resolved.is_file():
        actual_manifest_sha = sha256_file(manifest_resolved)
        if actual_manifest_sha != CLEAN100_SHA256_MANIFEST_SHA256:
            raise SystemExit(
                f"Non-canonical --sha256-manifest in exact clean100 benchmark mode: "
                f"{actual_manifest_sha} != {CLEAN100_SHA256_MANIFEST_SHA256} (or pass --custom-ablation)."
            )
    if not args.allow_custom_steps and (int(args.start), int(args.target)) not in ACT_MILESTONE_STAGES:
        raise SystemExit(
            f"Unsupported ACT milestone ({args.start}, {args.target}); expected one of {ACT_MILESTONE_STAGES} "
            "(or pass --custom-ablation --allow-custom-steps)."
        )
    if exact_mode and int(args.start) >= 8000 and (int(args.batch_size) != 8 or int(args.workers) != 8):
        raise SystemExit(
            "Exact ACT 32K continuation (start >= 8000) requires fixed --batch-size 8 --workers 8 "
            "(do not switch batch size mid-run; pass --custom-ablation for experiments)."
        )
    if int(args.start) > 0 and args.resume is None:
        raise SystemExit("--resume is required when --start > 0.")
    if int(args.start) == 0 and args.resume is not None:
        raise SystemExit("Fresh ACT milestone (--start 0) cannot pass --resume.")

    plan = {
        "schema": "act_native_milestone_owner_v2",
        "status": "cpu_plan_only",
        "benchmark_mode": "exact_clean100" if exact_mode else "custom_ablation",
        "exact_clean100_verified": bool(exact_mode),
        "non_comparable_to_clean100_benchmark": bool(not exact_mode),
        "canonical_manifest_expected_sha256": CLEAN100_SHA256_MANIFEST_SHA256,
        "expected_adam_parameter_states": ACT_EXPECTED_ADAM_PARAM_STATES,
        "multistage_32k_milestones": list(ACT_SELECTION_MILESTONES),
        "dry_run": bool(args.dry_run or not args.execute),
        "recipe": recipe.to_dict(),
        "whitelisted_inputs": validate_policy_input_allowlist([*IMAGE_FEATURE_KEYS, STATE_FEATURE_KEY], policy_type="act"),
        "input_allowlist_verified": True,
        "whitelisted_output": ACTION_FEATURE_KEY,
        "excluded_features": list(FORBIDDEN_LEAK_FEATURES),
        "dataset_batch_projection": "explicit_12d_whitelist_drop_aux",
        "dataset_dir": str(args.dataset_dir),
        "sha256_manifest": str(args.sha256_manifest),
        "clean100_required_files": CLEAN100_FILE_COUNT,
        "clean100_h30_windows": CLEAN100_H30_WINDOW_COUNT,
        "resnet18_expected_sha256": RESNET18_SHA256,
        "output_dir": str(args.output_dir),
        "start": int(args.start),
        "target": int(args.target),
        "batch_size": int(args.batch_size),
        "workers": int(args.workers),
        "seed": int(args.seed),
        "owner_flock_and_pgid_cleanup": True,
        "lock_path": str(args.lock_path),
        "max_total_vram_mib": float(args.max_total_vram_mib),
        "wall_s": float(args.wall_s),
    }
    if args.dry_run or not args.execute:
        print(json.dumps(plan, indent=2))
        return 0

    enforce_live_gpu_guards(
        execute=True,
        explicit_go=bool(args.explicit_go),
        device="cuda:0",
        lock_path=args.lock_path,
        require_offline=True,
    )
    out_dir = Path(args.output_dir).expanduser().resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing ACT milestone output dir: {out_dir}")

    if int(args.start) > 0:
        assert args.resume is not None
        if exact_mode:
            verify_act_checkpoint_resume_state_cpu(
                args.resume,
                expected_step=int(args.start),
                expected_batch=int(args.batch_size),
                expected_seed=int(args.seed),
                expected_param_states=ACT_EXPECTED_ADAM_PARAM_STATES,
                allow_custom_step=False,
            )
        else:
            verify_act_checkpoint(
                args.resume,
                expected_step=int(args.start),
                expected_batch=int(args.batch_size),
                expected_seed=int(args.seed),
                allow_custom_step=bool(args.allow_custom_steps),
            )

    verify_native_resnet18_backbone_cache(args.backbone_path)
    out_dir.mkdir(parents=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        "--dataset-dir",
        str(args.dataset_dir.expanduser().resolve()),
        "--sha256-manifest",
        str(args.sha256_manifest.expanduser().resolve()),
        "--output-dir",
        str(out_dir),
        "--batch-size",
        str(int(args.batch_size)),
        "--workers",
        str(int(args.workers)),
        "--start",
        str(int(args.start)),
        "--target",
        str(int(args.target)),
        "--seed",
        str(int(args.seed)),
        "--max-total-vram-mib",
        str(float(args.max_total_vram_mib)),
    ]
    if args.resume is not None:
        cmd.extend(["--resume", str(args.resume.expanduser().resolve())])
    if args.backbone_path is not None:
        cmd.extend(["--backbone-path", str(args.backbone_path.expanduser().resolve())])
    if args.allow_custom_steps:
        cmd.append("--allow-custom-steps")
    if args.custom_ablation:
        cmd.append("--custom-ablation")

    owner_res = run_owned_gpu_subprocess(
        cmd,
        lock_path=args.lock_path,
        lock_timeout_s=float(args.lock_timeout_s),
        wall_s=float(args.wall_s),
        cap_vram_mib=float(args.max_total_vram_mib),
        max_idle_vram_mib=float(args.max_idle_vram_mib),
        min_admission_ram_gib=float(args.min_admission_ram_gib),
        hard_min_ram_gib=float(args.hard_min_ram_gib),
        env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        log_path=out_dir / "worker.log",
        require_offline=True,
        require_idle_release=True,
        device="cuda:0",
        owner_pid_env_key="ACT_OWNER_PID",
    )

    owner_receipt: dict[str, Any] = {
        **plan,
        "dry_run": False,
        "owner": owner_res,
        "status": "hold",
    }
    if owner_res["status"] == "pass":
        phase_path = out_dir / "phase_receipt.json"
        phase = json.loads(phase_path.read_text(encoding="utf-8"))
        if int(phase.get("actual_adam_parameter_states", -1)) != ACT_EXPECTED_ADAM_PARAM_STATES:
            raise ValueError(
                f"ACT phase Adam state count mismatch: {phase.get('actual_adam_parameter_states')} != {ACT_EXPECTED_ADAM_PARAM_STATES}"
            )
        if int(phase.get("actual_adam_step", -1)) != int(args.target):
            raise ValueError(f"ACT phase Adam step mismatch: {phase.get('actual_adam_step')} != {args.target}")
        ckpt_dir = Path(phase["checkpoint"])
        verify_act_checkpoint(
            ckpt_dir,
            expected_step=int(args.target),
            expected_batch=int(args.batch_size),
            expected_seed=int(args.seed),
            allow_custom_step=bool(args.allow_custom_steps),
        )
        owner_receipt.update(
            status="pass",
            phase_receipt_sha256=sha256_file(phase_path),
            checkpoint=str(ckpt_dir),
            checkpoint_receipt_sha256=sha256_file(ckpt_dir / "checkpoint_receipt.json"),
        )
    save_json_exclusive(out_dir / "owner_receipt.json", owner_receipt)
    print(json.dumps({k: v for k, v in owner_receipt.items() if k != "recipe"}, indent=2))
    return 0 if owner_receipt["status"] == "pass" else 4


if __name__ == "__main__":
    raise SystemExit(main())
