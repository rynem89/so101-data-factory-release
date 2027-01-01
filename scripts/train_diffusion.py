#!/usr/bin/env python3
"""Guarded native LeRobot v0.7.1 Diffusion training & low-LR tail continuation CLI (clean100).

Run inside the isolated LeRobot v0.7.1 environment (see configs/requirements-lerobot.txt).
Supports:
  - ``--dry-run`` (CPU): inspect exact command, feature whitelist, and low-LR tail curve.
  - ``--cpu-proof-tail`` (CPU): run full trajectory/LambdaLR proof for 16K->32K tail.
  - ``--execute --explicit-go`` (GPU owner): verifies clean100 306-file SHA-256 manifest,
    optionally creates an immutable non-hardlink fork from ``--source-checkpoint``, acquires
    exclusive ``fcntl.flock``, enforces idle VRAM/RAM admission, runs trainer/tail child in
    its own session process group with VRAM/RAM/wall monitoring + verified PGID reaping, and
    writes ``owner_receipt.json`` exclusively.

Key recipe guardrails:
  - Three separate ResNet-18 encoders (SpatialSoftmax 32) + 1D U-Net [512, 1024, 2048]
    with two-frame observation history (``n_obs=2``) and ``H=32`` / execute ``H=8``.
  - For small off-center or corrective fine-tunes, freeze all 60 BatchNorm running stats
    to prevent running-mean/var drift from regressing closed-loop success.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import CLEAN100_SHA256_MANIFEST_JSON_PATH
from bimanual_so101.policies.act_milestone import (
    CLEAN100_SHA256_MANIFEST_SHA256,
    RESNET18_SHA256,
    sha256_file,
    verify_clean100_dataset_and_backbone,
    verify_native_resnet18_backbone_cache,
)
from bimanual_so101.policies.diffusion_owner import (
    GateStopSignal,
    build_diffusion_tail_hooks,
    fork_diffusion_checkpoint_immutable,
    save_json_exclusive,
    verify_diffusion_checkpoint,
    verify_diffusion_tail_lr_cpu,
)
from bimanual_so101.policies.diffusion_recipe import (
    ACTION_FEATURE_KEY,
    FORBIDDEN_LEAK_FEATURES,
    IMAGE_FEATURE_KEYS,
    STATE_FEATURE_KEY,
    DiffusionClean100Recipe,
    DiffusionTailSchedule,
    build_lerobot_diffusion_cli_args,
)
from bimanual_so101.policies.policy_inputs import (
    project_diffusion_config_12d_in_memory,
    validate_policy_input_allowlist,
)
from bimanual_so101.sim.gpu_guard import (
    DEFAULT_GPU_LOCK_PATH,
    DEFAULT_HARD_MIN_RAM_GIB,
    DEFAULT_MAX_IDLE_VRAM_MIB,
    DEFAULT_MAX_TOTAL_VRAM_MIB,
    DEFAULT_MIN_ADMISSION_RAM_GIB,
    enforce_live_gpu_guards,
    run_owned_gpu_subprocess,
)


def _run_tail_child(
    *,
    cli_args: list[str],
    expected_start_step: int,
    gate_stop_step: int | None,
    tail: DiffusionTailSchedule,
) -> int:
    from bimanual_so101.core.ownership import verify_canonical_owner_pid

    verify_canonical_owner_pid("SO101_OWNER_PID", message="Diffusion tail child must be launched by the owning trainer process")
    from lerobot.scripts import lerobot_train as lt

    original_make = lt.make_optimizer_and_scheduler
    original_resume = lt.resume_after_prepare
    original_last = lt.update_last_checkpoint
    original_argv = sys.argv

    patched_make, patched_resume, patched_checkpoint = build_diffusion_tail_hooks(
        original_make=original_make,
        original_resume=original_resume,
        original_last=original_last,
        expected_start_step=expected_start_step,
        gate_stop_step=gate_stop_step,
        tail=tail,
    )
    lt.make_optimizer_and_scheduler = patched_make
    lt.resume_after_prepare = patched_resume
    lt.update_last_checkpoint = patched_checkpoint
    sys.argv = ["lerobot-train", *cli_args]
    try:
        lt.main()
        return 0
    except GateStopSignal:
        return 0
    finally:
        lt.make_optimizer_and_scheduler = original_make
        lt.resume_after_prepare = original_resume
        lt.update_last_checkpoint = original_last
        sys.argv = original_argv


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("initial_12p5k", "cont_16k", "tail_32k"), default="initial_12p5k")
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets/clean100/lerobot_v3_dataset"))
    p.add_argument("--sha256-manifest", type=Path, default=CLEAN100_SHA256_MANIFEST_JSON_PATH)
    p.add_argument("--skip-dataset-sha256", action="store_true", default=False)
    p.add_argument("--backbone-path", type=Path, default=None, help="Optional explicit path to resnet18-f37072fd.pth.")
    p.add_argument(
        "--custom-ablation",
        action="store_true",
        default=False,
        help="Explicit opt-in for non-canonical manifests or skipped dataset verification (non-comparable to exact clean100).",
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs/train/diffusion_clean100"))
    p.add_argument("--resume-config", type=Path, default=None, help="Path to saved train_config.json for resume stages.")
    p.add_argument("--source-checkpoint", type=Path, default=None, help="Immutable checkpoint dir to fork into --output-dir for resume stages.")
    p.add_argument("--start-step", type=int, default=16000, help="Start step for tail_32k continuation.")
    p.add_argument("--gate-stop", type=int, default=None, help="Optional bounded stop step for tail_32k (e.g., 20000, 24000).")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--save-freq", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--wall-s", type=float, default=3600.0)
    p.add_argument("--max-total-vram-mib", type=float, default=DEFAULT_MAX_TOTAL_VRAM_MIB)
    p.add_argument("--max-idle-vram-mib", type=float, default=DEFAULT_MAX_IDLE_VRAM_MIB)
    p.add_argument("--min-admission-ram-gib", type=float, default=DEFAULT_MIN_ADMISSION_RAM_GIB)
    p.add_argument("--hard-min-ram-gib", type=float, default=DEFAULT_HARD_MIN_RAM_GIB)
    p.add_argument("--lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p.add_argument("--lock-timeout-s", type=float, default=120.0)
    p.add_argument("--cpu-proof-tail", action="store_true", help="Run CPU trajectory/LambdaLR proof for tail_32k and exit.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved recipe and command without launching GPU training.")
    p.add_argument("--execute", action="store_true", default=False)
    p.add_argument("--explicit-go", action="store_true", default=False)
    p.add_argument("--_tail-child", action="store_true", default=False, help=argparse.SUPPRESS)
    p.add_argument("--_child-cli-json", type=Path, default=None, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tail = DiffusionTailSchedule()

    if args.cpu_proof_tail:
        print(json.dumps(verify_diffusion_tail_lr_cpu(tail), indent=2))
        return 0

    if args._tail_child:
        if args._child_cli_json is None:
            raise SystemExit("Internal flag --_child-cli-json is required.")
        cli_list = json.loads(args._child_cli_json.read_text(encoding="utf-8"))
        return _run_tail_child(
            cli_args=cli_list,
            expected_start_step=int(args.start_step),
            gate_stop_step=args.gate_stop,
            tail=tail,
        )

    recipe = DiffusionClean100Recipe()
    exact_mode = not bool(args.custom_ablation)
    if exact_mode and args.skip_dataset_sha256:
        raise SystemExit(
            "--skip-dataset-sha256 is forbidden in exact clean100 benchmark mode; "
            "pass --custom-ablation to run an unverified ablation."
        )
    manifest_resolved = args.sha256_manifest.expanduser()
    if exact_mode and manifest_resolved.is_file():
        actual_manifest_sha = sha256_file(manifest_resolved)
        if actual_manifest_sha != CLEAN100_SHA256_MANIFEST_SHA256:
            raise SystemExit(
                f"Non-canonical --sha256-manifest in exact clean100 benchmark mode: "
                f"{actual_manifest_sha} != {CLEAN100_SHA256_MANIFEST_SHA256} (or pass --custom-ablation)."
            )

    uses_pretrained = bool(recipe.pretrained_backbone_weights)
    cfg_candidate: Path | None = None
    if args.resume_config is not None:
        cfg_candidate = args.resume_config.expanduser()
    elif args.source_checkpoint is not None:
        cfg_candidate = args.source_checkpoint.expanduser() / "pretrained_model" / "train_config.json"
    cfg_projection_receipt: dict[str, Any] | None = None
    if cfg_candidate is not None and cfg_candidate.is_file():
        loaded_cfg = json.loads(cfg_candidate.read_text(encoding="utf-8"))
        pol_cfg = loaded_cfg.get("policy") if isinstance(loaded_cfg, dict) else None
        if isinstance(pol_cfg, dict) and "pretrained_backbone_weights" in pol_cfg:
            uses_pretrained = bool(pol_cfg.get("pretrained_backbone_weights"))
        if isinstance(loaded_cfg, dict) and (
            isinstance(loaded_cfg.get("input_features"), dict)
            or (isinstance(pol_cfg, dict) and isinstance(pol_cfg.get("input_features"), dict))
        ):
            _, cfg_projection_receipt = project_diffusion_config_12d_in_memory(cfg_candidate)

    stage_steps = {"initial_12p5k": 12_500, "cont_16k": 16_000, "tail_32k": 32_000}[args.stage]
    out_dir = Path(args.output_dir).expanduser().resolve()
    cli_args = build_lerobot_diffusion_cli_args(
        dataset_root=args.dataset_dir,
        output_dir=out_dir,
        steps=stage_steps,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        save_freq=int(args.save_freq),
        seed=int(args.seed),
        resume_config_path=args.resume_config if args.stage != "initial_12p5k" else None,
        recipe=recipe,
    )

    report = {
        "schema": "diffusion_native_owner_v1",
        "benchmark_mode": "exact_clean100" if exact_mode else "custom_ablation",
        # Reporting only: verification has not run yet at this point. The live
        # owner receipt overwrites this from the actual ds_verify receipt.
        "exact_clean100_verified": False,
        "exact_clean100_verification_status": (
            "unverified_pending_live_verification" if exact_mode else "unverified_custom_ablation_noncomparable"
        ),
        "non_comparable_to_clean100_benchmark": bool(not exact_mode),
        "canonical_manifest_expected_sha256": CLEAN100_SHA256_MANIFEST_SHA256,
        "verify_pretrained_backbone": bool(uses_pretrained),
        "resnet18_expected_sha256": RESNET18_SHA256 if uses_pretrained else None,
        "stage": args.stage,
        "target_steps": stage_steps,
        "gate_stop": args.gate_stop,
        "whitelisted_inputs": validate_policy_input_allowlist([*IMAGE_FEATURE_KEYS, STATE_FEATURE_KEY], policy_type="diffusion"),
        "input_allowlist_verified": True,
        "config_projection_receipt": cfg_projection_receipt,
        "whitelisted_output": ACTION_FEATURE_KEY,
        "excluded_features": list(FORBIDDEN_LEAK_FEATURES),
        "expected_trainable_params": recipe.expected_trainable_params,
        "expected_complete_windows_clean100": recipe.expected_complete_windows_clean100,
        "owner_flock_and_pgid_cleanup": True,
        "lock_path": str(args.lock_path),
        "tail_lr_samples": {str(s): tail.lr_at(s) for s in (16000, 16500, 20000, 24000, 28000, 32000)}
        if args.stage == "tail_32k"
        else None,
        "lerobot_train_cmd": ["lerobot-train", *cli_args],
        "dry_run": bool(args.dry_run or not args.execute),
    }
    if args.dry_run or not args.execute:
        print(json.dumps(report, indent=2))
        return 0

    enforce_live_gpu_guards(
        execute=True,
        explicit_go=bool(args.explicit_go),
        device="cuda:0",
        lock_path=args.lock_path,
        require_offline=True,
    )
    owner_receipt_path = out_dir / "owner_receipt.json"
    if owner_receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Diffusion owner receipt: {owner_receipt_path}")

    if not args.skip_dataset_sha256:
        ds_verify = verify_clean100_dataset_and_backbone(
            args.dataset_dir,
            sha256_manifest_path=args.sha256_manifest,
            full_verify=True,
            backbone_path=args.backbone_path,
            verify_backbone=uses_pretrained,
            require_native_backbone_cache=True,
            exact_benchmark=exact_mode,
        )
    else:
        bb_sha = verify_native_resnet18_backbone_cache(args.backbone_path) if uses_pretrained else None
        ds_verify = {
            "benchmark_mode": "custom_ablation",
            "exact_clean100_verified": False,
            "full_verified": False,
            "backbone_verified": bool(uses_pretrained),
            "backbone_sha256": bb_sha,
        }

    fork_receipt: dict[str, Any] | None = None
    if args.stage != "initial_12p5k" and args.source_checkpoint is not None:
        fork_step = 12_500 if args.stage == "cont_16k" else int(args.start_step)
        fork_receipt = fork_diffusion_checkpoint_immutable(args.source_checkpoint, out_dir, step=fork_step)
        resume_cfg = out_dir / "checkpoints" / f"{fork_step:06d}" / "pretrained_model" / "train_config.json"
        cli_args = build_lerobot_diffusion_cli_args(
            dataset_root=args.dataset_dir,
            output_dir=out_dir,
            steps=stage_steps,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            save_freq=int(args.save_freq),
            seed=int(args.seed),
            resume_config_path=resume_cfg,
            recipe=recipe,
        )
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    child_env = {
        "LEROBOT_ALLOW_ACCELERATE_ENV": "1",
        "LEROBOT_VIDEO_DECODER_CACHE_SIZE": "16",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if args.stage == "tail_32k":
        verify_diffusion_tail_lr_cpu(tail)
        cli_json_path = out_dir / "tail_child_cli_args.json"
        with cli_json_path.open("x", encoding="utf-8") as fh:
            json.dump(cli_args, fh, indent=2)
            fh.write("\n")
        child_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_tail-child",
            "--_child-cli-json",
            str(cli_json_path),
            "--start-step",
            str(int(args.start_step)),
        ]
        if args.gate_stop is not None:
            child_cmd.extend(["--gate-stop", str(int(args.gate_stop))])
    else:
        child_cmd = ["lerobot-train", *cli_args]

    owner_res = run_owned_gpu_subprocess(
        child_cmd,
        lock_path=args.lock_path,
        lock_timeout_s=float(args.lock_timeout_s),
        wall_s=float(args.wall_s),
        cap_vram_mib=float(args.max_total_vram_mib),
        max_idle_vram_mib=float(args.max_idle_vram_mib),
        min_admission_ram_gib=float(args.min_admission_ram_gib),
        hard_min_ram_gib=float(args.hard_min_ram_gib),
        env=child_env,
        log_path=out_dir / "train_worker.log",
        require_offline=True,
        require_idle_release=True,
        device="cuda:0",
    )

    owner_receipt: dict[str, Any] = {
        **report,
        "dry_run": False,
        # Top-level flag mirrors only the actual verification receipt above;
        # never the intended benchmark mode.
        "exact_clean100_verified": bool(ds_verify.get("exact_clean100_verified")),
        "exact_clean100_verification_status": (
            "verified_exact_clean100"
            if ds_verify.get("exact_clean100_verified")
            else "unverified_custom_ablation_noncomparable"
        ),
        "dataset_verification": ds_verify,
        "fork_created": fork_receipt is not None,
        "owner": owner_res,
        "status": owner_res["status"],
    }
    if owner_res["status"] == "pass":
        check_step = int(args.gate_stop) if (args.stage == "tail_32k" and args.gate_stop is not None) else stage_steps
        exp_lr = tail.lr_at(check_step) if args.stage == "tail_32k" else None
        owner_receipt["checkpoint_verified"] = verify_diffusion_checkpoint(
            out_dir / "checkpoints" / f"{check_step:06d}",
            expected_step=check_step,
            expected_batch_size=int(args.batch_size),
            expected_tail_lr=exp_lr,
        )
    save_json_exclusive(owner_receipt_path, owner_receipt)
    print(json.dumps({k: v for k, v in owner_receipt.items() if k != "lerobot_train_cmd"}, indent=2))
    return 0 if owner_receipt["status"] == "pass" else 4


if __name__ == "__main__":
    raise SystemExit(main())
