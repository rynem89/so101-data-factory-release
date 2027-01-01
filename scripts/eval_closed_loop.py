#!/usr/bin/env python3
"""Dual-horizon v4.1 factory-exact closed-loop evaluation CLI (ACT & Diffusion).

Simulation-only evaluator (Isaac Lab 3.1 OVPhysX + OVRTX RTPT, N=16 tiled, every-tick render,
zero TAA flush). Default ``--plan-only`` is pure CPU.

Metrics reported per rollout (identical physics & hard safety guards):
  - ``RW1650+retreat`` (Primary, SIM): full task + 3 s rest/home dwell within 82.5 s;
    slip is logged while torque (3.35 Nm), forbidden contact, distractor, camera clearance,
    and drop guards stay strictly active.
  - ``Strict1050`` (Secondary, SIM): same task + 3 s dwell within 52.5 s; slip >5 mm or
    >10 deg fails strict. ``Strict900`` is the 45 s speed crosscheck.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from bimanual_so101.core.dual_assets import build_asset_contract, dual_asset_contract_digest
from bimanual_so101.core.paths import resolve_robot_usd_path
from bimanual_so101.data.clean100_manifest import expand_split_seeds, load_seed_splits
from bimanual_so101.evaluation.batched_closed_loop_v4 import resolve_v4_mode_config
from bimanual_so101.evaluation.eval_semantics import (
    DEFAULT_MAX_RW_STEPS,
    DEFAULT_STRICT_900_STEPS,
    DEFAULT_STRICT_MAX_STEPS,
    EVAL_SEMANTICS_VERSION,
)
from bimanual_so101.evaluation.vram_guard import DEFAULT_MAX_TOTAL_VRAM_MIB
from bimanual_so101.policies.server_manager import build_policy_server_command
from bimanual_so101.sim.gpu_guard import DEFAULT_GPU_LOCK_PATH, enforce_live_gpu_guards


_CHECKPOINT_STEP_RE = re.compile(r"^d(\d+)_u(\d+)$")


def resolve_checkpoint_dir(ckpt: Path, *, must_exist: bool = False) -> Path:
    """Resolve a direct checkpoint dir or auto-pick the latest ``checkpoints/d*_u*/pretrained_model_ema``."""
    ckpt = Path(ckpt).expanduser()
    marker_files = ("config.json", "model.safetensors", "adapter_config.json", "adapter_model.safetensors")
    if ckpt.is_dir() and any((ckpt / m).is_file() for m in marker_files):
        return ckpt
    run_candidates = [ckpt]
    if ckpt.name in ("pretrained_model_ema", "pretrained_model"):
        run_candidates.append(ckpt.parent)
    for run_root in run_candidates:
        ck_root = run_root / "checkpoints"
        if not ck_root.is_dir():
            continue
        found: list[tuple[tuple[int, int, str], Path]] = []
        for child in ck_root.iterdir():
            if not child.is_dir():
                continue
            m = _CHECKPOINT_STEP_RE.match(child.name)
            ema_dir = child / "pretrained_model_ema"
            if ema_dir.is_dir() and any((ema_dir / mk).is_file() for mk in marker_files):
                key = (int(m.group(1)), int(m.group(2)), child.name) if m else (-1, -1, child.name)
                found.append((key, ema_dir))
        if found:
            found.sort(key=lambda item: item[0])
            return found[-1][1]
    if must_exist:
        raise SystemExit(
            f"Checkpoint directory not found or missing model files: {ckpt}. "
            "Pass an explicit checkpoints/d<draws>_u<updates>/pretrained_model_ema directory or its parent training run directory."
        )
    return ckpt


def _resolve_seeds(split: str, custom_seeds: list[int] | None) -> list[int]:
    if split == "custom":
        if not custom_seeds:
            raise ValueError("--seeds is required when --split custom")
        return [int(s) for s in custom_seeds]
    pools = load_seed_splits()["pools"]
    if split == "locked40":
        return expand_split_seeds(pools["val_nominal_20"]) + expand_split_seeds(pools["val_random_20"])
    if split == "dev8":
        return expand_split_seeds(pools["dev8_nominal_4"]) + expand_split_seeds(pools["dev8_random_4"])
    if split == "dev4":
        return expand_split_seeds(pools["dev4_nominal_2"]) + expand_split_seeds(pools["dev4_random_2"])
    raise ValueError(f"Unsupported split: {split!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("locked40", "dev8", "dev4", "custom"), default="locked40")
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--policy-type", choices=("diffusion", "act"), default="diffusion")
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--subfolder", default=None)
    p.add_argument("--execution-horizon", type=int, default=8)
    p.add_argument("--n-obs-steps", type=int, default=None, help="Defaults to 2 for diffusion, 1 for act.")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--render-mode", choices=("factory_exact", "single_env_ref", "custom"), default="factory_exact")
    p.add_argument("--max-wall-s", type=float, default=None)
    p.add_argument("--lerobot-python", type=Path, default=None)
    p.add_argument("--flow-seed", type=int, default=0)
    p.add_argument("--flow-replicate", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5557)
    p.add_argument("--max-total-vram-mib", type=float, default=DEFAULT_MAX_TOTAL_VRAM_MIB)
    p.add_argument("--max-idle-vram-mib", type=float, default=4096.0)
    p.add_argument("--min-admission-ram-gib", type=float, default=16.0)
    p.add_argument("--hard-min-ram-gib", type=float, default=6.0)
    p.add_argument("--robot-usd-path", type=Path, default=None)
    p.add_argument("--analytical-usd-path", type=Path, default=None)
    p.add_argument("--analytical-manifest-path", type=Path, default=None)
    p.add_argument("--analytical-manifest-sha256", default=None)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/eval_run"))
    p.add_argument("--lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p.add_argument("--act-selection", type=Path, help="Official ACT locked40 selected receipt (legacy_32k or adaptive v2; not synthetic/skip-hash).")
    p.add_argument("--act-evidence-root", type=Path)
    p.add_argument("--act-selection-sha256")
    p.add_argument(
        "--unselected-diagnostic",
        action="store_true",
        default=False,
        help="Explicit opt-in for diagnostic-only ACT locked40 eval without an official selection receipt (marked non-official).",
    )
    p.add_argument(
        "--record-videos",
        choices=("none", "failed", "passed", "all"),
        default="none",
        help="Optional per-seed rollout MP4 saving into <output-dir>/videos/seed_<id>.mp4.",
    )
    p.add_argument("--plan-only", action="store_true", default=False)
    p.add_argument("--execute", action="store_true", default=False)
    p.add_argument("--explicit-go", action="store_true", default=False)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.unselected_diagnostic and (args.act_selection or args.act_evidence_root or args.act_selection_sha256):
        raise SystemExit("Cannot combine --unselected-diagnostic with --act-selection, --act-evidence-root, or --act-selection-sha256.")
    seeds = _resolve_seeds(args.split, args.seeds)
    mode_cfg = resolve_v4_mode_config("factory_exact")
    robot_usd = resolve_robot_usd_path(args.robot_usd_path, must_exist=False)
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
    dual_preview_verified = False
    dual_preview_digest: str | None = None
    if all(dual_supplied) and robot_usd.is_file():
        dual_preview = build_asset_contract(
            robot_usd,
            args.analytical_usd_path,
            args.analytical_manifest_path,
            args.analytical_manifest_sha256,
        )
        dual_preview_verified = True
        dual_preview_digest = dual_asset_contract_digest(dual_preview)
    resolved_ckpt = resolve_checkpoint_dir(args.checkpoint_dir, must_exist=False) if args.checkpoint_dir is not None else None
    server_cmd = build_policy_server_command(
        policy_type=args.policy_type,
        policy_path=resolved_ckpt or Path("<checkpoint-dir>"),
        subfolder=args.subfolder,
        host=args.host,
        port=args.port,
        execution_horizon=args.execution_horizon,
        flow_seed=args.flow_seed,
    )
    plan = {
        "schema_version": "eval_closed_loop_plan_v4_1",
        "environment_domain": "simulation",
        "environment_profile": "m16_hybrid_legacy_overhead_v1",
        "eval_semantics_version": EVAL_SEMANTICS_VERSION,
        "split": args.split,
        "seed_count": len(seeds),
        "first_seeds": seeds[:4],
        "last_seeds": seeds[-4:],
        "policy_type": args.policy_type,
        "official_act_selection_required": bool(args.policy_type == "act" and args.split == "locked40" and not args.unselected_diagnostic),
        "unselected_diagnostic": bool(args.unselected_diagnostic),
        "execution_horizon": int(args.execution_horizon),
        "flow_seed": int(args.flow_seed),
        "flow_replicate": int(args.flow_replicate),
        "strict_900_steps": DEFAULT_STRICT_900_STEPS,
        "strict_max_steps": DEFAULT_STRICT_MAX_STEPS,
        "max_rw_steps": DEFAULT_MAX_RW_STEPS,
        "num_envs": int(args.num_envs),
        "factory_exact_mode": {
            "render_every_tick": mode_cfg.render_every_tick,
            "taa_flush_renders": mode_cfg.taa_flush_renders,
            "render_warmup_frames": mode_cfg.render_warmup_frames,
            "settle_ticks": mode_cfg.settle_ticks,
            "inference_micro_batch": 1,
        },
        "max_total_vram_mib": float(args.max_total_vram_mib),
        "max_idle_vram_mib": float(args.max_idle_vram_mib),
        "min_admission_ram_gib": float(args.min_admission_ram_gib),
        "hard_min_ram_gib": float(args.hard_min_ram_gib),
        "robot_usd_present": robot_usd.is_file(),
        "dual_asset_inputs_provided": all(dual_supplied),
        "dual_asset_contract_verified": dual_preview_verified,
        "dual_asset_contract_digest": dual_preview_digest,
        "record_videos": args.record_videos,
        "videos_dir": str(args.output_dir / "videos"),
        "studio_record_path": str(args.output_dir / "eval_studio_record.json"),
        "studio_hint": f"python scripts/factory.py studio --runs-dir {args.output_dir} --videos-dir {args.output_dir / 'videos'}",
        "server_command_template": server_cmd,
    }
    if args.plan_only or not args.execute:
        print(json.dumps(plan, indent=2))
        return 0

    if args.policy_type == "act" and args.split == "locked40" and not args.unselected_diagnostic and not (args.act_selection and args.act_evidence_root and args.act_selection_sha256):
        raise SystemExit("Official ACT locked40 requires --act-selection, --act-evidence-root and --act-selection-sha256 (or explicit --unselected-diagnostic).")
    enforce_live_gpu_guards(
        execute=True,
        explicit_go=bool(args.explicit_go),
        device="cuda:0",
        lock_path=args.lock_path,
    )
    physical = resolve_robot_usd_path(args.robot_usd_path, must_exist=True)
    dual_assets = build_asset_contract(
        physical,
        args.analytical_usd_path,
        args.analytical_manifest_path,
        args.analytical_manifest_sha256,
    )
    if args.checkpoint_dir is None:
        raise SystemExit("--checkpoint-dir is required for --execute.")
    exec_ckpt = resolve_checkpoint_dir(args.checkpoint_dir, must_exist=True)
    from bimanual_so101.evaluation.runner_v4_1 import run_closed_loop_eval_v4_1

    summary = run_closed_loop_eval_v4_1(
        policy_type=args.policy_type,
        policy_path=exec_ckpt,
        seeds=seeds if args.split == "custom" else (seeds if args.split != "locked40" else None),
        subfolder=args.subfolder,
        host=args.host,
        port=int(args.port),
        render_mode=args.render_mode,
        num_envs=int(args.num_envs),
        n_obs_steps=args.n_obs_steps,
        execution_horizon=int(args.execution_horizon),
        flow_seed=int(args.flow_seed),
        flow_replicate=int(args.flow_replicate),
        dtype=args.dtype,
        max_total_vram_mib=float(args.max_total_vram_mib),
        max_wall_s=args.max_wall_s,
        out_dir=args.output_dir,
        robot_usd_path=physical,
        dual_asset_contract=dual_assets,
        lerobot_python=args.lerobot_python,
        lock_path=args.lock_path,
        device="cuda:0",
        execute=True,
        explicit_go=bool(args.explicit_go),
        act_selection_path=args.act_selection,
        act_evidence_root=args.act_evidence_root,
        act_selection_sha256=args.act_selection_sha256,
        allow_unselected_diagnostic=bool(args.unselected_diagnostic),
    )
    from bimanual_so101.evaluation.studio_record import should_retain_seed_video, write_eval_studio_record

    per_seed_compact = [
        {
            "seed": int(r["seed"]),
            "randomized": bool(r.get("randomized")),
            "rw_retreat": bool(r.get("real_world_passed") and r.get("retreat_bonus")),
            "strict1050": bool(r.get("strict_passed")),
            "pickup": bool((r.get("rw_stages") or {}).get("pickup")),
            "handover": bool((r.get("rw_stages") or {}).get("handover")),
            "steps": int(r.get("rw_control_steps") or r.get("control_steps") or 0),
            "reason": str(r.get("rw_reason") or r.get("strict_failure") or r.get("guard_failure") or ""),
        }
        for r in (summary.get("per_seed") or [])
    ]
    video_map = {
        row["seed"]: f"videos/seed_{row['seed']}.mp4"
        for row in per_seed_compact
        if should_retain_seed_video(args.record_videos, rw_retreat_passed=row["rw_retreat"], strict_passed=row["strict1050"])
        and (args.output_dir / "videos" / f"seed_{row['seed']}.mp4").is_file()
    }
    write_eval_studio_record(
        args.output_dir,
        policy_type=args.policy_type,
        split=args.split,
        checkpoint_dir=exec_ckpt,
        per_seed=per_seed_compact,
        record_videos=args.record_videos,
        video_paths=video_map,
        latency_ms={"mean_ms": summary.get("infer_ms_mean")} if summary.get("infer_ms_mean") is not None else {},
        peak_vram_mib=summary.get("peak_total_vram_mib") or (summary.get("vram_guard") or {}).get("peak_total_vram_mib"),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
