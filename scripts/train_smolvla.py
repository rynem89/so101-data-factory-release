#!/usr/bin/env python3
"""Guarded native LeRobot v0.7.1 SmolVLA training wrapper (B16 / B8x2 / B4x4, PowerEMA).

Builds the verified ``lerobot-train`` invocation for ``lerobot/smolvla_base`` on any
LeRobot v3.0 dataset exported by ``scripts/factory.py export``:
  - Maps ``overview/left_wrist/right_wrist`` -> ``camera1/camera2/camera3`` via ``--rename_map``.
  - Always passes ``--dataset.repo_id``, ``--policy.push_to_hub=false``, ``--trackio.enable=false``.
  - Supports ``--video-backend {torchcodec,pyav}`` so Windows hosts without FFmpeg Full Shared
    DLLs can decode cleanly via PyAV.
  - Supports ``--profile laptop_8gb`` (enforces 7168 MiB VRAM cap, 2048 MiB idle cap,
    12/6 GiB host RAM floors, default ``B8x2`` keeping ``eff_batch=16``) and bounded
    ``--max-updates`` for short laptop qualification probes.

Default ``--dry-run`` (or omitted ``--execute``) is strictly CPU-only (zero GPU, zero downloads).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import REPO_ROOT, resolve_lerobot_python
from bimanual_so101.sim.gpu_guard import (
    DEFAULT_GPU_LOCK_PATH,
    DEFAULT_HARD_MIN_RAM_GIB,
    DEFAULT_MAX_IDLE_VRAM_MIB,
    DEFAULT_MAX_TOTAL_VRAM_MIB,
    DEFAULT_MIN_ADMISSION_RAM_GIB,
    enforce_live_gpu_guards,
    run_owned_gpu_subprocess,
)

DEFAULT_RENAME_MAP_JSON = (
    '{"observation.images.overview":"observation.images.camera1",'
    '"observation.images.left_wrist":"observation.images.camera2",'
    '"observation.images.right_wrist":"observation.images.camera3"}'
)
PINNED_SMOLVLA_BASE_REPO = "lerobot/smolvla_base"
PINNED_SMOLVLA_BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"


def resolve_smolvla_pretrained_path(
    raw_path: str,
    *,
    require_local_on_windows: bool = False,
    os_name: str | None = None,
    snapshot_download_fn: Callable[..., str] | None = None,
) -> tuple[str, bool]:
    """Resolve a SmolVLA Hub ID to its local cached snapshot directory when available.

    Prevents LeRobot on Windows from normalizing ``lerobot/smolvla_base`` into
    ``lerobot\\smolvla_base`` and rejecting it as an invalid local path. Preserves
    explicit local directory overrides untouched.
    """
    eff_os = os.name if os_name is None else os_name
    raw = str(raw_path).strip()
    local_candidate = Path(raw).expanduser()
    if local_candidate.is_dir():
        return str(local_candidate.resolve()), False

    is_hub_id = (
        "/" in raw
        and "\\" not in raw
        and not raw.startswith(("/", "."))
        and not local_candidate.is_absolute()
    )
    if not is_hub_id:
        return raw, False

    revision = PINNED_SMOLVLA_BASE_REVISION if raw == PINNED_SMOLVLA_BASE_REPO else None
    dl_fn = snapshot_download_fn
    if dl_fn is None:
        try:
            from huggingface_hub import snapshot_download as dl_fn
        except ImportError:
            dl_fn = None

    if dl_fn is not None:
        try:
            kwargs: dict[str, Any] = {"repo_id": raw, "local_files_only": True}
            if revision is not None:
                kwargs["revision"] = revision
            snap = dl_fn(**kwargs)
            if snap:
                return str(Path(snap).resolve()), True
        except Exception:
            pass

    if require_local_on_windows and eff_os == "nt":
        raise FileNotFoundError(
            f"SmolVLA base snapshot {raw!r} not found in local HF cache on Windows. "
            f"Pre-download with: hf download {PINNED_SMOLVLA_BASE_REPO} --revision {PINNED_SMOLVLA_BASE_REVISION} "
            "or pass --pretrained-path <local_snapshot_dir>."
        )
    return raw, False


def _load_profile(name: str | None) -> dict[str, Any] | None:
    if not name:
        return None
    fp = REPO_ROOT / "configs/data_factory_profiles" / f"{name}.json"
    if not fp.is_file():
        raise FileNotFoundError(f"Hardware profile config not found: {fp}")
    return json.loads(fp.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, required=True, help="Local LeRobot v3.0 dataset root directory.")
    p.add_argument("--repo-id", default="local/so101-custom", help="LeRobot --dataset.repo_id identifier.")
    p.add_argument("--output-dir", type=Path, required=True, help="Fresh output directory for checkpoints & logs.")
    p.add_argument("--pretrained-path", default="lerobot/smolvla_base", help="Base SmolVLA model ID or local path.")
    p.add_argument("--lerobot-python", type=Path, default=None, help="Python executable inside .venv-train.")
    p.add_argument("--profile", choices=("laptop_8gb", "canonical_n1", "canonical_n16_32g"), default=None)
    p.add_argument("--phys-batch", type=int, choices=(4, 8, 16), default=None)
    p.add_argument("--eff-batch", type=int, choices=(16,), default=16)
    p.add_argument("--steps", type=int, default=32000, help="Total training steps (default verified peak: 32000).")
    p.add_argument("--max-updates", type=int, default=None, help="Bounded qualification probe step cap (overrides --steps).")
    p.add_argument("--save-freq", type=int, default=4000)
    p.add_argument("--workers", type=int, choices=(0, 2, 4, 6, 8), default=None)
    p.add_argument("--video-backend", choices=("torchcodec", "pyav"), default="torchcodec")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--wall-s", type=float, default=3600.0)
    p.add_argument("--max-total-vram-mib", type=float, default=None)
    p.add_argument("--max-idle-vram-mib", type=float, default=None)
    p.add_argument("--min-admission-ram-gib", type=float, default=None)
    p.add_argument("--hard-min-ram-gib", type=float, default=None)
    p.add_argument("--lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p.add_argument("--lock-timeout-s", type=float, default=120.0)
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--execute", action="store_true", default=False)
    p.add_argument("--explicit-go", action="store_true", default=False)
    p.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume training from an existing <output-dir>/lerobot_run checkpoint directory.",
    )
    return p


def build_smolvla_plan(
    args: argparse.Namespace,
    *,
    os_name: str | None = None,
    snapshot_download_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    prof = _load_profile(args.profile)
    is_laptop = args.profile == "laptop_8gb"
    phys_batch = int(args.phys_batch if args.phys_batch is not None else (8 if is_laptop else 16))
    eff_batch = int(args.eff_batch)
    if eff_batch % phys_batch != 0:
        raise ValueError(f"--eff-batch ({eff_batch}) must be divisible by --phys-batch ({phys_batch}).")
    grad_accum = eff_batch // phys_batch
    workers = int(args.workers if args.workers is not None else (2 if is_laptop else 4))
    total_steps = int(args.max_updates if args.max_updates is not None else args.steps)
    if total_steps <= 0:
        raise ValueError("--steps / --max-updates must be positive.")
    save_freq = min(int(args.save_freq), total_steps)
    max_total_vram = float(
        args.max_total_vram_mib
        if args.max_total_vram_mib is not None
        else (prof["max_total_vram_mib"] if prof else DEFAULT_MAX_TOTAL_VRAM_MIB)
    )
    max_idle_vram = float(
        args.max_idle_vram_mib
        if args.max_idle_vram_mib is not None
        else (prof["max_idle_vram_mib"] if prof else DEFAULT_MAX_IDLE_VRAM_MIB)
    )
    min_ram = float(
        args.min_admission_ram_gib
        if args.min_admission_ram_gib is not None
        else (prof["min_admission_ram_gib"] if prof else DEFAULT_MIN_ADMISSION_RAM_GIB)
    )
    hard_ram = float(
        args.hard_min_ram_gib
        if args.hard_min_ram_gib is not None
        else (prof["hard_min_ram_gib"] if prof else DEFAULT_HARD_MIN_RAM_GIB)
    )
    lerobot_py = resolve_lerobot_python(args.lerobot_python)
    ds_dir = Path(args.dataset_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    lerobot_out_dir = out_dir / "lerobot_run"
    resolved_pretrained, resolved_from_cache = resolve_smolvla_pretrained_path(
        str(args.pretrained_path),
        require_local_on_windows=bool(args.execute and not args.dry_run),
        os_name=os_name,
        snapshot_download_fn=snapshot_download_fn,
    )

    cmd = [
        lerobot_py,
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--policy.path={resolved_pretrained}",
        "--policy.push_to_hub=false",
        "--policy.n_action_steps=8",
        "--policy.chunk_size=50",
        "--policy.optimizer_lr=1e-4",
        "--policy.scheduler_warmup_steps=1000",
        f"--policy.scheduler_decay_steps={total_steps}",
        "--policy.scheduler_decay_lr=2.5e-6",
        f"--dataset.repo_id={args.repo_id}",
        f"--dataset.root={ds_dir}",
        f"--dataset.video_backend={args.video_backend}",
        f"--rename_map={DEFAULT_RENAME_MAP_JSON}",
        f"--batch_size={phys_batch}",
        f"--accelerator.gradient_accumulation.steps={grad_accum}",
        f"--steps={total_steps}",
        f"--save_freq={save_freq}",
        "--save_checkpoint=true",
        f"--num_workers={workers}",
        "--accelerator.mixed_precision=bf16",
        "--ema.type=power",
        "--ema.sigma_rel=0.1",
        "--trackio.enable=false",
        f"--seed={int(args.seed)}",
        f"--output_dir={lerobot_out_dir}",
    ]
    if args.resume:
        cmd.append("--resume=true")
    return {
        "schema": "smolvla_guarded_train_plan_v1",
        "status": "cpu_plan_only",
        "gpu_touched": False,
        "profile": args.profile,
        "phys_batch": phys_batch,
        "grad_accum": grad_accum,
        "eff_batch": eff_batch,
        "workers": workers,
        "steps": total_steps,
        "bounded_probe": args.max_updates is not None,
        "resume": bool(args.resume),
        "video_backend": args.video_backend,
        "dataset_repo_id": str(args.repo_id),
        "dataset_dir": str(ds_dir),
        "pretrained_path": resolved_pretrained,
        "pretrained_path_requested": str(args.pretrained_path),
        "pretrained_resolved_from_hf_cache": resolved_from_cache,
        "output_dir": str(out_dir),
        "lerobot_output_dir": str(lerobot_out_dir),
        "max_total_vram_mib": max_total_vram,
        "max_idle_vram_mib": max_idle_vram,
        "min_admission_ram_gib": min_ram,
        "hard_min_ram_gib": hard_ram,
        "wall_s": float(args.wall_s),
        "lock_path": str(args.lock_path),
        "dry_run": bool(args.dry_run or not args.execute),
        "lerobot_train_cmd": cmd,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = build_smolvla_plan(args)
    if args.dry_run or not args.execute:
        print(json.dumps(plan, indent=2))
        return 0

    enforce_live_gpu_guards(
        execute=True,
        explicit_go=bool(args.explicit_go),
        device="cuda:0",
        lock_path=plan["lock_path"],
        require_offline=True,
    )
    out_dir = Path(plan["output_dir"])
    lerobot_out_dir = Path(plan["lerobot_output_dir"])
    if not Path(plan["dataset_dir"]).is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {plan['dataset_dir']}")
    if plan["resume"]:
        if not lerobot_out_dir.is_dir():
            raise FileNotFoundError(f"Resume requested but LeRobot checkpoint dir not found: {lerobot_out_dir}")
        log_path = out_dir / "worker_resume.log"
        receipt_path = out_dir / "owner_receipt_resume.json"
        if receipt_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing resume receipt: {receipt_path}")
    else:
        if out_dir.exists() or lerobot_out_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing SmolVLA output dir: {out_dir}")
        # Create ONLY the owner wrapper dir; lerobot-train must initialize lerobot_run/ itself.
        out_dir.mkdir(parents=True)
        log_path = out_dir / "worker.log"
        receipt_path = out_dir / "owner_receipt.json"

    owner_res = run_owned_gpu_subprocess(
        plan["lerobot_train_cmd"],
        lock_path=plan["lock_path"],
        lock_timeout_s=float(args.lock_timeout_s),
        wall_s=float(plan["wall_s"]),
        cap_vram_mib=float(plan["max_total_vram_mib"]),
        max_idle_vram_mib=float(plan["max_idle_vram_mib"]),
        min_admission_ram_gib=float(plan["min_admission_ram_gib"]),
        hard_min_ram_gib=float(plan["hard_min_ram_gib"]),
        env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        log_path=log_path,
        require_offline=True,
        require_idle_release=True,
        device="cuda:0",
        owner_pid_env_key="SMOLVLA_OWNER_PID",
    )
    receipt = {**plan, "dry_run": False, "gpu_touched": True, "owner": owner_res, "status": owner_res["status"]}
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["status"] == "pass" else 4


if __name__ == "__main__":
    raise SystemExit(main())
