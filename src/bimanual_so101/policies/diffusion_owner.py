"""Verified native LeRobot v0.7.1 Diffusion checkpoint forking, tail LR proof, and verification.

Mirrors the verified ``clean100`` continuation workflow (immutable non-hardlink fork of
``checkpoints/016000``, strict SHA-256 inventory, CPU LR-curve proof for
``clean100_low_lr_tail_16k_32k_v1``, and required pretrained+EMA+training_state file checks)
with zero hardcoded private paths.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from bimanual_so101.policies.diffusion_recipe import DiffusionTailSchedule

DIFFUSION_REQUIRED_CHECKPOINT_FILES: tuple[str, ...] = (
    "pretrained_model/config.json",
    "pretrained_model/model.safetensors",
    "pretrained_model/train_config.json",
    "pretrained_model/policy_preprocessor.json",
    "pretrained_model/policy_postprocessor.json",
    "pretrained_model_ema/config.json",
    "pretrained_model_ema/model.safetensors",
    "pretrained_model_ema/train_config.json",
    "pretrained_model_ema/policy_preprocessor.json",
    "pretrained_model_ema/policy_postprocessor.json",
    "training_state/optimizer_state.safetensors",
    "training_state/optimizer_param_groups.json",
    "training_state/rng_state.safetensors",
    "training_state/ema_state.safetensors",
    "training_state/scheduler_state.json",
    "training_state/training_step.json",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_file_inventory(ckpt_dir: str | Path) -> dict[str, str]:
    root = Path(ckpt_dir).expanduser().resolve()
    return {
        f.relative_to(root).as_posix(): sha256_file(f)
        for f in sorted(root.rglob("*"))
        if f.is_file() and not f.is_symlink()
    }


def save_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")


def resolve_last_checkpoint(checkpoints_dir: str | Path) -> Path:
    """Resolve ``checkpoints/last`` symlink or Windows fallback ``last_checkpoint.txt`` pointer."""
    root = Path(checkpoints_dir).expanduser().resolve()
    last_link = root / "last"
    if last_link.is_symlink() or last_link.is_dir():
        return last_link.resolve()
    pointer_file = root / "last_checkpoint.txt"
    if pointer_file.is_file():
        target_name = pointer_file.read_text(encoding="utf-8").strip()
        if not target_name or "/" in target_name or "\\" in target_name or ".." in target_name:
            raise ValueError(f"Invalid last_checkpoint.txt target: {target_name!r}")
        target = (root / target_name).resolve()
        if not target.is_relative_to(root) or not target.is_dir():
            raise FileNotFoundError(f"last_checkpoint.txt target missing or escaping {root}: {target_name!r}")
        return target
    raise FileNotFoundError(f"Neither checkpoints/last nor checkpoints/last_checkpoint.txt found under {root}")


def _write_last_checkpoint_pointer(checkpoints_dir: Path, target_name: str) -> str:
    """Create ``checkpoints/last`` symlink, falling back to ``last_checkpoint.txt`` on WinError 1314."""
    last_link = checkpoints_dir / "last"
    try:
        last_link.symlink_to(target_name)
        return "symlink"
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314 and exc.errno not in (1, 13, 38, 95):
            raise
        pointer = checkpoints_dir / "last_checkpoint.txt"
        pointer.write_text(f"{target_name}\n", encoding="utf-8")
        return "pointer_file"


def fork_diffusion_checkpoint_immutable(
    src_ckpt: str | Path,
    dst_run_dir: str | Path,
    *,
    step: int,
) -> dict[str, Any]:
    """Create a true non-hardlink copy of ``src_ckpt`` into a fresh ``dst_run_dir/checkpoints/<step>``.

    Updates ONLY ``pretrained_model/train_config.json["output_dir"]`` in the fork, verifies
    all other file SHA-256s match, verifies distinct inodes (zero hardlinks), verifies the
    source checkpoint remains untouched, and writes ``immutable_fork_receipt.json`` exclusively.
    """
    src = Path(src_ckpt).expanduser().resolve()
    dst_root = Path(dst_run_dir).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source Diffusion checkpoint not found: {src}")
    if dst_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing destination run dir: {dst_root}")

    src_inv = checkpoint_file_inventory(src)
    cfg_rel = "pretrained_model/train_config.json"
    if cfg_rel not in src_inv:
        raise ValueError(f"Source checkpoint missing {cfg_rel}: {src}")

    dst_ckpt = dst_root / "checkpoints" / f"{int(step):06d}"
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst_ckpt, symlinks=False)

    # Confirm zero hardlinks between source and destination.
    for rel in src_inv:
        if (src / rel).stat().st_ino == (dst_ckpt / rel).stat().st_ino:
            raise RuntimeError(f"Hardlink detected after immutable fork copy: {rel}")

    cfg_path = dst_ckpt / cfg_rel
    old_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    new_cfg = dict(old_cfg, output_dir=str(dst_root))
    cfg_path.write_text(json.dumps(new_cfg, indent=4) + "\n", encoding="utf-8")
    changed_keys = {k for k in set(old_cfg) | set(new_cfg) if old_cfg.get(k) != new_cfg.get(k)}
    if changed_keys != {"output_dir"}:
        raise RuntimeError(f"Unexpected train_config delta during fork: {sorted(changed_keys)}")

    dst_inv = checkpoint_file_inventory(dst_ckpt)
    changed_files = [k for k in src_inv if src_inv[k] != dst_inv.get(k)]
    if changed_files != [cfg_rel] or set(src_inv.keys()) != set(dst_inv.keys()):
        raise RuntimeError(f"Unexpected file changes during fork: {changed_files}")
    if checkpoint_file_inventory(src) != src_inv:
        raise RuntimeError("Source checkpoint mutated during fork!")

    last_pointer_mode = _write_last_checkpoint_pointer(dst_ckpt.parent, dst_ckpt.name)

    receipt = {
        "schema_version": "diffusion_immutable_fork_v1",
        "status": "pass",
        "step": int(step),
        "source_file_count": len(src_inv),
        "only_changed": [f"{cfg_rel}:output_dir"],
        "no_hardlinks": True,
        "source_immutable": True,
        "last_pointer_mode": last_pointer_mode,
        "source_sha256": src_inv,
        "branch_sha256": dst_inv,
    }
    save_json_exclusive(dst_root / "immutable_fork_receipt.json", receipt)
    return receipt


def verify_diffusion_checkpoint(
    ckpt_dir: str | Path,
    *,
    expected_step: int,
    expected_batch_size: int = 64,
    expected_tail_lr: float | None = None,
) -> dict[str, Any]:
    """Verify Diffusion checkpoint completeness, step/scheduler alignment, and optional tail LR."""
    ck = Path(ckpt_dir).expanduser().resolve()
    for rel in DIFFUSION_REQUIRED_CHECKPOINT_FILES:
        fp = ck / rel
        if not fp.is_file() or fp.stat().st_size <= 0:
            raise ValueError(f"Missing or empty Diffusion checkpoint file: {rel}")

    ts = json.loads((ck / "training_state" / "training_step.json").read_text(encoding="utf-8"))
    ss = json.loads((ck / "training_state" / "scheduler_state.json").read_text(encoding="utf-8"))
    if int(ts["step"]) != int(expected_step) or int(ss["last_epoch"]) != int(expected_step):
        raise ValueError(
            f"Step mismatch in {ck}: training_step={ts['step']}, last_epoch={ss['last_epoch']}, expected={expected_step}"
        )
    if int(ts.get("batch_size", expected_batch_size)) != int(expected_batch_size):
        raise ValueError(f"Batch size mismatch: {ts.get('batch_size')} != {expected_batch_size}")
    if expected_tail_lr is not None:
        got_lr = float(ss["_last_lr"][0])
        if abs(got_lr - float(expected_tail_lr)) > 1e-12:
            raise ValueError(f"Tail LR mismatch at step {expected_step}: {got_lr} != {expected_tail_lr}")

    return {
        "step": int(ts["step"]),
        "batch_size": int(ts.get("batch_size", expected_batch_size)),
        "last_lr": float(ss["_last_lr"][0]),
        "file_count": len(DIFFUSION_REQUIRED_CHECKPOINT_FILES),
    }


class GateStopSignal(Exception):
    """Controlled early stop after verifying a bounded Diffusion tail checkpoint."""


def is_bound_tail_multiplier(
    fn: Any,
    tail: DiffusionTailSchedule,
    captured: Any | None = None,
) -> bool:
    """Compare bound ``DiffusionTailSchedule.multiplier`` reliably across attribute accesses."""
    if captured is not None and fn is captured:
        return True
    return (
        getattr(fn, "__self__", None) is tail
        and getattr(fn, "__func__", None) is DiffusionTailSchedule.multiplier
    )


def build_diffusion_tail_hooks(
    *,
    original_make: Callable[..., Any],
    original_resume: Callable[..., Any],
    original_last: Callable[..., Any],
    expected_start_step: int,
    gate_stop_step: int | None,
    tail: DiffusionTailSchedule,
) -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    """Build testable ``lerobot_train`` hooks preserving the low-LR tail lambda across resume."""
    # Wrap in a plain function closure (NOT a bound method) so PyTorch LambdaLR.state_dict()
    # emits ``"lr_lambdas": [None]`` matching LeRobot v0.7.1's ``scheduler_state.json``.
    def tail_fn(step: int) -> float:
        return tail.multiplier(step)

    def _patched_make(cfg: Any, policy: Any) -> tuple[Any, Any]:
        opt, sch = original_make(cfg, policy)
        if sch is not None:
            getattr(sch, "scheduler", sch).lr_lambdas = [tail_fn]
        return opt, sch

    def _patched_resume(
        cfg: Any,
        accelerator: Any,
        policy: Any,
        optimizer: Any,
        scheduler: Any,
        ema: Any,
    ) -> Any:
        result = original_resume(cfg, accelerator, policy, optimizer, scheduler, ema)
        sch = getattr(scheduler, "scheduler", scheduler)
        if int(sch.last_epoch) != int(expected_start_step):
            raise RuntimeError(f"Resume last_epoch mismatch: {sch.last_epoch} != {expected_start_step}")
        expected_lr = tail.lr_at(expected_start_step)
        actual_lr = float(optimizer.param_groups[0]["lr"])
        if abs(actual_lr - expected_lr) > 1e-12:
            raise RuntimeError(f"Resume LR mismatch: {actual_lr} != {expected_lr}")
        lambdas = getattr(sch, "lr_lambdas", None)
        if not lambdas or not is_bound_tail_multiplier(lambdas[0], tail, tail_fn):
            raise RuntimeError("Tail LR lambda override was lost during resume")
        if ema is None:
            raise RuntimeError("Expected EMA state on Diffusion continuation resume")
        return result

    def _patched_checkpoint(ckpt_path: Path) -> Any:
        result = original_last(ckpt_path)
        ck = Path(ckpt_path)
        step = int(ck.name)
        if step > tail.start_step:
            ss = json.loads((ck / "training_state" / "scheduler_state.json").read_text(encoding="utf-8"))
            expected_lr = tail.lr_at(step)
            if abs(float(ss["_last_lr"][0]) - expected_lr) > 1e-12:
                raise RuntimeError(f"Saved tail LR mismatch at step {step}: {ss['_last_lr'][0]} != {expected_lr}")
            save_json_exclusive(
                ck / "CONTINUATION_LR_TAIL_RECEIPT.json",
                {
                    "schedule_id": tail.schedule_id,
                    "step": step,
                    "lr": float(ss["_last_lr"][0]),
                    "warmup_steps": tail.warmup_steps,
                    "peak_lr": tail.peak_lr,
                    "tail_end_step": tail.end_step,
                    "resume_requires_same_wrapper": True,
                },
            )
        if gate_stop_step is not None and step == int(gate_stop_step) and step < tail.end_step:
            verify_diffusion_checkpoint(
                ck, expected_step=step, expected_tail_lr=tail.lr_at(step)
            )
            raise GateStopSignal
        return result

    return _patched_make, _patched_resume, _patched_checkpoint


def verify_diffusion_tail_lr_cpu(schedule: DiffusionTailSchedule | None = None) -> dict[str, Any]:
    """Pure-CPU trajectory & resume continuity proof for ``DiffusionTailSchedule``."""
    sch = DiffusionTailSchedule() if schedule is None else schedule
    lrs = [sch.lr_at(step) for step in range(sch.start_step + 1, sch.end_step + 1)]
    if max(lrs) > sch.peak_lr + 1e-14:
        raise ValueError(f"Tail peak LR exceeded: {max(lrs)} > {sch.peak_lr}")
    if abs(sch.lr_at(sch.start_step)) > 1e-15 or abs(sch.lr_at(sch.end_step)) > 1e-15:
        raise ValueError("Tail schedule must be zero at start_step and end_step")
    if not all(a <= b + 1e-15 for a, b in zip(lrs[: sch.warmup_steps - 1], lrs[1 : sch.warmup_steps], strict=True)):
        raise ValueError("Tail warmup is not monotonically non-decreasing")
    decay = lrs[sch.warmup_steps - 1 :]
    if not all(b <= a + 1e-15 for a, b in zip(decay[:-1], decay[1:], strict=True)):
        raise ValueError("Tail decay is not monotonically non-increasing")

    samples = {
        str(s): round(sch.lr_at(s), 12)
        for s in (16000, 16001, 16500, 18000, 20000, 24000, 28000, 32000)
    }

    torch_verified = False
    native_wrapper_verified = False
    lerobot_loader_verified = False
    try:
        import tempfile
        import torch

        param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.Adam([param], lr=sch.base_lr)
        lambda_sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: sch.multiplier(step))
        lambda_sch.load_state_dict(
            {
                "base_lrs": [sch.base_lr],
                "last_epoch": sch.start_step,
                "_step_count": sch.start_step + 1,
                "_last_lr": [0.0],
                "lr_lambdas": [None],
            }
        )
        opt.param_groups[0]["lr"] = 0.0
        for step in range(sch.start_step + 1, sch.end_step + 1):
            opt.step()
            lambda_sch.step()
            if abs(float(opt.param_groups[0]["lr"]) - sch.lr_at(step)) > 1e-14:
                raise ValueError(f"PyTorch LambdaLR mismatch at step {step}")
        torch_verified = True

        # Exercise the actual native resume wrapper hooks (closure identity, state_dict schema, & LR continuity).
        def _fake_make(_cfg: Any, _policy: Any) -> tuple[Any, Any]:
            p = torch.nn.Parameter(torch.zeros(1))
            o = torch.optim.Adam([p], lr=sch.base_lr)
            s = torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lambda _epoch: 1.0)
            return o, s

        load_sched_fn = None
        try:
            from lerobot.optim.schedulers import load_scheduler_state as _lerobot_load_sched

            load_sched_fn = _lerobot_load_sched
        except ImportError:
            load_sched_fn = None

        def _fake_resume(_cfg: Any, _acc: Any, _pol: Any, o: Any, s: Any, _ema: Any) -> None:
            if load_sched_fn is not None:
                with tempfile.TemporaryDirectory() as td:
                    td_p = Path(td)
                    sd = dict(s.state_dict())
                    sd.update(
                        base_lrs=[sch.base_lr],
                        last_epoch=sch.start_step,
                        _step_count=sch.start_step + 1,
                        _last_lr=[0.0],
                        lr_lambdas=[None],
                    )
                    (td_p / "scheduler_state.json").write_text(json.dumps(sd), encoding="utf-8")
                    load_sched_fn(s, td_p)
                o.param_groups[0]["lr"] = float(s.get_last_lr()[0])
            else:
                s.load_state_dict(
                    {
                        "base_lrs": [sch.base_lr],
                        "last_epoch": sch.start_step,
                        "_step_count": sch.start_step + 1,
                        "_last_lr": [0.0],
                        "lr_lambdas": [None],
                    }
                )
                o.param_groups[0]["lr"] = 0.0

        p_make, p_resume, _p_ckpt = build_diffusion_tail_hooks(
            original_make=_fake_make,
            original_resume=_fake_resume,
            original_last=lambda _p: None,
            expected_start_step=sch.start_step,
            gate_stop_step=None,
            tail=sch,
        )
        w_opt, w_sch = p_make(None, None)
        if w_sch.state_dict()["lr_lambdas"] != [None]:
            raise ValueError(f"Expected LambdaLR state_dict lr_lambdas=[None], got {w_sch.state_dict()['lr_lambdas']!r}")
        p_resume(None, None, None, w_opt, w_sch, object())
        w_opt.step()
        w_sch.step()
        if abs(float(w_opt.param_groups[0]["lr"]) - sch.lr_at(sch.start_step + 1)) > 1e-14:
            raise ValueError("Native tail resume wrapper LR mismatch on first resumed step")
        lerobot_loader_verified = load_sched_fn is not None

        # Negative: clobbered lambda must fail closed inside _patched_resume.
        def _clobber_resume(_cfg: Any, _acc: Any, _pol: Any, o: Any, s: Any, _ema: Any) -> None:
            _fake_resume(_cfg, _acc, _pol, o, s, _ema)
            s.lr_lambdas = [lambda _epoch: 1.0]

        _cm, c_resume, _cc = build_diffusion_tail_hooks(
            original_make=_fake_make,
            original_resume=_clobber_resume,
            original_last=lambda _p: None,
            expected_start_step=sch.start_step,
            gate_stop_step=None,
            tail=sch,
        )
        c_opt, c_sch = _cm(None, None)
        clobber_caught = False
        try:
            c_resume(None, None, None, c_opt, c_sch, object())
        except RuntimeError as exc:
            clobber_caught = "lambda override was lost" in str(exc)
        if not clobber_caught:
            raise ValueError("Native tail resume wrapper failed to reject clobbered lr_lambdas")
        native_wrapper_verified = True
    except ImportError:
        torch_verified = False
        native_wrapper_verified = False
        lerobot_loader_verified = False

    return {
        "schema_version": "diffusion_tail_lr_proof_v1",
        "status": "PASS_CPU_TAIL_LR_PROOF",
        "schedule_id": sch.schedule_id,
        "start_step": sch.start_step,
        "end_step": sch.end_step,
        "warmup_steps": sch.warmup_steps,
        "peak_lr": sch.peak_lr,
        "mean_lr": sum(lrs) / len(lrs),
        "samples": samples,
        "torch_lambda_lr_verified": torch_verified,
        "native_resume_wrapper_verified": native_wrapper_verified,
        "lerobot_load_scheduler_state_verified": lerobot_loader_verified,
        "native_config_cosine_requires_explicit_wrapper": True,
    }


__all__ = [
    "DIFFUSION_REQUIRED_CHECKPOINT_FILES",
    "GateStopSignal",
    "build_diffusion_tail_hooks",
    "checkpoint_file_inventory",
    "fork_diffusion_checkpoint_immutable",
    "is_bound_tail_multiplier",
    "save_json_exclusive",
    "sha256_file",
    "verify_diffusion_checkpoint",
    "verify_diffusion_tail_lr_cpu",
]
