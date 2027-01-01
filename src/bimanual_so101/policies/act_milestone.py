"""Verified native LeRobot v0.7.1 ACT milestone training, checkpoint verification, and RNG guards.

Faithful portable port of the qualified ACT ``clean100`` milestone runner (51,573,644 params,
ResNet18 ``IMAGENET1K_V1``, H30/H8, ``drop_n_last_frames=29`` -> 79,627 complete windows,
constant AdamW ``lr=1e-5``, zero scheduler, zero EMA, zero ``action.delta_norm_12`` / 36D leakage).
Uses relative repository paths and explicit CLI/env overrides — zero hardcoded private paths.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_so101.core.paths import CLEAN100_SHA256_MANIFEST_JSON_PATH
from bimanual_so101.policies.act_recipe import (
    ACTION_FEATURE_KEY,
    IMAGE_FEATURE_KEYS,
    STATE_FEATURE_KEY,
    ACTClean100Recipe,
)
from bimanual_so101.sim.gpu_guard import DEFAULT_MAX_TOTAL_VRAM_MIB

ACT_MILESTONE_STAGES: tuple[tuple[int, int], ...] = (
    (0, 1000),
    (1000, 8000),
    (8000, 16000),
    (16000, 24000),
    (24000, 28000),
    (28000, 32000),
)
ACT_MILESTONE_TARGET_STEPS: tuple[int, ...] = (1000, 8000, 16000, 24000, 28000, 32000)
ACT_SELECTION_MILESTONES: tuple[int, ...] = (8000, 16000, 24000, 28000, 32000)
ACT_EXPECTED_ADAM_PARAM_STATES: int = 153
ACT_DEV4_SEEDS: tuple[int, ...] = (962100, 962101, 962000, 962001)
RESNET18_FILENAME = "resnet18-f37072fd.pth"
RESNET18_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
CLEAN100_SHA256_MANIFEST_SHA256 = "73a92981b7c1a3e047f0689e1cc613b5f6043783b150d43c72266560f48cf037"
CLEAN100_STATS_SHA256 = "11b88fce609410f1da03069aff3bbbeab75f77423c5dd4b215e145ea411bcc39"
CLEAN100_PARQUET_SHA256 = "d4541d50d4fa22001c4a3008efd3995909b7de63bb6a99d49953cf39b9e26077"
CLEAN100_FILE_COUNT = 306
CLEAN100_H30_WINDOW_COUNT = 79_627

ACT_CHECKPOINT_FILES: frozenset[str] = frozenset(
    {
        "pretrained_model/config.json",
        "pretrained_model/model.safetensors",
        "pretrained_model/policy_preprocessor.json",
        "pretrained_model/policy_preprocessor_step_3_normalizer_processor.safetensors",
        "pretrained_model/policy_postprocessor.json",
        "pretrained_model/policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        "training_state.pt",
        "rng_state.pt",
    }
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json_exclusive(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically using exclusive creation (``'x'``) to prevent silent overwrites."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")


def resolve_resnet18_cache_path(explicit: str | Path | None = None) -> Path:
    """Resolve local cached ImageNet ResNet18 checkpoint without downloading anything."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve()
    torch_home = os.environ.get("TORCH_HOME", "").strip()
    if torch_home:
        return (Path(torch_home).expanduser() / "hub" / "checkpoints" / RESNET18_FILENAME).resolve()
    return (Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / RESNET18_FILENAME).resolve()


def verify_resnet18_backbone_cache(backbone_path: str | Path | None = None) -> str:
    """Verify locally cached ``resnet18-f37072fd.pth`` (non-symlink) matches canonical SHA-256."""
    bb_path = resolve_resnet18_cache_path(backbone_path)
    _req(bb_path.is_file() and not bb_path.is_symlink(), f"Cached ResNet18 weights not found or symlinked: {bb_path} (offline run refuses download)")
    backbone_sha = sha256_file(bb_path)
    _req(backbone_sha == RESNET18_SHA256, f"ResNet18 backbone SHA mismatch: {backbone_sha} != {RESNET18_SHA256}")
    return backbone_sha


def verify_native_resnet18_backbone_cache(backbone_path: str | Path | None = None) -> str:
    """Verify the file actually used by TorchVision's torch.hub loader.

    An explicit --backbone-path alone is not a cache relocation instruction.
    The live caller must stage the pinned bytes in torch.hub.get_dir()/checkpoints.
    Never download or silently substitute weights.
    """
    import torch

    native = Path(torch.hub.get_dir()) / "checkpoints" / RESNET18_FILENAME
    if backbone_path is not None:
        verify_resnet18_backbone_cache(backbone_path)
    _req(native.is_file() and not native.is_symlink(), f"Pinned native Torch hub cache missing or symlinked: {native}; stage the exact verified file there before offline training")
    digest = sha256_file(native)
    _req(digest == RESNET18_SHA256, f"Native Torch hub ResNet18 SHA mismatch: {digest} != {RESNET18_SHA256}")
    return digest


def verify_clean100_dataset_and_backbone(
    dataset_dir: str | Path,
    *,
    sha256_manifest_path: str | Path | None = None,
    full_verify: bool = True,
    backbone_path: str | Path | None = None,
    verify_backbone: bool = True,
    exact_benchmark: bool = True,
    require_native_backbone_cache: bool = False,
) -> dict[str, Any]:
    """Fail-closed immutable dataset (canonical 306-file SHA-256 pin) and cached ResNet18 check."""
    ds_root = Path(dataset_dir).expanduser().resolve()
    manifest_p = (
        CLEAN100_SHA256_MANIFEST_JSON_PATH
        if sha256_manifest_path is None
        else Path(sha256_manifest_path).expanduser().resolve()
    )
    _req(ds_root.is_dir(), f"Dataset directory not found: {ds_root}")
    _req(manifest_p.is_file(), f"SHA-256 manifest not found: {manifest_p}")

    manifest_sha = sha256_file(manifest_p)
    manifest_map = json.loads(manifest_p.read_text(encoding="utf-8"))
    _req(isinstance(manifest_map, Mapping), "SHA-256 manifest must be a JSON object")

    stats_path = ds_root / "meta" / "stats.json"
    parquet_path = ds_root / "data" / "chunk-000" / "file-000.parquet"
    stats_sha: str | None = None
    parquet_sha: str | None = None

    if exact_benchmark:
        _req(full_verify, "Exact clean100 benchmark mode cannot skip full 306-file SHA-256 verification")
        _req(
            manifest_sha == CLEAN100_SHA256_MANIFEST_SHA256,
            f"Non-canonical clean100 sha256 manifest in exact benchmark mode: {manifest_sha} != {CLEAN100_SHA256_MANIFEST_SHA256}",
        )
        _req(
            len(manifest_map) == CLEAN100_FILE_COUNT,
            f"Expected {CLEAN100_FILE_COUNT} manifest entries, got {len(manifest_map)}",
        )
        _req(stats_path.is_file(), f"Missing stats.json: {stats_path}")
        _req(parquet_path.is_file(), f"Missing parquet shard: {parquet_path}")
        stats_sha = sha256_file(stats_path)
        parquet_sha = sha256_file(parquet_path)
        _req(stats_sha == CLEAN100_STATS_SHA256, f"clean100 stats.json SHA mismatch: {stats_sha}")
        _req(parquet_sha == CLEAN100_PARQUET_SHA256, f"clean100 parquet SHA mismatch: {parquet_sha}")
    else:
        _req(len(manifest_map) > 0, "Custom ablation manifest must be non-empty")
        if stats_path.is_file():
            stats_sha = sha256_file(stats_path)
        if parquet_path.is_file():
            parquet_sha = sha256_file(parquet_path)

    if full_verify:
        for rel, expected_sha in sorted(manifest_map.items()):
            fp = ds_root / rel
            _req(fp.is_file() and not fp.is_symlink(), f"Missing or symlinked dataset file: {rel}")
            actual = sha256_file(fp)
            _req(actual == str(expected_sha), f"Dataset SHA-256 mismatch for {rel}: {actual} != {expected_sha}")

    backbone_sha: str | None = None
    if verify_backbone:
        backbone_sha = (verify_native_resnet18_backbone_cache if require_native_backbone_cache else verify_resnet18_backbone_cache)(backbone_path)

    return {
        "benchmark_mode": "exact_clean100" if exact_benchmark else "custom_ablation",
        "exact_clean100_verified": bool(exact_benchmark and full_verify),
        "canonical_manifest_sha256_verified": bool(manifest_sha == CLEAN100_SHA256_MANIFEST_SHA256),
        "sha256_manifest_sha256": manifest_sha,
        "stats_sha256": stats_sha,
        "parquet_sha256": parquet_sha,
        "full_verified": bool(full_verify),
        "file_count": len(manifest_map),
        "backbone_verified": bool(verify_backbone),
        "native_backbone_cache_verified": bool(verify_backbone and require_native_backbone_cache),
        "backbone_sha256": backbone_sha,
    }


def build_deterministic_sample_order(ids: Sequence[int] | np.ndarray, count: int, *, seed: int = 1000) -> np.ndarray:
    """Deterministic multi-epoch permutation over complete H30 anchor IDs."""
    arr = np.asarray(ids, dtype=np.int64)
    _req(arr.ndim == 1 and len(arr) > 0, "Anchor IDs must be a non-empty 1D array")
    n = int(count)
    _req(n > 0, f"Sample count must be > 0, got {n}")
    rng = np.random.default_rng(int(seed))
    chunks: list[np.ndarray] = []
    while sum(len(c) for c in chunks) < n:
        chunks.append(rng.permutation(arr))
    return np.concatenate(chunks)[:n]


def ids_digest(ids: Sequence[int] | np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def capture_rng() -> dict[str, Any]:
    import torch

    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "kind": np_state[0],
            "keys": np_state[1].tolist(),
            "pos": int(np_state[2]),
            "gauss": int(np_state[3]),
            "cached": float(np_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: Mapping[str, Any]) -> None:
    import torch

    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n["kind"], np.asarray(n["keys"], dtype=np.uint32), n["pos"], n["gauss"], n["cached"]))
    torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda"):
        _req(len(state["torch_cuda"]) == torch.cuda.device_count(), "CUDA RNG device count mismatch")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def digest_rng(state: Mapping[str, Any]) -> str:
    serializable = {
        **state,
        "torch_cpu": state["torch_cpu"].tolist(),
        "torch_cuda": [t.tolist() for t in state.get("torch_cuda", [])],
    }
    return hashlib.sha256(json.dumps(serializable, sort_keys=True).encode("utf-8")).hexdigest()


def rng_probe() -> str:
    """Compute a deterministic next-draw digest without mutating any RNG stream."""
    import torch

    saved = capture_rng()
    try:
        cuda_sample = torch.rand(8, device="cuda:0").cpu().tolist() if saved["torch_cuda"] else []
        payload = [random.random(), float(np.random.random()), torch.rand(8).tolist(), cuda_sample]
        return hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()
    finally:
        restore_rng(saved)


def verify_act_checkpoint(
    ckpt_dir: str | Path,
    *,
    expected_step: int | None = None,
    expected_batch: int | None = None,
    expected_seed: int = 1000,
    allow_custom_step: bool = False,
) -> dict[str, Any]:
    """Fail-closed verifier checking receipt schema, exact 8-file set, no symlinks, and SHA-256s."""
    ck = Path(ckpt_dir).expanduser().resolve()
    receipt_p = ck / "checkpoint_receipt.json"
    _req(receipt_p.is_file() and not receipt_p.is_symlink(), f"Missing/symlinked checkpoint_receipt.json in {ck}")
    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    _req(rec.get("schema") == "act_native_milestone_checkpoint_v1", f"Invalid checkpoint schema: {rec.get('schema')!r}")
    _req(rec.get("status") == "complete", f"Checkpoint status is not 'complete': {rec.get('status')!r}")
    _req(rec.get("strict_reload_equal") is True, "Checkpoint lacks strict_reload_equal=True proof")
    step = int(rec["step"])
    batch = int(rec["batch"])
    if not allow_custom_step:
        _req(step in ACT_MILESTONE_TARGET_STEPS, f"Unexpected milestone step {step}; expected {ACT_MILESTONE_TARGET_STEPS}")
    _req(int(rec["sample_count"]) == step * batch, "sample_count != step * batch")
    _req(rec.get("scheduler") is None, "Unexpected LR scheduler on constant-LR ACT baseline")
    _req(int(rec["seed"]) == int(expected_seed), f"Seed mismatch: {rec['seed']} != {expected_seed}")
    if expected_step is not None:
        _req(step == int(expected_step), f"Checkpoint step mismatch: {step} != {expected_step}")
    if expected_batch is not None:
        _req(batch == int(expected_batch), f"Checkpoint batch mismatch: {batch} != {expected_batch}")

    actual_files = {f.relative_to(ck).as_posix() for f in ck.rglob("*") if f.is_file() or f.is_symlink()}
    _req(
        actual_files == (ACT_CHECKPOINT_FILES | {"checkpoint_receipt.json"}),
        f"Unexpected checkpoint file set: {sorted(actual_files)}",
    )
    recorded_files = rec.get("files", {})
    _req(set(recorded_files.keys()) == ACT_CHECKPOINT_FILES, "Receipt 'files' keys mismatch ACT_CHECKPOINT_FILES")
    for rel in sorted(ACT_CHECKPOINT_FILES):
        fp = ck / rel
        _req(not fp.is_symlink(), f"Symlink forbidden inside ACT checkpoint: {rel}")
        actual_sha = sha256_file(fp)
        _req(actual_sha == str(recorded_files[rel]), f"Checkpoint SHA-256 mismatch for {rel}: {actual_sha}")
    return rec


def verify_act_optimizer_state(
    opt_state_dict: Mapping[str, Any],
    *,
    expected_step: int,
    expected_param_states: int = ACT_EXPECTED_ADAM_PARAM_STATES,
) -> dict[str, Any]:
    """Verify exact AdamW parameter-state count, per-state step count, and finite moments."""
    state = opt_state_dict.get("state")
    _req(isinstance(state, Mapping), "Optimizer state_dict missing 'state' mapping")
    _req(
        len(state) == int(expected_param_states),
        f"Adam optimizer parameter state count mismatch: {len(state)} != {expected_param_states}",
    )
    exp_step = int(expected_step)
    for param_id, entry in state.items():
        _req(isinstance(entry, Mapping) and "step" in entry, f"Missing Adam step for param {param_id}")
        raw_step = entry["step"]
        step_val = int(raw_step.item()) if hasattr(raw_step, "item") else int(raw_step)
        _req(step_val == exp_step, f"Adam step mismatch for param {param_id}: {step_val} != {exp_step}")
        for moment_key in ("exp_avg", "exp_avg_sq"):
            if moment_key in entry:
                mom = entry[moment_key]
                if hasattr(mom, "isfinite"):
                    is_fin = bool(mom.isfinite().all())
                else:
                    is_fin = bool(np.isfinite(np.asarray(mom, dtype=np.float64)).all())
                _req(is_fin, f"Non-finite Adam moment {moment_key} for param {param_id}")
    return {
        "optimizer_states": len(state),
        "every_adam_step": exp_step,
        "finite_moments": True,
    }


def verify_act_checkpoint_resume_state_cpu(
    ckpt_dir: str | Path,
    *,
    expected_step: int,
    expected_batch: int = 8,
    expected_seed: int = 1000,
    expected_param_states: int = ACT_EXPECTED_ADAM_PARAM_STATES,
    allow_custom_step: bool = False,
) -> dict[str, Any]:
    """CPU-only resume integrity check verifying 8 files, Adam153 steps/moments, and RNG digest."""
    import torch

    rec = verify_act_checkpoint(
        ckpt_dir,
        expected_step=expected_step,
        expected_batch=expected_batch,
        expected_seed=expected_seed,
        allow_custom_step=allow_custom_step,
    )
    ck = Path(ckpt_dir).expanduser().resolve()
    st = torch.load(ck / "training_state.pt", map_location="cpu", weights_only=True)
    _req(
        int(st["step"]) == int(expected_step)
        and int(st["sample_count"]) == int(expected_step) * int(expected_batch)
        and st.get("scheduler") is None,
        "Optimizer resume position mismatch in training_state.pt",
    )
    opt_info = verify_act_optimizer_state(
        st["optimizer"],
        expected_step=int(expected_step),
        expected_param_states=int(expected_param_states),
    )
    rng_loaded = torch.load(ck / "rng_state.pt", map_location="cpu", weights_only=True)
    rng_sha = digest_rng(rng_loaded)
    _req(rng_sha == rec["rng_digest"], f"RNG digest mismatch in rng_state.pt: {rng_sha} != {rec['rng_digest']}")
    return {
        "step": int(expected_step),
        "sample_count": int(expected_step) * int(expected_batch),
        **opt_info,
        "saved_rng_digest": rng_sha,
        "cuda_rng_tensors": len(rng_loaded.get("torch_cuda", [])),
        "gpu_touched": False,
    }


def rank_act_dev4_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    """Predeclared ACT dev4 ranking tuple (primary: RW1650+retreat, secondary: strict1050)."""
    _req(len(rows) == len(ACT_DEV4_SEEDS), f"Expected {len(ACT_DEV4_SEEDS)} dev4 rows, got {len(rows)}")
    _req(
        tuple(int(r["seed"]) for r in rows) == ACT_DEV4_SEEDS,
        f"Exact dev4 seed order mismatch: {tuple(int(r['seed']) for r in rows)} != {ACT_DEV4_SEEDS}",
    )
    for r in rows:
        _req(
            isinstance(r.get("real_world_passed"), bool)
            and isinstance(r.get("retreat_bonus"), bool)
            and isinstance(r.get("strict_passed"), bool),
            "Canonical boolean score flags missing in dev4 row",
        )
        _req(not r["retreat_bonus"] or r["real_world_passed"], "retreat_bonus without real_world_passed is invalid")
        rw_stages = r.get("rw_stages") or {}
        _req(
            r["retreat_bonus"] == bool(r["real_world_passed"] and rw_stages.get("retreat_bonus", False)),
            "Canonical retreat_bonus flag mismatch against rw_stages",
        )
    rw_retreat = sum(1 for r in rows if r["real_world_passed"] and r["retreat_bonus"])
    strict = sum(1 for r in rows if r["strict_passed"])
    rw = sum(1 for r in rows if r["real_world_passed"])
    rs = {
        k: sum(1 for r in rows if bool((r.get("rw_stages") or {}).get(k, False)))
        for k in ("basket_settled", "handover", "lift", "pickup")
    }
    st = {
        k: sum(1 for r in rows if bool((r.get("strict_stages") or {}).get(k, False)))
        for k in ("placement", "handover", "lift", "pickup")
    }
    guards = sum(1 for r in rows if r.get("guard_failure") is not None)
    return (
        rw_retreat,
        strict,
        rw,
        rs["basket_settled"],
        rs["handover"],
        rs["lift"],
        rs["pickup"],
        st["placement"],
        st["handover"],
        st["lift"],
        st["pickup"],
        -guards,
    )


def validate_act_selection_candidate(
    owner_path: str | Path,
    prefix_path: str | Path,
    prefix_exit_path: str | Path,
    dev4_path_or_dash: str | Path,
    dev4_exit_path_or_dash: str | Path,
    *,
    verify_checkpoint_files: bool = True,
) -> dict[str, Any]:
    """Validate one ACT 32K multistage candidate's lineage, prefix, and optional dev4 receipts."""
    owner_p, prefix_p, ex_p = Path(owner_path), Path(prefix_path), Path(prefix_exit_path)
    o = json.loads(owner_p.read_text(encoding="utf-8"))
    p = json.loads(prefix_p.read_text(encoding="utf-8"))
    e = json.loads(ex_p.read_text(encoding="utf-8"))
    owner_sha = sha256_file(owner_p)
    prefix_sha = sha256_file(prefix_p)
    ex_sha = sha256_file(ex_p)

    _req(
        o.get("status") == "pass"
        and int(o.get("phase_exit", -1)) == 0
        and o.get("cleanup_completed") is True
        and float(o.get("after_vram_mib", 1e9)) < 4096.0
        and int(o.get("target", -1)) in ACT_SELECTION_MILESTONES,
        "Invalid ACT training owner receipt",
    )
    if verify_checkpoint_files:
        # Local evidence may be relocated without modifying the original receipt bytes.
        # The qualified native owner writes checkpoints/<six-digit step> beside its receipt.
        ck = owner_p.parent / "checkpoints" / f"{int(o['target']):06d}"
        _req(not ck.is_symlink() and ck.is_dir(), "Missing sibling qualified checkpoint")
        ckrec = verify_act_checkpoint(ck, expected_step=int(o["target"]), expected_batch=8)
        source = ckrec.get("source") or {}
        # Historical native receipts store exact file digests in a nested map keyed by local
        # paths; use only values, never disclose/require those original host paths.
        legacy_digests = set((source.get("source") or {}).values())
        required_digests = {CLEAN100_SHA256_MANIFEST_SHA256, CLEAN100_STATS_SHA256, CLEAN100_PARQUET_SHA256}
        exact_modern = (
            ckrec.get("benchmark_mode") == "exact_clean100"
            and ckrec.get("exact_clean100_verified") is True
            and source.get("canonical_manifest_sha256_verified") is True
            and source.get("sha256_manifest_sha256") == CLEAN100_SHA256_MANIFEST_SHA256
            and source.get("stats_sha256") == CLEAN100_STATS_SHA256
            and source.get("parquet_sha256") == CLEAN100_PARQUET_SHA256
            and source.get("file_count") == CLEAN100_FILE_COUNT
        )
        exact_legacy = (
            ckrec.get("benchmark_mode") is None
            and required_digests <= legacy_digests
            and source.get("count") == CLEAN100_FILE_COUNT
        )
        _req(not o.get("non_comparable_to_clean100_benchmark", False)
             and source.get("full_verified") is True
             and source.get("backbone_sha256") == RESNET18_SHA256
             and int(ckrec.get("workers", -1)) == 8
             and (exact_modern or exact_legacy),
             "Official ACT selection requires exact clean100 source and fixed native R18/B8/8 workers")
        ck_sha = sha256_file(ck / "checkpoint_receipt.json")
    else:
        ck_sha = str(o["checkpoint_receipt_sha"])

    _req(
        o.get("checkpoint_receipt_sha") == ck_sha
        and p.get("checkpoint_receipt_sha") == ck_sha
        and p.get("owner_sha") == owner_sha
        and p.get("schema") == "act_native_prefix_v1"
        and p.get("status") in ("prefix_pass", "policy_terminal")
        and p.get("cleanup_completed") is True
        and p.get("native_reset_verified") is True
        and p.get("no_step_proof") is True
        and p.get("vram_guard", {}).get("breached") is False,
        "Invalid ACT prefix lineage receipt",
    )
    _req(
        e.get("receipt_sha") == prefix_sha
        and e.get("cleanup_completed") is True
        and float(e.get("after_vram_mib", 1e9)) < 4096.0
        and e.get("evaluator_sha") == p.get("runner_sha"),
        "Invalid ACT prefix exit receipt",
    )
    cand: dict[str, Any] = {
        "step": int(o["target"]),
        "owner_sha": owner_sha,
        "checkpoint_sha": ck_sha,
        "prefix_sha": prefix_sha,
        "prefix_exit_sha": ex_sha,
        "prefix_status": p["status"],
        "dev_rank": None,
    }
    dev_s = str(dev4_path_or_dash)
    dev_ex_s = str(dev4_exit_path_or_dash)
    if p["status"] == "policy_terminal":
        _req(
            int(e.get("exit_code", -1)) == 4
            and e.get("status") == "policy_terminal"
            and dev_s == "-"
            and dev_ex_s == "-"
            and bool(p.get("terminal_control")),
            "policy_terminal candidate must omit dev4 receipts and carry terminal_control",
        )
    else:
        _req(
            int(e.get("exit_code", -1)) == 0
            and e.get("status") == "pass"
            and dev_s != "-"
            and dev_ex_s != "-",
            "Passed prefix requires complete dev4 and dev4 exit receipts",
        )
        dev_p, dev_ex_p = Path(dev_s), Path(dev_ex_s)
        d = json.loads(dev_p.read_text(encoding="utf-8"))
        de = json.loads(dev_ex_p.read_text(encoding="utf-8"))
        dev_sha = sha256_file(dev_p)
        _req(
            d.get("schema") == "act_native_dev4_v1"
            and d.get("status") == "completed"
            and int(d.get("total", -1)) == 4
            and d.get("checkpoint_receipt_sha") == ck_sha
            and d.get("owner_sha") == owner_sha
            and d.get("cleanup_completed") is True
            and d.get("vram_guard", {}).get("breached") is False
            and de.get("status") == "pass"
            and int(de.get("exit_code", -1)) == 0
            and de.get("cleanup_completed") is True
            and float(de.get("after_vram_mib", 1e9)) < 4096.0
            and de.get("receipt_sha") == dev_sha,
            "Invalid ACT dev4 evaluation receipt lineage",
        )
        cand["dev_sha"] = dev_sha
        cand["dev_exit_sha"] = sha256_file(dev_ex_p)
        cand["dev_rank"] = list(rank_act_dev4_rows(d["results"]))
    return cand


def choose_act_locked40_candidate(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Select best milestone from all 5 scheduled checkpoints (earlier step breaks exact ties)."""
    _req(
        tuple(sorted(int(c["step"]) for c in candidates)) == ACT_SELECTION_MILESTONES,
        f"All scheduled milestones {ACT_SELECTION_MILESTONES} must be accounted exactly once",
    )
    scored = [dict(c) for c in candidates if c.get("dev_rank") is not None]
    scored.sort(key=lambda c: (tuple(c["dev_rank"]), -int(c["step"])), reverse=True)
    if not scored or not any(scored[0]["dev_rank"][:-1]):
        return None
    return scored[0]


def select_act_locked40_plan(
    candidate_groups: Sequence[Sequence[str | Path]],
    *,
    output_path: str | Path | None = None,
    verify_checkpoint_files: bool = True,
    evidence_root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate 5 ACT milestones (8/16/24/28/32K) and emit the locked40 selection plan JSON."""
    cs = [
        validate_act_selection_candidate(*group, verify_checkpoint_files=verify_checkpoint_files)
        for group in candidate_groups
    ]
    best = choose_act_locked40_candidate(cs)
    # Portable metadata: paths relative to a caller-supplied local evidence root, never absolute.
    # Synthetic/skip-hash selections remain explicitly diagnostic and are refused by official eval.
    relative_groups: list[list[str]] = []
    if verify_checkpoint_files:
        _req(evidence_root is not None, "Official selection requires an explicit local evidence root")
        root = Path(evidence_root).resolve(strict=True)
        for group in candidate_groups:
            relative_groups.append([
                "-" if str(x) == "-" else Path(x).resolve(strict=True).relative_to(root).as_posix()
                for x in group
            ])
    res: dict[str, Any] = {
        "schema": "act_multistage_locked40_selection_v1",
        "status": "selected" if best is not None else "hold_no_meaningful_dev_progress",
        "locked40_untouched_at_selection": True,
        "checkpoint_files_verified": bool(verify_checkpoint_files),
        "diagnostic_only": not bool(verify_checkpoint_files),
        "candidate_paths_relative_to_evidence_root": relative_groups,
        "selector_source_sha256": sha256_file(Path(__file__)),
        "primary_metric": "RW1650 basket settled AND retreat_bonus",
        "secondary_metric": "strict1050",
        "ranking_rule": (
            "RW1650 with retreat, strict1050, RW basket-only-inclusive, "
            "RW basket/handover/lift/pickup, strict placement/handover/lift/pickup, "
            "fewer guards, earlier step on exact tie"
        ),
        "milestones": cs,
        "selected_step": best["step"] if best is not None else None,
        "selected_checkpoint_sha": best["checkpoint_sha"] if best is not None else None,
        "selected_owner_sha": best["owner_sha"] if best is not None else None,
    }
    if output_path is not None:
        save_json_exclusive(output_path, res)
    return res


def validate_act_locked40_binding(
    selection_path: str | Path,
    *,
    evidence_root: str | Path,
    policy_path: str | Path,
    expected_selection_sha: str,
) -> dict[str, Any]:
    """Reconstruct official selection from all five local receipts and actual checkpoint bytes.
    Skip-checkpoint-hash diagnostics cannot enter this path. No local absolute path is returned.
    """
    selection_p = Path(selection_path)
    _req(sha256_file(selection_p) == expected_selection_sha, "ACT selection file SHA mismatch")
    sel = json.loads(selection_p.read_text(encoding="utf-8"))
    _req(sel.get("schema") == "act_multistage_locked40_selection_v1"
         and sel.get("status") == "selected"
         and sel.get("checkpoint_files_verified") is True
         and sel.get("diagnostic_only") is False
         and sel.get("locked40_untouched_at_selection") is True
         and sel.get("selector_source_sha256") == sha256_file(Path(__file__)),
         "Official ACT locked40 requires non-diagnostic full checkpoint verification")
    root = Path(evidence_root).resolve(strict=True)
    groups = sel.get("candidate_paths_relative_to_evidence_root")
    _req(isinstance(groups, list) and len(groups) == 5, "Missing portable candidate groups")
    actual_groups = []
    for group in groups:
        _req(isinstance(group, list) and len(group) == 5, "Invalid candidate group")
        actual_group = []
        for rel in group:
            if rel == "-":
                actual_group.append("-")
                continue
            p = Path(rel)
            _req(not p.is_absolute() and ".." not in p.parts, "Nonportable evidence path")
            resolved = (root / p).resolve(strict=True)
            resolved.relative_to(root)
            actual_group.append(resolved)
        actual_groups.append(actual_group)
    rebuilt = select_act_locked40_plan(actual_groups, evidence_root=root)
    _req(rebuilt == sel, "ACT selection no longer reconstructs from exact local evidence")
    chosen = next(g for g, c in zip(actual_groups, rebuilt["milestones"]) if c["step"] == rebuilt["selected_step"])
    selected_ck = Path(chosen[0]).parent / "checkpoints" / f"{rebuilt['selected_step']:06d}"
    _req(Path(policy_path).resolve(strict=True) == (selected_ck / "pretrained_model").resolve(strict=True),
         "ACT locked40 model must be exactly selected native pretrained_model")
    return {"selection_sha256": expected_selection_sha, "selected_step": rebuilt["selected_step"],
            "selected_checkpoint_sha256": rebuilt["selected_checkpoint_sha"],
            "selected_owner_sha256": rebuilt["selected_owner_sha"],
            "checkpoint_files_reverified": True, "diagnostic_only": False}



def run_act_milestone_worker(
    *,
    dataset_dir: Path,
    output_dir: Path,
    sha256_manifest_path: Path | None,
    batch_size: int,
    workers: int,
    start_step: int,
    target_step: int,
    resume_dir: Path | None,
    seed: int,
    idle_mib: float,
    max_total_vram_mib: float = DEFAULT_MAX_TOTAL_VRAM_MIB,
    allow_custom_steps: bool = False,
    backbone_path: Path | None = None,
    exact_benchmark: bool = True,
) -> dict[str, Any]:
    """Owned offline GPU worker for exact verified native ACT milestone training/resume."""
    from bimanual_so101.core.ownership import check_canonical_owner_pid

    owner_ok, owner_diag = check_canonical_owner_pid("ACT_OWNER_PID")
    _req(owner_ok, f"ACT worker requires owning parent PID (ACT_OWNER_PID): {json.dumps(owner_diag, sort_keys=True)}")
    _req(os.environ.get("CUDA_VISIBLE_DEVICES") != "", "ACT worker refuses empty CUDA_VISIBLE_DEVICES")
    _req(
        os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
        "ACT worker requires HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1",
    )
    if not allow_custom_steps:
        _req((int(start_step), int(target_step)) in ACT_MILESTONE_STAGES, f"Invalid ACT milestone {(start_step, target_step)}")
    _req(int(target_step) > int(start_step) >= 0, "target_step must be > start_step >= 0")

    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.datasets.factory import IMAGENET_STATS
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from torch.utils.data import DataLoader

    from bimanual_so101.policies.act_adaptive import project_act_dataset_batch
    from bimanual_so101.policies.act_recipe import FORBIDDEN_LEAK_FEATURES

    _req(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 unavailable")
    src = verify_clean100_dataset_and_backbone(
        dataset_dir,
        sha256_manifest_path=sha256_manifest_path,
        full_verify=True,
        backbone_path=backbone_path,
        verify_backbone=True,
        require_native_backbone_cache=True,
        exact_benchmark=exact_benchmark,
    )

    recipe = ACTClean100Recipe()
    torch.set_num_threads(2)
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))

    cfg = ACTConfig(
        device="cuda:0",
        push_to_hub=False,
        chunk_size=recipe.chunk_size,
        n_action_steps=recipe.n_action_steps,
        vision_backbone=recipe.vision_backbone,
        pretrained_backbone_weights=recipe.pretrained_backbone_weights,
        temporal_ensemble_coeff=recipe.temporal_ensemble_coeff,
        input_features={
            **{k: PolicyFeature(FeatureType.VISUAL, (3, 480, 480)) for k in IMAGE_FEATURE_KEYS},
            STATE_FEATURE_KEY: PolicyFeature(FeatureType.STATE, (12,)),
        },
        output_features={ACTION_FEATURE_KEY: PolicyFeature(FeatureType.ACTION, (12,))},
    )
    cfg.validate_features()
    recipe.validate_whitelist(set(cfg.input_features), set(cfg.output_features))

    ds = LeRobotDataset(
        "local/clean100",
        root=dataset_dir,
        delta_timestamps={ACTION_FEATURE_KEY: [i / float(recipe.fps) for i in range(recipe.chunk_size)]},
        video_backend=recipe.video_backend,
        return_uint8=True,
    )
    sampler = EpisodeAwareSampler(
        ds.meta.episodes["dataset_from_index"],
        ds.meta.episodes["dataset_to_index"],
        drop_n_last_frames=recipe.drop_n_last_frames,
        shuffle=False,
    )
    ids = np.asarray(sampler.indices, dtype=np.int64)
    _req(len(ids) == CLEAN100_H30_WINDOW_COUNT and int(ids[0]) == 0, f"Unexpected H30 window count: {len(ids)}")

    stats0 = json.loads((Path(dataset_dir) / "meta" / "stats.json").read_text(encoding="utf-8"))
    stats = {
        k: {fk: torch.tensor(fv) for fk, fv in stats0[k].items()}
        for k in (*IMAGE_FEATURE_KEYS, STATE_FEATURE_KEY, ACTION_FEATURE_KEY)
    }
    for k in IMAGE_FEATURE_KEYS:
        for field, val in IMAGENET_STATS.items():
            stats[k][field] = torch.tensor(val, dtype=torch.float32)

    rows = build_deterministic_sample_order(ids, int(target_step) * int(batch_size) + int(batch_size), seed=int(seed))
    local_rows = rows[int(start_step) * int(batch_size) : int(target_step) * int(batch_size)]
    g = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        sampler=local_rows.tolist(),
        num_workers=int(workers),
        persistent_workers=False,
        prefetch_factor=1,
        generator=g,
    )
    it = iter(loader)

    if int(start_step) > 0:
        _req(resume_dir is not None, "--resume is required when start_step > 0")
        old = verify_act_checkpoint(
            resume_dir,
            expected_step=int(start_step),
            expected_batch=int(batch_size),
            expected_seed=int(seed),
            allow_custom_step=allow_custom_steps,
        )
        _req(old["next_ids"] == local_rows[: int(batch_size)].tolist(), "Resume next_ids mismatch")
        model = ACTPolicy.from_pretrained(
            Path(resume_dir) / "pretrained_model", config=cfg, local_files_only=True, strict=True
        ).to("cuda:0")
        pre, post = make_pre_post_processors(cfg, pretrained_path=Path(resume_dir) / "pretrained_model")
    else:
        _req(resume_dir is None, "Fresh ACT milestone (start=0) cannot pass --resume")
        model = ACTPolicy(cfg).to("cuda:0")
        pre, post = make_act_pre_post_processors(cfg, stats)

    opt = cfg.get_optimizer_preset().build(model.get_optim_params())
    _req(cfg.get_scheduler_preset() is None, "Unexpected LR scheduler on stock ACT baseline")
    if int(start_step) > 0:
        assert resume_dir is not None
        st = torch.load(Path(resume_dir) / "training_state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(st["optimizer"])
        _req(
            int(st["step"]) == int(start_step)
            and int(st["sample_count"]) == int(start_step) * int(batch_size)
            and st["scheduler"] is None,
            "Optimizer resume position mismatch",
        )
        verify_act_optimizer_state(st["optimizer"], expected_step=int(start_step))
        rng_loaded = torch.load(Path(resume_dir) / "rng_state.pt", map_location="cpu", weights_only=True)
        _req(digest_rng(rng_loaded) == old["rng_digest"], "RNG digest mismatch on resume")
        restore_rng(rng_loaded)
        _req(rng_probe() == old["next_rng_probe"], "RNG next-draw probe mismatch on resume")
        del st, rng_loaded

    tracked = model.model.action_head.weight.detach().cpu().clone()
    model.train()
    metrics: list[dict[str, Any]] = []
    probe: dict[str, Any] | None = None
    t0 = time.monotonic()
    try:
        for step, batch in enumerate(it, int(start_step) + 1):
            expected = local_rows[(step - int(start_step) - 1) * int(batch_size) : (step - int(start_step)) * int(batch_size)]
            _req(np.array_equal(np.asarray(batch["index"]), expected), f"Batch anchor order mismatch at step {step}")
            _req(
                all(batch[k].dtype == torch.uint8 and tuple(batch[k].shape[1:]) == (3, 480, 480) for k in IMAGE_FEATURE_KEYS),
                "RGB uint8 (3,480,480) contract mismatch",
            )
            _req(
                tuple(batch[ACTION_FEATURE_KEY].shape[1:]) == (30, 12) and not bool(batch["action_is_pad"].any()),
                "Incomplete or padded H30 action target",
            )
            packed_proj, _ = project_act_dataset_batch(batch)
            for fk in FORBIDDEN_LEAK_FEATURES:
                _req(fk not in packed_proj, f"Forbidden key leaked into ACT milestone batch: {fk}")
            packed = {
                **{k: packed_proj[k].float() / 255.0 for k in IMAGE_FEATURE_KEYS},
                STATE_FEATURE_KEY: packed_proj[STATE_FEATURE_KEY],
                ACTION_FEATURE_KEY: packed_proj[ACTION_FEATURE_KEY],
                "action_is_pad": packed_proj["action_is_pad"],
            }
            x = pre(packed)
            for fk in FORBIDDEN_LEAK_FEATURES:
                _req(fk not in x, f"Forbidden key leaked into preprocessed ACT milestone batch: {fk}")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _logs = model(x)
            _req(bool(torch.isfinite(loss)), f"Non-finite ACT loss at step {step}")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.get_optimizer_preset().grad_clip_norm, error_if_nonfinite=True
            )
            _req(float(gn) > 0.0, f"Zero gradient norm at step {step}")
            opt.step()
            torch.cuda.synchronize()
            _req(
                torch.cuda.max_memory_reserved() / (1024.0 * 1024.0) + float(idle_mib) <= float(max_total_vram_mib),
                "Reserved VRAM cap exceeded",
            )
            metrics.append(
                {
                    "update": step,
                    "sample_count": step * int(batch_size),
                    "loss": float(loss.detach()),
                    "grad_norm": float(gn),
                    "elapsed_s": time.monotonic() - t0,
                }
            )
            if step == int(start_step) + 1 or step % 25 == 0 or step == int(target_step):
                print(json.dumps(metrics[-1]), flush=True)
            if step == int(target_step):
                probe = {k: v[:1].detach() for k, v in x.items() if k in (*IMAGE_FEATURE_KEYS, STATE_FEATURE_KEY)}
                break
    finally:
        it._shutdown_workers()

    _req(len(metrics) == int(target_step) - int(start_step), "Incomplete optimizer update count")
    _req(float((model.model.action_head.weight.detach().cpu() - tracked).abs().max()) > 0.0, "Zero action_head movement")
    final_opt_info = verify_act_optimizer_state(opt.state_dict(), expected_step=int(target_step))
    assert probe is not None

    rng = capture_rng()
    rng_sha = digest_rng(rng)
    next_probe = rng_probe()
    _req(digest_rng(capture_rng()) == rng_sha, "RNG probe mutated stream")

    out_root = Path(output_dir).expanduser().resolve()
    ckpt_dir = out_root / "checkpoints" / f"{int(target_step):06d}"
    tmp_dir = ckpt_dir.with_name("." + ckpt_dir.name + ".partial")
    _req(not ckpt_dir.exists() and not tmp_dir.exists(), f"Refusing overwrite of checkpoint path: {ckpt_dir}")
    pretrained = tmp_dir / "pretrained_model"
    pretrained.mkdir(parents=True)

    model.eval()
    with torch.no_grad():
        pred = post(model.predict_action_chunk(probe).float()).cpu()
    model.save_pretrained(pretrained)
    pre.save_pretrained(pretrained, config_filename="policy_preprocessor.json")
    post.save_pretrained(pretrained, config_filename="policy_postprocessor.json")
    torch.save(
        {
            "optimizer": opt.state_dict(),
            "scheduler": None,
            "step": int(target_step),
            "sample_count": int(target_step) * int(batch_size),
        },
        tmp_dir / "training_state.pt",
    )
    torch.save(rng, tmp_dir / "rng_state.pt")
    del model, opt
    torch.cuda.empty_cache()

    reloaded = ACTPolicy.from_pretrained(pretrained, config=cfg, local_files_only=True, strict=True).to("cuda:0").eval()
    _pre2, post2 = make_pre_post_processors(cfg, pretrained_path=pretrained)
    with torch.no_grad():
        after = post2(reloaded.predict_action_chunk(probe).float()).cpu()
    _req(
        torch.equal(pred, after) and tuple(pred.shape) == (1, 30, 12) and bool(torch.isfinite(pred).all()),
        "Strict native reload prediction mismatch",
    )

    files = {f.relative_to(tmp_dir).as_posix(): sha256_file(f) for f in sorted(tmp_dir.rglob("*")) if f.is_file()}
    _req(set(files.keys()) == ACT_CHECKPOINT_FILES, f"Unexpected saved files: {sorted(files)}")
    next_ids = rows[int(target_step) * int(batch_size) :].tolist()
    ckpt_receipt = {
        "schema": "act_native_milestone_checkpoint_v1",
        "status": "complete",
        "step": int(target_step),
        "batch": int(batch_size),
        "workers": int(workers),
        "sample_count": int(target_step) * int(batch_size),
        "seed": int(seed),
        "benchmark_mode": "exact_clean100" if exact_benchmark else "custom_ablation",
        "exact_clean100_verified": bool(exact_benchmark),
        "source": src,
        "scheduler": None,
        "actual_adam_parameter_states": final_opt_info["optimizer_states"],
        "actual_adam_step": final_opt_info["every_adam_step"],
        "next_ids": next_ids,
        "next_ids_sha": ids_digest(next_ids),
        "rng_digest": rng_sha,
        "next_rng_probe": next_probe,
        "files": files,
        "strict_reload_equal": True,
    }
    save_json_exclusive(tmp_dir / "checkpoint_receipt.json", ckpt_receipt)
    os.replace(tmp_dir, ckpt_dir)
    verify_act_checkpoint(
        ckpt_dir,
        expected_step=int(target_step),
        expected_batch=int(batch_size),
        expected_seed=int(seed),
        allow_custom_step=allow_custom_steps,
    )

    phase_receipt = {
        "schema": "act_native_milestone_phase_v1",
        "status": "pass",
        "start": int(start_step),
        "target": int(target_step),
        "batch": int(batch_size),
        "workers": int(workers),
        "sample_count": int(target_step) * int(batch_size),
        "sample_order_sha": ids_digest(local_rows),
        "metrics": metrics,
        "checkpoint": str(ckpt_dir),
        "checkpoint_receipt_sha": sha256_file(ckpt_dir / "checkpoint_receipt.json"),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024.0 * 1024.0),
        "resume_rng_verified": bool(int(start_step) > 0),
        "benchmark_mode": "exact_clean100" if exact_benchmark else "custom_ablation",
        "exact_clean100_verified": bool(exact_benchmark),
        "actual_adam_parameter_states": final_opt_info["optimizer_states"],
        "actual_adam_step": final_opt_info["every_adam_step"],
        "policy_score": None,
    }
    save_json_exclusive(out_root / "phase_receipt.json", phase_receipt)
    return phase_receipt


__all__ = [
    "ACT_CHECKPOINT_FILES",
    "ACT_DEV4_SEEDS",
    "ACT_EXPECTED_ADAM_PARAM_STATES",
    "ACT_MILESTONE_STAGES",
    "ACT_MILESTONE_TARGET_STEPS",
    "ACT_SELECTION_MILESTONES",
    "CLEAN100_FILE_COUNT",
    "CLEAN100_H30_WINDOW_COUNT",
    "CLEAN100_PARQUET_SHA256",
    "CLEAN100_SHA256_MANIFEST_SHA256",
    "CLEAN100_STATS_SHA256",
    "RESNET18_FILENAME",
    "RESNET18_SHA256",
    "build_deterministic_sample_order",
    "capture_rng",
    "choose_act_locked40_candidate",
    "digest_rng",
    "ids_digest",
    "rank_act_dev4_rows",
    "resolve_resnet18_cache_path",
    "restore_rng",
    "rng_probe",
    "run_act_milestone_worker",
    "save_json_exclusive",
    "select_act_locked40_plan",
    "sha256_file",
    "validate_act_selection_candidate",
    "verify_act_checkpoint",
    "verify_act_checkpoint_resume_state_cpu",
    "verify_act_optimizer_state",
    "verify_clean100_dataset_and_backbone",
    "verify_resnet18_backbone_cache",
    "verify_native_resnet18_backbone_cache",
]
