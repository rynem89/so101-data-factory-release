"""CPU positive & negative tests for causal-12 schema, source-bound 36D Stage 2 gate, and 12D policy allowlist."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bimanual_so101.data.batched_factory import verify_and_write_stage2_causal36_receipt
from bimanual_so101.data.clean100_manifest import (
    CLEAN100_CAUSAL12_BYTES,
    CLEAN100_CAUSAL12_FILES,
    CLEAN100_CAUSAL12_RELEASE_MANIFEST_SHA256,
    STATE_36D_KEY,
    audit_lerobot_dataset_causality,
    check_state_36d_causality_arrays,
    sha256_file,
    verify_stage2_causal_36d_export,
)
from bimanual_so101.policies.policy_inputs import (
    ALLOWED_POLICY_INPUT_KEYS,
    project_diffusion_config_12d_in_memory,
    sanitize_conditioning_inputs_12d,
    validate_policy_input_allowlist,
)
from bimanual_so101.core.task_contract import build_contract_for_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )
    return env


def _col_stats(arr: np.ndarray) -> dict[str, list[float]]:
    return {
        "min": np.min(arr, axis=0).tolist(),
        "max": np.max(arr, axis=0).tolist(),
        "mean": np.mean(arr, axis=0).tolist(),
        "std": np.std(arr, axis=0).tolist(),
    }


def _write_synthetic_dataset(
    ds_root: Path,
    episodes: list[dict[str, Any]],
    *,
    include_36d: bool = True,
    partial_36d_in_stats_only: bool = False,
    fps: int = 20,
    joint_order: list[str] | None = None,
    action_representation: str = "absolute_q_target_rad",
) -> Path:
    (ds_root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (ds_root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    rows_ep: list[int] = []
    rows_fr: list[int] = []
    rows_ts: list[float] = []
    rows_s12: list[np.ndarray] = []
    rows_s36: list[np.ndarray] = []
    rows_a12: list[np.ndarray] = []
    rows_ad12: list[np.ndarray] = []
    ep_from: list[int] = []
    ep_to: list[int] = []
    cursor = 0
    for ep in episodes:
        n = int(ep["q"].shape[0])
        ep_idx = int(ep["episode_index"])
        ep_from.append(cursor)
        cursor += n
        ep_to.append(cursor)
        rows_ep.extend([ep_idx] * n)
        rows_fr.extend(list(range(n)))
        rows_ts.extend([float(t) / float(fps) for t in range(n)])
        rows_s12.append(np.asarray(ep["q"], dtype=np.float32))
        rows_s36.append(np.asarray(ep["s36"], dtype=np.float32))
        rows_a12.append(np.asarray(ep["act"], dtype=np.float32))
        rows_ad12.append(np.zeros((n, 12), dtype=np.float32))

    s12_all = np.concatenate(rows_s12, axis=0)
    s36_all = np.concatenate(rows_s36, axis=0)
    a12_all = np.concatenate(rows_a12, axis=0)
    ad12_all = np.concatenate(rows_ad12, axis=0)

    cols: dict[str, Any] = {
        "episode_index": pa.array(rows_ep, type=pa.int64()),
        "frame_index": pa.array(rows_fr, type=pa.int64()),
        "index": pa.array(list(range(cursor)), type=pa.int64()),
        "task_index": pa.array([0] * cursor, type=pa.int64()),
        "timestamp": pa.array(rows_ts, type=pa.float32()),
        "observation.state": pa.array(s12_all.tolist(), type=pa.list_(pa.float32(), 12)),
        "action": pa.array(a12_all.tolist(), type=pa.list_(pa.float32(), 12)),
        "action.delta_norm_12": pa.array(ad12_all.tolist(), type=pa.list_(pa.float32(), 12)),
    }
    features: dict[str, Any] = {
        "observation.images.overview": {"dtype": "video", "shape": [64, 64, 3]},
        "observation.images.left_wrist": {"dtype": "video", "shape": [64, 64, 3]},
        "observation.images.right_wrist": {"dtype": "video", "shape": [64, 64, 3]},
        "observation.state": {"dtype": "float32", "shape": [12]},
        "action": {"dtype": "float32", "shape": [12]},
        "action.delta_norm_12": {"dtype": "float32", "shape": [12]},
    }
    stats: dict[str, Any] = {
        "observation.state": _col_stats(s12_all.astype(np.float64)),
        "action": _col_stats(a12_all.astype(np.float64)),
        "action.delta_norm_12": _col_stats(ad12_all.astype(np.float64)),
    }
    contract: dict[str, Any] = {
        "action_representation": action_representation,
        "state_width": 12,
        "action_width": 12,
        "action_contract": {
            "action_representation": action_representation,
            "joint_order": joint_order or list(build_contract_for_profile("m16_hybrid_legacy_overhead_v1").joint_order),
        },
    }
    if include_36d:
        cols[STATE_36D_KEY] = pa.array(s36_all.tolist(), type=pa.list_(pa.float32(), 36))
        features[STATE_36D_KEY] = {"dtype": "float32", "shape": [36]}
        stats[STATE_36D_KEY] = _col_stats(s36_all.astype(np.float64))
        contract["state_deployable_36d_width"] = 36
    elif partial_36d_in_stats_only:
        stats[STATE_36D_KEY] = _col_stats(s36_all.astype(np.float64))

    pq.write_table(pa.table(cols), ds_root / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([int(e["episode_index"]) for e in episodes], type=pa.int64()),
                "dataset_from_index": pa.array(ep_from, type=pa.int64()),
                "dataset_to_index": pa.array(ep_to, type=pa.int64()),
            }
        ),
        ds_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(pa.table({"task": ["synthetic_task"]}), ds_root / "meta" / "tasks.parquet")
    (ds_root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": fps,
                "total_episodes": len(episodes),
                "total_frames": cursor,
                "features": features,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ds_root / "meta" / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (ds_root / "camera_and_action_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return ds_root


def _make_episode(ep_idx: int, *, length: int = 8, constant: bool = False, clip_idx: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    base = np.linspace(0.0, 0.11, 12, dtype=np.float64)
    q = np.tile(base[None, :], (length, 1))
    qd = np.zeros_like(q)
    reset_held = base.copy() + 0.01 * (ep_idx + 1)
    if constant:
        req = np.tile(reset_held[None, :], (length, 1))
    else:
        req = np.tile(reset_held[None, :], (length, 1))
        for t in range(length):
            req[t, 5] += 0.02 * t
            q[t, 0] += 0.005 * t
            qd[t, 0] = 0.01 * t
    applied = req.copy()
    if clip_idx is not None and 0 <= clip_idx < length:
        applied[clip_idx, 5] -= 0.015  # Simulate safety/clip modification between request and applied target.
    prev_tail = np.vstack([reset_held[None, :], applied[:-1]])
    s36 = np.concatenate([q, qd, prev_tail], axis=1)
    jo = list(build_contract_for_profile("m16_hybrid_legacy_overhead_v1").joint_order)
    ep_data = {"episode_index": ep_idx, "q": q, "qd": qd, "act": req, "s36": s36}
    src = {
        "episode_index": ep_idx,
        "cert_npz_sha256": f"{ep_idx + 1:064x}",
        "steps_executed": length,
        "guard_interrupted": False,
        "reset_held_target_12": reset_held,
        "applied_targets_12": applied,
        "requested_actions_12": req,
        "q_20hz": q,
        "qd_20hz": qd,
        "control_tick_ids": np.arange(length, dtype=np.int64),
        "timestamps": np.arange(length, dtype=np.float64) / 20.0,
        "joint_order": jo,
        "action_representation": "absolute_q_target_rad",
        "camera_frame_counts": {"overview": length, "left_wrist": length, "right_wrist": length},
    }
    return ep_data, src


def test_causal36_constants_and_two_episode_valid_export(tmp_path: Path) -> None:
    assert CLEAN100_CAUSAL12_FILES == 306
    assert CLEAN100_CAUSAL12_BYTES == 551_321_232
    assert len(CLEAN100_CAUSAL12_RELEASE_MANIFEST_SHA256) == 64

    ep0, src0 = _make_episode(0, length=8, clip_idx=2)
    ep1, src1 = _make_episode(1, length=6)
    ds = _write_synthetic_dataset(tmp_path / "valid_2ep", [ep0, ep1], include_36d=True)
    receipt = verify_stage2_causal_36d_export(ds, [src0, src1], expected_action_representation="absolute_q_target_rad")
    assert receipt["ok"] is True, receipt["errors"]
    assert receipt["checked_episodes"] == 2
    assert receipt["total_rows_checked"] == 14
    assert receipt["first_row_mismatch_count"] == 0
    assert receipt["intra_episode_mismatch_count"] == 0
    assert receipt["request_vs_applied_mismatch_rows"] == 0
    assert receipt["informative_rows"] > 0
    assert receipt["informative_leak_rows"] == 0
    assert receipt["constant_target_episodes"] == []


def test_causal36_negative_fixtures_fail_closed(tmp_path: Path) -> None:
    # 1. Current-target injection on informative rows
    ep0, src0 = _make_episode(0, length=8)
    ep_leak = dict(ep0)
    s36_leak = ep0["s36"].copy()
    s36_leak[:, 24:36] = ep0["act"]
    ep_leak["s36"] = s36_leak
    ds_leak = _write_synthetic_dataset(tmp_path / "leak", [ep_leak], include_36d=True)
    r_leak = verify_stage2_causal_36d_export(ds_leak, [src0])
    assert r_leak["ok"] is False and r_leak["informative_leak_rows"] > 0

    # 2. Single mixed shifted row
    ep_mix = dict(ep0)
    s36_mix = ep0["s36"].copy()
    s36_mix[4, 24:36] = ep0["act"][4]  # single leaked row in otherwise causal episode
    ep_mix["s36"] = s36_mix
    arr_mix = check_state_36d_causality_arrays(
        states_12=ep_mix["q"], states_36=ep_mix["s36"], actions_12=ep_mix["act"], episode_indices=np.zeros(8, dtype=np.int64)
    )
    assert arr_mix["same_tick_leak_detected"] is True and arr_mix["informative_leak_rows"] == 1
    ds_mix = _write_synthetic_dataset(tmp_path / "mix", [ep_mix], include_36d=True)
    r_mix = verify_stage2_causal_36d_export(ds_mix, [src0])
    assert r_mix["ok"] is False and r_mix["intra_episode_mismatch_count"] == 1

    # 3. Missing reset_held_target_12 & wrong reset_held_target_12
    ds_ok = _write_synthetic_dataset(tmp_path / "ok_base", [ep0], include_36d=True)
    src_no_reset = dict(src0, reset_held_target_12=None)
    assert verify_stage2_causal_36d_export(ds_ok, [src_no_reset])["ok"] is False
    src_bad_reset = dict(src0, reset_held_target_12=src0["reset_held_target_12"] + 0.05)
    r_bad_reset = verify_stage2_causal_36d_export(ds_ok, [src_bad_reset])
    assert r_bad_reset["ok"] is False and r_bad_reset["first_row_mismatch_count"] == 1

    # 4. Requested vs applied mismatch (s36 used requested instead of post-guard applied)
    ep_c, src_c = _make_episode(0, length=8, clip_idx=3)
    ep_req_used = dict(ep_c)
    s36_ru = ep_c["s36"].copy()
    s36_ru[4, 24:36] = ep_c["act"][3]  # requested, NOT applied
    ep_req_used["s36"] = s36_ru
    ds_ru = _write_synthetic_dataset(tmp_path / "req_vs_app", [ep_req_used], include_36d=True)
    r_ru = verify_stage2_causal_36d_export(ds_ru, [src_c])
    assert r_ru["ok"] is False and r_ru["request_vs_applied_mismatch_rows"] == 1

    # 5. Guard interruption
    r_guard = verify_stage2_causal_36d_export(ds_ok, [dict(src0, guard_interrupted=True)])
    assert r_guard["ok"] is False

    # 6. Constant-target episode passes source parity and explicitly marks zero leakage evidence
    ep_const, src_const = _make_episode(0, length=6, constant=True)
    ds_const = _write_synthetic_dataset(tmp_path / "const", [ep_const], include_36d=True)
    r_const = verify_stage2_causal_36d_export(ds_const, [src_const])
    assert r_const["ok"] is True
    assert r_const["constant_target_episodes"] == [0]
    assert r_const["episode_reports"][0]["contributes_leakage_evidence"] is False


def test_causal12_only_vs_partial_36d_and_verify_dataset_cli(tmp_path: Path) -> None:
    ep0, _ = _make_episode(0, length=6)
    ds12 = _write_synthetic_dataset(tmp_path / "causal12_ds", [ep0], include_36d=False)
    aud12 = audit_lerobot_dataset_causality(ds12)
    assert aud12["schema_mode"] == "causal12_only"
    assert aud12["state_36d_status"] == "inapplicable_absent_in_causal12_schema"
    assert aud12["state_36d_audit"] is None

    p_ok12 = subprocess.run(
        [sys.executable, "scripts/verify_dataset.py", "--dataset-dir", str(ds12), "--require-causal12-only"],
        cwd=str(REPO_ROOT), env=_cpu_env(), capture_output=True, text=True, timeout=30, check=False,
    )
    assert p_ok12.returncode == 0, p_ok12.stdout + p_ok12.stderr

    # Absence MUST NOT pass --require-causal-36d
    p_fail36 = subprocess.run(
        [sys.executable, "scripts/verify_dataset.py", "--dataset-dir", str(ds12), "--require-causal-36d"],
        cwd=str(REPO_ROOT), env=_cpu_env(), capture_output=True, text=True, timeout=30, check=False,
    )
    assert p_fail36.returncode == 1

    # Partial 36D left in stats.json fails both modes
    ds_part = _write_synthetic_dataset(tmp_path / "partial_ds", [ep0], include_36d=False, partial_36d_in_stats_only=True)
    assert audit_lerobot_dataset_causality(ds_part)["schema_mode"] == "inconsistent_partial_36d"
    for flag in ("--require-causal12-only", "--require-causal-36d"):
        pp = subprocess.run(
            [sys.executable, "scripts/verify_dataset.py", "--dataset-dir", str(ds_part), flag],
            cwd=str(REPO_ROOT), env=_cpu_env(), capture_output=True, text=True, timeout=30, check=False,
        )
        assert pp.returncode == 1, f"{flag} unexpectedly passed partial 36D"


def test_stage2_causal36_helper_rejects_legacy_npz_missing_applied_target(tmp_path: Path) -> None:
    ep0, _ = _make_episode(0, length=6)
    ds = _write_synthetic_dataset(tmp_path / "s2_ds", [ep0], include_36d=True)
    npz = tmp_path / "legacy_ep0.npz"
    np.savez_compressed(npz, q_20hz=ep0["q"].astype(np.float32), qd_20hz=ep0["qd"].astype(np.float32), actions_12=ep0["act"].astype(np.float32))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    contract = build_contract_for_profile("m16_hybrid_legacy_overhead_v1")
    with pytest.raises(RuntimeError, match="Stage 2 causal 36D gate HOLD"):
        verify_and_write_stage2_causal36_receipt(
            ds_root=ds,
            out_dir=out_dir,
            certified_records=[{"category": "cat1_normal", "seed": 985100, "cert_npz_path": str(npz), "cert_npz_sha256": sha256_file(npz)}],
            ep_provenance=[{"episode_index": 0, "category": "cat1_normal", "seed": 985100, "steps_executed": 6}],
            contract=contract,
        )
    assert not (out_dir / "stage2_causal_36d_receipt.json").exists()


def test_policy_12d_allowlist_leak_rejection_and_diffusion_in_memory_projection(tmp_path: Path) -> None:
    assert validate_policy_input_allowlist(ALLOWED_POLICY_INPUT_KEYS, policy_type="act") == list(ALLOWED_POLICY_INPUT_KEYS)
    with pytest.raises(ValueError, match="forbidden leaked auxiliary"):
        validate_policy_input_allowlist([*ALLOWED_POLICY_INPUT_KEYS, STATE_36D_KEY], policy_type="act")
    with pytest.raises(ValueError, match="target key"):
        validate_policy_input_allowlist([*ALLOWED_POLICY_INPUT_KEYS, "action"], policy_type="diffusion")
    with pytest.raises(ValueError, match="ENV"):
        validate_policy_input_allowlist({k: {"type": "STATE", "shape": [12]} for k in ALLOWED_POLICY_INPUT_KEYS} | {"observation.environment_state": {"type": "ENV", "shape": [36]}}, policy_type="diffusion")

    batch = {k: "ok" for k in ALLOWED_POLICY_INPUT_KEYS}
    batch["action"] = "target"
    batch[STATE_36D_KEY] = "leaked"
    with pytest.raises(ValueError, match="Rejected forbidden auxiliary"):
        sanitize_conditioning_inputs_12d(batch, strict_reject_36d=True)

    dirty_cfg_path = tmp_path / "train_config.json"
    dirty_cfg = {
        "policy": {
            "type": "diffusion",
            "pretrained_backbone_weights": None,
            "input_features": {
                "observation.images.overview": {"type": "VISUAL", "shape": [3, 480, 480]},
                "observation.images.left_wrist": {"type": "VISUAL", "shape": [3, 480, 480]},
                "observation.images.right_wrist": {"type": "VISUAL", "shape": [3, 480, 480]},
                "observation.state": {"type": "STATE", "shape": [12]},
                STATE_36D_KEY: {"type": "STATE", "shape": [36]},
            },
        }
    }
    raw_before = json.dumps(dirty_cfg, indent=2).encode("utf-8")
    dirty_cfg_path.write_bytes(raw_before)
    before_sha = sha256_file(dirty_cfg_path)
    projected, receipt = project_diffusion_config_12d_in_memory(dirty_cfg_path)
    assert STATE_36D_KEY not in projected["policy"]["input_features"]
    assert receipt["saved_config_sha256"] == before_sha
    assert receipt["removed_keys"] == [STATE_36D_KEY]
    assert receipt["has_env_feature"] is False
    assert receipt["saved_files_mutated"] is False
    assert dirty_cfg_path.read_bytes() == raw_before

    p_act = subprocess.run(
        [sys.executable, "scripts/train_act.py", "--recipe", "adaptive_1792k", "--dry-run"],
        cwd=str(REPO_ROOT), env=_cpu_env(), capture_output=True, text=True, timeout=30, check=False,
    )
    assert p_act.returncode == 0, p_act.stderr
    assert json.loads(p_act.stdout)["input_allowlist_verified"] is True

    p_diff = subprocess.run(
        [sys.executable, "scripts/train_diffusion.py", "--stage", "tail_32k", "--resume-config", str(dirty_cfg_path), "--dry-run"],
        cwd=str(REPO_ROOT), env=_cpu_env(), capture_output=True, text=True, timeout=30, check=False,
    )
    assert p_diff.returncode == 0, p_diff.stderr
    dj = json.loads(p_diff.stdout)
    assert dj["input_allowlist_verified"] is True
    assert dj["config_projection_receipt"]["saved_config_sha256"] == before_sha
    assert dj["config_projection_receipt"]["removed_keys"] == [STATE_36D_KEY]
    assert dirty_cfg_path.read_bytes() == raw_before
