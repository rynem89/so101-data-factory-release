"""Clean100 dataset manifest, seed-split disjointness checks, and causality/leakage auditor."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from bimanual_so101.core.paths import (
    CLEAN100_MANIFEST_JSON_PATH,
    CLEAN100_SHA256_MANIFEST_JSON_PATH,
    SEED_SPLITS_JSON_PATH,
)

EXPECTED_CLEAN100_EPISODES = 100
EXPECTED_CLEAN100_FRAMES = 82_527
EXPECTED_CLEAN100_SHA256_FILES = 306
EXPECTED_CAMERA_KEYS: tuple[str, ...] = ("overview", "left_wrist", "right_wrist")

CLEAN100_CAUSAL12_FILES = 306
CLEAN100_CAUSAL12_BYTES = 551_321_232
CLEAN100_CAUSAL12_RELEASE_MANIFEST_SHA256 = "ce7e63dcd7fe7e1c693fd52861bde2f8d2e31283a6e20fd30967c88a3628ba35"
CLEAN100_CAUSAL12_DERIVATION_RECEIPT_SHA256 = "981e2f72eeacd90a26a901c141fb76e692fdb4a8554ac49498d58c8ac53f9c4e"
CLEAN100_CAUSAL12_NATIVE_READER_RECEIPT_SHA256 = "5e7488c86bda6a04ecab1c0a153b9570992ed7d1d87b165704f50f047e4e8b9a"
CLEAN100_CAUSAL12_RETAINED_ARROW_IPC_SHA256 = "24f2fa44eeb7311198d396a24fba2d4fb42237046506e16afa5681b890f604ce"
PRIVATE_EMA_STAGING_RELEASE_MANIFEST_SHA256 = "02bb861b8fb0754c3ece4994e0342180b7faecce66a5f17bc6a3192a616b4e66"
STATE_36D_KEY = "observation.state_deployable_36d"


def sha256_file(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_clean100_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate ``manifests/clean100_manifest.json``."""
    target = CLEAN100_MANIFEST_JSON_PATH if path is None else Path(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    if int(data.get("total_episodes", -1)) != EXPECTED_CLEAN100_EPISODES:
        raise ValueError(f"Expected {EXPECTED_CLEAN100_EPISODES} episodes, got {data.get('total_episodes')}")
    if int(data.get("total_frames", -1)) != EXPECTED_CLEAN100_FRAMES:
        raise ValueError(f"Expected {EXPECTED_CLEAN100_FRAMES} frames, got {data.get('total_frames')}")
    provs = data.get("episode_provenance") or []
    if len(provs) != EXPECTED_CLEAN100_EPISODES:
        raise ValueError(f"Expected {EXPECTED_CLEAN100_EPISODES} provenance entries, got {len(provs)}")
    return data


def load_clean100_sha256_manifest(path: str | Path | None = None) -> dict[str, str]:
    """Load and validate ``manifests/clean100_sha256_manifest.json`` (306 relative paths)."""
    target = CLEAN100_SHA256_MANIFEST_JSON_PATH if path is None else Path(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or len(data) != EXPECTED_CLEAN100_SHA256_FILES:
        raise ValueError(f"Expected {EXPECTED_CLEAN100_SHA256_FILES} SHA-256 entries, got {len(data)}")
    for rel, h in data.items():
        if str(rel).startswith("/") or ".." in Path(str(rel)).parts:
            raise ValueError(f"Non-portable path in SHA-256 manifest: {rel!r}")
        if not isinstance(h, str) or len(h) != 64:
            raise ValueError(f"Invalid SHA-256 digest for {rel!r}: {h!r}")
    return {str(k): str(v) for k, v in data.items()}


def load_seed_splits(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``manifests/seed_splits.json``."""
    target = SEED_SPLITS_JSON_PATH if path is None else Path(path)
    return json.loads(target.read_text(encoding="utf-8"))


def expand_split_seeds(split_spec: Mapping[str, Any]) -> list[int]:
    """Expand explicit ``seeds`` list or inclusive ``ranges`` ``[[lo, hi], ...]`` into unique sorted ints."""
    seeds: set[int] = set()
    if "seeds" in split_spec and split_spec["seeds"] is not None:
        seeds.update(int(s) for s in split_spec["seeds"])
    for pair in split_spec.get("ranges", ()):
        if len(pair) != 2:
            raise ValueError(f"Invalid seed range: {pair!r}")
        lo, hi = int(pair[0]), int(pair[1])
        if hi < lo:
            raise ValueError(f"Reversed seed range: [{lo}, {hi}]")
        seeds.update(range(lo, hi + 1))
    return sorted(seeds)


def verify_seed_splits_disjoint(splits_doc: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Assert pairwise disjointness across all declared non-aliasing pools in ``seed_splits.json``."""
    doc = load_seed_splits() if splits_doc is None else splits_doc
    pools = doc.get("pools") or {}
    expanded: dict[str, set[int]] = {}
    for name, spec in pools.items():
        expanded[str(name)] = set(expand_split_seeds(spec))

    # Declare intentional alias/subset relationships explicitly (e.g. locked40 = nominal + random).
    overlaps: list[dict[str, Any]] = []
    names = sorted(expanded)
    for i, a in enumerate(names):
        allow_a = set(pools[a].get("allowed_subset_of", ())) | set(pools[a].get("allowed_superset_of", ()))
        for b in names[i + 1 :]:
            allow_b = set(pools[b].get("allowed_subset_of", ())) | set(pools[b].get("allowed_superset_of", ()))
            if b in allow_a or a in allow_b:
                continue
            inter = sorted(expanded[a] & expanded[b])
            if inter:
                overlaps.append({"pool_a": a, "pool_b": b, "overlap_count": len(inter), "sample": inter[:10]})

    if overlaps:
        raise ValueError(f"Seed split overlap detected: {overlaps}")
    return {
        "disjoint": True,
        "pool_counts": {name: len(vals) for name, vals in expanded.items()},
    }


def verify_dataset_sha256(
    dataset_root: str | Path,
    manifest: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify every relative file listed in ``clean100_sha256_manifest.json``."""
    root = Path(dataset_root)
    expected = load_clean100_sha256_manifest() if manifest is None else manifest
    missing: list[str] = []
    mismatched: list[dict[str, str]] = []
    for rel, exp_sha in sorted(expected.items()):
        fp = root / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        actual = sha256_file(fp)
        if actual != exp_sha:
            mismatched.append({"file": rel, "expected": exp_sha, "actual": actual})
    return {
        "verified": not missing and not mismatched,
        "total_expected": len(expected),
        "missing_count": len(missing),
        "mismatch_count": len(mismatched),
        "missing": missing[:20],
        "mismatched": mismatched[:20],
    }


def check_state_36d_causality_arrays(
    *,
    states_12: np.ndarray,
    states_36: np.ndarray,
    actions_12: np.ndarray,
    episode_indices: np.ndarray | None = None,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Audit ``state_deployable_36d[24:36]`` for same-tick target leakage vs causal ``prev_action``.

    Returns ``same_tick_leak_detected=True`` if ``states_36[:, 24:36]`` equals current-tick
    ``actions_12`` (the historical clean100 metadata issue avoided by 12D ACT & Diffusion),
    and ``causal_prev_action_verified=True`` when ``states_36[t, 24:36] == actions_12[t-1]``
    for every intra-episode ``t > 0``.
    """
    s12 = np.asarray(states_12, dtype=np.float64)
    s36 = np.asarray(states_36, dtype=np.float64)
    a12 = np.asarray(actions_12, dtype=np.float64)
    if s12.ndim != 2 or s12.shape[1] != 12:
        raise ValueError(f"Expected states_12 shape (N, 12), got {s12.shape}")
    if s36.ndim != 2 or s36.shape != (s12.shape[0], 36):
        raise ValueError(f"Expected states_36 shape ({s12.shape[0]}, 36), got {s36.shape}")
    if a12.ndim != 2 or a12.shape != (s12.shape[0], 12):
        raise ValueError(f"Expected actions_12 shape ({s12.shape[0]}, 12), got {a12.shape}")

    q_match_err = float(np.max(np.abs(s36[:, :12] - s12)))
    same_tick_err = float(np.max(np.abs(s36[:, 24:36] - a12)))

    if episode_indices is not None:
        ep = np.asarray(episode_indices, dtype=np.int64)
        intra = ep[1:] == ep[:-1]
    else:
        intra = np.ones(max(0, s36.shape[0] - 1), dtype=bool)

    if np.any(intra):
        prev_action_err = float(np.max(np.abs(s36[1:, 24:36][intra] - a12[:-1][intra])))
    else:
        prev_action_err = 0.0

    # Check non-trivial motion row-by-row so constant targets cannot mask leakage
    # and a single mixed shifted row cannot hide behind aggregate bounds.
    if np.any(intra):
        intra_prev_a = a12[:-1][intra]
        intra_cur_a = a12[1:][intra]
        intra_cur_s36_tail = s36[1:, 24:36][intra]
        intra_step_change = np.max(np.abs(intra_cur_a - intra_prev_a), axis=1)
        action_step_diff = float(np.max(intra_step_change))
        informative_mask = intra_step_change > atol
        informative_rows = int(np.sum(informative_mask))
        if informative_rows > 0:
            same_tick_row = (
                np.max(np.abs(intra_cur_s36_tail[informative_mask] - intra_cur_a[informative_mask]), axis=1) <= atol
            )
            prev_row_bad = (
                np.max(np.abs(intra_cur_s36_tail[informative_mask] - intra_prev_a[informative_mask]), axis=1) > atol
            )
            informative_leak_rows = int(np.sum(same_tick_row & prev_row_bad))
        else:
            informative_leak_rows = 0
    else:
        action_step_diff = 0.0
        informative_rows = 0
        informative_leak_rows = 0

    same_tick_leak = bool((same_tick_err <= atol and action_step_diff > atol) or informative_leak_rows > 0)
    causal_ok = bool(prev_action_err <= atol and not same_tick_leak)
    return {
        "rows": int(s36.shape[0]),
        "q_prefix_max_abs_err": q_match_err,
        "same_tick_action_max_abs_err": same_tick_err,
        "prev_action_max_abs_err": prev_action_err,
        "max_action_step_change": action_step_diff,
        "informative_rows": informative_rows,
        "informative_leak_rows": informative_leak_rows,
        "constant_target_only": bool(informative_rows == 0),
        "contributes_leakage_evidence": bool(informative_rows > 0),
        "same_tick_leak_detected": same_tick_leak,
        "causal_prev_action_verified": causal_ok,
    }


def _contract_declares_state_36d(contract: Mapping[str, Any]) -> bool:
    """Return True if a ``camera_and_action_contract.json`` payload declares 36D state."""
    w = contract.get("state_deployable_36d_width")
    if isinstance(w, (int, float)) and not isinstance(w, bool) and w > 0:
        return True
    for k in ("features", "observation_keys", "state_features"):
        val = contract.get(k)
        if isinstance(val, Mapping) and STATE_36D_KEY in val:
            return True
        if isinstance(val, (list, tuple, set)) and STATE_36D_KEY in val:
            return True
    action_contract = contract.get("action_contract")
    if isinstance(action_contract, Mapping) and _contract_declares_state_36d(action_contract):
        return True
    return False


def _extract_contract_joint_order(contract: Mapping[str, Any]) -> list[str] | None:
    for container in (contract, contract.get("action_contract") if isinstance(contract.get("action_contract"), Mapping) else {}):
        for key in ("joint_order", "action_joint_order", "canonical_joint_order"):
            val = container.get(key)
            if isinstance(val, (list, tuple)) and val:
                return [str(x) for x in val]
    return None


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdef" for c in value.lower())


def _extract_feature_shape(feat_entry: Any) -> list[int] | None:
    if not isinstance(feat_entry, Mapping):
        return None
    shape = feat_entry.get("shape")
    if not isinstance(shape, (list, tuple)):
        return None
    try:
        return [int(x) for x in shape]
    except (TypeError, ValueError):
        return None


def audit_lerobot_dataset_causality(dataset_root: str | Path) -> dict[str, Any]:
    """Audit a LeRobot v3.0 dataset directory for schema compliance and 36D leakage."""
    root = Path(dataset_root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info_features = info.get("features") if isinstance(info.get("features"), Mapping) else {}
    stats_path = root / "meta" / "stats.json"
    stats_doc = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    if not isinstance(stats_doc, Mapping):
        stats_doc = {}
    contract_path = root / "camera_and_action_contract.json"
    contract: Mapping[str, Any] | None = None
    if contract_path.is_file():
        raw_c = json.loads(contract_path.read_text(encoding="utf-8"))
        if isinstance(raw_c, Mapping):
            contract = raw_c

    parquet_path = root / "data" / "chunk-000" / "file-000.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot v3.0 data parquet: {parquet_path}")
    table = pq.read_table(parquet_path)
    cols = set(table.column_names)
    s12 = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    a12 = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    ep = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)

    presence = {
        "parquet": STATE_36D_KEY in cols,
        "info_features": STATE_36D_KEY in info_features,
        "stats": STATE_36D_KEY in stats_doc,
        "sidecar_contract": bool(contract is not None and _contract_declares_state_36d(contract)),
    }
    if not any(presence.values()):
        schema_mode = "causal12_only"
    elif presence["parquet"] and presence["info_features"] and presence["stats"]:
        schema_mode = "state36_with_aux"
    else:
        schema_mode = "inconsistent_partial_36d"

    s36_audit: dict[str, Any] | None = None
    if presence["parquet"]:
        s36 = np.asarray(table[STATE_36D_KEY].to_pylist(), dtype=np.float64)
        s36_audit = check_state_36d_causality_arrays(
            states_12=s12,
            states_36=s36,
            actions_12=a12,
            episode_indices=ep,
        )

    if schema_mode == "causal12_only":
        state_36d_status = "inapplicable_absent_in_causal12_schema"
    elif schema_mode == "inconsistent_partial_36d":
        state_36d_status = "inconsistent_partial_36d"
    elif s36_audit is not None and s36_audit["same_tick_leak_detected"]:
        state_36d_status = "same_tick_leak_detected"
    elif s36_audit is not None and s36_audit["causal_prev_action_verified"]:
        state_36d_status = "causal_verified"
    else:
        state_36d_status = "causal_mismatch"

    result: dict[str, Any] = {
        "codebase_version": info.get("codebase_version"),
        "fps": info.get("fps"),
        "total_episodes": info.get("total_episodes"),
        "total_frames": info.get("total_frames"),
        "parquet_rows": int(table.num_rows),
        "schema_mode": schema_mode,
        "state_36d_presence": presence,
        "state_36d_status": state_36d_status,
        "has_state_12d": "observation.state" in cols,
        "has_action_12d": "action" in cols,
        "has_state_36d": presence["parquet"],
        "has_action_delta_12d": "action.delta_norm_12" in cols,
        "tasks_parquet_present": (root / "meta" / "tasks.parquet").is_file(),
        "tasks_jsonl_present": (root / "meta" / "tasks.jsonl").is_file(),
        "cameras_present": [k for k in EXPECTED_CAMERA_KEYS if f"observation.images.{k}" in info_features],
        "state_36d_audit": s36_audit,
        "contract_action_representation": None,
    }
    if contract is not None:
        action_contract = contract.get("action_contract") if isinstance(contract.get("action_contract"), Mapping) else {}
        result["contract_action_representation"] = (
            contract.get("action_representation")
            if contract.get("action_representation") is not None
            else action_contract.get("action_representation")
        )
    return result


def verify_stage2_causal_36d_export(
    dataset_root: str | Path,
    source_episodes: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    *,
    expected_fps: int = 20,
    expected_joint_order: list[str] | tuple[str, ...] | None = None,
    expected_action_representation: str | None = None,
    atol: float = 1e-5,
    stats_atol: float = 1e-4,
) -> dict[str, Any]:
    """Validate a newly exported Stage 2 36D LeRobot v3.0 dataset against source-applied traces.

    Enforces zero legacy bypass: every episode must supply a certified NPZ SHA-256,
    ``guard_interrupted == False``, a source-recorded ``reset_held_target_12`` for row 0,
    and the actual post-guard ``applied_targets_12`` written to actuators on every tick.
    """
    from collections.abc import Sequence

    _ = Sequence
    root = Path(dataset_root)
    errors: list[str] = []
    if not source_episodes:
        return {
            "schema_version": "stage2_causal_36d_verification_v1",
            "ok": False,
            "errors": ["source_episodes must be non-empty"],
            "checked_episodes": 0,
            "total_rows_checked": 0,
            "first_row_mismatch_count": 0,
            "intra_episode_mismatch_count": 0,
            "request_vs_applied_mismatch_rows": 0,
            "informative_rows": 0,
            "informative_leak_rows": 0,
            "constant_target_episodes": [],
            "max_q_err": 0.0,
            "max_qd_err": 0.0,
            "max_first_row_err": 0.0,
            "max_intra_prev_applied_err": 0.0,
            "max_stats_err": 0.0,
            "source_cert_npz_sha256": [],
            "export_file_sha256": {},
        }

    audit = audit_lerobot_dataset_causality(root)
    if audit["schema_mode"] != "state36_with_aux":
        errors.append(
            f"New Stage 2 causal 36D export requires schema_mode='state36_with_aux', got {audit['schema_mode']!r} "
            f"(presence={audit['state_36d_presence']})"
        )
    if audit["codebase_version"] != "v3.0":
        errors.append(f"Expected codebase_version='v3.0', got {audit['codebase_version']!r}")
    if int(audit["fps"] or 0) != int(expected_fps):
        errors.append(f"Expected fps={expected_fps}, got {audit['fps']!r}")
    if not audit["has_state_12d"] or not audit["has_action_12d"] or not audit["has_state_36d"]:
        errors.append("Missing required observation.state, action, or observation.state_deployable_36d column")
    if not audit["tasks_parquet_present"] or audit["tasks_jsonl_present"]:
        errors.append("Expected meta/tasks.parquet present and meta/tasks.jsonl absent")
    if len(audit["cameras_present"]) != len(EXPECTED_CAMERA_KEYS):
        errors.append(f"Expected {len(EXPECTED_CAMERA_KEYS)} cameras, got {audit['cameras_present']}")

    info_path = root / "meta" / "info.json"
    stats_path = root / "meta" / "stats.json"
    ep_pq_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    data_pq_path = root / "data" / "chunk-000" / "file-000.parquet"
    contract_path = root / "camera_and_action_contract.json"

    info = json.loads(info_path.read_text(encoding="utf-8"))
    info_features = info.get("features") if isinstance(info.get("features"), Mapping) else {}
    stats_doc = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    contract: Mapping[str, Any] = {}
    if contract_path.is_file():
        raw_c = json.loads(contract_path.read_text(encoding="utf-8"))
        if isinstance(raw_c, Mapping):
            contract = raw_c
    else:
        errors.append("Missing camera_and_action_contract.json")

    if expected_action_representation is not None:
        got_rep = audit.get("contract_action_representation")
        if got_rep != expected_action_representation:
            errors.append(
                f"action_representation mismatch: contract={got_rep!r} != expected={expected_action_representation!r}"
            )
    contract_jo = _extract_contract_joint_order(contract)
    if expected_joint_order is not None:
        exp_jo = [str(x) for x in expected_joint_order]
        if contract_jo is not None and contract_jo != exp_jo:
            errors.append(f"contract joint_order mismatch: {contract_jo} != {exp_jo}")

    table = pq.read_table(data_pq_path)
    cols = set(table.column_names)
    ep_table = pq.read_table(ep_pq_path) if ep_pq_path.is_file() else None
    if ep_table is None:
        errors.append("Missing meta/episodes/chunk-000/file-000.parquet")

    # Verify info.json feature shapes match emitted Parquet array columns.
    expected_vec_shapes = {
        "observation.state": [12],
        STATE_36D_KEY: [36],
        "action": [12],
    }
    if "action.delta_norm_12" in cols:
        expected_vec_shapes["action.delta_norm_12"] = [12]
    for col_name, exp_shape in expected_vec_shapes.items():
        if col_name not in cols:
            errors.append(f"Missing emitted Parquet column {col_name!r}")
            continue
        if col_name not in info_features:
            errors.append(f"Missing meta/info.json feature entry for {col_name!r}")
            continue
        got_shape = _extract_feature_shape(info_features[col_name])
        if got_shape != exp_shape:
            errors.append(f"Feature {col_name!r} shape mismatch in info.json: {got_shape} != {exp_shape}")

    ep_ids_col = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    fr_ids_col = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    ts_col = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    s12_all = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    a12_all = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    s36_all = (
        np.asarray(table[STATE_36D_KEY].to_pylist(), dtype=np.float64)
        if STATE_36D_KEY in cols
        else np.zeros((table.num_rows, 36), dtype=np.float64)
    )

    sorted_sources = sorted(source_episodes, key=lambda e: int(e["episode_index"]))
    expected_ep_indices = list(range(len(sorted_sources)))
    got_ep_indices = [int(e["episode_index"]) for e in sorted_sources]
    if got_ep_indices != expected_ep_indices:
        errors.append(f"Non-contiguous source episode_index list: {got_ep_indices}")

    expected_total_rows = 0
    first_row_mismatch_count = 0
    intra_episode_mismatch_count = 0
    request_vs_applied_mismatch_rows = 0
    informative_rows = 0
    informative_leak_rows = 0
    constant_target_episodes: list[int] = []
    max_q_err = 0.0
    max_qd_err = 0.0
    max_first_row_err = 0.0
    max_intra_prev_applied_err = 0.0
    source_cert_shas: list[str] = []
    episode_reports: list[dict[str, Any]] = []

    offset = 0
    for src in sorted_sources:
        ep_idx = int(src["episode_index"])
        cert_sha = src.get("cert_npz_sha256")
        if not _is_sha256_hex(cert_sha):
            errors.append(f"ep {ep_idx}: invalid/missing cert_npz_sha256")
        else:
            source_cert_shas.append(str(cert_sha).lower())

        if src.get("guard_interrupted") is not False:
            errors.append(f"ep {ep_idx}: guard_interrupted must be explicitly False, got {src.get('guard_interrupted')!r}")

        if expected_joint_order is not None and src.get("joint_order") is not None:
            if [str(x) for x in src["joint_order"]] != [str(x) for x in expected_joint_order]:
                errors.append(f"ep {ep_idx}: source joint_order mismatch")
        if expected_action_representation is not None and src.get("action_representation") is not None:
            if str(src["action_representation"]) != str(expected_action_representation):
                errors.append(f"ep {ep_idx}: source action_representation mismatch")

        steps_exec = int(src.get("steps_executed", -1))
        if steps_exec <= 0:
            errors.append(f"ep {ep_idx}: steps_executed must be > 0, got {steps_exec}")
            continue
        expected_total_rows += steps_exec

        cam_counts = src.get("camera_frame_counts")
        if isinstance(cam_counts, Mapping):
            for cam in EXPECTED_CAMERA_KEYS:
                if cam not in cam_counts:
                    errors.append(f"ep {ep_idx}: missing camera frame count for {cam}")
                elif int(cam_counts[cam]) != steps_exec:
                    errors.append(f"ep {ep_idx}: camera {cam} frames {cam_counts[cam]} != steps_executed {steps_exec}")

        raw_reset = src.get("reset_held_target_12")
        raw_applied = src.get("applied_targets_12")
        raw_req = src.get("requested_actions_12")
        raw_q = src.get("q_20hz")
        raw_qd = src.get("qd_20hz")
        if raw_reset is None:
            errors.append(f"ep {ep_idx}: missing required reset_held_target_12")
            offset += steps_exec
            continue
        if raw_applied is None:
            errors.append(f"ep {ep_idx}: missing required applied_targets_12")
            offset += steps_exec
            continue
        if raw_q is None or raw_qd is None:
            errors.append(f"ep {ep_idx}: missing required q_20hz or qd_20hz")
            offset += steps_exec
            continue

        reset_tgt = np.asarray(raw_reset, dtype=np.float64)
        applied = np.asarray(raw_applied, dtype=np.float64)
        q_src = np.asarray(raw_q, dtype=np.float64)
        qd_src = np.asarray(raw_qd, dtype=np.float64)
        req_src = np.asarray(raw_req, dtype=np.float64) if raw_req is not None else None
        if reset_tgt.shape != (12,) or not np.all(np.isfinite(reset_tgt)):
            errors.append(f"ep {ep_idx}: invalid reset_held_target_12 shape/finiteness {reset_tgt.shape}")
            offset += steps_exec
            continue
        if applied.shape != (steps_exec, 12) or not np.all(np.isfinite(applied)):
            errors.append(f"ep {ep_idx}: invalid applied_targets_12 shape/finiteness {applied.shape}")
            offset += steps_exec
            continue
        if q_src.shape != (steps_exec, 12) or not np.all(np.isfinite(q_src)):
            errors.append(f"ep {ep_idx}: invalid q_20hz shape/finiteness {q_src.shape}")
            offset += steps_exec
            continue
        if qd_src.shape != (steps_exec, 12) or not np.all(np.isfinite(qd_src)):
            errors.append(f"ep {ep_idx}: invalid qd_20hz shape/finiteness {qd_src.shape}")
            offset += steps_exec
            continue
        if req_src is not None and (req_src.shape != (steps_exec, 12) or not np.all(np.isfinite(req_src))):
            errors.append(f"ep {ep_idx}: invalid requested_actions_12 shape/finiteness {req_src.shape}")
            offset += steps_exec
            continue

        raw_ticks = src.get("control_tick_ids")
        if raw_ticks is not None:
            ticks = np.asarray(raw_ticks, dtype=np.int64)
            if ticks.shape != (steps_exec,) or not np.array_equal(ticks, np.arange(steps_exec, dtype=np.int64)):
                errors.append(f"ep {ep_idx}: control_tick_ids not contiguous 0..{steps_exec - 1}")
        raw_ts = src.get("timestamps")
        exp_ts = np.arange(steps_exec, dtype=np.float64) / float(expected_fps)
        if raw_ts is not None:
            src_ts = np.asarray(raw_ts, dtype=np.float64)
            if src_ts.shape != (steps_exec,) or float(np.max(np.abs(src_ts - exp_ts))) > 1e-5:
                errors.append(f"ep {ep_idx}: source timestamps misaligned with {expected_fps} Hz")

        sl = slice(offset, offset + steps_exec)
        offset += steps_exec
        if offset > table.num_rows:
            errors.append(f"ep {ep_idx}: parquet truncated at row {table.num_rows} < {offset}")
            continue

        if not np.all(ep_ids_col[sl] == ep_idx):
            errors.append(f"ep {ep_idx}: parquet episode_index alignment mismatch")
        if not np.array_equal(fr_ids_col[sl], np.arange(steps_exec, dtype=np.int64)):
            errors.append(f"ep {ep_idx}: parquet frame_index not contiguous 0..{steps_exec - 1}")
        if float(np.max(np.abs(ts_col[sl] - exp_ts))) > 1e-5:
            errors.append(f"ep {ep_idx}: parquet timestamp misaligned with {expected_fps} Hz")

        s12_ep = s12_all[sl]
        s36_ep = s36_all[sl]
        a12_ep = a12_all[sl]

        q_err_ep = float(max(np.max(np.abs(s12_ep - q_src)), np.max(np.abs(s36_ep[:, :12] - q_src))))
        qd_err_ep = float(np.max(np.abs(s36_ep[:, 12:24] - qd_src)))
        max_q_err = max(max_q_err, q_err_ep)
        max_qd_err = max(max_qd_err, qd_err_ep)
        if q_err_ep > atol:
            errors.append(f"ep {ep_idx}: q prefix mismatch max_err={q_err_ep:.6g} > {atol}")
        if qd_err_ep > atol:
            errors.append(f"ep {ep_idx}: qd slice mismatch max_err={qd_err_ep:.6g} > {atol}")

        # Row 0 must equal source-recorded reset_held_target_12.
        r0_err = float(np.max(np.abs(s36_ep[0, 24:36] - reset_tgt)))
        max_first_row_err = max(max_first_row_err, r0_err)
        r0_bad = int(r0_err > atol)
        first_row_mismatch_count += r0_bad
        if r0_bad:
            errors.append(f"ep {ep_idx}: row 0 tail does not match reset_held_target_12 (err={r0_err:.6g})")

        # Intra-episode rows t > 0 must equal source-recorded post-guard applied_targets_12[t-1].
        ep_inf_rows = 0
        ep_inf_leaks = 0
        ep_req_vs_app_bad = 0
        ep_intra_bad = 0
        ep_prev_app_err = 0.0
        if steps_exec > 1:
            row_prev_err = np.max(np.abs(s36_ep[1:, 24:36] - applied[:-1]), axis=1)
            ep_prev_app_err = float(np.max(row_prev_err))
            max_intra_prev_applied_err = max(max_intra_prev_applied_err, ep_prev_app_err)
            ep_intra_bad = int(np.sum(row_prev_err > atol))
            intra_episode_mismatch_count += ep_intra_bad
            if ep_intra_bad > 0:
                errors.append(
                    f"ep {ep_idx}: {ep_intra_bad} intra-episode row(s) deviate from prior applied_targets_12 "
                    f"(max_err={ep_prev_app_err:.6g})"
                )
            if req_src is not None:
                req_diff = np.max(np.abs(applied[:-1] - req_src[:-1]), axis=1) > atol
                if np.any(req_diff):
                    bad_req_app = req_diff & (row_prev_err > atol)
                    ep_req_vs_app_bad = int(np.sum(bad_req_app))
                    request_vs_applied_mismatch_rows += ep_req_vs_app_bad
            step_delta = np.max(np.abs(applied[1:] - applied[:-1]), axis=1)
            inf_mask = step_delta > atol
            ep_inf_rows = int(np.sum(inf_mask))
            informative_rows += ep_inf_rows
            if ep_inf_rows > 0:
                match_cur_app = np.max(np.abs(s36_ep[1:, 24:36][inf_mask] - applied[1:][inf_mask]), axis=1) <= atol
                bad_prev = row_prev_err[inf_mask] > atol
                ep_inf_leaks = int(np.sum(match_cur_app & bad_prev))
                informative_leak_rows += ep_inf_leaks
                if ep_inf_leaks > 0:
                    errors.append(f"ep {ep_idx}: {ep_inf_leaks} informative row(s) leak current applied target")
            # Also confirm action column parity against requested/emitted action when provided.
            if req_src is not None and float(np.max(np.abs(a12_ep - req_src))) > atol:
                errors.append(f"ep {ep_idx}: parquet action column deviates from requested_actions_12")

        if ep_inf_rows == 0:
            constant_target_episodes.append(ep_idx)
        episode_reports.append(
            {
                "episode_index": ep_idx,
                "steps_executed": steps_exec,
                "first_row_err": r0_err,
                "max_intra_prev_applied_err": ep_prev_app_err,
                "intra_mismatch_rows": ep_intra_bad,
                "request_vs_applied_mismatch_rows": ep_req_vs_app_bad,
                "informative_rows": ep_inf_rows,
                "informative_leak_rows": ep_inf_leaks,
                "contributes_leakage_evidence": bool(ep_inf_rows > 0),
            }
        )

    if table.num_rows != expected_total_rows:
        errors.append(f"Total parquet rows {table.num_rows} != expected {expected_total_rows}")
    if int(info.get("total_frames") or -1) != expected_total_rows:
        errors.append(f"info.json total_frames {info.get('total_frames')} != {expected_total_rows}")
    if int(info.get("total_episodes") or -1) != len(sorted_sources):
        errors.append(f"info.json total_episodes {info.get('total_episodes')} != {len(sorted_sources)}")
    if ep_table is not None and ep_table.num_rows != len(sorted_sources):
        errors.append(f"episodes parquet rows {ep_table.num_rows} != {len(sorted_sources)}")

    # Recompute and verify meta/stats.json for all emitted numeric vector columns.
    max_stats_err = 0.0
    for col_name in ("observation.state", STATE_36D_KEY, "action", "action.delta_norm_12"):
        if col_name not in cols:
            continue
        arr = np.asarray(table[col_name].to_pylist(), dtype=np.float64)
        st = stats_doc.get(col_name)
        if not isinstance(st, Mapping):
            errors.append(f"Missing meta/stats.json entry for {col_name!r}")
            continue
        recomputed = {
            "min": np.min(arr, axis=0),
            "max": np.max(arr, axis=0),
            "mean": np.mean(arr, axis=0),
            "std": np.std(arr, axis=0),
        }
        for stat_k, exp_vec in recomputed.items():
            if stat_k not in st:
                errors.append(f"meta/stats.json[{col_name!r}] missing {stat_k!r}")
                continue
            got_vec = np.asarray(st[stat_k], dtype=np.float64)
            if got_vec.shape != exp_vec.shape or not np.all(np.isfinite(got_vec)):
                errors.append(f"meta/stats.json[{col_name!r}][{stat_k!r}] invalid shape/finiteness")
                continue
            err_s = float(np.max(np.abs(got_vec - exp_vec)))
            max_stats_err = max(max_stats_err, err_s)
            if err_s > stats_atol:
                errors.append(
                    f"meta/stats.json[{col_name!r}][{stat_k!r}] mismatch max_err={err_s:.6g} > {stats_atol}"
                )

    s36_audit = audit.get("state_36d_audit")
    if s36_audit is not None and bool(s36_audit.get("same_tick_leak_detected")):
        errors.append("Dataset-level array audit detected same-tick action leakage in state_deployable_36d")

    export_shas: dict[str, str] = {}
    for rel_p in (
        "meta/info.json",
        "meta/tasks.parquet",
        "meta/stats.json",
        "meta/episodes/chunk-000/file-000.parquet",
        "data/chunk-000/file-000.parquet",
        "camera_and_action_contract.json",
    ):
        fp = root / rel_p
        if fp.is_file():
            export_shas[rel_p] = sha256_file(fp)

    ok = (
        not errors
        and first_row_mismatch_count == 0
        and intra_episode_mismatch_count == 0
        and request_vs_applied_mismatch_rows == 0
        and informative_leak_rows == 0
    )
    return {
        "schema_version": "stage2_causal_36d_verification_v1",
        "ok": bool(ok),
        "errors": errors,
        "checked_episodes": len(sorted_sources),
        "total_rows_checked": int(expected_total_rows),
        "first_row_mismatch_count": int(first_row_mismatch_count),
        "intra_episode_mismatch_count": int(intra_episode_mismatch_count),
        "request_vs_applied_mismatch_rows": int(request_vs_applied_mismatch_rows),
        "informative_rows": int(informative_rows),
        "informative_leak_rows": int(informative_leak_rows),
        "constant_target_episodes": constant_target_episodes,
        "max_q_err": float(max_q_err),
        "max_qd_err": float(max_qd_err),
        "max_first_row_err": float(max_first_row_err),
        "max_intra_prev_applied_err": float(max_intra_prev_applied_err),
        "max_stats_err": float(max_stats_err),
        "atol": float(atol),
        "stats_atol": float(stats_atol),
        "source_cert_npz_sha256": source_cert_shas,
        "export_file_sha256": export_shas,
        "episode_reports": episode_reports,
        "array_audit": s36_audit,
    }


__all__ = [
    "CLEAN100_CAUSAL12_BYTES",
    "CLEAN100_CAUSAL12_DERIVATION_RECEIPT_SHA256",
    "CLEAN100_CAUSAL12_FILES",
    "CLEAN100_CAUSAL12_NATIVE_READER_RECEIPT_SHA256",
    "CLEAN100_CAUSAL12_RELEASE_MANIFEST_SHA256",
    "CLEAN100_CAUSAL12_RETAINED_ARROW_IPC_SHA256",
    "EXPECTED_CAMERA_KEYS",
    "EXPECTED_CLEAN100_EPISODES",
    "EXPECTED_CLEAN100_FRAMES",
    "EXPECTED_CLEAN100_SHA256_FILES",
    "PRIVATE_EMA_STAGING_RELEASE_MANIFEST_SHA256",
    "STATE_36D_KEY",
    "audit_lerobot_dataset_causality",
    "check_state_36d_causality_arrays",
    "expand_split_seeds",
    "load_clean100_manifest",
    "load_clean100_sha256_manifest",
    "load_seed_splits",
    "sha256_file",
    "verify_dataset_sha256",
    "verify_seed_splits_disjoint",
    "verify_stage2_causal_36d_export",
]
