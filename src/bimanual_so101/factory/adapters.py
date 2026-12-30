"""Downstream model data-contract adapters for ACT, Diffusion, VLAs, and WAMs.

ACT and Diffusion remain the repository's worked downstream training/evaluation
examples. For VLAs (Pi0.5, GR00T N1.7) and WAMs (Cosmos3-Edge), this module
provides **experimental CPU contract adapters ONLY** — NO VLA/WAM training stacks,
model weights, checkpoints, or native third-party trainer/reader proofs are bundled.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from bimanual_so101.core.task_contract import (
    CANONICAL_JOINT_ORDER_12D,
    DEFAULT_VIEW_DESCRIPTION,
    M16_CAMERA_KEYS,
    M16_CONTROL_HZ,
)
from bimanual_so101.data.batched_factory import ffprobe_video_info
from bimanual_so101.data.clean100_manifest import (
    check_state_36d_causality_arrays,
    sha256_file,
)
from bimanual_so101.data.lerobot_v3_exporter import verify_mp4_container
from bimanual_so101.policies.act_recipe import ACTClean100Recipe, compute_complete_episode_windows
from bimanual_so101.policies.diffusion_recipe import DiffusionClean100Recipe

from .contracts import (
    QualificationRecord,
    canonical_so101_embodiment,
    check_seed_pool_conflicts,
)

ARM_RELATIVE_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
GRIPPER_ABSOLUTE_INDICES: tuple[int, ...] = (5, 11)
REL_CS50_SENTINEL_NAME: str = "rel_cs50_stats_sentinel.json"
EXCLUDED_LEAKY_COLUMNS: tuple[str, ...] = ("observation.state_deployable_36d", "action.delta_norm_12")
_JOINT_LIMIT_MARGIN_RAD = 0.15
_FORBIDDEN_TRAIN_SPLIT_TOKENS = ("val", "eval", "test", "locked", "holdout", "passive")

PI05_CAMERA_RENAME_MAP: dict[str, str] = {
    "observation.images.overview": "observation.images.base_0_rgb",
    "observation.images.left_wrist": "observation.images.left_wrist_0_rgb",
    "observation.images.right_wrist": "observation.images.right_wrist_0_rgb",
}
PI05_SHORT_CAMERA_MAP: dict[str, str] = {
    "overview": "base_0_rgb",
    "left_wrist": "left_wrist_0_rgb",
    "right_wrist": "right_wrist_0_rgb",
}

GROOT_MODALITY_SLICES: dict[str, dict[str, int]] = {
    "left_arm": {"start": 0, "end": 5},
    "left_gripper": {"start": 5, "end": 6},
    "right_arm": {"start": 6, "end": 11},
    "right_gripper": {"start": 11, "end": 12},
}
GROOT_STATS_KEYS: tuple[str, ...] = ("mean", "std", "min", "max", "q01", "q99")
LEROBOT_STATS_KEYS_10: tuple[str, ...] = (
    "min",
    "max",
    "mean",
    "std",
    "count",
    "q01",
    "q10",
    "q50",
    "q90",
    "q99",
)

COSMOS3_FULL_TRAINING_MODULES: tuple[str, ...] = ("action2llm", "llm2action", "action_modality_embed")
_COSMOS3_VIDEO_CANVAS_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "256": {
        "1,1": (256, 256),
        "4,3": (320, 256),
        "3,4": (256, 320),
        "16,9": (320, 192),
        "9,16": (192, 320),
    },
    "480": {
        "1,1": (640, 640),
        "4,3": (736, 544),
        "3,4": (544, 736),
        "16,9": (832, 480),
        "9,16": (480, 832),
        "2,3": (512, 768),
    },
}
_COSMOS3_TIER_LIMITS: tuple[tuple[str, int, float], ...] = (
    ("256", 256, 3.0),
    ("480", 480, 5.0),
)


def _registered_task_prompts() -> dict[str, str]:
    from .tasks import TASK_REGISTRY

    return {spec.language_intent: spec.task_id for spec in TASK_REGISTRY.values()}


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return path


def _load_json_strict(path: Path) -> Any:
    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
            obj[k] = v
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_dups)


def _loads_json_strict(text: str, *, label: str) -> Any:
    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {label}")
            obj[k] = v
        return obj

    return json.loads(text, object_pairs_hook=_reject_dups)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    return _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _compute_dir_manifest_sha256(root: Path) -> tuple[str, dict[str, str]]:
    """Compute relative-path SHA-256 inventory across ``meta/``, ``data/``, ``videos/``, and contract."""
    entries: dict[str, str] = {}
    for sub in ("meta", "data", "videos"):
        base = root / sub
        if not base.is_dir():
            continue
        for fp in sorted(base.rglob("*")):
            if fp.is_file():
                rel = fp.relative_to(root).as_posix()
                entries[rel] = sha256_file(fp)
    contract_fp = root / "camera_and_action_contract.json"
    if contract_fp.is_file():
        entries["camera_and_action_contract.json"] = sha256_file(contract_fp)
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest, entries


def _decode_first_frame_rgb24(mp4_path: Path, width: int, height: int) -> None:
    """Decode frame 0 via ``ffmpeg`` confirming real decodable RGB24 pixels (rejects stubs/garbage)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg binary is required for real MP4 frame-decode verification")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(mp4_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=30.0)
    if proc.returncode != 0:
        raise ValueError(
            f"ffmpeg frame decode failed on {mp4_path.name}: {proc.stderr.decode('utf-8', errors='replace').strip()}"
        )
    expected_bytes = int(width) * int(height) * 3
    if len(proc.stdout) != expected_bytes:
        raise ValueError(
            f"Decoded RGB24 byte count mismatch on {mp4_path.name}: {len(proc.stdout)} != {expected_bytes}"
        )


def _verify_real_mp4(mp4_path: Path, *, expected_frames: int, width: int, height: int, fps: int = M16_CONTROL_HZ) -> str:
    if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty MP4 video: {mp4_path}")
    verify_mp4_container(
        mp4_path,
        expected_frames=expected_frames,
        expected_width=width,
        expected_height=height,
        expected_fps=fps,
    )
    info = ffprobe_video_info(mp4_path)
    if info["width"] != width or info["height"] != height or info["frame_count"] != expected_frames:
        raise ValueError(
            f"ffprobe mismatch on {mp4_path.name}: expected {width}x{height}@{expected_frames}f, got {info}"
        )
    if info["r_frame_rate"] != f"{fps}/1":
        raise ValueError(f"ffprobe fps mismatch on {mp4_path.name}: expected '{fps}/1', got {info['r_frame_rate']!r}")
    _decode_first_frame_rgb24(mp4_path, width, height)
    return sha256_file(mp4_path)


def _resolve_episode_video_path(root: Path, cam_key: str, ep_row: Mapping[str, Any], ep_idx: int) -> Path:
    chunk_col = f"videos/{cam_key}/chunk_index"
    file_col = f"videos/{cam_key}/file_index"
    chunk_idx = int(ep_row[chunk_col]) if chunk_col in ep_row and ep_row[chunk_col] is not None else (ep_idx // 1000)
    file_idx = int(ep_row[file_col]) if file_col in ep_row and ep_row[file_col] is not None else ep_idx
    return root / "videos" / cam_key / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"


def _compute_vec_stats_6key(arr: np.ndarray) -> dict[str, list[float]]:
    mat = np.asarray(arr, dtype=np.float64)
    return {
        "mean": [float(x) for x in np.mean(mat, axis=0)],
        "std": [float(x) for x in np.std(mat, axis=0)],
        "min": [float(x) for x in np.min(mat, axis=0)],
        "max": [float(x) for x in np.max(mat, axis=0)],
        "q01": [float(x) for x in np.quantile(mat, 0.01, axis=0)],
        "q99": [float(x) for x in np.quantile(mat, 0.99, axis=0)],
    }


def _compute_vec_stats_10key(arr: np.ndarray) -> dict[str, Any]:
    mat = np.asarray(arr, dtype=np.float64)
    return {
        "min": [float(x) for x in np.min(mat, axis=0)],
        "max": [float(x) for x in np.max(mat, axis=0)],
        "mean": [float(x) for x in np.mean(mat, axis=0)],
        "std": [float(x) for x in np.std(mat, axis=0)],
        "count": [int(mat.shape[0])],
        "q01": [float(x) for x in np.quantile(mat, 0.01, axis=0)],
        "q10": [float(x) for x in np.quantile(mat, 0.10, axis=0)],
        "q50": [float(x) for x in np.quantile(mat, 0.50, axis=0)],
        "q90": [float(x) for x in np.quantile(mat, 0.90, axis=0)],
        "q99": [float(x) for x in np.quantile(mat, 0.99, axis=0)],
    }


def _compute_groot_fingerprint(feature_name: str, feature_meta: Mapping[str, Any]) -> str:
    payload = {
        "feature": feature_name,
        "dtype": feature_meta.get("dtype"),
        "shape": feature_meta.get("shape"),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_joint_limits_rad(mat: np.ndarray, label: str, *, allow_relative: bool = False) -> None:
    emb = canonical_so101_embodiment()
    lo = np.array([p[0] for p in emb.joint_limits_rad], dtype=np.float64) - _JOINT_LIMIT_MARGIN_RAD
    hi = np.array([p[1] for p in emb.joint_limits_rad], dtype=np.float64) + _JOINT_LIMIT_MARGIN_RAD
    if allow_relative:
        # Relative arm deltas can span [-width, +width]; jaws stay absolute radians.
        width = hi - lo
        arm_idx = list(ARM_RELATIVE_INDICES)
        lo[arm_idx] = -width[arm_idx]
        hi[arm_idx] = width[arm_idx]
    if np.any(mat < lo[None, :]) or np.any(mat > hi[None, :]):
        bad_cols = np.where((mat < lo[None, :]).any(axis=0) | (mat > hi[None, :]).any(axis=0))[0].tolist()
        raise ValueError(
            f"{label} values exceed calibrated SO-101 radian limits (possible deg/+-100/jaw% unit error) on dims {bad_cols}"
        )


def validate_lerobot_v3_source(
    dataset_root: str | Path,
    *,
    require_causal_36d: bool = True,
    legacy_clean100_36d_mode: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
    episode_seeds: Sequence[int] | None = None,
    expected_resolution_hw: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Strictly validate a canonical LeRobot v3.0 dataset (schema, units, order, media, splits)."""
    root = Path(dataset_root).expanduser().resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing meta/info.json in {root}")
    stats_path = root / "meta" / "stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing required meta/stats.json in {root}")
    _load_json_strict(stats_path)
    info = _load_json_strict(info_path)
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0 dataset, got codebase_version={info.get('codebase_version')!r}")
    fps = info.get("fps")
    if type(fps) is not int or fps != M16_CONTROL_HZ:
        raise ValueError(f"Expected native {M16_CONTROL_HZ} Hz fps, got {fps!r}")
    total_episodes = info.get("total_episodes")
    total_frames = info.get("total_frames")
    if type(total_episodes) is not int or total_episodes < 1:
        raise ValueError(f"Invalid total_episodes={total_episodes!r}")
    if type(total_frames) is not int or total_frames < 1:
        raise ValueError(f"Invalid total_frames={total_frames!r}")

    if (root / "meta" / "tasks.jsonl").exists():
        raise ValueError("Legacy meta/tasks.jsonl found inside LeRobot v3.0 dataset (expected meta/tasks.parquet only)")
    tasks_pq = root / "meta" / "tasks.parquet"
    if not tasks_pq.is_file():
        raise FileNotFoundError(f"Missing required meta/tasks.parquet in {root}")
    tt = pq.read_table(tasks_pq)
    if "task_index" not in tt.column_names or "task" not in tt.column_names or tt.num_rows < 1:
        raise ValueError("meta/tasks.parquet must be non-empty with 'task_index' and 'task' columns")
    tasks_by_index: dict[int, str] = {}
    for ti, tx in zip(tt["task_index"].to_pylist(), tt["task"].to_pylist(), strict=True):
        if type(ti) is not int or not isinstance(tx, str) or not tx.strip():
            raise ValueError(f"Invalid row in meta/tasks.parquet: ({ti!r}, {tx!r})")
        if ti in tasks_by_index:
            raise ValueError(f"Duplicate task_index {ti} in meta/tasks.parquet")
        tasks_by_index[ti] = tx

    # Validate splits block (reject eval/holdout contamination in training datasets).
    splits = info.get("splits")
    if isinstance(splits, Mapping):
        for sk in splits:
            low = str(sk).lower()
            if any(tok in low for tok in _FORBIDDEN_TRAIN_SPLIT_TOKENS):
                raise ValueError(f"Forbidden eval/holdout split key {sk!r} present in training dataset info.json['splits']")

    features = info.get("features")
    if not isinstance(features, Mapping):
        raise ValueError("meta/info.json missing 'features' object")
    for vec_key in ("observation.state", "action"):
        fmeta = features.get(vec_key)
        if not isinstance(fmeta, Mapping):
            raise ValueError(f"meta/info.json missing required feature {vec_key!r}")
        if fmeta.get("shape") != [12]:
            raise ValueError(f"Feature {vec_key!r} shape must be [12], got {fmeta.get('shape')!r}")
        names = fmeta.get("names")
        if names != list(CANONICAL_JOINT_ORDER_12D):
            raise ValueError(
                f"Feature {vec_key!r} joint names mismatch canonical 12D order: "
                f"got {names!r}, expected {list(CANONICAL_JOINT_ORDER_12D)!r}"
            )

    declared_cams = sorted(k for k in features if k.startswith("observation.images."))
    expected_cams = sorted(f"observation.images.{c}" for c in M16_CAMERA_KEYS)
    if declared_cams != expected_cams:
        raise ValueError(f"Camera feature mismatch: got {declared_cams}, expected {expected_cams}")

    img_hw_set: set[tuple[int, int]] = set()
    for cam_full in expected_cams:
        cm = features[cam_full]
        if cm.get("dtype") != "video":
            raise ValueError(f"Camera {cam_full} dtype must be 'video', got {cm.get('dtype')!r}")
        shape = cm.get("shape")
        if not isinstance(shape, list) or len(shape) != 3 or shape[2] != 3:
            raise ValueError(f"Camera {cam_full} shape must be [H, W, 3], got {shape!r}")
        h_v, w_v = shape[0], shape[1]
        if type(h_v) is not int or type(w_v) is not int or h_v < 32 or w_v < 32 or h_v % 2 != 0 or w_v % 2 != 0:
            raise ValueError(f"Camera {cam_full} invalid resolution [H, W]={h_v}x{w_v}")
        c_info = cm.get("info") if isinstance(cm.get("info"), Mapping) else {}
        if c_info.get("video.fps") is not None:
            v_fps = c_info["video.fps"]
            if type(v_fps) is not int or v_fps != M16_CONTROL_HZ:
                raise ValueError(f"Camera {cam_full} video.fps={v_fps!r} != {M16_CONTROL_HZ}")
        img_hw_set.add((h_v, w_v))
    if len(img_hw_set) != 1:
        raise ValueError(f"Inconsistent camera resolutions across views: {sorted(img_hw_set)}")
    img_h, img_w = next(iter(img_hw_set))
    if expected_resolution_hw is not None and (img_h, img_w) != (int(expected_resolution_hw[0]), int(expected_resolution_hw[1])):
        raise ValueError(f"Camera resolution {(img_h, img_w)} != expected {expected_resolution_hw}")

    contract_path = root / "camera_and_action_contract.json"
    if contract_path.is_file():
        c_doc = _load_json_strict(contract_path)
        ac_doc = c_doc.get("action_contract") if isinstance(c_doc.get("action_contract"), Mapping) else {}
        if ac_doc:
            if ac_doc.get("joint_units") != "rad":
                raise ValueError(f"camera_and_action_contract.json joint_units must be 'rad', got {ac_doc.get('joint_units')!r}")
            if ac_doc.get("gripper_semantics") != "absolute_jaw_rad":
                raise ValueError(f"camera_and_action_contract.json gripper_semantics must be 'absolute_jaw_rad', got {ac_doc.get('gripper_semantics')!r}")
            a_fps = ac_doc.get("action_fps")
            if type(a_fps) is not int or a_fps != M16_CONTROL_HZ:
                raise ValueError(f"camera_and_action_contract.json action_fps must be {M16_CONTROL_HZ}, got {a_fps!r}")
            if ac_doc.get("joint_order") != list(CANONICAL_JOINT_ORDER_12D):
                raise ValueError("camera_and_action_contract.json joint_order mismatch")

    # Read ALL data shards and verify contiguous global index, episode_index, frame_index, 20Hz timestamps, limits.
    data_files = sorted((root / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No data parquet files under {root / 'data'}")
    req_cols = ("episode_index", "frame_index", "timestamp", "index", "task_index", "observation.state", "action")
    all_rows_ep: list[np.ndarray] = []
    all_rows_fr: list[np.ndarray] = []
    all_rows_gi: list[np.ndarray] = []
    all_rows_ts: list[np.ndarray] = []
    all_rows_tk: list[np.ndarray] = []
    all_rows_st: list[np.ndarray] = []
    all_rows_ac: list[np.ndarray] = []
    has_s36 = False
    has_ad12 = False
    all_rows_s36: list[np.ndarray] = []

    for pf in data_files:
        t = pq.read_table(pf)
        missing_c = [c for c in req_cols if c not in t.column_names]
        if missing_c:
            raise ValueError(f"Data parquet {pf.name} missing required columns: {missing_c}")
        st = np.asarray(t["observation.state"].to_pylist(), dtype=np.float64)
        ac = np.asarray(t["action"].to_pylist(), dtype=np.float64)
        if st.ndim != 2 or st.shape[1] != 12 or ac.shape != st.shape:
            raise ValueError(f"Invalid state/action shape in {pf.name}: {st.shape} / {ac.shape}")
        if not (np.isfinite(st).all() and np.isfinite(ac).all()):
            raise ValueError(f"Non-finite state/action values in {pf.name}")
        ts = np.asarray(t["timestamp"].to_pylist(), dtype=np.float64)
        if not np.isfinite(ts).all():
            raise ValueError(f"Non-finite timestamp values in {pf.name}")
        all_rows_ep.append(np.asarray(t["episode_index"].to_pylist(), dtype=np.int64))
        all_rows_fr.append(np.asarray(t["frame_index"].to_pylist(), dtype=np.int64))
        all_rows_gi.append(np.asarray(t["index"].to_pylist(), dtype=np.int64))
        all_rows_ts.append(ts)
        all_rows_tk.append(np.asarray(t["task_index"].to_pylist(), dtype=np.int64))
        all_rows_st.append(st)
        all_rows_ac.append(ac)
        if "observation.state_deployable_36d" in t.column_names:
            has_s36 = True
            all_rows_s36.append(np.asarray(t["observation.state_deployable_36d"].to_pylist(), dtype=np.float64))
        if "action.delta_norm_12" in t.column_names:
            has_ad12 = True

    ep_all = np.concatenate(all_rows_ep)
    fr_all = np.concatenate(all_rows_fr)
    gi_all = np.concatenate(all_rows_gi)
    ts_all = np.concatenate(all_rows_ts)
    tk_all = np.concatenate(all_rows_tk)
    st_all = np.concatenate(all_rows_st, axis=0)
    ac_all = np.concatenate(all_rows_ac, axis=0)

    if len(gi_all) != total_frames:
        raise ValueError(f"Row count {len(gi_all)} != meta/info.json total_frames {total_frames}")
    if not np.array_equal(np.sort(gi_all), np.arange(total_frames, dtype=np.int64)):
        raise ValueError("Global 'index' column is not strictly contiguous 0..total_frames-1")
    order_global = np.argsort(gi_all, kind="mergesort")
    ep_all = ep_all[order_global]
    fr_all = fr_all[order_global]
    ts_all = ts_all[order_global]
    tk_all = tk_all[order_global]
    st_all = st_all[order_global]
    ac_all = ac_all[order_global]

    _check_joint_limits_rad(st_all, "observation.state", allow_relative=False)
    _check_joint_limits_rad(ac_all, "action", allow_relative=False)

    unique_eps = np.unique(ep_all).tolist()
    if unique_eps != list(range(total_episodes)):
        raise ValueError(f"episode_index values {unique_eps[:10]} are not strictly contiguous 0..{total_episodes - 1}")
    for tk_val in np.unique(tk_all).tolist():
        if int(tk_val) not in tasks_by_index:
            raise ValueError(f"Data references unknown task_index={tk_val} missing from meta/tasks.parquet")

    # Validate meta/episodes/*.parquet (REQUIRED!).
    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"Missing required meta/episodes/*.parquet in {root}")
    ep_rows: dict[int, dict[str, Any]] = {}
    for ef in ep_files:
        et = pq.read_table(ef)
        for row_dict in et.to_pylist():
            ei = row_dict.get("episode_index")
            if type(ei) is not int or ei in ep_rows:
                raise ValueError(f"Invalid or duplicate episode_index {ei!r} in {ef.name}")
            ep_rows[ei] = row_dict
    if sorted(ep_rows) != list(range(total_episodes)):
        raise ValueError(f"meta/episodes episode_index set mismatch vs 0..{total_episodes - 1}")

    gi_sorted = gi_all[order_global]
    episodes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    video_sha256s: dict[str, str] = {}
    discovered_seeds: list[int] = []
    cursor = 0
    for ep_id in range(total_episodes):
        mask = ep_all == ep_id
        gi_ep = gi_sorted[mask]
        fr = fr_all[mask]
        ts = ts_all[mask]
        tk = tk_all[mask]
        st = st_all[mask]
        ac = ac_all[mask]
        ep_len = int(st.shape[0])
        if not np.array_equal(gi_ep, np.arange(cursor, cursor + ep_len, dtype=np.int64)):
            raise ValueError(
                f"Episode {ep_id} global 'index' rows are not strictly contiguous {cursor}..{cursor + ep_len - 1} "
                "(interleaved episodes rejected)"
            )
        if not np.array_equal(fr, np.arange(ep_len, dtype=np.int64)):
            raise ValueError(f"Episode {ep_id} frame_index is not strictly contiguous 0..{ep_len - 1}")
        if abs(float(ts[0])) > 1e-5:
            raise ValueError(f"Episode {ep_id} timestamp[0]={ts[0]} != 0.0")
        exp_ts = np.arange(ep_len, dtype=np.float64) / float(M16_CONTROL_HZ)
        max_ts_err = float(np.max(np.abs(ts - exp_ts)))
        if max_ts_err > 1e-4:
            raise ValueError(f"Episode {ep_id} timestamp drift {max_ts_err:.6f}s > 1e-4s")

        er = ep_rows[ep_id]
        er_len = er.get("length")
        if type(er_len) is not int or er_len != ep_len:
            raise ValueError(f"Episode {ep_id} meta/episodes length={er_len!r} != {ep_len}")
        er_from = er.get("dataset_from_index")
        er_to = er.get("dataset_to_index")
        if type(er_from) is not int or type(er_to) is not int or er_from != cursor or er_to != cursor + ep_len:
            raise ValueError(
                f"Episode {ep_id} dataset_from/to mismatch: "
                f"{er_from!r}..{er_to!r} != {cursor}..{cursor + ep_len}"
            )
        if "seed" in er and er["seed"] is not None:
            if type(er["seed"]) is not int:
                raise ValueError(f"Episode {ep_id} meta/episodes seed must be strict int, got {er['seed']!r}")
            discovered_seeds.append(er["seed"])
        cursor += ep_len

        for cam_full in expected_cams:
            mp4 = _resolve_episode_video_path(root, cam_full, er, ep_id)
            v_sha = _verify_real_mp4(mp4, expected_frames=ep_len, width=img_w, height=img_h, fps=M16_CONTROL_HZ)
            video_sha256s[mp4.relative_to(root).as_posix()] = v_sha

        episodes.append((ep_id, ts.astype(np.float32), tk, st, ac))

    # Auxiliary 36D causality audit (explicit legacy clean100 mode handling!).
    s36_audit: dict[str, Any] | None = None
    if has_s36:
        if len(all_rows_s36) != len(all_rows_st):
            raise ValueError("Inconsistent presence of observation.state_deployable_36d across data shards")
        s36_all = np.concatenate(all_rows_s36, axis=0)[order_global]
        s36_audit = check_state_36d_causality_arrays(
            states_12=st_all,
            states_36=s36_all,
            actions_12=ac_all,
            episode_indices=ep_all,
        )
        if require_causal_36d and not legacy_clean100_36d_mode:
            if s36_audit["same_tick_leak_detected"] or not s36_audit["causal_prev_action_verified"]:
                raise ValueError(
                    "Auxiliary observation.state_deployable_36d failed causal prev_action audit "
                    f"(same_tick_leak={s36_audit['same_tick_leak_detected']}). "
                    "Use legacy_clean100_36d_mode=True ONLY for the immutable historical clean100 benchmark."
                )

    # Check seeds from explicit arg, episodes.parquet, or adjacent dataset_manifest.json.
    seeds_to_check: list[int] = list(episode_seeds) if episode_seeds is not None else discovered_seeds
    if not seeds_to_check:
        dm_path = root.parent / "dataset_manifest.json"
        if dm_path.is_file():
            dm = _load_json_strict(dm_path)
            prov_rows = dm.get("episode_provenance") or []
            for r in prov_rows:
                if isinstance(r, Mapping) and "seed" in r:
                    if type(r["seed"]) is not int:
                        raise ValueError(f"dataset_manifest.json seed must be strict int, got {r['seed']!r}")
                    seeds_to_check.append(r["seed"])
    seed_check: dict[str, Any] = {"ok": True, "checked_count": 0, "conflicts": []}
    if seeds_to_check:
        purpose = "clean100_repro" if (allow_seed_pools and "clean100_train" in allow_seed_pools) else "fresh_generation"
        seed_check = check_seed_pool_conflicts(seeds_to_check, purpose=purpose, allowed_pools=allow_seed_pools)
        if not seed_check["ok"]:
            raise ValueError(f"Training dataset contains reserved/eval/holdout seeds: {seed_check['conflicts']}")

    manifest_sha, file_digests = _compute_dir_manifest_sha256(root)
    return {
        "ok": True,
        "info": info,
        "episodes": episodes,
        "ep_rows": ep_rows,
        "tasks_by_index": tasks_by_index,
        "image_hw": (img_h, img_w),
        "has_state_36d": has_s36,
        "has_action_delta_12d": has_ad12,
        "state_36d_audit": s36_audit,
        "legacy_clean100_36d_mode": bool(legacy_clean100_36d_mode),
        "seed_check": seed_check,
        "video_sha256s": video_sha256s,
        "source_manifest_sha256": manifest_sha,
        "source_file_digests": file_digests,
    }


@dataclass(frozen=True)
class ModelAdapterSpec:
    """Metadata describing a downstream model data-contract adapter."""

    adapter_id: str
    model_family: str
    display_name: str
    output_format: str
    action_mode: str
    action_horizon: int
    exec_horizon: int
    bundles_training_stack: bool
    lora_guidance_only: bool
    qualification: QualificationRecord
    pitfalls: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "model_family": self.model_family,
            "display_name": self.display_name,
            "output_format": self.output_format,
            "action_mode": self.action_mode,
            "action_horizon": int(self.action_horizon),
            "exec_horizon": int(self.exec_horizon),
            "bundles_training_stack": bool(self.bundles_training_stack),
            "lora_guidance_only": bool(self.lora_guidance_only),
            "qualification": self.qualification.to_dict(),
            "pitfalls": list(self.pitfalls),
        }


MODEL_ADAPTER_REGISTRY: dict[str, ModelAdapterSpec] = {
    "act_lerobot_v3": ModelAdapterSpec(
        adapter_id="act_lerobot_v3",
        model_family="act",
        display_name="ACT (LeRobot v3.0 Worked Example)",
        output_format="lerobot_v3_validated_in_place",
        action_mode="absolute_q_target_rad_12d",
        action_horizon=30,
        exec_horizon=8,
        bundles_training_stack=True,
        lora_guidance_only=False,
        qualification=QualificationRecord(
            status="gpu_qualified",
            cpu_verified=True,
            gpu_physics_qualified=True,
            gpu_render_qualified=True,
            sim2real_qualified=False,
            evidence_summary="Worked downstream example: 6/6 staged clean100 milestones through 32K, dev4-selected 32K evaluated on locked40 (0/40 RW+retreat, 3/40 pickup/lift).",
            blockers=("Zero real-robot qualification.", "Requires cached resnet18-f37072fd.pth in separate LeRobot v0.7.1 env."),
        ),
        pitfalls=(
            "Strictly exclude observation.state_deployable_36d and action.delta_norm_12.",
            "Historical immutable clean100 contains legacy same-tick 36D aux leakage; pass --legacy-clean100-36d-mode ONLY for that archived benchmark (never relabel repaired data as clean100).",
            "Use drop_n_last_frames=29 for complete unpadded H30 windows.",
        ),
    ),
    "diffusion_lerobot_v3": ModelAdapterSpec(
        adapter_id="diffusion_lerobot_v3",
        model_family="diffusion",
        display_name="Diffusion (LeRobot v3.0 Worked Example)",
        output_format="lerobot_v3_validated_in_place",
        action_mode="absolute_q_target_rad_12d",
        action_horizon=32,
        exec_horizon=8,
        bundles_training_stack=True,
        lora_guidance_only=False,
        qualification=QualificationRecord(
            status="gpu_qualified",
            cpu_verified=True,
            gpu_physics_qualified=True,
            gpu_render_qualified=True,
            sim2real_qualified=False,
            evidence_summary="Worked downstream example: clean100 Diffusion 28K EMA achieved 28/40 (70.0%) RW+retreat on reused locked40 simulation cohort.",
            blockers=("Zero real-robot qualification.", "Reused locked40 cohort is not a blind holdout; final_unseen_holdout remains locked."),
        ),
        pitfalls=(
            "Strictly exclude observation.state_deployable_36d and action.delta_norm_12.",
            "Historical immutable clean100 contains legacy same-tick 36D aux leakage; pass --legacy-clean100-36d-mode ONLY for that archived benchmark.",
            "Freeze or control ResNet18 BatchNorm running stats (60 BN layers / 180 buffers) during fine-tuning.",
        ),
    ),
    "pi05_rel_cs50_vla": ModelAdapterSpec(
        adapter_id="pi05_rel_cs50_vla",
        model_family="vla_pi05",
        display_name="Pi0.5 VLA Adapter (EXPERIMENTAL CPU CONTRACT ONLY)",
        output_format="lerobot_v3_rel_cs50_copied_transformed",
        action_mode="step_relative_10_arm_abs_2_jaw_rad_plus_cs50_horizon_stats",
        action_horizon=50,
        exec_horizon=8,
        bundles_training_stack=False,
        lora_guidance_only=True,
        qualification=QualificationRecord(
            status="experimental_cpu_contract_only",
            cpu_verified=True,
            gpu_physics_qualified=False,
            gpu_render_qualified=False,
            sim2real_qualified=False,
            evidence_summary="Experimental CPU contract ONLY: deep-copied non-mutating transform (10 arm relative, 2 jaws abs), actual video/metadata camera rename, per-horizon [cs, 12] stats, and ffmpeg/ffprobe/roundtrip check. No native Pi0.5 trainer/reader proof or weights bundled.",
            blockers=(
                "No native third-party Pi0.5 reader/trainer conversion proof or live GPU evaluation in this repository.",
                "No Pi0.5 training stack or model weights bundled.",
            ),
        ),
        pitfalls=(
            "Refuses symlink/hardlink modes so downstream writes cannot mutate immutable source datasets.",
            "Renames cameras physically in output videos/meta: overview/left_wrist/right_wrist -> base_0_rgb/left_wrist_0_rgb/right_wrist_0_rgb.",
            "Never double-subtract relative actions (sentinel file enforces idempotency guard).",
            "Downstream LoRA notes: use PowerEMA(sigma_rel=0.1), lora_alpha=32, and watch step-0 vs flattened quantile span.",
        ),
    ),
    "groot_n17_v21_vla": ModelAdapterSpec(
        adapter_id="groot_n17_v21_vla",
        model_family="vla_groot_n17",
        display_name="GR00T N1.7 VLA Adapter (EXPERIMENTAL CPU CONTRACT ONLY)",
        output_format="lerobot_v2_1_with_modality_json",
        action_mode="per_horizon_relative_arm_abs_jaw_40",
        action_horizon=40,
        exec_horizon=8,
        bundles_training_stack=False,
        lora_guidance_only=True,
        qualification=QualificationRecord(
            status="experimental_cpu_contract_only",
            cpu_verified=True,
            gpu_physics_qualified=False,
            gpu_render_qualified=False,
            sim2real_qualified=False,
            evidence_summary="Experimental CPU contract ONLY: deep-copied LeRobot v3.0 -> v2.1 bridge with zero-gap modality.json, 6-key float-only stats + __fingerprints__, required per-horizon [H, 12] relative stats, and full parquet/MP4/stats roundtrip check. No native GR00T trainer/reader proof or weights bundled.",
            blockers=(
                "No native third-party GR00T N1.7 reader/trainer conversion proof or live GPU evaluation in this repository.",
                "Full-head FP32 AdamW+EMA static floor (~35.86 GiB) exceeds 32 GiB GPUs.",
            ),
        ),
        pitfalls=(
            "meta/stats.json MUST use strictly 6 float keys (mean/std/min/max/q01/q99) + __fingerprints__ (no 'count' key).",
            "Keep raw absolute stats separate from per-horizon [40, 12] relative stats for jaw clipping.",
            "Guard embodiment_tag='new_embodiment' -> ID 10 (raw base checkpoint unguardedly maps to 0).",
        ),
    ),
    "cosmos3_wam_contract": ModelAdapterSpec(
        adapter_id="cosmos3_wam_contract",
        model_family="wam_cosmos3",
        display_name="Cosmos3-Edge WAM Adapter (EXPERIMENTAL CPU CONTRACT ONLY)",
        output_format="cosmos3_wam_contract_and_prompt_receipt",
        action_mode="absolute_q_target_rad_12d",
        action_horizon=16,
        exec_horizon=8,
        bundles_training_stack=False,
        lora_guidance_only=True,
        qualification=QualificationRecord(
            status="experimental_cpu_contract_only",
            cpu_verified=True,
            gpu_physics_qualified=False,
            gpu_render_qualified=False,
            sim2real_qualified=False,
            evidence_summary="Experimental CPU contract ONLY: canvas tier-256/480 geometry calculator, arm-only idle-dwell/home-aliasing audit, and SHA-pinned task_prompt_receipt verified against source meta/tasks.parquet (rejects unknown tasks). No native Cosmos3 trainer/reader proof or weights bundled.",
            blockers=(
                "No native third-party Cosmos3-Edge reader/trainer conversion proof or live GPU evaluation in this repository.",
                "No Cosmos3-Edge training stack or model weights bundled.",
            ),
        ),
        pitfalls=(
            "Rejects unknown or unregistered task prompts (never falls back to cube handover prompt).",
            "Trap 1..4 LoRA guardrails documented in docs/VLA_WAM_ADAPTERS.md.",
            "Canvas cliff: view_size=[256,256] uses tier-256 (320x192); 320/384 jump to tier-480 (768x512 reflect-padded).",
        ),
    ),
}


def list_model_adapters() -> list[ModelAdapterSpec]:
    return [MODEL_ADAPTER_REGISTRY[k] for k in sorted(MODEL_ADAPTER_REGISTRY)]


def get_model_adapter(adapter_id: str) -> ModelAdapterSpec:
    if adapter_id not in MODEL_ADAPTER_REGISTRY:
        raise KeyError(f"Unknown adapter_id {adapter_id!r}; expected one of {sorted(MODEL_ADAPTER_REGISTRY)}")
    return MODEL_ADAPTER_REGISTRY[adapter_id]


# ---------------------------------------------------------------------------
# Worked downstream validators: ACT & Diffusion
# ---------------------------------------------------------------------------


def _validate_worked_policy_dataset(
    dataset_dir: str | Path,
    *,
    policy_label: str,
    drop_n_last_frames: int,
    complete_window_drop: int,
    require_causal_36d: bool = True,
    legacy_clean100_36d_mode: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
) -> dict[str, Any]:
    src = validate_lerobot_v3_source(
        dataset_dir,
        require_causal_36d=require_causal_36d,
        legacy_clean100_36d_mode=legacy_clean100_36d_mode,
        allow_seed_pools=allow_seed_pools,
    )
    ep_rows = src["ep_rows"]
    from_ids = [int(ep_rows[i]["dataset_from_index"]) for i in sorted(ep_rows)]
    to_ids = [int(ep_rows[i]["dataset_to_index"]) for i in sorted(ep_rows)]
    valid_anchors = compute_complete_episode_windows(from_ids, to_ids, drop_n_last_frames=drop_n_last_frames)
    complete_unpadded = compute_complete_episode_windows(from_ids, to_ids, drop_n_last_frames=complete_window_drop)
    return {
        "ok": True,
        "adapter_id": f"{policy_label}_lerobot_v3",
        "source_manifest_sha256": src["source_manifest_sha256"],
        "image_hw": list(src["image_hw"]),
        "total_episodes": len(src["episodes"]),
        "total_frames": int(src["info"]["total_frames"]),
        "drop_n_last_frames": int(drop_n_last_frames),
        "valid_anchor_frames": int(valid_anchors),
        "complete_unpadded_windows": int(complete_unpadded),
        "excluded_features": list(EXCLUDED_LEAKY_COLUMNS),
        "causal_36d_required": bool(require_causal_36d),
        "legacy_clean100_36d_mode": bool(legacy_clean100_36d_mode),
        "repaired_identity_claimed": False,
        "legacy_36d_note": (
            "Explicit legacy clean100 mode active: historical same-tick 36D aux leakage is tolerated ONLY "
            "because ACT/Diffusion strictly whitelist 3 RGB + 12D state -> 12D action. "
            "Do NOT claim repaired data identity matches historical clean100 SHA-256."
            if legacy_clean100_36d_mode
            else None
        ),
        "state_36d_audit": src["state_36d_audit"],
        "seed_check": src["seed_check"],
        "media_files_verified": len(src["video_sha256s"]),
    }


def validate_act_dataset(
    dataset_dir: str | Path,
    *,
    require_causal_36d: bool = True,
    legacy_clean100_36d_mode: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
) -> dict[str, Any]:
    recipe = ACTClean100Recipe()
    res = _validate_worked_policy_dataset(
        dataset_dir,
        policy_label="act",
        drop_n_last_frames=recipe.drop_n_last_frames,
        complete_window_drop=recipe.chunk_size - 1,
        require_causal_36d=require_causal_36d,
        legacy_clean100_36d_mode=legacy_clean100_36d_mode,
        allow_seed_pools=allow_seed_pools,
    )
    res["recipe_summary"] = {
        "n_obs_steps": recipe.n_obs_steps,
        "chunk_size": recipe.chunk_size,
        "n_action_steps": recipe.n_action_steps,
        "state_norm": recipe.state_norm,
        "action_norm": recipe.action_norm,
    }
    return res


def validate_diffusion_dataset(
    dataset_dir: str | Path,
    *,
    require_causal_36d: bool = True,
    legacy_clean100_36d_mode: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
) -> dict[str, Any]:
    recipe = DiffusionClean100Recipe()
    res = _validate_worked_policy_dataset(
        dataset_dir,
        policy_label="diffusion",
        drop_n_last_frames=recipe.drop_n_last_frames,
        complete_window_drop=recipe.horizon - 1,
        require_causal_36d=require_causal_36d,
        legacy_clean100_36d_mode=legacy_clean100_36d_mode,
        allow_seed_pools=allow_seed_pools,
    )
    res["recipe_summary"] = {
        "n_obs_steps": recipe.n_obs_steps,
        "horizon": recipe.horizon,
        "n_action_steps": recipe.n_action_steps,
        "state_norm": recipe.state_norm,
        "action_norm": recipe.action_norm,
        "bn_finetune_warning": "Freeze or explicitly control 60 ResNet18 BN layers during downstream fine-tuning.",
    }
    return res


# ---------------------------------------------------------------------------
# Pi0.5 VLA adapter: deep-copied relative transform + camera rename + [cs, 12] stats
# ---------------------------------------------------------------------------


def _check_not_already_relative(root: Path, chunk_size: int) -> None:
    meta_sentinel = root / "meta" / REL_CS50_SENTINEL_NAME
    if meta_sentinel.exists():
        raise ValueError(f"Double-subtraction refused: {meta_sentinel.name} already exists (chunk_size={chunk_size})")
    info_path = root / "meta" / "info.json"
    if info_path.is_file():
        info = _load_json_strict(info_path)
        for key in ("relative_action", "action_is_relative", "rel_cs50_applied"):
            if info.get(key) is True:
                raise ValueError(f"Double-subtraction refused: meta/info.json sets {key}=true")
        rep = str(info.get("action_representation", "")).lower()
        if "relative" in rep or "rel_cs" in rep:
            raise ValueError(f"Double-subtraction refused: meta/info.json action_representation={rep!r}")
    c_path = root / "camera_and_action_contract.json"
    if c_path.is_file():
        cd = _load_json_strict(c_path)
        rep_top = str(cd.get("action_representation", "")).lower()
        if "relative" in rep_top or "rel_cs" in rep_top:
            raise ValueError(f"Double-subtraction refused: contract action_representation={rep_top!r}")
        ac_doc = cd.get("action_contract")
        if isinstance(ac_doc, Mapping):
            rep_nested = str(ac_doc.get("action_representation", "")).lower()
            if "relative" in rep_nested or "rel_cs" in rep_nested:
                raise ValueError(
                    f"Double-subtraction refused: contract action_contract.action_representation={rep_nested!r}"
                )
    for p in sorted(root.glob(".recompute_stats_cs*_gripper.json")):
        raise ValueError(f"Double-subtraction refused: legacy sentinel {p.name} exists")


def verify_pi05_relative_roundtrip(
    states_12: np.ndarray,
    actions_12: np.ndarray,
    *,
    chunk_size: int = 50,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Verify arm-relative / jaw-absolute encode->decode roundtrip within ``atol``."""
    q = np.asarray(states_12, dtype=np.float64)
    a = np.asarray(actions_12, dtype=np.float64)
    cs = int(chunk_size)
    if q.ndim != 2 or q.shape[1] != 12 or a.shape != q.shape or q.shape[0] < cs:
        raise ValueError(f"Need matching (T>={cs}, 12) arrays, got {q.shape} / {a.shape}")
    arm = list(ARM_RELATIVE_INDICES)
    jaw = list(GRIPPER_ABSOLUTE_INDICES)
    a_win = np.transpose(sliding_window_view(a, window_shape=cs, axis=0), (0, 2, 1)).copy()
    q0 = q[: a_win.shape[0]]
    rel = a_win.copy()
    rel[:, :, arm] -= q0[:, None, arm]
    jaw_diff = float(np.max(np.abs(rel[:, :, jaw] - a_win[:, :, jaw])))
    decoded = rel.copy()
    decoded[:, :, arm] += q0[:, None, arm]
    rt_err = float(np.max(np.abs(decoded - a_win)))
    if jaw_diff > 0.0 or rt_err > float(atol):
        raise ValueError(f"Pi0.5 roundtrip failed: jaw_diff={jaw_diff:.3e}, rt_err={rt_err:.3e}")
    return {"ok": True, "windows": int(a_win.shape[0]), "jaw_max_diff": jaw_diff, "roundtrip_max_err_rad": rt_err}


def _compute_per_horizon_rel_stats(
    episodes: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    horizon: int,
) -> tuple[dict[str, list[list[float]]], int, np.ndarray]:
    h = int(horizon)
    per_step: dict[str, list[list[float]]] = {k: [] for k in GROOT_STATS_KEYS}
    wins: list[np.ndarray] = []
    n_win = 0
    for ep_id, _ts, _tk, st, ac in episodes:
        if st.shape[0] < h:
            raise ValueError(f"Episode {ep_id} length {st.shape[0]} < required horizon {h}")
        w = np.transpose(sliding_window_view(ac, window_shape=h, axis=0), (0, 2, 1)).copy()
        q0 = st[: w.shape[0]]
        w[:, :, list(ARM_RELATIVE_INDICES)] -= q0[:, None, list(ARM_RELATIVE_INDICES)]
        wins.append(w)
        n_win += int(w.shape[0])
    cat_w = np.concatenate(wins, axis=0)
    for k_step in range(h):
        s6 = _compute_vec_stats_6key(cat_w[:, k_step, :])
        for key in GROOT_STATS_KEYS:
            per_step[key].append(s6[key])
    return per_step, n_win, cat_w


def export_pi05_rel_cs50_view(
    lerobot_v3_root: str | Path,
    out_dir: str | Path,
    *,
    chunk_size: int = 50,
    link_mode: str = "copy",
    legacy_clean100_36d_mode: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build an isolated, copied, action-transformed and camera-renamed Pi0.5 contract view."""
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    cs = chunk_size
    if link_mode != "copy":
        raise ValueError(
            f"link_mode={link_mode!r} refused: symlink/hardlink outputs can mutate immutable source datasets; use 'copy'."
        )

    src = Path(lerobot_v3_root).expanduser().resolve()
    dst = Path(out_dir).expanduser().resolve()
    if dst == src or src in dst.parents:
        raise ValueError("out_dir must not overwrite or sit inside lerobot_v3_root")
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"out_dir already exists and is non-empty: {dst}")

    _check_not_already_relative(src, cs)
    validated = validate_lerobot_v3_source(
        src,
        require_causal_36d=True,
        legacy_clean100_36d_mode=legacy_clean100_36d_mode,
        allow_seed_pools=allow_seed_pools,
    )
    info = validated["info"]
    episodes = validated["episodes"]
    ep_rows = validated["ep_rows"]
    src_manifest_sha = validated["source_manifest_sha256"]
    img_h, img_w = validated["image_hw"]

    # Validate chunk-start horizon windows & compute per-horizon [cs, 12] stats.
    per_h_stats, total_windows, cat_w = _compute_per_horizon_rel_stats(episodes, cs)
    flat_win_rel = cat_w.reshape(-1, 12)
    step0_rel = cat_w[:, 0, :]
    step0_stats = _compute_vec_stats_6key(step0_rel)
    flat_stats_6 = _compute_vec_stats_6key(flat_win_rel)
    flat_span = np.asarray(flat_stats_6["q99"]) - np.asarray(flat_stats_6["q01"])
    s0_span = np.maximum(np.asarray(step0_stats["q99"]) - np.asarray(step0_stats["q01"]), 1e-9)
    arm_span_ratio_max = float(np.max(flat_span[list(ARM_RELATIVE_INDICES)] / s0_span[list(ARM_RELATIVE_INDICES)]))

    # Build transformed per-step parquet actions: 10 arm dims relative to q_t, 2 jaw dims absolute rad.
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "meta").mkdir(parents=True, exist_ok=True)
    (dst / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    arm_idx = list(ARM_RELATIVE_INDICES)
    jaw_idx = list(GRIPPER_ABSOLUTE_INDICES)
    all_step_rel: list[np.ndarray] = []
    all_abs_act: list[np.ndarray] = []
    all_st: list[np.ndarray] = []
    pq_ep: list[np.ndarray] = []
    pq_fr: list[np.ndarray] = []
    pq_gi: list[np.ndarray] = []
    pq_ts: list[np.ndarray] = []
    pq_tk: list[np.ndarray] = []
    out_ep_records: list[dict[str, Any]] = []
    global_cursor = 0
    for ep_id, ts, tk, st, ac in episodes:
        ep_len = int(st.shape[0])
        ac_rel = ac.copy()
        ac_rel[:, arm_idx] = ac[:, arm_idx] - st[:, arm_idx]
        # Jaws remain strictly identical absolute radians.
        assert np.array_equal(ac_rel[:, jaw_idx], ac[:, jaw_idx])
        all_step_rel.append(ac_rel)
        all_abs_act.append(ac)
        all_st.append(st)
        pq_ep.append(np.full(ep_len, ep_id, dtype=np.int64))
        pq_fr.append(np.arange(ep_len, dtype=np.int64))
        pq_gi.append(np.arange(global_cursor, global_cursor + ep_len, dtype=np.int64))
        pq_ts.append(ts.astype(np.float32))
        pq_tk.append(tk.astype(np.int64))

        # Copy & actually rename camera videos (verify distinct inode!).
        er = dict(ep_rows[ep_id])
        renamed_er: dict[str, Any] = {}
        for k_col, v_col in er.items():
            new_k = k_col
            for old_cam, new_cam in PI05_CAMERA_RENAME_MAP.items():
                if old_cam in new_k:
                    new_k = new_k.replace(old_cam, new_cam)
            renamed_er[new_k] = v_col
        for old_short, new_short in PI05_SHORT_CAMERA_MAP.items():
            old_full = f"observation.images.{old_short}"
            new_full = f"observation.images.{new_short}"
            src_vid = _resolve_episode_video_path(src, old_full, er, ep_id)
            dst_vid = dst / "videos" / new_full / f"chunk-{ep_id // 1000:03d}" / f"file-{ep_id:03d}.mp4"
            dst_vid.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_vid, dst_vid)
            if os.stat(src_vid).st_ino == os.stat(dst_vid).st_ino:
                raise RuntimeError("Copied video shares inode with source dataset")
            renamed_er[f"videos/{new_full}/chunk_index"] = ep_id // 1000
            renamed_er[f"videos/{new_full}/file_index"] = ep_id
        renamed_er["dataset_from_index"] = global_cursor
        renamed_er["dataset_to_index"] = global_cursor + ep_len
        renamed_er["length"] = ep_len
        out_ep_records.append(renamed_er)
        global_cursor += ep_len

    cat_rel = np.concatenate(all_step_rel, axis=0)
    cat_abs = np.concatenate(all_abs_act, axis=0)
    cat_st = np.concatenate(all_st, axis=0)
    data_table = pa.table(
        {
            "observation.state": pa.array(cat_st.astype(np.float32).tolist(), type=pa.list_(pa.float32(), 12)),
            "action": pa.array(cat_rel.astype(np.float32).tolist(), type=pa.list_(pa.float32(), 12)),
            "timestamp": pa.array(np.concatenate(pq_ts), type=pa.float32()),
            "frame_index": pa.array(np.concatenate(pq_fr), type=pa.int64()),
            "episode_index": pa.array(np.concatenate(pq_ep), type=pa.int64()),
            "index": pa.array(np.concatenate(pq_gi), type=pa.int64()),
            "task_index": pa.array(np.concatenate(pq_tk), type=pa.int64()),
        }
    )
    pq.write_table(data_table, dst / "data" / "chunk-000" / "file-000.parquet")

    # Write renamed episodes parquet & copy tasks.parquet (no leaky 36D/delta columns).
    ep_out_dir = dst / "meta" / "episodes" / "chunk-000"
    ep_out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out_ep_records), ep_out_dir / "file-000.parquet")
    shutil.copy2(src / "meta" / "tasks.parquet", dst / "meta" / "tasks.parquet")

    # Build renamed info.json declaring transformed relative actions & dropping leaky columns.
    new_features: dict[str, Any] = {}
    for k, v in info["features"].items():
        if k in EXCLUDED_LEAKY_COLUMNS:
            continue
        nk = PI05_CAMERA_RENAME_MAP.get(k, k)
        new_features[nk] = v
    new_info = dict(info)
    new_info["features"] = new_features
    new_info["action_representation"] = "step_relative_10_arm_abs_2_jaw_rad"
    new_info["relative_action"] = True
    new_info["arm_relative_indices"] = arm_idx
    new_info["gripper_absolute_indices"] = jaw_idx
    new_info["camera_rename_map"] = dict(PI05_CAMERA_RENAME_MAP)
    new_info["data_path"] = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    new_info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    _atomic_write_json(dst / "meta" / "info.json", new_info)

    raw_stats_src = _load_json_strict(src / "meta" / "stats.json")
    new_stats: dict[str, Any] = {}
    for k, v in raw_stats_src.items():
        if k in EXCLUDED_LEAKY_COLUMNS:
            continue
        nk = PI05_CAMERA_RENAME_MAP.get(k, k)
        new_stats[nk] = v
    new_stats["action"] = _compute_vec_stats_10key(cat_rel)
    new_stats["observation.state"] = _compute_vec_stats_10key(cat_st)

    _atomic_write_json(
        dst / "meta" / "raw_action_stats.json",
        {"action": _compute_vec_stats_10key(cat_abs), "source_manifest_sha256": src_manifest_sha},
    )
    stats_out = _atomic_write_json(dst / "meta" / "stats.json", new_stats)
    horizon_out = _atomic_write_json(
        dst / "meta" / "pi05_rel_horizon_stats.json",
        {
            "schema_version": "so101_pi05_rel_horizon_stats_v1",
            "chunk_size": cs,
            "windows_count": total_windows,
            "stats_shape": [cs, 12],
            "arm_relative_indices": arm_idx,
            "gripper_absolute_indices": jaw_idx,
            "action_relative_per_horizon": per_h_stats,
        },
    )

    # Confirm source dataset is bitwise unchanged after export.
    post_sha, _ = _compute_dir_manifest_sha256(src)
    if post_sha != src_manifest_sha:
        raise RuntimeError("Source dataset mutated during Pi0.5 export!")

    sentinel = {
        "schema_version": "so101_pi05_rel_cs50_sentinel_v2",
        "status": "experimental_cpu_contract_only",
        "source_manifest_sha256": src_manifest_sha,
        "source_info_sha256": sha256_file(src / "meta" / "info.json"),
        "source_stats_sha256": sha256_file(src / "meta" / "stats.json"),
        "stats_sha256": sha256_file(stats_out),
        "horizon_stats_sha256": sha256_file(horizon_out),
        "actions_transformed_in_parquet": True,
        "cameras_renamed_in_output": True,
        "action_representation": "step_relative_10_arm_abs_2_jaw_rad",
        "chunk_size": cs,
        "arm_relative_indices": arm_idx,
        "gripper_absolute_indices": jaw_idx,
        "episodes_processed": len(episodes),
        "total_frames_processed": global_cursor,
        "windows_count": total_windows,
        "action_sample_count": int(cat_rel.shape[0]),
        "step0_vs_flattened_arm_qspan_ratio_max": round(arm_span_ratio_max, 3),
        "image_hw": [img_h, img_w],
        "method": "copied_parquet_step_relative_10_arm_abs_2_jaw_plus_cs_horizon_stats",
    }
    _atomic_write_json(dst / "meta" / REL_CS50_SENTINEL_NAME, sentinel)
    contract = {
        "schema_version": "so101_pi05_adapter_contract_v2",
        "adapter_id": "pi05_rel_cs50_vla",
        "status": "experimental_cpu_contract_only",
        "bundles_training_stack": False,
        "camera_rename_map": PI05_CAMERA_RENAME_MAP,
        "chunk_size": cs,
        "recommended_exec_horizon": 8,
        "relative_exclude_joints": ["gripper"],
        "downstream_lora_notes": {
            "ema": "PowerEMA(sigma_rel=0.1) recommended to avoid chunk-boundary jaw chatter.",
            "lora_alpha": 32,
            "steps_accounting": "In LeRobot trainers, --steps counts micro-batches (desired_updates * grad_accum).",
            "quantile_span_warning": f"Max flattened vs step-0 arm quantile span ratio is {arm_span_ratio_max:.2f}x.",
        },
        "embodiment": canonical_so101_embodiment().to_dict(),
    }
    _atomic_write_json(dst / "meta" / "pi05_adapter_contract.json", contract)
    return {"ok": True, "output_dir": str(dst), "sentinel": sentinel, "contract": contract}


def verify_pi05_rel_cs50_view(view_dir: str | Path, *, source_dir: str | Path | None = None) -> dict[str, Any]:
    """Deep reader roundtrip verifying transformed parquets, stats, horizon stats, and renamed MP4s."""
    root = Path(view_dir).expanduser().resolve()
    sentinel_p = root / "meta" / REL_CS50_SENTINEL_NAME
    stats_p = root / "meta" / "stats.json"
    raw_stats_p = root / "meta" / "raw_action_stats.json"
    horizon_p = root / "meta" / "pi05_rel_horizon_stats.json"
    info_p = root / "meta" / "info.json"
    contract_p = root / "meta" / "pi05_adapter_contract.json"
    tasks_p = root / "meta" / "tasks.parquet"
    for p in (sentinel_p, stats_p, raw_stats_p, horizon_p, info_p, contract_p, tasks_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Pi0.5 derived artifact: {p}")

    sentinel = _load_json_strict(sentinel_p)
    info = _load_json_strict(info_p)
    stats = _load_json_strict(stats_p)
    raw_stats_doc = _load_json_strict(raw_stats_p)
    h_meta = _load_json_strict(horizon_p)
    contract = _load_json_strict(contract_p)

    if sentinel.get("status") != "experimental_cpu_contract_only":
        raise ValueError(f"Pi0.5 sentinel status mismatch: {sentinel.get('status')!r}")
    if contract.get("status") != "experimental_cpu_contract_only":
        raise ValueError(f"Pi0.5 contract status mismatch: {contract.get('status')!r}")
    if sentinel.get("actions_transformed_in_parquet") is not True:
        raise ValueError("Pi0.5 sentinel actions_transformed_in_parquet must be strict bool True")
    if sentinel.get("cameras_renamed_in_output") is not True:
        raise ValueError("Pi0.5 sentinel cameras_renamed_in_output must be strict bool True")
    if sha256_file(stats_p) != sentinel.get("stats_sha256"):
        raise ValueError("Pi0.5 stats SHA mismatch")
    if sha256_file(horizon_p) != sentinel.get("horizon_stats_sha256"):
        raise ValueError("Pi0.5 horizon stats SHA mismatch")
    if info.get("action_representation") != "step_relative_10_arm_abs_2_jaw_rad":
        raise ValueError(f"Pi0.5 info action_representation mismatch: {info.get('action_representation')!r}")
    if any(k in info["features"] for k in EXCLUDED_LEAKY_COLUMNS):
        raise ValueError("Pi0.5 info.json still exposes excluded leaky columns")

    tt = pq.read_table(tasks_p)
    if "task_index" not in tt.column_names or "task" not in tt.column_names or tt.num_rows < 1:
        raise ValueError("Pi0.5 meta/tasks.parquet must be non-empty with 'task_index' and 'task' columns")

    expected_renamed_cams = sorted(PI05_CAMERA_RENAME_MAP.values())
    actual_cams = sorted(k for k in info["features"] if k.startswith("observation.images."))
    if actual_cams != expected_renamed_cams:
        raise ValueError(f"Pi0.5 camera keys not physically renamed: got {actual_cams}, expected {expected_renamed_cams}")

    cs_raw = sentinel.get("chunk_size")
    if type(cs_raw) is not int or cs_raw <= 0:
        raise ValueError(f"Pi0.5 sentinel chunk_size must be positive int, got {cs_raw!r}")
    cs = cs_raw
    if h_meta.get("stats_shape") != [cs, 12]:
        raise ValueError(f"Pi0.5 horizon stats shape mismatch: {h_meta.get('stats_shape')!r}")
    for key in GROOT_STATS_KEYS:
        arr = np.asarray(h_meta["action_relative_per_horizon"][key], dtype=np.float64)
        if arr.shape != (cs, 12) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid Pi0.5 per-horizon stats[{key}] shape/values: {arr.shape}")

    # Read actual output parquet and verify action bounds, no leaky columns, stats parity.
    t = pq.read_table(root / "data" / "chunk-000" / "file-000.parquet")
    if any(c in t.column_names for c in EXCLUDED_LEAKY_COLUMNS):
        raise ValueError("Pi0.5 output parquet still contains leaky 36D/delta columns")
    st_out = np.asarray(t["observation.state"].to_pylist(), dtype=np.float64)
    ac_rel = np.asarray(t["action"].to_pylist(), dtype=np.float64)
    ep_out = np.asarray(t["episode_index"].to_pylist(), dtype=np.int64)
    ts_out = np.asarray(t["timestamp"].to_pylist(), dtype=np.float64)
    tk_out = np.asarray(t["task_index"].to_pylist(), dtype=np.int64)
    if not (np.isfinite(st_out).all() and np.isfinite(ac_rel).all()):
        raise ValueError("Non-finite values in Pi0.5 transformed parquet")
    _check_joint_limits_rad(st_out, "pi05.observation.state", allow_relative=False)
    _check_joint_limits_rad(ac_rel, "pi05.action_rel", allow_relative=True)
    recomp_act_10 = _compute_vec_stats_10key(ac_rel)
    recomp_st_10 = _compute_vec_stats_10key(st_out)
    for feat_name, recomp_10 in (("action", recomp_act_10), ("observation.state", recomp_st_10)):
        if feat_name not in stats or set(stats[feat_name].keys()) != set(LEROBOT_STATS_KEYS_10):
            raise ValueError(
                f"Pi0.5 stats[{feat_name!r}] must retain 10 LeRobot keys, "
                f"got {sorted(stats[feat_name].keys()) if feat_name in stats else 'missing'}"
            )
        if stats[feat_name]["count"] != recomp_10["count"]:
            raise ValueError(f"Pi0.5 stats[{feat_name!r}]['count'] mismatch: {stats[feat_name]['count']} != {recomp_10['count']}")
        for sk in LEROBOT_STATS_KEYS_10:
            if sk == "count":
                continue
            err = float(np.max(np.abs(np.asarray(stats[feat_name][sk]) - np.asarray(recomp_10[sk]))))
            if err > 1e-4:
                raise ValueError(f"Pi0.5 stats[{feat_name!r}][{sk}] mismatches parquet data (max err {err:.3e})")

    # Reconstruct absolute actions per episode and verify raw_action_stats.json + [cs, 12] per-horizon stats!
    ac_abs_reconstructed = ac_rel.copy()
    ac_abs_reconstructed[:, list(ARM_RELATIVE_INDICES)] += st_out[:, list(ARM_RELATIVE_INDICES)]
    recomp_raw_10 = _compute_vec_stats_10key(ac_abs_reconstructed)
    raw_act_stats = raw_stats_doc.get("action")
    if not isinstance(raw_act_stats, Mapping) or set(raw_act_stats.keys()) != set(LEROBOT_STATS_KEYS_10):
        raise ValueError("Pi0.5 raw_action_stats.json['action'] must have all 10 LeRobot keys")
    if raw_act_stats["count"] != recomp_raw_10["count"]:
        raise ValueError("Pi0.5 raw_action_stats.json['action']['count'] mismatch")
    for sk in LEROBOT_STATS_KEYS_10:
        if sk == "count":
            continue
        err = float(np.max(np.abs(np.asarray(raw_act_stats[sk]) - np.asarray(recomp_raw_10[sk]))))
        if err > 1e-4:
            raise ValueError(f"Pi0.5 raw_action_stats.json['action'][{sk}] mismatches reconstructed actions ({err:.3e})")

    # Verify all renamed MP4s physically decode cleanly at expected length/dimensions/fps.
    et = pq.read_table(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    img_h, img_w = int(sentinel["image_hw"][0]), int(sentinel["image_hw"][1])
    ep_tuples: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for row in et.to_pylist():
        ep_id = int(row["episode_index"])
        ep_len = int(row["length"])
        for new_cam in expected_renamed_cams:
            mp4 = _resolve_episode_video_path(root, new_cam, row, ep_id)
            _verify_real_mp4(mp4, expected_frames=ep_len, width=img_w, height=img_h, fps=M16_CONTROL_HZ)
        mask = ep_out == ep_id
        if int(np.sum(mask)) != ep_len:
            raise ValueError(f"Pi0.5 episode {ep_id} row count {int(np.sum(mask))} != {ep_len}")
        ep_tuples.append((ep_id, ts_out[mask], tk_out[mask], st_out[mask], ac_abs_reconstructed[mask]))

    recomp_h, exp_n_win, _ = _compute_per_horizon_rel_stats(ep_tuples, cs)
    if h_meta.get("chunk_size") != cs or h_meta.get("windows_count") != exp_n_win:
        raise ValueError("Pi0.5 per-horizon stats chunk_size/windows_count mismatch")
    for key in GROOT_STATS_KEYS:
        got_h = np.asarray(h_meta["action_relative_per_horizon"][key], dtype=np.float64)
        exp_h = np.asarray(recomp_h[key], dtype=np.float64)
        err = float(np.max(np.abs(got_h - exp_h)))
        if err > 1e-4:
            raise ValueError(f"Pi0.5 per-horizon stats[{key}] mismatches reconstructed parquet data (max err {err:.3e})")

    # Verify exact algebraic roundtrip inversion against original absolute source when supplied.
    roundtrip_err: float | None = None
    if source_dir is not None:
        src_root = Path(source_dir).expanduser().resolve()
        src_sha, _ = _compute_dir_manifest_sha256(src_root)
        if src_sha != sentinel.get("source_manifest_sha256"):
            raise ValueError("Source dataset manifest SHA changed relative to Pi0.5 sentinel")
        src_files = sorted((src_root / "data").rglob("*.parquet"))
        src_tables = [pq.read_table(pf, columns=["index", "action"]) for pf in src_files]
        src_cat = pa.concat_tables(src_tables)
        src_idx = np.argsort(np.asarray(src_cat["index"].to_pylist(), dtype=np.int64), kind="mergesort")
        src_abs = np.asarray(src_cat["action"].to_pylist(), dtype=np.float64)[src_idx]
        reconstructed = ac_rel.copy()
        reconstructed[:, list(ARM_RELATIVE_INDICES)] += st_out[:, list(ARM_RELATIVE_INDICES)]
        roundtrip_err = float(np.max(np.abs(reconstructed - src_abs)))
        if roundtrip_err > 1e-5:
            raise ValueError(f"Pi0.5 inverse roundtrip vs source failed: max err {roundtrip_err:.3e}")

    if contract.get("camera_rename_map") != PI05_CAMERA_RENAME_MAP:
        raise ValueError("Pi0.5 camera_rename_map mismatch")
    return {
        "ok": True,
        "view_dir": str(root),
        "chunk_size": cs,
        "action_sample_count": int(ac_rel.shape[0]),
        "stats_sha256": sha256_file(stats_p),
        "renamed_cameras": expected_renamed_cams,
        "roundtrip_max_err_rad": roundtrip_err,
    }


# ---------------------------------------------------------------------------
# GR00T N1.7 VLA adapter: LeRobot v2.1 + modality.json + 6-key stats + deep verify
# ---------------------------------------------------------------------------


def build_groot_modality_json(camera_keys: Sequence[str] = M16_CAMERA_KEYS) -> dict[str, Any]:
    return {
        "state": {k: dict(v) for k, v in GROOT_MODALITY_SLICES.items()},
        "action": {k: dict(v) for k, v in GROOT_MODALITY_SLICES.items()},
        "video": {cam: {"original_key": f"observation.images.{cam}"} for cam in camera_keys},
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
            "human.action.task_description": {"original_key": "task_index"},
        },
    }


def validate_groot_modality_spec(
    modality: Mapping[str, Any],
    *,
    expected_dim: int = 12,
    info_features: Mapping[str, Any] | None = None,
) -> None:
    for section in ("state", "action"):
        block = modality.get(section)
        if not isinstance(block, Mapping) or not block:
            raise ValueError(f"modality.json missing non-empty '{section}'")
        intervals: list[tuple[int, int, str]] = []
        for name, spec in block.items():
            s, e = spec.get("start"), spec.get("end")
            if type(s) is not int or type(e) is not int or s < 0 or e <= s or e > expected_dim:
                raise ValueError(f"Invalid slice modality.{section}.{name}: {spec!r}")
            intervals.append((s, e, str(name)))
        intervals.sort()
        cursor = 0
        for s, e, name in intervals:
            if s != cursor:
                raise ValueError(f"Gap/overlap in modality.{section} at {name}: expected start {cursor}, got {s}")
            cursor = e
        if cursor != expected_dim:
            raise ValueError(f"modality.{section} ends at {cursor}, expected {expected_dim}")
    for section in ("video", "annotation"):
        if not isinstance(modality.get(section), Mapping) or not modality[section]:
            raise ValueError(f"modality.json missing non-empty '{section}'")
    if info_features is not None:
        for cam_name, cam_spec in modality["video"].items():
            orig_k = cam_spec.get("original_key")
            if orig_k not in info_features:
                raise ValueError(f"modality.video.{cam_name} references missing info.json feature {orig_k!r}")


def export_groot_v21_dataset(
    lerobot_v3_root: str | Path,
    out_dir: str | Path,
    *,
    video_mode: str = "copy",
    rel_horizon: int = 40,
    legacy_clean100_36d_mode: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert a LeRobot v3.0 dataset (read-only) to GR00T N1.7 v2.1 + ``modality.json``."""
    if video_mode != "copy":
        raise ValueError(
            f"video_mode={video_mode!r} refused: symlink/hardlink outputs can mutate source videos; use 'copy'."
        )
    if type(rel_horizon) is not int or rel_horizon <= 0:
        raise ValueError(f"rel_horizon must be a positive int, got {rel_horizon!r}")
    h = rel_horizon

    src = Path(lerobot_v3_root).expanduser().resolve()
    dst = Path(out_dir).expanduser().resolve()
    if dst == src or src in dst.parents:
        raise ValueError("out_dir must not overwrite or sit inside lerobot_v3_root")
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"out_dir already exists and is non-empty: {dst}")

    validated = validate_lerobot_v3_source(
        src,
        require_causal_36d=True,
        legacy_clean100_36d_mode=legacy_clean100_36d_mode,
        allow_seed_pools=allow_seed_pools,
    )
    info = validated["info"]
    episodes = validated["episodes"]
    ep_rows = validated["ep_rows"]
    task_map = validated["tasks_by_index"]
    src_manifest_sha = validated["source_manifest_sha256"]
    img_h, img_w = validated["image_hw"]
    cam_keys = M16_CAMERA_KEYS

    # Compute required per-horizon [H, 12] relative stats (fails closed if any episode < h!).
    per_step, n_win, _cat_w = _compute_per_horizon_rel_stats(episodes, h)

    dst.mkdir(parents=True, exist_ok=True)
    ep_jsonl: list[str] = []
    ep_stats_jsonl: list[str] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ts: list[np.ndarray] = []
    global_cursor = 0
    used_tasks: dict[int, str] = {}

    for new_idx, (src_ep_id, ts, tk, st, ac) in enumerate(episodes):
        ep_chunk = new_idx // 1000
        ep_len = int(st.shape[0])
        fr = np.arange(ep_len, dtype=np.int64)
        ep_arr = np.full(ep_len, new_idx, dtype=np.int64)
        g_idx = np.arange(global_cursor, global_cursor + ep_len, dtype=np.int64)
        global_cursor += ep_len
        ep_task_strs: list[str] = []
        for t_id in sorted(set(int(v) for v in np.unique(tk).tolist())):
            if t_id not in task_map:
                raise ValueError(f"Unknown task_index={t_id} in episode {src_ep_id}")
            used_tasks[t_id] = task_map[t_id]
            ep_task_strs.append(task_map[t_id])

        pq_out = dst / f"data/chunk-{ep_chunk:03d}/episode_{new_idx:06d}.parquet"
        pq_out.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "observation.state": pa.array(st.astype(np.float32).tolist(), type=pa.list_(pa.float32(), 12)),
                "action": pa.array(ac.astype(np.float32).tolist(), type=pa.list_(pa.float32(), 12)),
                "timestamp": pa.array(ts.astype(np.float32), type=pa.float32()),
                "frame_index": pa.array(fr, type=pa.int64()),
                "episode_index": pa.array(ep_arr, type=pa.int64()),
                "index": pa.array(g_idx, type=pa.int64()),
                "task_index": pa.array(tk.astype(np.int64), type=pa.int64()),
            }
        )
        pq.write_table(table, pq_out)

        er = ep_rows[src_ep_id]
        for cam in cam_keys:
            vk = f"observation.images.{cam}"
            src_vid = _resolve_episode_video_path(src, vk, er, src_ep_id)
            dst_vid = dst / "videos" / f"chunk-{ep_chunk:03d}" / vk / f"episode_{new_idx:06d}.mp4"
            dst_vid.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_vid, dst_vid)
            if os.stat(src_vid).st_ino == os.stat(dst_vid).st_ino:
                raise RuntimeError("Copied video shares inode with source dataset")

        ep_jsonl.append(json.dumps({"episode_index": new_idx, "tasks": ep_task_strs, "length": ep_len}))
        st_6 = _compute_vec_stats_6key(st)
        ac_6 = _compute_vec_stats_6key(ac)
        ep_stats_jsonl.append(
            json.dumps(
                {
                    "episode_index": new_idx,
                    "stats": {
                        "observation.state": {**st_6, "count": [ep_len]},
                        "action": {**ac_6, "count": [ep_len]},
                    },
                }
            )
        )
        all_states.append(st)
        all_actions.append(ac)
        all_ts.append(ts)

    cat_s = np.concatenate(all_states, axis=0)
    cat_a = np.concatenate(all_actions, axis=0)
    cat_ts = np.concatenate(all_ts, axis=0)
    stats_features = info["features"]
    groot_stats: dict[str, Any] = {
        "observation.state": _compute_vec_stats_6key(cat_s),
        "action": _compute_vec_stats_6key(cat_a),
        "timestamp": _compute_vec_stats_6key(cat_ts[:, None]),
        "__fingerprints__": {
            "observation.state": _compute_groot_fingerprint("observation.state", stats_features["observation.state"]),
            "action": _compute_groot_fingerprint("action", stats_features["action"]),
        },
    }
    rel_h_meta = {
        "horizon": h,
        "windows_count": n_win,
        "arm_relative_indices": list(ARM_RELATIVE_INDICES),
        "gripper_absolute_indices": list(GRIPPER_ABSOLUTE_INDICES),
        "stats_shape": [h, 12],
        "action_relative_per_horizon": per_step,
        "note": "Stored separately from raw absolute meta/stats.json so jaw clipping retains absolute q01/q99.",
    }

    clean_features = {k: stats_features[k] for k in stats_features if k not in EXCLUDED_LEAKY_COLUMNS}
    modality = build_groot_modality_json(cam_keys)
    validate_groot_modality_spec(modality, expected_dim=12, info_features=clean_features)

    post_sha, _ = _compute_dir_manifest_sha256(src)
    if post_sha != src_manifest_sha:
        raise RuntimeError("Source dataset mutated during GR00T v2.1 export!")

    meta_dir = dst / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    info_v21 = {
        "codebase_version": "v2.1",
        "robot_type": info.get("robot_type", "so101_bimanual"),
        "fps": M16_CONTROL_HZ,
        "total_episodes": len(episodes),
        "total_frames": global_cursor,
        "total_tasks": len(used_tasks),
        "chunks_size": 1000,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": clean_features,
    }
    _atomic_write_json(meta_dir / "info.json", info_v21)
    _atomic_write_json(meta_dir / "modality.json", modality)
    _atomic_write_json(meta_dir / "stats.json", groot_stats)
    _atomic_write_text(meta_dir / "episodes.jsonl", "\n".join(ep_jsonl) + "\n")
    _atomic_write_text(meta_dir / "episodes_stats.jsonl", "\n".join(ep_stats_jsonl) + "\n")
    tasks_lines = [json.dumps({"task_index": k, "task": used_tasks[k]}) for k in sorted(used_tasks)]
    _atomic_write_text(meta_dir / "tasks.jsonl", "\n".join(tasks_lines) + "\n")
    rel_h_path = _atomic_write_json(meta_dir / "groot_rel_horizon_stats.json", rel_h_meta)

    adapter_contract = {
        "schema_version": "so101_groot_n17_adapter_contract_v2",
        "adapter_id": "groot_n17_v21_vla",
        "status": "experimental_cpu_contract_only",
        "bundles_training_stack": False,
        "source_manifest_sha256": src_manifest_sha,
        "image_hw": [img_h, img_w],
        "rel_horizon": h,
        "rel_horizon_stats_sha256": sha256_file(rel_h_path),
        "embodiment_tag": "new_embodiment",
        "expected_embodiment_id": 10,
        "unguarded_base_trap_warning": "Raw official GR00T N1.7 base maps new_embodiment -> 0 without explicit guard (must enforce 10).",
        "full_head_static_fp32_floor_gib": 35.86,
        "embodiment": canonical_so101_embodiment().to_dict(),
    }
    _atomic_write_json(meta_dir / "groot_adapter_contract.json", adapter_contract)
    return {
        "ok": True,
        "output_dir": str(dst),
        "total_episodes": len(episodes),
        "total_frames": global_cursor,
        "rel_horizon_stats_written": True,
        "source_manifest_sha256": src_manifest_sha,
    }


def verify_groot_v21_dataset(dataset_dir: str | Path) -> dict[str, Any]:
    """Deep reader verification over GR00T v2.1 metadata, parquets, MP4s, stats, and horizon stats."""
    root = Path(dataset_dir).expanduser().resolve()
    meta = root / "meta"
    required = (
        "info.json",
        "modality.json",
        "tasks.jsonl",
        "episodes.jsonl",
        "episodes_stats.jsonl",
        "stats.json",
        "groot_rel_horizon_stats.json",
        "groot_adapter_contract.json",
    )
    missing = [name for name in required if not (meta / name).is_file()]
    if missing:
        raise FileNotFoundError(f"GR00T v2.1 dataset missing required meta files: {missing}")

    info = _load_json_strict(meta / "info.json")
    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"Expected v2.1, got {info.get('codebase_version')!r}")
    if type(info.get("fps")) is not int or info["fps"] != M16_CONTROL_HZ:
        raise ValueError(f"GR00T v2.1 fps must be {M16_CONTROL_HZ}, got {info.get('fps')!r}")
    splits = info.get("splits")
    if not isinstance(splits, Mapping) or not splits:
        raise ValueError("GR00T v2.1 info.json missing non-empty 'splits'")
    for sk in splits:
        low = str(sk).lower()
        if any(tok in low for tok in _FORBIDDEN_TRAIN_SPLIT_TOKENS):
            raise ValueError(f"Forbidden eval/holdout split key {sk!r} present in GR00T v2.1 info.json['splits']")
    features = info["features"]
    if any(k in features for k in EXCLUDED_LEAKY_COLUMNS):
        raise ValueError("GR00T v2.1 info.json still exposes leaky 36D/delta columns")
    for vec_key in ("observation.state", "action"):
        fmeta = features.get(vec_key)
        if not isinstance(fmeta, Mapping) or fmeta.get("shape") != [12] or fmeta.get("names") != list(CANONICAL_JOINT_ORDER_12D):
            raise ValueError(f"GR00T v2.1 feature {vec_key!r} shape/joint order mismatch")

    modality = _load_json_strict(meta / "modality.json")
    validate_groot_modality_spec(modality, expected_dim=12, info_features=features)
    contract = _load_json_strict(meta / "groot_adapter_contract.json")
    if contract.get("status") != "experimental_cpu_contract_only":
        raise ValueError(f"GR00T contract status mismatch: {contract.get('status')!r}")
    rel_h_path = meta / "groot_rel_horizon_stats.json"
    if sha256_file(rel_h_path) != contract.get("rel_horizon_stats_sha256"):
        raise ValueError("GR00T groot_rel_horizon_stats.json SHA mismatch vs adapter contract")
    rel_h = _load_json_strict(rel_h_path)

    stats = _load_json_strict(meta / "stats.json")
    fps_map = stats.get("__fingerprints__")
    if not isinstance(fps_map, Mapping):
        raise ValueError("GR00T meta/stats.json missing __fingerprints__")
    for feat in ("observation.state", "action"):
        exp_fp = _compute_groot_fingerprint(feat, features[feat])
        if fps_map.get(feat) != exp_fp:
            raise ValueError(f"GR00T __fingerprints__[{feat}] mismatch")
        entry = stats.get(feat)
        if not isinstance(entry, Mapping) or set(entry.keys()) != set(GROOT_STATS_KEYS):
            raise ValueError(f"GR00T stats[{feat}] must have strictly {GROOT_STATS_KEYS} (no 'count' bug)")
    ts_entry = stats.get("timestamp")
    if not isinstance(ts_entry, Mapping) or set(ts_entry.keys()) != set(GROOT_STATS_KEYS):
        raise ValueError(f"GR00T stats['timestamp'] must have strictly {GROOT_STATS_KEYS} (no 'count' bug)")

    ep_rows = [
        _loads_json_strict(ln, label="episodes.jsonl")
        for ln in (meta / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    eps_rows = [
        _loads_json_strict(ln, label="episodes_stats.jsonl")
        for ln in (meta / "episodes_stats.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tasks_rows = [
        _loads_json_strict(ln, label="tasks.jsonl")
        for ln in (meta / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    valid_task_ids = {int(r["task_index"]) for r in tasks_rows}
    n_ep = int(info["total_episodes"])
    if len(ep_rows) != n_ep or len(eps_rows) != n_ep or not valid_task_ids:
        raise ValueError(f"GR00T episode/task JSONL count mismatch: {len(ep_rows)}/{len(eps_rows)} vs {n_ep}")

    img_h, img_w = int(contract["image_hw"][0]), int(contract["image_hw"][1])
    cat_s: list[np.ndarray] = []
    cat_a: list[np.ndarray] = []
    cat_ts: list[np.ndarray] = []
    ep_tuples: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    global_cursor = 0
    for ep_idx in range(n_ep):
        er = ep_rows[ep_idx]
        if er.get("episode_index") != ep_idx or type(er.get("episode_index")) is not int:
            raise ValueError(f"GR00T episodes.jsonl out of order at {ep_idx}")
        ep_len = int(er["length"])
        ep_chunk = ep_idx // 1000
        pq_path = root / f"data/chunk-{ep_chunk:03d}/episode_{ep_idx:06d}.parquet"
        if not pq_path.is_file():
            raise FileNotFoundError(f"Missing GR00T episode parquet: {pq_path}")
        t = pq.read_table(pq_path)
        if any(c in t.column_names for c in EXCLUDED_LEAKY_COLUMNS):
            raise ValueError(f"GR00T parquet {pq_path.name} contains excluded leaky columns")
        if t.num_rows != ep_len:
            raise ValueError(f"GR00T parquet {pq_path.name} rows {t.num_rows} != {ep_len}")
        st = np.asarray(t["observation.state"].to_pylist(), dtype=np.float64)
        ac = np.asarray(t["action"].to_pylist(), dtype=np.float64)
        fr = np.asarray(t["frame_index"].to_pylist(), dtype=np.int64)
        gi = np.asarray(t["index"].to_pylist(), dtype=np.int64)
        ts = np.asarray(t["timestamp"].to_pylist(), dtype=np.float64)
        tk = np.asarray(t["task_index"].to_pylist(), dtype=np.int64)
        if st.shape != (ep_len, 12) or ac.shape != (ep_len, 12) or not (np.isfinite(st).all() and np.isfinite(ac).all()):
            raise ValueError(f"GR00T parquet {pq_path.name} invalid/non-finite state or action")
        _check_joint_limits_rad(st, f"groot.ep{ep_idx}.state", allow_relative=False)
        _check_joint_limits_rad(ac, f"groot.ep{ep_idx}.action", allow_relative=False)
        if not np.array_equal(fr, np.arange(ep_len, dtype=np.int64)):
            raise ValueError(f"GR00T episode {ep_idx} frame_index not contiguous")
        if not np.array_equal(gi, np.arange(global_cursor, global_cursor + ep_len, dtype=np.int64)):
            raise ValueError(f"GR00T episode {ep_idx} global index not contiguous")
        if abs(float(ts[0])) > 1e-5 or float(np.max(np.abs(ts - np.arange(ep_len) / float(M16_CONTROL_HZ)))) > 1e-4:
            raise ValueError(f"GR00T episode {ep_idx} timestamp cadence mismatch")
        if any(int(v) not in valid_task_ids for v in np.unique(tk).tolist()):
            raise ValueError(f"GR00T episode {ep_idx} references unknown task_index")

        esr = eps_rows[ep_idx]
        if type(esr.get("episode_index")) is not int or esr["episode_index"] != ep_idx:
            raise ValueError(f"GR00T episodes_stats.jsonl out of order at {ep_idx}")
        es_block = esr.get("stats")
        if not isinstance(es_block, Mapping):
            raise ValueError(f"GR00T episodes_stats.jsonl row {ep_idx} missing 'stats' object")
        for feat_name, mat_ep in (("observation.state", st), ("action", ac)):
            fe = es_block.get(feat_name)
            if not isinstance(fe, Mapping) or fe.get("count") != [ep_len]:
                raise ValueError(f"GR00T episodes_stats.jsonl row {ep_idx} {feat_name} count != [{ep_len}]")
            exp_ep_6 = _compute_vec_stats_6key(mat_ep)
            for sk in GROOT_STATS_KEYS:
                got_v = np.asarray(fe[sk], dtype=np.float64)
                if got_v.shape != (12,) or not np.isfinite(got_v).all() or float(np.max(np.abs(got_v - np.asarray(exp_ep_6[sk])))) > 1e-4:
                    raise ValueError(f"GR00T episodes_stats.jsonl row {ep_idx} {feat_name}[{sk}] mismatch")

        global_cursor += ep_len

        for cam_spec in modality["video"].values():
            vk = cam_spec["original_key"]
            mp4 = root / "videos" / f"chunk-{ep_chunk:03d}" / vk / f"episode_{ep_idx:06d}.mp4"
            _verify_real_mp4(mp4, expected_frames=ep_len, width=img_w, height=img_h, fps=M16_CONTROL_HZ)

        cat_s.append(st)
        cat_a.append(ac)
        cat_ts.append(ts)
        ep_tuples.append((ep_idx, ts, tk, st, ac))

    if global_cursor != int(info["total_frames"]):
        raise ValueError(f"GR00T total_frames mismatch: {global_cursor} != {info['total_frames']}")

    recomp_s = _compute_vec_stats_6key(np.concatenate(cat_s, axis=0))
    recomp_a = _compute_vec_stats_6key(np.concatenate(cat_a, axis=0))
    recomp_ts = _compute_vec_stats_6key(np.concatenate(cat_ts, axis=0)[:, None])
    for feat_name, recomp, exp_shape in (
        ("observation.state", recomp_s, (12,)),
        ("action", recomp_a, (12,)),
        ("timestamp", recomp_ts, (1,)),
    ):
        for k in GROOT_STATS_KEYS:
            vals = np.asarray(stats[feat_name][k], dtype=np.float64)
            if vals.shape != exp_shape or not np.isfinite(vals).all():
                raise ValueError(f"Invalid GR00T stats[{feat_name}][{k}]")
            if float(np.max(np.abs(vals - np.asarray(recomp[k])))) > 1e-4:
                raise ValueError(f"GR00T stats[{feat_name}][{k}] does not match actual parquet data")

    h = int(rel_h["horizon"])
    recomp_h, exp_n_win, _ = _compute_per_horizon_rel_stats(ep_tuples, h)
    if rel_h.get("stats_shape") != [h, 12] or int(rel_h.get("windows_count", -1)) != exp_n_win:
        raise ValueError("GR00T per-horizon stats shape/windows_count mismatch")
    for k in GROOT_STATS_KEYS:
        got_h = np.asarray(rel_h["action_relative_per_horizon"][k], dtype=np.float64)
        exp_h = np.asarray(recomp_h[k], dtype=np.float64)
        if got_h.shape != (h, 12) or not np.isfinite(got_h).all() or float(np.max(np.abs(got_h - exp_h))) > 1e-4:
            raise ValueError(f"GR00T per-horizon stats[{k}] mismatches actual parquet data")
    # Confirm gripper absolute bounds preserved across horizons.
    for gi in GRIPPER_ABSOLUTE_INDICES:
        if abs(float(stats["action"]["min"][gi]) - float(recomp_a["min"][gi])) > 1e-5:
            raise ValueError("GR00T absolute gripper min stat altered")

    return {
        "ok": True,
        "dataset_dir": str(root),
        "codebase_version": "v2.1",
        "total_episodes": n_ep,
        "total_frames": global_cursor,
        "rel_horizon": h,
        "has_rel_horizon_stats": True,
        "fingerprints": sorted(fps_map.keys()),
    }


# ---------------------------------------------------------------------------
# Cosmos3-Edge WAM contract: canvas tiers + dwell/home-aliasing audit
# ---------------------------------------------------------------------------


def compute_cosmos3_canvas_geometry(
    view_size: tuple[int, int] | Sequence[int],
    *,
    chunk_size: int = 16,
    spatial_compression: int = 16,
    temporal_compression: int = 4,
    latent_patch_size: int = 2,
) -> dict[str, Any]:
    """Compute exact 3-view Cosmos3 canvas tier (256 vs 480), padding, and token count."""
    if len(view_size) != 2 or any(type(v) is not int or v <= 0 or v % 2 != 0 for v in view_size):
        raise ValueError(f"view_size must be two positive even integers, got {view_size!r}")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive int, got {chunk_size!r}")
    vh, vw = int(view_size[0]), int(view_size[1])
    composed_h = vh + (vh // 2)
    composed_w = vw
    shorter = min(composed_h, composed_w)
    tier_name: str | None = None
    training_shift = 0.0
    for t_name, limit, shift in _COSMOS3_TIER_LIMITS:
        if shorter <= limit:
            tier_name = t_name
            training_shift = shift
            break
    if tier_name is None:
        raise ValueError(f"Composed frame {composed_h}x{composed_w} exceeds tier-480 limit")
    ratio_key, (canvas_w, canvas_h) = min(
        _COSMOS3_VIDEO_CANVAS_SIZES[tier_name].items(),
        key=lambda item: abs((composed_h / composed_w) - (item[1][1] / item[1][0])),
    )
    scale = min(canvas_w / composed_w, canvas_h / composed_h, 1.0)
    content_h = int(scale * composed_h + 0.5)
    content_w = int(scale * composed_w + 0.5)
    pad_right = canvas_w - content_w
    pad_bottom = canvas_h - content_h
    pad_mode = "replicate" if (pad_right >= content_w or pad_bottom >= content_h) else "reflect"
    latent_grid = [1 + int(chunk_size) // temporal_compression, canvas_h // spatial_compression, canvas_w // spatial_compression]
    gen_tokens = latent_grid[0] * (latent_grid[1] // latent_patch_size) * (latent_grid[2] // latent_patch_size)
    return {
        "view_size": [vh, vw],
        "composed_hw": [composed_h, composed_w],
        "tier": tier_name,
        "training_shift": training_shift,
        "aspect_ratio": ratio_key,
        "canvas_hw": [canvas_h, canvas_w],
        "canvas_pixels": canvas_h * canvas_w,
        "scale": round(scale, 6),
        "content_hw": [content_h, content_w],
        "pad_bottom": pad_bottom,
        "pad_right": pad_right,
        "pad_mode": pad_mode,
        "latent_grid_thw": latent_grid,
        "gen_video_tokens": gen_tokens,
        "per_view_canvas_hw": {
            "overview": [round(vh * scale), round(vw * scale)],
            "left_wrist": [round((vh // 2) * scale), round((vw // 2) * scale)],
            "right_wrist": [round((vh // 2) * scale), round((vw - vw // 2) * scale)],
        },
    }


def audit_cosmos3_dwell_and_aliasing(
    dataset_dir: str | Path,
    *,
    chunk_size: int = 16,
    min_idle_streak: int = 18,
    drop_n_last_frames: int = 65,
    static_eps_rad: float = 1e-4,
    legacy_clean100_36d_mode: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
    _validated: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit near-static idle streaks and arm-only start-home vs end-home pose aliasing."""
    validated = (
        _validated
        if _validated is not None
        else validate_lerobot_v3_source(
            dataset_dir,
            require_causal_36d=True,
            legacy_clean100_36d_mode=legacy_clean100_36d_mode,
            allow_seed_pools=allow_seed_pools,
        )
    )
    episodes = validated["episodes"]
    emb = canonical_so101_embodiment()
    home_arm_10 = np.concatenate([emb.q_home_left_rad[:5], emb.q_home_right_rad[:5]]).astype(np.float64)
    arm_idx = list(ARM_RELATIVE_INDICES)
    home_tol = math.radians(3.0)

    max_streak_all = 0
    flagged_streaks = 0
    start_home_ticks = 0
    end_home_ticks = 0
    end_home_ticks_after_drop = 0

    for _ep_id, _ts, _tk, _st, ac in episodes:
        t_len = int(ac.shape[0])
        if t_len <= 1:
            continue
        diffs = np.max(np.abs(np.diff(ac, axis=0)), axis=1)
        is_idle = diffs <= float(static_eps_rad)
        cur = 0
        for flag in is_idle.tolist():
            if flag:
                cur = cur + 1 if cur > 0 else 2
                max_streak_all = max(max_streak_all, cur)
            else:
                if cur >= int(min_idle_streak):
                    flagged_streaks += 1
                cur = 0
        if cur >= int(min_idle_streak):
            flagged_streaks += 1

        # Arm-only home pose check against calibrated folded_home_v1 (3 deg tolerance).
        at_home = np.max(np.abs(ac[:, arm_idx] - home_arm_10[None, :]), axis=1) <= home_tol
        s_cnt = 0
        for flag in at_home.tolist():
            if flag:
                s_cnt += 1
            else:
                break
        e_cnt = 0
        for flag in at_home[::-1].tolist():
            if flag:
                e_cnt += 1
            else:
                break
        start_home_ticks += s_cnt
        end_home_ticks += e_cnt
        trimmed = at_home[: max(0, t_len - int(drop_n_last_frames))]
        e_trim = 0
        for flag in trimmed[::-1].tolist():
            if flag:
                e_trim += 1
            else:
                break
        end_home_ticks_after_drop += e_trim

    raw_ratio = float(end_home_ticks) / float(max(1, start_home_ticks))
    trimmed_ratio = float(end_home_ticks_after_drop) / float(max(1, start_home_ticks))
    return {
        "episodes_audited": len(episodes),
        "chunk_size": int(chunk_size),
        "min_idle_streak_recommended": int(min_idle_streak),
        "drop_n_last_frames_recommended": int(drop_n_last_frames),
        "max_idle_streak_ticks": int(max_streak_all),
        "streaks_ge_min_idle": int(flagged_streaks),
        "start_home_ticks_total": int(start_home_ticks),
        "end_home_ticks_total": int(end_home_ticks),
        "end_to_start_home_ratio_raw": round(raw_ratio, 3),
        "end_to_start_home_ratio_after_drop": round(trimmed_ratio, 3),
    }


def export_cosmos3_wam_manifest(
    lerobot_v3_root: str | Path,
    out_dir: str | Path,
    *,
    view_size: tuple[int, int] = (256, 256),
    chunk_size: int = 16,
    min_idle_streak: int = 18,
    drop_n_last_frames: int = 65,
    task_prompt_override: str | None = None,
    legacy_clean100_36d_mode: bool = False,
    allow_seed_pools: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export non-mutating Cosmos3-Edge WAM contract rejecting unknown/unregistered tasks."""
    src = Path(lerobot_v3_root).expanduser().resolve()
    dst = Path(out_dir).expanduser().resolve()
    if dst == src or src in dst.parents:
        raise ValueError("out_dir must not overwrite or sit inside lerobot_v3_root")
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"out_dir already exists and is non-empty: {dst}")

    validated = validate_lerobot_v3_source(
        src,
        require_causal_36d=True,
        legacy_clean100_36d_mode=legacy_clean100_36d_mode,
        allow_seed_pools=allow_seed_pools,
    )
    src_manifest_sha = validated["source_manifest_sha256"]
    task_map: dict[int, str] = validated["tasks_by_index"]
    unique_prompts = sorted(set(task_map.values()))
    if len(unique_prompts) != 1:
        raise ValueError(
            f"Cosmos3 single-prompt contract requires exactly 1 unique task prompt in meta/tasks.parquet, got {unique_prompts}"
        )
    src_prompt = unique_prompts[0]
    registered_prompts = _registered_task_prompts()
    if src_prompt not in registered_prompts:
        raise ValueError(
            f"Unknown/unregistered task prompt in meta/tasks.parquet: {src_prompt!r}. "
            f"Refusing to fall back to cube handover prompt (registered tasks: {sorted(registered_prompts.values())})."
        )
    if task_prompt_override is not None and str(task_prompt_override) != src_prompt:
        raise ValueError(
            f"task_prompt_override {task_prompt_override!r} mismatches source meta/tasks.parquet prompt {src_prompt!r}"
        )

    canvas = compute_cosmos3_canvas_geometry(view_size, chunk_size=chunk_size)
    dwell = audit_cosmos3_dwell_and_aliasing(
        src,
        chunk_size=chunk_size,
        min_idle_streak=min_idle_streak,
        drop_n_last_frames=drop_n_last_frames,
        legacy_clean100_36d_mode=legacy_clean100_36d_mode,
        allow_seed_pools=allow_seed_pools,
        _validated=validated,
    )
    info_sha = sha256_file(src / "meta" / "info.json")
    matched_task_id = registered_prompts[src_prompt]

    prompt_receipt = {
        "schema_version": "so101_task_prompt_receipt_v2",
        "source_manifest_sha256": src_manifest_sha,
        "source_info_sha256": info_sha,
        "task_id": matched_task_id,
        "task_prompt": src_prompt,
        "task_prompt_sha256": hashlib.sha256(src_prompt.encode("utf-8")).hexdigest(),
    }
    prompt_path = _atomic_write_json(dst / "task_prompt_receipt.json", prompt_receipt)

    post_sha, _ = _compute_dir_manifest_sha256(src)
    if post_sha != src_manifest_sha:
        raise RuntimeError("Source dataset mutated during Cosmos3 contract export!")

    contract = {
        "schema_version": "so101_cosmos3_wam_contract_v2",
        "adapter_id": "cosmos3_wam_contract",
        "status": "experimental_cpu_contract_only",
        "bundles_training_stack": False,
        "source_manifest_sha256": src_manifest_sha,
        "source_info_sha256": info_sha,
        "task_id": matched_task_id,
        "task_prompt_receipt_sha256": sha256_file(prompt_path),
        "canvas_geometry": canvas,
        "dwell_and_aliasing_audit": dwell,
        "required_lora_guardrails": {
            "view_description": DEFAULT_VIEW_DESCRIPTION,
            "peft_lora_alpha": 32,
            "peft_full_training_modules": list(COSMOS3_FULL_TRAINING_MODULES),
            "load_action_modules": False,
            "policy_dtype": "float32",
            "mixed_precision": "bf16",
            "attn_implementation": "sdpa",
            "scheduler_rule": "scheduler_decay_steps >= steps > scheduler_warmup_steps",
            "cli_entry_warning": "Use --policy.type=cosmos3_edge --policy.pretrained_path=... rather than --policy.path=... to preserve chunk_size=16 defaults.",
        },
        "joint_order": list(CANONICAL_JOINT_ORDER_12D),
        "embodiment": canonical_so101_embodiment().to_dict(),
    }
    contract_path = _atomic_write_json(dst / "cosmos3_wam_contract.json", contract)
    return {
        "ok": True,
        "output_dir": str(dst),
        "contract_path": str(contract_path),
        "prompt_receipt_path": str(prompt_path),
        "contract": contract,
    }


def verify_cosmos3_wam_manifest(out_dir: str | Path, *, source_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(out_dir).expanduser().resolve()
    cp = root / "cosmos3_wam_contract.json"
    pp = root / "task_prompt_receipt.json"
    if not cp.is_file() or not pp.is_file():
        raise FileNotFoundError(f"Missing Cosmos3 contract files in {root}")
    contract = _load_json_strict(cp)
    prompt = _load_json_strict(pp)
    if contract.get("status") != "experimental_cpu_contract_only":
        raise ValueError(f"Cosmos3 contract status mismatch: {contract.get('status')!r}")
    if sha256_file(pp) != contract.get("task_prompt_receipt_sha256"):
        raise ValueError("task_prompt_receipt.json SHA mismatch")
    if contract.get("task_id") != prompt.get("task_id"):
        raise ValueError("Cosmos3 contract/prompt task_id mismatch")
    if contract.get("source_manifest_sha256") != prompt.get("source_manifest_sha256"):
        raise ValueError("Cosmos3 contract/prompt source_manifest_sha256 mismatch")
    g = contract["required_lora_guardrails"]
    if g.get("view_description") != DEFAULT_VIEW_DESCRIPTION:
        raise ValueError("Trap 1 violation: view_description mismatch")
    if g.get("peft_lora_alpha") != 32 or set(g.get("peft_full_training_modules", ())) != set(COSMOS3_FULL_TRAINING_MODULES):
        raise ValueError("Trap 2 violation: lora_alpha/full_training_modules mismatch")
    if g.get("load_action_modules") is not False:
        raise ValueError("Trap 2 violation: load_action_modules must be strict bool False")
    if g.get("policy_dtype") != "float32" or g.get("mixed_precision") != "bf16" or g.get("attn_implementation") != "sdpa":
        raise ValueError("Trap 3 violation: dtype/mixed_precision/attn_implementation mismatch")
    cg = contract["canvas_geometry"]
    dwell_cs = contract["dwell_and_aliasing_audit"]["chunk_size"]
    exp_cg = compute_cosmos3_canvas_geometry(cg["view_size"], chunk_size=dwell_cs)
    if cg != exp_cg:
        raise ValueError("Cosmos3 canvas_geometry mismatches recomputed geometry")
    reg = _registered_task_prompts()
    p_text = str(prompt.get("task_prompt", ""))
    if p_text not in reg or reg[p_text] != prompt.get("task_id"):
        raise ValueError(f"Cosmos3 prompt receipt references unknown/mismatched task: {p_text!r}")
    exp_prompt_sha = hashlib.sha256(p_text.encode("utf-8")).hexdigest()
    if exp_prompt_sha != prompt.get("task_prompt_sha256"):
        raise ValueError("task_prompt_sha256 mismatch")
    if source_dir is not None:
        src_root = Path(source_dir).expanduser().resolve()
        src_sha, _ = _compute_dir_manifest_sha256(src_root)
        if src_sha != contract.get("source_manifest_sha256"):
            raise ValueError("Cosmos3 source dataset manifest SHA mismatch")
        tt = pq.read_table(src_root / "meta" / "tasks.parquet")
        src_prompts = sorted(set(str(x) for x in tt["task"].to_pylist()))
        if src_prompts != [p_text]:
            raise ValueError(f"Cosmos3 prompt {p_text!r} mismatches source meta/tasks.parquet {src_prompts!r}")
    return {
        "ok": True,
        "output_dir": str(root),
        "task_id": prompt["task_id"],
        "tier": contract["canvas_geometry"]["tier"],
        "canvas_hw": contract["canvas_geometry"]["canvas_hw"],
        "gen_video_tokens": contract["canvas_geometry"]["gen_video_tokens"],
    }


__all__ = [
    "ARM_RELATIVE_INDICES",
    "COSMOS3_FULL_TRAINING_MODULES",
    "EXCLUDED_LEAKY_COLUMNS",
    "GRIPPER_ABSOLUTE_INDICES",
    "GROOT_MODALITY_SLICES",
    "GROOT_STATS_KEYS",
    "LEROBOT_STATS_KEYS_10",
    "MODEL_ADAPTER_REGISTRY",
    "PI05_CAMERA_RENAME_MAP",
    "PI05_SHORT_CAMERA_MAP",
    "REL_CS50_SENTINEL_NAME",
    "ModelAdapterSpec",
    "audit_cosmos3_dwell_and_aliasing",
    "build_groot_modality_json",
    "compute_cosmos3_canvas_geometry",
    "export_cosmos3_wam_manifest",
    "export_groot_v21_dataset",
    "export_pi05_rel_cs50_view",
    "get_model_adapter",
    "list_model_adapters",
    "validate_act_dataset",
    "validate_diffusion_dataset",
    "validate_groot_modality_spec",
    "validate_lerobot_v3_source",
    "verify_cosmos3_wam_manifest",
    "verify_groot_v21_dataset",
    "verify_pi05_rel_cs50_view",
    "verify_pi05_relative_roundtrip",
]
