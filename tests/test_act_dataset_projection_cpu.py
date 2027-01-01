"""Pure-CPU regression tests for explicit ACT dataset batch projection (causal12 + fresh 36D)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bimanual_so101.policies.act_adaptive import (
    ACT_ADAPTIVE_WHITELIST_KEYS,
    project_act_dataset_batch,
)
from bimanual_so101.policies.act_recipe import FORBIDDEN_LEAK_FEATURES
from bimanual_so101.policies.policy_inputs import (
    ACTION_FEATURE_KEY,
    ALLOWED_POLICY_INPUT_KEYS,
    IMAGE_FEATURE_KEYS,
    STATE_36D_AUX_KEY,
    STATE_FEATURE_KEY,
    sanitize_conditioning_inputs_12d,
    validate_policy_input_allowlist,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_ACT = REPO_ROOT / "scripts" / "train_act.py"


def _make_raw_batch(*, include_36d: bool, include_delta_norm_12: bool) -> dict[str, object]:
    batch: dict[str, object] = {
        IMAGE_FEATURE_KEYS[0]: "img_overview",
        IMAGE_FEATURE_KEYS[1]: "img_left_wrist",
        IMAGE_FEATURE_KEYS[2]: "img_right_wrist",
        STATE_FEATURE_KEY: "state_12d",
        ACTION_FEATURE_KEY: "action_12d",
        "action_is_pad": "pad_mask",
        "index": [0],
        "episode_index": [0],
        "frame_index": [0],
        "timestamp": [0.0],
        "task_index": [0],
    }
    if include_delta_norm_12:
        batch["action.delta_norm_12"] = "aux_delta_12"
    if include_36d:
        batch[STATE_36D_AUX_KEY] = "aux_state_36d"
    return batch


def test_project_act_batch_drops_delta_norm_12_on_causal12() -> None:
    raw = _make_raw_batch(include_36d=False, include_delta_norm_12=True)
    orig_keys = set(raw.keys())
    proj, dropped = project_act_dataset_batch(raw)

    assert set(raw.keys()) == orig_keys  # never mutates caller dict
    assert dropped == ["action.delta_norm_12"]
    assert tuple(proj.keys()) == ACT_ADAPTIVE_WHITELIST_KEYS
    for bad in FORBIDDEN_LEAK_FEATURES:
        assert bad not in proj

    san = sanitize_conditioning_inputs_12d(proj, allow_target_keys=True, strict_reject_36d=True)
    assert set(san.keys()) == {*ALLOWED_POLICY_INPUT_KEYS, ACTION_FEATURE_KEY}
    assert validate_policy_input_allowlist([k for k in san if k != ACTION_FEATURE_KEY], policy_type="act") == list(
        ALLOWED_POLICY_INPUT_KEYS
    )


def test_project_act_batch_drops_36d_and_delta_norm_12_on_fresh_export() -> None:
    raw = _make_raw_batch(include_36d=True, include_delta_norm_12=True)
    proj, dropped = project_act_dataset_batch(raw)

    assert dropped == ["action.delta_norm_12", STATE_36D_AUX_KEY]
    assert tuple(proj.keys()) == ACT_ADAPTIVE_WHITELIST_KEYS
    for bad in FORBIDDEN_LEAK_FEATURES:
        assert bad not in proj

    # Negative controls: unprojected 36D / target leakage still FAIL CLOSED!
    with pytest.raises(ValueError, match=STATE_36D_AUX_KEY):
        sanitize_conditioning_inputs_12d(raw, allow_target_keys=True, strict_reject_36d=True)
    with pytest.raises(ValueError, match="target key"):
        validate_policy_input_allowlist([*ALLOWED_POLICY_INPUT_KEYS, "action.delta_norm_12"], policy_type="act")
    with pytest.raises(ValueError, match=STATE_36D_AUX_KEY):
        validate_policy_input_allowlist([*ALLOWED_POLICY_INPUT_KEYS, STATE_36D_AUX_KEY], policy_type="act")


def _write_synthetic_dataset(root: Path, *, include_36d: bool, include_delta_norm_12: bool) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True)
    features: dict[str, object] = {
        STATE_FEATURE_KEY: {"dtype": "float32", "shape": [12]},
        ACTION_FEATURE_KEY: {"dtype": "float32", "shape": [12]},
        **{k: {"dtype": "video", "shape": [3, 480, 480]} for k in IMAGE_FEATURE_KEYS},
    }
    if include_delta_norm_12:
        features["action.delta_norm_12"] = {"dtype": "float32", "shape": [12]}
    if include_36d:
        features[STATE_36D_AUX_KEY] = {"dtype": "float32", "shape": [36]}
    (meta / "info.json").write_text(json.dumps({"features": features}), encoding="utf-8")
    (meta / "stats.json").write_text(json.dumps({k: {} for k in features}), encoding="utf-8")
    manifest = {
        "meta/info.json": hashlib.sha256((meta / "info.json").read_bytes()).hexdigest(),
        "meta/stats.json": hashlib.sha256((meta / "stats.json").read_bytes()).hexdigest(),
    }
    mf_path = root / "sha256_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mf_path


@pytest.mark.parametrize(
    "label,include_36d,include_delta_norm_12",
    [
        ("clean100_causal12", False, True),
        ("fresh_36d_export", True, True),
    ],
)
def test_train_act_cli_dry_run_documents_explicit_projection_for_both_schemas(
    tmp_path: Path, label: str, include_36d: bool, include_delta_norm_12: bool
) -> None:
    ds_root = tmp_path / label
    mf_path = _write_synthetic_dataset(ds_root, include_36d=include_36d, include_delta_norm_12=include_delta_norm_12)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAIN_ACT),
            "--recipe",
            "adaptive_1792k",
            "--dataset-dir",
            str(ds_root),
            "--sha256-manifest",
            str(mf_path),
            "--output-dir",
            str(tmp_path / f"out_{label}"),
            "--custom-ablation",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dataset_batch_projection"] == "explicit_12d_whitelist_drop_aux"
    assert plan["input_allowlist_verified"] is True
    assert "action.delta_norm_12" in plan["excluded_features"]
    assert STATE_36D_AUX_KEY in plan["excluded_features"]
    assert plan["whitelisted_inputs"] == list(ALLOWED_POLICY_INPUT_KEYS)
