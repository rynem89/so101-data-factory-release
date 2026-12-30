"""Strict 12D-only policy conditioning allowlist and Diffusion config projection.

Zero top-level ``torch`` or ``lerobot`` imports so CPU checks run portably in any env.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CAMERA_KEYS: tuple[str, ...] = ("overview", "left_wrist", "right_wrist")
IMAGE_FEATURE_KEYS: tuple[str, ...] = tuple(f"observation.images.{k}" for k in CAMERA_KEYS)
STATE_FEATURE_KEY: str = "observation.state"
ACTION_FEATURE_KEY: str = "action"
STATE_36D_AUX_KEY: str = "observation.state_deployable_36d"
ENV_STATE_KEY: str = "observation.environment_state"

ALLOWED_POLICY_INPUT_KEYS: tuple[str, ...] = (*IMAGE_FEATURE_KEYS, STATE_FEATURE_KEY)
ALLOWED_TARGET_KEYS: tuple[str, ...] = (ACTION_FEATURE_KEY, "action.delta_norm_12")
FORBIDDEN_POLICY_INPUT_KEYS: tuple[str, ...] = (
    STATE_36D_AUX_KEY,
    ENV_STATE_KEY,
    ACTION_FEATURE_KEY,
    "action.delta_norm_12",
)


def _feature_shape_tuple(value: Any) -> tuple[int, ...] | None:
    if isinstance(value, Mapping):
        raw = value.get("shape")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            return tuple(int(x) for x in raw)
        return None
    if hasattr(value, "shape"):
        raw = getattr(value, "shape")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            return tuple(int(x) for x in raw)
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(int(x) for x in value)
    return None


def _is_env_feature(key: str, value: Any) -> bool:
    if key == ENV_STATE_KEY or "environment_state" in key:
        return True
    if isinstance(value, Mapping):
        ft = str(value.get("type", "")).upper()
        if ft == "ENV":
            return True
    ftype = getattr(value, "type", None)
    if ftype is not None:
        name = str(getattr(ftype, "name", ftype)).upper()
        if name == "ENV" or name.endswith(".ENV"):
            return True
    return False


def validate_policy_input_allowlist(
    input_features: Mapping[str, Any] | Sequence[str],
    *,
    policy_type: str = "act",
) -> list[str]:
    """Validate that policy inputs are strictly the ordered 3 cameras + 12D ``observation.state``.

    Rejects ``observation.state_deployable_36d``, any ``action*`` key, any ``ENV`` feature,
    and any extra non-allowlisted key.
    """
    if isinstance(input_features, Mapping):
        keys = [str(k) for k in input_features.keys()]
        mapping: Mapping[str, Any] | None = input_features
    else:
        keys = [str(k) for k in input_features]
        mapping = None

    for k in keys:
        if k == STATE_36D_AUX_KEY:
            raise ValueError(f"{policy_type}: forbidden leaked auxiliary feature {k!r} in policy inputs")
        if k.startswith("action"):
            raise ValueError(f"{policy_type}: target key {k!r} must not enter policy inputs")
        val = mapping[k] if mapping is not None else None
        if _is_env_feature(k, val):
            raise ValueError(f"{policy_type}: forbidden ENV feature {k!r} in policy inputs")

    expected = list(ALLOWED_POLICY_INPUT_KEYS)
    if keys != expected:
        raise ValueError(
            f"{policy_type}: policy inputs must match exact ordered 12D allowlist {expected}, got {keys}"
        )

    if mapping is not None:
        st_shape = _feature_shape_tuple(mapping[STATE_FEATURE_KEY])
        if st_shape is not None and st_shape != (12,):
            raise ValueError(f"{policy_type}: {STATE_FEATURE_KEY} must have shape (12,), got {st_shape}")
        for img_k in IMAGE_FEATURE_KEYS:
            img_shape = _feature_shape_tuple(mapping[img_k])
            if img_shape is not None and (len(img_shape) != 3 or img_shape[0] != 3):
                raise ValueError(f"{policy_type}: visual input {img_k!r} must have shape (3, H, W), got {img_shape}")
    return expected


def sanitize_conditioning_inputs_12d(
    batch: Mapping[str, Any],
    *,
    allow_target_keys: bool = True,
    strict_reject_36d: bool = True,
) -> dict[str, Any]:
    """Filter a batch dict to allowlisted 12D conditioning inputs (and optional target keys).

    Raises ``ValueError`` when ``observation.state_deployable_36d`` is injected and
    ``strict_reject_36d=True`` so leaked 36D cannot silently enter policy conditioning.
    """
    if strict_reject_36d and STATE_36D_AUX_KEY in batch:
        raise ValueError(
            f"Rejected forbidden auxiliary feature {STATE_36D_AUX_KEY!r} from policy conditioning batch"
        )
    out: dict[str, Any] = {}
    for k in ALLOWED_POLICY_INPUT_KEYS:
        if k in batch:
            out[k] = batch[k]
    if allow_target_keys:
        for k in ALLOWED_TARGET_KEYS:
            if k in batch:
                out[k] = batch[k]
    return out


def project_diffusion_config_12d_in_memory(
    config_source: Path | str | Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project a saved Diffusion config in memory to 12D + 3 cameras without touching disk.

    If ``observation.state_deployable_36d`` is present in ``input_features`` (or
    ``policy.input_features`` for a LeRobot ``train_config.json``), it is removed in memory
    and recorded in the returned receipt bound to the exact saved config SHA-256.
    """
    if isinstance(config_source, (Path, str)):
        cfg_path = Path(config_source)
        raw_bytes = cfg_path.read_bytes()
        saved_sha = hashlib.sha256(raw_bytes).hexdigest()
        loaded = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected JSON object in Diffusion config: {cfg_path}")
        projected = copy.deepcopy(dict(loaded))
    else:
        canon = json.dumps(dict(config_source), sort_keys=True, separators=(",", ":")).encode("utf-8")
        saved_sha = hashlib.sha256(canon).hexdigest()
        projected = copy.deepcopy(dict(config_source))

    if isinstance(projected.get("policy"), Mapping) and isinstance(projected["policy"].get("input_features"), Mapping):
        feats = projected["policy"]["input_features"]
        target_path = "policy.input_features"
    elif isinstance(projected.get("input_features"), Mapping):
        feats = projected["input_features"]
        target_path = "input_features"
    else:
        raise ValueError("Diffusion config is missing an input_features mapping")

    removed_keys: list[str] = []
    if STATE_36D_AUX_KEY in feats:
        feats.pop(STATE_36D_AUX_KEY)
        removed_keys.append(STATE_36D_AUX_KEY)

    selected = validate_policy_input_allowlist(feats, policy_type="diffusion")
    receipt = {
        "schema_version": "diffusion_12d_config_projection_v1",
        "saved_config_sha256": saved_sha,
        "feature_section": target_path,
        "removed_keys": removed_keys,
        "selected_input_keys": selected,
        "has_env_feature": False,
        "saved_files_mutated": False,
    }
    return projected, receipt


__all__ = [
    "ACTION_FEATURE_KEY",
    "ALLOWED_POLICY_INPUT_KEYS",
    "ALLOWED_TARGET_KEYS",
    "CAMERA_KEYS",
    "ENV_STATE_KEY",
    "FORBIDDEN_POLICY_INPUT_KEYS",
    "IMAGE_FEATURE_KEYS",
    "STATE_36D_AUX_KEY",
    "STATE_FEATURE_KEY",
    "project_diffusion_config_12d_in_memory",
    "sanitize_conditioning_inputs_12d",
    "validate_policy_input_allowlist",
]
