"""Portable repository path resolution with zero personal or sibling-repo fallbacks."""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def validate_portable_manifest_key(key: str) -> PurePosixPath:
    """Validate a POSIX-style relative manifest key identically on Linux and Windows.

    Rejects empty strings, NUL/control characters, backslashes, leading ``/`` or UNC
    prefixes (``//server/...``), Windows drive letters (``C:...``), ``.`` / ``..``
    segments, empty segments, and non-canonical relative forms.
    """
    if not isinstance(key, str) or not key:
        raise ValueError(f"Manifest key must be a non-empty string, got {key!r}")
    if "\x00" in key or any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
        raise ValueError(f"Manifest key contains control characters: {key!r}")
    if "\\" in key:
        raise ValueError(f"Manifest key must use POSIX forward slashes: {key!r}")
    if key.startswith("/") or key.startswith("//"):
        raise ValueError(f"Manifest key must be relative (no leading slash or UNC prefix): {key!r}")
    if _WIN_DRIVE_RE.match(key):
        raise ValueError(f"Manifest key must not include a Windows drive letter: {key!r}")
    rel = PurePosixPath(key)
    parts = key.split("/")
    if rel.is_absolute() or any(p in ("", ".", "..") for p in parts) or ":" in parts[0]:
        raise ValueError(f"Invalid relative manifest key: {key!r}")
    if rel.as_posix() != key:
        raise ValueError(f"Non-canonical manifest key: {key!r}")
    return rel


def resolve_safe_manifest_path(root: Path, key: str, *, require_file: bool = True) -> Path:
    """Resolve a validated POSIX manifest key safely inside ``root`` (no symlinks or escape)."""
    rel = validate_portable_manifest_key(key)
    root_real = Path(os.path.realpath(root))
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink component rejected in manifest path: {key!r}")
    cand_real = Path(os.path.realpath(cur))
    if not cand_real.is_relative_to(root_real):
        raise ValueError(f"Manifest path escapes dataset root: {key!r}")
    if require_file and not cur.is_file():
        raise ValueError(f"Manifest payload file missing: {key!r}")
    return cur

# src/bimanual_so101/core/paths.py -> parents[3] is repository root
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
CONFIGS_DIR: Path = REPO_ROOT / "configs"
ASSETS_DIR: Path = REPO_ROOT / "assets"
LOCAL_ASSETS_DIR: Path = ASSETS_DIR / "local"
MANIFESTS_DIR: Path = REPO_ROOT / "manifests"
RESULTS_DIR: Path = REPO_ROOT / "results"
HEX_PRISM_USDA_PATH: Path = ASSETS_DIR / "hex_prism.usda"
CAMERA_SPECS_JSON_PATH: Path = CONFIGS_DIR / "camera_specs.json"
CAMERA_PRESETS_LIBRARY_PATH: Path = CONFIGS_DIR / "camera_presets_library.json"
CLUTTER_GEOMETRY_JSON_PATH: Path = CONFIGS_DIR / "clutter_geometry.json"
HOME_POSE_PRESETS_JSON_PATH: Path = CONFIGS_DIR / "home_pose_presets.json"
ARM_LAYOUT_PRESETS_JSON_PATH: Path = CONFIGS_DIR / "arm_layout_presets.json"
ASSET_MANIFEST_JSON_PATH: Path = CONFIGS_DIR / "asset_manifest.json"
SEED_SPLITS_JSON_PATH: Path = MANIFESTS_DIR / "seed_splits.json"
CLEAN100_MANIFEST_JSON_PATH: Path = MANIFESTS_DIR / "clean100_manifest.json"
CLEAN100_SHA256_MANIFEST_JSON_PATH: Path = MANIFESTS_DIR / "clean100_sha256_manifest.json"

DEFAULT_ROBOT_USD_FILENAME = "source_physx_native_hulls_GEOMETRY_ONLY.usd"
ROBOT_USD_ENV_VAR = "SO101_ROBOT_USD_PATH"
LEROBOT_PYTHON_ENV_VAR = "LEROBOT_PYTHON"
SEED_PARQUET_ENV_VAR = "SO101_SEED_PARQUET"


def resolve_robot_usd_path(cli_override: str | Path | None = None, *, must_exist: bool = True) -> Path:
    """Resolve the locally prepared SO-101 robot USD path.

    Priority:
    1. Explicit ``cli_override`` argument
    2. ``SO101_ROBOT_USD_PATH`` environment variable
    3. ``<repo>/assets/local/source_physx_native_hulls_GEOMETRY_ONLY.usd``

    Never searches outside the repository or falls back to proprietary/personal paths.
    """
    if cli_override is not None and str(cli_override).strip():
        candidate = Path(cli_override).expanduser().resolve()
    elif os.environ.get(ROBOT_USD_ENV_VAR, "").strip():
        candidate = Path(os.environ[ROBOT_USD_ENV_VAR]).expanduser().resolve()
    else:
        candidate = (LOCAL_ASSETS_DIR / DEFAULT_ROBOT_USD_FILENAME).resolve()

    if must_exist and not candidate.is_file():
        raise FileNotFoundError(
            f"Robot USD asset not found: {candidate}. "
            "NVIDIA-derived SO-101 USD binaries are NOT redistributed in this repository. "
            "Run `python scripts/prepare_robot_assets.py` for upstream acquisition and local "
            "preparation instructions, or pass `--robot-usd-path` / set `SO101_ROBOT_USD_PATH`."
        )
    return candidate


def resolve_lerobot_python(cli_override: str | Path | None = None) -> str:
    """Resolve the Python interpreter for the isolated LeRobot v0.7.1 environment."""
    if cli_override is not None and str(cli_override).strip():
        return str(Path(cli_override).expanduser())
    env_val = os.environ.get(LEROBOT_PYTHON_ENV_VAR, "").strip()
    if env_val:
        return str(Path(env_val).expanduser())
    return "python3"


__all__ = [
    "ARM_LAYOUT_PRESETS_JSON_PATH",
    "ASSETS_DIR",
    "ASSET_MANIFEST_JSON_PATH",
    "CAMERA_PRESETS_LIBRARY_PATH",
    "CAMERA_SPECS_JSON_PATH",
    "CLEAN100_MANIFEST_JSON_PATH",
    "CLEAN100_SHA256_MANIFEST_JSON_PATH",
    "CLUTTER_GEOMETRY_JSON_PATH",
    "CONFIGS_DIR",
    "DEFAULT_ROBOT_USD_FILENAME",
    "HEX_PRISM_USDA_PATH",
    "HOME_POSE_PRESETS_JSON_PATH",
    "LEROBOT_PYTHON_ENV_VAR",
    "LOCAL_ASSETS_DIR",
    "MANIFESTS_DIR",
    "REPO_ROOT",
    "RESULTS_DIR",
    "ROBOT_USD_ENV_VAR",
    "SEED_PARQUET_ENV_VAR",
    "SEED_SPLITS_JSON_PATH",
    "resolve_lerobot_python",
    "resolve_robot_usd_path",
    "resolve_safe_manifest_path",
    "validate_portable_manifest_key",
]
