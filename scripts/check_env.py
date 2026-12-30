#!/usr/bin/env python3
"""CPU-safe environment, dependency, asset SHA-256, and manifest integrity check."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import (
    ASSET_MANIFEST_JSON_PATH,
    REPO_ROOT,
    resolve_robot_usd_path,
)
from bimanual_so101.data.clean100_manifest import (
    load_clean100_manifest,
    load_clean100_sha256_manifest,
    sha256_file,
    verify_seed_splits_disjoint,
)

CHECKED_PACKAGES = (
    "numpy",
    "scipy",
    "pyarrow",
    "torch",
    "torchvision",
    "isaaclab",
    "newton",
    "ovphysx",
    "ovrtx",
    "lerobot",
    "diffusers",
    "safetensors",
    "av",
)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_check(*, strict_assets: bool = False) -> dict[str, Any]:
    asset_manifest = json.loads(ASSET_MANIFEST_JSON_PATH.read_text(encoding="utf-8"))
    bundled_checks = []
    bundled_ok = True
    for entry in asset_manifest["bundled_assets"]:
        fp = REPO_ROOT / entry["path"]
        exists = fp.is_file()
        actual_sha = sha256_file(fp) if exists else None
        ok = exists and actual_sha == entry["sha256"]
        bundled_ok = bundled_ok and ok
        bundled_checks.append(
            {
                "path": entry["path"],
                "exists": exists,
                "sha256_match": ok,
                "actual_sha256": actual_sha,
            }
        )

    robot_usd_path = resolve_robot_usd_path(must_exist=False)
    robot_usd_present = robot_usd_path.is_file()
    clean100 = load_clean100_manifest()
    sha_manifest = load_clean100_sha256_manifest()
    splits = verify_seed_splits_disjoint()

    ok = bundled_ok and splits["disjoint"] and (robot_usd_present or not strict_assets)
    return {
        "ok": ok,
        "python": sys.version.split()[0],
        "repo_root": str(REPO_ROOT),
        "packages": {name: _pkg_version(name) for name in CHECKED_PACKAGES},
        "bundled_assets": bundled_checks,
        "external_robot_usd": {
            "expected_path": str(robot_usd_path.relative_to(REPO_ROOT))
            if robot_usd_path.is_relative_to(REPO_ROOT)
            else "<custom-path>",
            "present": robot_usd_present,
            "note": (
                "Present locally."
                if robot_usd_present
                else "Not present (expected on CPU-only checkouts; see scripts/prepare_robot_assets.py)."
            ),
        },
        "clean100_manifest": {
            "total_episodes": clean100["total_episodes"],
            "total_frames": clean100["total_frames"],
            "sha256_entries": len(sha_manifest),
        },
        "seed_splits": splits,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-assets", action="store_true", help="Fail if external local robot USD is absent.")
    args = parser.parse_args(argv)
    report = run_check(strict_assets=bool(args.strict_assets))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
