#!/usr/bin/env python3
"""Verify bundled/local SO-101 assets or run CPU-only USD derivation stages (A & C).

IMPORTANT — NOT FULLY SELF-CONTAINED FOR LIVE GPU SIMULATION:
NVIDIA-derived SO-101 USD binaries and proprietary ``omni.physx`` runtime libraries are
NOT redistributed in this repository. To run live simulation you must either:
  (a) provide a pre-qualified ``source_physx_native_hulls_GEOMETRY_ONLY.usd`` matching the
      expected SHA-256 (``--robot-usd-path`` or ``SO101_ROBOT_USD_PATH``), OR
  (b) derive it yourself via the 3-stage provenance chain below:
        Stage A (CPU, supported here): ``--compose-camera`` merges standard + SysID USDs.
        Stage B (EXTERNAL prerequisite): legacy Isaac Sim 6.2 Kit
                 ``omni.physx.get_physx_cooking_interface()`` readback (NOT exposed in
                 kit-less Isaac Lab 3.1 ``ovphysx``) produces ``manifest.json`` + hull JSONs.
        Stage C (CPU, supported here): ``--bake-hulls`` validates & bakes 197 hulls to USD.

Never downloads proprietary vendor assets automatically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import (
    ASSET_MANIFEST_JSON_PATH,
    REPO_ROOT,
    resolve_robot_usd_path,
)
from bimanual_so101.data.clean100_manifest import sha256_file


def inspect_assets(robot_usd_override: Path | None = None) -> dict[str, Any]:
    manifest = json.loads(ASSET_MANIFEST_JSON_PATH.read_text(encoding="utf-8"))
    bundled = []
    for item in manifest["bundled_assets"]:
        p = REPO_ROOT / item["path"]
        exists = p.is_file()
        digest = sha256_file(p) if exists else None
        bundled.append(
            {
                "path": item["path"],
                "role": item["role"],
                "license": item["license"],
                "present": exists,
                "sha256_ok": digest == item["sha256"],
            }
        )

    ext_spec = manifest["external_local_assets_not_redistributed"][0]
    local_usd = resolve_robot_usd_path(robot_usd_override, must_exist=False)
    usd_exists = local_usd.is_file()
    usd_sha = sha256_file(local_usd) if usd_exists else None
    return {
        "redistribution_policy": manifest["redistribution_policy"],
        "self_contained_for_live_gpu_sim": False,
        "external_prerequisite_summary": (
            "Live GPU simulation requires a user-provided NVIDIA-licensed qualified SO-101 USD "
            "(197 PhysX cooked hulls/arm) OR completing Stage A (--compose-camera, CPU) -> "
            "Stage B (external legacy Isaac Sim 6.2 Kit omni.physx cooking readback) -> "
            "Stage C (--bake-hulls, CPU)."
        ),
        "bundled_assets": bundled,
        "external_robot_usd": {
            "target": ext_spec["local_target"],
            "checked_path_present": usd_exists,
            "sha256_match": usd_sha == ext_spec["expected_sha256"] if usd_exists else False,
            "expected_sha256": ext_spec["expected_sha256"],
            "expected_bytes": ext_spec["expected_bytes"],
            "license_note": ext_spec["license_note"],
            "upstream_sources": ext_spec["upstream_sources"],
        },
        "derivation_stages": [
            "1. Review and accept NVIDIA Omniverse / Isaac Sim Asset License terms and download both upstream SO-101 USD packs locally.",
            "2. Stage A (CPU, supported here): `python scripts/prepare_robot_assets.py --compose-camera --standard-usd <std.usd> --sysid-usd <sysid.usda> --output assets/local/robotstudio_camera.usda`.",
            "3. Stage B (EXTERNAL legacy Isaac Sim 6.2 Kit prerequisite): capture 197 native cooked hulls via `omni.physx.get_physx_cooking_interface().request_convex_collision_representation(..., run_asynchronously=False)` into `manifest.json` + hull JSON files (kit-less Isaac Lab 3.1 `ovphysx` does not expose this API).",
            "4. Stage C (CPU, supported here): `python scripts/prepare_robot_assets.py --bake-hulls --base-usd assets/local/robotstudio_camera.usda --hulls-manifest <manifest.json> --output assets/local/source_physx_native_hulls_GEOMETRY_ONLY.usd`.",
            "5. Re-run `python scripts/prepare_robot_assets.py --verify-only` (or pass `--robot-usd-path` / set `SO101_ROBOT_USD_PATH`).",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot-usd-path", type=Path, default=None, help="Optional explicit path to local robot USD.")
    parser.add_argument(
        "--verify-bundle",
        type=Path,
        default=None,
        help="Verify all 21 portable_dual_assets dependencies against the producer-pinned manifest SHA-256.",
    )
    parser.add_argument(
        "--bootstrap-hf",
        nargs="?",
        const="rynem8/so101-newton-assets@1fb06e073937dbce5c363fd9750130aac0e85bff",
        default=None,
        help="Explicit opt-in Hugging Face dataset repo[@rev] to download portable_dual_assets into --out-dir and SHA-256 verify (never automatic).",
    )
    parser.add_argument(
        "--bootstrap-box-source",
        nargs="?",
        const="rynem8/so101-newton-assets@1fb06e073937dbce5c363fd9750130aac0e85bff",
        default=None,
        help="Explicit opt-in Hugging Face dataset repo[@rev] to download handled_box_source_bundle into --out-dir and verify via SourceBundle.load.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional pinned Git revision/SHA for --bootstrap-hf.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination directory for --bootstrap-hf.",
    )
    parser.add_argument(
        "--expected-manifest-sha256",
        default="046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69",
        help="Producer-pinned portable_manifest.json SHA-256 for --verify-bundle.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Exit non-zero if bundled hashes fail OR local external robot USD is missing/mismatched.",
    )
    parser.add_argument("--compose-camera", action="store_true", help="Run CPU Stage A camera composition.")
    parser.add_argument("--standard-usd", type=Path, default=None, help="User-provided standard SO-101 USD (Stage A).")
    parser.add_argument("--sysid-usd", type=Path, default=None, help="User-provided SysID SO-101 USD (Stage A).")
    parser.add_argument("--bake-hulls", action="store_true", help="Run CPU Stage C cooked-hull baking.")
    parser.add_argument("--base-usd", type=Path, default=None, help="Base USD for Stage C hull baking.")
    parser.add_argument("--hulls-manifest", type=Path, default=None, help="omni.physx readback manifest.json (Stage C).")
    parser.add_argument("--output", type=Path, default=None, help="Fresh output USD/USDA path for Stage A or C.")
    parser.add_argument(
        "--expected-hull-count",
        type=int,
        default=197,
        help="Expected total baked hulls for Stage C (default: 197; pass -1 to skip).",
    )
    args = parser.parse_args(argv)

    if args.compose_camera and args.bake_hulls:
        parser.error("Choose either --compose-camera or --bake-hulls, not both.")

    if args.compose_camera:
        if args.standard_usd is None or args.sysid_usd is None or args.output is None:
            parser.error("--compose-camera requires --standard-usd, --sysid-usd, and --output.")
        from bimanual_so101.sim.robot_usd_builder import compose_camera_usd

        report = compose_camera_usd(args.standard_usd, args.sysid_usd, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.bake_hulls:
        if args.base_usd is None or args.hulls_manifest is None or args.output is None:
            parser.error("--bake-hulls requires --base-usd, --hulls-manifest, and --output.")
        from bimanual_so101.sim.robot_usd_builder import bake_cooked_hulls_usd

        expected = None if int(args.expected_hull_count) < 0 else int(args.expected_hull_count)
        report = bake_cooked_hulls_usd(
            args.base_usd,
            args.hulls_manifest,
            args.output,
            expected_hull_count=expected,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.verify_bundle is not None or args.bootstrap_hf is not None or args.bootstrap_box_source is not None:
        import sys
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from prepare_portable_dual_assets import bootstrap_box_source_bundle, bootstrap_hf_bundle, verify_portable_bundle

        try:
            if args.bootstrap_hf is not None:
                if args.out_dir is None:
                    parser.error("--bootstrap-hf requires --out-dir <empty_or_new_dir>.")
                rep = bootstrap_hf_bundle(
                    args.bootstrap_hf,
                    args.out_dir,
                    revision=args.revision,
                    expected_manifest_sha256=args.expected_manifest_sha256,
                )
            elif args.bootstrap_box_source is not None:
                if args.out_dir is None:
                    parser.error("--bootstrap-box-source requires --out-dir <empty_or_new_dir>.")
                rep = bootstrap_box_source_bundle(
                    args.bootstrap_box_source,
                    args.out_dir,
                    revision=args.revision,
                )
            else:
                rep = verify_portable_bundle(args.verify_bundle, expected_manifest_sha256=args.expected_manifest_sha256)
            print(json.dumps(rep, indent=2))
            return 0
        except (ValueError, OSError, RuntimeError) as exc:
            print(json.dumps({"status": "HOLD_PORTABLE_BUNDLE_VERIFY", "error": str(exc), "gpu_touched": False}, indent=2))
            return 4

    report = inspect_assets(args.robot_usd_path)
    print(json.dumps(report, indent=2))
    bundled_ok = all(x["present"] and x["sha256_ok"] for x in report["bundled_assets"])
    ext_ok = bool(report["external_robot_usd"]["checked_path_present"] and report["external_robot_usd"]["sha256_match"])
    if args.verify_only:
        return 0 if (bundled_ok and ext_ok) else 1
    return 0 if bundled_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
