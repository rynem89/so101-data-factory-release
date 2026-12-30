#!/usr/bin/env python3
"""Verify a LeRobot v3.0 dataset for schema compliance, SHA-256 integrity, and 36D causality."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bimanual_so101.data.clean100_manifest import (
    audit_lerobot_dataset_causality,
    load_clean100_sha256_manifest,
    sha256_file,
    verify_dataset_sha256,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Path to lerobot_v3_dataset/ directory.")
    integrity = parser.add_mutually_exclusive_group()
    integrity.add_argument("--check-clean100-sha256", action="store_true", help="Verify all 306 SHA-256 entries against the historical private canonical manifest.")
    integrity.add_argument("--sha256-manifest", type=Path, help="Verify the separate 306-file Clean100 derivative payload manifest (not the historical canonical manifest).")
    integrity.add_argument("--factory-manifest", type=Path, help="Verify complete fresh factory payload, exact caller-pinned SHA256, any episode count.")
    parser.add_argument("--expected-manifest-sha256", help="Trusted expected SHA-256 of the separate derivative manifest; mandatory with --sha256-manifest.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--require-causal-36d", action="store_true", help="Require complete 36D schema and fail if state_deployable_36d[24:36] is absent, partial, or leaks current-tick action[t].")
    mode_grp.add_argument("--require-causal12-only", action="store_true", help="Require an explicit 12D-only schema with observation.state_deployable_36d absent across data, info, stats, and contract.")
    args = parser.parse_args(argv)

    manifest_arg=args.sha256_manifest or args.factory_manifest
    if bool(manifest_arg) != bool(args.expected_manifest_sha256):
        parser.error("--sha256-manifest or --factory-manifest must include --expected-manifest-sha256")
    if manifest_arg and sha256_file(manifest_arg) != args.expected_manifest_sha256:
        parser.error("Derivative payload manifest SHA-256 does not match trusted expected digest")
    audit = audit_lerobot_dataset_causality(args.dataset_dir)
    ok = (
        audit["codebase_version"] == "v3.0"
        and int(audit["fps"] or 0) == 20
        and audit["has_state_12d"]
        and audit["has_action_12d"]
        and audit["tasks_parquet_present"]
        and not audit["tasks_jsonl_present"]
        and len(audit["cameras_present"]) == 3
        and audit["schema_mode"] != "inconsistent_partial_36d"
    )
    if args.require_causal_36d:
        ok = (
            ok
            and audit["schema_mode"] == "state36_with_aux"
            and audit["state_36d_audit"] is not None
            and bool(audit["state_36d_audit"]["causal_prev_action_verified"])
        )
    if args.require_causal12_only:
        ok = ok and audit["schema_mode"] == "causal12_only" and not audit["has_state_36d"]

    sha_report = None
    if args.check_clean100_sha256:
        sha_report = verify_dataset_sha256(args.dataset_dir, load_clean100_sha256_manifest())
        ok = ok and bool(sha_report["verified"])

    if args.sha256_manifest:
        sha_report = verify_dataset_sha256(args.dataset_dir, load_clean100_sha256_manifest(args.sha256_manifest))
        sha_report["manifest_sha256"] = sha256_file(args.sha256_manifest)
        ok = ok and bool(sha_report["verified"])
    if args.factory_manifest:
        from bimanual_so101.data.dataset_manifest import freeze_factory_dataset
        frozen,_=freeze_factory_dataset(args.dataset_dir,args.factory_manifest,args.expected_manifest_sha256)
        sha_report={"verified":True,"generic_factory_freeze":frozen}
    print(json.dumps({"ok": ok, "audit": audit, "sha256": sha_report}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
