#!/usr/bin/env python3
"""CPU-only predeclared ACT selector for matched locked40 evaluation (legacy 32K or adaptive v2).

Modes:
  - ``legacy_32k`` (default): validates 5 scheduled ACT B8 milestones (8K..32K) against
    training owner, guarded prefix, and dev4 receipts.
  - ``adaptive``: validates exposure-aware adaptive ACT checkpoints (``raw`` or ``ema``)
    across ``dev4``/``dev8``/``dev12`` receipts with portable relative paths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bimanual_so101.policies.act_adaptive import select_act_adaptive_locked40_plan
from bimanual_so101.policies.act_milestone import select_act_locked40_plan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--mode",
        choices=("legacy_32k", "adaptive"),
        default="legacy_32k",
        help="Selection schema: legacy_32k (default, 5x 5-arg B8 milestones) or adaptive (4-arg raw/ema dev candidates).",
    )
    p.add_argument(
        "--candidate",
        action="append",
        nargs=5,
        default=None,
        metavar=("OWNER", "PREFIX", "PREFIX_EXIT", "DEV4_OR_DASH", "DEV4_EXIT_OR_DASH"),
        help="legacy_32k mode: repeat exactly 5 times for milestones 8K, 16K, 24K, 28K, 32K.",
    )
    p.add_argument(
        "--adaptive-candidate",
        action="append",
        nargs=4,
        default=None,
        metavar=("CKPT_DIR", "VARIANT", "DEV_RECEIPT", "DEV_EXIT"),
        help="adaptive mode: repeatable 4-tuple (ckpt_dir, raw|ema, dev_receipt.json, dev_exit.json).",
    )
    p.add_argument("--evidence-root", type=Path, help="Local root containing all milestone receipts and checkpoint files; paths emitted relative to this root.")
    p.add_argument("--out", type=Path, required=True, help="Exclusive output JSON path for selection plan.")
    p.add_argument(
        "--skip-checkpoint-file-hashes",
        action="store_true",
        default=False,
        help="Skip hashing checkpoint weight files (synthetic/metadata tests only).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "adaptive":
        if args.candidate:
            raise SystemExit("--candidate is only valid with --mode legacy_32k; use --adaptive-candidate.")
        if not args.adaptive_candidate:
            raise SystemExit("--mode adaptive requires at least one --adaptive-candidate CKPT_DIR VARIANT DEV_RECEIPT DEV_EXIT.")
        plan = select_act_adaptive_locked40_plan(
            args.adaptive_candidate,
            output_path=args.out,
            verify_checkpoint_files=not bool(args.skip_checkpoint_file_hashes),
            evidence_root=args.evidence_root,
        )
        print(json.dumps(plan, indent=2))
        return 0 if plan["status"] == "selected" else 4

    if args.adaptive_candidate:
        raise SystemExit("--adaptive-candidate is only valid with --mode adaptive.")
    if not args.candidate:
        raise SystemExit("--mode legacy_32k requires --candidate (repeat 5 times for 8K..32K).")
    plan = select_act_locked40_plan(
        args.candidate,
        output_path=args.out,
        verify_checkpoint_files=not bool(args.skip_checkpoint_file_hashes),
        evidence_root=args.evidence_root,
    )
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
