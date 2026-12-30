#!/usr/bin/env python3
"""Standalone CLI for the SO-101 SHA-256-signed experiment ledger and reports.

Zero top-level ``torch``, ``isaaclab``, ``warp``, or CUDA imports.
Refuses to overwrite report outputs (``--out-md`` / ``--out-csv``).
Preserves negative, aborted, CPU-only, and plan-only outcomes honestly with
strict domain separation (no mixed ranking between CPU and GPU tables).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bimanual_so101.factory.adaptive_ceiling import VALID_EXECUTION_DOMAINS, VALID_WORKFLOW_STAGES  # noqa: E402
from bimanual_so101.factory.experiment_ledger import (  # noqa: E402
    VALID_OUTCOMES,
    VALID_QUALIFICATION_STATUSES,
    VALID_SEED_PURPOSES,
    _load_json_strict_text,
    append_ledger_entry,
    build_experiment_ledger_entry,
    export_ledger_report,
    ingest_adaptive_ceiling_receipt,
    ingest_verified_benchmark_results,
    load_and_validate_ledger,
)


def _parse_int_list(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    return [int(p.strip()) for p in raw.split(",") if p.strip()]


def _parse_json_arg(raw: str | None, *, expected_type: type, label: str) -> Any:
    if raw is None:
        return None
    val = _load_json_strict_text(raw, label)
    if not isinstance(val, expected_type):
        raise ValueError(f"{label} must decode to {expected_type.__name__}, got {type(val).__name__}")
    return val


def _emit(payload: dict[str, Any], *, as_json: bool, summary_lines: Sequence[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        for line in summary_lines:
            print(line)


def _cmd_init_from_results(args: argparse.Namespace) -> int:
    try:
        ledger_p = Path(args.ledger)
        if ledger_p.exists() and not args.append:
            raise FileExistsError(f"Refusing to overwrite existing ledger without --append: {ledger_p}")
        entries = ingest_verified_benchmark_results(results_dir=args.results_dir)
        if not entries:
            raise ValueError("No verified results/*.json files found to ingest")
        if ledger_p.exists():
            existing = load_and_validate_ledger(ledger_p)
            existing_ids = {e["experiment_id"] for e in existing}
            existing_shas = {e["entry_sha256"] for e in existing}
            for e in entries:
                if e["experiment_id"] in existing_ids:
                    raise ValueError(f"Refusing duplicate experiment_id: {e['experiment_id']!r}")
                if e["entry_sha256"] in existing_shas:
                    raise ValueError(f"Refusing duplicate entry_sha256: {e['entry_sha256']!r}")
        for e in entries:
            append_ledger_entry(ledger_p, e)
    except Exception as exc:
        err = {"ok": False, "status": "INIT_FAILED", "error": f"{type(exc).__name__}: {exc}"}
        _emit(err, as_json=args.json, summary_lines=[f"LEDGER INIT FAILED: {err['error']}"])
        return 4
    payload = {
        "ok": True,
        "ledger": str(args.ledger),
        "ingested_count": len(entries),
        "experiment_ids": [e["experiment_id"] for e in entries],
        "outcomes": {e["experiment_id"]: e["outcome"] for e in entries},
    }
    lines = [
        f"Initialized experiment ledger: {args.ledger} ({len(entries)} entries from verified results)",
        *[f"  - {e['experiment_id']} [{e['execution_domain']} / {e['outcome']}]" for e in entries],
    ]
    _emit(payload, as_json=args.json, summary_lines=lines)
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    try:
        eval_metrics = _parse_json_arg(args.eval_metrics_json, expected_type=dict, label="--eval-metrics-json")
        failure_modes = _parse_json_arg(args.failure_modes_json, expected_type=list, label="--failure-modes-json") or []
        checkpoints = _parse_json_arg(args.checkpoints_json, expected_type=list, label="--checkpoints-json") or []
        next_exps = _parse_json_arg(args.next_experiments_json, expected_type=list, label="--next-experiments-json") or []
        entry = build_experiment_ledger_entry(
            experiment_id=args.experiment_id,
            task_id=args.task,
            workflow_stage=args.workflow_stage,
            policy_or_method=args.method,
            hardware_profile_id=args.profile,
            execution_domain=args.execution_domain,
            qualification_status=args.qualification_status,
            outcome=args.outcome,
            config_path=args.config_path,
            config_path_rel=args.config_path_rel,
            config_sha256=args.config_sha256,
            dataset_id=args.dataset_id,
            dataset_manifest_sha256=args.dataset_manifest_sha256,
            scene_digest=args.scene_digest,
            embodiment_digest=args.embodiment_digest,
            dual_asset_contract_digest=args.dual_asset_contract_digest,
            seeds=_parse_int_list(args.seeds),
            seed_purpose=args.seed_purpose,
            dataset_episodes=args.dataset_episodes,
            eligible_anchors_or_windows=args.eligible_anchors,
            physical_batch_size=args.physical_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            effective_batch_size=args.effective_batch_size,
            optimizer_steps=args.optimizer_steps,
            actual_sample_draws=args.actual_sample_draws,
            actual_epochs_equivalent=args.actual_epochs_equivalent,
            checkpoints=checkpoints,
            peak_vram_mib=args.peak_vram_mib,
            peak_rss_mib=args.peak_rss_mib,
            wall_clock_s=args.wall_clock_s,
            gpu_hours=args.gpu_hours,
            hourly_rate_usd=args.hourly_rate_usd,
            estimated_cost_usd=args.estimated_cost_usd,
            ceiling_receipt_sha256=args.ceiling_receipt_sha256,
            eval_metrics=eval_metrics,
            failure_modes=failure_modes,
            negative_result_summary=args.negative_result_summary,
            next_experiments=next_exps,
            notes=args.note,
        )
        check = append_ledger_entry(args.ledger, entry)
    except Exception as exc:
        err = {"ok": False, "status": "RECORD_FAILED", "error": f"{type(exc).__name__}: {exc}"}
        _emit(err, as_json=args.json, summary_lines=[f"LEDGER RECORD FAILED: {err['error']}"])
        return 4
    payload = {"ok": True, "ledger": str(args.ledger), **check, "outcome": entry["outcome"], "execution_domain": entry["execution_domain"]}
    lines = [
        f"Recorded ledger entry: {check['experiment_id']} ({entry['execution_domain']} / {entry['outcome']})",
        f"  entry_sha256={check['entry_sha256']} -> {args.ledger}",
    ]
    _emit(payload, as_json=args.json, summary_lines=lines)
    return 0


def _cmd_ingest_ceiling(args: argparse.Namespace) -> int:
    try:
        next_exps = _parse_json_arg(args.next_experiments_json, expected_type=list, label="--next-experiments-json") or []
        entry = ingest_adaptive_ceiling_receipt(
            args.receipt,
            experiment_id=args.experiment_id,
            hardware_profile_id=args.profile,
            seed_purpose=args.seed_purpose,
            next_experiments=next_exps,
            notes=args.note,
        )
        check = append_ledger_entry(args.ledger, entry)
    except Exception as exc:
        err = {"ok": False, "status": "INGEST_FAILED", "error": f"{type(exc).__name__}: {exc}"}
        _emit(err, as_json=args.json, summary_lines=[f"INGEST FAILED: {err['error']}"])
        return 4
    payload = {
        "ok": True,
        "ledger": str(args.ledger),
        **check,
        "workflow_stage": entry["workflow_stage"],
        "execution_domain": entry["execution_domain"],
        "outcome": entry["outcome"],
        "ceiling_receipt_sha256": entry["ceiling_receipt_sha256"],
    }
    lines = [
        f"Ingested ceiling receipt: {check['experiment_id']} stage={entry['workflow_stage']} domain={entry['execution_domain']} outcome={entry['outcome']}",
        f"  entry_sha256={check['entry_sha256']} -> {args.ledger}",
    ]
    _emit(payload, as_json=args.json, summary_lines=lines)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        entries = load_and_validate_ledger(args.ledger)
    except Exception as exc:
        err = {"valid": False, "ledger": str(args.ledger), "error": f"{type(exc).__name__}: {exc}"}
        _emit(err, as_json=args.json, summary_lines=[f"INVALID LEDGER: {err['error']}"])
        return 4
    by_domain: dict[str, int] = {}
    by_outcome: dict[str, int] = {}
    for e in entries:
        by_domain[e["execution_domain"]] = by_domain.get(e["execution_domain"], 0) + 1
        by_outcome[e["outcome"]] = by_outcome.get(e["outcome"], 0) + 1
    payload = {
        "valid": True,
        "ledger": str(args.ledger),
        "entry_count": len(entries),
        "by_domain": by_domain,
        "by_outcome": by_outcome,
    }
    lines = [
        f"VALID LEDGER: {args.ledger} ({len(entries)} unique signed entries)",
        f"  by_domain={by_domain} by_outcome={by_outcome}",
    ]
    _emit(payload, as_json=args.json, summary_lines=lines)
    return 0


def _cmd_export_report(args: argparse.Namespace) -> int:
    try:
        entries = load_and_validate_ledger(args.ledger)
        res = export_ledger_report(
            entries,
            out_md=args.out_md,
            out_csv=args.out_csv,
            title=args.title,
        )
    except Exception as exc:
        err = {"ok": False, "status": "EXPORT_FAILED", "error": f"{type(exc).__name__}: {exc}"}
        _emit(err, as_json=args.json, summary_lines=[f"EXPORT FAILED: {err['error']}"])
        return 4
    if args.json:
        print(json.dumps({k: v for k, v in res.items() if k not in ("markdown", "csv")}, indent=2))
    elif args.out_md is None and args.out_csv is None:
        print(res["markdown"], end="")
    else:
        print(
            f"Exported ledger report: entries={res['entry_count']} "
            f"(gpu={res['gpu_measured_count']}, cpu={res['cpu_measured_count']}, plan={res['plan_only_count']})"
        )
        if res["out_md"] is not None:
            print(f"  Markdown: {res['out_md']}")
        if res["out_csv"] is not None:
            print(f"  CSV     : {res['out_csv']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp_init = sub.add_parser("init-from-results", help="Read-only ingest of protected results/*.json into a signed JSONL ledger.")
    sp_init.add_argument("--ledger", type=Path, required=True)
    sp_init.add_argument("--results-dir", type=Path, default=None)
    sp_init.add_argument("--append", action="store_true", default=False)
    sp_init.add_argument("--json", action="store_true")
    sp_init.set_defaults(func=_cmd_init_from_results)

    sp_rec = sub.add_parser("record", help="Validate and append a signed experiment entry to a JSONL ledger.")
    sp_rec.add_argument("--ledger", type=Path, required=True)
    sp_rec.add_argument("--experiment-id", required=True)
    sp_rec.add_argument("--task", required=True)
    sp_rec.add_argument("--workflow-stage", choices=VALID_WORKFLOW_STAGES, required=True)
    sp_rec.add_argument("--method", required=True)
    sp_rec.add_argument("--profile", required=True)
    sp_rec.add_argument("--execution-domain", choices=VALID_EXECUTION_DOMAINS, required=True)
    sp_rec.add_argument("--qualification-status", choices=VALID_QUALIFICATION_STATUSES, required=True)
    sp_rec.add_argument("--outcome", choices=VALID_OUTCOMES, required=True)
    sp_rec.add_argument("--config-path", type=Path, default=None)
    sp_rec.add_argument("--config-path-rel", default=None)
    sp_rec.add_argument("--config-sha256", default=None)
    sp_rec.add_argument("--dataset-id", default=None)
    sp_rec.add_argument("--dataset-manifest-sha256", default=None)
    sp_rec.add_argument("--scene-digest", default=None)
    sp_rec.add_argument("--embodiment-digest", default=None)
    sp_rec.add_argument("--dual-asset-contract-digest", default=None)
    sp_rec.add_argument("--seeds", default=None)
    sp_rec.add_argument("--seed-purpose", choices=VALID_SEED_PURPOSES, default="fresh_generation")
    sp_rec.add_argument("--dataset-episodes", type=int, default=None)
    sp_rec.add_argument("--eligible-anchors", type=int, default=None)
    sp_rec.add_argument("--physical-batch-size", type=int, default=None)
    sp_rec.add_argument("--grad-accum-steps", type=int, default=None)
    sp_rec.add_argument("--effective-batch-size", type=int, default=None)
    sp_rec.add_argument("--optimizer-steps", type=int, default=None)
    sp_rec.add_argument("--actual-sample-draws", type=int, default=None)
    sp_rec.add_argument("--actual-epochs-equivalent", type=float, default=None)
    sp_rec.add_argument("--peak-vram-mib", type=float, default=None)
    sp_rec.add_argument("--peak-rss-mib", type=float, default=None)
    sp_rec.add_argument("--wall-clock-s", type=float, default=None)
    sp_rec.add_argument("--gpu-hours", type=float, default=None)
    sp_rec.add_argument("--hourly-rate-usd", type=float, default=None)
    sp_rec.add_argument("--estimated-cost-usd", type=float, default=None)
    sp_rec.add_argument("--ceiling-receipt-sha256", default=None)
    sp_rec.add_argument("--eval-metrics-json", default=None)
    sp_rec.add_argument("--failure-modes-json", default=None)
    sp_rec.add_argument("--checkpoints-json", default=None)
    sp_rec.add_argument("--next-experiments-json", default=None)
    sp_rec.add_argument("--negative-result-summary", default=None)
    sp_rec.add_argument("--note", action="append", default=[])
    sp_rec.add_argument("--json", action="store_true")
    sp_rec.set_defaults(func=_cmd_record)

    sp_ic = sub.add_parser("ingest-ceiling", help="Validate and ingest an adaptive ceiling receipt JSON into the ledger.")
    sp_ic.add_argument("--ledger", type=Path, required=True)
    sp_ic.add_argument("--receipt", type=Path, required=True)
    sp_ic.add_argument("--experiment-id", required=True)
    sp_ic.add_argument("--profile", default="cpu_dev_only")
    sp_ic.add_argument("--seed-purpose", choices=VALID_SEED_PURPOSES, default=None)
    sp_ic.add_argument("--next-experiments-json", default=None)
    sp_ic.add_argument("--note", action="append", default=[])
    sp_ic.add_argument("--json", action="store_true")
    sp_ic.set_defaults(func=_cmd_ingest_ceiling)

    sp_val = sub.add_parser("validate", help="Strictly verify hashes, schemas, math invariants, and uniqueness of a JSONL ledger.")
    sp_val.add_argument("--ledger", type=Path, required=True)
    sp_val.add_argument("--json", action="store_true")
    sp_val.set_defaults(func=_cmd_validate)

    sp_exp = sub.add_parser("export-report", help="Export domain-separated Markdown and/or RFC-4180 CSV report (exclusive write).")
    sp_exp.add_argument("--ledger", type=Path, required=True)
    sp_exp.add_argument("--out-md", type=Path, default=None)
    sp_exp.add_argument("--out-csv", type=Path, default=None)
    sp_exp.add_argument("--title", default="SO-101 Experiment Ledger Report")
    sp_exp.add_argument("--json", action="store_true")
    sp_exp.set_defaults(func=_cmd_export_report)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
