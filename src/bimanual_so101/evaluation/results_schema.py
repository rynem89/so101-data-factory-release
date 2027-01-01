"""Pure-Python validator & Markdown table renderer for ``results/*.json`` records."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import RESULTS_DIR

ALLOWED_POLICY_FAMILIES = frozenset(
    {"act", "diffusion", "diffusion_dagger", "cosmos3_edge", "smolvla", "xvla"}
)
ALLOWED_STATUSES = frozenset({"verified", "milestone_32k_selected_locked40_pending", "milestone_8k_no_score", "milestone_1k_no_score", "cpu_qualified_pending_train", "pending"})
REQUIRED_TOP_LEVEL_KEYS = (
    "schema_version",
    "record_id",
    "policy_family",
    "environment_domain",
    "environment_profile",
    "status",
    "dataset",
    "model",
    "training",
    "evaluation",
    "evidence_citations",
)


def validate_result_record(record: Mapping[str, Any], *, label: str = "<record>") -> list[str]:
    """Validate one benchmark result JSON record against strict simulation-only invariants."""
    errors: list[str] = []
    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in record:
            errors.append(f"{label}: missing required key {key!r}")

    if record.get("environment_domain") != "simulation":
        errors.append(f"{label}: environment_domain must be 'simulation', got {record.get('environment_domain')!r}")

    fam = record.get("policy_family")
    if fam not in ALLOWED_POLICY_FAMILIES:
        errors.append(f"{label}: invalid policy_family {fam!r}; expected {sorted(ALLOWED_POLICY_FAMILIES)}")

    status = record.get("status")
    if status not in ALLOWED_STATUSES:
        errors.append(f"{label}: invalid status {status!r}; expected {sorted(ALLOWED_STATUSES)}")

    evaluation = record.get("evaluation") or {}
    if status == "verified":
        if fam == "act":
            selection = evaluation.get("multistage_32k_selection_protocol") or {}
            if not (selection.get("actual_selector_receipt_sha256") and selection.get("selected_checkpoint_sha256")
                    and selection.get("selected_owner_sha256")
                    and selection.get("locked40_bound_selection_verified") is True):
                errors.append(f"{label}: verified ACT locked40 requires actual bound selection evidence")
        locked40 = evaluation.get("locked40")
        if not isinstance(locked40, list) or not locked40:
            errors.append(f"{label}: verified record must include non-empty evaluation.locked40 list")
        else:
            for row in locked40:
                rlabel = f"{label}.locked40[{row.get('checkpoint_id', '?')}]"
                total = int(row.get("total_episodes", 0))
                if total != 40:
                    errors.append(f"{rlabel}: total_episodes must be 40, got {total}")
                for metric in ("rw_retreat", "rw_basket", "strict1050", "strict900"):
                    m = row.get(metric)
                    if not isinstance(m, Mapping):
                        errors.append(f"{rlabel}: missing metric object {metric!r}")
                        continue
                    t_val = int(m.get("passed", -1))
                    nom = int(m.get("nominal", -1))
                    rnd = int(m.get("random", -1))
                    if nom + rnd != t_val:
                        errors.append(f"{rlabel}.{metric}: nominal({nom}) + random({rnd}) != passed({t_val})")
                    if not (0 <= t_val <= 40 and 0 <= nom <= 20 and 0 <= rnd <= 20):
                        errors.append(f"{rlabel}.{metric}: count out of bounds ({t_val}, {nom}, {rnd})")
                s9 = int(row["strict900"]["passed"])
                s10 = int(row["strict1050"]["passed"])
                rwr = int(row["rw_retreat"]["passed"])
                rwb = int(row["rw_basket"]["passed"])
                # The strict and relaxed evaluators run independently; only within-family
                # nesting is guaranteed. Do not reject a genuine strict/RW disagreement.
                if not (s9 <= s10 and rwr <= rwb):
                    errors.append(
                        f"{rlabel}: expected strict900({s9}) <= strict1050({s10}) and rw_retreat({rwr}) <= rw_basket({rwb})"
                    )
                # Ensure no standalone latency fabrication when null
                lat = row.get("latency", {})
                if lat.get("standalone_b1_chunk_ms") is not None and not lat.get("standalone_b1_receipt"):
                    errors.append(f"{rlabel}: standalone_b1_chunk_ms set without receipt citation")
    else:
        # Pending / CPU-qualified records MUST NOT fabricate locked40 learned scores.
        locked40 = evaluation.get("locked40")
        if locked40 not in (None, []):
            errors.append(f"{label}: non-verified record (status={status}) must not contain locked40 scores")

    return errors


def load_and_validate_all_results(results_dir: str | Path | None = None) -> dict[str, Any]:
    """Validate all ``results/*.json`` records (excluding ``schema/``)."""
    root = RESULTS_DIR if results_dir is None else Path(results_dir)
    files = sorted(p for p in root.glob("*.json") if p.is_file())
    all_errors: list[str] = []
    records: list[dict[str, Any]] = []
    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        errs = validate_result_record(data, label=fp.name)
        all_errors.extend(errs)
        records.append(data)
    return {
        "valid": not all_errors,
        "file_count": len(files),
        "errors": all_errors,
        "records": records,
    }


def render_headline_markdown_table(records: list[Mapping[str, Any]]) -> str:
    """Render concise Markdown headline table (RW1650 Basket primary, RW1650+retreat secondary, strict tertiary, SIMULATION)."""
    lines = [
        "| Policy / Checkpoint | Status | RW1650 Basket (Primary, SIM) | RW1650+retreat (Retreat-Inclusive) | Strict1050 (Secondary) | Strict900 | Nom / Rnd (RW+R) | Torque Guards | Distractor |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in records:
        if rec.get("status") == "verified":
            for row in rec["evaluation"]["locked40"]:
                name = row["label"]
                rwr = row["rw_retreat"]
                rwb = row["rw_basket"]
                s10 = row["strict1050"]
                s9 = row["strict900"]
                fails = row["rw_failures"]
                lines.append(
                    f"| {name} | Verified | **{rwb['passed']}/40 ({100.0*rwb['passed']/40:.1f}%)** | "
                    f"{rwr['passed']}/40 ({100.0*rwr['passed']/40:.1f}%) | {s10['passed']}/40 ({100.0*s10['passed']/40:.1f}%) | "
                    f"{s9['passed']}/40 | {rwr['nominal']}/20 / {rwr['random']}/20 | "
                    f"{fails['torque_guard']} | {fails['distractor_contact']} |"
                )
        else:
            label = rec.get("display_name", rec["record_id"])
            status = rec.get("status")
            if status == "milestone_32k_selected_locked40_pending":
                status_lbl = "32K trained; dev4-selected; locked40 pending"
            elif status == "milestone_8k_no_score":
                status_lbl = "8K trained (prefix pass, no score; 16K–32K & locked40 pending)"
            elif status == "milestone_1k_no_score":
                status_lbl = "1K trained — prefix HOLD (no score; 8K pending)"
            elif status == "cpu_qualified_pending_train":
                status_lbl = "PENDING (CPU-qualified)"
            else:
                status_lbl = "PENDING"
            lines.append(f"| {label} | {status_lbl} | pending | pending | pending | pending | — | — | — |")
    return "\n".join(lines) + "\n"


__all__ = [
    "ALLOWED_POLICY_FAMILIES",
    "ALLOWED_STATUSES",
    "REQUIRED_TOP_LEVEL_KEYS",
    "load_and_validate_all_results",
    "render_headline_markdown_table",
    "validate_result_record",
]
