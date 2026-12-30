"""Fail-closed reproducible experiment ledger and paper/report exporter.

Records positive, negative, inconclusive, aborted, CPU-contract, and plan-only
experiments across the SO-101 Data Factory in an append-only SHA-256-signed
JSONL ledger. Preserves exact Git/config/dataset/seed provenance, physical vs
effective batch sizes, actual sample draws and epoch equivalents, measured
speed/VRAM/wall-time/cost, checkpoints, standardized failure taxonomies, and
ranked next-experiment queues.

Strict scope boundaries:
- Zero top-level ``torch``, ``isaaclab``, ``warp``, or CUDA imports.
- CPU entries may NEVER claim GPU ``eval_metrics``.
- Negative and aborted entries MUST carry non-empty ``negative_result_summary``.
- Absolute or private paths are forbidden in ``*_rel`` provenance fields.
- Markdown and CSV report exports strictly separate ``gpu_measured``,
  ``cpu_measured``, and ``gpu_plan_only_unmeasured`` tables (no mixed ranking).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bimanual_so101.core.paths import REPO_ROOT, RESULTS_DIR
from bimanual_so101.data.clean100_manifest import sha256_file

from .adaptive_ceiling import VALID_EXECUTION_DOMAINS, VALID_WORKFLOW_STAGES, validate_adaptive_ceiling_receipt
from .contracts import check_seed_pool_conflicts

EXPERIMENT_LEDGER_ENTRY_SCHEMA: str = "so101_experiment_ledger_entry_v1"

VALID_OUTCOMES: tuple[str, ...] = (
    "positive",
    "negative",
    "inconclusive",
    "aborted",
    "cpu_contract_only",
    "plan_only",
)

VALID_QUALIFICATION_STATUSES: tuple[str, ...] = (
    "gpu_qualified",
    "cpu_verified_only",
    "unqualified",
    "negative_result",
    "aborted_guard",
)

VALID_FAILURE_CATEGORIES: tuple[str, ...] = (
    "torque_guard",
    "forbidden_contact",
    "distractor_contact",
    "camera_clip",
    "slip_or_drop",
    "timeout",
    "batchnorm_drift",
    "oom_or_vram_cap",
    "parity_mismatch",
    "causality_leak",
    "planner_horizon_or_clearance",
    "asset_or_env_blocker",
    "other",
)

VALID_SEED_PURPOSES: tuple[str, ...] = (
    "fresh_generation",
    "clean100_repro",
    "recovery_precommit_dev",
    "eval_cohort",
    "synthetic_contract",
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_PRIVATE_PATH_RE = re.compile(r"(/home/|/Users/|^[A-Za-z]:[\\/]|[A-Za-z]:[\\/]Users[\\/]|^~[\\/])")
_SEED_SUMMARY_EXACT_KEYS: frozenset[str] = frozenset({"count", "seed_list_sha256", "seeds", "seed_range"})
_SEED_AUDIT_EXACT_KEYS: frozenset[str] = frozenset({"ok", "purpose", "conflicts", "checked_count"})
_CHECKPOINT_EXACT_KEYS: frozenset[str] = frozenset({"checkpoint_id", "step", "sha256", "path_rel", "selected_for_eval"})
_FAILURE_MODE_EXACT_KEYS: frozenset[str] = frozenset({"category", "count", "detail"})
_NEXT_EXP_EXACT_KEYS: frozenset[str] = frozenset({"hypothesis", "proposed_change", "target_metric", "estimated_wall_s", "priority"})
_VALID_PRIORITIES: tuple[str, ...] = ("low", "medium", "high")

_ENTRY_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "experiment_id",
        "created_utc",
        "git_commit",
        "git_branch",
        "git_dirty",
        "task_id",
        "workflow_stage",
        "policy_or_method",
        "hardware_profile_id",
        "execution_domain",
        "qualification_status",
        "outcome",
        "config_path_rel",
        "config_sha256",
        "dataset_id",
        "dataset_manifest_sha256",
        "scene_digest",
        "embodiment_digest",
        "dual_asset_contract_digest",
        "seed_summary",
        "seed_purpose",
        "seed_pool_audit",
        "dataset_episodes",
        "eligible_anchors_or_windows",
        "physical_batch_size",
        "grad_accum_steps",
        "effective_batch_size",
        "optimizer_steps",
        "actual_sample_draws",
        "actual_epochs_equivalent",
        "checkpoints",
        "measured_throughput",
        "peak_vram_mib",
        "peak_rss_mib",
        "wall_clock_s",
        "gpu_hours",
        "hourly_rate_usd",
        "estimated_cost_usd",
        "ceiling_receipt_sha256",
        "eval_metrics",
        "failure_modes",
        "negative_result_summary",
        "next_experiments",
        "notes",
        "entry_sha256",
    }
)


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_hex64(val: Any) -> bool:
    return type(val) is str and bool(_HEX64_RE.fullmatch(val))


def _validate_rel_path(val: Any, field_name: str) -> str | None:
    if val is None:
        return None
    if type(val) is not str or not val.strip():
        raise ValueError(f"{field_name} must be a non-empty relative path string or None, got {val!r}")
    if val.startswith("/") or val.startswith("~") or ".." in Path(val).parts or _PRIVATE_PATH_RE.search(val):
        raise ValueError(f"{field_name} must be a portable relative path without '..' or private prefixes: {val!r}")
    return val


def _validate_no_private_path(val: Any, field_name: str) -> None:
    if val is None:
        return
    if type(val) is not str:
        raise ValueError(f"{field_name} must be str or None, got {val!r}")
    if _PRIVATE_PATH_RE.search(val):
        raise ValueError(f"{field_name} must not contain private absolute paths: {val!r}")


def _load_json_strict_text(text: str, label: str) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {label}")
            obj[k] = v
        return obj

    return json.loads(text, object_pairs_hook=_no_dups)


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_ledger_entry_sha256(entry: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over a ledger entry excluding ``entry_sha256``."""
    return _canonical_sha256({k: v for k, v in entry.items() if k != "entry_sha256"})


def capture_git_provenance(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Read local Git commit, branch, and dirty flag safely without mutating the repo."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT

    def _git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode != 0:
                return None
            return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = _git("rev-parse", "HEAD") or "unknown"
    branch = _git("branch", "--show-current") or "detached"
    status_out = _git("status", "--porcelain")
    dirty = bool(status_out) if status_out is not None else None
    return {"git_commit": commit, "git_branch": branch, "git_dirty": dirty}


def _build_seed_summary(seeds: Sequence[int] | None) -> dict[str, Any]:
    if seeds is None:
        return {"count": 0, "seed_list_sha256": None, "seeds": [], "seed_range": None}
    clean: list[int] = []
    for s in seeds:
        if not _is_strict_int(s) or s < 0:
            raise ValueError(f"seeds entries must be strict non-negative ints, got {s!r}")
        clean.append(s)
    if len(set(clean)) != len(clean):
        raise ValueError("Duplicate seeds refused in experiment ledger entry")
    sorted_s = sorted(clean)
    sha = (
        hashlib.sha256(json.dumps(sorted_s, separators=(",", ":")).encode("utf-8")).hexdigest()
        if sorted_s
        else None
    )
    return {
        "count": len(sorted_s),
        "seed_list_sha256": sha,
        "seeds": sorted_s if len(sorted_s) <= 200 else [],
        "seed_range": [sorted_s[0], sorted_s[-1]] if sorted_s else None,
    }


def _validate_seed_audit_for_purpose(
    seeds: Sequence[int],
    seed_purpose: str,
) -> dict[str, Any]:
    if seed_purpose not in VALID_SEED_PURPOSES:
        raise ValueError(f"Invalid seed_purpose {seed_purpose!r}; expected one of {VALID_SEED_PURPOSES}")
    if not seeds:
        return {"ok": True, "purpose": seed_purpose, "conflicts": [], "checked_count": 0}
    if seed_purpose == "fresh_generation":
        chk = check_seed_pool_conflicts(list(seeds), purpose="fresh_generation")
        if not chk["ok"]:
            raise ValueError(
                f"Fresh generation ledger entry refuses reserved/protected seeds: {chk['conflicts']}"
            )
        return {"ok": True, "purpose": seed_purpose, "conflicts": [], "checked_count": len(seeds)}
    if seed_purpose == "clean100_repro":
        chk = check_seed_pool_conflicts(list(seeds), purpose="clean100_repro")
        if not chk["ok"]:
            raise ValueError(f"clean100_repro ledger entry seed conflict: {chk['conflicts']}")
        return {"ok": True, "purpose": seed_purpose, "conflicts": [], "checked_count": len(seeds)}
    if seed_purpose == "recovery_precommit_dev":
        chk = check_seed_pool_conflicts(list(seeds), purpose="recovery_precommit_dev")
        if not chk["ok"]:
            raise ValueError(f"recovery_precommit_dev ledger entry seed conflict: {chk['conflicts']}")
        return {"ok": True, "purpose": seed_purpose, "conflicts": [], "checked_count": len(seeds)}
    # eval_cohort / synthetic_contract record conflicts honestly without rejecting locked40 eval records.
    chk_info = check_seed_pool_conflicts(list(seeds), purpose="fresh_generation")
    return {
        "ok": True,
        "purpose": seed_purpose,
        "conflicts": list(chk_info["conflicts"]),
        "checked_count": len(seeds),
    }


def build_experiment_ledger_entry(
    *,
    experiment_id: str,
    task_id: str,
    workflow_stage: str,
    policy_or_method: str,
    hardware_profile_id: str,
    execution_domain: str,
    qualification_status: str,
    outcome: str,
    created_utc: str | None = None,
    git_provenance: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
    config_path_rel: str | None = None,
    config_sha256: str | None = None,
    dataset_id: str | None = None,
    dataset_manifest_sha256: str | None = None,
    scene_digest: str | None = None,
    embodiment_digest: str | None = None,
    dual_asset_contract_digest: str | None = None,
    seeds: Sequence[int] | None = None,
    seed_purpose: str = "fresh_generation",
    dataset_episodes: int | None = None,
    eligible_anchors_or_windows: int | None = None,
    physical_batch_size: int | None = None,
    grad_accum_steps: int | None = None,
    effective_batch_size: int | None = None,
    optimizer_steps: int | None = None,
    actual_sample_draws: int | None = None,
    actual_epochs_equivalent: float | None = None,
    checkpoints: Sequence[Mapping[str, Any]] = (),
    measured_throughput: Mapping[str, Any] | None = None,
    peak_vram_mib: float | None = None,
    peak_rss_mib: float | None = None,
    wall_clock_s: float | None = None,
    gpu_hours: float | None = None,
    hourly_rate_usd: float | None = None,
    estimated_cost_usd: float | None = None,
    ceiling_receipt_sha256: str | None = None,
    eval_metrics: Mapping[str, Any] | None = None,
    failure_modes: Sequence[Mapping[str, Any]] = (),
    negative_result_summary: str | None = None,
    next_experiments: Sequence[Mapping[str, Any]] = (),
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Construct and SHA-256-sign a strict ``so101_experiment_ledger_entry_v1`` record."""
    if git_provenance is None:
        gp = capture_git_provenance()
    else:
        gp = {
            "git_commit": str(git_provenance.get("git_commit", "unknown")),
            "git_branch": str(git_provenance.get("git_branch", "unknown")),
            "git_dirty": git_provenance.get("git_dirty"),
        }

    eff_cfg_sha = config_sha256
    eff_cfg_rel = _validate_rel_path(config_path_rel, "config_path_rel")
    if config_path is not None:
        cp = Path(config_path).expanduser().resolve()
        if not cp.is_file():
            raise FileNotFoundError(f"config_path not found: {cp}")
        actual_sha = sha256_file(cp)
        if eff_cfg_sha is not None and eff_cfg_sha != actual_sha:
            raise ValueError(f"config_sha256 mismatch: supplied={eff_cfg_sha} != actual={actual_sha}")
        eff_cfg_sha = actual_sha
        if eff_cfg_rel is None:
            try:
                eff_cfg_rel = str(cp.relative_to(REPO_ROOT.resolve()))
            except ValueError:
                eff_cfg_rel = cp.name

    seed_summary = _build_seed_summary(seeds)
    seed_audit = _validate_seed_audit_for_purpose(list(seeds or ()), seed_purpose)

    eff_bs = effective_batch_size
    if eff_bs is None and physical_batch_size is not None and grad_accum_steps is not None:
        if not _is_strict_int(physical_batch_size) or not _is_strict_int(grad_accum_steps):
            raise ValueError("physical_batch_size and grad_accum_steps must be strict ints")
        eff_bs = physical_batch_size * grad_accum_steps

    eff_draws = actual_sample_draws
    if eff_draws is None and eff_bs is not None and optimizer_steps is not None:
        if not _is_strict_int(eff_bs) or not _is_strict_int(optimizer_steps):
            raise ValueError("effective_batch_size and optimizer_steps must be strict ints")
        eff_draws = eff_bs * optimizer_steps

    eff_epochs = actual_epochs_equivalent
    if eff_epochs is None and eff_draws is not None and eligible_anchors_or_windows is not None:
        if not _is_strict_int(eligible_anchors_or_windows) or eligible_anchors_or_windows < 1:
            raise ValueError("eligible_anchors_or_windows must be strict int >= 1")
        eff_epochs = round(float(eff_draws) / float(eligible_anchors_or_windows), 6)

    eff_cost = estimated_cost_usd
    if eff_cost is None and gpu_hours is not None and hourly_rate_usd is not None:
        if not _is_finite_real(gpu_hours) or not _is_finite_real(hourly_rate_usd):
            raise ValueError("gpu_hours and hourly_rate_usd must be finite numbers")
        eff_cost = round(float(gpu_hours) * float(hourly_rate_usd), 4)

    clean_ckpts: list[dict[str, Any]] = []
    for ck in checkpoints:
        ck_id = ck.get("checkpoint_id")
        if type(ck_id) is not str or not ck_id.strip():
            raise ValueError(f"checkpoints entries require non-empty str checkpoint_id, got {ck_id!r}")
        if type(ck.get("selected_for_eval", False)) is not bool:
            raise ValueError(f"checkpoints[{ck_id}].selected_for_eval must be strict bool")
        clean_ckpts.append(
            {
                "checkpoint_id": ck_id,
                "step": ck.get("step"),
                "sha256": ck.get("sha256"),
                "path_rel": _validate_rel_path(ck.get("path_rel"), "checkpoint.path_rel"),
                "selected_for_eval": bool(ck.get("selected_for_eval", False)),
            }
        )

    clean_failures = [
        {
            "category": str(fm["category"]),
            "count": fm["count"],
            "detail": str(fm.get("detail", "")),
        }
        for fm in failure_modes
    ]
    clean_next = [
        {
            "hypothesis": str(nx["hypothesis"]),
            "proposed_change": str(nx["proposed_change"]),
            "target_metric": str(nx["target_metric"]),
            "estimated_wall_s": nx.get("estimated_wall_s"),
            "priority": str(nx.get("priority", "medium")),
        }
        for nx in next_experiments
    ]

    entry: dict[str, Any] = {
        "schema_version": EXPERIMENT_LEDGER_ENTRY_SCHEMA,
        "experiment_id": experiment_id,
        "created_utc": created_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": gp["git_commit"],
        "git_branch": gp["git_branch"],
        "git_dirty": gp["git_dirty"],
        "task_id": task_id,
        "workflow_stage": workflow_stage,
        "policy_or_method": policy_or_method,
        "hardware_profile_id": hardware_profile_id,
        "execution_domain": execution_domain,
        "qualification_status": qualification_status,
        "outcome": outcome,
        "config_path_rel": eff_cfg_rel,
        "config_sha256": eff_cfg_sha,
        "dataset_id": dataset_id,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "scene_digest": scene_digest,
        "embodiment_digest": embodiment_digest,
        "dual_asset_contract_digest": dual_asset_contract_digest,
        "seed_summary": seed_summary,
        "seed_purpose": seed_purpose,
        "seed_pool_audit": seed_audit,
        "dataset_episodes": dataset_episodes,
        "eligible_anchors_or_windows": eligible_anchors_or_windows,
        "physical_batch_size": physical_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": eff_bs,
        "optimizer_steps": optimizer_steps,
        "actual_sample_draws": eff_draws,
        "actual_epochs_equivalent": float(eff_epochs) if eff_epochs is not None else None,
        "checkpoints": clean_ckpts,
        "measured_throughput": dict(measured_throughput) if measured_throughput is not None else None,
        "peak_vram_mib": float(peak_vram_mib) if peak_vram_mib is not None else None,
        "peak_rss_mib": float(peak_rss_mib) if peak_rss_mib is not None else None,
        "wall_clock_s": float(wall_clock_s) if wall_clock_s is not None else None,
        "gpu_hours": float(gpu_hours) if gpu_hours is not None else None,
        "hourly_rate_usd": float(hourly_rate_usd) if hourly_rate_usd is not None else None,
        "estimated_cost_usd": float(eff_cost) if eff_cost is not None else None,
        "ceiling_receipt_sha256": ceiling_receipt_sha256,
        "eval_metrics": dict(eval_metrics) if eval_metrics is not None else None,
        "failure_modes": clean_failures,
        "negative_result_summary": negative_result_summary,
        "next_experiments": clean_next,
        "notes": [str(n) for n in notes],
    }
    entry["entry_sha256"] = compute_ledger_entry_sha256(entry)
    validate_ledger_entry(entry)
    return entry


def validate_ledger_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed semantic and cryptographic validation of a ledger entry."""
    if not isinstance(entry, Mapping):
        raise ValueError("Ledger entry must be a JSON object")
    if set(entry.keys()) != _ENTRY_EXACT_KEYS:
        missing = sorted(_ENTRY_EXACT_KEYS - set(entry.keys()))
        extra = sorted(set(entry.keys()) - _ENTRY_EXACT_KEYS)
        raise ValueError(f"Ledger entry keys mismatch (missing={missing}, extra={extra})")
    if entry["schema_version"] != EXPERIMENT_LEDGER_ENTRY_SCHEMA:
        raise ValueError(f"Unexpected schema_version: {entry['schema_version']!r}")
    for req_str in (
        "experiment_id",
        "created_utc",
        "git_commit",
        "git_branch",
        "task_id",
        "policy_or_method",
        "hardware_profile_id",
    ):
        if type(entry[req_str]) is not str or not entry[req_str].strip():
            raise ValueError(f"{req_str} must be a non-empty string, got {entry[req_str]!r}")
    if type(entry["created_utc"]) is not str or not _UTC_ISO_RE.fullmatch(entry["created_utc"]):
        raise ValueError(f"created_utc must match YYYY-MM-DDTHH:MM:SSZ, got {entry['created_utc']!r}")
    if entry["git_commit"] != "unknown" and not _HEX40_RE.fullmatch(entry["git_commit"]):
        raise ValueError(f"git_commit must be 40-hex SHA or 'unknown', got {entry['git_commit']!r}")
    if entry["git_dirty"] is not None and type(entry["git_dirty"]) is not bool:
        raise ValueError(f"git_dirty must be bool or None, got {entry['git_dirty']!r}")
    if entry["workflow_stage"] not in VALID_WORKFLOW_STAGES:
        raise ValueError(f"Invalid workflow_stage: {entry['workflow_stage']!r}")
    if entry["execution_domain"] not in VALID_EXECUTION_DOMAINS:
        raise ValueError(f"Invalid execution_domain: {entry['execution_domain']!r}")
    if entry["qualification_status"] not in VALID_QUALIFICATION_STATUSES:
        raise ValueError(f"Invalid qualification_status: {entry['qualification_status']!r}")
    if entry["outcome"] not in VALID_OUTCOMES:
        raise ValueError(f"Invalid outcome: {entry['outcome']!r}")
    if entry["seed_purpose"] not in VALID_SEED_PURPOSES:
        raise ValueError(f"Invalid seed_purpose: {entry['seed_purpose']!r}")

    exec_dom = entry["execution_domain"]
    qual_st = entry["qualification_status"]
    out_st = entry["outcome"]
    if exec_dom == "gpu_plan_only_unmeasured":
        if out_st != "plan_only" or qual_st != "unqualified":
            raise ValueError(
                f"gpu_plan_only_unmeasured requires outcome='plan_only' and qualification_status='unqualified' "
                f"(got outcome={out_st!r}, qualification_status={qual_st!r})"
            )
        if entry["measured_throughput"] is not None or entry["peak_vram_mib"] is not None or entry["gpu_hours"] is not None or entry["estimated_cost_usd"] is not None:
            raise ValueError("gpu_plan_only_unmeasured entry may not carry measured throughput, VRAM, gpu_hours, or cost")
    elif exec_dom == "cpu_measured":
        if qual_st == "gpu_qualified":
            raise ValueError("cpu_measured entry may not claim qualification_status='gpu_qualified'")
        if out_st not in ("cpu_contract_only", "negative", "inconclusive", "aborted"):
            raise ValueError(
                f"cpu_measured entry outcome must be cpu_contract_only/negative/inconclusive/aborted, got {out_st!r}"
            )
        if entry["peak_vram_mib"] is not None or entry["gpu_hours"] is not None or entry["estimated_cost_usd"] is not None:
            raise ValueError("cpu_measured entry may not carry peak_vram_mib, gpu_hours, or estimated_cost_usd")
    elif exec_dom == "gpu_measured":
        if out_st not in ("positive", "negative", "inconclusive", "aborted"):
            raise ValueError(f"gpu_measured entry outcome must be positive/negative/inconclusive/aborted, got {out_st!r}")

    rec_sha = entry["entry_sha256"]
    recomp_sha = compute_ledger_entry_sha256(entry)
    if not _is_hex64(rec_sha) or rec_sha != recomp_sha:
        raise ValueError(f"entry_sha256 mismatch: recorded={rec_sha!r}, recomputed={recomp_sha}")

    _validate_rel_path(entry["config_path_rel"], "config_path_rel")
    for text_k in ("experiment_id", "dataset_id", "policy_or_method", "negative_result_summary"):
        _validate_no_private_path(entry[text_k], text_k)
    for sha_k in (
        "config_sha256",
        "dataset_manifest_sha256",
        "scene_digest",
        "embodiment_digest",
        "dual_asset_contract_digest",
        "ceiling_receipt_sha256",
    ):
        sv = entry[sha_k]
        if sv is not None and not _is_hex64(sv):
            raise ValueError(f"{sha_k} must be lowercase 64-hex SHA-256 or None, got {sv!r}")

    ss = entry["seed_summary"]
    if not isinstance(ss, Mapping) or set(ss.keys()) != _SEED_SUMMARY_EXACT_KEYS:
        raise ValueError(f"Invalid seed_summary keys: {ss!r}")
    s_cnt = ss["count"]
    s_list = ss["seeds"]
    s_range = ss["seed_range"]
    s_sha = ss["seed_list_sha256"]
    if not _is_strict_int(s_cnt) or s_cnt < 0 or type(s_list) is not list:
        raise ValueError(f"Invalid seed_summary: {ss!r}")
    if s_cnt == 0:
        if s_sha is not None or s_list != [] or s_range is not None:
            raise ValueError("Empty seed_summary must have seed_list_sha256=None, seeds=[], seed_range=None")
    elif s_cnt <= 200:
        if len(s_list) != s_cnt or any((not _is_strict_int(x) or x < 0) for x in s_list):
            raise ValueError(f"seed_summary.seeds must contain {s_cnt} strict non-negative ints")
        if len(set(s_list)) != s_cnt or s_list != sorted(s_list):
            raise ValueError("seed_summary.seeds must be unique and sorted")
        exp_seed_sha = hashlib.sha256(json.dumps(s_list, separators=(",", ":")).encode("utf-8")).hexdigest()
        if not _is_hex64(s_sha) or s_sha != exp_seed_sha:
            raise ValueError("seed_summary.seed_list_sha256 mismatch")
        if s_range != [s_list[0], s_list[-1]]:
            raise ValueError(f"seed_summary.seed_range mismatch: got {s_range!r}, expected {[s_list[0], s_list[-1]]!r}")
    else:
        if s_list != [] or not _is_hex64(s_sha):
            raise ValueError("Large seed_summary (count > 200) requires seeds=[] and valid seed_list_sha256")
        if (
            type(s_range) is not list
            or len(s_range) != 2
            or not _is_strict_int(s_range[0])
            or not _is_strict_int(s_range[1])
            or s_range[0] < 0
            or s_range[1] < s_range[0]
            or (s_range[1] - s_range[0] + 1) < s_cnt
        ):
            raise ValueError(f"Invalid seed_summary.seed_range for count={s_cnt}: {s_range!r}")

    audit = entry["seed_pool_audit"]
    if not isinstance(audit, Mapping) or set(audit.keys()) != _SEED_AUDIT_EXACT_KEYS:
        raise ValueError(f"Invalid seed_pool_audit: {audit!r}")
    if type(audit["ok"]) is not bool or audit["purpose"] != entry["seed_purpose"] or type(audit["conflicts"]) is not list:
        raise ValueError(f"Invalid seed_pool_audit values: {audit!r}")
    if not _is_strict_int(audit["checked_count"]) or audit["checked_count"] != s_cnt:
        raise ValueError(f"seed_pool_audit.checked_count ({audit['checked_count']!r}) != seed_summary.count ({s_cnt})")
    if entry["seed_purpose"] in ("fresh_generation", "clean100_repro", "recovery_precommit_dev"):
        if audit["ok"] is not True or audit["conflicts"]:
            raise ValueError(
                f"{entry['seed_purpose']} entry requires seed_pool_audit.ok=True and zero conflicts, got {audit!r}"
            )
        if s_list:
            chk = check_seed_pool_conflicts(list(s_list), purpose=entry["seed_purpose"])
            if not chk["ok"]:
                raise ValueError(f"{entry['seed_purpose']} entry uses reserved/protected seeds: {chk['conflicts']}")
    elif s_list:
        chk_info = check_seed_pool_conflicts(list(s_list), purpose="fresh_generation")
        if list(audit["conflicts"]) != list(chk_info["conflicts"]):
            raise ValueError(
                f"seed_pool_audit.conflicts mismatch for {entry['seed_purpose']}: recorded={audit['conflicts']!r}, actual={chk_info['conflicts']!r}"
            )

    for int_k in ("dataset_episodes", "eligible_anchors_or_windows", "physical_batch_size", "grad_accum_steps", "effective_batch_size"):
        iv = entry[int_k]
        if iv is not None and (not _is_strict_int(iv) or iv < 1):
            raise ValueError(f"{int_k} must be strict int >= 1 or None, got {iv!r}")
    for int_k in ("optimizer_steps", "actual_sample_draws"):
        iv = entry[int_k]
        if iv is not None and (not _is_strict_int(iv) or iv < 0):
            raise ValueError(f"{int_k} must be strict int >= 0 or None, got {iv!r}")

    pb, ga, eb = entry["physical_batch_size"], entry["grad_accum_steps"], entry["effective_batch_size"]
    if any(x is not None for x in (pb, ga)):
        if pb is None or ga is None or eb is None:
            raise ValueError("physical_batch_size, grad_accum_steps, and effective_batch_size must all be provided together")
        if pb * ga != eb:
            raise ValueError(f"Batch math mismatch: physical({pb}) * grad_accum({ga}) != effective({eb})")

    os_steps, draws = entry["optimizer_steps"], entry["actual_sample_draws"]
    if os_steps is not None or draws is not None:
        if eb is not None:
            if os_steps is None or draws is None:
                raise ValueError("optimizer_steps and actual_sample_draws must both be provided when effective_batch_size is set")
            if os_steps == 0:
                if draws != 0:
                    raise ValueError(
                        f"Draw math mismatch: effective({eb}) * optimizer_steps(0) != actual_sample_draws({draws})"
                    )
            elif not ((os_steps - 1) * eb < draws <= os_steps * eb):
                raise ValueError(
                    f"Draw math mismatch: actual_sample_draws({draws}) outside valid step range "
                    f"({(os_steps - 1) * eb}, {os_steps * eb}] for effective({eb}) * optimizer_steps({os_steps})"
                )

    ep_eq = entry["actual_epochs_equivalent"]
    elig = entry["eligible_anchors_or_windows"]
    if ep_eq is not None:
        if not _is_finite_real(ep_eq) or float(ep_eq) < 0.0:
            raise ValueError(f"actual_epochs_equivalent must be finite >= 0.0 or None, got {ep_eq!r}")
        if draws is None or elig is None:
            raise ValueError("actual_epochs_equivalent requires both actual_sample_draws and eligible_anchors_or_windows")
        exp_ep = float(draws) / float(elig)
        if abs(float(ep_eq) - exp_ep) > 1e-4:
            raise ValueError(f"Epoch equivalent mismatch: recorded={ep_eq}, expected={exp_ep:.6f}")

    mt = entry["measured_throughput"]
    if mt is not None:
        if (
            not isinstance(mt, Mapping)
            or set(mt.keys()) != {"metric_name", "value"}
            or type(mt["metric_name"]) is not str
            or not mt["metric_name"].strip()
            or not _is_finite_real(mt["value"])
            or float(mt["value"]) < 0.0
        ):
            raise ValueError(f"Invalid measured_throughput: {mt!r}")

    for num_k in ("peak_vram_mib", "peak_rss_mib", "wall_clock_s", "gpu_hours", "hourly_rate_usd", "estimated_cost_usd"):
        nv = entry[num_k]
        if nv is not None and (not _is_finite_real(nv) or float(nv) < 0.0):
            raise ValueError(f"{num_k} must be finite >= 0.0 or None, got {nv!r}")

    gh, hr, cost = entry["gpu_hours"], entry["hourly_rate_usd"], entry["estimated_cost_usd"]
    if gh is not None and hr is not None:
        exp_cost = round(float(gh) * float(hr), 4)
        if cost is None or abs(float(cost) - exp_cost) > 1e-4:
            raise ValueError(f"Cost math mismatch: recorded={cost!r}, expected={exp_cost:.4f}")
    elif cost is not None:
        raise ValueError("estimated_cost_usd must be None unless both gpu_hours and hourly_rate_usd are provided")

    if exec_dom != "gpu_measured" and entry["eval_metrics"] is not None:
        raise ValueError(
            f"Non-GPU entry (execution_domain={exec_dom!r}) may not claim GPU eval_metrics"
        )
    if entry["eval_metrics"] is not None:
        em = entry["eval_metrics"]
        if not isinstance(em, Mapping) or not em:
            raise ValueError("eval_metrics must be a non-empty mapping when provided")
        rw_p, rw_t = em.get("rw_retreat_passed"), em.get("rw_retreat_total")
        if not _is_strict_int(rw_p) or not _is_strict_int(rw_t) or rw_t < 1 or not (0 <= rw_p <= rw_t):
            raise ValueError(f"Invalid eval_metrics rw_retreat counts: passed={rw_p!r}, total={rw_t!r}")
        for opt_int_k in ("strict1050_passed", "strict900_passed"):
            if opt_int_k in em and em[opt_int_k] is not None:
                if not _is_strict_int(em[opt_int_k]) or em[opt_int_k] < 0 or em[opt_int_k] > rw_t:
                    raise ValueError(f"Invalid eval_metrics.{opt_int_k}: {em[opt_int_k]!r}")

    ckpts = entry["checkpoints"]
    if type(ckpts) is not list:
        raise ValueError("checkpoints must be a list")
    seen_ckpt_ids: set[str] = set()
    for idx, ck in enumerate(ckpts):
        if not isinstance(ck, Mapping) or set(ck.keys()) != _CHECKPOINT_EXACT_KEYS:
            raise ValueError(f"checkpoints[{idx}] must have exact keys {sorted(_CHECKPOINT_EXACT_KEYS)}")
        if type(ck["checkpoint_id"]) is not str or not ck["checkpoint_id"].strip():
            raise ValueError(f"checkpoints[{idx}] missing valid checkpoint_id")
        if ck["checkpoint_id"] in seen_ckpt_ids:
            raise ValueError(f"Duplicate checkpoint_id: {ck['checkpoint_id']!r}")
        seen_ckpt_ids.add(ck["checkpoint_id"])
        if ck["step"] is not None and (not _is_strict_int(ck["step"]) or ck["step"] < 0):
            raise ValueError(f"checkpoints[{idx}].step must be strict int >= 0 or None")
        if ck["sha256"] is not None and not _is_hex64(ck["sha256"]):
            raise ValueError(f"checkpoints[{idx}].sha256 must be lowercase 64-hex or None")
        _validate_rel_path(ck["path_rel"], f"checkpoints[{idx}].path_rel")
        if type(ck["selected_for_eval"]) is not bool:
            raise ValueError(f"checkpoints[{idx}].selected_for_eval must be strict bool")

    fms = entry["failure_modes"]
    if type(fms) is not list:
        raise ValueError("failure_modes must be a list")
    for idx, fm in enumerate(fms):
        if not isinstance(fm, Mapping) or set(fm.keys()) != _FAILURE_MODE_EXACT_KEYS:
            raise ValueError(f"failure_modes[{idx}] must have exact keys {sorted(_FAILURE_MODE_EXACT_KEYS)}")
        if fm["category"] not in VALID_FAILURE_CATEGORIES:
            raise ValueError(f"failure_modes[{idx}].category invalid: {fm['category']!r}")
        if not _is_strict_int(fm["count"]) or fm["count"] < 1:
            raise ValueError(f"failure_modes[{idx}].count must be strict int >= 1")
        _validate_no_private_path(fm["detail"], f"failure_modes[{idx}].detail")

    neg_sum = entry["negative_result_summary"]
    if entry["outcome"] in ("negative", "aborted"):
        if type(neg_sum) is not str or not neg_sum.strip():
            raise ValueError(
                f"outcome={entry['outcome']!r} requires a non-empty negative_result_summary"
            )
    elif neg_sum is not None and type(neg_sum) is not str:
        raise ValueError("negative_result_summary must be str or None")

    nxs = entry["next_experiments"]
    if type(nxs) is not list:
        raise ValueError("next_experiments must be a list")
    for idx, nx in enumerate(nxs):
        if not isinstance(nx, Mapping) or set(nx.keys()) != _NEXT_EXP_EXACT_KEYS:
            raise ValueError(f"next_experiments[{idx}] must have exact keys {sorted(_NEXT_EXP_EXACT_KEYS)}")
        for nk in ("hypothesis", "proposed_change", "target_metric"):
            if type(nx[nk]) is not str or not nx[nk].strip():
                raise ValueError(f"next_experiments[{idx}].{nk} must be a non-empty string")
            _validate_no_private_path(nx[nk], f"next_experiments[{idx}].{nk}")
        if nx["priority"] not in _VALID_PRIORITIES:
            raise ValueError(f"next_experiments[{idx}].priority must be one of {_VALID_PRIORITIES}, got {nx['priority']!r}")
        ew = nx["estimated_wall_s"]
        if ew is not None and (not _is_finite_real(ew) or float(ew) < 0.0):
            raise ValueError(f"next_experiments[{idx}].estimated_wall_s must be finite >= 0.0 or None")

    notes = entry["notes"]
    if type(notes) is not list or any(type(n) is not str for n in notes):
        raise ValueError("notes must be a list of strings")
    for idx, n in enumerate(notes):
        _validate_no_private_path(n, f"notes[{idx}]")

    return {"valid": True, "experiment_id": entry["experiment_id"], "entry_sha256": recomp_sha}


def load_and_validate_ledger(ledger_path: str | Path) -> list[dict[str, Any]]:
    """Read, strictly parse, validate, and deduplicate a JSONL experiment ledger."""
    p = Path(ledger_path)
    if not p.is_file():
        raise FileNotFoundError(f"Experiment ledger not found: {p}")
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    for lineno, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        doc = _load_json_strict_text(line, f"{p.name}:{lineno}")
        check = validate_ledger_entry(doc)
        if check["experiment_id"] in seen_ids:
            raise ValueError(f"Duplicate experiment_id in ledger at line {lineno}: {check['experiment_id']!r}")
        if check["entry_sha256"] in seen_shas:
            raise ValueError(f"Duplicate entry_sha256 in ledger at line {lineno}: {check['entry_sha256']!r}")
        seen_ids.add(check["experiment_id"])
        seen_shas.add(check["entry_sha256"])
        entries.append(doc)
    return entries


def append_ledger_entry(ledger_path: str | Path, entry: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and append one entry to a JSONL ledger, refusing duplicate IDs or SHAs."""
    doc = dict(entry)
    check = validate_ledger_entry(doc)
    p = Path(ledger_path)
    if p.exists():
        existing = load_and_validate_ledger(p)
        if any(e["experiment_id"] == check["experiment_id"] for e in existing):
            raise ValueError(f"Refusing duplicate experiment_id: {check['experiment_id']!r}")
        if any(e["entry_sha256"] == check["entry_sha256"] for e in existing):
            raise ValueError(f"Refusing duplicate entry_sha256: {check['entry_sha256']!r}")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    return check


def ingest_adaptive_ceiling_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
    *,
    experiment_id: str,
    hardware_profile_id: str = "cpu_dev_only",
    seed_purpose: str | None = None,
    next_experiments: Sequence[Mapping[str, Any]] = (),
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Convert a validated adaptive ceiling receipt into a signed ledger entry."""
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        doc = _load_json_strict_text(p.read_text(encoding="utf-8"), p.name)
    else:
        doc = dict(receipt_or_path)
    validate_adaptive_ceiling_receipt(doc)

    ident = doc["identity"]
    exec_dom = str(doc["execution_domain"])
    status = str(doc["status"])
    stop_reason = str(doc["stop_reason"])

    if status == "fail":
        outcome = "negative"
        qual = "negative_result"
        neg_sum = f"Adaptive ceiling baseline failed ({stop_reason}): {doc.get('boundary_failure_reason')}"
        fmodes = [{"category": "other", "count": 1, "detail": neg_sum}]
        thr_obj = None
        wall_s = doc["candidates"][0]["composite_wall_s"] if doc.get("candidates") else None
        rss_mib = doc["candidates"][0]["peak_rss_mib"] if doc.get("candidates") else None
        vram_mib = doc["candidates"][0]["peak_vram_mib"] if doc.get("candidates") else None
    else:
        outcome = "cpu_contract_only" if exec_dom == "cpu_measured" else "positive"
        qual = "cpu_verified_only" if exec_dom == "cpu_measured" else "unqualified"
        neg_sum = None
        fmodes = []
        thr_obj = {
            "metric_name": str(doc["primary_metric_name"]),
            "value": float(doc["selected_primary_throughput"]),
        }
        wall_s = float(doc["selected_composite_wall_s"])
        rss_mib = float(doc["selected_peak_rss_mib"])
        vram_mib = float(doc["selected_peak_vram_mib"]) if doc.get("selected_peak_vram_mib") is not None else None

    seeds = list(ident.get("seeds") or ())
    if seed_purpose is None:
        if doc["workflow_stage"] in ("policy_training", "policy_evaluation") or (
            doc["workflow_stage"] == "stage2_render_encode_export" and exec_dom == "cpu_measured"
        ):
            eff_seed_purpose = "synthetic_contract"
        else:
            eff_seed_purpose = "fresh_generation"
    else:
        eff_seed_purpose = seed_purpose
    merged_notes = [
        f"stop_reason={stop_reason}",
        f"selected_candidate={doc.get('selected_candidate')}",
        f"speedup_vs_baseline={doc.get('speedup_vs_baseline')}",
        *[str(n) for n in notes],
    ]
    return build_experiment_ledger_entry(
        experiment_id=experiment_id,
        task_id=str(ident["task_id"]),
        workflow_stage=str(doc["workflow_stage"]),
        policy_or_method=str(ident["method_id"]),
        hardware_profile_id=hardware_profile_id,
        execution_domain=exec_dom,
        qualification_status=qual,
        outcome=outcome,
        effective_batch_size=ident.get("effective_batch_size"),
        seeds=seeds,
        seed_purpose=eff_seed_purpose,
        measured_throughput=thr_obj,
        peak_vram_mib=vram_mib,
        peak_rss_mib=rss_mib,
        wall_clock_s=wall_s,
        gpu_hours=(round(wall_s / 3600.0, 6) if (exec_dom == "gpu_measured" and wall_s is not None) else None),
        ceiling_receipt_sha256=str(doc["receipt_sha256"]),
        failure_modes=fmodes,
        negative_result_summary=neg_sum,
        next_experiments=next_experiments,
        notes=merged_notes,
    )


def ingest_verified_benchmark_results(
    results_dir: str | Path | None = None,
    *,
    reference_evidence_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read-only ingest of protected ``results/*.json`` and verified reference evidence into signed ledger entries."""
    root = RESULTS_DIR if results_dir is None else Path(results_dir)
    entries: list[dict[str, Any]] = []
    gp = capture_git_provenance()

    # 1. Diffusion verified clean100 checkpoints
    diff_p = root / "diffusion_clean100_verified.json"
    if diff_p.is_file():
        diff_sha = sha256_file(diff_p)
        diff = _load_json_strict_text(diff_p.read_text(encoding="utf-8"), diff_p.name)
        elig_anchors = int(diff["dataset"]["eligible_anchor_count"])
        bs = int(diff["training"]["batch_size"])
        for row in diff["evaluation"]["locked40"]:
            cid = str(row["checkpoint_id"])
            m = re.search(r"(\d+)", cid)
            steps = int(m.group(1)) if m else None
            draws = (bs * steps) if steps is not None else None
            rw_f = row.get("rw_failures") or {}
            fms = []
            for src_k, cat in (
                ("torque_guard", "torque_guard"),
                ("carried_object_env_contact", "slip_or_drop"),
                ("distractor_contact", "distractor_contact"),
                ("timeout", "timeout"),
                ("other", "other"),
            ):
                if int(rw_f.get(src_k, 0)) > 0:
                    fms.append({"category": cat, "count": int(rw_f[src_k]), "detail": f"rw1650:{src_k}"})
            eval_wall = row.get("eval_wall_s")
            train_wall = (row.get("training_segment") or {}).get("cumulative_wall_s_approx")
            total_wall = float(eval_wall) + float(train_wall) if eval_wall is not None and train_wall is not None else None
            entries.append(
                build_experiment_ledger_entry(
                    experiment_id=f"clean100_{cid}",
                    task_id="cube_handover_v1",
                    workflow_stage="policy_evaluation",
                    policy_or_method=f"diffusion_policy_ema ({cid})",
                    hardware_profile_id="canonical_n16_32g",
                    execution_domain="gpu_measured",
                    qualification_status="gpu_qualified",
                    outcome="positive",
                    git_provenance=gp,
                    config_path_rel="results/diffusion_clean100_verified.json",
                    config_sha256=diff_sha,
                    dataset_id="clean100_normal_only",
                    dataset_episodes=100,
                    eligible_anchors_or_windows=elig_anchors,
                    physical_batch_size=bs,
                    grad_accum_steps=1,
                    effective_batch_size=bs,
                    optimizer_steps=steps,
                    actual_sample_draws=draws,
                    checkpoints=[
                        {
                            "checkpoint_id": cid,
                            "step": steps,
                            "sha256": row.get("ema_model_sha256"),
                            "path_rel": None,
                            "selected_for_eval": cid == "diffusion_028000_ema",
                        }
                    ],
                    seeds=list(range(5000, 5020)) + list(range(5100, 5120)),
                    seed_purpose="eval_cohort",
                    peak_vram_mib=row.get("peak_total_vram_mib"),
                    wall_clock_s=eval_wall,
                    gpu_hours=round(total_wall / 3600.0, 6) if total_wall is not None and total_wall > 0 else None,
                    eval_metrics={
                        "cohort": "locked40_reused",
                        "rw_retreat_passed": int(row["rw_retreat"]["passed"]),
                        "rw_retreat_total": 40,
                        "strict1050_passed": int(row["strict1050"]["passed"]),
                        "strict900_passed": int(row["strict900"]["passed"]),
                    },
                    failure_modes=fms,
                    next_experiments=[
                        {
                            "hypothesis": "Targeted recovery on disjoint dev seeds with frozen ResNet18 BN reduces slip/torque failures.",
                            "proposed_change": "Qualify teacher recovery macro on future_dagger_precommit_24 before touching locked40.",
                            "target_metric": "rw_retreat_passed",
                            "priority": "high",
                        }
                    ],
                    notes=[
                        "Read-only ingest from protected results/diffusion_clean100_verified.json (reused40 caveat preserved).",
                        "Native evaluation timing may be withheld; combined GPU hours only reported when both train and eval durations are known.",
                    ],
                )
            )

    # 2. ACT verified clean100 (0/40 negative result preserved faithfully!)
    act_p = root / "act_clean100_verified.json"
    if act_p.is_file():
        act_sha = sha256_file(act_p)
        act = _load_json_strict_text(act_p.read_text(encoding="utf-8"), act_p.name)
        elig_h30 = int(act["dataset"]["complete_h30_windows"])
        bs = int(act["training"]["batch_size"])
        for row in act["evaluation"]["locked40"]:
            cid = str(row["checkpoint_id"])
            steps = int(act["training"]["total_updates"])
            draws = bs * steps
            rw_f = row.get("rw_failures") or {}
            fms = []
            for src_k, cat in (
                ("torque_guard", "torque_guard"),
                ("forbidden_contact", "forbidden_contact"),
                ("distractor_contact", "distractor_contact"),
                ("timeout", "timeout"),
                ("other", "other"),
            ):
                if int(rw_f.get(src_k, 0)) > 0:
                    fms.append({"category": cat, "count": int(rw_f[src_k]), "detail": f"rw1650:{src_k}"})
            train_wall = float((row.get("training_segment") or {}).get("cumulative_owner_wall_s", 0.0))
            eval_total_wall = float(row["total_wall_s"]) if row.get("total_wall_s") is not None else None
            act_total_gpu_wall = train_wall + eval_total_wall if eval_total_wall is not None else None
            entries.append(
                build_experiment_ledger_entry(
                    experiment_id=f"clean100_{cid}",
                    task_id="cube_handover_v1",
                    workflow_stage="policy_evaluation",
                    policy_or_method=f"act_policy_h30_h8 ({cid})",
                    hardware_profile_id="canonical_n16_32g",
                    execution_domain="gpu_measured",
                    qualification_status="negative_result",
                    outcome="negative",
                    git_provenance=gp,
                    config_path_rel="results/act_clean100_verified.json",
                    config_sha256=act_sha,
                    dataset_id="clean100_normal_only",
                    dataset_episodes=100,
                    eligible_anchors_or_windows=elig_h30,
                    physical_batch_size=bs,
                    grad_accum_steps=1,
                    effective_batch_size=bs,
                    optimizer_steps=steps,
                    actual_sample_draws=draws,
                    checkpoints=[
                        {
                            "checkpoint_id": cid,
                            "step": steps,
                            "sha256": row.get("model_weights_sha256"),
                            "path_rel": None,
                            "selected_for_eval": True,
                        }
                    ],
                    seeds=list(range(5000, 5020)) + list(range(5100, 5120)),
                    seed_purpose="eval_cohort",
                    peak_vram_mib=row.get("peak_total_vram_mib"),
                    wall_clock_s=eval_total_wall,
                    gpu_hours=round(act_total_gpu_wall / 3600.0, 6) if act_total_gpu_wall is not None and act_total_gpu_wall > 0 else None,
                    eval_metrics={
                        "cohort": "locked40_dev4_selected",
                        "rw_retreat_passed": int(row["rw_retreat"]["passed"]),
                        "rw_retreat_total": 40,
                        "strict1050_passed": int(row["strict1050"]["passed"]),
                        "strict900_passed": int(row["strict900"]["passed"]),
                    },
                    failure_modes=fms,
                    negative_result_summary=(
                        "ACT 32K (dev4-selected, H30/H8) scored 0/40 RW+retreat and 0/40 strict1050 on matched locked40 "
                        f"({rw_f.get('torque_guard', 0)} torque_guard, {rw_f.get('forbidden_contact', 0)} forbidden_contact, "
                        f"{rw_f.get('timeout', 0)} timeout). Simulation outcome preserved as negative baseline."
                    ),
                    next_experiments=[
                        {
                            "hypothesis": "Compare temporal ensembling / action-chunk smoothness or larger compute-matched exposure on dev4.",
                            "proposed_change": "Separate --custom-ablation ACT experiment with explicit chunk/KL sweep on dev4 before locked40.",
                            "target_metric": "rw_retreat_passed",
                            "priority": "medium",
                        }
                    ],
                    notes=[
                        "Read-only ingest from protected results/act_clean100_verified.json.",
                        "Native evaluation wall/memory withheld from the publication projection; combined GPU cost remains unknown unless both durations supplied.",
                    ],
                )
            )

    # 3. Diffusion DAgger pending (preserving negative BN-drift ablation note!)
    dag_p = root / "diffusion_dagger_pending.json"
    if dag_p.is_file():
        dag_sha = sha256_file(dag_p)
        dag = _load_json_strict_text(dag_p.read_text(encoding="utf-8"), dag_p.name)
        tr = dag.get("training") or {}
        checklist = (dag.get("evaluation") or {}).get("insert_after_verification_checklist") or []
        entries.append(
            build_experiment_ledger_entry(
                experiment_id="clean100_diffusion_dagger_pending",
                task_id="cube_handover_v1",
                workflow_stage="policy_training",
                policy_or_method="diffusion_dagger_pending",
                hardware_profile_id="canonical_n16_32g",
                execution_domain="gpu_plan_only_unmeasured",
                qualification_status="unqualified",
                outcome="plan_only",
                git_provenance=gp,
                config_path_rel="results/diffusion_dagger_pending.json",
                config_sha256=dag_sha,
                dataset_id="clean100_normal_only",
                failure_modes=[
                    {
                        "category": "batchnorm_drift",
                        "count": 1,
                        "detail": str(tr.get("known_negative_ablation_note", "")),
                    }
                ],
                next_experiments=[
                    {
                        "hypothesis": "Follow pre-commit recovery gate checklist before promoting DAgger.",
                        "proposed_change": str(item),
                        "target_metric": "rw_retreat_passed",
                        "priority": "high" if idx == 0 else "medium",
                    }
                    for idx, item in enumerate(checklist)
                ],
                notes=[
                    "Read-only ingest from protected results/diffusion_dagger_pending.json (status=pending; zero locked40 score).",
                    str(tr.get("passive_diagnostic_note", "")),
                ],
            )
        )

    # 4. ACT Adaptive v2 1.792M EMA verified locked40 result (historical ACT 32K 0/40 preserved above!)
    if results_dir is None or reference_evidence_dir is not None:
        ref_root = (REPO_ROOT / "docs" / "reference_evidence") if reference_evidence_dir is None else Path(reference_evidence_dir)
        act_adapt_p = ref_root / "act_adaptive_1792k_locked40_verified.json"
        if act_adapt_p.is_file():
            act_adapt_sha = sha256_file(act_adapt_p)
            ev = _load_json_strict_text(act_adapt_p.read_text(encoding="utf-8"), act_adapt_p.name)
            ds_ev = ev["dataset"]
            tr_ev = ev["training"]
            eval_ev = ev["evaluation_locked40"]
            prov_ev = ev["provenance_sha256"]
            rw_f = eval_ev["rw_failures"]
            fms = []
            for src_k, cat in (
                ("timeout", "timeout"),
                ("torque_guard", "torque_guard"),
                ("distractor_contact", "distractor_contact"),
                ("forbidden_contact", "forbidden_contact"),
                ("stable_grasp_slip", "slip_or_drop"),
                ("other", "other"),
            ):
                if int(rw_f.get(src_k, 0)) > 0:
                    fms.append({"category": cat, "count": int(rw_f[src_k]), "detail": f"rw1650:{src_k}"})
            train_wall = float(tr_ev["owner_wall_s"])
            eval_owner_wall = float(eval_ev["owner_wall_s"]) if eval_ev.get("owner_wall_s") is not None else None
            eval_inner_wall = float(eval_ev["inner_eval_wall_s"]) if eval_ev.get("inner_eval_wall_s") is not None else None
            entries.append(
                build_experiment_ledger_entry(
                    experiment_id="clean100_act_adaptive_v2_d1792000_u018667",
                    task_id="cube_handover_v1",
                    workflow_stage="policy_evaluation",
                    policy_or_method="act_adaptive_v2_ema (d1792000_u018667)",
                    hardware_profile_id="canonical_n16_32g",
                    execution_domain="gpu_measured",
                    qualification_status="gpu_qualified",
                    outcome="positive",
                    git_provenance=gp,
                    config_path_rel="docs/reference_evidence/act_adaptive_1792k_locked40_verified.json",
                    config_sha256=act_adapt_sha,
                    dataset_id=str(ds_ev["dataset_id"]),
                    dataset_manifest_sha256=str(ds_ev["dataset_manifest_sha256"]),
                    dataset_episodes=int(ds_ev["episodes"]),
                    eligible_anchors_or_windows=int(ds_ev["complete_h30_windows"]),
                    physical_batch_size=int(tr_ev["physical_batch_size"]),
                    grad_accum_steps=int(tr_ev["grad_accum_steps"]),
                    effective_batch_size=int(tr_ev["effective_batch_size"]),
                    optimizer_steps=int(tr_ev["optimizer_steps"]),
                    actual_sample_draws=int(tr_ev["actual_sample_draws"]),
                    checkpoints=[
                        {
                            "checkpoint_id": str(tr_ev["checkpoint_id"]),
                            "step": int(tr_ev["optimizer_steps"]),
                            "sha256": str(prov_ev["ema_model_safetensors_sha256"]),
                            "path_rel": None,
                            "selected_for_eval": True,
                        }
                    ],
                    seeds=list(range(5000, 5020)) + list(range(5100, 5120)),
                    seed_purpose="eval_cohort",
                    peak_vram_mib=eval_ev.get("peak_total_vram_mib"),
                    wall_clock_s=eval_inner_wall,
                    gpu_hours=round((train_wall + eval_owner_wall) / 3600.0, 6) if eval_owner_wall is not None else None,
                    eval_metrics={
                        "cohort": "locked40_dev8_selected",
                        "rw_retreat_passed": int(eval_ev["rw_retreat"]["passed"]),
                        "rw_retreat_total": int(eval_ev["rw_retreat"]["total"]),
                        "strict1050_passed": int(eval_ev["strict1050"]["passed"]),
                        "strict900_passed": int(eval_ev["strict900"]["passed"]),
                    },
                    failure_modes=fms,
                    next_experiments=[
                        {
                            "hypothesis": "Compare exposure-matched ACT Adaptive v2 against Diffusion 28K EMA and evaluate recovery/DAgger strictly on disjoint dev seeds.",
                            "proposed_change": "Keep locked40 untouched for model selection; qualify task-aware Stage 1/2 factory on RTX 5090 before expanding training corpora.",
                            "target_metric": "rw_retreat_passed",
                            "priority": "medium",
                        }
                    ],
                    notes=[
                        "Read-only ingest from docs/reference_evidence/act_adaptive_1792k_locked40_verified.json (simulation-only, dev8-selected with locked40 untouched at selection).",
                        "Partial final optimizer step: 18666 * 96 + 64 = 1792000 counted draws (18667 updates).",
                        "Historical legacy ACT 32K (clean100_act_032000, 0/40, 256K draws, B=8, all-BF16 negative-KL bug) is preserved intact above.",
                    ],
                )
            )
    return entries


def export_ledger_report(
    entries: Sequence[Mapping[str, Any]],
    *,
    out_md: str | Path | None = None,
    out_csv: str | Path | None = None,
    title: str = "SO-101 Experiment Ledger Report",
) -> dict[str, Any]:
    """Export validated ledger entries into domain-separated Markdown and RFC-4180 CSV."""
    if not entries:
        raise ValueError("Cannot export report from empty ledger entries")
    validated = [dict(e) for e in entries]
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    for e in validated:
        chk = validate_ledger_entry(e)
        if chk["experiment_id"] in seen_ids:
            raise ValueError(f"Duplicate experiment_id in export_ledger_report: {chk['experiment_id']!r}")
        if chk["entry_sha256"] in seen_shas:
            raise ValueError(f"Duplicate entry_sha256 in export_ledger_report: {chk['entry_sha256']!r}")
        seen_ids.add(chk["experiment_id"])
        seen_shas.add(chk["entry_sha256"])

    def _md_cell(val: Any) -> str:
        return str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("|", "\\|")

    gpu_rows = [e for e in validated if e["execution_domain"] == "gpu_measured"]
    cpu_rows = [e for e in validated if e["execution_domain"] == "cpu_measured"]
    plan_rows = [e for e in validated if e["execution_domain"] == "gpu_plan_only_unmeasured"]

    def _fmt_table(rows: list[dict[str, Any]], heading: str) -> list[str]:
        lines = [f"## {heading}", ""]
        if not rows:
            return [*lines, "_None recorded._", ""]
        lines.append(
            "| Experiment ID | Task | Stage | Method | Profile | Outcome | Throughput / Eval | Draws (Ep Eq) | Peak VRAM (MiB) | Peak RSS (MiB) | Wall (s) | Cost (USD) |"
        )
        lines.append("|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["eval_metrics"] is not None:
                em = r["eval_metrics"]
                metric_str = f"RW {em.get('rw_retreat_passed')}/{em.get('rw_retreat_total')} (ST1050 {em.get('strict1050_passed')})"
            elif r["measured_throughput"] is not None:
                mt = r["measured_throughput"]
                metric_str = f"{mt['value']} {mt['metric_name']}"
            else:
                metric_str = "—"
            draws_str = (
                f"{r['actual_sample_draws']} ({r['actual_epochs_equivalent']:.2f})"
                if r["actual_sample_draws"] is not None and r["actual_epochs_equivalent"] is not None
                else (str(r["actual_sample_draws"]) if r["actual_sample_draws"] is not None else "—")
            )
            lines.append(
                f"| `{_md_cell(r['experiment_id'])}` | `{_md_cell(r['task_id'])}` | `{_md_cell(r['workflow_stage'])}` | {_md_cell(r['policy_or_method'])} | "
                f"`{_md_cell(r['hardware_profile_id'])}` | `{_md_cell(r['outcome'])}` | {_md_cell(metric_str)} | {_md_cell(draws_str)} | "
                f"{r['peak_vram_mib'] if r['peak_vram_mib'] is not None else '—'} | "
                f"{r['peak_rss_mib'] if r['peak_rss_mib'] is not None else '—'} | "
                f"{r['wall_clock_s'] if r['wall_clock_s'] is not None else '—'} | "
                f"{r['estimated_cost_usd'] if r['estimated_cost_usd'] is not None else '—'} |"
            )
        lines.append("")
        return lines

    md_lines: list[str] = [
        f"# {title}",
        "",
        "> **Domain Separation Notice:** `gpu_measured`, `cpu_measured`, and `gpu_plan_only_unmeasured` tables are strictly separated and must never be ranked against each other. Negative and aborted results are retained verbatim.",
        "",
    ]
    md_lines.extend(_fmt_table(gpu_rows, "GPU-Measured Experiments (`gpu_measured`)"))
    md_lines.extend(_fmt_table(cpu_rows, "CPU-Measured Benchmarks & Contracts (`cpu_measured`)"))
    md_lines.extend(_fmt_table(plan_rows, "Plan-Only / Pending (`gpu_plan_only_unmeasured`)"))

    # Negative results & failure taxonomy
    md_lines.extend(["## Negative Results & Failure Taxonomy", ""])
    fail_totals: dict[str, int] = {}
    neg_notes: list[str] = []
    for r in validated:
        if r.get("negative_result_summary"):
            neg_notes.append(f"- **`{_md_cell(r['experiment_id'])}` (`{_md_cell(r['outcome'])}`):** {_md_cell(r['negative_result_summary'])}")
        for fm in r.get("failure_modes") or ():
            cat = str(fm["category"])
            fail_totals[cat] = fail_totals.get(cat, 0) + int(fm["count"])
    if neg_notes:
        md_lines.extend(neg_notes)
        md_lines.append("")
    if fail_totals:
        md_lines.append("| Failure Category | Total Count |")
        md_lines.append("|---|---:|")
        for cat in sorted(fail_totals):
            md_lines.append(f"| `{cat}` | {fail_totals[cat]} |")
        md_lines.append("")
    else:
        md_lines.extend(["_No failure modes recorded._", ""])

    # Next experiments queue
    md_lines.extend(["## Next Experiments Queue", ""])
    nx_rows = [
        (r["experiment_id"], nx)
        for r in validated
        for nx in (r.get("next_experiments") or ())
    ]
    if nx_rows:
        md_lines.append("| Source Experiment | Priority | Hypothesis | Proposed Change | Target Metric | Est. Wall (s) |")
        md_lines.append("|---|---|---|---|---|---:|")
        for eid, nx in nx_rows:
            md_lines.append(
                f"| `{_md_cell(eid)}` | `{_md_cell(nx.get('priority', 'medium'))}` | {_md_cell(nx['hypothesis'])} | {_md_cell(nx['proposed_change'])} | `{_md_cell(nx['target_metric'])}` | {nx['estimated_wall_s'] if nx.get('estimated_wall_s') is not None else '—'} |"
            )
        md_lines.append("")
    else:
        md_lines.extend(["_No queued follow-up experiments._", ""])

    # Reproducibility appendix
    md_lines.extend(["## Reproducibility Appendix", ""])
    md_lines.append("| Experiment ID | Git Commit | Dirty | Config Rel | Dataset ID | Seeds | Entry SHA-256 |")
    md_lines.append("|---|---|---|---|---|---:|---|")
    for r in validated:
        md_lines.append(
            f"| `{r['experiment_id']}` | `{str(r['git_commit'])[:12]}` | `{r['git_dirty']}` | `{r['config_path_rel'] or '—'}` | "
            f"`{r['dataset_id'] or '—'}` | {r['seed_summary']['count']} | `{str(r['entry_sha256'])[:16]}...` |"
        )
    md_text = "\n".join(md_lines) + "\n"

    csv_buf = io.StringIO()
    cols = (
        "experiment_id",
        "execution_domain",
        "workflow_stage",
        "task_id",
        "policy_or_method",
        "hardware_profile_id",
        "qualification_status",
        "outcome",
        "git_commit",
        "git_dirty",
        "dataset_id",
        "seed_count",
        "seed_purpose",
        "physical_batch_size",
        "grad_accum_steps",
        "effective_batch_size",
        "optimizer_steps",
        "actual_sample_draws",
        "actual_epochs_equivalent",
        "throughput_metric",
        "throughput_value",
        "rw_retreat_passed",
        "strict1050_passed",
        "peak_vram_mib",
        "peak_rss_mib",
        "wall_clock_s",
        "gpu_hours",
        "estimated_cost_usd",
        "negative_result_summary",
        "entry_sha256",
    )
    writer = csv.DictWriter(csv_buf, fieldnames=cols, lineterminator="\n")
    writer.writeheader()
    for r in validated:
        mt = r.get("measured_throughput") or {}
        em = r.get("eval_metrics") or {}
        writer.writerow(
            {
                "experiment_id": r["experiment_id"],
                "execution_domain": r["execution_domain"],
                "workflow_stage": r["workflow_stage"],
                "task_id": r["task_id"],
                "policy_or_method": r["policy_or_method"],
                "hardware_profile_id": r["hardware_profile_id"],
                "qualification_status": r["qualification_status"],
                "outcome": r["outcome"],
                "git_commit": r["git_commit"],
                "git_dirty": r["git_dirty"],
                "dataset_id": r["dataset_id"],
                "seed_count": r["seed_summary"]["count"],
                "seed_purpose": r["seed_purpose"],
                "physical_batch_size": r["physical_batch_size"],
                "grad_accum_steps": r["grad_accum_steps"],
                "effective_batch_size": r["effective_batch_size"],
                "optimizer_steps": r["optimizer_steps"],
                "actual_sample_draws": r["actual_sample_draws"],
                "actual_epochs_equivalent": r["actual_epochs_equivalent"],
                "throughput_metric": mt.get("metric_name"),
                "throughput_value": mt.get("value"),
                "rw_retreat_passed": em.get("rw_retreat_passed"),
                "strict1050_passed": em.get("strict1050_passed"),
                "peak_vram_mib": r["peak_vram_mib"],
                "peak_rss_mib": r["peak_rss_mib"],
                "wall_clock_s": r["wall_clock_s"],
                "gpu_hours": r["gpu_hours"],
                "estimated_cost_usd": r["estimated_cost_usd"],
                "negative_result_summary": r["negative_result_summary"],
                "entry_sha256": r["entry_sha256"],
            }
        )
    csv_text = csv_buf.getvalue()

    if out_md is not None:
        mp = Path(out_md)
        mp.parent.mkdir(parents=True, exist_ok=True)
        with mp.open("x", encoding="utf-8") as fh:
            fh.write(md_text)
    if out_csv is not None:
        cp = Path(out_csv)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with cp.open("x", encoding="utf-8", newline="") as fh:
            fh.write(csv_text)

    return {
        "entry_count": len(validated),
        "gpu_measured_count": len(gpu_rows),
        "cpu_measured_count": len(cpu_rows),
        "plan_only_count": len(plan_rows),
        "failure_category_totals": fail_totals,
        "markdown": md_text,
        "csv": csv_text,
        "out_md": str(out_md) if out_md is not None else None,
        "out_csv": str(out_csv) if out_csv is not None else None,
    }


__all__ = [
    "EXPERIMENT_LEDGER_ENTRY_SCHEMA",
    "VALID_FAILURE_CATEGORIES",
    "VALID_OUTCOMES",
    "VALID_QUALIFICATION_STATUSES",
    "VALID_SEED_PURPOSES",
    "append_ledger_entry",
    "build_experiment_ledger_entry",
    "capture_git_provenance",
    "compute_ledger_entry_sha256",
    "export_ledger_report",
    "ingest_adaptive_ceiling_receipt",
    "ingest_verified_benchmark_results",
    "load_and_validate_ledger",
    "validate_ledger_entry",
]
