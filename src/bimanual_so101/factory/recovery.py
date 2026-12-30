"""Configurable post-evaluation DAgger / recovery stage interface (PENDING research lane).

Enforces non-negotiable hygiene before any future recovery dataset can be built:
  1. Never leak ``locked40``, ``final_unseen_holdout``, or ``clean100_train`` seeds.
  2. Never turn unsafe, guard-terminated, or unverified policy failures into synthetic
     success labels.
  3. Always emit ``HOLD_PENDING_RESEARCH_QUALIFICATION`` until a separate research lane
     verifies a physical recovery labeling method and passes Stage 1 certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from .contracts import QualificationRecord, check_seed_pool_conflicts

RECOVERY_STAGE_PENDING_STATUS = "HOLD_PENDING_RESEARCH_QUALIFICATION"
RECOMMENDED_DAGGER_DEV_POOL = "future_dagger_precommit_24"
_VERIFIED_RECOVERY_LABELS: frozenset[str] = frozenset({"physically_recertified_recovery"})


@dataclass(frozen=True)
class RecoveryStageSpec:
    """Declarative specification for a post-evaluation DAgger/recovery round."""

    stage_id: str
    base_task_id: str
    base_policy_type: str
    base_checkpoint_id: str
    target_pool_name: str = RECOMMENDED_DAGGER_DEV_POOL
    require_physical_recertification: bool = True
    require_causal_36d: bool = True
    freeze_batchnorm_on_finetune: bool = True
    max_recovery_episodes: int = 24
    notes: str = ""

    def validate(self) -> None:
        if self.max_recovery_episodes < 1:
            raise ValueError("max_recovery_episodes must be >= 1")
        if not self.require_physical_recertification:
            raise ValueError("Recovery stage cannot disable require_physical_recertification")
        if not self.require_causal_36d:
            raise ValueError("Recovery stage cannot disable require_causal_36d")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "base_task_id": self.base_task_id,
            "base_policy_type": self.base_policy_type,
            "base_checkpoint_id": self.base_checkpoint_id,
            "target_pool_name": self.target_pool_name,
            "require_physical_recertification": self.require_physical_recertification,
            "require_causal_36d": self.require_causal_36d,
            "freeze_batchnorm_on_finetune": self.freeze_batchnorm_on_finetune,
            "max_recovery_episodes": int(self.max_recovery_episodes),
            "notes": self.notes,
        }


class RecoveryStageAdapter(Protocol):
    """Replaceable interface for future verified DAgger / recovery data generators."""

    adapter_id: str
    qualification: QualificationRecord

    def plan_round(
        self,
        spec: RecoveryStageSpec,
        candidate_seeds: Sequence[int],
        *,
        failure_summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ...


class PendingResearchRecoveryAdapter:
    """Fail-closed pending placeholder matching ``results/diffusion_dagger_pending.json``."""

    adapter_id: str = "pending_research_dagger_v1"

    def __init__(self) -> None:
        self.qualification: QualificationRecord = _pending_qual()

    def plan_round(
        self,
        spec: RecoveryStageSpec,
        candidate_seeds: Sequence[int],
        *,
        failure_summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return plan_recovery_round(spec, candidate_seeds, failure_summary=failure_summary)


def _pending_qual() -> QualificationRecord:
    return QualificationRecord(
        status="blocked",
        cpu_verified=True,
        gpu_physics_qualified=False,
        gpu_render_qualified=False,
        sim2real_qualified=False,
        evidence_summary=(
            "Interface and safety gates only. No DAgger/recovery labeling method is qualified "
            "or claimed in this checkout; results/diffusion_dagger_pending.json remains pending."
        ),
        blockers=(
            "Separate research lane must verify recovery labeling under identical physical guards.",
            "Diffusion fine-tuning must control 60 ResNet18 BatchNorm layers (180 buffers) to prevent running-stat drift.",
            "Never generate synthetic success labels from failed or uncertified policy rollouts.",
        ),
    )


def plan_recovery_round(
    spec: RecoveryStageSpec,
    candidate_seeds: Sequence[int],
    *,
    failure_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit a proposed post-evaluation recovery round (always returns HOLD until qualified)."""
    spec.validate()
    if not candidate_seeds:
        raise ValueError("candidate_seeds must be non-empty")
    if len(set(candidate_seeds)) != len(candidate_seeds):
        raise ValueError("candidate_seeds must be unique")
    if len(candidate_seeds) > spec.max_recovery_episodes:
        raise ValueError(
            f"candidate_seeds length {len(candidate_seeds)} exceeds max_recovery_episodes={spec.max_recovery_episodes}"
        )
    seed_audit = check_seed_pool_conflicts(candidate_seeds, purpose="recovery_precommit_dev")
    bn_audit: dict[str, Any] = {"required": False, "passed": True, "note": "Not applicable to policy type."}
    if spec.base_policy_type.lower() == "diffusion":
        bn_audit = {
            "required": True,
            "passed": bool(spec.freeze_batchnorm_on_finetune),
            "note": (
                "Diffusion ResNet18 BatchNorm buffers drifted during a rolled-back 512-step fine-tune; "
                "freeze_batchnorm_on_finetune must remain True unless explicitly justified."
            ),
        }

    blockers: list[str] = []
    if not seed_audit["ok"]:
        blockers.append(f"Seed split conflict detected: {seed_audit['conflicts']}")
    if not bn_audit["passed"]:
        blockers.append("Diffusion recovery round must freeze or explicitly control ResNet18 BatchNorm stats.")
    blockers.append("No DAgger/recovery labeling method is verified yet in this checkout (pending research lane).")

    return {
        "schema_version": "so101_recovery_stage_plan_v1",
        "status": RECOVERY_STAGE_PENDING_STATUS,
        "spec": spec.to_dict(),
        "seed_audit": seed_audit,
        "recommended_dev_pool": RECOMMENDED_DAGGER_DEV_POOL,
        "batchnorm_audit": bn_audit,
        "failure_summary_received": dict(failure_summary) if failure_summary else None,
        "synthetic_labels_generated": False,
        "live_authorized": False,
        "blockers": blockers,
        "policy_rule": "Policy failures NEVER become synthetic successful labels without full Stage 1 physical recertification.",
        "gpu_touched": False,
    }


def validate_recovery_candidate_traces(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reject empty, unaccepted, guard-failed, unverified, or non-strict-bool recovery traces."""
    if not traces:
        raise ValueError("Recovery trace validation requires a non-empty list of traces")
    rejected: list[dict[str, Any]] = []
    accepted = 0
    for idx, tr in enumerate(traces):
        if not isinstance(tr, Mapping):
            rejected.append({"index": idx, "reason": "trace must be a mapping"})
            continue
        label = str(tr.get("label", ""))
        if label not in _VERIFIED_RECOVERY_LABELS:
            rejected.append(
                {
                    "index": idx,
                    "reason": f"label {label!r} is not in verified allowlist {sorted(_VERIFIED_RECOVERY_LABELS)}",
                }
            )
            continue
        if tr.get("accepted") is not True:
            rejected.append({"index": idx, "reason": f"accepted must be strict bool True, got {tr.get('accepted')!r}"})
            continue
        if "guard_failure" not in tr or tr["guard_failure"] is not None:
            rejected.append({"index": idx, "reason": f"guard_failure must be explicitly null, got {tr.get('guard_failure', '<missing>')!r}"})
            continue
        if tr.get("strict_passed") is not True or tr.get("relaxed_passed") is not True:
            rejected.append({"index": idx, "reason": "strict_passed and relaxed_passed must be strict bool True"})
            continue
        accepted += 1
    if rejected:
        raise ValueError(f"Recovery trace validation rejected {len(rejected)} trace(s): {rejected[:5]}")
    return {
        "ok": True,
        "accepted_count": accepted,
        "rejected_count": 0,
        "qualification_status": RECOVERY_STAGE_PENDING_STATUS,
    }


__all__ = [
    "RECOMMENDED_DAGGER_DEV_POOL",
    "RECOVERY_STAGE_PENDING_STATUS",
    "PendingResearchRecoveryAdapter",
    "RecoveryStageAdapter",
    "RecoveryStageSpec",
    "plan_recovery_round",
    "validate_recovery_candidate_traces",
]
