"""Replaceable trajectory-generator registry and strict matched benchmark protocol.

ScheduleGen (``schedulegen_milp_v1``) is the initial GPU-qualified implementation for
``cube_handover_v1``. Additional generators (``scripted_ik_spline_v1``,
``soft_mimic_bilinear_v0``) and external reference adapter placeholders
(Isaac Lab Mimic, SkillGen/cuRobo, RoboTwin MLLM synthesis) share the same
``TrajectoryGenerator`` protocol and matched comparison receipt schema (v2).

Unmatched, duplicate, empty-metric, tampered, or relabeled historical generator
comparisons FAIL CLOSED (``comparable=False, ranking_allowed=False``).
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from bimanual_so101.core.paths import CONFIGS_DIR, MANIFESTS_DIR, RESULTS_DIR
from bimanual_so101.data.clean100_manifest import sha256_file

from .profiles import _load_json_strict, validate_stage1_cert_gate

from .contracts import (
    CANONICAL_GENERATOR_ID,
    CANONICAL_PHYSICS_BACKEND,
    CANONICAL_RENDERER_VARIANT,
    CANONICAL_RESOLUTION_HW,
    CANONICAL_TASK_ID,
    PHYSICS_BACKEND_CAPABILITIES,
    SUPPORTED_RENDERER_VARIANTS,
    EmbodimentSpec,
    ExpertPlanArtifact,
    QualificationRecord,
    TaskSpec,
    TrajectoryGenerator,
    build_factory_job_spec,
    canonical_so101_embodiment,
    compute_job_spec_digest,
)
from .tasks import TASK_REGISTRY
from .mimic_retarget import (
    MIMIC_RETARGET_GENERATOR_ID,
    MimicSE3RetargetCPUGenerator,
)
from .tasks.bimanual_cloth_fold import (
    ALLOWED_BIMANUAL_CLOTH_OVERRIDES,
    BIMANUAL_CLOTH_GENERATOR_ID,
    BIMANUAL_CLOTH_TASK_ID,
    BimanualTensionedClothFoldGenerator,
    validate_bimanual_cloth_overrides,
)
from .tasks.bimanual_cube_sort import (
    ALLOWED_SORT_OVERRIDES,
    BIMANUAL_SORT_GENERATOR_ID,
    BIMANUAL_SORT_TASK_ID,
    BimanualIKSortGenerator,
    validate_bimanual_sort_overrides,
)
from .tasks.legacy_cloth_unavailable import (
    ALLOWED_CLOTH_OVERRIDES,
    CLOTH_FOLD_GENERATOR_ID,
    CLOTH_FOLD_TASK_ID,
    SoftMimicClothFoldGenerator,
    validate_cloth_overrides,
)
from .tasks.cooperative_stack_bimanual import (
    ALLOWED_COOP_BIMANUAL_OVERRIDES,
    COOP_BIMANUAL_GENERATOR_ID,
    COOP_BIMANUAL_TASK_ID,
    CooperativeBimanualStackGenerator,
    validate_cooperative_bimanual_overrides,
)
from .tasks.supported_three.task import TASK_ID as SUPPORTED_THREE,Generator as SupportedThreeGenerator,overrides as supported_three_overrides
from .tasks.cooperative_stack_cpu import (
    ALLOWED_COOPERATIVE_OVERRIDES,
    GENERATOR_ID as COOPERATIVE_STACK_GENERATOR_ID,
    TASK_ID as COOPERATIVE_TASK_ID,
    CooperativeStackCPUGenerator,
    validate_cooperative_overrides,
)
from .tasks.cooperative_stack_native import (
    COOPERATIVE_STACK_NATIVE_GENERATOR_ID,
    COOPERATIVE_STACK_NATIVE_TASK_ID,
    CooperativeStackNativeGenerator,
)
from .tasks.cube_handover import (
    ALLOWED_HANDOVER_OVERRIDES,
    ScheduleGenHandoverGenerator,
    build_cube_handover_task_spec,
    validate_cube_handover_overrides,
)
from .tasks.cube_stack import (
    ALLOWED_CUBE_STACK_OVERRIDES,
    CUBE_STACK_GENERATOR_ID,
    CUBE_STACK_TASK_ID,
    ScriptedIKStackGenerator,
    validate_cube_stack_overrides,
)
from .tasks.multicolor_cube_sort import (
    ALLOWED_MULTICOLOR_SORT_OVERRIDES,
    MULTICOLOR_SORT_GENERATOR_ID,
    MULTICOLOR_SORT_TASK_ID,
    MulticolorCubeSortGenerator,
    validate_multicolor_sort_overrides,
)

BENCHMARK_SCHEMA_VERSION = "so101_generator_benchmark_v2"
PLAN_JOB_MANIFEST_FILENAME = "plan_job_manifest.json"
PLAN_JOB_MANIFEST_SCHEMA_VERSION = "so101_plan_job_manifest_v1"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_GENERATOR_FAMILIES: frozenset[str] = frozenset(
    {
        "schedulegen_milp",
        "scripted_ik_spline",
        "soft_mimic_bilinear",
        "bimanual_tensioned_cloth_ik",
        "isaaclab_mimic",
        "skillgen_curobo",
        "robotwin_mllm",
        "other",
    }
)
_VALID_EVIDENCE_STATUSES: frozenset[str] = frozenset(
    {"historical_measured", "matched_live_measured", "cpu_only_plan", "unqualified_placeholder"}
)
_REQUIRED_PROVENANCE_KEYS: tuple[str, ...] = (
    "stage1_receipt_sha256",
    "stage2_receipt_sha256",
    "eval_receipt_sha256",
    "owner_receipt_sha256",
    "robot_usd_sha256",
    "cohort_id",
    "is_historical_composite",
    "recorded_utc",
)
_REQUIRED_METRIC_KEYS: tuple[str, ...] = (
    "exported_episodes",
    "end_to_end_wall_s",
    "certified_demos_per_min",
    "peak_total_vram_mib",
    "physical_attempts",
    "physical_accepted",
    "rejection_rate",
    "mean_episode_ticks",
    "diffusion_rw_retreat_success",
    "diffusion_rw_retreat_numerator",
    "diffusion_rw_retreat_denominator",
)
_HISTORICAL_ACCEPTANCE_FINGERPRINT = (220, 218, 853.48)

MATCHING_COMPARISON_KEYS: tuple[str, ...] = (
    "task_id",
    "scene_digest",
    "embodiment_digest",
    "seed_list_sha256",
    "acceptance_criteria_id",
    "physics_backend",
    "renderer_variant",
    "resolution_hw",
    "export_contract_version",
    "hardware_gpu",
    "timing_boundary",
    "eval_split",
    "num_cert_envs",
    "num_render_envs",
    "cpu_workers",
)


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_strict_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX64_RE.fullmatch(val)) and len(set(val)) > 1


def compute_benchmark_receipt_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over a benchmark receipt dict excluding ``receipt_sha256``."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_bundle_manifest_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over a plan-job manifest dict excluding ``bundle_manifest_sha256``."""
    body = {k: v for k, v in payload.items() if k != "bundle_manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_task_allowed_override_keys(task_id: str) -> tuple[str, ...]:
    """Return sorted allowed ``scene_overrides`` keys for a registered task ID."""
    table: dict[str, frozenset[str]] = {
        CANONICAL_TASK_ID: ALLOWED_HANDOVER_OVERRIDES,
        CUBE_STACK_TASK_ID: ALLOWED_CUBE_STACK_OVERRIDES,
        BIMANUAL_SORT_TASK_ID: ALLOWED_SORT_OVERRIDES,
        COOPERATIVE_TASK_ID: ALLOWED_COOPERATIVE_OVERRIDES,
        COOPERATIVE_STACK_NATIVE_TASK_ID: ALLOWED_COOPERATIVE_OVERRIDES,
        CLOTH_FOLD_TASK_ID: ALLOWED_CLOTH_OVERRIDES,
        MULTICOLOR_SORT_TASK_ID: ALLOWED_MULTICOLOR_SORT_OVERRIDES,
        BIMANUAL_CLOTH_TASK_ID: ALLOWED_BIMANUAL_CLOTH_OVERRIDES,
        COOP_BIMANUAL_TASK_ID: ALLOWED_COOP_BIMANUAL_OVERRIDES,
        SUPPORTED_THREE: frozenset({"green_spawn_side"}),
        "handled_loaded_box_source_v1": frozenset(),
    }
    if task_id not in table:
        raise KeyError(f"Unknown task_id {task_id!r}; expected one of {sorted(table)}")
    return tuple(sorted(table[task_id]))


def validate_task_scene_overrides(task_id: str, scene_overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate overrides for any registered task BEFORE gating or planning."""
    if task_id == CANONICAL_TASK_ID:
        return validate_cube_handover_overrides(scene_overrides)
    if task_id == CUBE_STACK_TASK_ID:
        return validate_cube_stack_overrides(scene_overrides)
    if task_id == BIMANUAL_SORT_TASK_ID:
        return validate_bimanual_sort_overrides(scene_overrides)
    if task_id in (COOPERATIVE_TASK_ID, COOPERATIVE_STACK_NATIVE_TASK_ID):
        return validate_cooperative_overrides(scene_overrides)
    if task_id == CLOTH_FOLD_TASK_ID:
        return validate_cloth_overrides(scene_overrides)
    if task_id == MULTICOLOR_SORT_TASK_ID:
        return validate_multicolor_sort_overrides(scene_overrides)
    if task_id == BIMANUAL_CLOTH_TASK_ID:
        return validate_bimanual_cloth_overrides(scene_overrides)
    if task_id == SUPPORTED_THREE:
        return supported_three_overrides(scene_overrides)
    if task_id == COOP_BIMANUAL_TASK_ID:
        return validate_cooperative_bimanual_overrides(scene_overrides)
    if scene_overrides:
        raise ValueError(f"Unknown task_id {task_id!r} for scene override validation")
    return {}


class ExternalUnqualifiedGeneratorContract:
    """Fail-closed placeholder contract for future external trajectory generators."""

    def __init__(
        self,
        *,
        generator_id: str,
        generator_family: str,
        citation: str,
        integration_requirements: tuple[str, ...],
        supported_tasks: tuple[str, ...] = (CANONICAL_TASK_ID,),
    ) -> None:
        self.generator_id = generator_id
        self.generator_family = generator_family
        self.citation = citation
        self.integration_requirements = integration_requirements
        self.supported_tasks = supported_tasks
        self.qualification = QualificationRecord(
            status="blocked",
            cpu_verified=False,
            gpu_physics_qualified=False,
            gpu_render_qualified=False,
            sim2real_qualified=False,
            evidence_summary=f"External adapter contract only ({citation}); not implemented or qualified in this checkout.",
            blockers=integration_requirements,
        )

    def plan_episode(
        self,
        task: TaskSpec,
        embodiment: EmbodimentSpec,
        seed: int,
        *,
        category: str = "default",
        scene_overrides: Mapping[str, Any] | None = None,
    ) -> ExpertPlanArtifact:
        del task, embodiment, seed, category, scene_overrides
        raise NotImplementedError(
            f"Generator {self.generator_id!r} ({self.citation}) is a contract placeholder only. "
            f"Prerequisites: {list(self.integration_requirements)}"
        )


def _build_registry() -> dict[str, TrajectoryGenerator]:
    gens: list[TrajectoryGenerator] = [
        ScheduleGenHandoverGenerator(),
        ScriptedIKStackGenerator(),
        CooperativeStackCPUGenerator(),
        CooperativeStackNativeGenerator(),
        BimanualIKSortGenerator(),
        MimicSE3RetargetCPUGenerator(),
        SoftMimicClothFoldGenerator(),
        MulticolorCubeSortGenerator(),
        BimanualTensionedClothFoldGenerator(),
        CooperativeBimanualStackGenerator(),
        SupportedThreeGenerator(),
        ExternalUnqualifiedGeneratorContract(generator_id="handled_box_pinned_source_diagnostic_v1",generator_family="pinned_source_diagnostic",citation="Centered forward source-specific loaded-box expert; docs/HANDLED_BOX_SOURCE.md",integration_requirements=("Use exact local loaded-box source bundle; generic randomization and Stage2 route blocked.",),supported_tasks=("handled_loaded_box_source_v1",)),
        ExternalUnqualifiedGeneratorContract(
            generator_id="isaaclab_mimic_adapter",
            generator_family="isaaclab_mimic",
            citation="Mandlekar et al., MimicGen (CoRL 2023, arXiv:2310.17596); Isaac Lab Mimic v3.1",
            integration_requirements=(
                "Annotated human/scripted subtask source demonstrations in Isaac Lab HDF5 format.",
                "Live Isaac Lab 3.1 + Mimic runtime and OVPhysX/OVRTX parity check on matched scene_digest.",
            ),
        ),
        ExternalUnqualifiedGeneratorContract(
            generator_id="skillgen_curobo_adapter",
            generator_family="skillgen_curobo",
            citation="Garrett et al., SkillMimicGen / SkillGen (CoRL 2024, arXiv:2410.18907)",
            integration_requirements=(
                "Segmented skill demonstrations + cuRobo GPU collision-checked motion planner installation.",
                "Matched hardware/scene certification and Diffusion downstream eval.",
            ),
        ),
        ExternalUnqualifiedGeneratorContract(
            generator_id="robotwin_mllm_adapter",
            generator_family="robotwin_mllm",
            citation="Chen et al., RoboTwin 2.0 (ICML, arXiv:2506.18088)",
            integration_requirements=(
                "External RoboTwin-style scripted/MLLM code-synthesis driver mapped onto SO-101 TaskSpec + EmbodimentSpec.",
                "Strict Stage 1 OVPhysX physical certification before any synthetic demo enters export.",
            ),
        ),
    ]
    return {g.generator_id: g for g in gens}


GENERATOR_REGISTRY: dict[str, TrajectoryGenerator] = _build_registry()


def list_generators() -> list[TrajectoryGenerator]:
    return [GENERATOR_REGISTRY[k] for k in sorted(GENERATOR_REGISTRY)]


def get_generator(generator_id: str) -> TrajectoryGenerator:
    if generator_id not in GENERATOR_REGISTRY:
        raise KeyError(f"Unknown generator_id {generator_id!r}; expected one of {sorted(GENERATOR_REGISTRY)}")
    return GENERATOR_REGISTRY[generator_id]


def _worker_init_single_thread() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _plan_single_episode_worker(
    args: tuple[str, TaskSpec, EmbodimentSpec, int, str, dict[str, Any]],
) -> tuple[int, ExpertPlanArtifact | None, str | None]:
    gen_id, task, embodiment, seed, eff_cat, clean_overrides = args
    gen = get_generator(gen_id)
    try:
        art = gen.plan_episode(task, embodiment, int(seed), category=eff_cat, scene_overrides=clean_overrides)
        return int(seed), art, None
    except NotImplementedError:
        raise
    except Exception as exc:
        return int(seed), None, f"{type(exc).__name__}: {exc}"


def plan_task_episodes(
    task: TaskSpec,
    embodiment: EmbodimentSpec,
    seeds: Sequence[int],
    *,
    generator_id: str | None = None,
    category: str = "default",
    scene_overrides: Mapping[str, Any] | None = None,
    out_dir: Path | None = None,
    cpu_workers: int = 1,
    job_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run bounded CPU planning across ``seeds`` failing closed on gate/horizon failures.

    Uses a bounded ``ProcessPoolExecutor`` when ``cpu_workers > 1`` and ``len(seeds) > 1``.
    Ineligible or over-horizon plans are NEVER saved or counted as successes.
    Writes canonical ``plan_job_manifest.json`` pinning per-case JSON/NPZ/array hashes
    and the full ``so101_factory_job_spec_v1`` when ``out_dir`` is provided and all succeed.
    """
    eff_gen_id = generator_id or task.default_generator_id
    gen = get_generator(eff_gen_id)
    if gen.qualification.status == "blocked":
        raise NotImplementedError(
            f"Generator {eff_gen_id!r} is BLOCKED (contract placeholder only): {list(gen.qualification.blockers)}"
        )
    if task.task_id not in gen.supported_tasks:
        raise ValueError(f"Generator {eff_gen_id!r} does not support task {task.task_id!r}")
    try:
        aff_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        aff_cpus = int(os.cpu_count() or 8)
    max_host_workers = max(8, aff_cpus)
    if type(cpu_workers) is not int or not (1 <= cpu_workers <= max_host_workers):
        raise ValueError(f"cpu_workers must be strict int in [1, {max_host_workers}], got {cpu_workers!r}")
    seed_list: list[int] = []
    for s in seeds:
        if type(s) is not int or s < 0:
            raise ValueError(f"Seeds must be strict non-negative ints, got {s!r}")
        seed_list.append(s)
    if not seed_list:
        raise ValueError("seeds must be non-empty")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Duplicate seeds refused: {seed_list}")

    eff_cat = task.categories[0] if category == "default" else str(category)
    if eff_cat not in task.categories:
        raise ValueError(f"Invalid category {eff_cat!r} for {task.task_id!r}; expected one of {task.categories}")
    clean_overrides = validate_task_scene_overrides(task.task_id, scene_overrides)

    if job_spec is not None:
        eff_job_spec = dict(job_spec)
        if eff_job_spec.get("schema_version") != "so101_factory_job_spec_v1":
            raise ValueError(f"Unexpected job_spec schema_version: {eff_job_spec.get('schema_version')!r}")
        recomp_js = compute_job_spec_digest(eff_job_spec)
        if eff_job_spec.get("job_spec_digest") != recomp_js:
            raise ValueError("Provided job_spec has tampered or mismatched job_spec_digest")
        if eff_job_spec.get("task_id") != task.task_id or eff_job_spec.get("generator_id") != eff_gen_id:
            raise ValueError("Provided job_spec task_id/generator_id does not match plan request")
        if eff_job_spec.get("category") != eff_cat or list(eff_job_spec.get("seeds") or []) != seed_list:
            raise ValueError("Provided job_spec category/seeds do not match plan request")
        if eff_job_spec.get("embodiment_digest") != embodiment.spec_digest():
            raise ValueError("Provided job_spec embodiment_digest does not match embodiment")
    else:
        eff_job_spec = build_factory_job_spec(
            task_id=task.task_id,
            generator_id=eff_gen_id,
            category=eff_cat,
            seeds=seed_list,
            profile_id="cpu_dev_only",
            physics_backend="none",
            renderer_variant="none",
            resolution_hw=CANONICAL_RESOLUTION_HW,
            arm_layout_preset=embodiment.arm_layout_preset,
            home_pose_preset=embodiment.home_pose_preset,
            num_cert_envs=1,
            num_render_envs=1,
            cpu_workers=int(cpu_workers),
            quota_tight=False,
            template_scene_digest=task.scene_spec.spec_digest(),
            embodiment_digest=embodiment.spec_digest(),
            scene_overrides=clean_overrides,
        )

    work_items = [(eff_gen_id, task, embodiment, s, eff_cat, clean_overrides) for s in seed_list]
    eff_workers = min(len(work_items), cpu_workers)
    if eff_workers > 1:
        execution_mode = "process_pool"
        with concurrent.futures.ProcessPoolExecutor(max_workers=eff_workers, initializer=_worker_init_single_thread) as ex:
            raw_results = list(ex.map(_plan_single_episode_worker, work_items))
    else:
        execution_mode = "sequential"
        raw_results = [_plan_single_episode_worker(item) for item in work_items]

    artifacts: list[ExpertPlanArtifact] = []
    rejected_episodes: list[dict[str, Any]] = []
    saved_bundles: list[dict[str, str]] = []
    manifest_cases: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    episodes_meta: list[dict[str, Any]] = []

    for seed, art, err in raw_results:
        if err is not None or art is None:
            failures.append({"seed": seed, "error": err or "missing artifact"})
            continue
        if not art.is_eligible():
            meta = art.metadata_dict()
            reasons: list[str] = []
            if not art.cpu_gates_passed:
                reasons.append("cpu_gates_failed")
            if not art.eligible:
                reasons.append("marked_ineligible")
            if art.num_steps <= 0 or art.num_steps > int(task.max_plan_steps):
                reasons.append(f"horizon_exceeded:{art.num_steps}>{task.max_plan_steps}")
            failures.append({"seed": seed, "error": "plan_ineligible:" + ",".join(reasons), "reasons": reasons})
            rejected_episodes.append(meta)
            continue
        artifacts.append(art)
        ep_meta = art.metadata_dict()
        ep_meta["job_spec_digest"] = str(eff_job_spec["job_spec_digest"])
        if out_dir is not None:
            npz_p, json_p = art.save_bundle(out_dir, job_spec=eff_job_spec)
            saved_meta = json.loads(json_p.read_text(encoding="utf-8"))
            json_sha = sha256_file(json_p)
            npz_sha = str(saved_meta["npz_sha256"])
            jt_sha = str(saved_meta["joint_targets_sha256"])
            ep_meta["npz_file"] = npz_p.name
            ep_meta["npz_sha256"] = npz_sha
            ep_meta["joint_targets_sha256"] = jt_sha
            saved_bundles.append({"npz": str(npz_p), "json": str(json_p)})
            manifest_cases.append(
                {
                    "seed": int(art.seed),
                    "category": str(art.category),
                    "json_file": json_p.name,
                    "json_sha256": json_sha,
                    "npz_file": npz_p.name,
                    "npz_sha256": npz_sha,
                    "joint_targets_sha256": jt_sha,
                    "scene_digest": str(art.scene_digest),
                }
            )
        episodes_meta.append(ep_meta)

    all_ok = len(artifacts) == len(seed_list) and len(failures) == 0
    manifest_path_str: str | None = None
    bundle_manifest_sha: str | None = None
    if out_dir is not None and all_ok and saved_bundles:
        manifest_cases.sort(key=lambda r: r["json_file"])
        manifest_body: dict[str, Any] = {
            "schema_version": PLAN_JOB_MANIFEST_SCHEMA_VERSION,
            "task_id": task.task_id,
            "generator_id": eff_gen_id,
            "category": eff_cat,
            "seeds": seed_list,
            "case_count": len(manifest_cases),
            "template_scene_digest": task.scene_spec.spec_digest(),
            "embodiment_digest": embodiment.spec_digest(),
            "applied_overrides": clean_overrides,
            "job_spec": eff_job_spec,
            "job_spec_digest": str(eff_job_spec["job_spec_digest"]),
            "cases": manifest_cases,
            "physical_certification": False,
            "gpu_touched": False,
        }
        bundle_manifest_sha = compute_bundle_manifest_sha256(manifest_body)
        manifest_body["bundle_manifest_sha256"] = bundle_manifest_sha
        mp = Path(out_dir) / PLAN_JOB_MANIFEST_FILENAME
        with mp.open("x", encoding="utf-8") as fh:
            json.dump(manifest_body, fh, indent=2)
            fh.write("\n")
        manifest_path_str = str(mp)

    return {
        "ok": all_ok,
        "task_id": task.task_id,
        "generator_id": eff_gen_id,
        "generator_family": gen.generator_family,
        "execution_mode": execution_mode,
        "effective_cpu_workers": eff_workers,
        "execution_scope": "cpu_planning_and_inspection_only",
        "stage1_handoff_supported": bool(artifacts) and all(a.stage1_handoff_supported for a in artifacts) and len(failures) == 0,
        "requested_count": len(seed_list),
        "planned_count": len(artifacts),
        "failed_count": len(failures),
        "job_spec": eff_job_spec,
        "job_spec_digest": str(eff_job_spec["job_spec_digest"]),
        "plan_job_manifest_path": manifest_path_str,
        "bundle_manifest_sha256": bundle_manifest_sha,
        "physical_certification": False,
        "gpu_touched": False,
        "episodes": episodes_meta,
        "rejected_episodes": rejected_episodes,
        "saved_bundles": saved_bundles,
        "failures": failures,
    }


@dataclass(frozen=True)
class GeneratorBenchmarkReceipt:
    """Matched trajectory-generator benchmark receipt (schema v2, zero invented numbers)."""

    receipt_id: str
    generator_id: str
    generator_family: str
    task_id: str
    scene_digest: str
    embodiment_digest: str
    seed_list_sha256: str
    acceptance_criteria_id: str
    physics_backend: str
    renderer_variant: str
    resolution_hw: tuple[int, int]
    export_contract_version: str
    hardware_gpu: str
    timing_boundary: str
    eval_split: str
    num_cert_envs: int
    num_render_envs: int
    cpu_workers: int
    evidence_status: str
    provenance: dict[str, Any]
    metrics: dict[str, Any]
    receipt_sha256: str = ""
    citation: str = ""
    notes: str = ""

    def unsigned_dict(self) -> dict[str, Any]:
        return {
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "receipt_id": self.receipt_id,
            "generator_id": self.generator_id,
            "generator_family": self.generator_family,
            "task_id": self.task_id,
            "scene_digest": self.scene_digest,
            "embodiment_digest": self.embodiment_digest,
            "seed_list_sha256": self.seed_list_sha256,
            "acceptance_criteria_id": self.acceptance_criteria_id,
            "physics_backend": self.physics_backend,
            "renderer_variant": self.renderer_variant,
            "resolution_hw": [int(self.resolution_hw[0]), int(self.resolution_hw[1])],
            "export_contract_version": self.export_contract_version,
            "hardware_gpu": self.hardware_gpu,
            "timing_boundary": self.timing_boundary,
            "eval_split": self.eval_split,
            "num_cert_envs": int(self.num_cert_envs),
            "num_render_envs": int(self.num_render_envs),
            "cpu_workers": int(self.cpu_workers),
            "evidence_status": self.evidence_status,
            "provenance": dict(self.provenance),
            "metrics": dict(self.metrics),
            "citation": self.citation,
            "notes": self.notes,
        }

    def to_dict(self) -> dict[str, Any]:
        body = self.unsigned_dict()
        sha = self.receipt_sha256 or compute_benchmark_receipt_sha256(body)
        body["receipt_sha256"] = sha
        return body

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GeneratorBenchmarkReceipt:
        res = data["resolution_hw"]
        if not isinstance(res, list) or len(res) != 2 or any(type(v) is not int for v in res):
            raise ValueError(f"resolution_hw must be 2 strict ints, got {res!r}")
        for ik in ("num_cert_envs", "num_render_envs", "cpu_workers"):
            if type(data.get(ik)) is not int or data[ik] < 1:
                raise ValueError(f"{ik} must be strict int >= 1, got {data.get(ik)!r}")
        if not isinstance(data.get("provenance"), Mapping):
            raise ValueError("provenance must be a JSON object")
        if not isinstance(data.get("metrics"), Mapping):
            raise ValueError("metrics must be a JSON object")
        return cls(
            receipt_id=str(data["receipt_id"]),
            generator_id=str(data["generator_id"]),
            generator_family=str(data["generator_family"]),
            task_id=str(data["task_id"]),
            scene_digest=str(data["scene_digest"]),
            embodiment_digest=str(data["embodiment_digest"]),
            seed_list_sha256=str(data["seed_list_sha256"]),
            acceptance_criteria_id=str(data["acceptance_criteria_id"]),
            physics_backend=str(data["physics_backend"]),
            renderer_variant=str(data["renderer_variant"]),
            resolution_hw=(res[0], res[1]),
            export_contract_version=str(data["export_contract_version"]),
            hardware_gpu=str(data["hardware_gpu"]),
            timing_boundary=str(data["timing_boundary"]),
            eval_split=str(data["eval_split"]),
            num_cert_envs=int(data["num_cert_envs"]),
            num_render_envs=int(data["num_render_envs"]),
            cpu_workers=int(data["cpu_workers"]),
            evidence_status=str(data["evidence_status"]),
            provenance=dict(data["provenance"]),
            metrics=dict(data["metrics"]),
            receipt_sha256=str(data.get("receipt_sha256", "")),
            citation=str(data.get("citation", "")),
            notes=str(data.get("notes", "")),
        )


def historical_schedulegen_receipt() -> GeneratorBenchmarkReceipt:
    """Construct the accuracy-only public projection of the measured historical ``schedulegen_milp_v1`` composite receipt."""
    expert = json.loads((MANIFESTS_DIR / "expert_reference_evidence.json").read_text(encoding="utf-8"))
    diff = json.loads((RESULTS_DIR / "diffusion_clean100_verified.json").read_text(encoding="utf-8"))
    hw = json.loads((CONFIGS_DIR / "factory" / "hardware_profiles.json").read_text(encoding="utf-8"))
    clean100 = json.loads((MANIFESTS_DIR / "clean100_manifest.json").read_text(encoding="utf-8"))
    ref = hw["profiles"]["canonical_n16_32g"]["measured_reference"]
    cert = expert["source_stage1_physical_certification"]
    attempts = int(cert["combined_unique_category_seed_physical_attempts"])
    accepted = int(cert["combined_accepted"])
    d28 = next(row for row in diff["evaluation"]["locked40"] if row["checkpoint_id"] == "diffusion_028000_ema")
    rw_pass = int(d28["rw_retreat"]["passed"])
    rw_total = int(d28["total_episodes"])
    task_spec = build_cube_handover_task_spec()
    emb_spec = canonical_so101_embodiment()
    seeds_sha = hashlib.sha256(
        json.dumps([int(e["seed"]) for e in clean100["episode_provenance"]]).encode("utf-8")
    ).hexdigest()
    rec = GeneratorBenchmarkReceipt(
        receipt_id="historical_schedulegen_composite_accuracy_only_v3",
        generator_id=CANONICAL_GENERATOR_ID,
        generator_family="schedulegen_milp",
        task_id=CANONICAL_TASK_ID,
        scene_digest=task_spec.scene_spec.spec_digest(),
        embodiment_digest=emb_spec.spec_digest(),
        seed_list_sha256=seeds_sha,
        acceptance_criteria_id="strict1050_and_rw1650_zero_guard",
        physics_backend=CANONICAL_PHYSICS_BACKEND,
        renderer_variant=CANONICAL_RENDERER_VARIANT,
        resolution_hw=CANONICAL_RESOLUTION_HW,
        export_contract_version="lerobot_v3.0_absolute_q_target_rad_20hz",
        hardware_gpu="RTX 5090 32 GiB",
        timing_boundary="mixed100_native_performance_withheld",
        eval_split="locked40_reused_simulation",
        num_cert_envs=16,
        num_render_envs=16,
        cpu_workers=8,
        evidence_status="historical_measured",
        provenance={
            "stage1_receipt_sha256": None,
            "stage2_receipt_sha256": None,
            "eval_receipt_sha256": None,
            "owner_receipt_sha256": None,
            "robot_usd_sha256": emb_spec.expected_robot_usd_sha256,
            "cohort_id": "historical_composite_not_matched_benchmark",
            "is_historical_composite": True,
            "historical_source": "mixed100_export_counts_plus_two_factory_cert_plus_clean100_locked40_eval",
            "native_performance_fields_withheld": True,
            "recorded_utc": "2026-12-28T00:00:00Z",
        },
        metrics={
            "exported_episodes": int(ref["exported_episodes"]),
            "physical_attempts": attempts,
            "physical_accepted": accepted,
            "rejection_rate": round(1.0 - float(accepted) / float(attempts), 5),
            "mean_episode_ticks": round(float(ref["exported_frames"]) / float(ref["exported_episodes"]), 2),
            "cpu_planned_count": int(cert["first_factory"]["cpu_planned"]) + int(cert["additional_factory"]["cpu_planned"]),
            "diffusion_rw_retreat_success": round(float(rw_pass) / float(rw_total), 4),
            "diffusion_rw_retreat_numerator": rw_pass,
            "diffusion_rw_retreat_denominator": rw_total,
        },
        citation="Jawale et al., ScheduleGen (arXiv:2610.39429); SO-101-specific implementation",
        notes=(
            "Historical COMPOSITE reference (NOT eligible for matched live ranking): "
            "native performance telemetry withheld; export counts and ticks from mixed100; "
            "acceptance (218/220) across two source factories; Diffusion 28K EMA (28/40) on clean100 / reused locked40. "
            "Published Mimic/SkillGen figures are NOT directly comparable and are excluded from ranking."
        ),
    )
    signed = rec.to_dict()
    return GeneratorBenchmarkReceipt.from_dict(signed)


def _validate_single_benchmark_receipt(raw: Mapping[str, Any], index: int) -> tuple[dict[str, Any] | None, list[str]]:
    errs: list[str] = []
    if not isinstance(raw, Mapping):
        return None, [f"receipt[{index}] must be a JSON object"]
    if raw.get("schema_version") != BENCHMARK_SCHEMA_VERSION:
        errs.append(f"receipt[{index}].schema_version={raw.get('schema_version')!r} != {BENCHMARK_SCHEMA_VERSION!r}")

    for str_key in (
        "receipt_id",
        "generator_id",
        "generator_family",
        "task_id",
        "acceptance_criteria_id",
        "physics_backend",
        "renderer_variant",
        "export_contract_version",
        "hardware_gpu",
        "timing_boundary",
        "eval_split",
        "evidence_status",
    ):
        val = raw.get(str_key)
        if not isinstance(val, str) or not val.strip():
            errs.append(f"receipt[{index}].{str_key} must be a non-empty string")
    if isinstance(raw.get("receipt_id"), str) and len(raw["receipt_id"].strip()) < 4:
        errs.append(f"receipt[{index}].receipt_id must be at least 4 characters")
    if raw.get("generator_family") not in _VALID_GENERATOR_FAMILIES:
        errs.append(f"receipt[{index}].generator_family invalid: {raw.get('generator_family')!r}")
    if raw.get("renderer_variant") not in SUPPORTED_RENDERER_VARIANTS:
        errs.append(f"receipt[{index}].renderer_variant invalid: {raw.get('renderer_variant')!r}")
    if raw.get("evidence_status") not in _VALID_EVIDENCE_STATUSES:
        errs.append(f"receipt[{index}].evidence_status invalid: {raw.get('evidence_status')!r}")

    for hex_key in ("scene_digest", "embodiment_digest", "seed_list_sha256", "receipt_sha256"):
        if not _is_valid_sha256(raw.get(hex_key)):
            errs.append(f"receipt[{index}].{hex_key} must be a valid non-trivial 64-hex SHA-256")

    res = raw.get("resolution_hw")
    if (
        not isinstance(res, list)
        or len(res) != 2
        or any(type(v) is not int or not (32 <= v <= 1024 and v % 2 == 0) for v in res)
    ):
        errs.append(f"receipt[{index}].resolution_hw must be 2 even ints in [32, 1024], got {res!r}")

    for ik in ("num_cert_envs", "num_render_envs", "cpu_workers"):
        if not _is_strict_int(raw.get(ik)) or raw[ik] < 1:
            errs.append(f"receipt[{index}].{ik} must be strict int >= 1, got {raw.get(ik)!r}")

    prov = raw.get("provenance")
    if not isinstance(prov, Mapping):
        errs.append(f"receipt[{index}].provenance must be a JSON object")
        prov = {}
    else:
        for pk in _REQUIRED_PROVENANCE_KEYS:
            if pk not in prov:
                errs.append(f"receipt[{index}].provenance missing required key {pk!r}")
        if type(prov.get("is_historical_composite")) is not bool:
            errs.append(f"receipt[{index}].provenance.is_historical_composite must be strict bool")
        for s_pk in ("cohort_id", "recorded_utc"):
            if not isinstance(prov.get(s_pk), str) or not str(prov[s_pk]).strip():
                errs.append(f"receipt[{index}].provenance.{s_pk} must be non-empty string")

    metrics = raw.get("metrics")
    if not isinstance(metrics, Mapping):
        errs.append(f"receipt[{index}].metrics must be a JSON object")
        metrics = {}
    elif not metrics:
        errs.append(f"receipt[{index}].metrics must not be empty")

    if _is_valid_sha256(raw.get("receipt_sha256")):
        try:
            recomputed = compute_benchmark_receipt_sha256(raw)
        except ValueError as exc:
            errs.append(f"receipt[{index}] contains non-finite JSON value: {exc}")
        else:
            if recomputed != raw["receipt_sha256"]:
                errs.append(f"receipt[{index}].receipt_sha256 mismatch (expected {recomputed}, got {raw['receipt_sha256']})")

    gid = raw.get("generator_id")
    tid = raw.get("task_id")
    if isinstance(tid, str) and tid not in TASK_REGISTRY:
        errs.append(f"receipt[{index}].task_id {tid!r} is not registered")
    if isinstance(gid, str) and gid not in GENERATOR_REGISTRY:
        errs.append(f"receipt[{index}].generator_id {gid!r} is not registered")
    elif isinstance(gid, str) and isinstance(tid, str) and tid in TASK_REGISTRY:
        g_obj = GENERATOR_REGISTRY[gid]
        if raw.get("generator_family") != g_obj.generator_family:
            errs.append(
                f"receipt[{index}].generator_family={raw.get('generator_family')!r} != registered {g_obj.generator_family!r}"
            )
        if tid not in g_obj.supported_tasks:
            errs.append(f"receipt[{index}] generator {gid!r} does not support task {tid!r}")

    status = raw.get("evidence_status")
    if status == "matched_live_measured":
        if isinstance(gid, str) and gid in GENERATOR_REGISTRY and GENERATOR_REGISTRY[gid].qualification.status == "blocked":
            errs.append(f"receipt[{index}] generator {gid!r} is BLOCKED placeholder and cannot claim matched_live_measured")
        pb = raw.get("physics_backend")
        if pb not in PHYSICS_BACKEND_CAPABILITIES or pb == "none":
            errs.append(f"receipt[{index}].physics_backend={pb!r} invalid for matched_live_measured")
        elif isinstance(tid, str) and tid in TASK_REGISTRY:
            req_caps = set(TASK_REGISTRY[tid].scene_spec.required_physics_capabilities)
            missing_caps = sorted(req_caps - PHYSICS_BACKEND_CAPABILITIES[pb])
            if missing_caps:
                errs.append(f"receipt[{index}] physics_backend {pb!r} lacks required caps {missing_caps} for {tid!r}")
        if raw.get("renderer_variant") == "none":
            errs.append(f"receipt[{index}].renderer_variant='none' invalid for matched_live_measured")
        if prov.get("is_historical_composite") is not False:
            errs.append(f"receipt[{index}] historical composite cannot be labeled matched_live_measured")
        if str(raw.get("receipt_id", "")).startswith("historical_"):
            errs.append(f"receipt[{index}].receipt_id indicates historical artifact relabeled as matched_live_measured")

        # Require distinct non-trivial SHA-256 provenance digests for all live receipts.
        live_shas = {}
        for sha_k in (
            "stage1_receipt_sha256",
            "stage2_receipt_sha256",
            "eval_receipt_sha256",
            "owner_receipt_sha256",
            "robot_usd_sha256",
        ):
            sv = prov.get(sha_k)
            if not _is_valid_sha256(sv):
                errs.append(f"receipt[{index}].provenance.{sha_k} must be valid non-trivial 64-hex SHA-256 for matched_live_measured")
            else:
                live_shas[sha_k] = sv
        if len(set(live_shas.values())) != len(live_shas):
            errs.append(f"receipt[{index}].provenance receipt SHAs must be distinct (reused/placeholder SHA detected)")

        # Require ALL metrics present, finite, and internally consistent.
        for mk in _REQUIRED_METRIC_KEYS:
            if mk not in metrics or metrics[mk] is None:
                errs.append(f"receipt[{index}].metrics.{mk} missing/null")
        if all(mk in metrics and metrics[mk] is not None for mk in _REQUIRED_METRIC_KEYS):
            exp_ep = metrics["exported_episodes"]
            wall_s = metrics["end_to_end_wall_s"]
            dpm = metrics["certified_demos_per_min"]
            vram = metrics["peak_total_vram_mib"]
            att = metrics["physical_attempts"]
            acc = metrics["physical_accepted"]
            rej = metrics["rejection_rate"]
            ticks = metrics["mean_episode_ticks"]
            rw_s = metrics["diffusion_rw_retreat_success"]
            rw_n = metrics["diffusion_rw_retreat_numerator"]
            rw_d = metrics["diffusion_rw_retreat_denominator"]
            if not (_is_strict_int(exp_ep) and exp_ep >= 1):
                errs.append(f"receipt[{index}].metrics.exported_episodes must be int >= 1")
            if not (_is_strict_finite(wall_s) and float(wall_s) > 0.0):
                errs.append(f"receipt[{index}].metrics.end_to_end_wall_s must be finite > 0")
            if not (_is_strict_finite(dpm) and float(dpm) > 0.0):
                errs.append(f"receipt[{index}].metrics.certified_demos_per_min must be finite > 0")
            if not (_is_strict_finite(vram) and float(vram) > 0.0):
                errs.append(f"receipt[{index}].metrics.peak_total_vram_mib must be finite > 0")
            if not (_is_strict_finite(ticks) and float(ticks) > 0.0):
                errs.append(f"receipt[{index}].metrics.mean_episode_ticks must be finite > 0")
            if not (_is_strict_int(att) and att >= 1):
                errs.append(f"receipt[{index}].metrics.physical_attempts must be int >= 1")
            if not (_is_strict_int(acc) and acc >= 0):
                errs.append(f"receipt[{index}].metrics.physical_accepted must be int >= 0")
            if _is_strict_int(att) and _is_strict_int(acc) and acc > att:
                errs.append(f"receipt[{index}].metrics physical_accepted ({acc}) > physical_attempts ({att})")
            if _is_strict_int(exp_ep) and _is_strict_int(acc) and exp_ep > acc:
                errs.append(f"receipt[{index}].metrics exported_episodes ({exp_ep}) > physical_accepted ({acc})")
            if not (_is_strict_finite(rej) and 0.0 <= float(rej) <= 1.0):
                errs.append(f"receipt[{index}].metrics.rejection_rate must be finite in [0, 1]")
            elif _is_strict_int(att) and att >= 1 and _is_strict_int(acc):
                exp_rej = 1.0 - float(acc) / float(att)
                if abs(float(rej) - exp_rej) > 1e-3:
                    errs.append(f"receipt[{index}].metrics.rejection_rate={rej} != 1 - {acc}/{att} ({exp_rej:.5f})")
            if _is_strict_finite(wall_s) and float(wall_s) > 0 and _is_strict_int(exp_ep) and _is_strict_finite(dpm):
                exp_dpm = 60.0 * float(exp_ep) / float(wall_s)
                if abs(float(dpm) - exp_dpm) > max(0.01, 0.01 * exp_dpm):
                    errs.append(f"receipt[{index}].metrics.certified_demos_per_min={dpm} != 60*{exp_ep}/{wall_s} ({exp_dpm:.3f})")
            if not (_is_strict_int(rw_d) and rw_d >= 1 and _is_strict_int(rw_n) and 0 <= rw_n <= rw_d):
                errs.append(f"receipt[{index}].metrics invalid diffusion numerator/denominator ({rw_n}/{rw_d})")
            if not (_is_strict_finite(rw_s) and 0.0 <= float(rw_s) <= 1.0):
                errs.append(f"receipt[{index}].metrics.diffusion_rw_retreat_success must be finite in [0, 1]")
            elif _is_strict_int(rw_d) and rw_d >= 1 and _is_strict_int(rw_n):
                exp_rw = float(rw_n) / float(rw_d)
                if abs(float(rw_s) - exp_rw) > 1e-4:
                    errs.append(f"receipt[{index}].metrics.diffusion_rw_retreat_success={rw_s} != {rw_n}/{rw_d} ({exp_rw:.4f})")

            # Anti-relabeling check against historical composite metrics fingerprint.
            fp = (int(att), int(acc), round(float(ticks), 2))
            # Conservative superset of old composite timing fingerprint: never allow re-labeling its acceptance signature or historical mixed100 timing boundary.
            if fp == _HISTORICAL_ACCEPTANCE_FINGERPRINT or "mixed100" in str(raw.get("timing_boundary", "")):
                errs.append(f"receipt[{index}] matches historical composite fingerprint and cannot be relabeled as matched_live_measured")

    return (dict(raw), errs)


_REQUIRED_EVIDENCE_FILE_KEYS: tuple[str, ...] = (
    "owner_receipt_path",
    "stage1_receipt_path",
    "stage2_receipt_path",
    "eval_receipt_path",
    "robot_usd_path",
)


def _verify_live_benchmark_evidence_files(
    raw: Mapping[str, Any],
    index: int,
    *,
    base_dir: Path | None,
) -> list[str]:
    """Rehash and verify all on-disk owner-produced evidence files for one live receipt."""
    errs: list[str] = []
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), Mapping) else {}
    metrics = raw.get("metrics") if isinstance(raw.get("metrics"), Mapping) else {}
    ev_files = prov.get("evidence_files")
    if not isinstance(ev_files, Mapping):
        return [f"receipt[{index}].provenance.evidence_files must be a JSON object"]

    resolved: dict[str, Path] = {}
    sha_pair_map = (
        ("owner_receipt_path", "owner_receipt_sha256"),
        ("stage1_receipt_path", "stage1_receipt_sha256"),
        ("stage2_receipt_path", "stage2_receipt_sha256"),
        ("eval_receipt_path", "eval_receipt_sha256"),
        ("robot_usd_path", "robot_usd_sha256"),
    )
    for p_key, s_key in sha_pair_map:
        raw_p = ev_files.get(p_key)
        if not isinstance(raw_p, str) or not raw_p.strip():
            errs.append(f"receipt[{index}].provenance.evidence_files.{p_key} missing or empty")
            continue
        p = Path(raw_p)
        fp = (p if p.is_absolute() or base_dir is None else (base_dir / p)).resolve()
        if not fp.is_file() or fp.stat().st_size <= 0:
            errs.append(f"receipt[{index}].provenance.evidence_files.{p_key} not found or empty: {fp}")
            continue
        actual_sha = sha256_file(fp)
        expected_sha = prov.get(s_key)
        if actual_sha != expected_sha:
            errs.append(
                f"receipt[{index}] on-disk SHA mismatch for {p_key}: actual {actual_sha} != provenance.{s_key} {expected_sha}"
            )
            continue
        resolved[p_key] = fp

    if errs:
        return errs

    # 1. Verify owner_receipt.json (both stage1 & stage2 passed under owner supervision).
    try:
        owner_doc = _load_json_strict(resolved["owner_receipt_path"])
        if not isinstance(owner_doc, Mapping) or owner_doc.get("schema_version") != "two_stage_factory_owner_v1":
            errs.append(f"receipt[{index}] owner_receipt schema_version must be 'two_stage_factory_owner_v1'")
        elif owner_doc.get("status") != "pass":
            errs.append(f"receipt[{index}] owner_receipt status={owner_doc.get('status')!r} != 'pass'")
        if isinstance(owner_doc, Mapping):
            if owner_doc.get("robot_usd_sha256") != prov.get("robot_usd_sha256"):
                errs.append(f"receipt[{index}] owner_receipt robot_usd_sha256 mismatch")
            stages = owner_doc.get("stages") if isinstance(owner_doc.get("stages"), Mapping) else {}
            for st_name in ("stage1", "stage2"):
                st = stages.get(st_name)
                if not isinstance(st, Mapping):
                    errs.append(f"receipt[{index}] owner_receipt missing stages.{st_name}")
                    continue
                if st.get("status") != "pass" or not _is_strict_int(st.get("exit_code")) or st["exit_code"] != 0:
                    errs.append(f"receipt[{index}] owner_receipt stages.{st_name} did not exit cleanly with status='pass'")
                if st.get("pgid_reaped") is not True or st.get("cleanup_completed") is not True:
                    errs.append(f"receipt[{index}] owner_receipt stages.{st_name} missing pgid_reaped/cleanup_completed=True")
                if not (_is_strict_finite(st.get("wall_s")) and float(st["wall_s"]) > 0.0):
                    errs.append(f"receipt[{index}] owner_receipt stages.{st_name}.wall_s invalid")
            arts = owner_doc.get("artifacts") if isinstance(owner_doc.get("artifacts"), Mapping) else {}
            if arts.get("stage1_receipt_sha256") != prov.get("stage1_receipt_sha256"):
                errs.append(f"receipt[{index}] owner_receipt artifacts.stage1_receipt_sha256 mismatch")
            if arts.get("stage2_receipt_sha256") != prov.get("stage2_receipt_sha256"):
                errs.append(f"receipt[{index}] owner_receipt artifacts.stage2_receipt_sha256 mismatch")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"receipt[{index}] owner_receipt verification failed: {exc}")

    # 2. Verify Stage 1 receipt + canonical USD bytes + owner provenance end-to-end.
    try:
        s1_gate = validate_stage1_cert_gate(
            resolved["stage1_receipt_path"],
            expected_task_id=str(raw["task_id"]),
            expected_scene_digest=str(raw["scene_digest"]),
            expected_embodiment_digest=str(raw["embodiment_digest"]),
            robot_usd_path=resolved["robot_usd_path"],
            owner_receipt_path=resolved["owner_receipt_path"],
            require_robot_usd_sha=True,
            require_owner_provenance=True,
        )
        if s1_gate.get("physical_certification_proven") is not True:
            errs.append(f"receipt[{index}] Stage 1 receipt failed physical_certification_proven=True")
        if s1_gate.get("ledger_total_attempts") != metrics.get("physical_attempts"):
            errs.append(
                f"receipt[{index}] physical_attempts {metrics.get('physical_attempts')} != "
                f"Stage 1 ledger attempts {s1_gate.get('ledger_total_attempts')}"
            )
        if s1_gate.get("certified_count") != metrics.get("physical_accepted"):
            errs.append(
                f"receipt[{index}] physical_accepted {metrics.get('physical_accepted')} != "
                f"Stage 1 accepted {s1_gate.get('certified_count')}"
            )
    except Exception as exc:  # noqa: BLE001
        errs.append(f"receipt[{index}] stage1_receipt verification failed: {exc}")

    # 3. Verify Stage 2 dataset_manifest.json.
    try:
        s2_doc = _load_json_strict(resolved["stage2_receipt_path"])
        if not isinstance(s2_doc, Mapping) or s2_doc.get("schema_version") != "hybrid_two_stage_dataset_manifest_v1":
            errs.append(f"receipt[{index}] stage2_receipt schema_version must be 'hybrid_two_stage_dataset_manifest_v1'")
        elif s2_doc.get("total_episodes") != metrics.get("exported_episodes"):
            errs.append(
                f"receipt[{index}] exported_episodes {metrics.get('exported_episodes')} != "
                f"stage2 total_episodes {s2_doc.get('total_episodes')}"
            )
        qc = s2_doc.get("quality_checks") if isinstance(s2_doc, Mapping) and isinstance(s2_doc.get("quality_checks"), Mapping) else {}
        if qc.get("ffprobe_verified") is not True or not _is_strict_int(qc.get("ffprobe_mismatches")) or qc["ffprobe_mismatches"] != 0:
            errs.append(f"receipt[{index}] stage2_receipt lacks ffprobe_verified=True and ffprobe_mismatches=0")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"receipt[{index}] stage2_receipt verification failed: {exc}")

    # 4. Verify eval_receipt.json.
    try:
        ev_doc = _load_json_strict(resolved["eval_receipt_path"])
        if not isinstance(ev_doc, Mapping):
            errs.append(f"receipt[{index}] eval_receipt must be a JSON object")
        else:
            for fk in ("status", "mode", "environment_domain"):
                fv = str(ev_doc.get(fk, "")).lower()
                if any(tok in fv for tok in ("mock", "cpu_only", "placeholder", "synthetic")):
                    errs.append(f"receipt[{index}] eval_receipt {fk}={ev_doc.get(fk)!r} is not live physical eval evidence")
            ev_split = ev_doc.get("eval_split", ev_doc.get("split"))
            if ev_split != raw.get("eval_split"):
                errs.append(f"receipt[{index}] eval_receipt split {ev_split!r} != receipt eval_split {raw.get('eval_split')!r}")
            rw_blk = ev_doc.get("rw_retreat") if isinstance(ev_doc.get("rw_retreat"), Mapping) else ev_doc
            rw_num = rw_blk.get("passed", ev_doc.get("diffusion_rw_retreat_numerator"))
            rw_den = ev_doc.get("total_episodes", ev_doc.get("diffusion_rw_retreat_denominator"))
            if rw_num != metrics.get("diffusion_rw_retreat_numerator") or rw_den != metrics.get("diffusion_rw_retreat_denominator"):
                errs.append(
                    f"receipt[{index}] eval_receipt rw_retreat ({rw_num}/{rw_den}) != "
                    f"receipt metrics ({metrics.get('diffusion_rw_retreat_numerator')}/{metrics.get('diffusion_rw_retreat_denominator')})"
                )
    except Exception as exc:  # noqa: BLE001
        errs.append(f"receipt[{index}] eval_receipt verification failed: {exc}")

    return errs


def compare_generator_receipts(
    receipts: Sequence[GeneratorBenchmarkReceipt | Mapping[str, Any]],
    *,
    evidence_base_dir: Path | None = None,
    receipt_base_dirs: Sequence[Path | None] | None = None,
) -> dict[str, Any]:
    """Compare trajectory-generator receipts strictly fail-closed on ANY mismatch or forgery.

    Official ranking requires rehashed on-disk owner-produced evidence files bound to
    canonical robot USD bytes. Schema-valid self-signed ``matched_live_measured`` receipts
    without on-disk evidence return ``comparable=True, ranking_allowed=False,
    comparison_status="SCHEMA_MATCH_ONLY_UNVERIFIED_EVIDENCE"``.
    """
    raw_list: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    for idx, item in enumerate(receipts):
        if isinstance(item, GeneratorBenchmarkReceipt):
            raw = item.to_dict()
        elif isinstance(item, Mapping):
            raw = dict(item)
        else:
            validation_errors.append(f"receipt[{idx}] must be GeneratorBenchmarkReceipt or Mapping")
            continue
        parsed, errs = _validate_single_benchmark_receipt(raw, idx)
        if parsed is not None:
            raw_list.append(parsed)
        validation_errors.extend(errs)

    if len(receipts) < 2:
        return {
            "comparable": False,
            "ranking_allowed": False,
            "official_ranking_allowed": False,
            "evidence_provenance_verified": False,
            "comparison_status": "INSUFFICIENT_RECEIPTS",
            "reason": "At least two receipts are required for comparison.",
            "validation_errors": validation_errors,
            "mismatched_fields": [],
            "receipts": raw_list,
        }

    # Check duplicates across ALL receipts (NEVER overwrite dicts keyed by generator_id!).
    seen_gids: set[str] = set()
    seen_rids: set[str] = set()
    seen_rshas: set[str] = set()
    seen_all_prov_shas: dict[str, str] = {}
    _prov_sha_keys = ("stage1_receipt_sha256", "stage2_receipt_sha256", "owner_receipt_sha256", "eval_receipt_sha256")
    for idx, r in enumerate(raw_list):
        gid = str(r.get("generator_id", ""))
        rid = str(r.get("receipt_id", ""))
        rsha = str(r.get("receipt_sha256", ""))
        if gid in seen_gids:
            validation_errors.append(f"Duplicate generator_id {gid!r} at receipt[{idx}] (self-comparison/overwrite refused)")
        seen_gids.add(gid)
        if rid in seen_rids:
            validation_errors.append(f"Duplicate receipt_id {rid!r} at receipt[{idx}]")
        seen_rids.add(rid)
        if rsha and rsha in seen_rshas:
            validation_errors.append(f"Duplicate receipt_sha256 {rsha!r} at receipt[{idx}]")
        seen_rshas.add(rsha)
        prov = r.get("provenance") if isinstance(r.get("provenance"), Mapping) else {}
        if r.get("evidence_status") == "matched_live_measured":
            for sk in _prov_sha_keys:
                sv = prov.get(sk)
                if _is_valid_sha256(sv):
                    prev_owner = seen_all_prov_shas.get(sv)
                    if prev_owner is not None:
                        validation_errors.append(
                            f"Cross-field cloned provenance SHA {sk} at receipt[{idx}] (already used by {prev_owner})"
                        )
                    seen_all_prov_shas[sv] = f"{gid}:{sk}"

    if validation_errors:
        return {
            "comparable": False,
            "ranking_allowed": False,
            "official_ranking_allowed": False,
            "evidence_provenance_verified": False,
            "comparison_status": "VALIDATION_FAILED",
            "reason": f"Receipt validation failed ({len(validation_errors)} error(s)); refusing comparison or ranking.",
            "validation_errors": validation_errors,
            "mismatched_fields": [],
            "receipts": raw_list,
        }

    ref = raw_list[0]
    mismatched: list[dict[str, Any]] = []
    for key in MATCHING_COMPARISON_KEYS:
        vals = [r.get(key) for r in raw_list]
        if any(v != ref.get(key) for v in vals):
            mismatched.append({"field": key, "values": {str(r["generator_id"]): r.get(key) for r in raw_list}})

    cohort_ids = [r["provenance"]["cohort_id"] for r in raw_list]
    if any(cid != cohort_ids[0] for cid in cohort_ids):
        mismatched.append(
            {"field": "provenance.cohort_id", "values": {str(r["generator_id"]): r["provenance"]["cohort_id"] for r in raw_list}}
        )

    statuses = {str(r["generator_id"]): str(r["evidence_status"]) for r in raw_list}
    non_live = [gid for gid, st in statuses.items() if st != "matched_live_measured"]
    if mismatched:
        return {
            "comparable": False,
            "ranking_allowed": False,
            "official_ranking_allowed": False,
            "evidence_provenance_verified": False,
            "comparison_status": "UNMATCHED_CONDITIONS",
            "reason": "Unmatched experimental conditions detected; refusing cross-generator speed or quality ranking.",
            "validation_errors": [],
            "mismatched_fields": mismatched,
            "evidence_statuses": statuses,
            "receipts": raw_list,
        }
    if non_live:
        return {
            "comparable": True,
            "ranking_allowed": False,
            "official_ranking_allowed": False,
            "evidence_provenance_verified": False,
            "comparison_status": "NON_LIVE_RECEIPTS",
            "reason": (
                f"Receipts share matching conditions, but {non_live} are not 'matched_live_measured'; "
                "live matched qualification required before ranking."
            ),
            "validation_errors": [],
            "mismatched_fields": [],
            "evidence_statuses": statuses,
            "receipts": raw_list,
        }

    # Self-signed matched_live_measured receipts without on-disk evidence_files cannot receive official ranking.
    missing_ev_files = [
        str(r["generator_id"])
        for r in raw_list
        if not isinstance(r["provenance"].get("evidence_files"), Mapping) or not r["provenance"].get("evidence_files")
    ]
    if missing_ev_files:
        return {
            "comparable": True,
            "ranking_allowed": False,
            "official_ranking_allowed": False,
            "evidence_provenance_verified": False,
            "comparison_status": "SCHEMA_MATCH_ONLY_UNVERIFIED_EVIDENCE",
            "reason": (
                f"Schema-match-only / no official ranking: {missing_ev_files} lack on-disk owner-produced "
                "provenance.evidence_files for rehashing and verification."
            ),
            "validation_errors": [],
            "mismatched_fields": [],
            "evidence_statuses": statuses,
            "receipts": raw_list,
        }

    prov_errors: list[str] = []
    for idx, r in enumerate(raw_list):
        base = (
            receipt_base_dirs[idx]
            if (receipt_base_dirs is not None and idx < len(receipt_base_dirs) and receipt_base_dirs[idx] is not None)
            else evidence_base_dir
        )
        prov_errors.extend(_verify_live_benchmark_evidence_files(r, idx, base_dir=base))
    if prov_errors:
        return {
            "comparable": False,
            "ranking_allowed": False,
            "official_ranking_allowed": False,
            "evidence_provenance_verified": False,
            "comparison_status": "PROVENANCE_VERIFICATION_FAILED",
            "reason": (
                f"On-disk evidence provenance verification failed ({len(prov_errors)} error(s)); "
                "refusing official ranking."
            ),
            "validation_errors": prov_errors,
            "mismatched_fields": [],
            "evidence_statuses": statuses,
            "receipts": raw_list,
        }

    return {
        "comparable": True,
        "ranking_allowed": True,
        "official_ranking_allowed": True,
        "evidence_provenance_verified": True,
        "comparison_status": "OFFICIAL_RANKING_ALLOWED",
        "reason": (
            "All receipts are unique, schema-valid, SHA-verified matched_live_measured runs with rehashed "
            "on-disk owner-produced provenance across identical experimental conditions."
        ),
        "validation_errors": [],
        "mismatched_fields": [],
        "evidence_statuses": statuses,
        "receipts": raw_list,
    }


__all__ = [
    "ALLOWED_BIMANUAL_CLOTH_OVERRIDES",
    "ALLOWED_COOP_BIMANUAL_OVERRIDES",
    "ALLOWED_MULTICOLOR_SORT_OVERRIDES",
    "BENCHMARK_SCHEMA_VERSION",
    "BIMANUAL_CLOTH_GENERATOR_ID",
    "BIMANUAL_SORT_GENERATOR_ID",
    "CLOTH_FOLD_GENERATOR_ID",
    "COOPERATIVE_STACK_GENERATOR_ID",
    "COOPERATIVE_STACK_NATIVE_GENERATOR_ID",
    "COOP_BIMANUAL_GENERATOR_ID",
    "CUBE_STACK_GENERATOR_ID",
    "GENERATOR_REGISTRY",
    "MATCHING_COMPARISON_KEYS",
    "MIMIC_RETARGET_GENERATOR_ID",
    "MULTICOLOR_SORT_GENERATOR_ID",
    "BimanualTensionedClothFoldGenerator",
    "CooperativeBimanualStackGenerator",
    "CooperativeStackCPUGenerator",
    "CooperativeStackNativeGenerator",
    "ExternalUnqualifiedGeneratorContract",
    "GeneratorBenchmarkReceipt",
    "MulticolorCubeSortGenerator",
    "compare_generator_receipts",
    "compute_benchmark_receipt_sha256",
    "get_generator",
    "get_task_allowed_override_keys",
    "historical_schedulegen_receipt",
    "list_generators",
    "plan_task_episodes",
    "validate_task_scene_overrides",
]
