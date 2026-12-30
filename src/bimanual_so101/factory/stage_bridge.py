"""Stage 0 -> Stage 1 tested bridge for CPU ExpertPlanArtifact bundles.

Strictly validates exported ``so101_expert_plan_artifact_v2`` JSON+NPZ bundles
from ``scripts/so101_factory.py plan`` before handing ``planned_cases`` to
``scripts/run_two_stage_factory.py`` (or live Stage 1 workers).

Refuses ``cloth_half_fold_v0`` (rigid Stage 1 only), tampered NPZ bytes,
tampered ``scene_digest``, ineligible/over-horizon plans, out-of-bounds actions,
step-delta violations, mixed tasks/embodiments, and reserved/protected seeds.
Never launches simulation or claims physical certification.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_so101.core.task_contract import M16_CONTROL_HZ
from bimanual_so101.data.clean100_manifest import sha256_file
from bimanual_so101.schedulegen.contracts import CAMERA_CUBE_MIN_CLEARANCE_M
from bimanual_so101.schedulegen.kinematics import use_arm_layout

from .contracts import (
    EmbodimentSpec,
    canonical_so101_embodiment,
    check_seed_pool_conflicts,
    compute_effective_scene_digest,
    compute_factory_scene_identity,
    compute_job_spec_digest,
    normalize_custom_camera_poses,
)
from .profiles import load_hardware_profiles
from .generators import (
    PLAN_JOB_MANIFEST_FILENAME,
    PLAN_JOB_MANIFEST_SCHEMA_VERSION,
    compute_bundle_manifest_sha256,
)
from .tasks.cube_stack import (
    FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M,
    audit_pickup_approach_fixed_finger,
)

STAGE1_BRIDGEABLE_TASKS: tuple[str, ...] = (
    "cube_handover_v1",
    "cube_stack_v1",
    "cooperative_stack_native_v0",
    "bimanual_cube_sort_v1",
    "multicolor_cube_sort_v1",
    "cooperative_stack_bimanual_v1",
    "cooperative_stack_bimanual_supported_v0",
)
_ARM_IDX_10 = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
_JAW_IDX_2 = (5, 11)


def _load_json_strict(path: Path) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {path.name}")
            obj[k] = v
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dups)


def _yaw_deg_to_xyzw(yaw_deg: float) -> list[float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def _derive_objects_init_xyzw(task_id: str, scene_params: Mapping[str, Any]) -> dict[str, list[float]]:
    raw_map = scene_params.get("objects_init_xyzw")
    if isinstance(raw_map, Mapping) and raw_map:
        out: dict[str, list[float]] = {}
        for k, v in raw_map.items():
            if not isinstance(v, (list, tuple)) or len(v) != 7:
                raise ValueError(f"scene_params.objects_init_xyzw[{k!r}] must have 7 floats [xyz, xyzw]")
            vals = [float(x) for x in v]
            if any(not math.isfinite(x) for x in vals):
                raise ValueError(f"scene_params.objects_init_xyzw[{k!r}] contains non-finite values")
            q_norm = math.sqrt(sum(x * x for x in vals[3:7]))
            if abs(q_norm - 1.0) > 1e-2:
                raise ValueError(
                    f"scene_params.objects_init_xyzw[{k!r}] has non-unit quaternion norm {q_norm:.6f}"
                )
            out[str(k)] = vals
        return out
    if task_id == "cube_stack_v1":
        cube_xy = scene_params.get("cube_xy_usd")
        base_xy = scene_params.get("base_block_xy_usd")
        if not (isinstance(cube_xy, (list, tuple)) and len(cube_xy) == 2 and isinstance(base_xy, (list, tuple)) and len(base_xy) == 2):
            raise ValueError("cube_stack_v1 bundle missing cube_xy_usd/base_block_xy_usd")
        yaw = float(scene_params.get("cube_yaw_deg", 0.0))
        return {
            "RedCube": [float(cube_xy[0]), float(cube_xy[1]), 0.020, *_yaw_deg_to_xyzw(yaw)],
            "BlueBaseBlock": [float(base_xy[0]), float(base_xy[1]), 0.020, 0.0, 0.0, 0.0, 1.0],
        }
    if task_id == "bimanual_cube_sort_v1":
        lc = scene_params.get("left_cube_xy_usd")
        rc = scene_params.get("right_cube_xy_usd")
        if not (isinstance(lc, (list, tuple)) and len(lc) == 2 and isinstance(rc, (list, tuple)) and len(rc) == 2):
            raise ValueError("bimanual_cube_sort_v1 bundle missing left_cube_xy_usd/right_cube_xy_usd")
        ly = float(scene_params.get("left_cube_yaw_deg", 0.0))
        ry = float(scene_params.get("right_cube_yaw_deg", 0.0))
        return {
            "RedCubeLeft": [float(lc[0]), float(lc[1]), 0.020, *_yaw_deg_to_xyzw(ly)],
            "BlueCubeRight": [float(rc[0]), float(rc[1]), 0.020, *_yaw_deg_to_xyzw(ry)],
        }
    return {}


def load_and_verify_plan_bundles(
    bundle_dir: str | Path,
    *,
    expected_task_id: str | None = None,
    expected_embodiment: EmbodimentSpec | None = None,
    expected_bundle_manifest_sha256: str | None = None,
    expected_job_spec_digest: str | None = None,
    expected_profile_id: str | None = None,
    expected_num_cert_envs: int | None = None,
    expected_num_render_envs: int | None = None,
    expected_renderer_variant: str | None = None,
    expected_resolution_hw: tuple[int, int] | None = None,
    expected_overview_camera_preset: str | None = None,
    expected_custom_camera_poses: Mapping[str, Mapping[str, Any]] | None = None,
    expected_environment_profile: str | None = None,
    seed_purpose: str = "fresh_generation",
    allow_seed_pools: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load and cryptographically verify CPU plan bundles + canonical JobSpec manifest (fail-closed)."""
    bdir = Path(bundle_dir).expanduser().resolve()
    if not bdir.is_dir():
        raise FileNotFoundError(f"Plan bundle directory not found: {bdir}")

    manifest_path = bdir / PLAN_JOB_MANIFEST_FILENAME
    if not manifest_path.is_file() or manifest_path.stat().st_size <= 0:
        raise ValueError(f"Plan bundle directory missing required canonical manifest: {PLAN_JOB_MANIFEST_FILENAME}")
    manifest_doc = _load_json_strict(manifest_path)
    if not isinstance(manifest_doc, Mapping):
        raise ValueError(f"{PLAN_JOB_MANIFEST_FILENAME} must be a JSON object")
    if manifest_doc.get("schema_version") != PLAN_JOB_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"{PLAN_JOB_MANIFEST_FILENAME}: unexpected schema_version {manifest_doc.get('schema_version')!r}"
        )
    recomp_manifest_sha = compute_bundle_manifest_sha256(manifest_doc)
    recorded_manifest_sha = manifest_doc.get("bundle_manifest_sha256")
    if not isinstance(recorded_manifest_sha, str) or recorded_manifest_sha != recomp_manifest_sha:
        raise ValueError(
            f"{PLAN_JOB_MANIFEST_FILENAME}: tampered bundle_manifest_sha256 "
            f"(recorded={recorded_manifest_sha!r}, recomputed={recomp_manifest_sha})"
        )
    if expected_bundle_manifest_sha256 is not None and recomp_manifest_sha != str(expected_bundle_manifest_sha256):
        raise ValueError(
            f"Pinned bundle_manifest_sha256 mismatch: expected {expected_bundle_manifest_sha256}, "
            f"got {recomp_manifest_sha}"
        )

    job_spec = manifest_doc.get("job_spec")
    if not isinstance(job_spec, Mapping) or job_spec.get("schema_version") != "so101_factory_job_spec_v1":
        raise ValueError(f"{PLAN_JOB_MANIFEST_FILENAME}: missing or invalid so101_factory_job_spec_v1 'job_spec'")
    recomp_js_digest = compute_job_spec_digest(job_spec)
    if job_spec.get("job_spec_digest") != recomp_js_digest or manifest_doc.get("job_spec_digest") != recomp_js_digest:
        raise ValueError(f"{PLAN_JOB_MANIFEST_FILENAME}: tampered or mismatched job_spec_digest")

    if expected_job_spec_digest is not None and recomp_js_digest != str(expected_job_spec_digest):
        raise ValueError(f"job_spec_digest mismatch: expected {expected_job_spec_digest}, got {recomp_js_digest}")
    if expected_profile_id is not None and str(job_spec.get("profile_id")) != str(expected_profile_id):
        raise ValueError(
            f"JobSpec profile_id mismatch: bundle={job_spec.get('profile_id')!r} != requested {expected_profile_id!r}"
        )
    if expected_num_cert_envs is not None and int(job_spec.get("num_cert_envs", -1)) != int(expected_num_cert_envs):
        raise ValueError(
            f"JobSpec num_cert_envs mismatch: bundle={job_spec.get('num_cert_envs')!r} != requested {expected_num_cert_envs}"
        )
    if expected_num_render_envs is not None and int(job_spec.get("num_render_envs", -1)) != int(expected_num_render_envs):
        raise ValueError(
            f"JobSpec num_render_envs mismatch: bundle={job_spec.get('num_render_envs')!r} != requested {expected_num_render_envs}"
        )
    if expected_renderer_variant is not None and str(job_spec.get("renderer_variant")) != str(expected_renderer_variant):
        raise ValueError(
            f"JobSpec renderer_variant mismatch: bundle={job_spec.get('renderer_variant')!r} != requested {expected_renderer_variant!r}"
        )
    if expected_resolution_hw is not None:
        exp_res = [int(expected_resolution_hw[0]), int(expected_resolution_hw[1])]
        if list(job_spec.get("resolution_hw") or []) != exp_res:
            raise ValueError(
                f"JobSpec resolution_hw mismatch: bundle={job_spec.get('resolution_hw')!r} != requested {exp_res}"
            )
    if expected_overview_camera_preset is not None and job_spec.get("overview_camera_preset") != expected_overview_camera_preset:
        raise ValueError(
            f"JobSpec overview_camera_preset mismatch: bundle={job_spec.get('overview_camera_preset')!r} != requested {expected_overview_camera_preset!r}"
        )
    if expected_environment_profile is not None and str(job_spec.get("environment_profile")) != str(expected_environment_profile):
        raise ValueError(
            f"JobSpec environment_profile mismatch: bundle={job_spec.get('environment_profile')!r} != requested {expected_environment_profile!r}"
        )
    norm_js_cams = normalize_custom_camera_poses(job_spec.get("custom_camera_poses"))
    if (job_spec.get("custom_camera_poses") or {}) != norm_js_cams:
        raise ValueError(
            f"{PLAN_JOB_MANIFEST_FILENAME}: non-canonical job_spec.custom_camera_poses "
            f"(got={job_spec.get('custom_camera_poses')!r}, expected={norm_js_cams!r})"
        )
    if expected_custom_camera_poses is not None:
        exp_norm_cams = normalize_custom_camera_poses(expected_custom_camera_poses)
        if exp_norm_cams != norm_js_cams:
            raise ValueError(
                f"JobSpec custom_camera_poses mismatch: bundle={norm_js_cams!r} != requested {exp_norm_cams!r}"
            )
    recomp_eff_scene = compute_factory_scene_identity(
        task_id=str(job_spec.get("task_id", "")),
        template_scene_digest=str(job_spec.get("template_scene_digest", "")),
        embodiment_digest=str(job_spec.get("embodiment_digest", "")),
        environment_profile=str(job_spec.get("environment_profile", "")),
        arm_layout_preset=str(job_spec.get("arm_layout_preset", "")),
        home_pose_preset=str(job_spec.get("home_pose_preset", "")),
        applied_overrides=dict(job_spec.get("scene_overrides") or {}),
        renderer_variant=str(job_spec.get("renderer_variant", "none")),
        resolution_hw=job_spec.get("resolution_hw"),
        overview_camera_preset=job_spec.get("overview_camera_preset"),
        custom_camera_poses=norm_js_cams,
    )
    if str(job_spec.get("effective_scene_digest", "")) != recomp_eff_scene:
        raise ValueError(
            f"{PLAN_JOB_MANIFEST_FILENAME}: tampered or mismatched job_spec.effective_scene_digest "
            f"(recorded={job_spec.get('effective_scene_digest')!r}, recomputed={recomp_eff_scene})"
        )
    js_profile_id = str(job_spec.get("profile_id", ""))
    profiles_map = load_hardware_profiles()
    if js_profile_id in profiles_map:
        js_prof = profiles_map[js_profile_id]
        if js_prof.max_custom_envs is not None:
            max_e = int(js_prof.max_custom_envs)
            if not (1 <= int(job_spec.get("num_cert_envs", -1)) <= max_e) or not (1 <= int(job_spec.get("num_render_envs", -1)) <= max_e):
                raise ValueError(
                    f"{PLAN_JOB_MANIFEST_FILENAME}: {js_profile_id} env counts must be in [1, {max_e}]"
                )
        else:
            if int(job_spec.get("num_cert_envs", -1)) != int(js_prof.num_cert_envs):
                raise ValueError(
                    f"{PLAN_JOB_MANIFEST_FILENAME}: fixed profile {js_profile_id!r} expects "
                    f"num_cert_envs={js_prof.num_cert_envs}, got {job_spec.get('num_cert_envs')!r}"
                )
            if int(job_spec.get("num_render_envs", -1)) != int(js_prof.num_render_envs):
                raise ValueError(
                    f"{PLAN_JOB_MANIFEST_FILENAME}: fixed profile {js_profile_id!r} expects "
                    f"num_render_envs={js_prof.num_render_envs}, got {job_spec.get('num_render_envs')!r}"
                )

    manifest_cases_raw = manifest_doc.get("cases")
    if not isinstance(manifest_cases_raw, list) or not manifest_cases_raw:
        raise ValueError(f"{PLAN_JOB_MANIFEST_FILENAME}: 'cases' must be a non-empty list")
    manifest_by_json: dict[str, Mapping[str, Any]] = {}
    for row in manifest_cases_raw:
        if not isinstance(row, Mapping):
            raise ValueError(f"{PLAN_JOB_MANIFEST_FILENAME}: case entry must be an object")
        jn = row.get("json_file")
        if not isinstance(jn, str) or not jn.strip() or Path(jn).name != jn or jn in manifest_by_json:
            raise ValueError(f"{PLAN_JOB_MANIFEST_FILENAME}: invalid/duplicate json_file {jn!r}")
        manifest_by_json[jn] = row

    json_files = sorted(
        p for p in bdir.iterdir() if p.is_file() and p.suffix == ".json" and p.name != PLAN_JOB_MANIFEST_FILENAME
    )
    npz_files = {p.name: p for p in bdir.iterdir() if p.is_file() and p.suffix == ".npz"}
    if not json_files:
        raise ValueError(f"Plan bundle directory contains no .json metadata bundles: {bdir}")
    if {p.name for p in json_files} != set(manifest_by_json.keys()):
        raise ValueError(
            f"{PLAN_JOB_MANIFEST_FILENAME}: directory JSON files do not match manifest cases "
            f"(dir={sorted(p.name for p in json_files)}, manifest={sorted(manifest_by_json.keys())})"
        )

    exp_emb = expected_embodiment if expected_embodiment is not None else canonical_so101_embodiment()
    exp_emb_digest = exp_emb.spec_digest()
    if str(job_spec.get("embodiment_digest")) != exp_emb_digest:
        raise ValueError(
            f"JobSpec embodiment_digest mismatch: bundle={job_spec.get('embodiment_digest')!r} != expected {exp_emb_digest!r}"
        )
    limits = np.asarray(exp_emb.joint_limits_rad, dtype=np.float64)

    referenced_npzs: set[str] = set()
    planned_cases: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, str]] = []
    seen_seeds: set[int] = set()
    seen_task_id: str | None = None
    seen_emb_digest: str | None = None
    seen_template_digest: str | None = None
    seen_overrides: dict[str, Any] | None = None
    seen_sort_pads: tuple[Any, Any] | None = None
    seen_multicolor_bins: Any = None

    generator_ids: set[str] = set()

    for jf in json_files:
        meta = _load_json_strict(jf)
        if not isinstance(meta, Mapping):
            raise ValueError(f"Bundle metadata must be a JSON object: {jf.name}")
        if meta.get("schema_version") != "so101_expert_plan_artifact_v2":
            raise ValueError(f"{jf.name}: unexpected schema_version {meta.get('schema_version')!r}")

        task_id = meta.get("task_id")
        if not isinstance(task_id, str) or task_id not in STAGE1_BRIDGEABLE_TASKS:
            raise ValueError(
                f"{jf.name}: task_id {task_id!r} is NOT eligible for rigid Stage 1 bridge "
                f"(allowed: {list(STAGE1_BRIDGEABLE_TASKS)})"
            )
        if expected_task_id is not None and task_id != expected_task_id:
            raise ValueError(f"{jf.name}: task_id {task_id!r} != expected {expected_task_id!r}")
        if seen_task_id is None:
            seen_task_id = task_id
        elif task_id != seen_task_id:
            raise ValueError(f"{jf.name}: mixed task_ids in bundle dir ({task_id!r} vs {seen_task_id!r})")

        if meta.get("stage1_handoff_supported") is not True:
            raise ValueError(f"{jf.name}: stage1_handoff_supported must be strict bool True")
        if meta.get("eligible") is not True or meta.get("cpu_gates_passed") is not True:
            raise ValueError(
                f"{jf.name}: ineligible bundle refused (eligible={meta.get('eligible')!r}, "
                f"cpu_gates_passed={meta.get('cpu_gates_passed')!r})"
            )
        if meta.get("within_max_plan_steps") is not True:
            raise ValueError(f"{jf.name}: over-horizon plan refused")
        if type(meta.get("control_hz")) is not int or meta["control_hz"] != M16_CONTROL_HZ:
            raise ValueError(f"{jf.name}: control_hz must be {M16_CONTROL_HZ}, got {meta.get('control_hz')!r}")

        seed = meta.get("seed")
        if type(seed) is not int or seed < 0:
            raise ValueError(f"{jf.name}: seed must be strict non-negative int, got {seed!r}")
        if seed in seen_seeds:
            raise ValueError(f"{jf.name}: duplicate seed {seed} in bundle directory")
        seen_seeds.add(seed)

        emb_digest = str(meta.get("embodiment_digest", ""))
        if not emb_digest or emb_digest != exp_emb_digest:
            raise ValueError(
                f"{jf.name}: embodiment_digest mismatch ({emb_digest!r} != expected {exp_emb_digest!r})"
            )
        if seen_emb_digest is None:
            seen_emb_digest = emb_digest
        elif emb_digest != seen_emb_digest:
            raise ValueError(f"{jf.name}: mixed embodiment_digest in bundle dir")

        template_digest = str(meta.get("template_scene_digest", ""))
        if not template_digest:
            raise ValueError(f"{jf.name}: missing template_scene_digest")
        if seen_template_digest is None:
            seen_template_digest = template_digest
        elif template_digest != seen_template_digest:
            raise ValueError(f"{jf.name}: mixed template_scene_digest in bundle dir")

        scene_params = meta.get("scene_params")
        if not isinstance(scene_params, Mapping):
            raise ValueError(f"{jf.name}: scene_params must be a JSON object")
        applied_overrides = meta.get("applied_overrides")
        if not isinstance(applied_overrides, Mapping):
            raise ValueError(f"{jf.name}: applied_overrides must be a JSON object")
        ov_dict = dict(applied_overrides)
        if seen_overrides is None:
            seen_overrides = ov_dict
        elif ov_dict != seen_overrides:
            raise ValueError(
                f"{jf.name}: mixed applied_overrides in bundle dir ({ov_dict} vs {seen_overrides})"
            )
        if task_id == "bimanual_cube_sort_v1":
            pads_pair = (scene_params.get("left_pad_xy_usd"), scene_params.get("right_pad_xy_usd"))
            if seen_sort_pads is None:
                seen_sort_pads = pads_pair
            elif pads_pair != seen_sort_pads:
                raise ValueError(
                    f"{jf.name}: mixed target pad coordinates in bundle dir ({pads_pair} vs {seen_sort_pads})"
                )
        elif task_id == "multicolor_cube_sort_v1":
            bins_map = scene_params.get("bins_xy_usd")
            if not isinstance(bins_map, Mapping) or not bins_map:
                raise ValueError(f"{jf.name}: multicolor_cube_sort_v1 bundle missing bins_xy_usd")
            if seen_multicolor_bins is None:
                seen_multicolor_bins = dict(bins_map)
            elif dict(bins_map) != seen_multicolor_bins:
                raise ValueError(
                    f"{jf.name}: mixed bins_xy_usd in bundle dir ({dict(bins_map)} vs {seen_multicolor_bins})"
                )
        category = str(meta.get("category", "")).strip()
        if not category:
            raise ValueError(f"{jf.name}: missing category")

        recomputed_digest = compute_effective_scene_digest(
            template_digest,
            embodiment_digest=emb_digest,
            seed=seed,
            category=category,
            scene_params=scene_params,
            applied_overrides=applied_overrides,
        )
        if meta.get("scene_digest") != recomputed_digest:
            raise ValueError(
                f"{jf.name}: tampered or mismatched scene_digest "
                f"(recorded={meta.get('scene_digest')!r}, recomputed={recomputed_digest!r})"
            )

        npz_name = meta.get("npz_file")
        if not isinstance(npz_name, str) or not npz_name.strip() or Path(npz_name).name != npz_name:
            raise ValueError(f"{jf.name}: invalid npz_file reference {npz_name!r}")
        if npz_name not in npz_files:
            raise FileNotFoundError(f"{jf.name}: referenced NPZ missing: {bdir / npz_name}")
        referenced_npzs.add(npz_name)
        npz_path = npz_files[npz_name]
        if npz_path.stat().st_size <= 0:
            raise ValueError(f"{jf.name}: referenced NPZ is empty: {npz_name}")

        with np.load(npz_path, allow_pickle=False) as arc:
            if "joint_targets_12d" not in arc.files:
                raise ValueError(f"{npz_name}: missing required key 'joint_targets_12d'")
            q_traj = np.asarray(arc["joint_targets_12d"], dtype=np.float64)
            extra_npz_arrays: dict[str, np.ndarray] = {
                k: np.asarray(arc[k]) for k in arc.files if k != "joint_targets_12d"
            }

        n_steps = meta.get("num_steps")
        max_steps = meta.get("max_plan_steps")
        if type(n_steps) is not int or type(max_steps) is not int or not (0 < n_steps <= max_steps):
            raise ValueError(f"{jf.name}: invalid step counts num_steps={n_steps!r}, max_plan_steps={max_steps!r}")
        if q_traj.ndim != 2 or q_traj.shape != (n_steps, 12) or not np.isfinite(q_traj).all():
            raise ValueError(f"{npz_name}: expected finite ({n_steps}, 12) joint_targets_12d, got {q_traj.shape}")
        if np.any(q_traj < limits[:, 0] - 0.005) or np.any(q_traj > limits[:, 1] + 0.005):
            raise ValueError(f"{npz_name}: joint_targets_12d exceeds calibrated SO-101 joint limits")
        if n_steps > 1:
            diffs = np.abs(np.diff(q_traj, axis=0))
            max_arm_step = float(np.max(diffs[:, list(_ARM_IDX_10)]))
            max_jaw_step = float(np.max(diffs[:, list(_JAW_IDX_2)]))
            if max_arm_step > float(exp_emb.arm_step_delta_max_rad) + 1e-4:
                raise ValueError(
                    f"{npz_name}: arm step delta {max_arm_step:.5f} > {exp_emb.arm_step_delta_max_rad:.5f} rad/tick"
                )
            if max_jaw_step > float(exp_emb.jaw_step_delta_max_rad) + 1e-4:
                raise ValueError(
                    f"{npz_name}: jaw step delta {max_jaw_step:.5f} > {exp_emb.jaw_step_delta_max_rad:.5f} rad/tick"
                )

        gen_id = str(meta.get("generator_id", "")).strip()
        if not gen_id:
            raise ValueError(f"{jf.name}: missing generator_id")
        generator_ids.add(gen_id)

        json_sha = sha256_file(jf)
        npz_sha = sha256_file(npz_path)
        actual_jt_sha = hashlib.sha256(np.ascontiguousarray(q_traj.astype(np.float32)).tobytes()).hexdigest()
        m_row = manifest_by_json[jf.name]
        if meta.get("job_spec_digest") != recomp_js_digest:
            raise ValueError(f"{jf.name}: job_spec_digest mismatch vs {PLAN_JOB_MANIFEST_FILENAME}")
        if json_sha != m_row.get("json_sha256"):
            raise ValueError(f"{jf.name}: JSON SHA-256 mismatch vs {PLAN_JOB_MANIFEST_FILENAME}")
        if npz_name != m_row.get("npz_file"):
            raise ValueError(f"{jf.name}: npz_file mismatch vs {PLAN_JOB_MANIFEST_FILENAME}")
        if meta.get("npz_sha256") != npz_sha or m_row.get("npz_sha256") != npz_sha:
            raise ValueError(
                f"{npz_name}: tampered NPZ bytes (actual={npz_sha}, meta={meta.get('npz_sha256')!r}, "
                f"manifest={m_row.get('npz_sha256')!r})"
            )
        if meta.get("joint_targets_sha256") != actual_jt_sha or m_row.get("joint_targets_sha256") != actual_jt_sha:
            raise ValueError(f"{npz_name}: joint_targets_12d SHA-256 mismatch (mutated trajectory bytes)")
        if m_row.get("scene_digest") != recomputed_digest or m_row.get("seed") != seed or m_row.get("category") != category:
            raise ValueError(f"{jf.name}: case identity mismatch vs {PLAN_JOB_MANIFEST_FILENAME}")

        # Re-audit canonical fixed-finger cube-top margin & wrist-camera-to-cube clearance for stack/sort/coop.
        if task_id in ("cube_stack_v1", "cooperative_stack_native_v0", "bimanual_cube_sort_v1"):
            pe = meta.get("phase_events")
            if not isinstance(pe, Mapping):
                raise ValueError(f"{jf.name}: missing phase_events for pickup approach audit")
            ff_min_mm = FIXED_FINGER_CUBE_TOP_MIN_MARGIN_M * 1000.0
            cc_min_mm = CAMERA_CUBE_MIN_CLEARANCE_M * 1000.0
            with use_arm_layout(exp_emb.arm_layout_preset):
                if task_id == "cube_stack_v1":
                    if "pre_pick" not in pe or "grasp_locked" not in pe:
                        raise ValueError(f"{jf.name}: missing pre_pick/grasp_locked phase_events for fixed-finger audit")
                    ff_l = audit_pickup_approach_fixed_finger(
                        q_traj[:, :5],
                        "left",
                        (float(scene_params["cube_xy_usd"][0]), float(scene_params["cube_xy_usd"][1])),
                        float(scene_params.get("cube_yaw_deg", 0.0)),
                        pre_pick_tick=int(pe["pre_pick"]),
                        grasp_locked_tick=int(pe["grasp_locked"]),
                    )
                    checks = [("left", ff_l)]
                elif task_id == "cooperative_stack_native_v0":
                    if scene_params.get("requires_measured_base_replan") is not True:
                        raise ValueError(
                            f"{jf.name}: cooperative_stack_native_v0 requires scene_params.requires_measured_base_replan=True"
                        )
                    p1_ticks = scene_params.get("phase1_right_ticks")
                    if type(p1_ticks) is not int or not (0 < p1_ticks < n_steps):
                        raise ValueError(
                            f"{jf.name}: invalid phase1_right_ticks={p1_ticks!r} for num_steps={n_steps}"
                        )
                    home_12 = np.concatenate([exp_emb.q_home_left_rad, exp_emb.q_home_right_rad]).astype(np.float64)
                    if (
                        float(np.max(np.abs(q_traj[p1_ticks - 1] - home_12))) > 1e-4
                        or float(np.max(np.abs(q_traj[p1_ticks] - home_12))) > 1e-4
                    ):
                        raise ValueError(
                            f"{jf.name}: cooperative_stack_native_v0 lacks folded-home handoff boundary at phase1_right_ticks={p1_ticks}"
                        )
                    if float(np.max(np.abs(q_traj[:p1_ticks, :6] - home_12[None, :6]))) > 1e-4:
                        raise ValueError(
                            f"{jf.name}: left arm is not strictly parked at home during Phase 1 ([:{p1_ticks}])"
                        )
                    if float(np.max(np.abs(q_traj[p1_ticks:, 6:] - home_12[None, 6:]))) > 1e-4:
                        raise ValueError(
                            f"{jf.name}: right arm is not strictly parked at home during Phase 2 ([{p1_ticks}:])"
                        )
                    req_pe = ("right_pre_pick", "right_grasp_locked", "left_pre_pick", "left_grasp_locked")
                    if any(k not in pe for k in req_pe):
                        raise ValueError(f"{jf.name}: missing cooperative phase_events {list(req_pe)}")
                    r_src = scene_params.get("right_source_xy_usd")
                    l_src = scene_params.get("left_source_xy_usd")
                    if not (isinstance(r_src, (list, tuple)) and len(r_src) == 2 and isinstance(l_src, (list, tuple)) and len(l_src) == 2):
                        raise ValueError(f"{jf.name}: missing right_source_xy_usd/left_source_xy_usd in scene_params")
                    ff_r = audit_pickup_approach_fixed_finger(
                        q_traj[:p1_ticks, 6:11],
                        "right",
                        (float(r_src[0]), float(r_src[1])),
                        float(scene_params.get("right_source_yaw_deg", 0.0)) - 90.0,
                        pre_pick_tick=int(pe["right_pre_pick"]),
                        grasp_locked_tick=int(pe["right_grasp_locked"]),
                    )
                    ff_l = audit_pickup_approach_fixed_finger(
                        q_traj[p1_ticks:, :5],
                        "left",
                        (float(l_src[0]), float(l_src[1])),
                        float(scene_params.get("left_source_yaw_deg", 0.0)) - 90.0,
                        pre_pick_tick=int(pe["left_pre_pick"]) - p1_ticks,
                        grasp_locked_tick=int(pe["left_grasp_locked"]) - p1_ticks,
                    )
                    checks = [("right", ff_r), ("left", ff_l)]
                else:
                    if "pre_pick" not in pe or "dual_grasp_locked" not in pe:
                        raise ValueError(
                            f"{jf.name}: missing pre_pick/dual_grasp_locked phase_events for fixed-finger audit"
                        )
                    ff_l = audit_pickup_approach_fixed_finger(
                        q_traj[:, :5],
                        "left",
                        (float(scene_params["left_cube_xy_usd"][0]), float(scene_params["left_cube_xy_usd"][1])),
                        float(scene_params.get("left_cube_yaw_deg", 0.0)),
                        pre_pick_tick=int(pe["pre_pick"]),
                        grasp_locked_tick=int(pe["dual_grasp_locked"]),
                    )
                    ff_r = audit_pickup_approach_fixed_finger(
                        q_traj[:, 6:11],
                        "right",
                        (float(scene_params["right_cube_xy_usd"][0]), float(scene_params["right_cube_xy_usd"][1])),
                        float(scene_params.get("right_cube_yaw_deg", 0.0)),
                        pre_pick_tick=int(pe["pre_pick"]),
                        grasp_locked_tick=int(pe["dual_grasp_locked"]),
                    )
                    checks = [("left", ff_l), ("right", ff_r)]
            for arm_lbl, ff in checks:
                if (
                    ff["min_full_approach_margin_mm"] < ff_min_mm
                    or ff["min_descent_margin_mm"] < ff_min_mm
                    or ff["grasp_endpoint_margin_mm"] < ff_min_mm
                    or ff["min_camera_cube_clr_mm"] < cc_min_mm
                ):
                    raise ValueError(
                        f"{jf.name}: {arm_lbl} arm failed canonical fixed-finger/camera-cube pickup audit: {ff}"
                    )

        # Task-specific metadata & NPZ array verification for the 4 hard bimanual rigid tasks.
        if task_id in (
            "multicolor_cube_sort_v1",
            "cooperative_stack_bimanual_v1",
        ):
            home_12 = np.concatenate([exp_emb.q_home_left_rad, exp_emb.q_home_right_rad]).astype(np.float64)
            if (
                float(np.max(np.abs(q_traj[0] - home_12))) > 1e-3
                or float(np.max(np.abs(q_traj[-1] - home_12))) > 1e-3
            ):
                raise ValueError(
                    f"{jf.name}: {task_id} plan trajectory must start and end at folded home"
                )
            objs_chk = _derive_objects_init_xyzw(task_id, scene_params)
            if task_id == "multicolor_cube_sort_v1":
                from .tasks.multicolor_cube_sort import (
                    format_multicolor_sort_prompt,
                    normalize_color_to_bin, validate_same_color_plan,
                )

                raw_prompt = scene_params.get("prompt")
                raw_c2b = scene_params.get("color_to_bin")
                if not isinstance(raw_prompt, str) or not isinstance(raw_c2b, Mapping):
                    raise ValueError(f"{jf.name}: multicolor_cube_sort_v1 missing prompt/color_to_bin")
                norm_c2b = normalize_color_to_bin(raw_c2b)
                validate_same_color_plan(scene_params, applied_overrides)
                if raw_prompt.strip() != format_multicolor_sort_prompt(norm_c2b):
                    raise ValueError(f"{jf.name}: multicolor_cube_sort_v1 prompt mismatches color_to_bin")
                if scene_params.get("both_arms_used") is not True:
                    raise ValueError(f"{jf.name}: multicolor_cube_sort_v1 requires both_arms_used=True")
                ho_list = scene_params.get("cross_arm_handovers")
                if not isinstance(ho_list, list) or len(ho_list) < 1:
                    raise ValueError(f"{jf.name}: multicolor_cube_sort_v1 requires >= 1 cross-arm handover")
                exp_obj_names = list(scene_params.get("target_cube_names") or ()) + list(
                    scene_params.get("distractor_names") or ()
                )
                if not exp_obj_names or set(objs_chk.keys()) != set(exp_obj_names):
                    raise ValueError(
                        f"{jf.name}: objects_init_xyzw keys {sorted(objs_chk)} != {sorted(exp_obj_names)}"
                    )
            elif task_id == "cooperative_stack_bimanual_v1":
                if scene_params.get("requires_dual_measured_replan") is not True:
                    raise ValueError(
                        f"{jf.name}: cooperative_stack_bimanual_v1 requires requires_dual_measured_replan=True"
                    )
                s1_t = scene_params.get("stage1_ticks")
                pe = meta.get("phase_events")
                if not isinstance(pe, Mapping):
                    raise ValueError(f"{jf.name}: cooperative_stack_bimanual_v1 missing phase_events")
                bt1 = pe.get("replan1_boundary_tick")
                bt2 = pe.get("replan2_boundary_tick")
                if (
                    type(s1_t) is not int
                    or type(bt1) is not int
                    or type(bt2) is not int
                    or not (0 < s1_t == bt1 < bt2 < n_steps)
                ):
                    raise ValueError(
                        f"{jf.name}: invalid dual replan ticks stage1={s1_t!r}, bt1={bt1!r}, bt2={bt2!r}, steps={n_steps}"
                    )
                if set(objs_chk.keys()) != {"BlueBaseBlock", "RedCubeMid", "GreenCubeTop"}:
                    raise ValueError(
                        f"{jf.name}: cooperative_stack_bimanual_v1 objects_init_xyzw mismatch: {sorted(objs_chk)}"
                    )

        if task_id == "cooperative_stack_bimanual_supported_v0":
            home_12 = np.concatenate([exp_emb.q_home_left_rad, exp_emb.q_home_right_rad]).astype(np.float64)
            if float(np.max(np.abs(q_traj[0] - home_12))) > 1e-3 or scene_params.get("requires_three_measured_replans") is not True or scene_params.get("stage1_initial_tape_only") is not True or scene_params.get("stage1_ticks") != n_steps or scene_params.get("green_spawn_side") != "left":
                raise ValueError("supported-three initial-only bridge contract")
            if set(_derive_objects_init_xyzw(task_id, scene_params)) != {"BlueBaseBlock","RedCubeMid","GreenCubeTop"}:
                raise ValueError("supported-three object identity")
        manifest_entries.append(
            {
                "json_file": jf.name,
                "json_sha256": json_sha,
                "npz_file": npz_name,
                "npz_sha256": npz_sha,
                "joint_targets_sha256": actual_jt_sha,
            }
        )

        case_row: dict[str, Any] = {
            "category": category,
            "seed": seed,
            "task_id": task_id,
            "generator_id": gen_id,
            "npz_path": str(npz_path),
            "npz_sha256": npz_sha,
            "joint_targets_sha256": actual_jt_sha,
            "json_path": str(jf),
            "json_sha256": json_sha,
            "scheduled_ticks": n_steps,
            "scene_digest": recomputed_digest,
            "template_scene_digest": template_digest,
            "embodiment_digest": emb_digest,
            "job_spec_digest": recomp_js_digest,
            "applied_overrides": dict(applied_overrides),
            "scene_params": dict(scene_params),
        }
        if task_id == "cube_handover_v1":
            cube_pose = scene_params.get("cube_pose_xyz_xyzw")
            if not isinstance(cube_pose, (list, tuple)) or len(cube_pose) != 7:
                raise ValueError(f"{jf.name}: cube_handover_v1 bundle missing cube_pose_xyz_xyzw")
            case_row["cube_pose_xyz_xyzw"] = [float(v) for v in cube_pose]
            case_row["distractor_placements"] = list(scene_params.get("distractor_placements") or [])
        else:
            objs_init = _derive_objects_init_xyzw(task_id, scene_params)
            if not objs_init:
                raise ValueError(f"{jf.name}: missing initial object poses for {task_id}")
            case_row["objects_init_xyzw"] = objs_init
        planned_cases.append(case_row)

    orphans = sorted(set(npz_files.keys()) - referenced_npzs)
    if orphans:
        raise ValueError(f"Orphan unreferenced .npz file(s) in bundle dir: {orphans}")

    seeds_sorted = sorted(seen_seeds)
    seed_check = check_seed_pool_conflicts(seeds_sorted, purpose=seed_purpose, allowed_pools=allow_seed_pools)
    if not seed_check["ok"]:
        raise ValueError(f"Plan bundle seeds violate {seed_purpose!r} policy: {seed_check['conflicts']}")

    manifest_entries.sort(key=lambda e: e["json_file"])

    return {
        "ok": True,
        "bundle_dir": str(bdir),
        "plan_job_manifest_path": str(manifest_path),
        "task_id": seen_task_id,
        "generator_ids": sorted(generator_ids),
        "case_count": len(planned_cases),
        "seeds": seeds_sorted,
        "seed_check": seed_check,
        "template_scene_digest": seen_template_digest,
        "embodiment_digest": seen_emb_digest,
        "applied_overrides": dict(seen_overrides or {}),
        "job_spec": dict(job_spec),
        "job_spec_digest": recomp_js_digest,
        "effective_scene_digest": recomp_eff_scene,
        "custom_camera_poses": norm_js_cams,
        "bundle_manifest_sha256": recomp_manifest_sha,
        "manifest_entries": manifest_entries,
        "planned_cases": planned_cases,
        "physical_certification": False,
        "gpu_touched": False,
    }


__all__ = [
    "STAGE1_BRIDGEABLE_TASKS",
    "load_and_verify_plan_bundles",
]
