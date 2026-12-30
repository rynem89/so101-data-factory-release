"""Candidate v4.1 pure-CPU evaluation core: distractor vector closure + accurate stage audit.

Strictly separate from locked ``batched_closed_loop.py`` and ``batched_closed_loop_v4.py``.
Zero top-level ``isaaclab``, ``torch``, or ``warp`` imports so all unit tests and ``--dry-run``
plans run cleanly under ``CUDA_VISIBLE_DEVICES=""``.

Key upgrades over candidate v4 (zero threshold relaxation):
1. Explicit read-only distractor closure sensors (``dist_closure_<binding_name>``) on all 15
   source bodies (14 ``ROBOT_PATHS`` + ``Cube``) filtering ``Distractor_0..4`` and
   ``DistractorParkPad``. ``evaluate_multi_binding_distractor_closure`` recomputes the exact
   ``bimanual_so101.core/contact_bindings.py:105-128`` sums/scales and tests EVERY offending
   binding via ``verify_uncovered_force_against_distractors`` under unchanged tolerance
   ``1e-4 + 1e-5 * (covered_scale + dist_scale)``:
   - ALL offending bindings proven closed by measured distractor forces -> policy failure
     (``distractor_contact:<primary>``, ``strict_passed=False``, ``real_world_passed=False``,
     ``rw_reason="forbidden"``; NEVER success).
   - ANY offending binding unproven (zero, partial, wrong direction, missing sensor, or
     non-empty ``snapshot_errors``) -> ``remains_telemetry_invalid=True`` (caller MUST fail
     closed with ``ContactTelemetryInvalidError``, exit code ``4``).
2. Stage-count audit fix: replaces phantom keys queried by ``batched_closed_loop.py``
   (``basket_placed``, ``home_retreat``, ``success``, ``left_breakaway``, ``left_lift``,
   ``donor_presented``, ``dual_support``) with the actual keys emitted by
   ``HomePoseTaskEvaluator.flags`` and ``RealWorldTaskEvaluator.flags``.
3. Compact summary serialization (``compact_record_for_summary``) replacing multi-thousand-line
   per-tick ``rendered_ticks`` and ``flush_history`` lists with a compact ``render_summary``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bimanual_so101.core.task_contract import M16_CAMERA_KEYS

from .batched_closed_loop_v4 import (
    FACTORY_EXACT_ENV_SPACING_M,
    FACTORY_EXACT_NUM_ENVS,
    FACTORY_EXACT_SETTLE_TICKS,
    FACTORY_EXACT_WARMUP_FRAMES,
    FOLDED_HOME_12,
    SUPPORTED_V4_RENDER_MODES,
    ContactTelemetryInvalidError,
    V4RenderPhysicsConfig,
    WallBudgetExceededError,
    _rgb_sha256,
    decode_contacts_with_raw_evidence,
    evaluate_seeds_batched_v4,
    extract_raw_contact_evidence_from_matrices,
    resolve_safe_step_targets_and_prestep_guards,
    resolve_v4_mode_config,
    revert_computed_vs_applied_failures,
    run_checked_reset_settle_substeps,
    strip_record_arrays,
)
from .contact_distractor_closure import (
    CLOSURE_ABS_TOL_N,
    CLOSURE_REL_TOL,
    DEFAULT_CONTACT_THRESHOLD_N,
    verify_uncovered_force_against_distractors,
)
from .eval_semantics import EVAL_SEMANTICS_VERSION

DISTRACTOR_CLOSURE_PARTNERS: tuple[str, ...] = (
    "Distractor_0",
    "Distractor_1",
    "Distractor_2",
    "Distractor_3",
    "Distractor_4",
    "DistractorParkPad",
)
DIST_CLOSURE_SENSOR_PREFIX: str = "dist_closure_"

# Exact boolean keys emitted by HomePoseTaskEvaluator.flags and RealWorldTaskEvaluator.flags.
STRICT_ACTUAL_STAGE_KEYS: tuple[str, ...] = ("pickup", "lift", "handover", "placement")
RW_ACTUAL_STAGE_KEYS: tuple[str, ...] = (
    "pickup",
    "lift",
    "handover",
    "basket_settled",
    "retreat_bonus",
)
STAGE_AUDIT_NOTE: str = (
    "Uses actual HomePoseTaskEvaluator.flags (pickup, lift, handover, placement) and "
    "RealWorldTaskEvaluator.flags (pickup, lift, handover, basket_settled, retreat_bonus); "
    "removes phantom keys queried by batched_closed_loop.py."
)


def dist_closure_sensor_name(binding_name: str) -> str:
    """Return the read-only distractor closure sensor name for a ``ContactBinding``."""
    return f"{DIST_CLOSURE_SENSOR_PREFIX}{binding_name}"


def attach_distractor_closure_sensors(scene_cfg: Any, bindings: Sequence[Any]) -> list[str]:
    """Attach read-only ``dist_closure_<binding>`` sensors on all binding source bodies.

    Uses lazy ``isaaclab.sensors.ContactSensorCfg`` import so module import remains pure CPU.
    Zero USD schema changes are required because all 15 source bodies already carry
    ``PhysxContactReportAPI`` with threshold ``0.0``.
    """
    from isaaclab.sensors import ContactSensorCfg

    filter_exprs = [f"{{ENV_REGEX_NS}}/({name})" for name in DISTRACTOR_CLOSURE_PARTNERS]
    attached: list[str] = []
    for b in bindings:
        s_name = dist_closure_sensor_name(str(b.name))
        setattr(
            scene_cfg,
            s_name,
            ContactSensorCfg(
                prim_path=str(b.source_expression),
                filter_prim_paths_expr=list(filter_exprs),
                update_period=0.0,
                force_threshold=0.0,
                max_contact_data_count_per_prim=256,
                track_friction_forces=False,
                track_contact_points=False,
            ),
        )
        attached.append(s_name)
    return attached


def evaluate_multi_binding_distractor_closure(
    *,
    matrices: Mapping[str, Any],
    net_forces: Mapping[str, Any],
    bindings: Sequence[Any],
    robot_paths: Sequence[str],
    distractor_forces_by_source: Mapping[str, Mapping[str, Sequence[float] | np.ndarray]],
    snapshot_errors: Sequence[str] = (),
    contact_threshold_n: float = DEFAULT_CONTACT_THRESHOLD_N,
    cube_pose_local_7: Sequence[float] | np.ndarray | None = None,
    cube_vel_local_6: Sequence[float] | np.ndarray | None = None,
    q_12: Sequence[float] | np.ndarray | None = None,
    qd_12: Sequence[float] | np.ndarray | None = None,
    distractor_poses_local_7: Mapping[str, Sequence[float] | np.ndarray] | None = None,
) -> dict[str, Any]:
    """Verify every offending contact binding against explicit measured distractor forces.

    Recomputes exact ``contact_bindings.py:105-128`` sums/scales (including reverse robot forces
    ``-vec``) and calls ``verify_uncovered_force_against_distractors`` on EVERY binding whose
    ``residual > 1e-4 + 1e-5 * scale``. Zero threshold relaxation.

    Returns a JSON-serializable verdict dictionary:
    - ``all_proven_distractor_contact`` is ``True`` ONLY when ``len(snapshot_errors) == 0``,
      at least one offending binding was identified, AND every offending binding closed within
      unchanged tolerance against measured distractor normal forces.
    - Otherwise ``remains_telemetry_invalid`` is ``True`` and the caller MUST fail closed.
    """
    raw_ev = extract_raw_contact_evidence_from_matrices(
        matrices,
        net_forces,
        bindings,
        robot_paths,
        cube_pose_local_7=cube_pose_local_7,
        cube_vel_local_6=cube_vel_local_6,
        q_12=q_12,
        qd_12=qd_12,
        distractor_poses_local_7=distractor_poses_local_7,
    )

    tracked = list(robot_paths) + ["Cube"]
    sums: dict[str, np.ndarray] = {p: np.zeros(3, dtype=np.float64) for p in tracked}
    scales: dict[str, float] = {p: 0.0 for p in tracked}
    partner_forces_by_source: dict[str, dict[str, np.ndarray]] = {p: {} for p in tracked}

    for b in bindings:
        if b.name not in matrices:
            continue
        arr = np.asarray(matrices[b.name], dtype=np.float64)
        expected = (1, 1, len(b.partners), 3)
        if arr.shape == (len(b.partners), 3):
            arr = arr[None, None, :, :]
        if arr.shape != expected or not np.isfinite(arr).all():
            continue
        f_mat = arr[0, 0]
        for partner, vec in zip(b.partners, f_mat, strict=True):
            mag = float(np.linalg.norm(vec))
            if b.source in sums:
                sums[b.source] += vec
                scales[b.source] += mag
                partner_forces_by_source[b.source][str(partner)] = vec.copy()
            if partner in sums:
                sums[partner] -= vec
                scales[partner] += mag
                partner_forces_by_source[partner][str(b.source)] = -vec.copy()

    offending_rows: list[tuple[str, str, float, float, np.ndarray]] = []
    for b in bindings:
        if b.name not in net_forces or b.source not in sums:
            continue
        net_arr = np.asarray(net_forces[b.name], dtype=np.float64)
        if net_arr.shape == (3,):
            net_arr = net_arr[None, None, :]
        if net_arr.shape != (1, 1, 3) or not np.isfinite(net_arr).all():
            continue
        net_vec = net_arr[0, 0]
        residual = float(np.linalg.norm(net_vec - sums[b.source]))
        tolerance = CLOSURE_ABS_TOL_N + CLOSURE_REL_TOL * scales[b.source]
        if residual > tolerance:
            offending_rows.append((str(b.name), str(b.source), residual, tolerance, net_vec))

    offending_rows.sort(key=lambda r: (r[2], 1 if r[1] == "Cube" else 0), reverse=True)
    snap_errs = [str(e) for e in snapshot_errors]

    verdicts: list[dict[str, Any]] = []
    contact_hits: list[dict[str, Any]] = []
    for b_name, src, _res, _tol, net_vec in offending_rows:
        dist_map = distractor_forces_by_source.get(src, {})
        verdict = verify_uncovered_force_against_distractors(
            binding_source=src,
            net_normal_force_w=net_vec,
            covered_partner_forces_w=partner_forces_by_source.get(src, {}),
            distractor_forces_w=dist_map,
            contact_threshold_n=float(contact_threshold_n),
        )
        verdict["binding_name"] = b_name
        verdicts.append(verdict)
        if verdict["proven_distractor_contact"]:
            for d_name, d_mag in verdict["nonzero_distractors_n"].items():
                contact_hits.append(
                    {
                        "binding_name": b_name,
                        "binding_source": src,
                        "distractor": str(d_name),
                        "force_n": float(d_mag),
                        "above_threshold": bool(d_name in verdict["distractors_above_threshold"]),
                    }
                )

    all_proven = bool(not snap_errs and verdicts and all(bool(v["proven_distractor_contact"]) for v in verdicts))
    primary_distractor: str | None = None
    failure_label: str | None = None
    if all_proven:
        primary_distractor = verdicts[0]["primary_distractor"]
        if primary_distractor is not None:
            failure_label = f"distractor_contact:{primary_distractor}"
        else:
            all_proven = False

    return {
        "all_proven_distractor_contact": all_proven,
        "remains_telemetry_invalid": not all_proven,
        "primary_distractor": primary_distractor,
        "failure_label": failure_label,
        "offending_binding_count": len(offending_rows),
        "per_binding_verdicts": verdicts,
        "contact_hits": contact_hits,
        "snapshot_errors": snap_errs,
        "raw_evidence": raw_ev,
    }


def summarize_split_results_v4_1(per_seed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize split results using actual strict and real-world evaluator stage keys."""
    n = len(per_seed)
    strict_stages = {
        k: sum(1 for r in per_seed if bool((r.get("strict_stages") or {}).get(k, False)))
        for k in STRICT_ACTUAL_STAGE_KEYS
    }
    rw_stages = {
        k: sum(1 for r in per_seed if bool((r.get("rw_stages") or {}).get(k, False)))
        for k in RW_ACTUAL_STAGE_KEYS
    }
    fail_counts: dict[str, int] = {}
    rw_reason_counts: dict[str, int] = {}
    for r in per_seed:
        fk = str(r.get("strict_failure") or ("success" if r.get("strict_passed") else "timeout"))
        fail_counts[fk] = fail_counts.get(fk, 0) + 1
        rk = str(r.get("rw_reason", "timeout"))
        rw_reason_counts[rk] = rw_reason_counts.get(rk, 0) + 1
    total_wall = float(sum(float(r.get("wall_clock_s", 0.0)) for r in per_seed))
    return {
        "eval_semantics_version": EVAL_SEMANTICS_VERSION,
        "stage_audit_note": STAGE_AUDIT_NOTE,
        "strict_stage_keys": list(STRICT_ACTUAL_STAGE_KEYS),
        "rw_stage_keys": list(RW_ACTUAL_STAGE_KEYS),
        "episodes": n,
        "strict_1050_success": sum(1 for r in per_seed if bool(r.get("strict_passed", False))),
        "strict_900_crosscheck_success": sum(
            1 for r in per_seed if bool(r.get("strict900_crosscheck_passed", False))
        ),
        "rw_success": sum(1 for r in per_seed if bool(r.get("real_world_passed", False))),
        "rw_retreat_bonus_success": sum(1 for r in per_seed if bool(r.get("retreat_bonus", False))),
        "guard_failure_count": sum(1 for r in per_seed if r.get("guard_failure") is not None),
        "distractor_contact_count": sum(1 for r in per_seed if r.get("distractor_contact") is not None),
        "proven_distractor_closure_count": sum(
            1 for r in per_seed if r.get("proven_distractor_contact_proof") is not None
        ),
        "strict_stage_counts": strict_stages,
        "rw_stage_counts": rw_stages,
        "strict_failure_counts": fail_counts,
        "rw_reason_counts": rw_reason_counts,
        "mean_control_steps": round(float(np.mean([r.get("control_steps", 0) for r in per_seed])), 1) if n else 0.0,
        "sum_episode_wall_s": round(total_wall, 2),
    }


def compact_record_for_summary(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Strip bulky arrays and collapse per-tick ``rendered_ticks``/``flush_history`` lists."""
    base = strip_record_arrays(rec)
    rt = list(base.pop("rendered_ticks", ()))
    fh = list(base.pop("flush_history", ()))
    base["render_summary"] = {
        "render_calls": int(base.get("render_calls", len(rt))),
        "flush_render_calls": int(base.get("flush_render_calls", 0)),
        "rendered_tick_count": len(rt),
        "first_tick": int(rt[0]) if rt else None,
        "last_tick": int(rt[-1]) if rt else None,
        "contiguous_from_zero": (all(int(t) == idx for idx, t in enumerate(rt)) if rt else None),
        "nonzero_flush_count": sum(1 for item in fh if len(item) >= 2 and int(item[1]) > 0),
    }
    return base


def compare_reproducible_outcomes_v4_1(
    ref_records: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
    *,
    ref_label: str = "run_0",
    cand_label: str = "run_1",
    max_outcome_flips: int = 0,
) -> dict[str, Any]:
    """Compare two v4.1 runs using actual strict/RW stage keys and non-blocking pixel noise."""
    ref_by_seed = {int(r["seed"]): r for r in ref_records}
    cand_by_seed = {int(r["seed"]): r for r in cand_records}
    common_seeds = sorted(set(ref_by_seed) & set(cand_by_seed))

    n = len(common_seeds)
    strict_1050_matches = 0
    strict_900_matches = 0
    rw_1650_matches = 0
    retreat_matches = 0
    guard_matches = 0
    dist_matches = 0
    strict_flips = 0
    rw_flips = 0

    max_q_diff_all: float | None = None
    max_strict_step_delta = 0
    max_rw_step_delta = 0

    px_means: list[float] = []
    px_max_all = 0
    px_sha_matches = 0
    px_pairs = 0
    per_cam_means: dict[str, list[float]] = {c: [] for c in M16_CAMERA_KEYS}

    per_seed_rows: list[dict[str, Any]] = []
    for seed in common_seeds:
        rr = ref_by_seed[seed]
        cc = cand_by_seed[seed]
        s_match = bool(rr.get("strict_passed", False)) == bool(cc.get("strict_passed", False))
        s900_match = bool(rr.get("strict900_crosscheck_passed", False)) == bool(
            cc.get("strict900_crosscheck_passed", False)
        )
        rw_match = bool(rr.get("real_world_passed", False)) == bool(cc.get("real_world_passed", False))
        ret_match = bool(rr.get("retreat_bonus", False)) == bool(cc.get("retreat_bonus", False))
        g_match = rr.get("guard_failure") == cc.get("guard_failure")
        d_match = rr.get("distractor_contact") == cc.get("distractor_contact")

        strict_1050_matches += int(s_match)
        strict_900_matches += int(s900_match)
        rw_1650_matches += int(rw_match)
        retreat_matches += int(ret_match)
        guard_matches += int(g_match)
        dist_matches += int(d_match)
        strict_flips += int(not s_match)
        rw_flips += int(not rw_match)

        st_step_d = abs(int(cc.get("strict_control_steps", 0)) - int(rr.get("strict_control_steps", 0)))
        rw_step_d = abs(int(cc.get("rw_control_steps", 0)) - int(rr.get("rw_control_steps", 0)))
        max_strict_step_delta = max(max_strict_step_delta, st_step_d)
        max_rw_step_delta = max(max_rw_step_delta, rw_step_d)

        q_diff: float | None = None
        if "q_trace" in rr and "q_trace" in cc:
            t1 = np.asarray(rr["q_trace"], dtype=np.float64)
            t2 = np.asarray(cc["q_trace"], dtype=np.float64)
            min_t = min(t1.shape[0], t2.shape[0])
            if min_t > 0:
                q_diff = float(np.max(np.abs(t1[:min_t] - t2[:min_t])))
                max_q_diff_all = q_diff if max_q_diff_all is None else max(max_q_diff_all, q_diff)

        cam_rgb_diag: dict[str, dict[str, Any]] = {}
        r_imgs = rr.get("t0_images")
        c_imgs = cc.get("t0_images")
        if isinstance(r_imgs, Mapping) and isinstance(c_imgs, Mapping):
            for cam in M16_CAMERA_KEYS:
                if cam not in r_imgs or cam not in c_imgs:
                    continue
                a = np.asarray(r_imgs[cam], dtype=np.uint8)
                b = np.asarray(c_imgs[cam], dtype=np.uint8)
                if a.shape != b.shape:
                    continue
                diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
                mean_px = float(np.mean(diff))
                max_px = int(np.max(diff))
                sha_eq = _rgb_sha256(a) == _rgb_sha256(b)
                px_means.append(mean_px)
                per_cam_means[cam].append(mean_px)
                px_max_all = max(px_max_all, max_px)
                px_sha_matches += int(sha_eq)
                px_pairs += 1
                cam_rgb_diag[cam] = {
                    "mean_abs_px": round(mean_px, 4),
                    "max_abs_px": max_px,
                    "sha256_match": sha_eq,
                }

        per_seed_rows.append(
            {
                "seed": seed,
                "split": rr.get("split"),
                "strict_passed_match": s_match,
                "strict900_match": s900_match,
                "rw_passed_match": rw_match,
                "retreat_bonus_match": ret_match,
                "guard_match": g_match,
                "distractor_match": d_match,
                f"{ref_label}_strict_passed": bool(rr.get("strict_passed", False)),
                f"{cand_label}_strict_passed": bool(cc.get("strict_passed", False)),
                f"{ref_label}_rw_passed": bool(rr.get("real_world_passed", False)),
                f"{cand_label}_rw_passed": bool(cc.get("real_world_passed", False)),
                f"{ref_label}_strict_failure": rr.get("strict_failure"),
                f"{cand_label}_strict_failure": cc.get("strict_failure"),
                f"{ref_label}_guard_failure": rr.get("guard_failure"),
                f"{cand_label}_guard_failure": cc.get("guard_failure"),
                f"{ref_label}_distractor_contact": rr.get("distractor_contact"),
                f"{cand_label}_distractor_contact": cc.get("distractor_contact"),
                "strict_steps_abs_delta": st_step_d,
                "rw_steps_abs_delta": rw_step_d,
                "max_q_diff_rad": round(q_diff, 7) if q_diff is not None else None,
                "t0_rgb_diag": cam_rgb_diag if cam_rgb_diag else None,
            }
        )

    ref_common = [ref_by_seed[s] for s in common_seeds]
    cand_common = [cand_by_seed[s] for s in common_seeds]
    ref_sum = summarize_split_results_v4_1(ref_common) if n else summarize_split_results_v4_1(())
    cand_sum = summarize_split_results_v4_1(cand_common) if n else summarize_split_results_v4_1(())

    strict_rate_delta = (
        round((cand_sum["strict_1050_success"] - ref_sum["strict_1050_success"]) / n, 6) if n else 0.0
    )
    rw_rate_delta = round((cand_sum["rw_success"] - ref_sum["rw_success"]) / n, 6) if n else 0.0

    stage_funnel_deltas = {
        "strict": {
            k: int(cand_sum["strict_stage_counts"].get(k, 0)) - int(ref_sum["strict_stage_counts"].get(k, 0))
            for k in STRICT_ACTUAL_STAGE_KEYS
        },
        "rw": {
            k: int(cand_sum["rw_stage_counts"].get(k, 0)) - int(ref_sum["rw_stage_counts"].get(k, 0))
            for k in RW_ACTUAL_STAGE_KEYS
        },
    }

    outcome_reproducible = bool(
        n > 0
        and strict_flips <= int(max_outcome_flips)
        and rw_flips <= int(max_outcome_flips)
        and guard_matches == n
        and dist_matches == n
    )

    return {
        "ref_label": str(ref_label),
        "cand_label": str(cand_label),
        "task_outcome_reproducibility": {
            "seeds_compared": n,
            "strict_1050_match_count": strict_1050_matches,
            "strict_900_match_count": strict_900_matches,
            "rw_1650_match_count": rw_1650_matches,
            "retreat_bonus_match_count": retreat_matches,
            "guard_match_count": guard_matches,
            "distractor_match_count": dist_matches,
            "strict_flip_count": strict_flips,
            "rw_flip_count": rw_flips,
            "max_outcome_flips_allowed": int(max_outcome_flips),
            "strict_rate_delta": strict_rate_delta,
            "rw_rate_delta": rw_rate_delta,
            "stage_funnel_deltas": stage_funnel_deltas,
            "outcome_reproducible": outcome_reproducible,
        },
        "trajectory_and_timing_dispersion": {
            "non_blocking": True,
            "max_q_diff_rad": round(max_q_diff_all, 7) if max_q_diff_all is not None else None,
            "max_abs_strict_steps_delta": max_strict_step_delta,
            "max_abs_rw_steps_delta": max_rw_step_delta,
        },
        "pixel_stochasticity_floor": {
            "pixel_exactness_required": False,
            "non_blocking": True,
            "note": (
                "OVRTX RealTimePathTracing exhibits ~0.30-0.40 px mean absolute stochastic Monte Carlo / "
                "denoiser variance even under ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT=1 (RP1). "
                "Pixel variance is logged strictly as a diagnostic floor and never conflated with "
                "task outcome reproducibility."
            ),
            "camera_pairs_compared": px_pairs,
            "sha256_match_count": px_sha_matches,
            "mean_abs_px": round(float(np.mean(px_means)), 4) if px_means else None,
            "max_abs_px": int(px_max_all) if px_pairs else None,
            "per_camera_mean_abs_px": {
                cam: round(float(np.mean(vals)), 4) for cam, vals in per_cam_means.items() if vals
            },
        },
        "per_seed": per_seed_rows,
    }


__all__ = [
    "DISTRACTOR_CLOSURE_PARTNERS",
    "DIST_CLOSURE_SENSOR_PREFIX",
    "FACTORY_EXACT_ENV_SPACING_M",
    "FACTORY_EXACT_NUM_ENVS",
    "FACTORY_EXACT_SETTLE_TICKS",
    "FACTORY_EXACT_WARMUP_FRAMES",
    "FOLDED_HOME_12",
    "RW_ACTUAL_STAGE_KEYS",
    "STAGE_AUDIT_NOTE",
    "STRICT_ACTUAL_STAGE_KEYS",
    "SUPPORTED_V4_RENDER_MODES",
    "ContactTelemetryInvalidError",
    "V4RenderPhysicsConfig",
    "WallBudgetExceededError",
    "attach_distractor_closure_sensors",
    "compact_record_for_summary",
    "compare_reproducible_outcomes_v4_1",
    "decode_contacts_with_raw_evidence",
    "dist_closure_sensor_name",
    "evaluate_multi_binding_distractor_closure",
    "evaluate_seeds_batched_v4",
    "extract_raw_contact_evidence_from_matrices",
    "resolve_safe_step_targets_and_prestep_guards",
    "resolve_v4_mode_config",
    "revert_computed_vs_applied_failures",
    "run_checked_reset_settle_substeps",
    "strip_record_arrays",
    "summarize_split_results_v4_1",
]
