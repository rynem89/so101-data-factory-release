"""Draft fail-closed safety-guard fixes for candidate v3 and batched closed-loop evaluation.

STRICTLY STANDALONE DRAFT — NOT imported by any active/live evaluation or diagnostic script.
Intended for human review and integration via ``candidate_v3_and_batched_safety_fixes.patch``
ONLY after the live diagnostic completes and root causes are confirmed.

Addresses the 4 verified CPU-review defects without relaxing any threshold:
1. Pre-step & computed-vs-applied torque guards MUST reject and revert/hold a failing lane's
   target BEFORE writing actuator commands / calling ``sim.step()`` (and skip ``sim.step()``
   entirely when zero active lanes remain — matching standalone serial at ``N=1``).
2. Inactive, completed, and trailing padded lanes MUST hold their safe current/last-commanded
   joint pose (or ``folded_home_v1`` for never-active padded slots) instead of ``np.zeros(12)``.
3. Reset settling (12 ticks @ 60 Hz) MUST run the same pre-step torque, computed-vs-applied,
   and contact checks on every settle tick, cleanly separating ``ContactTelemetryInvalidError``
   (fail-closed invalid run) from ``GuardViolation`` (explicitly returned, never discarded).
4. ``ContactTelemetryInvalidError`` captures raw physical evidence (residual, tolerance, net
   normal force, covered partner sum, unexplained 3D force vector, cube pose/vel, ``q/qd``,
   and nearest distractor distances to ``Cube``) WITHOUT suppressing the residual.

Note on solver telemetry: ``UnmaskedSubstepTelemetry`` in ``solver_guards.py`` is strictly
conditional on MJWarp (``newton_mjwarp``). Do NOT claim ``ov_physx`` is missing MJWarp
post-step substep samples.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

FOLDED_HOME_Q_6: tuple[float, ...] = (0.0, -1.58, 1.46, 1.1, 0.0, 0.0)
FOLDED_HOME_12: tuple[float, ...] = FOLDED_HOME_Q_6 + FOLDED_HOME_Q_6
EXPECTED_KP: float = 17.8
EXPECTED_KD: float = 0.60
STRICT_EFFORT_LIMIT_NM: float = 3.35
NEAR_CUBE_DISTRACTOR_ALERT_M: float = 0.15


class ContactTelemetryInvalidError(RuntimeError):
    """Fail-closed exception carrying raw contact & physical evidence on decoding inconsistency.

    Never classified as an ordinary policy failure or treated as no-contact.
    """

    def __init__(
        self,
        *,
        env_idx: int,
        substep: int | str,
        error: str,
        seed: int | None = None,
        raw_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        self.env_idx = int(env_idx)
        self.substep = substep
        self.error = str(error)
        self.seed = int(seed) if seed is not None else None
        self.raw_evidence = dict(raw_evidence or {})
        super().__init__(
            f"Contact telemetry invalid (env_idx={self.env_idx}, seed={self.seed}, "
            f"substep={self.substep}): {self.error}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_idx": self.env_idx,
            "seed": self.seed,
            "substep": self.substep,
            "error": self.error,
            "raw_evidence": self.raw_evidence,
        }


def capture_contact_telemetry_evidence(
    *,
    binding_source: str,
    residual_n: float,
    tolerance_n: float,
    net_normal_force_w: Sequence[float] | np.ndarray,
    covered_partner_forces_w: Mapping[str, Sequence[float] | np.ndarray],
    cube_pose_local_7: Sequence[float] | np.ndarray | None = None,
    cube_vel_local_6: Sequence[float] | np.ndarray | None = None,
    q_12: Sequence[float] | np.ndarray | None = None,
    qd_12: Sequence[float] | np.ndarray | None = None,
    distractor_poses_local_7: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    near_alert_m: float = NEAR_CUBE_DISTRACTOR_ALERT_M,
) -> dict[str, Any]:
    """Assemble raw diagnostic evidence for an uncovered/inconsistent contact residual."""
    net = np.asarray(net_normal_force_w, dtype=np.float64).reshape(3)
    cov_sum = np.zeros(3, dtype=np.float64)
    nonzero_partners: dict[str, float] = {}
    for partner, vec_raw in covered_partner_forces_w.items():
        vec = np.asarray(vec_raw, dtype=np.float64).reshape(3)
        cov_sum += vec
        mag = float(np.linalg.norm(vec))
        if mag > 1e-6:
            nonzero_partners[str(partner)] = round(mag, 6)
    unexplained = net - cov_sum

    evidence: dict[str, Any] = {
        "binding_source": str(binding_source),
        "residual_n": float(residual_n),
        "tolerance_n": float(tolerance_n),
        "net_normal_force_w": [round(float(v), 6) for v in net],
        "covered_partner_sum_w": [round(float(v), 6) for v in cov_sum],
        "unexplained_force_w": [round(float(v), 6) for v in unexplained],
        "unexplained_norm_n": round(float(np.linalg.norm(unexplained)), 6),
        "nonzero_partner_forces_n": nonzero_partners,
    }
    cube_xyz: np.ndarray | None = None
    if cube_pose_local_7 is not None:
        cp = np.asarray(cube_pose_local_7, dtype=np.float64).reshape(7)
        cube_xyz = cp[:3]
        evidence["cube_pose_local_7"] = [round(float(v), 6) for v in cp]
    if cube_vel_local_6 is not None:
        cv = np.asarray(cube_vel_local_6, dtype=np.float64).reshape(6)
        evidence["cube_vel_local_6"] = [round(float(v), 6) for v in cv]
    if q_12 is not None:
        evidence["q_12"] = [round(float(v), 6) for v in np.asarray(q_12, dtype=np.float64).reshape(12)]
    if qd_12 is not None:
        evidence["qd_12"] = [round(float(v), 6) for v in np.asarray(qd_12, dtype=np.float64).reshape(12)]
    if cube_xyz is not None and distractor_poses_local_7:
        dists: list[tuple[str, float]] = []
        for slot, dp_raw in distractor_poses_local_7.items():
            dp = np.asarray(dp_raw, dtype=np.float64).reshape(7)
            dists.append((str(slot), float(np.linalg.norm(dp[:3] - cube_xyz))))
        dists.sort(key=lambda kv: kv[1])
        evidence["distractor_distances_to_cube_m"] = {k: round(d, 5) for k, d in dists}
        evidence["near_cube_distractors"] = [k for k, d in dists if d <= float(near_alert_m)]
    return evidence


def decode_contacts_with_raw_evidence(
    scene: Any,
    indices: Sequence[int],
    num_envs: int,
    substep_label: int | str,
    *,
    seeds_by_slot: Sequence[int | None] | None = None,
    contact_decoder_fn: Callable[..., dict[int, tuple[Any, Any, Any, Any]]] | None = None,
    raw_snapshot_fn: Callable[[int], Mapping[str, Any]] | None = None,
) -> dict[int, tuple[Any, Any, Any, Any]]:
    """Decode OVPhysX contact frames per slot, raising ``ContactTelemetryInvalidError`` with raw evidence."""
    decoder = contact_decoder_fn
    if decoder is None:
        from bimanual_so101.data.batched_factory import exact_contact_frames_batched_ov_physx

        decoder = exact_contact_frames_batched_ov_physx

    contact_map: dict[int, tuple[Any, Any, Any, Any]] = {}
    for ei in indices:
        env_i = int(ei)
        seed_val = (
            int(seeds_by_slot[env_i])
            if seeds_by_slot is not None and 0 <= env_i < len(seeds_by_slot) and seeds_by_slot[env_i] is not None
            else None
        )
        try:
            res = decoder(scene, [env_i], num_envs=int(num_envs))
            contact_map[env_i] = res[env_i]
        except RuntimeError as exc:
            msg = str(exc)
            if "Uncovered/inconsistent contact force" in msg or "contact" in msg.lower():
                raw_ev: dict[str, Any] = {"decoder_error": msg, "solver_telemetry_note": "ov_physx_no_mjwarp_substeps"}
                if raw_snapshot_fn is not None:
                    raw_ev.update(dict(raw_snapshot_fn(env_i)))
                raise ContactTelemetryInvalidError(
                    env_idx=env_i,
                    substep=substep_label,
                    error=msg,
                    seed=seed_val,
                    raw_evidence=raw_ev,
                ) from exc
            raise
    return contact_map


def build_safe_wave_commands(
    slots: Sequence[Any],
    num_envs: int,
    *,
    home_12: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, list[bool], list[int]]:
    """Draft replacement for ``batched_closed_loop.py:451-461`` avoiding ``np.zeros`` snaps.

    Active slots pop their next action; inactive/finished slots hold ``prev_cmd_12`` (or latest
    measured ``q_12``); never-active trailing padded slots hold ``home_12`` (``folded_home_v1``).
    """
    n = int(num_envs)
    home = np.asarray(FOLDED_HOME_12 if home_12 is None else home_12, dtype=np.float64).reshape(12)
    cmds_12 = np.tile(home[None, :], (n, 1))
    active_mask = [False] * n
    need_infer_indices: list[int] = []

    for st in slots:
        idx = int(st.slot_idx)
        if not (0 <= idx < n):
            raise IndexError(f"Slot index {idx} out of bounds for num_envs={n}")
        if st.active and st.action_queue:
            cmd = np.asarray(st.action_queue.popleft(), dtype=np.float64).reshape(12)
            st.prev_cmd_12 = cmd.astype(np.float32).copy()
            cmds_12[idx] = cmd
            active_mask[idx] = True
        else:
            prev_c = getattr(st, "prev_cmd_12", None)
            if prev_c is not None:
                cmds_12[idx] = np.asarray(prev_c, dtype=np.float64).reshape(12)
            elif getattr(st, "q_hist", None):
                cmds_12[idx] = np.asarray(st.q_hist[-1], dtype=np.float64).reshape(12)
            if st.active and not st.action_queue:
                need_infer_indices.append(idx)
    return cmds_12, active_mask, need_infer_indices


def _default_prestep_guard(
    q_tgt: np.ndarray,
    q_pre: np.ndarray,
    qd_pre: np.ndarray,
    grav: np.ndarray,
    *,
    limit_nm: float,
    kp: float,
    kd: float,
    substep_label: int | str,
    arm_idx: int,
) -> np.ndarray:
    from bimanual_so101.sim.solver_guards import check_prestep_total_torque_guard

    return check_prestep_total_torque_guard(
        q_tgt, q_pre, qd_pre, grav, limit_nm=limit_nm, kp=kp, kd=kd, substep_label=substep_label, arm_idx=arm_idx
    )


def _default_computed_vs_applied_guard(
    computed: np.ndarray,
    applied: np.ndarray,
    *,
    limit_nm: float,
    substep_label: int | str,
    arm_idx: int,
) -> tuple[float, float]:
    from bimanual_so101.sim.solver_guards import check_computed_vs_applied_guard

    return check_computed_vs_applied_guard(
        computed, applied, limit_nm=limit_nm, substep_label=substep_label, arm_idx=arm_idx
    )


def resolve_safe_step_targets_and_prestep_guards(
    *,
    l_targets_f64: np.ndarray,
    r_targets_f64: np.ndarray,
    l_q_cur: np.ndarray,
    r_q_cur: np.ndarray,
    l_qd_cur: np.ndarray,
    r_qd_cur: np.ndarray,
    l_grav: np.ndarray | None,
    r_grav: np.ndarray | None,
    sub_active: Sequence[int],
    substep_label: int | str,
    active_mask: Sequence[bool] | None = None,
    l_home_native: Sequence[float] | np.ndarray | None = None,
    r_home_native: Sequence[float] | np.ndarray | None = None,
    limit_nm: float = STRICT_EFFORT_LIMIT_NM,
    kp: float = EXPECTED_KP,
    kd: float = EXPECTED_KD,
    prestep_guard_fn: Callable[..., np.ndarray] | None = None,
) -> dict[str, Any]:
    """Validate active slots BEFORE writing actuator targets; hold safe poses for rejected/inactive slots.

    Never writes a rejected command into ``safe_l_targets`` / ``safe_r_targets``.
    Sets ``should_step_sim = False`` when ``remaining_active`` is empty so ``N=1`` matches
    standalone serial's raise-before-step behavior.
    """
    n_envs = int(l_targets_f64.shape[0])
    guard_fn = prestep_guard_fn if prestep_guard_fn is not None else _default_prestep_guard
    sub_set = {int(i) for i in sub_active}

    l_home = (
        np.asarray(l_home_native, dtype=np.float64).reshape(6)
        if l_home_native is not None
        else None
    )
    r_home = (
        np.asarray(r_home_native, dtype=np.float64).reshape(6)
        if r_home_native is not None
        else None
    )

    safe_l = np.asarray(l_q_cur, dtype=np.float64).copy()
    safe_r = np.asarray(r_q_cur, dtype=np.float64).copy()
    safe_le = np.zeros((n_envs, 6), dtype=np.float64)
    safe_re = np.zeros((n_envs, 6), dtype=np.float64)

    # Padded slots (active_mask False and never active) hold home pose; finished slots hold q_cur.
    if active_mask is not None:
        for i in range(n_envs):
            if not active_mask[i] and i not in sub_set:
                if l_home is not None and not np.isfinite(safe_l[i]).all():
                    safe_l[i] = l_home
                if r_home is not None and not np.isfinite(safe_r[i]).all():
                    safe_r[i] = r_home

    apply_grav = l_grav is not None and r_grav is not None
    prestep_failed: dict[int, tuple[str, Any]] = {}
    tau_max_by_slot = np.zeros((n_envs,), dtype=np.float64)
    remaining_active: list[int] = []

    for i in sorted(sub_set):
        slot_failed = False
        slot_tau_max = 0.0
        for arm_i, q_tgt, q_cur, qd_cur, g_all in (
            (0, l_targets_f64[i], l_q_cur[i], l_qd_cur[i], l_grav),
            (1, r_targets_f64[i], r_q_cur[i], r_qd_cur[i], r_grav),
        ):
            if apply_grav and g_all is not None:
                try:
                    tau_pre = guard_fn(
                        q_tgt,
                        q_cur,
                        qd_cur,
                        g_all[i],
                        limit_nm=float(limit_nm),
                        kp=float(kp),
                        kd=float(kd),
                        substep_label=substep_label,
                        arm_idx=arm_i,
                    )
                    slot_tau_max = max(slot_tau_max, float(np.max(np.abs(tau_pre))))
                except RuntimeError as exc:
                    f_key = getattr(exc, "failure_key", "total_torque_guard_prestep_exceeded")
                    f_det = getattr(exc, "detail", {"error": str(exc), "substep": substep_label, "arm": arm_i})
                    prestep_failed[i] = (str(f_key), dict(f_det))
                    slot_failed = True
                    break
        if slot_failed:
            # Explicitly hold safe current joint position with zero extra feedforward effort.
            safe_l[i] = np.asarray(l_q_cur[i], dtype=np.float64)
            safe_r[i] = np.asarray(r_q_cur[i], dtype=np.float64)
            safe_le[i] = 0.0
            safe_re[i] = 0.0
        else:
            safe_l[i] = np.asarray(l_targets_f64[i], dtype=np.float64)
            safe_r[i] = np.asarray(r_targets_f64[i], dtype=np.float64)
            if apply_grav and l_grav is not None and r_grav is not None:
                safe_le[i] = np.asarray(l_grav[i], dtype=np.float64)
                safe_re[i] = np.asarray(r_grav[i], dtype=np.float64)
            tau_max_by_slot[i] = slot_tau_max
            remaining_active.append(i)

    # For inactive/finished slots keep gravcomp only if finite and within limit, else hold w/ 0 effort.
    if apply_grav and l_grav is not None and r_grav is not None:
        for i in range(n_envs):
            if i in sub_set:
                continue
            lg_i = np.asarray(l_grav[i], dtype=np.float64)
            rg_i = np.asarray(r_grav[i], dtype=np.float64)
            if np.isfinite(lg_i).all() and float(np.max(np.abs(lg_i))) <= float(limit_nm):
                safe_le[i] = lg_i
            if np.isfinite(rg_i).all() and float(np.max(np.abs(rg_i))) <= float(limit_nm):
                safe_re[i] = rg_i

    return {
        "safe_l_targets": safe_l,
        "safe_r_targets": safe_r,
        "safe_l_efforts": safe_le,
        "safe_r_efforts": safe_re,
        "prestep_guard_failed": prestep_failed,
        "remaining_active": remaining_active,
        "tau_max_by_slot": tau_max_by_slot,
        "should_step_sim": len(remaining_active) > 0,
    }


def revert_computed_vs_applied_failures(
    *,
    safe_l_targets: np.ndarray,
    safe_r_targets: np.ndarray,
    safe_l_efforts: np.ndarray,
    safe_r_efforts: np.ndarray,
    l_q_cur: np.ndarray,
    r_q_cur: np.ndarray,
    l_computed: np.ndarray | None,
    r_computed: np.ndarray | None,
    l_applied: np.ndarray | None,
    r_applied: np.ndarray | None,
    remaining_active: Sequence[int],
    substep_label: int | str,
    limit_nm: float = STRICT_EFFORT_LIMIT_NM,
    ca_guard_fn: Callable[..., tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Check computed-vs-applied torques AFTER ``write_data_to_sim()`` and revert failed slots BEFORE stepping."""
    guard_fn = ca_guard_fn if ca_guard_fn is not None else _default_computed_vs_applied_guard
    out_l = np.asarray(safe_l_targets, dtype=np.float64).copy()
    out_r = np.asarray(safe_r_targets, dtype=np.float64).copy()
    out_le = np.asarray(safe_l_efforts, dtype=np.float64).copy()
    out_re = np.asarray(safe_r_efforts, dtype=np.float64).copy()
    ca_failed: dict[int, tuple[str, Any]] = {}
    still_active: list[int] = []

    for i in remaining_active:
        failed = False
        for arm_i, comp_all, app_all in (
            (0, l_computed, l_applied),
            (1, r_computed, r_applied),
        ):
            if comp_all is None or app_all is None:
                continue
            try:
                guard_fn(
                    np.asarray(comp_all[i], dtype=np.float64),
                    np.asarray(app_all[i], dtype=np.float64),
                    limit_nm=float(limit_nm),
                    substep_label=substep_label,
                    arm_idx=arm_i,
                )
            except RuntimeError as exc:
                f_key = getattr(exc, "failure_key", "total_torque_guard_prestep_exceeded")
                f_det = getattr(exc, "detail", {"error": str(exc), "substep": substep_label, "arm": arm_i})
                ca_failed[int(i)] = (str(f_key), dict(f_det))
                failed = True
                break
        if failed:
            out_l[int(i)] = np.asarray(l_q_cur[int(i)], dtype=np.float64)
            out_r[int(i)] = np.asarray(r_q_cur[int(i)], dtype=np.float64)
            out_le[int(i)] = 0.0
            out_re[int(i)] = 0.0
        else:
            still_active.append(int(i))

    return {
        "safe_l_targets": out_l,
        "safe_r_targets": out_r,
        "safe_l_efforts": out_le,
        "safe_r_efforts": out_re,
        "ca_guard_failed": ca_failed,
        "remaining_active": still_active,
        "needs_rewrite": len(ca_failed) > 0,
        "should_step_sim": len(still_active) > 0,
    }


def run_checked_reset_settle_substeps(
    *,
    num_envs: int,
    settle_ticks: int,
    l_home_native: np.ndarray,
    r_home_native: np.ndarray,
    read_state_fn: Callable[[], dict[str, Any]],
    write_targets_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None],
    step_sim_fn: Callable[[], None],
    check_contacts_fn: Callable[[Sequence[int], int], tuple[dict[int, Any], dict[int, tuple[str, Any]]]],
    limit_nm: float = STRICT_EFFORT_LIMIT_NM,
    kp: float = EXPECTED_KP,
    kd: float = EXPECTED_KD,
    prestep_guard_fn: Callable[..., np.ndarray] | None = None,
    ca_guard_fn: Callable[..., tuple[float, float]] | None = None,
    allow_sibling_continue_on_guard_failure: bool = True,
    active_real_slots: int | None = None,
) -> dict[str, Any]:
    """Run ``settle_ticks`` @ 60 Hz with full pre-step, computed-vs-applied, and contact checks.

    - ``ContactTelemetryInvalidError`` raised inside ``check_contacts_fn`` propagates immediately
      (fail-closed invalid run, never swallowed or misclassified as a guard failure).
    - Physical ``GuardViolation`` failures are returned explicitly in ``init_guard_errs`` (never
      discarded) and failing slots latch measured ``q_cur`` without writing rejected commands.
    - When ``allow_sibling_continue_on_guard_failure=False``, any failure on a real slot
      (``i < active_real_slots``) aborts the wave immediately before the next physics tick.
    """
    n_envs = int(num_envs)
    real_n = n_envs if active_real_slots is None else max(0, min(n_envs, int(active_real_slots)))
    l_tgt_home = np.tile(np.asarray(l_home_native, dtype=np.float64).reshape(1, 6), (n_envs, 1))
    r_tgt_home = np.tile(np.asarray(r_home_native, dtype=np.float64).reshape(1, 6), (n_envs, 1))
    hold_l = l_tgt_home.copy()
    hold_r = r_tgt_home.copy()
    init_guard_errs: dict[int, tuple[str, Any]] = {}
    ticks_executed = 0
    wave_aborted = False

    for settle_i in range(max(0, int(settle_ticks))):
        active = [i for i in range(n_envs) if i not in init_guard_errs]
        if not active:
            break
        st = read_state_fn()
        l_q_cur = np.asarray(st["l_q_cur"], dtype=np.float64)
        r_q_cur = np.asarray(st["r_q_cur"], dtype=np.float64)
        cand_l = hold_l.copy()
        cand_r = hold_r.copy()
        for i in active:
            cand_l[i] = l_tgt_home[i]
            cand_r[i] = r_tgt_home[i]
        pre = resolve_safe_step_targets_and_prestep_guards(
            l_targets_f64=cand_l,
            r_targets_f64=cand_r,
            l_q_cur=l_q_cur,
            r_q_cur=r_q_cur,
            l_qd_cur=np.asarray(st["l_qd_cur"], dtype=np.float64),
            r_qd_cur=np.asarray(st["r_qd_cur"], dtype=np.float64),
            l_grav=st.get("l_grav"),
            r_grav=st.get("r_grav"),
            sub_active=active,
            substep_label=f"settle_{settle_i}",
            active_mask=[i in active for i in range(n_envs)],
            l_home_native=l_home_native,
            r_home_native=r_home_native,
            limit_nm=limit_nm,
            kp=kp,
            kd=kd,
            prestep_guard_fn=prestep_guard_fn,
        )
        for i in pre["prestep_guard_failed"]:
            hold_l[int(i)] = l_q_cur[int(i)].copy()
            hold_r[int(i)] = r_q_cur[int(i)].copy()
        init_guard_errs.update(pre["prestep_guard_failed"])
        if any(int(i) < real_n for i in pre["prestep_guard_failed"]) and not allow_sibling_continue_on_guard_failure:
            wave_aborted = True
            break
        if not pre["should_step_sim"]:
            break
        safe_l = np.asarray(pre["safe_l_targets"], dtype=np.float64).copy()
        safe_r = np.asarray(pre["safe_r_targets"], dtype=np.float64).copy()
        for i in range(n_envs):
            if i in init_guard_errs:
                safe_l[i] = hold_l[i]
                safe_r[i] = hold_r[i]
        write_targets_fn(
            safe_l, safe_r, pre["safe_l_efforts"], pre["safe_r_efforts"]
        )
        post_w = read_state_fn()
        l_q_post = np.asarray(post_w["l_q_cur"], dtype=np.float64)
        r_q_post = np.asarray(post_w["r_q_cur"], dtype=np.float64)
        ca = revert_computed_vs_applied_failures(
            safe_l_targets=safe_l,
            safe_r_targets=safe_r,
            safe_l_efforts=pre["safe_l_efforts"],
            safe_r_efforts=pre["safe_r_efforts"],
            l_q_cur=l_q_post,
            r_q_cur=r_q_post,
            l_computed=post_w.get("l_computed"),
            r_computed=post_w.get("r_computed"),
            l_applied=post_w.get("l_applied"),
            r_applied=post_w.get("r_applied"),
            remaining_active=pre["remaining_active"],
            substep_label=f"settle_{settle_i}",
            limit_nm=limit_nm,
            ca_guard_fn=ca_guard_fn,
        )
        for i in ca["ca_guard_failed"]:
            hold_l[int(i)] = l_q_post[int(i)].copy()
            hold_r[int(i)] = r_q_post[int(i)].copy()
        init_guard_errs.update(ca["ca_guard_failed"])
        if any(int(i) < real_n for i in ca["ca_guard_failed"]) and not allow_sibling_continue_on_guard_failure:
            rev_l = np.asarray(ca["safe_l_targets"], dtype=np.float64).copy()
            rev_r = np.asarray(ca["safe_r_targets"], dtype=np.float64).copy()
            for j in pre["remaining_active"]:
                rev_l[int(j)] = l_q_post[int(j)].copy()
                rev_r[int(j)] = r_q_post[int(j)].copy()
            write_targets_fn(
                rev_l, rev_r, np.zeros((n_envs, 6), dtype=np.float64), np.zeros((n_envs, 6), dtype=np.float64)
            )
            wave_aborted = True
            break
        if ca["needs_rewrite"] and ca["should_step_sim"]:
            write_targets_fn(
                ca["safe_l_targets"], ca["safe_r_targets"], ca["safe_l_efforts"], ca["safe_r_efforts"]
            )
        if not ca["should_step_sim"]:
            break

        step_sim_fn()
        ticks_executed += 1
        # Propagates ContactTelemetryInvalidError directly; captures contact GuardViolations.
        _frames, c_errs = check_contacts_fn(ca["remaining_active"], settle_i)
        if c_errs:
            st_post = read_state_fn()
            lq_p = np.asarray(st_post["l_q_cur"], dtype=np.float64)
            rq_p = np.asarray(st_post["r_q_cur"], dtype=np.float64)
            for i in c_errs:
                hold_l[int(i)] = lq_p[int(i)].copy()
                hold_r[int(i)] = rq_p[int(i)].copy()
            init_guard_errs.update(c_errs)
            if any(int(i) < real_n for i in c_errs) and not allow_sibling_continue_on_guard_failure:
                wave_aborted = True
                break

    return {
        "ticks_executed": ticks_executed,
        "init_guard_errs": init_guard_errs,
        "all_slots_clean": len(init_guard_errs) == 0,
        "wave_aborted": wave_aborted,
        "hold_l_native": hold_l,
        "hold_r_native": hold_r,
    }


# Audited wrist-camera housing AABB in the gripper rigid link frame (meters).
WRIST_CAMERA_HOUSING_BBOX_MIN_G: tuple[float, float, float] = (
    -0.024192737343129232,
    0.023980171860666137,
    -0.061163728400836226,
)
WRIST_CAMERA_HOUSING_BBOX_MAX_G: tuple[float, float, float] = (
    0.019829817216165106,
    0.0840366741645228,
    -0.017617648012949773,
)


def wrist_cam_clearance_local(
    gripper_pose_w: np.ndarray,
    env_origins: np.ndarray,
    table_z_m: float = 0.0,
) -> np.ndarray:
    """Exact minimum env-local Z clearance [m] of wrist-camera housing AABB above table (pure NumPy)."""
    pose = np.asarray(gripper_pose_w, dtype=np.float64)
    origins = np.asarray(env_origins, dtype=np.float64)
    pos_w = pose[:, :3]
    qx, qy, qz, qw = pose[:, 3], pose[:, 4], pose[:, 5], pose[:, 6]
    rz = np.stack(
        (
            2.0 * (qx * qz - qw * qy),
            2.0 * (qy * qz + qw * qx),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ),
        axis=-1,
    )
    bmin = np.asarray(WRIST_CAMERA_HOUSING_BBOX_MIN_G, dtype=np.float64)
    bmax = np.asarray(WRIST_CAMERA_HOUSING_BBOX_MAX_G, dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    half = 0.5 * (bmax - bmin)
    z_local = (
        (pos_w[:, 2] - origins[:, 2])
        + np.sum(rz * center, axis=-1)
        - np.sum(np.abs(rz) * half, axis=-1)
        - float(table_z_m)
    )
    finite = np.isfinite(pose).all(axis=-1) & np.isfinite(origins).all(axis=-1)
    return np.where(finite, z_local, -1.0)
