"""Fail-closed Gate 3 solver, torque, unmasked overflow, contact, and retention guards.

Pure NumPy/Python logic runs strictly on CPU without CUDA; Warp ring-buffer capture
allocates only when ``attach_to_mjwarp_backend(...)`` is explicitly invoked inside a
live ``launch_simulation(...)`` session.

Matches ``configs/overnight_stage_gates/replay_seed910000_clean_sequential_variants.py``
bit-for-bit on bitmasks, torque limits (``3.35 N*m``), and guard tolerances.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bimanual_so101.core.task_contract import NATIVE_ARM_JOINT_NAMES as SINGLE_ARM_JOINT_NAMES

EXPECTED_KP: float = 17.8
EXPECTED_KD: float = 0.60
TOTAL_TORQUE_LIMIT_NM: float = 3.35
COMPUTED_VS_APPLIED_TOL_NM: float = 1e-6
DEFAULT_CONTACT_CAPACITY: int = 4096
DEFAULT_CONSTRAINT_CAPACITY: int = 8192

# MJWarp OverflowType bits masked out by Isaac Lab's default logger.
OVERFLOW_ITERATIONS: int = 1 << 9
OVERFLOW_LS_ITERATIONS: int = 1 << 10
OVERFLOW_BADQACC: int = 1 << 12
OVERFLOW_IGNORED_BY_LAB: int = OVERFLOW_ITERATIONS | OVERFLOW_LS_ITERATIONS

_ROBOT_PRIMS: tuple[str, str] = ("Left_Robot", "Right_Robot")


class GuardViolation(RuntimeError):
    """Fail-closed guard violation carrying a structured failure key and detail payload."""

    def __init__(self, failure_key: str, detail: Mapping[str, Any]) -> None:
        self.failure_key = str(failure_key)
        self.detail = dict(detail)
        super().__init__(f"{self.failure_key}: {json.dumps(self.detail, default=str)}")


def classify_unmasked_overflow(mask: int) -> dict[str, Any]:
    """Split raw MJWarp overflow bitmask into capacity, ITERATIONS, LS_ITERATIONS, and BADQACC."""
    m = int(mask)
    cap_bits = m & ~OVERFLOW_IGNORED_BY_LAB
    return {
        "raw_mask": m,
        "capacity_bits": cap_bits,
        "iterations_hit": bool(m & OVERFLOW_ITERATIONS),
        "ls_iterations_hit": bool(m & OVERFLOW_LS_ITERATIONS),
        "badqacc_hit": bool(m & OVERFLOW_BADQACC),
        "any_non_zero": bool(m != 0),
    }


def check_prestep_total_torque_guard(
    q_tgt: Sequence[float] | np.ndarray,
    q_pre: Sequence[float] | np.ndarray,
    qd_pre: Sequence[float] | np.ndarray,
    gravity: Sequence[float] | np.ndarray,
    *,
    limit_nm: float = TOTAL_TORQUE_LIMIT_NM,
    kp: float = EXPECTED_KP,
    kd: float = EXPECTED_KD,
    substep_label: int | str = 0,
    arm_idx: int = 0,
) -> np.ndarray:
    """Reject BEFORE ``sim.step()`` if gravity or combined PD+gravcomp exceeds ``limit_nm``."""
    qt = np.asarray(q_tgt, dtype=np.float64)
    qp = np.asarray(q_pre, dtype=np.float64)
    qdp = np.asarray(qd_pre, dtype=np.float64)
    gv = np.asarray(gravity, dtype=np.float64)

    if not np.isfinite(gv).all():
        raise GuardViolation("gravity_non_finite", {"substep": substep_label, "arm": arm_idx, "gravity": gv.tolist()})
    grav_max = float(np.max(np.abs(gv)))
    if grav_max > float(limit_nm):
        raise GuardViolation(
            "total_torque_guard_prestep_exceeded",
            {
                "substep": substep_label,
                "arm": arm_idx,
                "reason": "gravity_gt_limit",
                "max_abs_gravity_nm": grav_max,
                "limit_nm": float(limit_nm),
            },
        )
    tau_total_pre = float(kp) * (qt - qp) - float(kd) * qdp + gv
    if not np.isfinite(tau_total_pre).all():
        raise GuardViolation(
            "total_torque_non_finite_prestep",
            {"substep": substep_label, "arm": arm_idx, "tau_total_pre": tau_total_pre.tolist()},
        )
    max_pre_arm = float(np.max(np.abs(tau_total_pre)))
    if max_pre_arm > float(limit_nm):
        raise GuardViolation(
            "total_torque_guard_prestep_exceeded",
            {
                "substep": substep_label,
                "arm": arm_idx,
                "reason": "pd_plus_grav_prestep_gt_limit",
                "max_abs_nm": max_pre_arm,
                "limit_nm": float(limit_nm),
                "tau_total_pre_nm": tau_total_pre.tolist(),
                "gravity_nm": gv.tolist(),
            },
        )
    return tau_total_pre


def check_computed_vs_applied_guard(
    computed: Sequence[float] | np.ndarray,
    applied: Sequence[float] | np.ndarray,
    *,
    limit_nm: float = TOTAL_TORQUE_LIMIT_NM,
    tol_nm: float = COMPUTED_VS_APPLIED_TOL_NM,
    substep_label: int | str = 0,
    arm_idx: int = 0,
) -> tuple[float, float]:
    """Reject BEFORE ``sim.step()`` if ``computed_torque`` exceeds limit or diverges from ``applied_torque``."""
    ct = np.asarray(computed, dtype=np.float64)
    ap = np.asarray(applied, dtype=np.float64)
    if not (np.isfinite(ct).all() and np.isfinite(ap).all()):
        raise GuardViolation(
            "total_torque_non_finite_prestep",
            {"substep": substep_label, "arm": arm_idx, "reason": "computed_or_applied_non_finite"},
        )
    ct_max = float(np.max(np.abs(ct)))
    ca_diff = float(np.max(np.abs(ct - ap)))
    if ct_max > float(limit_nm):
        raise GuardViolation(
            "total_torque_guard_prestep_exceeded",
            {
                "substep": substep_label,
                "arm": arm_idx,
                "reason": "computed_torque_gt_limit",
                "max_abs_nm": ct_max,
                "limit_nm": float(limit_nm),
                "computed_torque_nm": ct.tolist(),
            },
        )
    if ca_diff > float(tol_nm):
        raise GuardViolation(
            "total_torque_guard_prestep_exceeded",
            {
                "substep": substep_label,
                "arm": arm_idx,
                "reason": f"computed_minus_applied_gt_{tol_nm}",
                "diff_nm": ca_diff,
                "tol_nm": float(tol_nm),
            },
        )
    return ct_max, ca_diff


def check_poststep_solver_torque_guard(
    qfrc_actuator: Sequence[float] | np.ndarray,
    qfrc_applied: Sequence[float] | np.ndarray,
    *,
    limit_nm: float = TOTAL_TORQUE_LIMIT_NM,
    substep_label: int | str = 0,
    internal_substep_idx: int = 0,
) -> tuple[float, int]:
    """Reject if combined MJWarp ``|qfrc_actuator + qfrc_applied|`` exceeds ``limit_nm`` on any DOF."""
    qa = np.asarray(qfrc_actuator, dtype=np.float64)
    qf = np.asarray(qfrc_applied, dtype=np.float64)
    if not (np.isfinite(qa).all() and np.isfinite(qf).all()):
        raise GuardViolation(
            "total_torque_non_finite_solver",
            {"substep": substep_label, "internal_substep_idx": internal_substep_idx},
        )
    tot = np.abs(qa + qf)
    worst_j = int(np.argmax(tot))
    max_abs = float(tot[worst_j])
    if max_abs > float(limit_nm):
        raise GuardViolation(
            "total_torque_guard_solver_exceeded",
            {
                "substep": substep_label,
                "internal_substep_idx": internal_substep_idx,
                "joint": worst_j,
                "max_abs_nm": max_abs,
                "limit_nm": float(limit_nm),
                "qfrc_actuator_12": qa.tolist(),
                "qfrc_applied_12": qf.tolist(),
            },
        )
    return max_abs, worst_j


def check_qfrc_applied_vs_gravity_guard(
    qfrc_applied_12: Sequence[float] | np.ndarray,
    sent_gravity_12: Sequence[float] | np.ndarray,
    *,
    tol_nm: float = 1e-3,
    substep_label: int | str = 0,
) -> float:
    """Reject if solver ``qfrc_applied`` deviates from sent live gravity compensation."""
    qa = np.asarray(qfrc_applied_12, dtype=np.float64)
    sg = np.asarray(sent_gravity_12, dtype=np.float64)
    if qa.shape != (12,) or sg.shape != (12,) or not (np.isfinite(qa).all() and np.isfinite(sg).all()):
        raise GuardViolation(
            "qfrc_applied_non_finite_or_shape",
            {"substep": substep_label, "qfrc_shape": list(qa.shape), "sent_shape": list(sg.shape)},
        )
    diff = float(np.max(np.abs(qa - sg)))
    if diff > float(tol_nm):
        raise GuardViolation(
            "qfrc_applied_mismatch",
            {
                "substep": substep_label,
                "max_abs_diff_nm": diff,
                "tol_nm": float(tol_nm),
                "sent_gravity_12": sg.tolist(),
                "qfrc_applied_12": qa.tolist(),
            },
        )
    return diff


def check_contact_closure_and_retention_guard(
    pads_2x2: np.ndarray,
    environment_6: np.ndarray,
    residuals: Mapping[str, float] | Sequence[float] | None,
    *,
    bilateral_force_n: float = 0.05,
    prev_bilateral: tuple[bool, bool] | None = None,
    cube_z_m: float | None = None,
    prev_cube_z_m: float | None = None,
    drop_z_threshold_m: float = 0.025,
    elevated_z_m: float = 0.045,
    substep_label: int | str = 0,
    fail_on_retention_drop: bool = True,
) -> dict[str, Any]:
    """Validate finite contact shapes/residuals and detect abrupt elevated bilateral grasp drop."""
    pads = np.asarray(pads_2x2, dtype=np.float64)
    env_load = np.asarray(environment_6, dtype=np.float64)
    if pads.shape != (2, 2) or not np.isfinite(pads).all():
        raise GuardViolation(
            "contact_pads_invalid",
            {"substep": substep_label, "shape": list(pads.shape), "finite": bool(np.isfinite(pads).all())},
        )
    if env_load.shape != (6,) or not np.isfinite(env_load).all():
        raise GuardViolation(
            "contact_environment_invalid",
            {"substep": substep_label, "shape": list(env_load.shape), "finite": bool(np.isfinite(env_load).all())},
        )
    if residuals is None:
        raise GuardViolation("contact_residuals_missing", {"substep": substep_label})
    if isinstance(residuals, Mapping):
        if len(residuals) == 0:
            raise GuardViolation("contact_residuals_missing", {"substep": substep_label})
        res_vals = np.asarray([float(v) for v in residuals.values()], dtype=np.float64)
    else:
        res_vals = np.asarray(residuals, dtype=np.float64).reshape(-1)
        if res_vals.size == 0:
            raise GuardViolation("contact_residuals_missing", {"substep": substep_label})
    if not np.isfinite(res_vals).all():
        raise GuardViolation("contact_residuals_non_finite", {"substep": substep_label})

    left_bi = bool(pads[0, 0] >= float(bilateral_force_n) and pads[0, 1] >= float(bilateral_force_n))
    right_bi = bool(pads[1, 0] >= float(bilateral_force_n) and pads[1, 1] >= float(bilateral_force_n))
    max_residual = float(np.max(np.abs(res_vals)))

    retention_drop = False
    if (
        prev_bilateral is not None
        and cube_z_m is not None
        and prev_cube_z_m is not None
        and (prev_bilateral[0] or prev_bilateral[1])
        and not (left_bi or right_bi)
        and float(prev_cube_z_m) >= float(elevated_z_m)
    ):
        all_pads_zero = bool(np.max(np.abs(pads)) < 1e-6)
        cube_drop = float(prev_cube_z_m) - float(cube_z_m)
        if all_pads_zero and cube_drop > float(drop_z_threshold_m):
            retention_drop = True
            if fail_on_retention_drop:
                raise GuardViolation(
                    "grasp_retention_drop",
                    {
                        "substep": substep_label,
                        "prev_bilateral": list(prev_bilateral),
                        "curr_pads_2x2": pads.tolist(),
                        "prev_cube_z_m": float(prev_cube_z_m),
                        "cube_z_m": float(cube_z_m),
                        "cube_drop_m": cube_drop,
                        "drop_z_threshold_m": float(drop_z_threshold_m),
                    },
                )

    return {
        "left_bilateral": left_bi,
        "right_bilateral": right_bi,
        "max_residual_n": max_residual,
        "retention_drop": retention_drop,
    }


def discover_mjwarp_arm_dofs(backend: Any) -> dict[str, Any]:
    """Resolve the 12 canonical ``(Left_Robot, Right_Robot) x SINGLE_ARM_JOINT_NAMES`` DOF indices."""
    nm = backend.model
    labels = list(getattr(nm, "joint_label", []))
    dof_start_arr = np.asarray(nm.joint_qd_start.numpy(), dtype=np.int64)
    solver = backend.solver
    to_mjc_dof: np.ndarray | None = None
    if hasattr(solver, "mjc_dof_to_newton_dof"):
        mjc_to_n = np.asarray(solver.mjc_dof_to_newton_dof.numpy(), dtype=np.int64)
        if mjc_to_n.ndim == 2:
            mjc_to_n = mjc_to_n[0]
        inv = np.full(int(np.max(mjc_to_n)) + 1, -1, dtype=np.int64)
        for m_idx, n_idx in enumerate(mjc_to_n):
            if n_idx >= 0:
                inv[int(n_idx)] = int(m_idx)
        to_mjc_dof = inv
    elif hasattr(solver, "newton_to_mjc_dof"):
        to_mjc_dof = np.asarray(solver.newton_to_mjc_dof.numpy(), dtype=np.int64)

    newton_dofs: list[int] = []
    mjc_dofs: list[int] = []
    matched_labels: list[str] = []
    for robot in _ROBOT_PRIMS:
        for jname in SINGLE_ARM_JOINT_NAMES:
            matches = [
                idx
                for idx, lbl in enumerate(labels)
                if lbl.endswith(f"/{robot}/joints/{jname}")
                or lbl.endswith(f"/{robot}/{jname}")
                or lbl == f"{robot}/{jname}"
            ]
            if len(matches) != 1:
                raise RuntimeError(f"Expected unique DOF match for {robot}/{jname}, got {matches} from labels")
            j_idx = matches[0]
            nd = int(dof_start_arr[j_idx])
            newton_dofs.append(nd)
            mjc_dofs.append(int(to_mjc_dof[nd]) if to_mjc_dof is not None else nd)
            matched_labels.append(labels[j_idx])
    return {
        "labels": matched_labels,
        "newton_dofs": newton_dofs,
        "mjc_dofs": mjc_dofs,
    }


class UnmaskedSubstepTelemetry:
    """Capture-safe per-substep unmasked MJWarp overflow & solver force telemetry + CPU test ingest.

    In live GPU execution, ``attach_to_mjwarp_backend(...)`` registers a
    ``post_solver_substep_callback`` performing ONLY ``wp.copy(...)`` into pre-allocated
    ring buffers (safe inside CUDA graphs). In CPU unit tests, call
    ``ingest_substep_snapshot(...)`` directly to exercise every fail-closed path.
    """

    def __init__(self, *, num_substeps: int = 1) -> None:
        if int(num_substeps) < 1:
            raise ValueError(f"num_substeps must be >= 1, got {num_substeps}")
        self.num_substeps = int(num_substeps)
        self._attached_backend: Any = None
        self._callback: Any = None
        self._mjc_dofs_np: np.ndarray | None = None
        self._warp_bufs: dict[str, Any] | None = None
        self._cap_slot: list[int] = [0]
        self._cpu_slots: list[dict[str, Any] | None] = [None] * self.num_substeps
        self.stats: dict[str, Any] = {
            "unmasked_overflow_bits_or_all": 0,
            "capacity_overflow_bits_or": 0,
            "iterations_overflow_substeps": [],
            "ls_iterations_overflow_substeps": [],
            "badqacc_overflow_substeps": [],
            "solver_niter_max": 0,
            "max_solver_total_torque_nm": 0.0,
            "max_solver_total_torque_substep": None,
            "max_solver_total_torque_joint": -1,
            "max_qfrc_applied_minus_sent_gravity_nm": 0.0,
        }

    def attach_to_mjwarp_backend(
        self,
        backend: Any,
        *,
        mjc_dofs: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Attach capture-safe ``wp.copy(...)`` callback onto an active MJWarp backend."""
        import warp as wp

        solver = backend.solver
        mjd = solver.mjw_data
        if mjc_dofs is None:
            dof_info = discover_mjwarp_arm_dofs(backend)
            dofs = list(dof_info["mjc_dofs"])
        else:
            dofs = [int(x) for x in mjc_dofs]
        if len(dofs) != 12:
            raise ValueError(f"Expected 12 canonical MJWarp DOFs, got {len(dofs)}")
        self._mjc_dofs_np = np.asarray(dofs, dtype=np.int64)

        bufs: dict[str, list[Any]] = {
            "ov": [wp.zeros_like(mjd.overflow) for _ in range(self.num_substeps)],
            "niter": [wp.zeros_like(mjd.solver_niter) for _ in range(self.num_substeps)],
            "qapp": [wp.zeros_like(mjd.qfrc_applied) for _ in range(self.num_substeps)],
            "qact": [wp.zeros_like(mjd.qfrc_actuator) for _ in range(self.num_substeps)],
            "qpas": [wp.zeros_like(mjd.qfrc_passive) for _ in range(self.num_substeps)],
            "qcon": [wp.zeros_like(mjd.qfrc_constraint) for _ in range(self.num_substeps)],
            "qbia": [wp.zeros_like(mjd.qfrc_bias) for _ in range(self.num_substeps)],
        }
        obs_ov_bufs: list[Any] = []
        bufs["obs_ov"] = obs_ov_bufs
        self._warp_bufs = bufs

        def _post_solver_substep_cb(contacts: Any, step_observables: Any, state_out: Any, dt: float) -> None:
            slot = self._cap_slot[0] % self.num_substeps
            self._cap_slot[0] += 1
            wp.copy(bufs["ov"][slot], mjd.overflow)
            obs_ov = getattr(step_observables, "overflow", None) if step_observables is not None else None
            if obs_ov is not None:
                if len(obs_ov_bufs) == 0:
                    for _ in range(self.num_substeps):
                        obs_ov_bufs.append(wp.zeros_like(obs_ov))
                wp.copy(obs_ov_bufs[slot], obs_ov)
            wp.copy(bufs["niter"][slot], mjd.solver_niter)
            wp.copy(bufs["qapp"][slot], mjd.qfrc_applied)
            wp.copy(bufs["qact"][slot], mjd.qfrc_actuator)
            wp.copy(bufs["qpas"][slot], mjd.qfrc_passive)
            wp.copy(bufs["qcon"][slot], mjd.qfrc_constraint)
            wp.copy(bufs["qbia"][slot], mjd.qfrc_bias)

        self._callback = _post_solver_substep_cb
        self._attached_backend = backend
        backend.post_solver_substep_callbacks.append(_post_solver_substep_cb)
        return {"attached": True, "num_substeps": self.num_substeps, "mjc_dofs": dofs}

    def detach(self) -> None:
        if self._attached_backend is not None and self._callback is not None:
            cbs = getattr(self._attached_backend, "post_solver_substep_callbacks", [])
            if self._callback in cbs:
                cbs.remove(self._callback)
        self._attached_backend = None
        self._callback = None

    def reset_step_buffers(self) -> None:
        self._cap_slot[0] = 0
        self._cpu_slots = [None] * self.num_substeps
        if self._warp_bufs is not None:
            for slot in range(self.num_substeps):
                self._warp_bufs["ov"][slot].zero_()
                self._warp_bufs["niter"][slot].zero_()
                if self._warp_bufs["obs_ov"]:
                    self._warp_bufs["obs_ov"][slot].zero_()

    def ingest_substep_snapshot(
        self,
        slot: int,
        *,
        overflow_mask: int,
        solver_niter: int,
        qfrc_applied_12: Sequence[float] | np.ndarray,
        qfrc_actuator_12: Sequence[float] | np.ndarray,
        qfrc_passive_12: Sequence[float] | np.ndarray | None = None,
        qfrc_constraint_12: Sequence[float] | np.ndarray | None = None,
        qfrc_bias_12: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        """CPU-testable substep telemetry ingest (bypasses Warp buffers)."""
        idx = int(slot)
        if not (0 <= idx < self.num_substeps):
            raise IndexError(f"slot {idx} out of range [0, {self.num_substeps})")
        zeros12 = np.zeros(12, dtype=np.float64)
        self._cpu_slots[idx] = {
            "ov": int(overflow_mask),
            "niter": int(solver_niter),
            "qapp": np.asarray(qfrc_applied_12, dtype=np.float64).reshape(12),
            "qact": np.asarray(qfrc_actuator_12, dtype=np.float64).reshape(12),
            "qpas": (
                zeros12.copy() if qfrc_passive_12 is None else np.asarray(qfrc_passive_12, dtype=np.float64).reshape(12)
            ),
            "qcon": (
                zeros12.copy()
                if qfrc_constraint_12 is None
                else np.asarray(qfrc_constraint_12, dtype=np.float64).reshape(12)
            ),
            "qbia": zeros12.copy() if qfrc_bias_12 is None else np.asarray(qfrc_bias_12, dtype=np.float64).reshape(12),
        }

    def harvest_and_enforce(
        self,
        substep_label: int | str,
        *,
        sent_gravity_12: Sequence[float] | np.ndarray | None = None,
        limit_nm: float = TOTAL_TORQUE_LIMIT_NM,
        gravity_tol_nm: float = 1e-3,
        check_gravity_match: bool = True,
        fail_on_overflow: bool = True,
    ) -> dict[str, Any]:
        """Harvest every internal substep, enforce solver torque/gravcomp/overflow guards."""
        ov_or = 0
        niter_max = 0
        last_qapp = np.zeros(12, dtype=np.float64)
        last_qact = np.zeros(12, dtype=np.float64)
        last_qpas = np.zeros(12, dtype=np.float64)
        last_qcon = np.zeros(12, dtype=np.float64)
        last_qbia = np.zeros(12, dtype=np.float64)
        found_any = False

        for slot in range(self.num_substeps):
            if self._warp_bufs is not None and self._mjc_dofs_np is not None:
                found_any = True
                raw_ov = int(np.bitwise_or.reduce(np.asarray(self._warp_bufs["ov"][slot].numpy(), dtype=np.int64)))
                if self._warp_bufs["obs_ov"]:
                    raw_ov |= int(
                        np.bitwise_or.reduce(np.asarray(self._warp_bufs["obs_ov"][slot].numpy(), dtype=np.int64))
                    )
                niter = int(np.max(np.asarray(self._warp_bufs["niter"][slot].numpy(), dtype=np.int64)))
                dofs = self._mjc_dofs_np
                q_app = np.asarray(self._warp_bufs["qapp"][slot].numpy(), dtype=np.float64)[0, dofs]
                q_act = np.asarray(self._warp_bufs["qact"][slot].numpy(), dtype=np.float64)[0, dofs]
                q_pas = np.asarray(self._warp_bufs["qpas"][slot].numpy(), dtype=np.float64)[0, dofs]
                q_con = np.asarray(self._warp_bufs["qcon"][slot].numpy(), dtype=np.float64)[0, dofs]
                q_bia = np.asarray(self._warp_bufs["qbia"][slot].numpy(), dtype=np.float64)[0, dofs]
            elif self._cpu_slots[slot] is not None:
                found_any = True
                snap = self._cpu_slots[slot]
                assert snap is not None
                raw_ov = int(snap["ov"])
                niter = int(snap["niter"])
                q_app = snap["qapp"]
                q_act = snap["qact"]
                q_pas = snap["qpas"]
                q_con = snap["qcon"]
                q_bia = snap["qbia"]
            else:
                continue

            tot_max, tot_j = check_poststep_solver_torque_guard(
                q_act,
                q_app,
                limit_nm=limit_nm,
                substep_label=substep_label,
                internal_substep_idx=slot,
            )
            ov_or |= raw_ov
            niter_max = max(niter_max, niter)
            if tot_max >= self.stats["max_solver_total_torque_nm"]:
                self.stats["max_solver_total_torque_nm"] = tot_max
                self.stats["max_solver_total_torque_substep"] = substep_label
                self.stats["max_solver_total_torque_joint"] = tot_j
            last_qapp = q_app.copy()
            last_qact = q_act.copy()
            last_qpas = q_pas.copy()
            last_qcon = q_con.copy()
            last_qbia = q_bia.copy()

        cls = classify_unmasked_overflow(ov_or)
        self.stats["unmasked_overflow_bits_or_all"] |= cls["raw_mask"]
        self.stats["capacity_overflow_bits_or"] |= cls["capacity_bits"]
        self.stats["solver_niter_max"] = max(self.stats["solver_niter_max"], niter_max)
        if cls["iterations_hit"]:
            self.stats["iterations_overflow_substeps"].append(substep_label)
        if cls["ls_iterations_hit"]:
            self.stats["ls_iterations_overflow_substeps"].append(substep_label)
        if cls["badqacc_hit"]:
            self.stats["badqacc_overflow_substeps"].append(substep_label)

        if found_any and check_gravity_match and sent_gravity_12 is not None:
            gdiff = check_qfrc_applied_vs_gravity_guard(
                last_qapp,
                sent_gravity_12,
                tol_nm=gravity_tol_nm,
                substep_label=substep_label,
            )
            self.stats["max_qfrc_applied_minus_sent_gravity_nm"] = max(
                self.stats["max_qfrc_applied_minus_sent_gravity_nm"], gdiff
            )

        if fail_on_overflow and cls["any_non_zero"]:
            raise GuardViolation(
                "unmasked_solver_overflow",
                {
                    "substep": substep_label,
                    "raw_mask": cls["raw_mask"],
                    "hex_mask": hex(cls["raw_mask"]),
                    "capacity_bits": cls["capacity_bits"],
                    "iterations_hit": cls["iterations_hit"],
                    "ls_iterations_hit": cls["ls_iterations_hit"],
                    "badqacc_hit": cls["badqacc_hit"],
                    "solver_niter_max": niter_max,
                },
            )

        return {
            "found_any": found_any,
            "overflow": cls,
            "solver_niter_max": niter_max,
            "last_qfrc_applied": last_qapp,
            "last_qfrc_actuator": last_qact,
            "last_qfrc_passive": last_qpas,
            "last_qfrc_constraint": last_qcon,
            "last_qfrc_bias": last_qbia,
        }


__all__ = [
    "COMPUTED_VS_APPLIED_TOL_NM",
    "DEFAULT_CONSTRAINT_CAPACITY",
    "DEFAULT_CONTACT_CAPACITY",
    "EXPECTED_KD",
    "EXPECTED_KP",
    "GuardViolation",
    "OVERFLOW_BADQACC",
    "OVERFLOW_IGNORED_BY_LAB",
    "OVERFLOW_ITERATIONS",
    "OVERFLOW_LS_ITERATIONS",
    "TOTAL_TORQUE_LIMIT_NM",
    "UnmaskedSubstepTelemetry",
    "check_computed_vs_applied_guard",
    "check_contact_closure_and_retention_guard",
    "check_poststep_solver_torque_guard",
    "check_prestep_total_torque_guard",
    "check_qfrc_applied_vs_gravity_guard",
    "classify_unmasked_overflow",
    "discover_mjwarp_arm_dofs",
]
