"""Evaluation semantics, deterministic noise, torque guards, distractor closure, and clearance."""

from __future__ import annotations

import numpy as np
import pytest

from bimanual_so101.evaluation.contact_distractor_closure import verify_uncovered_force_against_distractors
from bimanual_so101.evaluation.eval_safety_guards import wrist_cam_clearance_local
from bimanual_so101.evaluation.eval_semantics import DualEvalTracker, derive_flow_seed
from bimanual_so101.evaluation.vram_guard import classify_eval_seed
from bimanual_so101.sim.solver_guards import (
    GuardViolation,
    check_computed_vs_applied_guard,
    check_prestep_total_torque_guard,
)


class _DummyEval:
    def __init__(self, *, rw: bool = False) -> None:
        self.failure: str | None = None
        self.success: bool = False
        self.flags = {"pickup": False, "lift": False, "handover": False, "placement": False}
        if rw:
            self.flags = {
                "pickup": False,
                "lift": False,
                "handover": False,
                "basket_settled": False,
                "retreat_bonus": False,
            }
        self._rw = rw

    def _fail(self, reason: str) -> None:
        if self.failure is None:
            self.failure = reason

    def report(self) -> dict:
        if self._rw:
            done = bool(self.flags["lift"] and self.flags["handover"] and self.flags["basket_settled"] and self.failure is None)
            return {
                "real_world_passed": done,
                "reset_verified": True,
                "final_contained_in_bin": done,
                "final_no_pad": done,
                "failure": self.failure,
                "stages": dict(self.flags),
            }
        return {"flags": dict(self.flags), "failure": self.failure}


def test_derive_flow_seed_is_deterministic_63bit() -> None:
    s1 = derive_flow_seed(0, "ep_5000", 0, 0)
    s2 = derive_flow_seed(0, "ep_5000", 0, 0)
    s3 = derive_flow_seed(0, "ep_5000", 0, 8)
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < (1 << 63)


def test_dual_eval_tracker_allows_strict_slip_in_rw_but_kills_both_on_torque_guard() -> None:
    tr = DualEvalTracker(strict_900_steps=900, strict_max_steps=1050, max_rw_steps=1650)
    st, rw = _DummyEval(rw=False), _DummyEval(rw=True)
    st.failure = "stable_grasp_slip"
    tr.record_substep(st, rw, control_tick=300)
    assert tr.strict_done is True
    assert tr.strict_passed is False
    assert tr.lane_done is False

    rw.flags.update({"pickup": True, "lift": True, "handover": True, "basket_settled": True, "retreat_bonus": True})
    assert tr.record_tick_complete(st, rw, steps_done=800) is True
    rep = tr.finalize(st, rw)
    assert rep["strict_passed"] is False
    assert rep["real_world_passed"] is True
    assert rep["retreat_bonus"] is True

    tr2 = DualEvalTracker()
    st2, rw2 = _DummyEval(rw=False), _DummyEval(rw=True)
    tr2.record_substep(st2, rw2, control_tick=120, guard_failure="total_torque_guard_prestep_exceeded")
    assert tr2.lane_done is True
    rep2 = tr2.finalize(st2, rw2)
    assert rep2["strict_passed"] is False
    assert rep2["real_world_passed"] is False
    assert rep2["guard_failure"] == "total_torque_guard_prestep_exceeded"


def test_torque_guards_and_distractor_closure() -> None:
    q = np.zeros(6)
    qd = np.zeros(6)
    grav = np.zeros(6)
    check_prestep_total_torque_guard(np.full(6, 0.1), q, qd, grav)
    with pytest.raises(GuardViolation, match="total_torque_guard_prestep_exceeded"):
        check_prestep_total_torque_guard(np.full(6, 0.25), q, qd, grav)
    check_computed_vs_applied_guard(np.full(6, 1.0), np.full(6, 1.0))
    with pytest.raises(GuardViolation):
        check_computed_vs_applied_guard(np.full(6, 1.0), np.full(6, 1.01))

    closed = verify_uncovered_force_against_distractors(
        binding_source="Left_Robot/gripper",
        net_normal_force_w=[1.0, 0.0, 0.5],
        covered_partner_forces_w={"Table": [0.0, 0.0, 0.5]},
        distractor_forces_w={"Distractor_4": [1.0, 0.0, 0.0]},
    )
    assert closed["classification"] == "proven_distractor_contact"
    assert closed["primary_distractor"] == "Distractor_4"

    bad = verify_uncovered_force_against_distractors(
        binding_source="Left_Robot/gripper",
        net_normal_force_w=[1.0, 0.0, 0.5],
        covered_partner_forces_w={"Table": [0.0, 0.0, 0.5]},
        distractor_forces_w={"Distractor_4": [0.2, 0.0, 0.0]},
    )
    assert bad["classification"] == "telemetry_invalid"


def test_wrist_cam_clearance_and_seed_classifier() -> None:
    pose = np.array([[0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0]])
    origins = np.zeros((1, 3))
    cl = wrist_cam_clearance_local(pose, origins, table_z_m=0.0)
    assert cl.shape == (1,) and cl[0] > 0.10

    assert classify_eval_seed(5000) == ("val_nominal_20", False)
    assert classify_eval_seed(5119) == ("val_random_20", True)
    assert classify_eval_seed(961100, allow_dev_splits=True) == ("dev8_nominal_4", False)
    assert classify_eval_seed(962001, allow_dev_splits=True) == ("dev4_random_2", True)
    with pytest.raises(ValueError):
        classify_eval_seed(9000)


def test_realworld_evaluator_and_runner_v4_1_seed_specs() -> None:
    from bimanual_so101.core.realworld_eval import RealWorldTaskEvaluator
    from bimanual_so101.evaluation.runner_v4_1 import _build_mixed_seed_specs

    limits = np.array(
        [
            [-1.92, 1.92],
            [-1.75, 1.75],
            [-1.69, 1.69],
            [-1.66, 1.66],
            [-2.74, 2.84],
            [-0.17, 1.75],
        ],
        dtype=np.float64,
    )
    rw = RealWorldTaskEvaluator(limits, set(), home_pose_preset="folded_home_v1")
    assert rw.flags["basket_settled"] is False
    assert rw.flags["retreat_bonus"] is False

    specs = _build_mixed_seed_specs([5000, 5100])
    assert len(specs) == 2
    assert specs[0]["split_name"] == "val_nominal_20" and specs[0]["randomized"] is False
    assert specs[1]["split_name"] == "val_random_20" and specs[1]["randomized"] is True
    for sp in specs:
        active = [pl for pl in sp["distractor_placements"] if pl.get("active", True)]
        assert len(active) == 4
