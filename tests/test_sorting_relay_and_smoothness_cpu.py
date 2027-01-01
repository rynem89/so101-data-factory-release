"""Pure-CPU regression tests for sorting supported-relay evaluator wiring & GreenCube smoothness."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from bimanual_so101.data.multicolor_relay_runtime import verify_supported_relay_prefix
from bimanual_so101.factory.contracts import canonical_so101_embodiment
from bimanual_so101.factory.evaluators_multicolor_sort import MulticolorCubeSortTaskEvaluator
from bimanual_so101.factory.tasks import multicolor_cube_sort as mcs

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_batched_factory_wires_supported_relay_true_for_sorting() -> None:
    src = (REPO_ROOT / "src/bimanual_so101/data/batched_factory.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "MulticolorCubeSortTaskEvaluator":
            kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
            hits.append(kw)
    assert len(hits) == 1
    assert "supported_relay" in hits[0]
    val = hits[0]["supported_relay"]
    assert isinstance(val, ast.Constant) and val.value is True, (
        "MulticolorCubeSortTaskEvaluator must receive supported_relay=True whenever _sort_relays runs"
    )


def test_supported_relay_evaluator_success_contract() -> None:
    limits = np.tile(np.array([[-3.14, 3.14]], dtype=np.float64), (2, 6, 1))
    ev = MulticolorCubeSortTaskEvaluator(limits, set(), supported_relay=True)
    ev.reset_verified = True
    ev.failure = None
    assert "supported_cross_arm_relay_verified" in ev.flags
    assert ev.success is False

    for k in list(ev.flags):
        if k != "cross_arm_handover_verified":
            ev.flags[k] = True
    assert ev.flags["cross_arm_handover_verified"] is False
    assert ev.success is True
    assert ev.summary()["route_contract"] == "supported_table_relay_dynamic_retention_edge_v8"
    assert ev.summary()["supported_cross_arm_relay_verified"] is True

    # If supported_cross_arm_relay_verified is False, success MUST remain False!
    ev.flags["supported_cross_arm_relay_verified"] = False
    assert ev.success is False


def test_sorting_greencube_staged_jaw_close_and_tucked_carry_settle(tmp_path: Path) -> None:
    emb = canonical_so101_embodiment()
    spec = mcs.build_multicolor_cube_sort_task_spec()
    gen = mcs.MulticolorCubeSortGenerator()
    overrides = {
        "color_to_bin": {"RedCube": "BinCenter", "BlueCube": "BinRight", "GreenCube": "BinLeft"},
        "relay_direction": "R->L",
    }

    # Test representative FAR (997300) and NEAR (997302) seeds
    for seed in (997300, 997302):
        ep = gen.plan_episode(spec, emb, seed, scene_overrides=overrides)
        assert ep.cpu_gates_passed is True
        assert ep.eligible is True
        assert ep.num_steps <= 2200

        ev = ep.phase_events
        traj = ep.joint_targets_12d
        pp = int(ev["pre_pick_GreenCube"])
        gl = int(ev["grasp_locked_GreenCube"])
        lt = int(ev["lifted_GreenCube"])
        ho = int(ev["handover_0_arrival"])

        assert max(ev["released_RedCube"], ev["released_BlueCube"]) < pp < gl < lt < ho
        # Staged right-jaw closure <= 0.012 rad/tick (0.24 rad/s << CAP_QD_JAW=0.969 rad/s)
        assert float(np.max(np.abs(np.diff(traj[pp : lt + 1, 11])))) <= 0.012 + 1e-6
        # Smooth loaded lift + retract <= 0.0135 rad/tick
        assert float(np.max(np.abs(np.diff(traj[gl : lt + 1, 6:11], axis=0)))) <= 0.0135 + 1e-6
        # Tucked carry pose _Q_H1_R_VIA with >= 24-tick calm settle dwell before lifted_GreenCube
        assert float(np.max(np.abs(traj[lt, 6:11] - mcs._Q_H1_R_VIA))) <= 1e-5
        assert float(np.max(np.abs(np.diff(traj[lt - 23 : lt + 1, :], axis=0)))) <= 1e-6

        # verify_supported_relay_prefix must pass cleanly
        jp = tmp_path / f"plan_{seed}.json"
        npzp = tmp_path / f"plan_{seed}.npz"
        np.savez_compressed(npzp, joint_targets_12d=traj)
        jp.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "task_id": ep.task_id,
                    "generator_id": ep.generator_id,
                    "cpu_gates_passed": ep.cpu_gates_passed,
                    "eligible": ep.eligible,
                    "gpu_touched": False,
                    "num_steps": ep.num_steps,
                    "scene_params": ep.scene_params,
                    "applied_overrides": ep.applied_overrides,
                    "phase_events": ev,
                }
            ),
            encoding="utf-8",
        )
        verify_supported_relay_prefix({"seed": seed, "json_path": str(jp), "npz_path": str(npzp)}, traj=traj)
