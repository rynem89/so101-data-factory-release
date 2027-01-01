"""Pure-CPU regression tests for sorting supported-relay evaluator wiring & GreenCube smoothness."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from bimanual_so101.data.multicolor_relay_runtime import (
    CAP_QD_ARM,
    CAP_QD_JAW,
    CAP_V,
    CAP_W,
    EDGE_TILT_DEG,
    donor_from_boundary,
    obstacle,
    pose,
    verify_supported_relay_prefix,
)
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


def test_sorting_guard_constants_untouched() -> None:
    assert CAP_QD_JAW == 0.969
    assert CAP_QD_ARM == 0.447
    assert CAP_V == 0.157
    assert CAP_W == 3.0
    assert EDGE_TILT_DEG == 1.5


def test_sorting_10seed_boundary_jaw_and_edge_contact_ik_cpu(tmp_path: Path) -> None:
    from scipy.spatial.transform import Rotation

    emb = canonical_so101_embodiment()
    spec = mcs.build_multicolor_cube_sort_task_spec()
    gen = mcs.MulticolorCubeSortGenerator()
    overrides = {
        "color_to_bin": {"RedCube": "BinCenter", "BlueCube": "BinRight", "GreenCube": "BinLeft"},
        "relay_direction": "R->L",
    }

    far_jaws: list[float] = []
    near_jaws: list[float] = []
    for seed in range(997300, 997310):
        ep = gen.plan_episode(spec, emb, seed, scene_overrides=overrides)
        assert ep.cpu_gates_passed is True
        assert ep.eligible is True
        traj = ep.joint_targets_12d
        ev = ep.phase_events
        lt = int(ev["lifted_GreenCube"])

        # Prefix verification must pass for all 10 seeds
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

        jaw = float(traj[lt, 11])
        assert 0.3510 <= jaw <= 0.3550
        gc_x = float(ep.scene_params["target_cubes_init_xyzw"]["GreenCube"][0])
        is_far = gc_x > 0.35
        (far_jaws if is_far else near_jaws).append(jaw)

        # Build simulated boundary `rel` matching measured v3 FAR (-90 deg yaw, ~2.2 deg tilt)
        # or NEAR (180 deg yaw, ~9 deg pitch) grasp frames.
        rel = np.eye(4, dtype=float)
        if is_far:
            rel[:3, :3] = Rotation.from_euler("xyz", [-177.8, 0.2, -90.0], degrees=True).as_matrix()
            rel[:3, 3] = [0.0008, 0.0001, 0.0070]
        else:
            rel[:3, :3] = Rotation.from_euler("xyz", [171.0, 0.4, 179.8], degrees=True).as_matrix()
            rel[:3, 3] = [0.0008, -0.0010, 0.0076]

        prev = traj[lt].astype(float)
        dims = {x["name"]: x["half_extents_m"] for x in ep.scene_params["distractor_specs"]}
        obs = [
            obstacle(n, pose(np.array([*st[:3], st[6], st[3], st[4], st[5]], dtype=float)), np.asarray(dims.get(n, [0.02] * 3)) + 0.005)
            for n, st in ep.scene_params["objects_init_xyzw"].items()
            if n != "GreenCube"
        ]
        rows, _, _, meta = donor_from_boundary(prev, rel, obs)
        # Zero jaw-command jump across lifted_GreenCube -> donor_from_boundary
        assert abs(float(rows[1, 11]) - float(prev[11])) <= 0.012
        assert abs(float(rows[0, 11]) - float(prev[11])) <= 1e-12
        # Strict edge-contact geometry preserved
        assert 1.0 <= meta["drop_tilt_deg"] <= 2.0
        assert abs(meta["drop_bottom_m"]) <= 0.001
        assert meta["drop_xy_error_mm"] <= 1.0
        assert meta["drop_z_error_mm"] <= 1.0
        assert meta["drop_pos_error_mm"] <= 1.0
        assert meta["world_source_edge_normal_alignment"] > 0.0

    assert len(far_jaws) == 5 and len(near_jaws) == 5
    # NEAR pitched grasps must command a strictly gentler jaw target than FAR vertical grasps
    assert min(near_jaws) > max(far_jaws)


def test_sorting_supported_relay_9key_strict_flags_and_bulk_wall_s(tmp_path: Path) -> None:
    import copy
    import hashlib
    import importlib.util
    import pytest
    from bimanual_so101.factory.profiles import verify_stage2_certified_inputs

    # Verify scripts/factory.py defaults bulk sorting (count >= 5) --wall-s to 1800 (and honors explicit --wall)
    spec_f = importlib.util.spec_from_file_location("factory_cli", REPO_ROOT / "scripts/factory.py")
    assert spec_f is not None and spec_f.loader is not None
    fmod = importlib.util.module_from_spec(spec_f)
    spec_f.loader.exec_module(fmod)
    out_dir = tmp_path / "sort_gen"
    assert fmod.main(["generate", "--task", "sorting", "--count", "10", "--out", str(out_dir)]) == 0
    args_def = fmod.build_parser().parse_args(["generate", "--task", "sorting", "--count", "10", "--out", str(out_dir)])
    args_def._provided_options = set()
    plan_def = fmod.make_generation(args_def)
    idx_w = plan_def["check"].index("--wall-s")
    assert plan_def["check"][idx_w + 1] == "1800"

    args_exp = fmod.build_parser().parse_args(["generate", "--task", "sorting", "--count", "10", "--wall", "2400", "--out", str(out_dir)])
    args_exp._provided_options = {"--wall"}
    plan_exp = fmod.make_generation(args_exp)
    idx_we = plan_exp["check"].index("--wall-s")
    assert plan_exp["check"][idx_we + 1] == "2400"

    # Build a minimal valid supported-relay sorting NPZ + ledger record
    steps = 1200
    emb = canonical_so101_embodiment()
    home = np.r_[emb.q_home_left_rad, emb.q_home_right_rad].astype(np.float64)
    q = np.tile(home, (steps, 1))
    qd = np.zeros_like(q)
    c2b = {"RedCube": "BinCenter", "BlueCube": "BinRight", "GreenCube": "BinLeft"}
    bins_xy = {"BinLeft": [-0.18, -0.05], "BinCenter": [0.0, -0.14], "BinRight": [0.18, -0.05]}
    obj_names = np.array(["RedCube", "BlueCube", "GreenCube", "Distractor0", "Distractor1", "Distractor2"])
    objs = np.zeros((steps, 6, 13), dtype=np.float64)
    objs[:, :, 6] = 1.0  # w=1 xyzw
    for i, cname in enumerate(("RedCube", "BlueCube", "GreenCube")):
        bx, by = bins_xy[c2b[cname]]
        objs[:, i, :3] = [bx, by, 0.026]
    for i, dx in enumerate((-0.32, 0.02, 0.34)):
        objs[:, 3 + i, :3] = [dx, 0.19, 0.022]
    phases = np.array(["approach"] * 10 + ["sorting_active"] * 400 + ["post_supported_relay_sorting"] * 500 + ["all_cubes_sorted_settled"] * 100 + ["multicolor_sort_home_settled"] * 190)
    npz_p = tmp_path / "sort_rel_seed997300.npz"
    actions_12 = q.copy()
    prev_action = np.vstack([home[None, :], actions_12[:-1]])
    states_36 = np.concatenate([q, qd, prev_action], axis=1).astype(np.float64)
    actions_delta_12 = actions_12 - q
    np.savez_compressed(
        npz_p,
        q_20hz=q,
        qd_20hz=qd,
        objects_20hz_xyzw=objs,
        object_names=obj_names,
        states_12=q,
        states_36=states_36,
        actions_12=actions_12,
        actions_delta_12=actions_delta_12,
        reset_held_target_12=home,
        applied_targets_12=actions_12,
        requested_actions_12=actions_12,
        control_tick_ids=np.arange(steps, dtype=np.int64),
        phases=phases,
        timestamps=np.arange(steps, dtype=np.float64) / 20.0,
    )
    npz_sha = hashlib.sha256(npz_p.read_bytes()).hexdigest()
    nine_flags = {
        "left_bilateral_grasp_verified": True,
        "right_bilateral_grasp_verified": True,
        "cross_arm_handover_verified": False,
        "all_cubes_lifted": True,
        "all_cubes_sorted_settled": True,
        "both_arms_home_settled": True,
        "distractors_clean": True,
        "zero_wrong_bin": True,
        "supported_cross_arm_relay_verified": True,
    }
    base_row = {
        "category": "randomized",
        "seed": 997300,
        "accepted": True,
        "strict_passed": True,
        "relaxed_passed": True,
        "guard_failure": None,
        "guard_detail": None,
        "strict_failure": None,
        "relaxed_failure": None,
        "row_guard_outcome": "pass",
        "steps_executed": steps,
        "planned_steps": steps,
        "max_contact_residual_n": 0.01,
        "max_computed_minus_applied_torque_nm": 0.0,
        "contact_closure_verified": True,
        "contact_closure_substeps_checked": steps * 3,
        "torque_guard_substeps_checked": steps * 3,
        "cert_npz_path": str(npz_p),
        "cert_npz_sha256": npz_sha,
        "strict_flags": dict(nine_flags),
        "relaxed_flags": dict(nine_flags),
        "evaluator_summary": {
            "reset_verified": True,
            "terminal_phase": "multicolor_sort_home_settled",
            "elapsed_s": steps / 20.0,
            "prompt": mcs.format_multicolor_sort_prompt(c2b),
            "color_to_bin": c2b,
            "color_match_contract": mcs.SAME_COLOR_CONTRACT,
            "bin_colors_rgb": mcs.same_color_bin_rgb(c2b),
            "native_shader_color_proof": {
                **{k: [list(mcs.TARGET_CUBE_COLORS_RGB[k])] for k in mcs.DEFAULT_TARGET_CUBES},
                **{bn: [rgb] for bn, rgb in mcs.same_color_bin_rgb(c2b).items()},
            },
            "bins_xy_usd": bins_xy,
            "target_cubes": ["RedCube", "BlueCube", "GreenCube"],
            "distractors": ["Distractor0", "Distractor1", "Distractor2"],
            "left_bilateral_grasp_verified": True,
            "right_bilateral_grasp_verified": True,
            "cross_arm_handover_verified": False,
            "cross_arm_handover_count": 0,
            "supported_cross_arm_relay_verified": True,
            "route_contract": "supported_table_relay_dynamic_retention_edge_v8",
            "verified_handovers": [],
            "per_cube_final_bin": c2b,
            "max_sorted_dwell_s": 5.0,
            "max_retreat_dwell_s": 3.1,
            "distractor_max_disp_mm": 0.0,
            "distractor_max_ang_deg": 0.0,
            "distractor_contact_violations": 0,
            "wrong_bin_violations": 0,
            "min_wrist_cam_clearance_m": 0.04,
            "camera_clearance_verified": True,
            "collision_violations": 0,
        },
    }
    cert_rec = [
        {
            "category": "randomized",
            "seed": 997300,
            "steps_executed": steps,
            "planned_steps": steps,
            "cert_npz_path": str(npz_p),
            "cert_npz_sha256": npz_sha,
        }
    ]

    # 1) Valid 9-key supported-relay record passes
    out = verify_stage2_certified_inputs(cert_rec, [base_row], task_id="multicolor_cube_sort_v1")
    assert out["certified_count"] == 1

    # 2) supported_cross_arm_relay_verified=False MUST be rejected
    bad_false = copy.deepcopy(base_row)
    bad_false["strict_flags"]["supported_cross_arm_relay_verified"] = False
    bad_false["relaxed_flags"]["supported_cross_arm_relay_verified"] = False
    with pytest.raises(ValueError, match="strict_flags|supported_cross_arm_relay_verified"):
        verify_stage2_certified_inputs(cert_rec, [bad_false], task_id="multicolor_cube_sort_v1")

    # 3) Unknown extra key MUST be rejected
    bad_extra = copy.deepcopy(base_row)
    bad_extra["strict_flags"]["extra_unknown_flag"] = True
    with pytest.raises(ValueError, match="exact keys"):
        verify_stage2_certified_inputs(cert_rec, [bad_extra], task_id="multicolor_cube_sort_v1")


def test_stage2_multicolor_bin_colors_verification_cpu() -> None:
    import pytest
    from bimanual_so101.data.batched_factory import _verify_stage2_multicolor_bin_colors

    expected = {
        "BinCenter": [0.85, 0.12, 0.12],
        "BinRight": [0.14, 0.38, 0.88],
        "BinLeft": [0.14, 0.72, 0.22],
    }
    swapped = {
        "BinCenter": [0.14, 0.38, 0.88],
        "BinRight": [0.85, 0.12, 0.12],
        "BinLeft": [0.14, 0.72, 0.22],
    }
    bundles_ok = {
        ("randomized", 997300): {"task_metadata": {"bin_colors_rgb": dict(expected)}},
        ("randomized", 997301): {"task_metadata": {"bin_colors_rgb": dict(expected)}},
    }
    bundles_disagree = {
        ("randomized", 997300): {"task_metadata": {"bin_colors_rgb": dict(expected)}},
        ("randomized", 997301): {"task_metadata": {"bin_colors_rgb": dict(swapped)}},
    }
    ctx_ok = {"ledger": {"evaluator_summary": {"bin_colors_rgb": dict(expected)}}}

    # supported_source_context is None: matching passes
    _verify_stage2_multicolor_bin_colors(expected, supported_source_context=None, episode_export_bundles=bundles_ok)
    # supported_source_context is None: mismatched cfg raises ValueError
    with pytest.raises(ValueError, match="changed from certified source"):
        _verify_stage2_multicolor_bin_colors(swapped, supported_source_context=None, episode_export_bundles=bundles_ok)
    # supported_source_context is None: disagreeing episodes raise ValueError
    with pytest.raises(ValueError, match="disagree on bin_colors_rgb"):
        _verify_stage2_multicolor_bin_colors(expected, supported_source_context=None, episode_export_bundles=bundles_disagree)
    # supported_source_context is None: empty bundles raise ValueError
    with pytest.raises(ValueError, match="non-empty"):
        _verify_stage2_multicolor_bin_colors(expected, supported_source_context=None, episode_export_bundles={})

    # supported_source_context is not None: matching passes, mismatched raises ValueError
    _verify_stage2_multicolor_bin_colors(expected, supported_source_context=ctx_ok, episode_export_bundles={})
    with pytest.raises(ValueError, match="changed from certified source"):
        _verify_stage2_multicolor_bin_colors(swapped, supported_source_context=ctx_ok, episode_export_bundles={})
