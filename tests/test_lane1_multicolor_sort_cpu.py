"""CPU-only positive and negative test suite for Lane 1 (``multicolor_cube_sort_v1``).

Zero Kit, Torch, CUDA, or live GPU execution. Verifies shuffled per-seed prompts,
calibrated 5-DoF IK clearances, fixed-finger margins, bilateral dual-arm grasps,
calibrated cross-arm mid-air handovers (L->R and R->L), distractor avoidance,
native scene config & contact graph, strict 60 Hz evaluator, Stage 1/2 hooks,
and fail-closed rejection of tampered/invalid inputs and reserved seeds.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.core.paths import REPO_ROOT
from bimanual_so101.data.clean100_manifest import sha256_file
from bimanual_so101.factory.config_loader import load_factory_config
from bimanual_so101.factory.contracts import (
    canonical_so101_embodiment,
    check_seed_pool_conflicts,
    compute_effective_scene_digest,
)
from bimanual_so101.factory.evaluators_multicolor_sort import (
    MulticolorCubeSortEvalSpec,
    MulticolorCubeSortTaskEvaluator,
)
from bimanual_so101.factory.task_evaluators import MultiObjectFrame
from bimanual_so101.factory.tasks.multicolor_cube_sort import (
    BIN_NAMES,
    DEFAULT_TARGET_CUBES,
    MULTICOLOR_SORT_GENERATOR_ID,
    MULTICOLOR_SORT_QUALIFICATION,
    MULTICOLOR_SORT_TASK_ID,
    MulticolorCubeSortGenerator,
    build_multicolor_cube_sort_task_spec,
    format_multicolor_sort_prompt,
    parse_multicolor_sort_prompt,
    validate_multicolor_sort_overrides,
    same_color_bin_rgb, TARGET_CUBE_COLORS_RGB,
)
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.sim.scene_multicolor_sort import (
    build_multicolor_sort_contact_bindings,
    build_multicolor_sort_native_scene_cfg,
    extract_multicolor_sort_stage2_metadata,
    validate_multicolor_sort_stage1_record,
    validate_task_contact_graph,
)

EXAMPLE_YAML = REPO_ROOT / "configs" / "factory" / "examples" / "multicolor_cube_sort_n1_hold.yaml"
ADJ_PAIRS = frozenset(
    frozenset(p)
    for p in (
        ("base", "shoulder"),
        ("shoulder", "upper_arm"),
        ("upper_arm", "lower_arm"),
        ("lower_arm", "wrist"),
        ("wrist", "gripper"),
        ("gripper", "jaw"),
    )
)


def _measured_tcp_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = np.eye(4, dtype=np.float64)
    t0[:3, 3] = [-0.20, -0.10, 0.18]
    t1 = np.eye(4, dtype=np.float64)
    t1[:3, 3] = [0.20, -0.10, 0.18]
    tcp = np.stack([t0, t1], axis=0)
    wrist = np.array([[-0.18, -0.12, 0.21], [0.18, -0.12, 0.21]], dtype=np.float64)
    return tcp, tcp.copy(), wrist


def _make_multicolor_frame(
    t_s: float,
    *,
    obj_xyz: dict[str, tuple[float, float, float]],
    q: np.ndarray,
    obj_wxyz: dict[str, tuple[float, float, float, float]] | None = None,
    pad_forces: dict[str, np.ndarray] | None = None,
    pair_forces: dict[tuple[str, str], float] | None = None,
    contacts: tuple[tuple[str, str, float], ...] = (),
    cam_clr: tuple[float, float] | None = (0.04, 0.04),
    identity_tcp: bool = False,
    zero_wrist: bool = False,
) -> MultiObjectFrame:
    objects: dict[str, np.ndarray] = {}
    for name, xyz in obj_xyz.items():
        st = np.zeros(13, dtype=np.float64)
        st[:3] = xyz
        st[3:7] = (1.0, 0.0, 0.0, 0.0) if (obj_wxyz is None or name not in obj_wxyz) else obj_wxyz[name]
        objects[name] = st
    if identity_tcp:
        tcp = np.stack([np.eye(4), np.eye(4)], axis=0)
        des_tcp = tcp.copy()
    else:
        tcp, des_tcp, wrist = _measured_tcp_pair()
    if identity_tcp:
        wrist = np.array([[-0.18, -0.12, 0.21], [0.18, -0.12, 0.21]], dtype=np.float64)
    if zero_wrist:
        wrist = np.zeros((2, 3), dtype=np.float64)
    pads = {
        name: (np.zeros((2, 2), dtype=np.float64) if (pad_forces is None or name not in pad_forces) else pad_forces[name])
        for name in obj_xyz
    }
    pf = dict(pair_forces) if pair_forces is not None else {(name, "Table"): 0.49 for name in obj_xyz}
    return MultiObjectFrame(
        t_s=float(t_s),
        objects=objects,
        q=np.asarray(q, dtype=np.float64),
        qd=np.zeros((2, 6), dtype=np.float64),
        target=np.asarray(q, dtype=np.float64),
        effort=np.zeros((2, 6), dtype=np.float64),
        gravity=np.zeros((2, 6), dtype=np.float64),
        tcp=tcp,
        desired_tcp=des_tcp,
        wrist=wrist,
        object_pad_forces=pads,
        pair_forces=pf,
        contacts=contacts,
        wrist_cam_clearance_m=(None if cam_clr is None else np.asarray(cam_clr, dtype=np.float64)),
    )


def _setup_evaluator_fixture() -> tuple[
    MulticolorCubeSortTaskEvaluator,
    dict[str, str],
    dict[str, tuple[float, float]],
    dict[str, tuple[float, float, float]],
    dict[str, tuple[float, float, float]],
    np.ndarray,
]:
    emb = canonical_so101_embodiment()
    ev = MulticolorCubeSortTaskEvaluator(emb.joint_limits_rad, ADJ_PAIRS)
    c2b = {"RedCube": "BinRight", "BlueCube": "BinCenter", "GreenCube": "BinLeft"}
    bins_xy = {"BinLeft": (-0.18, -0.05), "BinCenter": (0.00, -0.14), "BinRight": (0.18, -0.05)}
    cubes_init = {
        "RedCube": (-0.32, 0.00, 0.020),
        "BlueCube": (0.32, 0.00, 0.020),
        "GreenCube": (-0.39, -0.10, 0.020),
    }
    dists_init = {
        "Distractor0": (-0.32, 0.18, 0.0225),
        "Distractor1": (0.02, 0.21, 0.0245),
        "Distractor2": (0.34, 0.18, 0.0275),
    }
    q_home = home_pose_q_2x6("folded_home_v1")
    all_init = {**cubes_init, **dists_init}
    pf0 = {**{(c, "Table"): 0.49 for c in cubes_init}, **{(d, "Table"): 0.65 for d in dists_init}}
    f0 = _make_multicolor_frame(0.0, obj_xyz=all_init, q=q_home, pair_forces=pf0)
    ev.reset(
        f0,
        color_to_bin=c2b,
        bins_xy_usd=bins_xy,
        expected_cubes_xyz=cubes_init,
        expected_distractors_xyz=dists_init,
        prompt=format_multicolor_sort_prompt(c2b),
        bin_colors_rgb=same_color_bin_rgb(c2b),
    )
    # Explicit synthetic CPU shader fixture; never an actual native material receipt.
    ev.native_shader_color_proof={k:[list(v)] for k,v in {**{c:TARGET_CUBE_COLORS_RGB[c] for c in DEFAULT_TARGET_CUBES},**same_color_bin_rgb(c2b)}.items()}
    return ev, c2b, bins_xy, cubes_init, dists_init, q_home


def _drive_successful_episode(
    ev: MulticolorCubeSortTaskEvaluator,
    c2b: dict[str, str],
    bins_xy: dict[str, tuple[float, float]],
    cubes_init: dict[str, tuple[float, float, float]],
    dists_init: dict[str, tuple[float, float, float]],
    q_home: np.ndarray,
    *,
    settled_wxyz: dict[str, tuple[float, float, float, float]] | None = None,
) -> float:
    dt = ev.spec.physics_dt
    t = 0.0
    q_active = q_home.copy()
    q_active[:, 0] += 0.35  # Active non-home posture during manipulation

    base_dist_pf = {(d, "Table"): 0.65 for d in dists_init}

    # Phase 1 (24 ticks = 0.40s): Simultaneous bilateral lifts of GreenCube (left) and BlueCube (right).
    for _ in range(24):
        t += dt
        objs = {
            **dists_init,
            "RedCube": cubes_init["RedCube"],
            "GreenCube": (-0.39, -0.10, 0.11),
            "BlueCube": (0.32, 0.00, 0.11),
        }
        pads = {
            "GreenCube": np.array([[0.30, 0.30], [0.0, 0.0]]),
            "BlueCube": np.array([[0.0, 0.0], [0.30, 0.30]]),
        }
        pf = {**base_dist_pf, ("RedCube", "Table"): 0.49}
        contacts = (
            ("left/gripper", "GreenCube", 0.30),
            ("left/jaw", "GreenCube", 0.30),
            ("right/gripper", "BlueCube", 0.30),
            ("right/jaw", "BlueCube", 0.30),
        )
        ev.update(_make_multicolor_frame(t, obj_xyz=objs, q=q_active, pad_forces=pads, pair_forces=pf, contacts=contacts))
        assert ev.failure is None, ev.failure

    # Phase 2 (24 ticks = 0.40s): GreenCube rests in BinLeft, BlueCube in BinCenter; Left lifts RedCube.
    green_done = (*bins_xy["BinLeft"], 0.026)
    blue_done = (*bins_xy["BinCenter"], 0.026)
    for _ in range(24):
        t += dt
        objs = {**dists_init, "RedCube": (-0.32, 0.00, 0.11), "GreenCube": green_done, "BlueCube": blue_done}
        pads = {"RedCube": np.array([[0.30, 0.30], [0.0, 0.0]])}
        pf = {**base_dist_pf, ("GreenCube", "BinLeft"): 0.49, ("BlueCube", "BinCenter"): 0.49}
        contacts = (("left/gripper", "RedCube", 0.30), ("left/jaw", "RedCube", 0.30))
        ev.update(_make_multicolor_frame(t, obj_xyz=objs, q=q_active, pad_forces=pads, pair_forces=pf, contacts=contacts))
        assert ev.failure is None, ev.failure

    # Phase 3 (36 ticks = 0.60s): Mid-air L->R dual-support bilateral handover of RedCube at z=0.18 m.
    for _ in range(36):
        t += dt
        objs = {**dists_init, "RedCube": (0.0, -0.27, 0.18), "GreenCube": green_done, "BlueCube": blue_done}
        pads = {"RedCube": np.array([[0.28, 0.28], [0.28, 0.28]])}
        pf = {**base_dist_pf, ("GreenCube", "BinLeft"): 0.49, ("BlueCube", "BinCenter"): 0.49}
        contacts = (
            ("left/gripper", "RedCube", 0.28),
            ("left/jaw", "RedCube", 0.28),
            ("right/gripper", "RedCube", 0.28),
            ("right/jaw", "RedCube", 0.28),
        )
        ev.update(_make_multicolor_frame(t, obj_xyz=objs, q=q_active, pad_forces=pads, pair_forces=pf, contacts=contacts))
        assert ev.failure is None, ev.failure

    # Phase 4 (24 ticks = 0.40s): Right arm solo receiver bilateral hold of RedCube in mid-air.
    for _ in range(24):
        t += dt
        objs = {**dists_init, "RedCube": (0.0, -0.27, 0.18), "GreenCube": green_done, "BlueCube": blue_done}
        pads = {"RedCube": np.array([[0.0, 0.0], [0.30, 0.30]])}
        pf = {**base_dist_pf, ("GreenCube", "BinLeft"): 0.49, ("BlueCube", "BinCenter"): 0.49}
        contacts = (("right/gripper", "RedCube", 0.30), ("right/jaw", "RedCube", 0.30))
        ev.update(_make_multicolor_frame(t, obj_xyz=objs, q=q_active, pad_forces=pads, pair_forces=pf, contacts=contacts))
        assert ev.failure is None, ev.failure

    # Phase 5 (36 ticks = 0.60s): All 3 cubes settled upright in prompt-assigned bins, arms still moving.
    red_done = (*bins_xy["BinRight"], 0.026)
    settled_objs = {**dists_init, "RedCube": red_done, "GreenCube": green_done, "BlueCube": blue_done}
    settled_pf = {
        **base_dist_pf,
        ("RedCube", "BinRight"): 0.49,
        ("BlueCube", "BinCenter"): 0.49,
        ("GreenCube", "BinLeft"): 0.49,
    }
    for _ in range(36):
        t += dt
        ev.update(_make_multicolor_frame(t, obj_xyz=settled_objs, q=q_active, pair_forces=settled_pf, obj_wxyz=settled_wxyz))
        assert ev.failure is None, ev.failure

    # Phase 6 (66 ticks = 1.10s): Both arms settled at folded_home_v1 while all cubes stay sorted.
    for _ in range(66):
        t += dt
        ev.update(_make_multicolor_frame(t, obj_xyz=settled_objs, q=q_home, pair_forces=settled_pf, obj_wxyz=settled_wxyz))
        assert ev.failure is None, ev.failure
    return t


# ---------------------------------------------------------------------------
# Positive Tests
# ---------------------------------------------------------------------------


def test_task_spec_qualification_seed_pool_and_yaml_config_cpu() -> None:
    spec = build_multicolor_cube_sort_task_spec()
    assert spec.task_id == MULTICOLOR_SORT_TASK_ID == "multicolor_cube_sort_v1"
    assert spec.default_generator_id == MULTICOLOR_SORT_GENERATOR_ID == "multicolor_cross_arm_ik_v1"
    assert MULTICOLOR_SORT_QUALIFICATION.status == "unqualified"
    assert MULTICOLOR_SORT_QUALIFICATION.gpu_physics_qualified is False
    assert MULTICOLOR_SORT_QUALIFICATION.gpu_render_qualified is False
    assert MULTICOLOR_SORT_QUALIFICATION.sim2real_qualified is False
    assert spec.qualification == MULTICOLOR_SORT_QUALIFICATION
    obj_names = {o.name for o in spec.scene_spec.objects}
    assert {"Table", "BinLeft", "BinCenter", "BinRight", "RedCube", "BlueCube", "GreenCube", "Distractor0", "Distractor1", "Distractor2"}.issubset(obj_names)

    # Fresh disjoint Lane 1 seed pool 970100..970199 must have zero conflicts.
    seed_check = check_seed_pool_conflicts(list(range(970100, 970200)), purpose="fresh_generation")
    assert seed_check["ok"] is True, seed_check

    # Example YAML config loads cleanly via strict config loader.
    assert EXAMPLE_YAML.is_file()
    cfg = load_factory_config(EXAMPLE_YAML)
    assert cfg.task_id == MULTICOLOR_SORT_TASK_ID
    assert cfg.generator_id == MULTICOLOR_SORT_GENERATOR_ID
    assert cfg.allow_unqualified is True
    assert 970100 <= cfg.seed_base <= 970199


def test_multi_seed_planning_shared_same_color_prompt_handovers_clearances_and_bundle_cpu(tmp_path: Path) -> None:
    task = build_multicolor_cube_sort_task_spec()
    emb = canonical_so101_embodiment()
    gen = MulticolorCubeSortGenerator()
    q_home_l = np.asarray(emb.q_home_left_rad[:5], dtype=np.float64)
    q_home_r = np.asarray(emb.q_home_right_rad[:5], dtype=np.float64)

    prompts_seen: set[str] = set()
    ho_dirs_seen: set[str] = set()
    first_art = None

    for seed in range(970100, 970106):
        art = gen.plan_episode(task, emb, seed, category="randomized")
        if first_art is None:
            first_art = art
        assert art.cpu_gates_passed is True, art.clearance_report
        assert art.eligible is True
        assert art.is_eligible() is True
        assert art.stage1_handoff_supported is True
        assert art.qualification_status == "unqualified"
        assert 0 < art.num_steps <= art.max_plan_steps

        sp = art.scene_params
        cr = art.clearance_report
        prompts_seen.add(sp["prompt"])
        assert parse_multicolor_sort_prompt(sp["prompt"]) == sp["color_to_bin"]
        assert set(sp["color_to_bin"].keys()) == set(DEFAULT_TARGET_CUBES)
        assert set(sp["color_to_bin"].values()) == set(BIN_NAMES)
        assert len(sp["cross_arm_handovers"]) >= 1
        for ho in sp["cross_arm_handovers"]:
            assert ho["direction"] in ("L->R", "R->L")
            ho_dirs_seen.add(ho["direction"])

        assert set(sp["bins_xy_usd"].keys()) == set(BIN_NAMES)
        assert set(sp["distractors_init_xyzw"].keys()) == {"Distractor0", "Distractor1", "Distractor2"}
        assert set(sp["objects_init_xyzw"].keys()) == set(DEFAULT_TARGET_CUBES) | set(sp["distractors_init_xyzw"].keys())
        assert sp["fk_drop_predicate_oracle"]["passed"] is True

        # Calibrated SO-101 clearance & kinematic bounds (never weakened).
        traj = np.asarray(art.joint_targets_12d, dtype=np.float64)
        assert validate_raw_recovery_action_bounds(traj)["valid"] is True
        assert cr["max_arm_step_rad"] <= float(emb.arm_step_delta_max_rad) + 1e-6
        assert cr["max_jaw_step_rad"] <= float(emb.jaw_step_delta_max_rad) + 1e-6
        assert cr["min_gripper_table_clearance_mm"] >= 8.5
        assert cr["min_camera_table_clearance_mm"] >= 15.0
        assert cr["min_inter_arm_clearance_mm"] >= 14.0
        assert cr["min_fixed_finger_approach_margin_mm"] >= 1.0
        assert cr["min_fixed_finger_descent_margin_mm"] >= 1.0
        assert cr["grasp_endpoint_fixed_finger_margin_mm"] >= 1.0
        assert cr["min_camera_cube_clearance_mm"] >= 12.5
        assert cr["min_distractor_arm_clearance_mm"] >= 10.0
        assert cr["min_distractor_carried_cube_clearance_mm"] >= 22.0

        # Both arms must genuinely move away from home and perform grasps.
        assert cr["both_arms_used"] is True
        assert float(np.max(np.abs(traj[:, :5] - q_home_l[None, :]))) > 0.5
        assert float(np.max(np.abs(traj[:, 6:11] - q_home_r[None, :]))) > 0.5

    assert len(prompts_seen) == 1, f"Shared job material assignment must be constant across seeds: {prompts_seen}"
    alternate=gen.plan_episode(task,emb,970100,category="randomized",scene_overrides={"color_to_bin":{"RedCube":"BinCenter","BlueCube":"BinRight","GreenCube":"BinLeft"}})
    assert alternate.scene_params["prompt"] not in prompts_seen and alternate.scene_params["bin_colors_rgb"]==same_color_bin_rgb(alternate.scene_params["color_to_bin"])
    assert ho_dirs_seen == {"L->R", "R->L"}, f"Expected both L->R and R->L handovers, got {ho_dirs_seen}"

    # Explicit relay_direction='R->L' override forces supported Green R->L relay deterministically.
    rl_ov = {
        "color_to_bin": {"RedCube": "BinCenter", "BlueCube": "BinRight", "GreenCube": "BinLeft"},
        "relay_direction": "R->L",
    }
    for s in (997300, 997301, 997302):
        rl_art = gen.plan_episode(task, emb, s, category="randomized", scene_overrides=rl_ov)
        assert rl_art.cpu_gates_passed is True
        relays = rl_art.scene_params["cross_arm_handovers"]
        assert len(relays) == 1 and relays[0]["cube"] == "GreenCube" and relays[0]["direction"] == "R->L"

    # Determinism & save_bundle NPZ compatibility with stage_bridge.py.
    assert first_art is not None
    art_repeat = gen.plan_episode(task, emb, 970100, category="randomized")
    assert art_repeat.scene_digest == first_art.scene_digest
    assert np.array_equal(art_repeat.joint_targets_12d, first_art.joint_targets_12d)

    npz_p, json_p = first_art.save_bundle(tmp_path)
    meta = json.loads(json_p.read_text(encoding="utf-8"))
    assert meta["schema_version"] == "so101_expert_plan_artifact_v2"
    assert meta["npz_sha256"] == sha256_file(npz_p)
    recomp = compute_effective_scene_digest(
        meta["template_scene_digest"],
        embodiment_digest=meta["embodiment_digest"],
        seed=meta["seed"],
        category=meta["category"],
        scene_params=meta["scene_params"],
        applied_overrides=meta["applied_overrides"],
    )
    assert meta["scene_digest"] == recomp
    with np.load(npz_p, allow_pickle=False) as arc:
        assert "joint_targets_12d" in arc.files
        assert arc["joint_targets_12d"].shape == (first_art.num_steps, 12)


def test_three_colors_and_two_distractors_yellow_rejected_cpu() -> None:
    task=build_multicolor_cube_sort_task_spec();emb=canonical_so101_embodiment();gen=MulticolorCubeSortGenerator()
    with pytest.raises(ValueError,match="three uniquely colored"):
        gen.plan_episode(task,emb,970110,category="randomized",scene_overrides={"include_yellow_cube":True,"num_distractors":2})
    art=gen.plan_episode(task,emb,970110,category="randomized",scene_overrides={"num_distractors":2,"lift_z_m":.12})
    assert art.cpu_gates_passed and set(art.scene_params["target_cube_names"])==set(DEFAULT_TARGET_CUBES)
    assert set(art.scene_params["distractor_names"])=={"Distractor0","Distractor1"}
    assert art.scene_params["bin_colors_rgb"]==same_color_bin_rgb(art.scene_params["color_to_bin"])


@pytest.mark.sim_deps
def test_native_scene_builder_and_contact_bindings_cpu() -> None:
    ns3 = build_multicolor_sort_native_scene_cfg(enable_cameras=True, enable_contacts=True)
    assert ns3.task_id == MULTICOLOR_SORT_TASK_ID
    assert ns3.canonical_qualified is False
    assert ns3.qualification_status == "unqualified"
    assert ns3.target_cube_prims == ("RedCube", "BlueCube", "GreenCube")
    assert ns3.distractor_prims == ("Distractor0", "Distractor1", "Distractor2")
    assert ns3.static_prims == ("Table", "BinLeft", "BinCenter", "BinRight")
    assert validate_task_contact_graph(ns3.contact_bindings, ns3.dynamic_prims, ns3.static_prims) > 0
    for attr in ("left_arm", "right_arm", "table", "bin_left", "bin_center", "bin_right", "red_cube", "blue_cube", "green_cube", "distractor_0", "distractor_1", "distractor_2", "overview", "left_wrist", "right_wrist"):
        assert getattr(ns3.scene, attr, None) is not None, f"Missing scene attr {attr}"

    # Approved three colors with optional two distractors; old fourth color rejected.
    with pytest.raises(ValueError,match="three uniquely colored"):
        build_multicolor_sort_native_scene_cfg(enable_cameras=False,enable_contacts=True,scene_overrides={"include_yellow_cube":True,"num_distractors":2})
    ns2=build_multicolor_sort_native_scene_cfg(enable_cameras=False,enable_contacts=True,scene_overrides={"num_distractors":2})
    assert ns2.target_cube_prims==("RedCube","BlueCube","GreenCube") and ns2.distractor_prims==("Distractor0","Distractor1")
    assert getattr(ns2.scene,"yellow_cube",None) is None and getattr(ns2.scene,"distractor_2",None) is None
    assert ns3.bin_colors_rgb==same_color_bin_rgb({"RedCube":"BinLeft","BlueCube":"BinCenter","GreenCube":"BinRight"})


def test_evaluator_stage1_validator_and_stage2_metadata_pass_cpu(tmp_path: Path) -> None:
    ev, c2b, bins_xy, cubes_init, dists_init, q_home = _setup_evaluator_fixture()
    _drive_successful_episode(ev, c2b, bins_xy, cubes_init, dists_init, q_home)

    assert ev.success is True, f"failure={ev.failure}, flags={ev.flags}"
    assert ev.failure is None
    ev_sum = ev.summary()
    assert ev_sum["left_bilateral_grasp_verified"] is True
    assert ev_sum["right_bilateral_grasp_verified"] is True
    assert ev_sum["cross_arm_handover_verified"] is True
    assert ev_sum["cross_arm_handover_count"] == 1
    assert ev_sum["verified_handovers"][0]["direction"] == "L->R"
    assert ev_sum["last_placement_checks"]["RedCube"]["failed_checks"] == []
    released = ev_sum["first_clear_after_handover"]["RedCube"]
    assert released["t_s"] < ev_sum["last_placement_checks"]["RedCube"]["t_s"]
    assert released["pad_forces_n"] == [[0.0, 0.0], [0.0, 0.0]]
    assert ev_sum["distractor_max_disp_mm"] == 0.0
    assert ev_sum["distractor_contact_violations"] == 0
    assert ev_sum["wrong_bin_violations"] == 0
    assert ev_sum["camera_clearance_verified"] is True

    cert_npz = tmp_path / "randomized_seed970100_cert.npz"
    np.savez_compressed(cert_npz, actions_12=np.zeros((20, 12), dtype=np.float32))
    cert_sha = sha256_file(cert_npz)
    s1_rec = {
        "task_id": MULTICOLOR_SORT_TASK_ID,
        "category": "randomized",
        "seed": 970100,
        "accepted": True,
        "strict_passed": True,
        "strict_failure": None,
        "guard_failure": None,
        "row_guard_outcome": "pass",
        "contact_closure_verified": True,
        "cert_npz_path": str(cert_npz),
        "cert_npz_sha256": cert_sha,
        "evaluator_summary": ev_sum,
    }
    val = validate_multicolor_sort_stage1_record(s1_rec)
    assert val["ok"] is True
    assert val["npz_sha_verified"] is True
    assert val["qualification_status"] == "unqualified"

    s2_meta = extract_multicolor_sort_stage2_metadata(s1_rec)
    assert s2_meta["task_id"] == MULTICOLOR_SORT_TASK_ID
    assert s2_meta["task_prompt"] == ev_sum["prompt"]
    assert s2_meta["color_to_bin"] == c2b
    assert s2_meta["cross_arm_handover_count"] == 1
    assert s2_meta["qualification_status"] == "unqualified"
    assert s2_meta["live_gpu_qualified"] is False
    assert s2_meta["prompt_sha256"] == hashlib.sha256(ev_sum["prompt"].encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Negative Tests (Fail-Closed Guarantees)
# ---------------------------------------------------------------------------


def test_multicolor_accepts_any_flat_face_but_not_edge_balance() -> None:
    from scipy.spatial.transform import Rotation

    from bimanual_so101.factory.evaluators_multicolor_sort import _cube_face_angles_deg

    for q_xyzw in Rotation.create_group("O").as_quat():
        q_wxyz = np.roll(q_xyzw, 1)
        assert _cube_face_angles_deg(q_wxyz)[0] == pytest.approx(0, abs=2e-6)
        assert _cube_face_angles_deg(-q_wxyz)[0] == pytest.approx(0, abs=2e-6)

    for angle, accepted in ((180, True), (90, True), (14.9, True), (15.1, False), (45, False)):
        q_wxyz = tuple(np.roll(Rotation.from_euler("x", angle, degrees=True).as_quat(), 1))
        ev, c2b, bins_xy, cubes_init, dists_init, q_home = _setup_evaluator_fixture()
        _drive_successful_episode(
            ev, c2b, bins_xy, cubes_init, dists_init, q_home, settled_wxyz={"RedCube": q_wxyz},
        )
        assert ev.success is accepted
        red = ev.summary()["last_placement_checks"]["RedCube"]
        assert red["failed_checks"] == ([] if accepted else ["face_alignment"])


def test_multicolor_certified_tape_gate_agrees_with_face_symmetry(tmp_path: Path) -> None:
    from scipy.spatial.transform import Rotation

    from bimanual_so101.factory.profiles import _verify_stage1_cert_npz

    _, color_to_bin, bins_xy, cubes, distractors, home = _setup_evaluator_fixture()
    steps = 60
    names = tuple(cubes) + tuple(distractors)
    objects = np.zeros((steps, len(names), 13))
    objects[:, :, 6] = 1
    for idx, name in enumerate(names):
        objects[:, idx, :3] = (
            (*bins_xy[color_to_bin[name]], 0.026) if name in color_to_bin else distractors[name]
        )
    q = np.tile(home.reshape(12), (steps, 1))
    qd = np.zeros_like(q)
    actions = q.copy()
    actions[:, 5] += np.arange(steps) * 0.0001
    prior = np.vstack([q[0], actions[:-1]])
    path = tmp_path / "multicolor_cert.npz"

    def verify(angle: float):
        objects[-1, names.index("RedCube"), 3:7] = Rotation.from_euler("x", angle, degrees=True).as_quat()
        np.savez_compressed(
            path, object_names=names, objects_20hz_xyzw=objects, q_20hz=q, qd_20hz=qd,
            states_12=q, states_36=np.column_stack([q, qd, prior]), actions_12=actions,
            actions_delta_12=actions - q, timestamps=np.arange(steps) / 20,
            phases=["multicolor_sort_home_settled"] * steps,
        )
        return _verify_stage1_cert_npz(
            path, expected_sha256=sha256_file(path), expected_steps=steps,
            task_id="multicolor_cube_sort_v1", expected_objects=names,
            task_eval_summary={"color_to_bin": color_to_bin, "bins_xy_usd": bins_xy, "distractors": distractors},
        )

    assert verify(180)["steps"] == steps
    with pytest.raises(ValueError, match="terminal RedCube not settled"):
        verify(45)


def test_negative_single_arm_only_and_no_handover_rejected_cpu() -> None:
    ev, c2b, bins_xy, cubes_init, dists_init, q_home = _setup_evaluator_fixture()
    dt = ev.spec.physics_dt
    t = 0.0
    q_active = q_home.copy()
    q_active[0, 0] += 0.30
    base_dist_pf = {(d, "Table"): 0.65 for d in dists_init}

    # Only left arm lifts all 3 cubes (zero right grasp, zero handover), then settles all in bins.
    for cname in ("RedCube", "BlueCube", "GreenCube"):
        for _ in range(24):
            t += dt
            objs = {**dists_init, **cubes_init, cname: (cubes_init[cname][0], cubes_init[cname][1], 0.11)}
            pads = {cname: np.array([[0.30, 0.30], [0.0, 0.0]])}
            pf = {**base_dist_pf, **{(o, "Table"): 0.49 for o in cubes_init if o != cname}}
            ev.update(_make_multicolor_frame(t, obj_xyz=objs, q=q_active, pad_forces=pads, pair_forces=pf))
    settled_objs = {**dists_init, "RedCube": (*bins_xy["BinRight"], 0.026), "BlueCube": (*bins_xy["BinCenter"], 0.026), "GreenCube": (*bins_xy["BinLeft"], 0.026)}
    settled_pf = {**base_dist_pf, ("RedCube", "BinRight"): 0.49, ("BlueCube", "BinCenter"): 0.49, ("GreenCube", "BinLeft"): 0.49}
    for _ in range(96):
        t += dt
        ev.update(_make_multicolor_frame(t, obj_xyz=settled_objs, q=q_home, pair_forces=settled_pf))

    assert ev.success is False
    assert ev.flags["left_bilateral_grasp_verified"] is True
    assert ev.flags["right_bilateral_grasp_verified"] is False
    assert ev.flags["cross_arm_handover_verified"] is False

    # Stage 1 validator must also reject a single-arm-only summary even if accepted=True is forged.
    forged_rec = {
        "task_id": MULTICOLOR_SORT_TASK_ID,
        "seed": 970101,
        "accepted": True,
        "strict_passed": True,
        "strict_failure": None,
        "guard_failure": None,
        "row_guard_outcome": "pass",
        "contact_closure_verified": True,
        "evaluator_summary": ev.summary(),
    }
    with pytest.raises(ValueError, match="single-arm"):
        validate_multicolor_sort_stage1_record(forged_rec)


def test_negative_wrong_bin_placement_rejected_cpu() -> None:
    ev, c2b, bins_xy, cubes_init, dists_init, q_home = _setup_evaluator_fixture()
    dt = ev.spec.physics_dt
    base_dist_pf = {(d, "Table"): 0.65 for d in dists_init}

    # RedCube is assigned BinRight, but contacts BinLeft instead!
    objs = {**dists_init, **cubes_init, "RedCube": (*bins_xy["BinLeft"], 0.026)}
    pf = {**base_dist_pf, ("RedCube", "BinLeft"): 0.49, ("BlueCube", "Table"): 0.49, ("GreenCube", "Table"): 0.49}
    ev.update(_make_multicolor_frame(dt, obj_xyz=objs, q=q_home, pair_forces=pf))
    assert ev.success is False
    assert ev.failure == "wrong_bin_placement:RedCube:BinLeft"
    assert ev.wrong_bin_violations >= 1

    # Geometric resting inside wrong bin (even without pair_force) also rejected.
    ev2, _, bins_xy2, cubes_init2, dists_init2, q_home2 = _setup_evaluator_fixture()
    objs2 = {**dists_init2, **cubes_init2, "GreenCube": (*bins_xy2["BinRight"], 0.026)}
    pf2 = {**{(d, "Table"): 0.65 for d in dists_init2}, ("RedCube", "Table"): 0.49, ("BlueCube", "Table"): 0.49}
    ev2.update(_make_multicolor_frame(dt, obj_xyz=objs2, q=q_home2, pair_forces=pf2))
    assert ev2.success is False
    assert ev2.failure == "wrong_bin_placement:GreenCube:BinRight"


def test_negative_distractor_moved_rotated_or_contacted_rejected_cpu() -> None:
    # 1. Distractor displaced > 15 mm (18 mm).
    ev1, _, _, cubes_init, dists_init, q_home = _setup_evaluator_fixture()
    dt = ev1.spec.physics_dt
    pf0 = {**{(c, "Table"): 0.49 for c in cubes_init}, **{(d, "Table"): 0.65 for d in dists_init}}
    moved = {**cubes_init, **dists_init, "Distractor0": (dists_init["Distractor0"][0] + 0.018, dists_init["Distractor0"][1], dists_init["Distractor0"][2])}
    ev1.update(_make_multicolor_frame(dt, obj_xyz=moved, q=q_home, pair_forces=pf0))
    assert ev1.success is False
    assert ev1.failure == "distractor_displaced:Distractor0"

    # 2. Distractor rotated > 20 deg (25 deg).
    ev2, _, _, cubes_init2, dists_init2, q_home2 = _setup_evaluator_fixture()
    q_rot_xyzw = Rotation.from_euler("z", 25.0, degrees=True).as_quat()
    q_rot_wxyz = (float(q_rot_xyzw[3]), float(q_rot_xyzw[0]), float(q_rot_xyzw[1]), float(q_rot_xyzw[2]))
    ev2.update(
        _make_multicolor_frame(
            dt,
            obj_xyz={**cubes_init2, **dists_init2},
            q=q_home2,
            obj_wxyz={"Distractor1": q_rot_wxyz},
            pair_forces=pf0,
        )
    )
    assert ev2.success is False
    assert ev2.failure == "distractor_displaced:Distractor1"

    # 3. Distractor contacted >= 0.05 N by robot link.
    ev3, _, _, cubes_init3, dists_init3, q_home3 = _setup_evaluator_fixture()
    ev3.update(
        _make_multicolor_frame(
            dt,
            obj_xyz={**cubes_init3, **dists_init3},
            q=q_home3,
            pair_forces=pf0,
            contacts=(("left/gripper", "Distractor2", 0.08),),
        )
    )
    assert ev3.success is False
    assert ev3.failure == "distractor_contact:Distractor2:left/gripper"


def test_negative_identity_tcp_zero_wrist_camera_clearance_and_timestamps_rejected_cpu() -> None:
    emb = canonical_so101_embodiment()
    q_home = home_pose_q_2x6("folded_home_v1")
    c2b = {"RedCube": "BinRight", "BlueCube": "BinCenter", "GreenCube": "BinLeft"}
    bins_xy = {"BinLeft": (-0.18, -0.05), "BinCenter": (0.00, -0.14), "BinRight": (0.18, -0.05)}
    cubes_init = {"RedCube": (-0.32, 0.00, 0.020), "BlueCube": (0.32, 0.00, 0.020), "GreenCube": (-0.39, -0.10, 0.020)}
    dists_init = {"Distractor0": (-0.32, 0.18, 0.0225), "Distractor1": (0.02, 0.21, 0.0245), "Distractor2": (0.34, 0.18, 0.0275)}
    all_init = {**cubes_init, **dists_init}
    pf0 = {**{(c, "Table"): 0.49 for c in cubes_init}, **{(d, "Table"): 0.65 for d in dists_init}}

    # Identity TCP rejected at reset.
    ev_id = MulticolorCubeSortTaskEvaluator(emb.joint_limits_rad, ADJ_PAIRS)
    f_id = _make_multicolor_frame(0.0, obj_xyz=all_init, q=q_home, pair_forces=pf0, identity_tcp=True)
    with pytest.raises(RuntimeError, match="tcp_identity"):
        ev_id.reset(f_id, color_to_bin=c2b, bins_xy_usd=bins_xy, expected_cubes_xyz=cubes_init, expected_distractors_xyz=dists_init, bin_colors_rgb=same_color_bin_rgb(c2b))

    # Zero wrist vector rejected at reset.
    ev_zw = MulticolorCubeSortTaskEvaluator(emb.joint_limits_rad, ADJ_PAIRS)
    f_zw = _make_multicolor_frame(0.0, obj_xyz=all_init, q=q_home, pair_forces=pf0, zero_wrist=True)
    with pytest.raises(RuntimeError, match="wrist_zeros"):
        ev_zw.reset(f_zw, color_to_bin=c2b, bins_xy_usd=bins_xy, expected_cubes_xyz=cubes_init, expected_distractors_xyz=dists_init, bin_colors_rgb=same_color_bin_rgb(c2b))

    # Missing wrist_cam_clearance_m rejected at reset.
    ev_nc = MulticolorCubeSortTaskEvaluator(emb.joint_limits_rad, ADJ_PAIRS)
    f_nc = _make_multicolor_frame(0.0, obj_xyz=all_init, q=q_home, pair_forces=pf0, cam_clr=None)
    with pytest.raises(RuntimeError, match="missing_wrist_camera_clearance"):
        ev_nc.reset(f_nc, color_to_bin=c2b, bins_xy_usd=bins_xy, expected_cubes_xyz=cubes_init, expected_distractors_xyz=dists_init, bin_colors_rgb=same_color_bin_rgb(c2b))

    # Camera clearance < 15 mm during update rejected.
    ev_clip, _, _, ci, di, qh = _setup_evaluator_fixture()
    ev_clip.update(_make_multicolor_frame(ev_clip.spec.physics_dt, obj_xyz={**ci, **di}, q=qh, pair_forces=pf0, cam_clr=(0.012, 0.04)))
    assert ev_clip.failure == "wrist_camera_clearance_clip"

    # Non-monotonic / non-60Hz timestamp rejected.
    ev_ts, _, _, ci2, di2, qh2 = _setup_evaluator_fixture()
    ev_ts.update(_make_multicolor_frame(0.050, obj_xyz={**ci2, **di2}, q=qh2, pair_forces=pf0))
    assert ev_ts.failure == "invalid_frame_timestamp"


def test_negative_tampered_prompt_color_to_bin_and_npz_bytes_rejected_cpu(tmp_path: Path) -> None:
    ev, c2b, bins_xy, cubes_init, dists_init, q_home = _setup_evaluator_fixture()
    _drive_successful_episode(ev, c2b, bins_xy, cubes_init, dists_init, q_home)
    ev_sum = ev.summary()

    cert_npz = tmp_path / "seed970100_cert.npz"
    np.savez_compressed(cert_npz, actions_12=np.zeros((16, 12), dtype=np.float32))
    cert_sha = sha256_file(cert_npz)
    base_rec: dict[str, Any] = {
        "task_id": MULTICOLOR_SORT_TASK_ID,
        "category": "randomized",
        "seed": 970100,
        "accepted": True,
        "strict_passed": True,
        "strict_failure": None,
        "guard_failure": None,
        "row_guard_outcome": "pass",
        "contact_closure_verified": True,
        "cert_npz_path": str(cert_npz),
        "cert_npz_sha256": cert_sha,
        "evaluator_summary": ev_sum,
    }

    # 1. Tampered prompt text rejected.
    rec_bad_prompt = copy.deepcopy(base_rec)
    rec_bad_prompt["evaluator_summary"]["prompt"] = "Match colors: Red->Left, Blue->Center, Green->Right"
    with pytest.raises(ValueError, match="Tampered prompt"):
        validate_multicolor_sort_stage1_record(rec_bad_prompt)

    # 2. Tampered color_to_bin rejected.
    rec_bad_c2b = copy.deepcopy(base_rec)
    rec_bad_c2b["evaluator_summary"]["color_to_bin"] = {
        "RedCube": "BinLeft",
        "BlueCube": "BinCenter",
        "GreenCube": "BinRight",
    }
    with pytest.raises(ValueError, match="same-color material identity|Tampered prompt"):
        validate_multicolor_sort_stage1_record(rec_bad_c2b)

    # 3. Tampered NPZ bytes rejected.
    raw_bytes = bytearray(cert_npz.read_bytes())
    raw_bytes[-1] ^= 0xFF
    cert_npz.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match="tampered"):
        validate_multicolor_sort_stage1_record(base_rec)

    # 4. Tampered prompt at evaluator reset rejected.
    emb = canonical_so101_embodiment()
    ev_bad = MulticolorCubeSortTaskEvaluator(emb.joint_limits_rad, ADJ_PAIRS)
    all_init = {**cubes_init, **dists_init}
    pf0 = {**{(c, "Table"): 0.49 for c in cubes_init}, **{(d, "Table"): 0.65 for d in dists_init}}
    f0 = _make_multicolor_frame(0.0, obj_xyz=all_init, q=q_home, pair_forces=pf0)
    with pytest.raises(RuntimeError, match="prompt_assignment_mismatch"):
        ev_bad.reset(
            f0,
            color_to_bin=c2b,
            bins_xy_usd=bins_xy,
            expected_cubes_xyz=cubes_init,
            expected_distractors_xyz=dists_init,
            prompt="Match colors: Red->Left, Blue->Center, Green->Right",
            bin_colors_rgb=same_color_bin_rgb(c2b),
        )


def test_negative_reserved_seeds_and_invalid_overrides_rejected_cpu() -> None:
    # Reserved seeds across locked40, holdout, clean100_train, and future_dagger must fail closed.
    for reserved_seed in (5000, 5100, 9000, 9100, 940000, 998300):
        res = check_seed_pool_conflicts([reserved_seed], purpose="fresh_generation")
        assert res["ok"] is False, f"Expected reserved seed {reserved_seed} to conflict"
        assert res["conflicts"]

    # Stage 1 validator must also reject a reserved seed.
    ev, c2b, bins_xy, cubes_init, dists_init, q_home = _setup_evaluator_fixture()
    _drive_successful_episode(ev, c2b, bins_xy, cubes_init, dists_init, q_home)
    bad_seed_rec = {
        "task_id": MULTICOLOR_SORT_TASK_ID,
        "seed": 5000,
        "accepted": True,
        "strict_passed": True,
        "strict_failure": None,
        "guard_failure": None,
        "row_guard_outcome": "pass",
        "contact_closure_verified": True,
        "evaluator_summary": ev.summary(),
    }
    with pytest.raises(ValueError, match="reserved pools"):
        validate_multicolor_sort_stage1_record(bad_seed_rec)

    # Invalid overrides rejected.
    with pytest.raises(ValueError, match="Unknown scene_overrides"):
        validate_multicolor_sort_overrides({"not_allowed": 1})
    with pytest.raises(ValueError, match="strict bool"):
        validate_multicolor_sort_overrides({"include_yellow_cube": 1})
    with pytest.raises(ValueError, match="2 or 3"):
        validate_multicolor_sort_overrides({"num_distractors": 4})
    with pytest.raises(ValueError, match="out of allowed bounds"):
        validate_multicolor_sort_overrides({"lift_z_m": 0.25})
    with pytest.raises(ValueError, match="Unknown cube/color"):
        validate_multicolor_sort_overrides({"color_to_bin": {"PurpleCube": "BinLeft", "BlueCube": "BinCenter", "GreenCube": "BinRight"}})
    with pytest.raises(ValueError, match="uniquely"):
        validate_multicolor_sort_overrides({"color_to_bin": {"RedCube": "BinLeft", "BlueCube": "BinLeft", "GreenCube": "BinRight"}})
    with pytest.raises(ValueError, match="out of bounds"):
        validate_multicolor_sort_overrides({"bins_xy_usd": {"BinLeft": [0.5, 0.0]}})
