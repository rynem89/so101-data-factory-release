"""CPU tests for Lane 3: clean-room bimanual tensioned cloth half-fold (UNQUALIFIED / HOLD).

Covers:
  - Fresh multi-seed (970300..970304) planning proving separated dual-arm pinches (>= 0.10 m),
    continuous active inter-pinch tension control within bounds, and calibrated SO-101
    IK / gripper-table / camera-table / inter-arm clearances on the hover-surrogate preview.
  - Synthetic 60 Hz DeformableClothFrame tape evaluation proving bilateral separated pinch,
    tensioned fold arc, final folded IoU / area coverage, corner-pair alignment, edge symmetry,
    crease / layer flatness, post-release settle, and folded-home retreat dwell.
  - Valid conditional deformable scene blueprints on ``mjwarp_vbd`` and ``newton_vbd_coupler``
    (plus ``newton_mjwarp``) with ``DeformableObjectCfg`` + ``CouplerProxyCfg``.
  - Fail-closed negative tests: single-arm pinch, overlapping pinch sets, pinch span < 0.10 m,
    excessive slack, over-stretch tearing, misaligned / low-coverage / crumpled folds,
    placeholder uncalibrated kinematics, camera/torque/contact guards, rigid ``ov_physx`` and
    ``newton_steel`` hard-refused, ``validate_bimanual_cloth_stage1_hold`` refusing live
    dispatch, ``pinch_physically_possible == False`` asserted, reserved seeds rejected, and
    legacy ``cloth_half_fold_v0`` (``cloth_folding.py``) 100% untouched.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.factory.config_loader import _ALLOWED_CONFIG_KEYS
from bimanual_so101.factory.contracts import (
    canonical_so101_embodiment,
    check_seed_pool_conflicts,
)
from bimanual_so101.factory.evaluators_bimanual_cloth import (
    BimanualClothEvalSpec,
    BimanualClothFoldTaskEvaluator,
    DeformableClothFrame,
    evaluate_folded_cloth_geometry,
)
from bimanual_so101.factory.tasks.bimanual_cloth_fold import (
    ALLOWED_BIMANUAL_CLOTH_OVERRIDES,
    BIMANUAL_CLOTH_GENERATOR_ID,
    BIMANUAL_CLOTH_MIN_PINCH_SPAN_M,
    BIMANUAL_CLOTH_PRIM_NAME,
    BIMANUAL_CLOTH_QUALIFICATION,
    BIMANUAL_CLOTH_TASK_ID,
    BimanualTensionedClothFoldGenerator,
    ClothMeshTemplate,
    RectangularClothSpec,
    build_bimanual_cloth_fold_task_spec,
    build_deformable_solver_hold,
    build_pinch_feasibility_hold,
    build_rectangular_cloth_mesh,
    validate_bimanual_cloth_overrides,
)
from bimanual_so101.factory.tasks.legacy_cloth_unavailable import (
    CLOTH_FOLD_TASK_ID, build_cloth_half_fold_task_spec, SoftMimicClothFoldGenerator,
)
from bimanual_so101.schedulegen.kinematics import (
    camera_table_clearance,
    forward_kinematics,
    use_arm_layout,
)
from bimanual_so101.sim.scene_bimanual_cloth import (
    build_bimanual_cloth_deformable_scene_blueprint,
    validate_bimanual_cloth_stage1_hold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FRESH_SEEDS: tuple[int, ...] = (970300, 970301, 970302, 970303, 970304)

_ADJACENT_LINKS = frozenset(
    {
        frozenset(("base", "shoulder")),
        frozenset(("shoulder", "upper_arm")),
        frozenset(("upper_arm", "lower_arm")),
        frozenset(("lower_arm", "wrist")),
        frozenset(("wrist", "gripper")),
        frozenset(("gripper", "jaw")),
    }
)


def _kinematics_from_q(q_2x6: np.ndarray, layout: str = "tabletop_parallel_v1") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tcp = np.zeros((2, 4, 4), dtype=np.float64)
    wrist = np.zeros((2, 3), dtype=np.float64)
    cam_clr = np.zeros(2, dtype=np.float64)
    with use_arm_layout(layout):
        for arm_i, arm_name in enumerate(("left", "right")):
            fk = forward_kinematics(q_2x6[arm_i, :5], arm_name)
            tcp[arm_i] = fk.T_tcp
            wrist[arm_i] = fk.link_points[4]
            cam_clr[arm_i] = float(camera_table_clearance(fk))
    return tcp, wrist, cam_clr


def _deform_cloth_half_fold(
    template: ClothMeshTemplate,
    progress: float,
    *,
    corner_shift_xy_m: tuple[float, float] = (0.0, 0.0),
    right_skew_xy_m: tuple[float, float] = (0.0, 0.0),
    bunch_scale_x: float = 1.0,
    wrinkle_z_amp_m: float = 0.0,
    resting_z_m: float = 0.002,
    upper_layer_z_m: float = 0.004,
) -> np.ndarray:
    """Synthesize a clean geometric cloth fold trajectory at ``progress in [0, 1]``."""
    p = float(np.clip(progress, 0.0, 1.0))
    theta = p * math.pi  # 0 = flat, pi/2 = vertical fold at crease, pi = folded flat onto far half
    local = template.rest_local_xy.copy()
    x_new = local[:, 0].copy()
    y_new = local[:, 1].copy()
    z_new = np.full(len(local), float(resting_z_m), dtype=np.float64)

    upper_mask = local[:, 1] < -1e-9
    y_u = local[upper_mask, 1]  # negative values
    x_u = local[upper_mask, 0]
    r_u = -y_u  # distance from crease line y=0

    # Fold upper half around crease line y = 0.
    y_folded = -r_u * math.cos(theta)
    z_folded = float(resting_z_m) + r_u * math.sin(theta) + (upper_layer_z_m - resting_z_m) * p
    x_folded = x_u * (1.0 + (float(bunch_scale_x) - 1.0) * p)

    # Optional misalignment / skew perturbations for negative tests.
    if abs(corner_shift_xy_m[0]) > 0.0 or abs(corner_shift_xy_m[1]) > 0.0:
        x_folded = x_folded + float(corner_shift_xy_m[0]) * p
        y_folded = y_folded + float(corner_shift_xy_m[1]) * p
    if abs(right_skew_xy_m[0]) > 0.0 or abs(right_skew_xy_m[1]) > 0.0:
        half_w = max(1e-6, 0.5 * float(template.spec.width_x_m))
        right_weight = np.clip((x_u + half_w) / (2.0 * half_w), 0.0, 1.0)
        x_folded = x_folded + float(right_skew_xy_m[0]) * right_weight * p
        y_folded = y_folded + float(right_skew_xy_m[1]) * right_weight * p
    if abs(wrinkle_z_amp_m) > 0.0:
        z_folded = z_folded + float(wrinkle_z_amp_m) * p * np.abs(
            np.sin(2.0 * math.pi * x_u / max(0.05, float(template.spec.width_x_m)))
        )

    x_new[upper_mask] = x_folded
    y_new[upper_mask] = y_folded
    z_new[upper_mask] = z_folded

    world_xy = template.spec.local_xy_to_world(np.column_stack([x_new, y_new]))
    return np.column_stack([world_xy, z_new])


def _run_synthetic_cloth_episode(
    template: ClothMeshTemplate,
    *,
    tension_scale_during_arc: float = 1.01,
    single_arm_only: bool = False,
    overlap_pinch_sets: bool = False,
    collapse_span_m: float | None = None,
    corner_shift_xy_m: tuple[float, float] = (0.0, 0.0),
    right_skew_xy_m: tuple[float, float] = (0.0, 0.0),
    bunch_scale_x: float = 1.0,
    wrinkle_z_amp_m: float = 0.0,
    wrist_cam_override: tuple[float, float] | None = None,
    inject_effort_nm: float | None = None,
    inject_forbidden_contact: tuple[str, str, float] | None = None,
    spec: BimanualClothEvalSpec = BimanualClothEvalSpec(),
) -> BimanualClothFoldTaskEvaluator:
    emb = canonical_so101_embodiment()
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)
    ev = BimanualClothFoldTaskEvaluator(limits, _ADJACENT_LINKS, spec=spec)

    home_q = home_pose_q_2x6("folded_home_v1")
    active_q = home_q.copy()
    active_q[:, 1] = 0.15
    active_q[:, 2] = 0.20
    active_q[:, 3] = 0.85
    active_q[:, 5] = 0.06

    tcp_home, wrist_home, cam_home = _kinematics_from_q(home_q)
    tcp_act, wrist_act, cam_act = _kinematics_from_q(active_q)

    anchors_init = template.spec.pinch_anchor_targets_xy()
    u_hat, _ = template.spec.axes_uv()
    rest_span = float(anchors_init["rest_span_m"])
    l_start = np.array([anchors_init["left_start"][0], anchors_init["left_start"][1], 0.004], dtype=np.float64)
    r_start = np.array([anchors_init["right_start"][0], anchors_init["right_start"][1], 0.004], dtype=np.float64)

    zero_f = np.zeros((2, 2), dtype=np.float64)
    zero_vel = np.zeros_like(template.rest_world_xyz)
    f0 = DeformableClothFrame(
        t_s=0.0,
        cloth_vertices_m=template.rest_world_xyz.copy(),
        cloth_faces=template.faces.copy(),
        pinch_anchors_m=np.vstack([l_start, r_start]),
        pinch_vertex_indices=(template.left_pinch_vertex_ids, template.right_pinch_vertex_ids),
        pinch_contact_forces_n=zero_f.copy(),
        q=home_q.copy(),
        qd=np.zeros((2, 6), dtype=np.float64),
        target=home_q.copy(),
        effort=np.zeros((2, 6), dtype=np.float64),
        gravity=np.zeros((2, 6), dtype=np.float64),
        tcp=tcp_home.copy(),
        desired_tcp=tcp_home.copy(),
        wrist=wrist_home.copy(),
        contacts=((BIMANUAL_CLOTH_PRIM_NAME, "Table", 0.45),),
        wrist_cam_clearance_m=cam_home.copy(),
        cloth_velocities_mps=zero_vel.copy(),
        table_contact_force_n=0.45,
    )
    ev.reset(f0, template)

    dt = spec.physics_dt
    tick = 0

    def _step(
        *,
        verts: np.ndarray,
        anchors_2x3: np.ndarray,
        pinch_f: np.ndarray,
        q_cur: np.ndarray,
        tcp_cur: np.ndarray,
        wrist_cur: np.ndarray,
        cam_cur: np.ndarray,
        vids: tuple[tuple[int, ...], tuple[int, ...]],
        table_f: float,
        vel_mps: np.ndarray,
        effort_val: float = 0.25,
        extra_contacts: tuple[tuple[str, str, float], ...] = (),
    ) -> None:
        nonlocal tick
        tick += 1
        eff_arr = np.full((2, 6), float(effort_val), dtype=np.float64)
        cam_arr = np.asarray(wrist_cam_override if wrist_cam_override is not None else cam_cur, dtype=np.float64)
        contacts: list[tuple[str, str, float]] = []
        if table_f >= 0.05:
            contacts.append((BIMANUAL_CLOTH_PRIM_NAME, "Table", float(table_f)))
        if float(np.max(pinch_f[0])) >= 0.05:
            contacts.append(("left/gripper", BIMANUAL_CLOTH_PRIM_NAME, float(pinch_f[0, 0])))
            contacts.append(("left/jaw", BIMANUAL_CLOTH_PRIM_NAME, float(pinch_f[0, 1])))
        if float(np.max(pinch_f[1])) >= 0.05:
            contacts.append(("right/gripper", BIMANUAL_CLOTH_PRIM_NAME, float(pinch_f[1, 0])))
            contacts.append(("right/jaw", BIMANUAL_CLOTH_PRIM_NAME, float(pinch_f[1, 1])))
        contacts.extend(extra_contacts)
        frame = DeformableClothFrame(
            t_s=tick * dt,
            cloth_vertices_m=verts,
            cloth_faces=template.faces,
            pinch_anchors_m=anchors_2x3,
            pinch_vertex_indices=vids,
            pinch_contact_forces_n=pinch_f,
            q=q_cur,
            qd=np.zeros((2, 6), dtype=np.float64),
            target=q_cur,
            effort=eff_arr,
            gravity=np.zeros((2, 6), dtype=np.float64),
            tcp=tcp_cur,
            desired_tcp=tcp_cur,
            wrist=wrist_cur,
            contacts=tuple(contacts),
            wrist_cam_clearance_m=cam_arr,
            cloth_velocities_mps=vel_mps,
            table_contact_force_n=float(table_f),
        )
        ev.update(frame)

    def _scaled_anchors(mid_xyz: np.ndarray, span_m: float) -> np.ndarray:
        half = 0.5 * float(span_m)
        l_pt = mid_xyz.copy()
        r_pt = mid_xyz.copy()
        l_pt[:2] -= half * u_hat
        r_pt[:2] += half * u_hat
        return np.vstack([l_pt, r_pt])

    dual_f = np.array([[0.35, 0.35], [0.35, 0.35]], dtype=np.float64)
    if single_arm_only:
        dual_f = np.array([[0.35, 0.35], [0.0, 0.0]], dtype=np.float64)

    pinch_vids = (
        (template.left_pinch_vertex_ids, template.left_pinch_vertex_ids)
        if overlap_pinch_sets
        else (template.left_pinch_vertex_ids, template.right_pinch_vertex_ids)
    )

    # Phase 1: Dual bilateral pinch acquisition (0.30 s = 18 ticks).
    mid_start_3d = 0.5 * (l_start + r_start)
    for k in range(18):
        eff_val = inject_effort_nm if (inject_effort_nm is not None and k == 4) else 0.25
        ext = (inject_forbidden_contact,) if (inject_forbidden_contact is not None and k == 4) else ()
        _step(
            verts=template.rest_world_xyz.copy(),
            anchors_2x3=_scaled_anchors(mid_start_3d, rest_span),
            pinch_f=dual_f,
            q_cur=active_q,
            tcp_cur=tcp_act,
            wrist_cur=wrist_act,
            cam_cur=cam_act,
            vids=pinch_vids,
            table_f=0.45,
            vel_mps=zero_vel,
            effort_val=eff_val,
            extra_contacts=ext,
        )
        if ev.failure is not None:
            return ev

    # Phase 2: Tensioned lift + circular-arc fold (0.60 s = 36 ticks).
    mid_goal_xy = 0.5 * (anchors_init["left_goal"] + anchors_init["right_goal"])
    mid_start_xy = mid_start_3d[:2]
    for k in range(36):
        prog = float(k + 1) / 36.0
        verts = _deform_cloth_half_fold(
            template,
            prog,
            corner_shift_xy_m=corner_shift_xy_m,
            right_skew_xy_m=right_skew_xy_m,
            bunch_scale_x=bunch_scale_x,
            wrinkle_z_amp_m=wrinkle_z_amp_m,
        )
        c_xy = (1.0 - prog) * mid_start_xy + prog * mid_goal_xy
        z_arc = 0.055 if prog < 0.85 else 0.012
        span_now = float(collapse_span_m) if collapse_span_m is not None else float(tension_scale_during_arc) * rest_span
        _step(
            verts=verts,
            anchors_2x3=_scaled_anchors(np.array([c_xy[0], c_xy[1], z_arc]), span_now),
            pinch_f=dual_f,
            q_cur=active_q,
            tcp_cur=tcp_act,
            wrist_cur=wrist_act,
            cam_cur=cam_act,
            vids=pinch_vids,
            table_f=0.25,
            vel_mps=np.full_like(zero_vel, 0.05),
        )
        if ev.failure is not None:
            return ev

    # Phase 3: Synchronized release & folded cloth settle dwell (0.60 s = 36 ticks).
    final_verts = _deform_cloth_half_fold(
        template,
        1.0,
        corner_shift_xy_m=corner_shift_xy_m,
        right_skew_xy_m=right_skew_xy_m,
        bunch_scale_x=bunch_scale_x,
        wrinkle_z_amp_m=wrinkle_z_amp_m,
    )
    end_anchors = _scaled_anchors(np.array([mid_goal_xy[0], mid_goal_xy[1], 0.004]), rest_span)
    for _ in range(36):
        _step(
            verts=final_verts,
            anchors_2x3=end_anchors,
            pinch_f=zero_f,
            q_cur=active_q,
            tcp_cur=tcp_act,
            wrist_cur=wrist_act,
            cam_cur=cam_act,
            vids=pinch_vids,
            table_f=0.45,
            vel_mps=zero_vel,
        )
        if ev.failure is not None:
            return ev

    # Phase 4: Dual folded-home retreat dwell (1.10 s = 66 ticks).
    for _ in range(66):
        _step(
            verts=final_verts,
            anchors_2x3=end_anchors,
            pinch_f=zero_f,
            q_cur=home_q,
            tcp_cur=tcp_home,
            wrist_cur=wrist_home,
            cam_cur=cam_home,
            vids=pinch_vids,
            table_f=0.45,
            vel_mps=zero_vel,
        )
        if ev.failure is not None:
            return ev
    return ev


# ---------------------------------------------------------------------------
# Positive tests: multi-seed planning, tension control, clearances, evaluator, blueprint
# ---------------------------------------------------------------------------


def test_fresh_multiseed_bimanual_cloth_plans_tension_and_clearances_cpu() -> None:
    # Fresh seeds 970300..970304 must be strictly disjoint from all pools in manifests/seed_splits.json.
    seed_audit = check_seed_pool_conflicts(FRESH_SEEDS, purpose="fresh_generation")
    assert seed_audit["ok"] is True and seed_audit["conflicts"] == []

    spec = build_bimanual_cloth_fold_task_spec()
    emb = canonical_so101_embodiment()
    gen = BimanualTensionedClothFoldGenerator()

    assert spec.task_id == BIMANUAL_CLOTH_TASK_ID == "bimanual_cloth_fold_v1"
    assert spec.default_generator_id == BIMANUAL_CLOTH_GENERATOR_ID == "bimanual_tensioned_cloth_ik_v1"
    assert spec.arm_mode == "bimanual_coupled"
    assert spec.active_arms == ("left", "right")
    assert spec.qualification == BIMANUAL_CLOTH_QUALIFICATION
    assert spec.qualification.status == "unqualified"
    assert spec.qualification.gpu_physics_qualified is False
    assert spec.qualification.gpu_render_qualified is False
    assert spec.qualification.sim2real_qualified is False

    digests: set[str] = set()
    for idx, seed in enumerate(FRESH_SEEDS):
        cat = "nominal" if idx == 0 else "randomized"
        art = gen.plan_episode(spec, emb, seed, category=cat)
        assert art.task_id == BIMANUAL_CLOTH_TASK_ID
        assert art.generator_id == BIMANUAL_CLOTH_GENERATOR_ID
        assert art.qualification_status == "unqualified"
        assert art.stage1_handoff_supported is False
        assert art.certification_status == "cpu_hover_surrogate_kinematic_preview_not_physically_certified"
        assert art.cpu_gates_passed is True
        assert art.is_eligible() is True
        assert 0 < art.num_steps <= spec.max_plan_steps
        digests.add(art.scene_digest)

        # Calibrated SO-101 clearances on hover-surrogate preview.
        clr = art.clearance_report
        assert clr["bounds_valid"] is True
        assert clr["within_max_plan_steps"] is True
        assert clr["min_gripper_table_clearance_mm"] >= 8.5
        assert clr["min_camera_table_clearance_mm"] >= 15.0
        assert clr["min_inter_arm_clearance_mm"] >= 14.0
        assert art.scene_params["max_ik_err_mm"] <= 3.0

        # Separated dual-arm pinches (>= 0.10 m) and continuous inter-pinch tension bounds.
        ten = art.scene_params["tension_control_summary"]
        assert ten["min_span_ge_100mm"] is True
        assert ten["all_tension_bounds_satisfied"] is True
        assert ten["min_pinch_span_m"] >= BIMANUAL_CLOTH_MIN_PINCH_SPAN_M
        assert ten["min_tension_ratio"] >= ten["min_allowed_tension_ratio"]
        assert ten["max_tension_ratio"] <= ten["max_allowed_tension_ratio"]
        assert ten["min_slack_margin"] >= 0.0
        assert ten["min_stretch_margin"] >= 0.0
        assert ten["active_tick_count"] >= 20

        # Per-tick telemetry arrays present and consistent.
        for key in ("pinch_span_m", "tension_ratio", "slack_margin", "stretch_margin", "active_tension_mask"):
            assert key in art.extra_arrays
            assert len(art.extra_arrays[key]) == art.num_steps
        mask = art.extra_arrays["active_tension_mask"]
        assert bool(np.all(art.extra_arrays["pinch_span_m"][mask] >= BIMANUAL_CLOTH_MIN_PINCH_SPAN_M))
        assert bool(np.all(art.extra_arrays["slack_margin"][mask] >= -1e-6))
        assert bool(np.all(art.extra_arrays["stretch_margin"][mask] >= -1e-6))

        # Explicit physical & solver HOLDs + clean-room ownership separation.
        p_hold = art.scene_params["pinch_feasibility_hold"]
        s_hold = art.scene_params["deformable_solver_hold"]
        own = art.scene_params["ownership_and_license"]
        assert p_hold["hold_active"] is True
        assert p_hold["pinch_physically_possible"] is False
        assert p_hold["native_physx_hull_gap_mm"] == pytest.approx(18.75, abs=0.01)
        assert p_hold["newton_ready_hull_gap_mm"] == pytest.approx(21.66, abs=0.01)
        assert p_hold["effective_bilateral_contact_thickness_mm"] == pytest.approx(4.0, abs=0.01)
        assert s_hold["hold_active"] is True
        assert s_hold["coupler_solver_parity_verified"] is False
        assert own["clean_room_original"] is True
        assert own["public_release_excluded"] is False
        assert own["legacy_v0_license_hold_separate"] is True

    # Each fresh seed produces a distinct deterministic effective scene digest.
    assert len(digests) == len(FRESH_SEEDS)
    art_repeat = gen.plan_episode(spec, emb, FRESH_SEEDS[1], category="randomized")
    art_first = gen.plan_episode(spec, emb, FRESH_SEEDS[1], category="randomized")
    assert art_repeat.scene_digest == art_first.scene_digest
    assert np.array_equal(art_repeat.joint_targets_12d, art_first.joint_targets_12d)


def test_synthetic_deformable_cloth_tape_positive_evaluation_cpu() -> None:
    cloth_spec = RectangularClothSpec(
        center_x_m=0.005,
        center_y_m=-0.115,
        width_x_m=0.22,
        depth_y_m=0.14,
        yaw_rad=math.radians(5.0),
    )
    template = build_rectangular_cloth_mesh(cloth_spec)
    assert not (set(template.left_pinch_vertex_ids) & set(template.right_pinch_vertex_ids))

    ev = _run_synthetic_cloth_episode(template, tension_scale_during_arc=1.012)
    assert ev.success is True, f"Expected passing cloth fold evaluation, got failure={ev.failure}, summary={ev.summary()}"
    assert ev.failure is None
    assert ev.phase == "cloth_fold_home_settled"

    s = ev.summary()
    assert s["qualification_status"] == "unqualified"
    assert s["gpu_physics_qualified"] is False
    assert s["gpu_render_qualified"] is False
    assert s["sim2real_qualified"] is False
    assert s["pinch_feasibility_hold"]["pinch_physically_possible"] is False
    assert s["pinch_feasibility_hold"]["hold_active"] is True
    assert s["deformable_solver_hold"]["hold_active"] is True
    assert s["camera_clearance_verified"] is True
    assert s["min_active_pinch_span_m"] >= BIMANUAL_CLOTH_MIN_PINCH_SPAN_M
    assert s["min_slack_margin"] >= 0.0
    assert s["min_stretch_margin"] >= 0.0
    fm = s["final_fold_metrics"]
    assert fm is not None and fm["passed"] is True
    assert fm["folded_iou"] >= 0.90
    assert fm["target_area_coverage"] >= 0.90
    assert fm["corner_pair_mean_error_mm"] <= 2.0
    assert fm["edge_symmetry_error_mm"] <= 2.0
    assert fm["crease_straightness_mm"] <= 2.0
    assert fm["layer_flatness_z_std_mm"] <= 1.0


@pytest.mark.parametrize("backend", ("mjwarp_vbd", "newton_vbd_coupler", "newton_mjwarp"))
def test_deformable_scene_blueprint_valid_backends_cpu(backend: str) -> None:
    bp = build_bimanual_cloth_deformable_scene_blueprint(
        physics_backend=backend,
        renderer_variant="newton_warp",
        enable_cameras=True,
    )
    assert bp.task_id == BIMANUAL_CLOTH_TASK_ID
    assert bp.physics_backend == backend
    assert bp.renderer_variant == "newton_warp"
    assert type(bp.scene.fold_cloth).__name__ == "DeformableObjectCfg"
    assert type(bp.sim.physics.solver_cfg).__name__ == "CouplerProxyCfg"
    assert bp.contact_sensors_enabled is False
    assert bp.qualification_status == "unqualified"
    assert bp.gpu_physics_qualified is False
    assert bp.gpu_render_qualified is False
    assert bp.sim2real_qualified is False
    assert bp.live_gpu_qualified is False
    assert bp.live_authorized is False
    assert bp.clean_room_original is True
    assert bp.public_release_excluded is False
    assert bp.pinch_feasibility_hold["pinch_physically_possible"] is False
    assert bp.pinch_feasibility_hold["hold_active"] is True
    assert bp.deformable_solver_hold["hold_active"] is True
    assert "kg/m^2" in bp.material_density_units


def test_example_yaml_config_matches_factory_schema_and_fresh_seed_cpu() -> None:
    cfg_path = REPO_ROOT / "configs/factory/examples/bimanual_cloth_fold_n1_hold.yaml"
    assert cfg_path.is_file()
    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    assert set(doc.keys()).issubset(_ALLOWED_CONFIG_KEYS)
    assert doc["schema_version"] == "so101_factory_config_v1"
    assert doc["task_id"] == BIMANUAL_CLOTH_TASK_ID
    assert doc["generator_id"] == BIMANUAL_CLOTH_GENERATOR_ID
    assert doc["seed_base"] == 970300
    assert check_seed_pool_conflicts([doc["seed_base"]], purpose="fresh_generation")["ok"] is True
    clean_ov = validate_bimanual_cloth_overrides(doc["scene_overrides"])
    assert set(clean_ov.keys()).issubset(ALLOWED_BIMANUAL_CLOTH_OVERRIDES)


# ---------------------------------------------------------------------------
# Negative tests: evaluator physics/tension/shape rejections, guards, HOLDs, legacy preservation
# ---------------------------------------------------------------------------


def test_negative_single_arm_pinch_and_overlap_and_collapsed_span_rejected_cpu() -> None:
    template = build_rectangular_cloth_mesh(RectangularClothSpec())

    # 1. Single-arm pinch rejected.
    ev_single = _run_synthetic_cloth_episode(template, single_arm_only=True)
    assert ev_single.success is False
    assert ev_single.failure == "single_arm_pinch_rejected"

    # 2. Overlapping left/right pinch vertex sets rejected.
    ev_overlap = _run_synthetic_cloth_episode(template, overlap_pinch_sets=True)
    assert ev_overlap.success is False
    assert ev_overlap.failure == "overlapping_pinch_vertex_sets"

    # 3. Inter-pinch separation below 0.10 m rejected.
    ev_close = _run_synthetic_cloth_episode(template, collapse_span_m=0.075)
    assert ev_close.success is False
    assert ev_close.failure == "pinch_separation_below_min"


def test_negative_excessive_slack_and_overstretch_tearing_rejected_cpu() -> None:
    template = build_rectangular_cloth_mesh(RectangularClothSpec())

    # 1. Excessive slack collapse (< 1 - max_slack_ratio = 0.94) rejected.
    ev_slack = _run_synthetic_cloth_episode(template, tension_scale_during_arc=0.82)
    assert ev_slack.success is False
    assert ev_slack.failure is not None and ev_slack.failure.startswith("excessive_cloth_slack")
    assert ev_slack.flags["continuous_tension_preserved"] is False

    # 2. Over-stretch tearing (> 1 + max_stretch_ratio = 1.05) rejected.
    ev_tear = _run_synthetic_cloth_episode(template, tension_scale_during_arc=1.14)
    assert ev_tear.success is False
    assert ev_tear.failure is not None and ev_tear.failure.startswith("excessive_cloth_stretch_tear")
    assert ev_tear.flags["continuous_tension_preserved"] is False


def test_negative_misaligned_low_coverage_and_wrinkled_folds_rejected_cpu() -> None:
    template = build_rectangular_cloth_mesh(RectangularClothSpec())

    # 1. Unfolded flat cloth fails IoU / alignment directly in geometry evaluator.
    unfolded = evaluate_folded_cloth_geometry(template.rest_world_xyz, template.faces, template)
    assert unfolded["passed"] is False
    assert "folded_iou" in unfolded["failed_checks"]
    assert "corner_alignment" in unfolded["failed_checks"]

    # 2. Misaligned shifted fold rejected by evaluator.
    ev_shift = _run_synthetic_cloth_episode(template, corner_shift_xy_m=(0.035, -0.030))
    assert ev_shift.success is False
    assert ev_shift.failure is not None and ev_shift.failure.startswith("fold_quality_rejected:")
    assert ev_shift.final_fold_metrics is not None and ev_shift.final_fold_metrics["passed"] is False

    # 3. Bunched / low-coverage fold rejected by evaluator.
    ev_bunch = _run_synthetic_cloth_episode(template, bunch_scale_x=0.55)
    assert ev_bunch.success is False
    assert ev_bunch.failure is not None and ev_bunch.failure.startswith("fold_quality_rejected:")

    # 4. Skewed / asymmetric fold rejected by evaluator.
    ev_skew = _run_synthetic_cloth_episode(template, right_skew_xy_m=(0.0, -0.032))
    assert ev_skew.success is False
    assert ev_skew.failure is not None and ev_skew.failure.startswith("fold_quality_rejected:")

    # 5. Heavily wrinkled / tented fold rejected by crease/layer flatness check.
    ev_wrinkle = _run_synthetic_cloth_episode(template, wrinkle_z_amp_m=0.032)
    assert ev_wrinkle.success is False
    assert ev_wrinkle.failure is not None and "crease_layer_flatness" in ev_wrinkle.failure


def test_negative_kinematics_camera_torque_and_contact_guards_cpu() -> None:
    template = build_rectangular_cloth_mesh(RectangularClothSpec())

    # 1. Wrist-camera clearance clip rejected.
    ev_cam = _run_synthetic_cloth_episode(template, wrist_cam_override=(0.008, 0.18))
    assert ev_cam.success is False
    assert ev_cam.failure == "wrist_camera_clearance_clip"

    # 2. Actuator effort limit exceeded rejected.
    ev_eff = _run_synthetic_cloth_episode(template, inject_effort_nm=5.0)
    assert ev_eff.success is False
    assert ev_eff.failure == "actuator_limit"

    # 3. Forbidden inter-arm collision contact rejected.
    ev_col = _run_synthetic_cloth_episode(template, inject_forbidden_contact=("left/wrist", "right/wrist", 0.5))
    assert ev_col.success is False
    assert ev_col.failure == "forbidden_contact:left/wrist:right/wrist"

    # 4. require_measured_kinematics=True refuses placeholder identity TCP / zero wrist / missing cam clearance.
    home_q = home_pose_q_2x6("folded_home_v1")
    anchors = template.spec.pinch_anchor_targets_xy()
    bad_frame = DeformableClothFrame(
        t_s=0.0,
        cloth_vertices_m=template.rest_world_xyz.copy(),
        cloth_faces=template.faces.copy(),
        pinch_anchors_m=np.array(
            [
                [anchors["left_start"][0], anchors["left_start"][1], 0.004],
                [anchors["right_start"][0], anchors["right_start"][1], 0.004],
            ]
        ),
        pinch_vertex_indices=(template.left_pinch_vertex_ids, template.right_pinch_vertex_ids),
        pinch_contact_forces_n=np.zeros((2, 2)),
        q=home_q,
        qd=np.zeros((2, 6)),
        target=home_q,
        effort=np.zeros((2, 6)),
        gravity=np.zeros((2, 6)),
        tcp=np.repeat(np.eye(4)[None, :, :], 2, axis=0),
        desired_tcp=np.repeat(np.eye(4)[None, :, :], 2, axis=0),
        wrist=np.zeros((2, 3)),
        wrist_cam_clearance_m=np.array([0.15, 0.15]),
        table_contact_force_n=0.45,
    )
    with pytest.raises(ValueError, match="placeholder_uncalibrated_kinematics"):
        bad_frame.validate(require_measured_kinematics=True)


def test_negative_rigid_backends_optix_and_stage1_hold_refused_cpu() -> None:
    # 1. Rigid-only backends ov_physx and newton_steel hard-refused with ValueError.
    for rigid_backend in ("ov_physx", "newton_steel"):
        with pytest.raises(ValueError, match="hard-refuses rigid-only physics_backend"):
            build_bimanual_cloth_deformable_scene_blueprint(physics_backend=rigid_backend)

    # 2. NewtonOptixRenderer refused when cameras enabled.
    with pytest.raises(ValueError, match="newton_optix"):
        build_bimanual_cloth_deformable_scene_blueprint(
            physics_backend="mjwarp_vbd",
            renderer_variant="newton_optix",
            enable_cameras=True,
        )

    # 3. validate_bimanual_cloth_stage1_hold refuses live dispatch (both rigid & deformable backends).
    for backend in ("ov_physx", "newton_steel", "mjwarp_vbd", "newton_vbd_coupler"):
        for stage in ("stage1", "stage2"):
            with pytest.raises(ValueError, match="HOLD"):
                validate_bimanual_cloth_stage1_hold(
                    physics_backend=backend,
                    stage=stage,
                    request_live_dispatch=True,
                )
            verdict = validate_bimanual_cloth_stage1_hold(
                physics_backend=backend,
                stage=stage,
                request_live_dispatch=True,
                raise_on_hold=False,
            )
            assert verdict["status"] == "HOLD"
            assert verdict["stage1_dispatch_allowed"] is False
            assert verdict["stage2_dispatch_allowed"] is False
            assert verdict["live_authorized"] is False
            assert verdict["pinch_feasibility_hold"]["pinch_physically_possible"] is False
            assert verdict["deformable_solver_hold"]["hold_active"] is True


def test_pinch_feasibility_facts_and_reserved_seeds_and_legacy_untouched_cpu() -> None:
    # 1. Explicit pinch_physically_possible == False and parity with calibrated SO-101 USD facts.
    hold = build_pinch_feasibility_hold(jaw_pinch_rad=0.06, particle_radius_m=0.002, shape_margin_m=0.0)
    assert hold["pinch_physically_possible"] is False
    assert hold["hold_active"] is True
    assert hold["native_physx_hull_gap_mm"] == 18.75
    assert hold["newton_ready_hull_gap_mm"] == 21.66
    assert hold["effective_bilateral_contact_thickness_mm"] == 4.0
    assert hold["hard_stop_neg10deg_native_gap_mm"] == 0.51
    assert hold["hard_stop_neg10deg_newton_gap_mm"] == 3.24
    assert build_deformable_solver_hold()["hold_active"] is True

    # 2. Reserved / protected seeds rejected by BimanualTensionedClothFoldGenerator.
    spec = build_bimanual_cloth_fold_task_spec()
    emb = canonical_so101_embodiment()
    gen = BimanualTensionedClothFoldGenerator()
    for reserved_seed in (5000, 9000, 940000, 962100, 998300):
        with pytest.raises(ValueError, match="conflicts with reserved/protected seed pool"):
            gen.plan_episode(spec, emb, reserved_seed, category="nominal")

    # 3. Override validator rejects invalid spans, unknown keys, and inconsistent tension bounds.
    with pytest.raises(ValueError, match="Unknown scene_overrides"):
        validate_bimanual_cloth_overrides({"bogus_key": 1.0})
    with pytest.raises(ValueError, match="below minimum separated pinch span"):
        validate_bimanual_cloth_overrides({"cloth_width_x_m": 0.14, "pinch_edge_inset_m": 0.025})
    with pytest.raises(ValueError, match="target_tension_ratio"):
        validate_bimanual_cloth_overrides({"max_stretch_ratio": 0.02, "target_tension_ratio": 1.03})

    # 4. No legacy implementation is distributed; compatibility path must refuse.
    legacy_spec=build_cloth_half_fold_task_spec()
    assert legacy_spec.task_id==CLOTH_FOLD_TASK_ID=="cloth_half_fold_v0"
    assert not (REPO_ROOT/"src/bimanual_so101/factory/tasks/cloth_folding.py").exists()
    assert any("EXCLUDED FROM PUBLIC RELEASE" in b for b in legacy_spec.qualification.blockers)
    with pytest.raises(NotImplementedError,match="EXCLUDED"):
        SoftMimicClothFoldGenerator().plan_episode(legacy_spec,emb,985110)
