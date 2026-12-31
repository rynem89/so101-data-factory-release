"""CPU-only verification for cooperative_stack_native_v0 scene, evaluator, replan, kernel, and CLI.

Zero GPU, Kit, Torch, or live physics execution. Never claims live qualification.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.core.task_contract import ENV_PROFILE_HYBRID_LEGACY_OVERHEAD, NATIVE_ARM_JOINT_NAMES, to_native_arm_targets
from bimanual_so101.data.batched_factory import _execute_guarded_task_stage1_batch
from bimanual_so101.factory.contracts import canonical_so101_embodiment
from bimanual_so101.factory.profiles import CANONICAL_CALIBRATION_ID, validate_stage1_cert_gate
from bimanual_so101.factory.task_evaluators import CooperativeStackTaskEvaluator, MultiObjectFrame
from bimanual_so101.factory.tasks import TASK_REGISTRY, get_task_spec
from bimanual_so101.factory.tasks.cooperative_stack_native import (
    COOPERATIVE_STACK_NATIVE_GENERATOR_ID,
    COOPERATIVE_STACK_NATIVE_TASK_ID,
    MeasuredBaseSettleState,
    compute_phase2_tape_sha256,
    replan_left_stack_from_measured_base,
)
from bimanual_so101.sim.task_scene_builders import build_task_native_scene_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]
import tempfile as _tf
COOP_NATIVE_CFG = Path(_tf.gettempdir()) / "so101_cooperative_stack_native_n1_hold.yaml"
COOP_NATIVE_CFG.write_text(
    "schema_version: so101_factory_config_v1\n"
    "task_id: cooperative_stack_native_v0\n"
    "profile_id: canonical_n1\n"
    "physics_backend: ov_physx\n"
    "renderer_variant: ovrtx_pathtraced\n"
    "category: nominal\n"
    "count: 1\n"
    "seed_base: 990500\n"
    "allow_unqualified: true\n",
    encoding="utf-8",
)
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


def _cli(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _measured_tcp_pair(shift_x: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = np.eye(4, dtype=np.float64)
    t0[:3, 3] = [0.15 + shift_x, 0.22, 0.18]
    t1 = np.eye(4, dtype=np.float64)
    t1[:3, 3] = [-0.15 + shift_x, -0.22, 0.18]
    tcp = np.stack([t0, t1], axis=0)
    wrist = np.array([[0.12 + shift_x, 0.20, 0.21], [-0.12 + shift_x, -0.20, 0.21]], dtype=np.float64)
    return tcp, tcp.copy(), wrist


def _make_frame(
    t_s: float,
    *,
    red_xyz: tuple[float, float, float],
    base_xyz: tuple[float, float, float],
    q: np.ndarray,
    red_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    base_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    base_lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    red_pads: np.ndarray | None = None,
    base_pads: np.ndarray | None = None,
    pair_forces: dict[tuple[str, str], float] | None = None,
    contacts: tuple[tuple[str, str, float], ...] = (),
    cam_clr: tuple[float, float] = (0.04, 0.04),
    identity_tcp: bool = False,
) -> MultiObjectFrame:
    red = np.zeros(13, dtype=np.float64)
    red[:3] = red_xyz
    red[3:7] = red_wxyz
    base = np.zeros(13, dtype=np.float64)
    base[:3] = base_xyz
    base[3:7] = base_wxyz
    base[7:10] = base_lin_vel
    if identity_tcp:
        tcp = np.stack([np.eye(4), np.eye(4)], axis=0)
        des_tcp = tcp.copy()
        wrist = np.zeros((2, 3), dtype=np.float64)
    else:
        tcp, des_tcp, wrist = _measured_tcp_pair()
    pf = (
        dict(pair_forces)
        if pair_forces is not None
        else {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69}
    )
    return MultiObjectFrame(
        t_s=float(t_s),
        objects={"RedCube": red, "BlueBaseBlock": base},
        q=np.asarray(q, dtype=np.float64).reshape(2, 6),
        qd=np.zeros((2, 6), dtype=np.float64),
        target=np.asarray(q, dtype=np.float64).reshape(2, 6),
        effort=np.zeros((2, 6), dtype=np.float64),
        gravity=np.zeros((2, 6), dtype=np.float64),
        tcp=tcp,
        desired_tcp=des_tcp,
        wrist=wrist,
        object_pad_forces={
            "RedCube": np.zeros((2, 2), dtype=np.float64) if red_pads is None else np.asarray(red_pads, dtype=np.float64),
            "BlueBaseBlock": np.zeros((2, 2), dtype=np.float64) if base_pads is None else np.asarray(base_pads, dtype=np.float64),
        },
        pair_forces=pf,
        contacts=contacts,
        wrist_cam_clearance_m=np.asarray(cam_clr, dtype=np.float64),
    )


def _valid_measured_base(
    *,
    source: str = "measured_physics_state",
    xy: tuple[float, float] = (-0.036, -0.233),
    z: float = 0.020,
    yaw_deg: float = 1.5,
    tilt_deg: float = 0.0,
    settle_dwell_s: float = 0.55,
    right_home_dwell_s: float = 1.05,
    max_pad_n: float = 0.0,
) -> MeasuredBaseSettleState:
    rot = Rotation.from_euler("zx", [yaw_deg, tilt_deg], degrees=True)
    qx, qy, qz, qw = rot.as_quat().tolist()
    return MeasuredBaseSettleState(
        source=source,
        t_s=15.0,
        base_pose_xyzw=(xy[0], xy[1], z, qx, qy, qz, qw),
        base_lin_vel_mps=(0.0, 0.0, 0.0),
        base_ang_vel_rad_s=(0.0, 0.0, 0.0),
        base_table_force_n=0.69,
        max_gripper_pad_force_n=max_pad_n,
        settle_dwell_s=settle_dwell_s,
        right_home_dwell_s=right_home_dwell_s,
        right_home_max_err_deg=0.2,
        left_parked_max_drift_deg=0.1,
        requested_target_xy_usd=(-0.04, -0.23),
    )


def _run_synthetic_two_phase_episode(ev: CooperativeStackTaskEvaluator) -> tuple[float, list[np.ndarray]]:
    home = home_pose_q_2x6("folded_home_v1")
    red_init = (-0.34, -0.10, 0.020)
    base_init = (0.34, -0.10, 0.020)
    base_placed = (-0.038, -0.231, 0.020)
    red_stacked = (-0.037, -0.231, 0.060)
    dt = 1.0 / 60.0
    t = 0.0
    ev.reset(_make_frame(t, red_xyz=red_init, base_xyz=base_init, q=home), red_init[:2], base_init[:2], (-0.04, -0.23))

    q_right_active = home.copy()
    q_right_active[1, 1] += 0.25
    q_left_active = home.copy()
    q_left_active[0, 1] += 0.25
    r_grip_base = np.array([[0.0, 0.0], [0.4, 0.4]], dtype=np.float64)
    l_grip_red = np.array([[0.4, 0.4], [0.0, 0.0]], dtype=np.float64)
    samples: list[np.ndarray] = []

    def _tick(**kw: Any) -> None:
        nonlocal t
        t += dt
        ev.update(_make_frame(t, **kw))
        samples.append(np.array([kw["red_xyz"], kw["base_xyz"]], dtype=np.float64))

    # Phase 1: right lifts BlueBaseBlock (32 ticks), places & settles (32 ticks), returns home (62 ticks).
    for _ in range(32):
        _tick(red_xyz=red_init, base_xyz=(0.34, -0.10, 0.09), q=q_right_active, base_pads=r_grip_base, pair_forces={("RedCube", "Table"): 0.49})
    for _ in range(32):
        _tick(red_xyz=red_init, base_xyz=base_placed, q=q_right_active)
    for _ in range(62):
        _tick(red_xyz=red_init, base_xyz=base_placed, q=home)
    assert ev.flags["right_home_handoff"] is True
    assert ev.measured_base_handoff is not None

    # Phase 2: left lifts RedCube (32 ticks), stacks on BlueBaseBlock (32 ticks), retreats home (62 ticks).
    for _ in range(32):
        _tick(red_xyz=(-0.34, -0.10, 0.09), base_xyz=base_placed, q=q_left_active, red_pads=l_grip_red, pair_forces={("BlueBaseBlock", "Table"): 0.69})
    for _ in range(32):
        _tick(red_xyz=red_stacked, base_xyz=base_placed, q=q_left_active, pair_forces={("RedCube", "BlueBaseBlock"): 0.49, ("BlueBaseBlock", "Table"): 1.18})
    for _ in range(62):
        _tick(red_xyz=red_stacked, base_xyz=base_placed, q=home, pair_forces={("RedCube", "BlueBaseBlock"): 0.49, ("BlueBaseBlock", "Table"): 1.18})
    return t, samples


def test_five_existing_task_statuses_preserved_and_native_coop_unqualified() -> None:
    expected_existing = {
        "cube_handover_v1": ("gpu_qualified", True, True),
        "cube_stack_v1": ("cpu_verified_only", False, False),
        "bimanual_cube_sort_v1": ("cpu_verified_only", False, False),
        "cooperative_stack_cpu_v0": ("unqualified", False, False),
    }
    for tid, (status, gpu_p, gpu_r) in expected_existing.items():
        spec = get_task_spec(tid)
        assert spec.qualification.status == status, tid
        assert spec.qualification.gpu_physics_qualified is gpu_p, tid
        assert spec.qualification.gpu_render_qualified is gpu_r, tid

    coop_native = TASK_REGISTRY[COOPERATIVE_STACK_NATIVE_TASK_ID]
    assert coop_native.default_generator_id == COOPERATIVE_STACK_NATIVE_GENERATOR_ID
    assert coop_native.qualification.status == "unqualified"
    assert coop_native.qualification.gpu_physics_qualified is False
    assert coop_native.qualification.gpu_render_qualified is False


@pytest.mark.sim_deps
def test_cooperative_stack_native_scene_builder_and_overrides() -> None:
    ns = build_task_native_scene_cfg(
        COOPERATIVE_STACK_NATIVE_TASK_ID,
        physics_backend="ov_physx",
        renderer_variant="ovrtx_pathtraced",
        num_envs=1,
        enable_cameras=True,
        enable_contacts=True,
        scene_overrides={
            "right_cube_xy_usd": [0.342, -0.098],
            "left_cube_xy_usd": [-0.338, -0.102],
            "stack_target_xy_usd": [-0.039, -0.231],
            "left_cube_yaw_deg": 1.0,
            "right_cube_yaw_deg": -1.0,
        },
    )
    assert type(ns.scene).__name__ == "CooperativeStackSceneCfg"
    assert ns.canonical_qualified is False
    assert ns.dynamic_prims == ("RedCube", "BlueBaseBlock")
    assert ns.static_prims == ("Table",)
    assert len(ns.contact_bindings) == 16
    assert ns.scene.red_cube.init_state.pos == pytest.approx((-0.338, -0.102, 0.020))
    assert ns.scene.blue_base_block.init_state.pos == pytest.approx((0.342, -0.098, 0.020))
    assert ns.stack_target_xy_usd == pytest.approx((-0.039, -0.231))

    with pytest.raises(ValueError):
        build_task_native_scene_cfg(
            COOPERATIVE_STACK_NATIVE_TASK_ID,
            physics_backend="ov_physx",
            scene_overrides={"stack_target_xy_usd": [0.5, 0.5]},
        )
    with pytest.raises(ValueError):
        build_task_native_scene_cfg("cooperative_stack_cpu_v0", physics_backend="ov_physx")


def test_measured_base_settle_validation_and_online_phase2_replan() -> None:
    emb = canonical_so101_embodiment()
    mb_nom = _valid_measured_base(xy=(-0.04, -0.23), yaw_deg=0.0)
    mb_pert = _valid_measured_base(xy=(-0.036, -0.233), yaw_deg=1.5)
    res_nom = replan_left_stack_from_measured_base(
        measured_base=mb_nom,
        left_cube_xy_usd=(-0.34, -0.10),
        left_cube_yaw_deg=0.0,
        embodiment=emb,
        seed=1007800,
        phase1_steps_executed=480,
    )
    res_pert = replan_left_stack_from_measured_base(
        measured_base=mb_pert,
        left_cube_xy_usd=(-0.34, -0.10),
        left_cube_yaw_deg=0.0,
        embodiment=emb,
        seed=1007800,
        phase1_steps_executed=480,
    )
    assert res_pert.used_measured_pose is True
    assert res_pert.replan_from_measured_base is True
    assert all(res_pert.clearance_report["checks"].values())
    assert res_pert.phase2_motion_sha256 != res_nom.phase2_motion_sha256
    assert np.all(res_pert.phase2_tape_12d[:, 6:] == np.asarray(emb.q_home_right_rad, dtype=np.float64))

    # Negatives: predicted source, tilted, drifted, unsettled, short home dwell, pad still touching, horizon overflow.
    for bad in (
        _valid_measured_base(source="predicted_fk"),
        _valid_measured_base(tilt_deg=20.0),
        _valid_measured_base(xy=(0.0, -0.23)),
        _valid_measured_base(settle_dwell_s=0.2),
        _valid_measured_base(right_home_dwell_s=0.3),
        _valid_measured_base(max_pad_n=0.5),
    ):
        with pytest.raises(ValueError):
            bad.validate()
    with pytest.raises(ValueError, match="max_total_steps"):
        replan_left_stack_from_measured_base(
            measured_base=mb_pert,
            left_cube_xy_usd=(-0.34, -0.10),
            left_cube_yaw_deg=0.0,
            embodiment=emb,
            seed=1007800,
            phase1_steps_executed=1200,
        )


def test_cooperative_evaluator_positive_and_negatives() -> None:
    emb = canonical_so101_embodiment()
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)
    ev = CooperativeStackTaskEvaluator(limits, ADJ_PAIRS)
    _run_synthetic_two_phase_episode(ev)
    assert ev.success is True
    assert ev.failure is None
    assert all(ev.flags.values())
    summ = ev.summary()
    assert summ["terminal_phase"] == "cooperative_stack_home_settled"
    assert summ["measured_base_handoff"]["used_measured_pose"] is True
    assert summ["camera_clearance_verified"] is True

    home = home_pose_q_2x6("folded_home_v1")
    dt = 1.0 / 60.0

    def _fresh_ev() -> CooperativeStackTaskEvaluator:
        e = CooperativeStackTaskEvaluator(limits, ADJ_PAIRS)
        e.reset(_make_frame(0.0, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(0.34, -0.10, 0.020), q=home), (-0.34, -0.10), (0.34, -0.10), (-0.04, -0.23))
        return e

    # Negative: left moves prematurely in Phase 1.
    e1 = _fresh_ev()
    q_bad_l = home.copy()
    q_bad_l[0, 1] += 0.2
    e1.update(_make_frame(dt, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(0.34, -0.10, 0.020), q=q_bad_l))
    assert e1.failure == "left_arm_unparked_during_phase1" and e1.flags["phase_turn_taking_preserved"] is False

    # Negative: Phase 1 forbidden contact right/gripper:RedCube.
    e2 = _fresh_ev()
    e2.update(_make_frame(dt, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(0.34, -0.10, 0.020), q=home, contacts=(("right/gripper", "RedCube", 0.4),)))
    assert e2.failure == "forbidden_contact:right/gripper:RedCube"

    # Negative: repeated timestamp, identity TCP, camera clearance clip.
    e3 = _fresh_ev()
    e3.update(_make_frame(0.0, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(0.34, -0.10, 0.020), q=home))
    assert e3.failure == "invalid_frame_timestamp"

    e4 = _fresh_ev()
    e4.update(_make_frame(dt, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(0.34, -0.10, 0.020), q=home, identity_tcp=True))
    assert e4.failure is not None and "placeholder_uncalibrated_kinematics" in e4.failure

    e5 = _fresh_ev()
    e5.update(_make_frame(dt, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(0.34, -0.10, 0.020), q=home, cam_clr=(0.010, 0.04)))
    assert e5.failure == "wrist_camera_clearance_clip"

    # Negative: Phase 2 right arm unparked, forbidden BlueBaseBlock contact, and base displaced.
    def _after_handoff_ev() -> tuple[CooperativeStackTaskEvaluator, float]:
        e = _fresh_ev()
        t = 0.0
        qr = home.copy()
        qr[1, 1] += 0.25
        bp = (-0.038, -0.231, 0.020)
        for _ in range(32):
            t += dt
            e.update(_make_frame(t, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(0.34, -0.10, 0.09), q=qr, base_pads=np.array([[0.0, 0.0], [0.4, 0.4]]), pair_forces={("RedCube", "Table"): 0.49}))
        for _ in range(32):
            t += dt
            e.update(_make_frame(t, red_xyz=(-0.34, -0.10, 0.020), base_xyz=bp, q=qr))
        for _ in range(62):
            t += dt
            e.update(_make_frame(t, red_xyz=(-0.34, -0.10, 0.020), base_xyz=bp, q=home))
        assert e.flags["right_home_handoff"] is True
        return e, t

    e6, t6 = _after_handoff_ev()
    qr2 = home.copy()
    qr2[1, 1] += 0.2
    e6.update(_make_frame(t6 + dt, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(-0.038, -0.231, 0.020), q=qr2))
    assert e6.failure == "right_arm_unparked_during_phase2"

    e7, t7 = _after_handoff_ev()
    e7.update(_make_frame(t7 + dt, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(-0.038, -0.231, 0.020), q=home, contacts=(("left/gripper", "BlueBaseBlock", 0.3),)))
    assert e7.failure == "forbidden_contact:left/gripper:BlueBaseBlock"

    e8, t8 = _after_handoff_ev()
    e8.update(_make_frame(t8 + dt, red_xyz=(-0.34, -0.10, 0.020), base_xyz=(0.010, -0.231, 0.020), q=home))
    assert e8.failure == "base_block_displaced_phase2"


def test_guarded_two_phase_batch_kernel_positive_and_negatives() -> None:
    emb = canonical_so101_embodiment()
    limits = np.asarray(emb.joint_limits_rad, dtype=np.float64)
    home = home_pose_q_2x6("folded_home_v1")
    home12 = home.reshape(12)
    left_names = list(NATIVE_ARM_JOINT_NAMES)
    right_names = list(NATIVE_ARM_JOINT_NAMES)

    def _run_mock(
        *,
        n_envs: int,
        p1_ticks: int,
        p2_ticks: int,
        achieve_handoff: bool,
        torque_spike_at_tick: int | None = None,
        forbidden_contact_lane0: bool = False,
        boundary_base_xy: tuple[float, float] | None = None,
        boundary_base_lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
        boundary_table_force_n: float = 0.69,
        boundary_base_pad_n: float = 0.0,
        boundary_right_arm_offset_rad: float = 0.0,
    ) -> dict[str, Any]:
        writes = 0
        steps = 0
        replan_calls = 0
        replan_seen_mb: list[MeasuredBaseSettleState] = []
        state_q = np.tile(home12[None, :], (n_envs, 1))
        step_counter = [0]
        boundary_sub_reads = [0]
        evs = [CooperativeStackTaskEvaluator(limits, ADJ_PAIRS) for _ in range(n_envs)]
        trajs = [np.tile(home12[None, :], (p1_ticks, 1)) for _ in range(n_envs)]
        if torque_spike_at_tick is not None:
            trajs[0][torque_spike_at_tick, 1] = 1.5  # Guaranteed PD torque spike (> 3.35 Nm).

        def _reset_ev(i: int, fr0: Any) -> None:
            evs[i].reset(fr0, (-0.34, -0.10), (0.34, -0.10), (-0.04, -0.23))

        def _read_guard() -> dict[str, Any]:
            ln, rn = to_native_arm_targets(state_q[0], left_names, right_names)
            lq = np.tile(ln[None, :], (n_envs, 1))
            rq = np.tile(rn[None, :], (n_envs, 1))
            return {
                "l_q_cur": lq,
                "r_q_cur": rq,
                "l_qd_cur": np.zeros((n_envs, 6)),
                "r_qd_cur": np.zeros((n_envs, 6)),
                "l_grav": np.zeros((n_envs, 6)),
                "r_grav": np.zeros((n_envs, 6)),
                "l_computed": np.zeros((n_envs, 6)),
                "r_computed": np.zeros((n_envs, 6)),
                "l_applied": np.zeros((n_envs, 6)),
                "r_applied": np.zeros((n_envs, 6)),
            }

        def _write(sl: np.ndarray, sr: np.ndarray, sle: np.ndarray, sre: np.ndarray) -> None:
            nonlocal writes
            writes += 1

        def _step() -> None:
            nonlocal steps
            steps += 1
            step_counter[0] += 1

        def _read_obs(active_idx: list[int], held_12_batch: np.ndarray, t_s: float) -> dict[int, Any]:
            out: dict[int, Any] = {}
            sub_i = max(0, int(round(t_s * 60.0)))
            if sub_i == p1_ticks * 3:
                boundary_sub_reads[0] += 1
            is_boundary = sub_i == p1_ticks * 3 and boundary_sub_reads[0] >= 2
            for ei in active_idx:
                red_xyz = (-0.34, -0.10, 0.020)
                base_xyz = (0.34, -0.10, 0.020)
                base_lv = (0.0, 0.0, 0.0)
                q_obs = home.copy()
                rp = np.zeros((2, 2))
                bp = np.zeros((2, 2))
                pf = {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69}
                cts: tuple[tuple[str, str, float], ...] = ()
                if forbidden_contact_lane0 and ei == 0 and sub_i >= 1:
                    cts = (("left/gripper", "Table", 0.5),)
                if achieve_handoff:
                    if 1 <= sub_i <= 33:
                        base_xyz = (0.34, -0.10, 0.09)
                        bp = np.array([[0.0, 0.0], [0.4, 0.4]])
                        pf = {("RedCube", "Table"): 0.49}
                    elif sub_i == 34:
                        # Release smoothly at table height before zeroing pad forces.
                        base_xyz = (-0.038, -0.231, 0.020)
                        bp = np.array([[0.0, 0.0], [0.4, 0.4]])
                        pf = {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69}
                    elif 35 <= sub_i <= p1_ticks * 3:
                        if is_boundary:
                            b_xy = boundary_base_xy if boundary_base_xy is not None else (-0.038, -0.231)
                            base_xyz = (b_xy[0], b_xy[1], 0.020)
                            base_lv = boundary_base_lin_vel
                            bp = np.array([[0.0, 0.0], [boundary_base_pad_n, boundary_base_pad_n]])
                            pf = {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): boundary_table_force_n}
                            q_obs[1, 0] += boundary_right_arm_offset_rad
                        else:
                            base_xyz = (-0.038, -0.231, 0.020)
                    elif p1_ticks * 3 < sub_i <= p1_ticks * 3 + 33:
                        b_xy = boundary_base_xy if boundary_base_xy is not None else (-0.038, -0.231)
                        base_xyz = (b_xy[0], b_xy[1], 0.020)
                        red_xyz = (-0.34, -0.10, 0.09)
                        rp = np.array([[0.4, 0.4], [0.0, 0.0]])
                        pf = {("BlueBaseBlock", "Table"): 0.69}
                    elif sub_i == p1_ticks * 3 + 34:
                        b_xy = boundary_base_xy if boundary_base_xy is not None else (-0.038, -0.231)
                        base_xyz = (b_xy[0], b_xy[1], 0.020)
                        red_xyz = (b_xy[0], b_xy[1], 0.060)
                        rp = np.array([[0.4, 0.4], [0.0, 0.0]])
                        pf = {("RedCube", "BlueBaseBlock"): 0.49, ("BlueBaseBlock", "Table"): 1.18}
                    elif sub_i > p1_ticks * 3 + 34:
                        b_xy = boundary_base_xy if boundary_base_xy is not None else (-0.038, -0.231)
                        base_xyz = (b_xy[0], b_xy[1], 0.020)
                        red_xyz = (b_xy[0], b_xy[1], 0.060)
                        pf = {("RedCube", "BlueBaseBlock"): 0.49, ("BlueBaseBlock", "Table"): 1.18}
                fr = _make_frame(
                    t_s,
                    red_xyz=red_xyz,
                    base_xyz=base_xyz,
                    base_lin_vel=base_lv,
                    q=q_obs,
                    red_pads=rp,
                    base_pads=bp,
                    pair_forces=pf,
                    contacts=cts,
                )
                objs = {
                    "RedCube": np.array([*red_xyz, 0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
                    "BlueBaseBlock": np.array([*base_xyz, 0.0, 0.0, 0.0, 1.0, *base_lv, 0, 0, 0], dtype=np.float64),
                }
                out[ei] = (fr, objs, {"obj": 0.0})
            return out

        def _replan(lane_i: int, mb: MeasuredBaseSettleState, p1_steps: int) -> Any:
            nonlocal replan_calls
            replan_calls += 1
            replan_seen_mb.append(mb)
            assert mb.source == "measured_physics_state"
            tape = np.ascontiguousarray(np.tile(home12[None, :], (p2_ticks, 1)), dtype=np.float64)

            class _Res:
                phase2_tape_12d = tape
                replan_from_measured_base = True
                used_measured_pose = True
                phase2_motion_sha256 = compute_phase2_tape_sha256(tape)
                clearance_report = {"stack_xy_error_mm": 0.5, "stack_z_error_mm": 0.2}

            return _Res()

        res = _execute_guarded_task_stage1_batch(
            trajs=trajs,
            n_envs=n_envs,
            b_sz=n_envs,
            home_q_12=home12,
            left_names=left_names,
            right_names=right_names,
            evaluators=evs,
            reset_evaluator_fn=_reset_ev,
            read_guard_state_fn=_read_guard,
            write_targets_fn=_write,
            step_sim_fn=_step,
            read_obs_fn=_read_obs,
            req_objs=("RedCube", "BlueBaseBlock"),
            apply_grav=True,
            settle_ticks=0,
            phase2_replan_fn=_replan,
            max_control_steps=1500,
        )
        return {
            "res": res,
            "evs": evs,
            "writes": writes,
            "steps": steps,
            "replan_calls": replan_calls,
            "replan_seen_mb": replan_seen_mb,
        }

    # Positive N=1: Phase 1 -> right_home_handoff -> boundary revalidation -> replan -> Phase 2 -> full success.
    ok = _run_mock(n_envs=1, p1_ticks=45, p2_ticks=45, achieve_handoff=True)
    assert ok["replan_calls"] == 1
    assert ok["res"]["wave_aborted"] is False
    assert ok["res"]["replan_records"][0]["replan_from_measured_base"] is True
    assert ok["res"]["replan_records"][0]["replan_boundary_revalidated"] is True
    assert ok["res"]["replan_records"][0]["replan_boundary_tick"] == 45
    assert ok["res"]["replan_records"][0]["phase2_tape_dtype"] == "float64"
    assert ok["evs"][0].success is True
    assert ok["res"]["planned_steps"] == [90]

    # P1 Negative: post-latch 8 mm base drift (under 25 mm guard!) MUST reject stale handoff before replan.
    neg_drift = _run_mock(n_envs=1, p1_ticks=45, p2_ticks=45, achieve_handoff=True, boundary_base_xy=(-0.030, -0.231))
    assert neg_drift["replan_calls"] == 0
    assert neg_drift["evs"][0].success is False
    assert "stale_measured_base_handoff_drifted_before_replan" in str(neg_drift["evs"][0].failure)

    # P1 Negatives: boundary instability (velocity, table force, pad contact, unparked right arm).
    for kw in (
        {"boundary_base_lin_vel": (0.05, 0.0, 0.0)},
        {"boundary_table_force_n": 0.0},
        {"boundary_base_pad_n": 0.2},
        {"boundary_right_arm_offset_rad": 0.15},
    ):
        neg_b = _run_mock(n_envs=1, p1_ticks=45, p2_ticks=45, achieve_handoff=True, **kw)
        assert neg_b["replan_calls"] == 0, f"replan fired for unstable boundary {kw}"
        assert neg_b["evs"][0].success is False
        assert str(neg_b["evs"][0].failure).startswith("replan_boundary_invalid:")

    # P1 Positive: tiny +0.8 mm settle between first latch and t=45 -> accepted and replan gets FRESH pose.
    ok_tiny = _run_mock(n_envs=1, p1_ticks=45, p2_ticks=45, achieve_handoff=True, boundary_base_xy=(-0.0372, -0.231))
    assert ok_tiny["replan_calls"] == 1
    assert ok_tiny["replan_seen_mb"][0].base_pose_xyzw[:2] == pytest.approx((-0.0372, -0.231))
    assert ok_tiny["evs"][0].replan_boundary_frame_snapshot is not None
    assert ok_tiny["evs"][0].phase2_tape_12d_f64 is not None
    assert ok_tiny["evs"][0].phase2_tape_12d_f64.dtype == np.float64
    assert ok_tiny["evs"][0].success is True

    # Negative 1: pre-step torque violation at tick 0 -> ZERO writes, ZERO steps, ZERO replan calls.
    neg_t = _run_mock(n_envs=1, p1_ticks=45, p2_ticks=45, achieve_handoff=True, torque_spike_at_tick=0)
    assert neg_t["writes"] == 0 and neg_t["steps"] == 0 and neg_t["replan_calls"] == 0
    assert neg_t["res"]["wave_aborted"] is True

    # Negative 2: N=2 forbidden contact on lane 0 -> fail-closed all-wave stop.
    neg_c = _run_mock(n_envs=2, p1_ticks=45, p2_ticks=45, achieve_handoff=True, forbidden_contact_lane0=True)
    assert neg_c["res"]["wave_aborted"] is True
    assert neg_c["res"]["guard_fail"][0] == "forbidden_contact:left/gripper:Table"
    assert neg_c["res"]["guard_fail"][1] == "wave_aborted_unproven_multiworld_isolation"
    assert neg_c["steps"] == 1

    # Negative 3: Phase 1 finishes without right_home_handoff -> replan NEVER invoked.
    neg_h = _run_mock(n_envs=1, p1_ticks=10, p2_ticks=45, achieve_handoff=False)
    assert neg_h["replan_calls"] == 0
    assert neg_h["evs"][0].failure == "right_home_handoff_not_achieved"


def _build_valid_coop_native_receipt(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, Any]]:
    emb = canonical_so101_embodiment()
    home12 = np.asarray(np.r_[emb.q_home_left_rad, emb.q_home_right_rad], dtype=np.float32)
    t_steps = 100
    handoff_idx = 50
    q20 = np.tile(home12[None, :], (t_steps, 1))
    qd20 = np.zeros_like(q20)
    objs = np.zeros((t_steps, 2, 13), dtype=np.float32)
    objs[:, 0, :3] = (-0.34, -0.10, 0.020)
    objs[:, 0, 6] = 1.0
    objs[:, 1, :3] = (0.34, -0.10, 0.020)
    objs[:, 1, 6] = 1.0
    phases = np.array(["approach_right"] * t_steps, dtype=object)

    # Phase 1: right lifts BlueBaseBlock (ticks 5..16), settles (ticks 17..29), homes (ticks 30..50).
    objs[5:17, 1, :3] = (0.34, -0.10, 0.090)
    phases[5:17] = "right_base_lifted"
    objs[17:, 1, :3] = (-0.038, -0.231, 0.020)
    phases[17:handoff_idx] = "right_base_placed_settled"
    phases[handoff_idx:55] = "right_home_handoff"

    # Phase 2: left lifts RedCube (ticks 55..66), stacks (ticks 67..79), retreats home (ticks 80..99).
    objs[55:67, 0, :3] = (-0.34, -0.10, 0.090)
    phases[55:67] = "left_top_lifted"
    objs[67:, 0, :3] = (-0.037, -0.231, 0.060)
    phases[67:80] = "cooperative_stacked_settled"
    phases[80:] = "cooperative_stack_home_settled"

    ts = np.arange(t_steps, dtype=np.float32) / 20.0
    s12 = q20.copy()
    a12 = q20.copy()
    prev_cmd = np.vstack([home12[None, :], a12[:-1]])
    s36 = np.concatenate([q20, qd20, prev_cmd], axis=1).astype(np.float32)
    ad12 = (a12 - np.vstack([home12[None, :], q20[:-1]])).astype(np.float32)

    bt = 50
    p2_ticks = t_steps - bt
    p2_tape_f64 = np.ascontiguousarray(a12[bt:], dtype=np.float64)
    p2_sha = compute_phase2_tape_sha256(p2_tape_f64)
    mb_obj = MeasuredBaseSettleState(
        source="measured_physics_state",
        t_s=float(ts[bt]),
        base_pose_xyzw=(-0.038, -0.231, 0.020, 0.0, 0.0, 0.0, 1.0),
        base_lin_vel_mps=(0.0, 0.0, 0.0),
        base_ang_vel_rad_s=(0.0, 0.0, 0.0),
        base_table_force_n=0.69,
        max_gripper_pad_force_n=0.0,
        settle_dwell_s=0.6,
        right_home_dwell_s=1.05,
        right_home_max_err_deg=0.0,
        left_parked_max_drift_deg=0.0,
        requested_target_xy_usd=(-0.04, -0.23),
    )

    cert_dir = tmp_path / "stage1_cert"
    cert_dir.mkdir(parents=True, exist_ok=True)
    npz_p = cert_dir / "nominal_seed1007800_cert.npz"
    np.savez_compressed(
        npz_p,
        q_20hz=q20,
        qd_20hz=qd20,
        objects_20hz_xyzw=objs,
        object_names=np.asarray(["RedCube", "BlueBaseBlock"]),
        states_12=s12,
        states_36=s36,
        actions_12=a12,
        actions_delta_12=ad12,
        phases=phases.astype(str),
        timestamps=ts,
        replan_boundary_tick=np.asarray(bt, dtype=np.int64),
        replan_boundary_t_s=np.asarray(float(ts[bt]), dtype=np.float64),
        replan_boundary_base_state_xyzw=np.asarray(objs[bt, 1], dtype=np.float64),
        replan_boundary_red_state_xyzw=np.asarray(objs[bt, 0], dtype=np.float64),
        replan_boundary_q_12=np.asarray(q20[bt], dtype=np.float64),
        replan_boundary_forces=np.array([0.69, 0.0, 0.0, 0.04], dtype=np.float64),
        phase2_replanned_actions_12_f64=p2_tape_f64,
    )
    npz_sha = hashlib.sha256(npz_p.read_bytes()).hexdigest()
    usd_p = tmp_path / "fake_robot.usd"
    usd_p.write_bytes(b"synthetic-usd-bytes-for-cpu-gate-test")
    usd_sha = hashlib.sha256(usd_p.read_bytes()).hexdigest()

    ev_sum = {
        "reset_verified": True,
        "terminal_phase": "cooperative_stack_home_settled",
        "elapsed_s": 5.0,
        "max_right_lift_dwell_s": 0.6,
        "max_right_place_dwell_s": 0.6,
        "max_right_home_handoff_dwell_s": 1.05,
        "max_left_lift_dwell_s": 0.6,
        "max_stack_dwell_s": 0.6,
        "max_retreat_dwell_s": 1.05,
        "max_left_phase1_drift_deg": 0.1,
        "max_right_phase2_drift_deg": 0.1,
        "max_base_phase2_drift_m": 0.001,
        "min_wrist_cam_clearance_m": 0.04,
        "camera_clearance_verified": True,
        "collision_violations": 0,
        "max_tcp_tracking_mm": [0.0, 0.0],
        "measured_base_handoff": mb_obj.to_dict(),
        "replan_boundary_tick": bt,
        "replan_boundary_revalidated": True,
        "phase2_replan": {
            "replan_triggered": True,
            "replan_from_measured_base": True,
            "used_measured_pose": True,
            "replan_boundary_tick": bt,
            "replan_boundary_revalidated": True,
            "phase2_motion_sha256": p2_sha,
            "phase2_ticks": p2_ticks,
            "phase2_tape_dtype": "float64",
            "stack_xy_error_mm": 0.5,
            "stack_z_error_mm": 0.2,
            "latch_to_replan_drift": {"xy_m": 0.0, "z_m": 0.0, "ang_deg": 0.0},
        },
    }
    strict_flags = {
        "right_base_lifted": True,
        "right_base_placed_settled": True,
        "right_home_handoff": True,
        "left_top_lifted": True,
        "cooperative_stacked_settled": True,
        "cooperative_stack_home_settled": True,
        "phase_turn_taking_preserved": True,
    }
    receipt = {
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "stage": "stage1_batched_cert",
        "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        "motor_profile": "ov_physx_fallback",
        "num_envs": 1,
        "provenance": {
            "task_id": COOPERATIVE_STACK_NATIVE_TASK_ID,
            "scene_digest": TASK_REGISTRY[COOPERATIVE_STACK_NATIVE_TASK_ID].scene_spec.spec_digest(),
            "embodiment_digest": emb.spec_digest(),
            "calibration_id": CANONICAL_CALIBRATION_ID,
            "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
            "motor_profile": "ov_physx_fallback",
            "profile_id": "canonical_n1",
            "source": "plan_bundle_bridge",
            "plan_bundle_manifest_sha256": hashlib.sha256(b"bundle").hexdigest(),
            "owner": "two_stage_factory_owner_v1",
            "robot_usd_sha256": usd_sha,
            "control_hz": 20,
            "physics_hz": 60,
        },
        "control_evidence": {
            "control_hz": 20,
            "physics_hz": 60,
            "decimation": 3,
            "strict_effort_limit_nm": 3.35,
            "kp": 17.8,
            "kd": 0.60,
            "computed_minus_applied_tol_nm": 1e-6,
            "guarded_reset_settle": True,
            "settle_ticks": 12,
        },
        "attempted_count": 1,
        "accepted_count": 1,
        "rejected_count": 0,
        "accepted_per_cat": {"nominal": 1},
        "certified_records": [
            {
                "category": "nominal",
                "seed": 1007800,
                "cert_npz_path": str(npz_p),
                "cert_npz_sha256": npz_sha,
                "steps_executed": t_steps,
                "planned_steps": t_steps,
                "dart_applied_ticks": 0,
                "replan_boundary_tick": bt,
                "phase2_ticks": p2_ticks,
                "phase2_motion_sha256": p2_sha,
            }
        ],
        "ledger": [
            {
                "category": "nominal",
                "seed": 1007800,
                "batch_idx": 0,
                "env_slot": 0,
                "accepted": True,
                "strict_passed": True,
                "relaxed_passed": True,
                "strict_failure": None,
                "relaxed_failure": None,
                "guard_failure": None,
                "row_guard_outcome": "pass",
                "contact_closure_verified": True,
                "contact_closure_substeps_checked": t_steps * 3,
                "torque_guard_substeps_checked": t_steps * 3,
                "max_contact_residual_n": 0.0,
                "max_computed_minus_applied_torque_nm": 0.0,
                "steps_executed": t_steps,
                "planned_steps": t_steps,
                "dart_applied_ticks": 0,
                "cert_npz_path": str(npz_p),
                "cert_npz_sha256": npz_sha,
                "strict_flags": strict_flags,
                "relaxed_flags": dict(strict_flags),
                "evaluator_summary": ev_sum,
            }
        ],
    }
    rp = cert_dir / "stage1_cert_receipt.json"
    rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    spec_p = tmp_path / "stage1_worker_spec.json"
    spec_p.write_text(
        json.dumps(
            {
                "task_id": COOPERATIVE_STACK_NATIVE_TASK_ID,
                "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
                "profile_id": "canonical_n1",
                "robot_usd_path": str(usd_p),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    res_p = tmp_path / "stage1_worker_result.json"
    res_p.write_text(
        json.dumps(
            {
                "attempted_count": 1,
                "accepted_count": 1,
                "rejected_count": 0,
                "certified_records": receipt["certified_records"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    owner = {
        "schema_version": "two_stage_factory_owner_v1",
        "status": "pass",
        "robot_usd_sha256": usd_sha,
        "stages": {"stage1": {"status": "pass", "exit_code": 0, "pgid_reaped": True, "cleanup_completed": True, "wall_s": 1.0}},
        "artifacts": {
            "stage1_receipt_path": str(rp),
            "stage1_receipt_sha256": hashlib.sha256(rp.read_bytes()).hexdigest(),
            "stage1_worker_spec_path": str(spec_p),
            "stage1_worker_spec_sha256": hashlib.sha256(spec_p.read_bytes()).hexdigest(),
            "stage1_worker_result_path": str(res_p),
            "stage1_worker_result_sha256": hashlib.sha256(res_p.read_bytes()).hexdigest(),
            "certified_npz_sha256s": {"nominal:seed1007800": npz_sha},
            "cooperative_replan_meta": {
                "nominal:seed1007800": {
                    "replan_boundary_tick": bt,
                    "phase2_ticks": p2_ticks,
                    "phase2_motion_sha256": p2_sha,
                }
            },
        },
    }
    op = tmp_path / "owner_receipt.json"
    op.write_text(json.dumps(owner, indent=2) + "\n", encoding="utf-8")
    return rp, op, usd_p, receipt


@pytest.mark.sim_deps
def test_cooperative_native_cert_gate_and_cli_end_to_end(tmp_path: Path) -> None:
    rp, op, usd_p, receipt = _build_valid_coop_native_receipt(tmp_path)
    gate = validate_stage1_cert_gate(
        rp,
        expected_task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
        robot_usd_path=usd_p,
        owner_receipt_path=op,
        require_robot_usd_sha=True,
        require_owner_provenance=True,
        allow_noncanonical_robot_usd=True,
    )
    assert gate["ready_for_stage2_render"] is True

    # Negatives: forged used_measured_pose=False, missing phase2_replan, missing right_home_handoff.
    for mutator in (
        lambda r: r["ledger"][0]["evaluator_summary"]["measured_base_handoff"].__setitem__("used_measured_pose", False),
        lambda r: r["ledger"][0]["evaluator_summary"].pop("phase2_replan"),
        lambda r: r["ledger"][0]["strict_flags"].__setitem__("right_home_handoff", False),
    ):
        bad_r = json.loads(json.dumps(receipt))
        mutator(bad_r)
        bad_rp = tmp_path / "bad_receipt.json"
        bad_rp.write_text(json.dumps(bad_r), encoding="utf-8")
        with pytest.raises(ValueError):
            validate_stage1_cert_gate(
                bad_rp,
                expected_task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
                robot_usd_path=usd_p,
                allow_noncanonical_robot_usd=True,
            )

    # Negative NPZ probe: short handoff dwell (< 20 consecutive settled+home ticks across right_home_handoff).
    short_dir = tmp_path / "short_handoff"
    short_dir.mkdir()
    short_rp, short_op, short_usd, short_receipt = _build_valid_coop_native_receipt(short_dir)
    short_npz = Path(short_receipt["certified_records"][0]["cert_npz_path"])
    with np.load(short_npz, allow_pickle=False) as d:
        npz_data = {k: d[k].copy() for k in d.files}
    npz_data["q_20hz"][30:45, 6] += 0.20  # break settled+home run in [27..54] while keeping handoff_idx=50 home
    npz_data["states_12"] = npz_data["q_20hz"].copy()
    npz_data["actions_12"] = npz_data["q_20hz"].copy()
    home12 = npz_data["q_20hz"][0:1].copy()
    prev_cmd = np.vstack([home12, npz_data["actions_12"][:-1]])
    npz_data["states_36"] = np.concatenate([npz_data["q_20hz"], npz_data["qd_20hz"], prev_cmd], axis=1).astype(np.float32)
    npz_data["actions_delta_12"] = (npz_data["actions_12"] - np.vstack([home12, npz_data["q_20hz"][:-1]])).astype(np.float32)
    np.savez_compressed(short_npz, **npz_data)
    new_sha = hashlib.sha256(short_npz.read_bytes()).hexdigest()
    short_receipt["certified_records"][0]["cert_npz_sha256"] = new_sha
    short_receipt["ledger"][0]["cert_npz_sha256"] = new_sha
    short_rp.write_text(json.dumps(short_receipt, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="right_home_handoff"):
        validate_stage1_cert_gate(
            short_rp,
            expected_task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
            robot_usd_path=short_usd,
            allow_noncanonical_robot_usd=True,
        )

    # CLI validate-config -> plan -> stage1-bridge (--require-dual-assets HOLD) -> run_two_stage_factory plan_only.
    p_val = _cli("so101_factory.py", "validate-config", "--config", str(COOP_NATIVE_CFG), "--check-native-scene", "--json")
    assert p_val.returncode == 0, p_val.stdout + p_val.stderr
    assert json.loads(p_val.stdout)["native_scene_check"]["scene_cls"] == "CooperativeStackSceneCfg"

    plan_dir = tmp_path / "coop_native_plan"
    p_plan = _cli("so101_factory.py", "plan", "--config", str(COOP_NATIVE_CFG), "--out-dir", str(plan_dir), "--json")
    assert p_plan.returncode == 0, p_plan.stdout + p_plan.stderr
    plan_doc = json.loads(p_plan.stdout)
    assert plan_doc["stage1_handoff_supported"] is True
    assert plan_doc["episodes"][0]["scene_params"]["requires_measured_base_replan"] is True

    p_br_ok = _cli("so101_factory.py", "stage1-bridge", "--bundle-dir", str(plan_dir), "--task", COOPERATIVE_STACK_NATIVE_TASK_ID, "--profile", "canonical_n1", "--json")
    assert p_br_ok.returncode == 0, p_br_ok.stdout + p_br_ok.stderr
    br_doc = json.loads(p_br_ok.stdout)
    assert br_doc["live_dispatch_ready"] is False
    bmsha = br_doc["bundle_manifest_sha256"]

    p_br_hold = _cli(
        "so101_factory.py",
        "stage1-bridge",
        "--bundle-dir",
        str(plan_dir),
        "--task",
        COOPERATIVE_STACK_NATIVE_TASK_ID,
        "--profile",
        "canonical_n1",
        "--require-dual-assets",
        "--json",
    )
    assert p_br_hold.returncode == 4

    # Live run_two_stage_factory MUST refuse both missing pinned manifest hash and missing --allow-unqualified-task.
    p_ref_pin = _cli(
        "run_two_stage_factory.py",
        "--mode",
        "stage1_only",
        "--task",
        COOPERATIVE_STACK_NATIVE_TASK_ID,
        "--plan-bundle-dir",
        str(plan_dir),
        "--num-cert-envs",
        "1",
        "--num-render-envs",
        "1",
        "--execute",
        "--explicit-go",
    )
    assert p_ref_pin.returncode != 0
    assert "expected-bundle-manifest-sha256" in (p_ref_pin.stderr + p_ref_pin.stdout)

    p_ref_unq = _cli(
        "run_two_stage_factory.py",
        "--mode",
        "stage1_only",
        "--task",
        COOPERATIVE_STACK_NATIVE_TASK_ID,
        "--plan-bundle-dir",
        str(plan_dir),
        "--expected-bundle-manifest-sha256",
        bmsha,
        "--num-cert-envs",
        "1",
        "--num-render-envs",
        "1",
        "--execute",
        "--explicit-go",
    )
    assert p_ref_unq.returncode != 0
    assert "allow-unqualified-task" in (p_ref_unq.stderr + p_ref_unq.stdout)

    p_dry = _cli(
        "run_two_stage_factory.py",
        "--mode",
        "plan_only",
        "--task",
        COOPERATIVE_STACK_NATIVE_TASK_ID,
        "--plan-bundle-dir",
        str(plan_dir),
        "--num-cert-envs",
        "1",
        "--num-render-envs",
        "1",
    )
    assert p_dry.returncode == 0, p_dry.stdout + p_dry.stderr
    assert json.loads(p_dry.stdout)["task_id"] == COOPERATIVE_STACK_NATIVE_TASK_ID


def _recompute_owner_receipt_hashes(
    rp: Path,
    op: Path,
    receipt: dict[str, Any],
    *,
    sync_worker_result: bool = False,
) -> None:
    rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    owner = json.loads(op.read_text(encoding="utf-8"))
    if sync_worker_result:
        res_p = Path(owner["artifacts"]["stage1_worker_result_path"])
        res_doc = json.loads(res_p.read_text(encoding="utf-8"))
        res_doc["certified_records"] = receipt["certified_records"]
        res_p.write_text(json.dumps(res_doc, indent=2) + "\n", encoding="utf-8")
        owner["artifacts"]["stage1_worker_result_sha256"] = hashlib.sha256(res_p.read_bytes()).hexdigest()
    owner["artifacts"]["stage1_receipt_sha256"] = hashlib.sha256(rp.read_bytes()).hexdigest()
    op.write_text(json.dumps(owner, indent=2) + "\n", encoding="utf-8")


def test_cooperative_p0_recomputed_owner_sha_mutations_rejected(tmp_path: Path) -> None:
    # Each mutation ALSO recomputes receipt/owner SHAs and keeps require_owner_provenance=True.
    alt_sha = hashlib.sha256(b"alternate-valid-nonzero-phase2-digest").hexdigest()
    cases: list[tuple[str, Any]] = [
        ("phase2_ticks_neg", lambda r: r["ledger"][0]["evaluator_summary"]["phase2_replan"].__setitem__("phase2_ticks", -123)),
        ("base_pose_99", lambda r: r["ledger"][0]["evaluator_summary"]["measured_base_handoff"].__setitem__("base_pose_xyzw", [99, 99, 99, 0, 0, 0, 1])),
        (
            "table_force_0_and_alias",
            lambda r: (
                r["ledger"][0]["evaluator_summary"]["measured_base_handoff"].__setitem__("base_table_force_n", 0),
                r["ledger"][0]["evaluator_summary"]["measured_base_handoff"].__setitem__("table_force", 0),
            ),
        ),
        (
            "lin_vel_100_and_alias",
            lambda r: (
                r["ledger"][0]["evaluator_summary"]["measured_base_handoff"].__setitem__("base_lin_vel_mps", [100, 100, 100]),
                r["ledger"][0]["evaluator_summary"]["measured_base_handoff"].__setitem__("base_lin_speed_mps", 100),
                r["ledger"][0]["evaluator_summary"]["measured_base_handoff"].__setitem__("lin_vel", [100, 100, 100]),
            ),
        ),
        (
            "alt_valid_phase2_digest",
            lambda r: (
                r["ledger"][0]["evaluator_summary"]["phase2_replan"].__setitem__("phase2_motion_sha256", alt_sha),
                r["certified_records"][0].__setitem__("phase2_motion_sha256", alt_sha),
            ),
        ),
    ]
    for name, mut in cases:
        case_dir = tmp_path / name
        case_dir.mkdir()
        rp, op, usd_p, rec = _build_valid_coop_native_receipt(case_dir)
        mut(rec)
        _recompute_owner_receipt_hashes(rp, op, rec, sync_worker_result=(name == "alt_valid_phase2_digest"))
        with pytest.raises(ValueError):
            validate_stage1_cert_gate(
                rp,
                expected_task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
                robot_usd_path=usd_p,
                owner_receipt_path=op,
                require_robot_usd_sha=True,
                require_owner_provenance=True,
                allow_noncanonical_robot_usd=True,
            )

    # Case 6: mutated phase2_replanned_actions_12_f64 with recomputed phase2_motion_sha256 + NPZ/worker/owner SHAs
    # while leaving actions_12 suffix unchanged -> MUST fail commanded suffix parity check.
    c6 = tmp_path / "suffix_mismatch"
    c6.mkdir()
    rp6, op6, usd6, rec6 = _build_valid_coop_native_receipt(c6)
    npz6 = Path(rec6["certified_records"][0]["cert_npz_path"])
    with np.load(npz6, allow_pickle=False) as d:
        arrs6 = {k: d[k].copy() for k in d.files}
    arrs6["phase2_replanned_actions_12_f64"][10, 0] += 0.05
    new_p2_sha6 = compute_phase2_tape_sha256(arrs6["phase2_replanned_actions_12_f64"])
    np.savez_compressed(npz6, **arrs6)
    new_npz_sha6 = hashlib.sha256(npz6.read_bytes()).hexdigest()
    rec6["ledger"][0]["evaluator_summary"]["phase2_replan"]["phase2_motion_sha256"] = new_p2_sha6
    rec6["ledger"][0]["cert_npz_sha256"] = new_npz_sha6
    rec6["certified_records"][0]["phase2_motion_sha256"] = new_p2_sha6
    rec6["certified_records"][0]["cert_npz_sha256"] = new_npz_sha6
    own6 = json.loads(op6.read_text(encoding="utf-8"))
    own6["artifacts"]["certified_npz_sha256s"]["nominal:seed1007800"] = new_npz_sha6
    own6["artifacts"]["cooperative_replan_meta"]["nominal:seed1007800"]["phase2_motion_sha256"] = new_p2_sha6
    op6.write_text(json.dumps(own6, indent=2) + "\n", encoding="utf-8")
    _recompute_owner_receipt_hashes(rp6, op6, rec6, sync_worker_result=True)
    with pytest.raises(ValueError, match="actions_12"):
        validate_stage1_cert_gate(
            rp6,
            expected_task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
            robot_usd_path=usd6,
            owner_receipt_path=op6,
            require_robot_usd_sha=True,
            require_owner_provenance=True,
            allow_noncanonical_robot_usd=True,
        )

    # Case 7: mutated replan_boundary_base_state_xyzw in NPZ mismatched vs objects_20hz_xyzw[bt, 1].
    c7 = tmp_path / "boundary_base_mismatch"
    c7.mkdir()
    rp7, op7, usd7, rec7 = _build_valid_coop_native_receipt(c7)
    npz7 = Path(rec7["certified_records"][0]["cert_npz_path"])
    with np.load(npz7, allow_pickle=False) as d:
        arrs7 = {k: d[k].copy() for k in d.files}
    arrs7["replan_boundary_base_state_xyzw"][0] += 0.005
    np.savez_compressed(npz7, **arrs7)
    new_npz_sha7 = hashlib.sha256(npz7.read_bytes()).hexdigest()
    rec7["ledger"][0]["cert_npz_sha256"] = new_npz_sha7
    rec7["certified_records"][0]["cert_npz_sha256"] = new_npz_sha7
    own7 = json.loads(op7.read_text(encoding="utf-8"))
    own7["artifacts"]["certified_npz_sha256s"]["nominal:seed1007800"] = new_npz_sha7
    op7.write_text(json.dumps(own7, indent=2) + "\n", encoding="utf-8")
    _recompute_owner_receipt_hashes(rp7, op7, rec7, sync_worker_result=True)
    with pytest.raises(ValueError, match="replan_boundary_base_state_xyzw"):
        validate_stage1_cert_gate(
            rp7,
            expected_task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
            robot_usd_path=usd7,
            owner_receipt_path=op7,
            require_robot_usd_sha=True,
            require_owner_provenance=True,
            allow_noncanonical_robot_usd=True,
        )

    # Case 8: mutated owner cooperative_replan_meta.replan_boundary_tick.
    c8 = tmp_path / "owner_coop_meta_mismatch"
    c8.mkdir()
    rp8, op8, usd8, _rec8 = _build_valid_coop_native_receipt(c8)
    own8 = json.loads(op8.read_text(encoding="utf-8"))
    own8["artifacts"]["cooperative_replan_meta"]["nominal:seed1007800"]["replan_boundary_tick"] = 51
    op8.write_text(json.dumps(own8, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cooperative_replan_meta"):
        validate_stage1_cert_gate(
            rp8,
            expected_task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
            robot_usd_path=usd8,
            owner_receipt_path=op8,
            require_robot_usd_sha=True,
            require_owner_provenance=True,
            allow_noncanonical_robot_usd=True,
        )


def test_cooperative_producer_to_gate_roundtrip_cpu(tmp_path: Path) -> None:
    emb = canonical_so101_embodiment()
    home = home_pose_q_2x6("folded_home_v1")
    home12 = home.reshape(12)
    left_names = list(NATIVE_ARM_JOINT_NAMES)
    right_names = list(NATIVE_ARM_JOINT_NAMES)
    p1_ticks, p2_ticks = 50, 55
    ev = CooperativeStackTaskEvaluator(np.asarray(emb.joint_limits_rad, dtype=np.float64), ADJ_PAIRS)

    def _read_guard() -> dict[str, Any]:
        ln, rn = to_native_arm_targets(home12, left_names, right_names)
        return {
            "l_q_cur": ln[None, :],
            "r_q_cur": rn[None, :],
            "l_qd_cur": np.zeros((1, 6)),
            "r_qd_cur": np.zeros((1, 6)),
            "l_grav": np.zeros((1, 6)),
            "r_grav": np.zeros((1, 6)),
            "l_computed": np.zeros((1, 6)),
            "r_computed": np.zeros((1, 6)),
            "l_applied": np.zeros((1, 6)),
            "r_applied": np.zeros((1, 6)),
        }

    def _read_obs(active_idx: list[int], held_12_batch: np.ndarray, t_s: float) -> dict[int, Any]:
        sub_i = max(0, int(round(t_s * 60.0)))
        red_xyz = (-0.34, -0.10, 0.020)
        base_xyz = (0.34, -0.10, 0.020)
        rp = np.zeros((2, 2))
        bp = np.zeros((2, 2))
        pf = {("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69}
        if sub_i == 0:
            pass
        elif 1 <= sub_i <= 33:
            base_xyz = (0.34, -0.10, 0.090)
            bp = np.array([[0.0, 0.0], [0.4, 0.4]])
            pf = {("RedCube", "Table"): 0.49}
        elif sub_i == 34:
            base_xyz = (-0.038, -0.231, 0.020)
            bp = np.array([[0.0, 0.0], [0.4, 0.4]])
        elif 35 <= sub_i <= p1_ticks * 3:
            base_xyz = (-0.038, -0.231, 0.020)
        elif p1_ticks * 3 < sub_i <= p1_ticks * 3 + 33:
            base_xyz = (-0.038, -0.231, 0.020)
            red_xyz = (-0.34, -0.10, 0.090)
            rp = np.array([[0.4, 0.4], [0.0, 0.0]])
            pf = {("BlueBaseBlock", "Table"): 0.69}
        elif sub_i == p1_ticks * 3 + 34:
            base_xyz = (-0.038, -0.231, 0.020)
            red_xyz = (-0.037, -0.231, 0.060)
            rp = np.array([[0.4, 0.4], [0.0, 0.0]])
            pf = {("RedCube", "BlueBaseBlock"): 0.49, ("BlueBaseBlock", "Table"): 1.18}
        else:
            base_xyz = (-0.038, -0.231, 0.020)
            red_xyz = (-0.037, -0.231, 0.060)
            pf = {("RedCube", "BlueBaseBlock"): 0.49, ("BlueBaseBlock", "Table"): 1.18}
        fr = _make_frame(t_s, red_xyz=red_xyz, base_xyz=base_xyz, q=home, red_pads=rp, base_pads=bp, pair_forces=pf)
        objs = {
            "RedCube": np.array([*red_xyz, 0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
            "BlueBaseBlock": np.array([*base_xyz, 0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        }
        return {ei: (fr, objs, {"obj": 0.0}) for ei in active_idx}

    def _replan(lane_i: int, mb: MeasuredBaseSettleState, p1_steps: int) -> Any:
        tape = np.ascontiguousarray(np.tile(home12[None, :], (p2_ticks, 1)), dtype=np.float64)

        class _Res:
            phase2_tape_12d = tape
            replan_from_measured_base = True
            used_measured_pose = True
            phase2_motion_sha256 = compute_phase2_tape_sha256(tape)
            clearance_report = {"stack_xy_error_mm": 0.4, "stack_z_error_mm": 0.1}

        return _Res()

    exec_res = _execute_guarded_task_stage1_batch(
        trajs=[np.tile(home12[None, :], (p1_ticks, 1)).astype(np.float64)],
        n_envs=1,
        b_sz=1,
        home_q_12=home12,
        left_names=left_names,
        right_names=right_names,
        evaluators=[ev],
        reset_evaluator_fn=lambda i, fr0: ev.reset(fr0, (-0.34, -0.10), (0.34, -0.10), (-0.04, -0.23)),
        read_guard_state_fn=_read_guard,
        write_targets_fn=lambda *a: None,
        step_sim_fn=lambda: None,
        read_obs_fn=_read_obs,
        req_objs=("RedCube", "BlueBaseBlock"),
        apply_grav=True,
        settle_ticks=0,
        phase2_replan_fn=_replan,
        max_control_steps=1500,
    )
    assert exec_res["wave_aborted"] is False and ev.success is True
    assert ev.replan_boundary_tick == p1_ticks
    assert ev.replan_boundary_frame_snapshot is not None
    assert ev.phase2_tape_12d_f64 is not None
    assert ev.phase2_replan_info is not None

    cert_dir = tmp_path / "stage1_cert"
    cert_dir.mkdir()
    npz_p = cert_dir / "nominal_seed1007800_cert.npz"
    snap = ev.replan_boundary_frame_snapshot
    np.savez_compressed(
        npz_p,
        q_20hz=np.asarray(exec_res["rec_q20"][0], dtype=np.float32),
        qd_20hz=np.asarray(exec_res["rec_qd20"][0], dtype=np.float32),
        objects_20hz_xyzw=np.asarray(exec_res["rec_obj20"][0], dtype=np.float32),
        object_names=np.asarray(["RedCube", "BlueBaseBlock"]),
        states_12=np.asarray(exec_res["rec_s12"][0], dtype=np.float32),
        states_36=np.asarray(exec_res["rec_s36"][0], dtype=np.float32),
        actions_12=np.asarray(exec_res["rec_a12"][0], dtype=np.float32),
        actions_delta_12=np.asarray(exec_res["rec_ad12"][0], dtype=np.float32),
        phases=np.asarray(exec_res["rec_phase"][0]),
        timestamps=np.asarray(exec_res["rec_ts"][0], dtype=np.float32),
        replan_boundary_tick=np.asarray(int(ev.replan_boundary_tick), dtype=np.int64),
        replan_boundary_t_s=np.asarray(float(snap["t_s"]), dtype=np.float64),
        replan_boundary_base_state_xyzw=np.asarray(snap["base_state_xyzw"], dtype=np.float64),
        replan_boundary_red_state_xyzw=np.asarray(snap["red_state_xyzw"], dtype=np.float64),
        replan_boundary_q_12=np.asarray(snap["q_12"], dtype=np.float64),
        replan_boundary_forces=np.asarray(snap["forces"], dtype=np.float64),
        phase2_replanned_actions_12_f64=np.asarray(ev.phase2_tape_12d_f64, dtype=np.float64),
    )
    steps_exec = len(exec_res["rec_a12"][0])
    npz_sha = hashlib.sha256(npz_p.read_bytes()).hexdigest()
    usd_p = tmp_path / "fake_robot.usd"
    usd_p.write_bytes(b"synthetic-roundtrip-usd")
    usd_sha = hashlib.sha256(usd_p.read_bytes()).hexdigest()
    cert_rec = {
        "category": "nominal",
        "seed": 1007800,
        "cert_npz_path": str(npz_p),
        "cert_npz_sha256": npz_sha,
        "steps_executed": steps_exec,
        "planned_steps": int(exec_res["planned_steps"][0]),
        "dart_applied_ticks": 0,
        "replan_boundary_tick": int(ev.replan_boundary_tick),
        "phase2_ticks": int(ev.phase2_replan_info["phase2_ticks"]),
        "phase2_motion_sha256": str(ev.phase2_replan_info["phase2_motion_sha256"]),
    }
    receipt = {
        "receipt_schema_version": "stage1_cert_receipt_v2",
        "stage": "stage1_batched_cert",
        "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
        "motor_profile": "ov_physx_fallback",
        "num_envs": 1,
        "provenance": {
            "task_id": COOPERATIVE_STACK_NATIVE_TASK_ID,
            "scene_digest": TASK_REGISTRY[COOPERATIVE_STACK_NATIVE_TASK_ID].scene_spec.spec_digest(),
            "embodiment_digest": emb.spec_digest(),
            "calibration_id": CANONICAL_CALIBRATION_ID,
            "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
            "motor_profile": "ov_physx_fallback",
            "profile_id": "canonical_n1",
            "source": "plan_bundle_bridge",
            "plan_bundle_manifest_sha256": hashlib.sha256(b"bundle").hexdigest(),
            "owner": "two_stage_factory_owner_v1",
            "robot_usd_sha256": usd_sha,
            "control_hz": 20,
            "physics_hz": 60,
        },
        "control_evidence": {
            "control_hz": 20,
            "physics_hz": 60,
            "decimation": 3,
            "strict_effort_limit_nm": 3.35,
            "kp": 17.8,
            "kd": 0.60,
            "computed_minus_applied_tol_nm": 1e-6,
            "guarded_reset_settle": True,
            "settle_ticks": 12,
        },
        "attempted_count": 1,
        "accepted_count": 1,
        "rejected_count": 0,
        "accepted_per_cat": {"nominal": 1},
        "certified_records": [cert_rec],
        "ledger": [
            {
                "category": "nominal",
                "seed": 1007800,
                "batch_idx": 0,
                "env_slot": 0,
                "accepted": True,
                "strict_passed": True,
                "relaxed_passed": True,
                "strict_failure": None,
                "relaxed_failure": None,
                "guard_failure": None,
                "row_guard_outcome": "pass",
                "contact_closure_verified": True,
                "contact_closure_substeps_checked": int(exec_res["closure_checks"][0]),
                "torque_guard_substeps_checked": int(exec_res["torque_checks"][0]),
                "max_contact_residual_n": 0.0,
                "max_computed_minus_applied_torque_nm": 0.0,
                "steps_executed": steps_exec,
                "planned_steps": int(exec_res["planned_steps"][0]),
                "dart_applied_ticks": 0,
                "cert_npz_path": str(npz_p),
                "cert_npz_sha256": npz_sha,
                "strict_flags": {k: bool(v) for k, v in ev.flags.items()},
                "relaxed_flags": {k: bool(v) for k, v in ev.flags.items()},
                "evaluator_summary": ev.summary(),
            }
        ],
    }
    rp = cert_dir / "stage1_cert_receipt.json"
    rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    spec_p = tmp_path / "stage1_worker_spec.json"
    spec_p.write_text(
        json.dumps(
            {
                "task_id": COOPERATIVE_STACK_NATIVE_TASK_ID,
                "environment_profile": ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,
                "profile_id": "canonical_n1",
                "robot_usd_path": str(usd_p),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    res_p = tmp_path / "stage1_worker_result.json"
    res_p.write_text(
        json.dumps(
            {
                "attempted_count": 1,
                "accepted_count": 1,
                "rejected_count": 0,
                "certified_records": [cert_rec],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    owner = {
        "schema_version": "two_stage_factory_owner_v1",
        "status": "pass",
        "robot_usd_sha256": usd_sha,
        "stages": {"stage1": {"status": "pass", "exit_code": 0, "pgid_reaped": True, "cleanup_completed": True, "wall_s": 1.0}},
        "artifacts": {
            "stage1_receipt_path": str(rp),
            "stage1_receipt_sha256": hashlib.sha256(rp.read_bytes()).hexdigest(),
            "stage1_worker_spec_path": str(spec_p),
            "stage1_worker_spec_sha256": hashlib.sha256(spec_p.read_bytes()).hexdigest(),
            "stage1_worker_result_path": str(res_p),
            "stage1_worker_result_sha256": hashlib.sha256(res_p.read_bytes()).hexdigest(),
            "certified_npz_sha256s": {"nominal:seed1007800": npz_sha},
            "cooperative_replan_meta": {
                "nominal:seed1007800": {
                    "replan_boundary_tick": int(ev.replan_boundary_tick),
                    "phase2_ticks": int(ev.phase2_replan_info["phase2_ticks"]),
                    "phase2_motion_sha256": str(ev.phase2_replan_info["phase2_motion_sha256"]),
                }
            },
        },
    }
    op = tmp_path / "owner_receipt.json"
    op.write_text(json.dumps(owner, indent=2) + "\n", encoding="utf-8")
    gate = validate_stage1_cert_gate(
        rp,
        expected_task_id=COOPERATIVE_STACK_NATIVE_TASK_ID,
        robot_usd_path=usd_p,
        owner_receipt_path=op,
        require_robot_usd_sha=True,
        require_owner_provenance=True,
        allow_noncanonical_robot_usd=True,
    )
    assert gate["ready_for_stage2_render"] is True
