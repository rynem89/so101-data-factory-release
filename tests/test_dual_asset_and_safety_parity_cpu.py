"""CPU-only positive & negative tests for dual-asset repair, Stage 1 safety parity, and opt-in hardening.

Zero GPU runs, zero sibling paths, zero bundled proprietary USDs. Optional real-local-asset
parity tests activate strictly when SO101_ROBOT_USD_PATH, SO101_ANALYTICAL_USD_PATH, and
SO101_ANALYTICAL_MANIFEST_PATH are explicitly supplied in the environment.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from bimanual_so101.core import dual_assets as da
from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.core.paths import REPO_ROOT
from bimanual_so101.core.pose_pack import (
    build_cpu_equivalent_pose_pack,
    verify_pose_pack_against_calibrated_model,
)
from bimanual_so101.core.task_contract import M16_CONTROL_HZ, NATIVE_ARM_JOINT_NAMES, STRICT_EFFORT_LIMIT_NM
from bimanual_so101.data.batched_factory import (
    _execute_guarded_task_stage1_batch,
    _select_next_certification_batch,
    run_stage1_batched_certification,
    run_stage1_task_batched_certification,
    run_stage2_batched_render_and_export,
    run_stage2_task_batched_render_and_export,
)
from bimanual_so101.evaluation.runner_v4_1 import _make_so101_model
from bimanual_so101.factory import (
    CubeStackTaskEvaluator,
    canonical_so101_embodiment,
    compute_factory_scene_identity,
    compute_run_request_digest,
    evaluate_factory_config,
    load_factory_config,
    make_multi_object_frame,
)

CLI_FACTORY = REPO_ROOT / "scripts" / "so101_factory.py"
CLI_TWO_STAGE = REPO_ROOT / "scripts" / "run_two_stage_factory.py"
_ADJ = frozenset(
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


def _cpu_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )
    env.update(extra)
    return env


def _make_mock_stage1_harness(
    *,
    n_envs: int,
    trajs: list[np.ndarray],
    grav_fn=None,
    ca_fn=None,
    clr_fn=None,
    apply_grav: bool = True,
    settle_ticks: int = 0,
    allow_sibling_continue: bool = False,
) -> dict[str, Any]:
    home_q = home_pose_q_2x6("folded_home_v1")
    home_12 = home_q.reshape(12)
    limits = np.asarray(canonical_so101_embodiment().joint_limits_rad, dtype=np.float64)
    evaluators = [CubeStackTaskEvaluator(limits, _ADJ, home_pose_preset="folded_home_v1") for _ in range(n_envs)]
    q_state_l = np.tile(home_q[0][None, :], (n_envs, 1)).astype(np.float64)
    q_state_r = np.tile(home_q[1][None, :], (n_envs, 1)).astype(np.float64)
    qd_state_l = np.zeros((n_envs, 6), dtype=np.float64)
    qd_state_r = np.zeros((n_envs, 6), dtype=np.float64)
    writes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    steps = {"count": 0}
    seen_frames: list[Any] = []
    objs_xyzw = {
        "RedCube": np.array([-0.34, -0.04, 0.020, 0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        "BlueBaseBlock": np.array([-0.19, -0.04, 0.020, 0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
    }
    zpad = np.zeros((2, 2), dtype=np.float64)
    tcp_cal = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 2, axis=0)
    tcp_cal[0, :3, 3] = [-0.25, -0.10, 0.18]
    tcp_cal[1, :3, 3] = [0.25, -0.10, 0.18]
    wrist_cal = np.array([[-0.25, -0.12, 0.25], [0.25, -0.12, 0.25]], dtype=np.float64)

    def _read_guard_state() -> dict[str, Any]:
        st_idx = steps["count"]
        l_g, r_g = (
            grav_fn(st_idx, n_envs)
            if grav_fn is not None
            else (np.zeros((n_envs, 6), dtype=np.float64), np.zeros((n_envs, 6), dtype=np.float64))
        )
        if ca_fn is not None and writes:
            l_c, r_c, l_a, r_a = ca_fn(st_idx, n_envs, writes[-1])
        else:
            l_c = np.zeros((n_envs, 6), dtype=np.float64)
            r_c = np.zeros((n_envs, 6), dtype=np.float64)
            l_a = l_c.copy()
            r_a = r_c.copy()
        return {
            "l_q_cur": q_state_l.copy(),
            "r_q_cur": q_state_r.copy(),
            "l_qd_cur": qd_state_l.copy(),
            "r_qd_cur": qd_state_r.copy(),
            "l_grav": l_g,
            "r_grav": r_g,
            "l_computed": l_c,
            "r_computed": r_c,
            "l_applied": l_a,
            "r_applied": r_a,
        }

    def _write_targets(sl: np.ndarray, sr: np.ndarray, sle: np.ndarray, sre: np.ndarray) -> None:
        writes.append((sl.copy(), sr.copy(), sle.copy(), sre.copy()))

    def _step_sim() -> None:
        steps["count"] += 1
        # Track small fraction of written command so lane hold vs motion is observable.
        if writes:
            wl, wr, _, _ = writes[-1]
            q_state_l[:] = 0.5 * q_state_l + 0.5 * wl
            q_state_r[:] = 0.5 * q_state_r + 0.5 * wr

    def _read_obs(active_idx: list[int], held_12_batch: np.ndarray, t_s: float) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for ei in active_idx:
            clr_pair = clr_fn(steps["count"], ei) if clr_fn is not None else (0.18, 0.18)
            fr = make_multi_object_frame(
                t_s=t_s,
                objects_xyzw=objs_xyzw,
                left_names=NATIVE_ARM_JOINT_NAMES,
                right_names=NATIVE_ARM_JOINT_NAMES,
                left={"q": q_state_l[ei], "qd": qd_state_l[ei], "target": held_12_batch[ei, :6], "effort": np.zeros(6), "gravity": np.zeros(6)},
                right={"q": q_state_r[ei], "qd": qd_state_r[ei], "target": held_12_batch[ei, 6:], "effort": np.zeros(6), "gravity": np.zeros(6)},
                tcp=tcp_cal.copy(),
                desired_tcp=tcp_cal.copy(),
                wrist=wrist_cal.copy(),
                object_pad_forces={"RedCube": zpad, "BlueBaseBlock": zpad},
                pair_forces={("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69},
                contacts=(),
                wrist_cam_clearance_m=clr_pair,
                require_measured_kinematics=True,
            )
            seen_frames.append(fr)
            out[ei] = (fr, {k: v.copy() for k, v in objs_xyzw.items()}, {"RedCube": 0.0, "BlueBaseBlock": 0.0})
        return out

    def _reset_ev(i: int, fr0: Any) -> None:
        evaluators[i].reset(fr0, (-0.34, -0.04), (-0.19, -0.04))

    res = _execute_guarded_task_stage1_batch(
        trajs=trajs,
        n_envs=n_envs,
        b_sz=n_envs,
        home_q_12=home_12,
        left_names=NATIVE_ARM_JOINT_NAMES,
        right_names=NATIVE_ARM_JOINT_NAMES,
        evaluators=evaluators,
        reset_evaluator_fn=_reset_ev,
        read_guard_state_fn=_read_guard_state,
        write_targets_fn=_write_targets,
        step_sim_fn=_step_sim,
        read_obs_fn=_read_obs,
        req_objs=("RedCube", "BlueBaseBlock"),
        apply_grav=apply_grav,
        settle_ticks=settle_ticks,
        allow_sibling_continue_on_guard_failure=allow_sibling_continue,
        record_prestep_evidence=True,
    )
    return {"res": res, "writes": writes, "steps": steps["count"], "seen_frames": seen_frames, "home_q": home_q}


# ---------------------------------------------------------------------------
# 1. Stage 1 native safety parity (P0 mock tests: N=1 & N=2)
# ---------------------------------------------------------------------------


def test_stage1_n1_prestep_torque_rejection_zero_writes_zero_steps() -> None:
    home_q = home_pose_q_2x6("folded_home_v1").reshape(12)
    bad_traj = np.tile(home_q[None, :], (3, 1))
    bad_traj[0, 0] += 0.5  # |kp * 0.5| = 8.9 Nm > 3.35 Nm

    out = _make_mock_stage1_harness(n_envs=1, trajs=[bad_traj], apply_grav=True)
    assert out["res"]["guard_fail"] == ["total_torque_guard_prestep_exceeded"]
    evidence = out["res"]["guard_detail"][0]["prestep_inputs"]
    assert evidence["left_joint_names"] == list(NATIVE_ARM_JOINT_NAMES)
    assert evidence["left_target_rad"][0] - evidence["left_q_rad"][0] == pytest.approx(0.5)
    assert evidence["left_qd_rad_s"] == [0.0] * 6
    assert evidence["tick_start_pad_forces_n"]["RedCube"] == [[0.0, 0.0], [0.0, 0.0]]
    assert out["res"]["wave_aborted"] is True
    assert len(out["writes"]) == 0
    assert out["steps"] == 0
    assert len(out["res"]["rec_a12"][0]) == 0


def test_stage1_n1_computed_vs_applied_reverts_and_zero_steps() -> None:
    home_q = home_pose_q_2x6("folded_home_v1").reshape(12)
    traj = np.tile(home_q[None, :], (2, 1))
    traj[0, 0] += 0.05  # passes pre-step PD check (0.89 Nm)

    def _bad_ca(step_idx: int, n_envs: int, _last_write):
        l_c = np.zeros((n_envs, 6), dtype=np.float64)
        l_a = np.zeros((n_envs, 6), dtype=np.float64)
        l_c[0, 0] = 0.50
        l_a[0, 0] = 0.40  # 0.10 Nm mismatch >> 1e-6 Nm
        return l_c, np.zeros((n_envs, 6)), l_a, np.zeros((n_envs, 6))

    out = _make_mock_stage1_harness(n_envs=1, trajs=[traj], ca_fn=_bad_ca)
    assert out["res"]["guard_fail"] == ["total_torque_guard_prestep_exceeded"]
    assert out["steps"] == 0
    assert len(out["writes"]) == 2
    # Second write MUST revert offending target to measured q_cur (home_q) with 0 effort.
    rev_l, rev_r, rev_le, rev_re = out["writes"][-1]
    np.testing.assert_allclose(rev_l[0], out["home_q"][0])
    np.testing.assert_allclose(rev_r[0], out["home_q"][1])
    np.testing.assert_allclose(rev_le[0], 0.0)
    np.testing.assert_allclose(rev_re[0], 0.0)


def test_stage1_n1_camera_clip_stops_immediately_with_calibrated_kinematics() -> None:
    home_q = home_pose_q_2x6("folded_home_v1").reshape(12)
    traj = np.tile(home_q[None, :], (4, 1))

    def _clip_after_step1(step_idx: int, _ei: int) -> tuple[float, float]:
        return (0.012, 0.18) if step_idx >= 1 else (0.18, 0.18)

    out = _make_mock_stage1_harness(n_envs=1, trajs=[traj], clr_fn=_clip_after_step1)
    assert out["res"]["guard_fail"] == ["wrist_camera_clearance_clip"]
    assert out["steps"] == 1
    assert out["res"]["wave_aborted"] is True
    # Confirm zero placeholder identity/zero kinematics were passed.
    fr0 = out["seen_frames"][0]
    assert not np.allclose(fr0.tcp[0], np.eye(4))
    assert not np.allclose(fr0.wrist, 0.0)
    assert fr0.wrist_cam_clearance_m is not None


def test_stage1_n2_default_all_wave_stop_and_early_finish_hold() -> None:
    home_q = home_pose_q_2x6("folded_home_v1").reshape(12)
    bad_t = np.tile(home_q[None, :], (2, 1))
    bad_t[0, 0] += 0.5  # lane 0 pre-step torque violation
    good_t = np.tile(home_q[None, :], (2, 1))
    good_t[:, 0] += 0.02

    out_pre = _make_mock_stage1_harness(n_envs=2, trajs=[bad_t, good_t])
    assert out_pre["res"]["guard_fail"][0] == "total_torque_guard_prestep_exceeded"
    assert out_pre["res"]["guard_fail"][1] == "wave_aborted_unproven_multiworld_isolation"
    assert len(out_pre["writes"]) == 0
    assert out_pre["steps"] == 0

    # Lane 0 finishes after tick 0; lane 1 keeps running — lane 0 holds measured q_cur, NOT home.
    short_l0 = np.tile(home_q[None, :], (1, 1))
    short_l0[0, 0] = home_q[0] + 0.06
    long_l1 = np.tile(home_q[None, :], (3, 1))
    long_l1[:, 0] = home_q[0] + 0.03
    out_hold = _make_mock_stage1_harness(n_envs=2, trajs=[short_l0, long_l1])
    assert out_hold["res"]["guard_fail"] == [None, None]
    assert len(out_hold["res"]["rec_a12"][0]) == 1
    assert len(out_hold["res"]["rec_a12"][1]) == 3
    # During lane 1's later ticks, lane 0 target stays at its latched post-tick-0 measured pose (> home).
    later_l0_tgt = out_hold["writes"][-1][0][0, 0]
    assert later_l0_tgt > home_q[0] + 0.03


# ---------------------------------------------------------------------------
# 2. Dual-asset contract portable negatives & pre-torch runner guards
# ---------------------------------------------------------------------------


@pytest.mark.sim_deps
def test_dual_asset_portable_negatives_and_pre_torch_guards(tmp_path: Path) -> None:
    phys = tmp_path / "phys.usd"
    ana = tmp_path / "ana.usda"
    man = tmp_path / "ana.json"
    phys.write_bytes(b"phys")
    ana.write_bytes(b"ana")
    man.write_text('{"benchmark_physics_unchanged": true, "sha256": {}}', encoding="utf-8")

    with pytest.raises(ValueError, match="distinct"):
        da.build_asset_contract(phys, phys, man, da.MANIFEST_SHA)
    with pytest.raises(ValueError, match="wrong canonical cooked physical"):
        da.build_asset_contract(phys, ana, man, da.MANIFEST_SHA)
    with pytest.raises(ValueError, match="explicit"):
        da.verify_asset_contract(None, phys)
    with pytest.raises(ValueError):
        _make_so101_model(phys, None)

    # All Stage 1 & Stage 2 entrypoints refuse missing/invalid dual_asset_contract BEFORE importing torch.
    with pytest.raises(ValueError, match="wrong canonical cooked physical|explicit dual asset contract"):
        run_stage1_batched_certification([{"category": "cat1_normal", "seed": 985100}], tmp_path / "c1", robot_usd_path=phys, dual_asset_contract=None)
    with pytest.raises(ValueError, match="wrong canonical cooked physical|explicit dual asset contract"):
        run_stage1_task_batched_certification(
            [{"category": "nominal", "seed": 985200}],
            task_id="cube_stack_v1",
            cert_dir=tmp_path / "c2",
            robot_usd_path=phys,
            dual_asset_contract=None,
            plan_bundle_manifest_sha256="a1b2c3d4" * 8,
        )
    with pytest.raises(ValueError, match="stage1_receipt_path"):
        run_stage2_batched_render_and_export([], tmp_path / "s2", dual_asset_contract=None)
    with pytest.raises(ValueError, match="certified_records must be non-empty"):
        run_stage2_task_batched_render_and_export([], task_id="cube_stack_v1", out_dir=tmp_path / "s2t", dual_asset_contract=None)
    with pytest.raises(ValueError, match="stage1_receipt_path"):
        run_stage2_task_batched_render_and_export(
            [{"category": "nominal", "seed": 985200}],
            task_id="cube_stack_v1",
            out_dir=tmp_path / "s2t",
            dual_asset_contract=None,
        )


# ---------------------------------------------------------------------------
# 3. Opt-in hardening: stdlib doctor, dry-run seed guard, identities, quota-tight, pose-pack
# ---------------------------------------------------------------------------


def test_stdlib_doctor_bootstrap_without_third_party_packages() -> None:
    blocker = (
        "import sys\n"
        "class _Block:\n"
        "    BLOCK = {'numpy', 'scipy', 'pyarrow', 'PIL', 'yaml', 'pxr', 'torch', 'isaaclab'}\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.')[0]\n"
        "        if root in self.BLOCK:\n"
        "            raise ModuleNotFoundError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "sys.argv = ['so101_factory.py', 'doctor', '--json']\n"
        f"exec(open({str(CLI_FACTORY)!r}).read(), {{'__name__': '__main__', '__file__': {str(CLI_FACTORY)!r}}})\n"
    )
    proc = subprocess.run([sys.executable, "-c", blocker], cwd=str(REPO_ROOT), env=_cpu_env(), capture_output=True, text=True, timeout=30)
    # Exits 1 because required numpy/scipy/pyarrow are blocked, yet MUST emit valid JSON without ImportError traceback!
    assert "Traceback" not in proc.stderr
    doc = json.loads(proc.stdout)
    assert doc["stdlib_bootstrap"] is True
    assert doc["ok"] is False
    assert doc["cpu_dependencies"]["numpy"] is False
    assert all(row["ok"] for row in doc["bundled_assets"])
    assert doc["seed_splits_disjoint"] is True
    assert doc["gpu_touched"] is False


def test_run_two_stage_factory_dry_run_seed_guard_and_identities() -> None:
    # Reserved/protected seeds MUST fail closed even in plan_only!
    for bad_seed in ("940000", "962100", "998300", "5000"):
        proc = subprocess.run(
            [sys.executable, str(CLI_TWO_STAGE), "--mode", "plan_only", "--categories", "cat1_normal", "--seed-base", bad_seed],
            cwd=str(REPO_ROOT),
            env=_cpu_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode != 0, f"expected dry-run rejection for seed {bad_seed}"
        assert "reserved/protected" in proc.stderr

    # Fresh seed succeeds and emits immutable identities + seed_check.
    ok_proc = subprocess.run(
        [sys.executable, str(CLI_TWO_STAGE), "--mode", "plan_only", "--categories", "cat1_normal", "--seed-base", "985100", "--quota-tight", "--quota-per-category", "1"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    plan = json.loads(ok_proc.stdout)
    assert plan["seed_check"]["ok"] is True
    assert plan["quota_tight"] is True
    assert plan["stop_after_quotas"] == {"cat1_normal": 1}
    assert len(plan["effective_scene_digest"]) == 64
    assert len(plan["run_request_digest"]) == 64

    # Immutable config_digest invariance to notes/source_path vs sensitivity to semantic fields.
    cfg = load_factory_config(REPO_ROOT / "configs/factory/examples/bimanual_cube_sort_n1.yaml")
    ev1 = evaluate_factory_config(cfg)
    import dataclasses

    cfg_notes = dataclasses.replace(cfg, notes="changed annotation", source_path="/other/path.yaml")
    assert cfg_notes.config_digest() == cfg.config_digest()
    cfg_qt = dataclasses.replace(cfg, quota_tight=not cfg.quota_tight)
    assert cfg_qt.config_digest() != cfg.config_digest()
    ev_qt = evaluate_factory_config(cfg_qt)
    assert ev_qt["run_request_digest"] != ev1["run_request_digest"]
    id_a = compute_factory_scene_identity(
        task_id="cube_stack_v1",
        template_scene_digest="a" * 64,
        embodiment_digest="b" * 64,
        environment_profile="m16_hybrid_legacy_overhead_v1",
        arm_layout_preset="tabletop_parallel_v1",
        home_pose_preset="folded_home_v1",
        resolution_hw=(480, 480),
    )
    id_b = compute_factory_scene_identity(
        task_id="cube_stack_v1",
        template_scene_digest="a" * 64,
        embodiment_digest="b" * 64,
        environment_profile="m16_hybrid_legacy_overhead_v1",
        arm_layout_preset="tabletop_parallel_v1",
        home_pose_preset="folded_home_v1",
        resolution_hw=(256, 256),
    )
    assert id_a != id_b
    assert compute_run_request_digest({"x": 1, "y": 2}) == compute_run_request_digest({"y": 2, "x": 1})


def test_quota_tight_batch_selection() -> None:
    pending = [{"category": "cat1", "seed": 985100 + i} for i in range(6)]
    # Default (quota_tight=False) fills all 4 slots.
    b_lax, c_lax = _select_next_certification_batch(pending, 0, 4, {}, {"cat1": 2}, quota_tight=False)
    assert len(b_lax) == 4 and c_lax == 4
    # Opt-in quota_tight=True caps in-batch picks to remaining quota (2 -> 1 -> 0)
    # and keeps cursor before deferred replacements so failures never starve the pool.
    b1, c1 = _select_next_certification_batch(pending, 0, 4, {}, {"cat1": 2}, quota_tight=True)
    assert len(b1) == 2 and c1 == 2
    b_retry, c_retry = _select_next_certification_batch(pending, c1, 4, {}, {"cat1": 2}, quota_tight=True)
    assert [r["seed"] for r in b_retry] == [985102, 985103] and c_retry == 4
    b2, c2 = _select_next_certification_batch(pending, c1, 4, {"cat1": 1}, {"cat1": 2}, quota_tight=True)
    assert [r["seed"] for r in b2] == [985102] and c2 == 3
    b3, c3 = _select_next_certification_batch(pending, c2, 4, {"cat1": 2}, {"cat1": 2}, quota_tight=True)
    assert len(b3) == 0 and c3 == 6


def test_cpu_equivalent_pose_pack_and_cli() -> None:
    for layout in ("tabletop_parallel_v1", "tabletop_convergent_v1", "side_opposed_aloha_v1", "humanoid_shoulder_v1"):
        for task in ("cube_handover_v1", "cube_stack_v1", "bimanual_cube_sort_v1"):
            pack = build_cpu_equivalent_pose_pack(arm_layout_preset=layout, home_pose_preset="folded_home_v1", task_id=task)
            assert pack["evidence_tier"] == "cpu_kinematic_pose_pack_no_physics"
            assert pack["physical_certification"] is False and pack["gpu_touched"] is False
            assert len(pack["pose_pack_sha256"]) == 64
            assert all(p["wrist_cam_clearance_ok"] and p["within_joint_limits"] for p in pack["poses"])
    proc = subprocess.run(
        [sys.executable, str(CLI_FACTORY), "pose-pack", "--task", "cube_stack_v1", "--arm-layout", "tabletop_parallel_v1", "--json"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    cli_pack = json.loads(proc.stdout)
    assert cli_pack["pose_pack_sha256"] == build_cpu_equivalent_pose_pack(task_id="cube_stack_v1")["pose_pack_sha256"]


# ---------------------------------------------------------------------------
# 4. Optional live-local-USD dual-asset + pose-pack parity (env-var gated)
# ---------------------------------------------------------------------------


def test_local_dual_asset_rehash_joint_parity_and_pose_pack(tmp_path: Path) -> None:
    phys_env = os.environ.get("SO101_ROBOT_USD_PATH", "").strip()
    ana_env = os.environ.get("SO101_ANALYTICAL_USD_PATH", "").strip()
    man_env = os.environ.get("SO101_ANALYTICAL_MANIFEST_PATH", "").strip()
    if not (phys_env and ana_env and man_env):
        pytest.skip("Local dual-asset env vars not set (portable CPU mode)")

    phys = Path(phys_env)
    ana = Path(ana_env)
    man = Path(man_env)
    contract = da.build_asset_contract(phys, ana, man, da.MANIFEST_SHA)
    model, proof = da.make_calibrated_model(contract, phys)
    assert proof["analytical_meshes"] == 17
    assert proof["verified_dependency_count"] == 21
    assert len(proof["composed_layers"]) == 19
    assert proof["exact_joint_parity"] is True
    assert proof["calibration"]["tcp_position_gripper_m"] == list(da.CANONICAL_TCP_POSITION_GRIPPER_M)

    # Cooked physical hulls MUST still fail SO101Model triangle parser.
    from bimanual_so101.core.so101_model import SO101Model

    with pytest.raises(ValueError, match="Expected finite triangle mesh"):
        SO101Model(phys)

    # Dependency mutation / missing negative probes (no source file modified).
    target = next(Path(x) for x in contract["analytical_dependencies"] if x != str(ana.resolve()))
    orig_sha = da.sha
    orig_is_file = Path.is_file
    with patch.object(da, "sha", side_effect=lambda p: "0" * 64 if Path(p) == target else orig_sha(p)):
        with pytest.raises(ValueError, match="dependency hash changed"):
            da.build_asset_contract(phys, ana, man, da.MANIFEST_SHA)
    with patch.object(Path, "is_file", lambda p: False if p == target else orig_is_file(p)):
        with pytest.raises(ValueError, match="dependency missing"):
            da.build_asset_contract(phys, ana, man, da.MANIFEST_SHA)

    # check_stage1_dual_evidence positive + tampering negatives (synthetic control-plane fixture only).
    prov = {"dual_asset_contract": contract, "analytical_calibration_proof": proof}
    rec_p = tmp_path / "r.json"
    own_p = tmp_path / "o.json"
    spec_p = tmp_path / "s.json"
    res_p = tmp_path / "x.json"

    def _w(p: Path, doc: dict[str, Any]) -> str:
        p.write_text(json.dumps(doc), encoding="utf-8")
        return da.sha(p)

    _w(rec_p, {"provenance": prov})
    h1 = _w(spec_p, {"dual_asset_contract": contract})
    h2 = _w(res_p, {"provenance": prov})
    owner_doc = {
        "dual_asset_contract": contract,
        "artifacts": {
            "stage1_worker_spec_path": str(spec_p),
            "stage1_worker_spec_sha256": h1,
            "stage1_worker_result_path": str(res_p),
            "stage1_worker_result_sha256": h2,
        },
    }
    _w(own_p, owner_doc)
    assert da.check_stage1_dual_evidence(rec_p, own_p, contract, phys) == contract
    _w(rec_p, {"provenance": {"dual_asset_contract": contract}})
    with pytest.raises(ValueError, match="calibration proof"):
        da.check_stage1_dual_evidence(rec_p, own_p, contract, phys)
    _w(rec_p, {"provenance": prov})
    _w(spec_p, {"dual_asset_contract": {}})
    with pytest.raises(ValueError, match="artifact hash"):
        da.check_stage1_dual_evidence(rec_p, own_p, contract, phys)
    owner_doc["artifacts"]["stage1_worker_spec_sha256"] = da.sha(spec_p)
    _w(own_p, owner_doc)
    with pytest.raises(ValueError, match="artifact contract"):
        da.check_stage1_dual_evidence(rec_p, own_p, contract, phys)

    # Exact < 1e-12 parity between CPU equivalent pose-pack and calibrated SO101Model across all 4 layouts.
    for layout in ("tabletop_parallel_v1", "tabletop_convergent_v1", "side_opposed_aloha_v1", "humanoid_shoulder_v1"):
        pack = build_cpu_equivalent_pose_pack(arm_layout_preset=layout, home_pose_preset="folded_home_v1", task_id="cube_stack_v1")
        parity = verify_pose_pack_against_calibrated_model(pack, model, arm_layout_preset=layout, pos_tol_m=1e-12, rot_tol=1e-12, clr_tol_m=1e-12)
        assert parity["verified"] is True
