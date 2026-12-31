"""Regression tests for independent aa5403a archive audit P0 findings (CPU-only)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bimanual_so101.core import dual_assets as da
from bimanual_so101.core.doctor_bootstrap import run_stdlib_doctor
from bimanual_so101.core.home_poses import home_pose_q_2x6
from bimanual_so101.core.paths import REPO_ROOT
from bimanual_so101.core.task_contract import NATIVE_ARM_JOINT_NAMES
from bimanual_so101.data.batched_factory import (
    _execute_guarded_task_stage1_batch,
    _run_canonical_guarded_reset_settle,
    is_physical_evaluator_failure,
    run_stage2_task_batched_render_and_export,
)
from bimanual_so101.factory import (
    MAX_BEGINNER_PLAN_COUNT,
    CubeStackEvalSpec,
    CubeStackTaskEvaluator,
    canonical_so101_embodiment,
    compute_factory_job_identity,
    compute_factory_scene_identity,
    load_factory_config,
    make_multi_object_frame,
    validate_stage1_cert_gate,
)
from bimanual_so101.factory.tasks import TASK_REGISTRY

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
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )
    env.update(extra)
    return env


def _cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=90,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sign_synthetic_owner(receipt_p: Path, out_dir: Path, robot_usd: Path, *, job_identity_digest: str | None, run_request_digest: str | None, task_id: str, profile_id: str = "canonical_n1") -> Path:
    rec_doc = json.loads(receipt_p.read_text(encoding="utf-8"))
    npz_hashes = {
        f"{r['category']}:seed{r['seed']}": str(r["cert_npz_sha256"])
        for r in rec_doc["certified_records"]
    }
    spec_p = out_dir / "stage1_worker_spec.json"
    spec_doc: dict[str, Any] = {
        "task_id": task_id,
        "environment_profile": rec_doc["environment_profile"],
        "profile_id": profile_id,
        "robot_usd_path": str(robot_usd),
        "effective_scene_digest": rec_doc["provenance"].get("effective_scene_digest"),
        "job_identity_digest": job_identity_digest,
        "run_request_digest": run_request_digest,
    }
    spec_p.write_text(json.dumps(spec_doc, indent=2) + "\n", encoding="utf-8")
    res_p = out_dir / "stage1_worker_result.json"
    res_p.write_text(json.dumps(rec_doc, indent=2) + "\n", encoding="utf-8")
    owner_p = out_dir / "stage1_owner_provenance.json"
    owner_doc: dict[str, Any] = {
        "schema_version": "stage1_owner_provenance_v1",
        "status": "pass",
        "robot_usd_path": str(robot_usd),
        "robot_usd_sha256": _sha256_file(robot_usd),
        "effective_scene_digest": rec_doc["provenance"].get("effective_scene_digest"),
        "job_identity_digest": job_identity_digest,
        "run_request_digest": run_request_digest,
        "stages": {
            "stage1": {
                "status": "pass",
                "exit_code": 0,
                "pgid_reaped": True,
                "cleanup_completed": True,
                "wall_s": 1.0,
            }
        },
        "artifacts": {
            "stage1_receipt_path": str(receipt_p),
            "stage1_receipt_sha256": _sha256_file(receipt_p),
            "stage1_worker_spec_path": str(spec_p),
            "stage1_worker_spec_sha256": _sha256_file(spec_p),
            "stage1_worker_result_path": str(res_p),
            "stage1_worker_result_sha256": _sha256_file(res_p),
            "certified_npz_sha256s": npz_hashes,
        },
    }
    owner_p.write_text(json.dumps(owner_doc, indent=2) + "\n", encoding="utf-8")
    return owner_p


# ---------------------------------------------------------------------------
# Findings 1 & 3: job_identity_digest vs per-stage run_request_digest + consequential fields
# ---------------------------------------------------------------------------


def test_findings_1_and_3_request_digest_fields_and_stage1_to_stage2_handoff(tmp_path: Path) -> None:
    def _plan_json(*extra: str) -> dict[str, Any]:
        p = _cli(
            CLI_TWO_STAGE,
            "--mode",
            "plan_only",
            "--categories",
            "cat1_normal",
            "--seed-base",
            "990000",
            *extra,
        )
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout)

    base = _plan_json("--workspace-mode", "coverage_20mm_15deg", "--wall-s", "900", "--max-total-vram-mib", "28672")
    p_ws = _plan_json("--workspace-mode", "parity_15mm_10deg", "--wall-s", "900", "--max-total-vram-mib", "28672")
    p_wall = _plan_json("--workspace-mode", "coverage_20mm_15deg", "--wall-s", "1800", "--max-total-vram-mib", "28672")
    p_vram = _plan_json("--workspace-mode", "coverage_20mm_15deg", "--wall-s", "900", "--max-total-vram-mib", "30000")

    # Consequential fields MUST change per-stage run_request_digest.
    assert base["run_request_digest"] != p_ws["run_request_digest"]
    assert base["run_request_digest"] != p_wall["run_request_digest"]
    assert base["run_request_digest"] != p_vram["run_request_digest"]
    # Operational caps (wall_s / max_total_vram_mib) MUST keep stage-invariant job_identity_digest identical.
    assert base["job_identity_digest"] == p_wall["job_identity_digest"]
    assert base["job_identity_digest"] == p_vram["job_identity_digest"]

    # Build a synthetic nominal bimanual_cube_sort_v1 Stage 1 receipt with scene_overrides={}
    # and verify legitimate stage2_only handoff passes while keeping independent digests!
    from tests.test_native_scenes_and_bridge_cpu import _build_synthetic_multi_object_fixture

    fx_dir = tmp_path / "sort_s1"
    fx = _build_synthetic_multi_object_fixture(fx_dir, task_id="bimanual_cube_sort_v1", seed=990200)
    fake_usd = tmp_path / "fake_robot.usd"
    fake_usd.write_bytes(b"synthetic-usd-bytes-for-cpu-digest-test")
    rec_p = fx["receipt_p"]
    rec_doc = json.loads(rec_p.read_text(encoding="utf-8"))
    emb = canonical_so101_embodiment()
    tmpl_digest = TASK_REGISTRY["bimanual_cube_sort_v1"].scene_spec.spec_digest()
    eff_scene_digest = compute_factory_scene_identity(
        task_id="bimanual_cube_sort_v1",
        template_scene_digest=tmpl_digest,
        embodiment_digest=emb.spec_digest(),
        environment_profile=rec_doc["environment_profile"],
        arm_layout_preset="tabletop_parallel_v1",
        home_pose_preset="folded_home_v1",
        applied_overrides={},
        renderer_variant="ovrtx_pathtraced",
        resolution_hw=(480, 480),
        overview_camera_preset=None,
    )
    jid = compute_factory_job_identity(
        task_id="bimanual_cube_sort_v1",
        environment_profile=rec_doc["environment_profile"],
        template_scene_digest=tmpl_digest,
        effective_scene_digest=eff_scene_digest,
        embodiment_digest=emb.spec_digest(),
        arm_layout_preset="tabletop_parallel_v1",
        home_pose_preset="folded_home_v1",
        dual_asset_contract_digest=None,
        clean100_manifest=False,
        plan_bundle_manifest_sha256=rec_doc["provenance"].get("plan_bundle_manifest_sha256"),
        job_spec_digest=rec_doc["provenance"].get("job_spec_digest"),
    )
    s1_rr = hashlib.sha256(b"synthetic-stage1-run-request").hexdigest()
    rec_doc["provenance"]["robot_usd_sha256"] = _sha256_file(fake_usd)
    rec_doc["provenance"]["scene_overrides"] = {}
    rec_doc["provenance"]["effective_scene_digest"] = eff_scene_digest
    rec_doc["provenance"]["job_identity_digest"] = jid
    rec_doc["provenance"]["run_request_digest"] = s1_rr
    rec_doc["provenance"]["profile_id"] = "canonical_n1"
    rec_p.write_text(json.dumps(rec_doc, indent=2) + "\n", encoding="utf-8")
    owner_p = _sign_synthetic_owner(
        rec_p,
        fx_dir,
        fake_usd,
        job_identity_digest=jid,
        run_request_digest=s1_rr,
        task_id="bimanual_cube_sort_v1",
        profile_id="canonical_n1",
    )
    s1_sha = _sha256_file(rec_p)

    # Positive: legitimate stage2_only preview binds original Stage 1 receipt/request digests + matches job_identity_digest.
    s2_ok = _plan_json(
        "--mode",
        "stage2_only",
        "--task",
        "bimanual_cube_sort_v1",
        "--stage1-receipt",
        str(rec_p),
        "--stage1-owner-receipt",
        str(owner_p),
        "--robot-usd-path",
        str(fake_usd),
        "--expected-stage1-receipt-sha256",
        s1_sha,
        "--expected-stage1-run-request-digest",
        s1_rr,
        "--num-render-envs",
        "1",
        "--allow-noncanonical-robot-usd",
    )
    assert s2_ok["job_identity_digest"] == jid
    assert s2_ok["run_request_digest"] != s1_rr
    st_prev = s2_ok["target"]
    assert st_prev["strict_cert_gate_ok"] is True
    assert st_prev["job_identity_matches_stage1"] is True
    assert st_prev["stage1_receipt_sha256"] == s1_sha
    assert st_prev["stage1_run_request_digest"] == s1_rr

    # Negative: validate_stage1_cert_gate rejects wrong receipt SHA, wrong job_identity_digest, and wrong Stage 1 digest.
    wrong_sha = hashlib.sha256(b"wrong-digest").hexdigest()
    with pytest.raises(ValueError, match="receipt SHA-256 mismatch"):
        validate_stage1_cert_gate(rec_p, expected_task_id="bimanual_cube_sort_v1", expected_receipt_sha256=wrong_sha)
    with pytest.raises(ValueError, match="job_identity_digest mismatch"):
        validate_stage1_cert_gate(rec_p, expected_task_id="bimanual_cube_sort_v1", expected_job_identity_digest=wrong_sha)
    with pytest.raises(ValueError, match="run_request_digest mismatch"):
        validate_stage1_cert_gate(rec_p, expected_task_id="bimanual_cube_sort_v1", expected_run_request_digest=s2_ok["run_request_digest"])

    # Direct pre-torch Stage 2 rejects wrong stage1_receipt_sha256 / job_identity_digest.
    with pytest.raises(ValueError, match="receipt SHA-256 mismatch"):
        run_stage2_task_batched_render_and_export(
            rec_doc["certified_records"],
            task_id="bimanual_cube_sort_v1",
            out_dir=tmp_path / "s2_bad_sha",
            robot_usd_path=fake_usd,
            stage1_receipt_path=rec_p,
            owner_receipt_path=owner_p,
            expected_stage1_receipt_sha256=wrong_sha,
            expected_job_identity_digest=jid,
            expected_stage1_run_request_digest=s1_rr,
            stage2_run_request_digest=s2_ok["run_request_digest"],
            allow_noncanonical_robot_usd=True,
        )


# ---------------------------------------------------------------------------
# Finding 2: Physical evaluator failure wave-stop + guarded canonical 12-tick settle
# ---------------------------------------------------------------------------


def _run_n2_eval_mock(
    *,
    contacts_l0: tuple[tuple[str, str, float], ...] = (),
    qd_l0: np.ndarray | None = None,
    q_l0_override: np.ndarray | None = None,
    red_z_l0: float = 0.020,
    eval_timeout_s: float = 120.0,
    n_ticks: int = 4,
    settle_ticks: int = 0,
) -> dict[str, Any]:
    home_q = home_pose_q_2x6("folded_home_v1")
    limits = np.asarray(canonical_so101_embodiment().joint_limits_rad, dtype=np.float64)
    evaluators = [
        CubeStackTaskEvaluator(limits, _ADJ, spec=CubeStackEvalSpec(timeout_s=eval_timeout_s), home_pose_preset="folded_home_v1"),
        CubeStackTaskEvaluator(limits, _ADJ, spec=CubeStackEvalSpec(timeout_s=120.0), home_pose_preset="folded_home_v1"),
    ]
    q_l = np.tile(home_q[0][None, :], (2, 1)).astype(np.float64)
    q_r = np.tile(home_q[1][None, :], (2, 1)).astype(np.float64)
    qd_l = np.zeros((2, 6), dtype=np.float64)
    qd_r = np.zeros((2, 6), dtype=np.float64)
    steps = {"count": 0}
    zpad = np.zeros((2, 2), dtype=np.float64)
    tcp_cal = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 2, axis=0)
    tcp_cal[0, :3, 3] = [-0.25, -0.10, 0.18]
    tcp_cal[1, :3, 3] = [0.25, -0.10, 0.18]
    wrist_cal = np.array([[-0.25, -0.12, 0.25], [0.25, -0.12, 0.25]], dtype=np.float64)
    trajs = [np.tile(home_q.reshape(12)[None, :], (n_ticks, 1)) for _ in range(2)]

    def _read_obs(active_idx: list[int], held_12: np.ndarray, t_s: float) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for ei in active_idx:
            is_post = steps["count"] > 0 and ei == 0
            lq_use = q_l0_override.copy() if (is_post and q_l0_override is not None) else q_l[ei]
            lqd_use = qd_l0.copy() if (is_post and qd_l0 is not None) else qd_l[ei]
            rz = red_z_l0 if is_post else 0.020
            objs = {
                "RedCube": np.array([-0.34, -0.04, rz, 0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
                "BlueBaseBlock": np.array([-0.19, -0.04, 0.020, 0.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
            }
            fr = make_multi_object_frame(
                t_s=t_s,
                objects_xyzw=objs,
                left_names=NATIVE_ARM_JOINT_NAMES,
                right_names=NATIVE_ARM_JOINT_NAMES,
                left={"q": lq_use, "qd": lqd_use, "target": held_12[ei, :6], "effort": np.zeros(6), "gravity": np.zeros(6)},
                right={"q": q_r[ei], "qd": qd_r[ei], "target": held_12[ei, 6:], "effort": np.zeros(6), "gravity": np.zeros(6)},
                tcp=tcp_cal.copy(),
                desired_tcp=tcp_cal.copy(),
                wrist=wrist_cal.copy(),
                object_pad_forces={"RedCube": zpad, "BlueBaseBlock": zpad},
                pair_forces={("RedCube", "Table"): 0.49, ("BlueBaseBlock", "Table"): 0.69},
                contacts=contacts_l0 if is_post else (),
                wrist_cam_clearance_m=(0.18, 0.18),
                require_measured_kinematics=True,
            )
            out[ei] = (fr, objs, {"r0": 0.0})
        return out

    res = _execute_guarded_task_stage1_batch(
        trajs=trajs,
        n_envs=2,
        b_sz=2,
        home_q_12=home_q.reshape(12),
        left_names=NATIVE_ARM_JOINT_NAMES,
        right_names=NATIVE_ARM_JOINT_NAMES,
        evaluators=evaluators,
        reset_evaluator_fn=lambda i, fr0: evaluators[i].reset(fr0, (-0.34, -0.04), (-0.19, -0.04)),
        read_guard_state_fn=lambda: {
            "l_q_cur": q_l.copy(),
            "r_q_cur": q_r.copy(),
            "l_qd_cur": qd_l.copy(),
            "r_qd_cur": qd_r.copy(),
            "l_grav": np.zeros((2, 6)),
            "r_grav": np.zeros((2, 6)),
            "l_computed": np.zeros((2, 6)),
            "r_computed": np.zeros((2, 6)),
            "l_applied": np.zeros((2, 6)),
            "r_applied": np.zeros((2, 6)),
        },
        write_targets_fn=lambda *a: None,
        step_sim_fn=lambda: steps.__setitem__("count", steps["count"] + 1),
        read_obs_fn=_read_obs,
        req_objs=("RedCube", "BlueBaseBlock"),
        apply_grav=False,
        settle_ticks=settle_ticks,
        record_reset_evidence=settle_ticks > 0,
        allow_sibling_continue_on_guard_failure=False,
    )
    return {"res": res, "steps": steps["count"], "evaluators": evaluators}


@pytest.mark.parametrize("steps", [12, 60])
def test_task_reset_rejection_retains_only_trigger_lane_settle_trace(steps: int) -> None:
    result = _run_n2_eval_mock(red_z_l0=0.040, settle_ticks=steps)
    res = result["res"]
    assert result["steps"] == steps
    assert res["guard_fail"] == ["invalid_reset", "wave_aborted_unproven_multiworld_isolation"]
    assert res["rec_a12"] == [[], []]
    assert res["reset_settle_substeps_observed"] == [steps, steps]
    trace = res["guard_detail"][0]["reset_settle_trace"]
    assert [row["physics_step"] for row in trace] == list(range(max(1, steps - 23), steps + 1))
    assert trace[-1]["objects_xyz_wxyz_v_omega"]["RedCube"][2] == 0.040
    assert trace[-1]["pair_forces_n"][0] == ["RedCube", "Table", 0.49]
    assert "reset_settle_trace" not in res["guard_detail"][1]


def test_finding_2_physical_evaluator_failures_abort_wave_and_timeout_does_not() -> None:
    assert is_physical_evaluator_failure("forbidden_contact:left/gripper:Table") is True
    assert is_physical_evaluator_failure("actuator_limit") is True
    assert is_physical_evaluator_failure("joint_position_limit") is True
    assert is_physical_evaluator_failure("object_fell_off_table") is True
    assert is_physical_evaluator_failure("timeout") is False
    assert is_physical_evaluator_failure(None) is False

    # 1. forbidden_contact:left/gripper:Table halts immediately after tick 1.
    out_fc = _run_n2_eval_mock(contacts_l0=(("left/gripper", "Table", 0.5),))
    assert out_fc["steps"] == 1
    assert out_fc["res"]["wave_aborted"] is True
    assert out_fc["res"]["guard_fail"] == [
        "forbidden_contact:left/gripper:Table",
        "wave_aborted_unproven_multiworld_isolation",
    ]

    # 2. actuator_limit halts immediately after tick 1.
    out_act = _run_n2_eval_mock(qd_l0=np.array([15.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert out_act["steps"] == 1
    assert out_act["res"]["wave_aborted"] is True
    assert out_act["res"]["guard_fail"][0] == "actuator_limit"
    assert out_act["res"]["guard_fail"][1] == "wave_aborted_unproven_multiworld_isolation"

    # 3. joint_position_limit halts immediately after tick 1.
    out_jl = _run_n2_eval_mock(q_l0_override=np.array([9.0, -1.58, 1.46, 1.1, 0.0, 0.0]))
    assert out_jl["steps"] == 1
    assert out_jl["res"]["wave_aborted"] is True
    assert out_jl["res"]["guard_fail"][0] == "joint_position_limit"
    assert out_jl["res"]["guard_fail"][1] == "wave_aborted_unproven_multiworld_isolation"

    # 4. object_fell_off_table halts immediately after tick 1.
    out_fall = _run_n2_eval_mock(red_z_l0=-0.05)
    assert out_fall["steps"] == 1
    assert out_fall["res"]["wave_aborted"] is True
    assert out_fall["res"]["guard_fail"][0] == "object_fell_off_table"
    assert out_fall["res"]["guard_fail"][1] == "wave_aborted_unproven_multiworld_isolation"

    # 5. Ordinary semantic timeout does NOT abort sibling lane.
    out_to = _run_n2_eval_mock(eval_timeout_s=0.01, n_ticks=2)
    assert out_to["evaluators"][0].failure == "timeout"
    assert out_to["res"]["wave_aborted"] is False
    assert out_to["res"]["guard_fail"] == [None, None]
    assert out_to["steps"] == 6  # 2 control ticks * 3 physics substeps


def test_finding_2_canonical_guarded_12_tick_reset_settle() -> None:
    home_q = home_pose_q_2x6("folded_home_v1")

    def _run_settle(*, grav_l0: float = 0.0, clip_l0_after_step: bool = False) -> dict[str, Any]:
        writes: list[Any] = []
        steps = {"n": 0}
        lg = np.zeros((2, 6), dtype=np.float64)
        lg[0, 0] = grav_l0
        out = _run_canonical_guarded_reset_settle(
            num_envs=2,
            b_sz=2,
            settle_ticks=12,
            l_home_native=home_q[0],
            r_home_native=home_q[1],
            read_guard_state_fn=lambda: {
                "l_q_cur": np.tile(home_q[0][None, :], (2, 1)),
                "r_q_cur": np.tile(home_q[1][None, :], (2, 1)),
                "l_qd_cur": np.zeros((2, 6)),
                "r_qd_cur": np.zeros((2, 6)),
                "l_grav": lg.copy(),
                "r_grav": np.zeros((2, 6)),
                "l_computed": np.zeros((2, 6)),
                "r_computed": np.zeros((2, 6)),
                "l_applied": np.zeros((2, 6)),
                "r_applied": np.zeros((2, 6)),
            },
            write_targets_fn=lambda *a: writes.append(a),
            step_sim_fn=lambda: steps.__setitem__("n", steps["n"] + 1),
            read_settle_contacts_fn=lambda idxs, si: ({}, {}),
            read_wrist_cam_clearance_fn=lambda: (
                np.array([0.005 if clip_l0_after_step else 0.18, 0.18]),
                np.array([0.18, 0.18]),
            ),
            allow_sibling_continue_on_guard_failure=False,
        )
        return {"out": out, "writes": writes, "steps": steps["n"]}

    pre_bad = _run_settle(grav_l0=99.0)
    assert pre_bad["writes"] == [] and pre_bad["steps"] == 0 and pre_bad["out"]["wave_aborted"] is True
    assert 0 in pre_bad["out"]["init_guard_errs"]

    clip_bad = _run_settle(clip_l0_after_step=True)
    assert clip_bad["steps"] == 1 and clip_bad["out"]["ticks_executed"] == 1 and clip_bad["out"]["wave_aborted"] is True
    assert clip_bad["out"]["init_guard_errs"][0][0] == "wrist_camera_clearance_clip"

    clean = _run_settle()
    assert clean["steps"] == 12 and clean["out"]["ticks_executed"] == 12 and clean["out"]["wave_aborted"] is False
    assert clean["out"]["all_slots_clean"] is True


# ---------------------------------------------------------------------------
# Finding 5: Portable root-relative canonical dual-asset manifest (portable + env-gated local)
# ---------------------------------------------------------------------------


def test_finding_5_portable_dual_asset_manifest_negatives(tmp_path: Path) -> None:
    payload = da.build_portable_analytical_manifest_payload(lineage="portable_relative")
    assert payload["schema_version"] == da.PORTABLE_MANIFEST_SCHEMA
    assert payload["path_mode"] == "root_relative"
    assert payload["lineage_original_manifest_sha256"] == da.MANIFEST_SHA
    assert payload["lineage_original_analytical_sha256"] == da.ANALYTICAL_SHA
    assert len(payload["sha256"]) == 21
    assert all(not k.startswith("/") and ".." not in k and "\\" not in k for k in payload["sha256"])

    asset_root = tmp_path / "ext_assets"
    cam_dir = asset_root / "camera_equipped"
    cam_dir.mkdir(parents=True)
    phys = tmp_path / "phys.usd"
    phys.write_bytes(b"phys")
    ana = cam_dir / "robotstudio_camera.usda"
    ana.write_text("#usda 1.0\n", encoding="utf-8")

    # Negative: missing lineage / traversal key / absolute key / invented SHA / wrong manifest pin / stdlib doctor.
    bad_man = cam_dir / "bad_manifest.json"
    for label, mut in (
        ("missing_lineage", lambda d: d.pop("lineage_original_manifest_sha256")),
        ("traversal", lambda d: d["sha256"].__setitem__("../escape.usd", "0" * 64)),
        ("abs_key", lambda d: d["sha256"].__setitem__("/abs/escape.usd", "0" * 64)),
        ("invented_sha", lambda d: d["sha256"].__setitem__("camera_equipped/robotstudio_camera.usda", "f" * 64)),
    ):
        d = json.loads(json.dumps(payload))
        mut(d)
        bad_man.write_text(json.dumps(d), encoding="utf-8")
        m_sha = _sha256_file(bad_man)
        with pytest.raises(ValueError):
            da.build_asset_contract(phys, ana, bad_man, m_sha)
        doc = run_stdlib_doctor(
            robot_usd_path=phys,
            analytical_usd_path=ana,
            analytical_manifest_path=bad_man,
            analytical_manifest_sha256=m_sha,
        )
        assert doc["dual_asset_status"]["verified"] is False, label

    # Symlink escape check with a genuine manifest payload shape.
    bad_man.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="wrong canonical"):
        da.build_asset_contract(phys, ana, bad_man, "0" * 64)


def test_finding_5_relocated_portable_local_dual_asset_parity(tmp_path: Path) -> None:
    phys_env = os.environ.get("SO101_ROBOT_USD_PATH", "").strip()
    ana_env = os.environ.get("SO101_ANALYTICAL_USD_PATH", "").strip()
    man_env = os.environ.get("SO101_ANALYTICAL_MANIFEST_PATH", "").strip()
    if not (phys_env and ana_env and man_env):
        pytest.skip("Local dual-asset env vars not set (portable CPU mode)")

    phys = Path(phys_env).resolve()
    src_ana = Path(ana_env).resolve()
    src_root = src_ana.parent.parent.resolve()
    src_prefix = str(src_root)

    dst_root = tmp_path / "external_licensed_assets"
    for rel in da.CANONICAL_PORTABLE_REL_SHA256:
        out_p = dst_root / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if rel == "camera_equipped/robotstudio_camera.usda":
            txt = (src_root / rel).read_text(encoding="utf-8")
            txt = txt.replace(f"@{src_prefix}/standard/", "@../standard/").replace(f"@{src_prefix}/camera_equipped/", "@./")
            out_p.write_text(txt, encoding="utf-8")
        elif rel == "camera_equipped/robotstudio_camera_source.usda":
            txt = (src_root / rel).read_text(encoding="utf-8")
            txt = txt.replace(f"@{src_prefix}/sysid_camera/", "@../sysid_camera/")
            out_p.write_text(txt, encoding="utf-8")
        else:
            shutil.copy2(src_root / rel, out_p)

    man_p = dst_root / "camera_equipped" / "portable_manifest.json"
    man_payload = da.build_portable_analytical_manifest_payload(lineage="portable_relative")
    man_p.write_text(json.dumps(man_payload, indent=2) + "\n", encoding="utf-8")
    man_sha = _sha256_file(man_p)
    dst_ana = dst_root / "camera_equipped" / "robotstudio_camera.usda"

    contract = da.build_asset_contract(phys, dst_ana, man_p, man_sha)
    assert contract["manifest_lineage"] == "portable_root_relative"
    assert contract["semantic_dependency_digest"] == da.CANONICAL_PORTABLE_SEMANTIC_DIGEST
    assert da.verify_asset_contract(contract, phys) == contract

    _model, proof = da.make_calibrated_model(contract, phys)
    assert proof["manifest_lineage"] == "portable_root_relative"
    assert proof["analytical_meshes"] == 17
    assert proof["verified_dependency_count"] == 21
    assert len(proof["composed_layers"]) == 19
    assert all(Path(lp).is_relative_to(dst_root.resolve()) for lp in proof["composed_layers"])
    assert proof["exact_joint_parity"] is True

    doc = run_stdlib_doctor(
        robot_usd_path=phys,
        analytical_usd_path=dst_ana,
        analytical_manifest_path=man_p,
        analytical_manifest_sha256=man_sha,
    )
    assert doc["dual_asset_status"]["status"] == "verified"
    assert doc["dual_asset_status"]["manifest_lineage"] == "portable_root_relative"

    # Negative: 1-byte mutation inside relocated dependency fails closed.
    dep_mut = dst_root / "sysid_camera" / "payloads" / "materials.usda"
    orig_bytes = dep_mut.read_bytes()
    dep_mut.write_bytes(orig_bytes + b" ")
    try:
        with pytest.raises(ValueError, match="dependency hash changed"):
            da.build_asset_contract(phys, dst_ana, man_p, man_sha)
    finally:
        dep_mut.write_bytes(orig_bytes)

    # Negative: symlink escape outside dst_root fails closed.
    orig_mat = dep_mut.read_bytes()
    ext_mat = tmp_path / "outside_materials.usda"
    ext_mat.write_bytes(orig_mat)
    dep_mut.unlink()
    try:
        dep_mut.symlink_to(ext_mat)
    except OSError:
        dep_mut.write_bytes(orig_mat)
        pytest.skip("Symlink creation requires elevated privilege or Developer Mode on Windows")
    try:
        with pytest.raises(ValueError, match="escapes asset_root"):
            da.build_asset_contract(phys, dst_ana, man_p, man_sha)
    finally:
        dep_mut.unlink()
        dep_mut.write_bytes(orig_mat)

    # Negative: un-normalized absolute wrapper copy relocated with original-content manifest fails closed on composed layer escape.
    dst_orig = tmp_path / "relocated_abs_wrapper"
    shutil.copytree(dst_root, dst_orig)
    shutil.copy2(src_ana, dst_orig / "camera_equipped" / "robotstudio_camera.usda")
    shutil.copy2(src_root / "camera_equipped" / "robotstudio_camera_source.usda", dst_orig / "camera_equipped" / "robotstudio_camera_source.usda")
    man_orig = dst_orig / "camera_equipped" / "portable_orig_manifest.json"
    man_orig.write_text(json.dumps(da.build_portable_analytical_manifest_payload(lineage="original_content_relocated"), indent=2) + "\n", encoding="utf-8")
    c_orig = da.build_asset_contract(phys, dst_orig / "camera_equipped" / "robotstudio_camera.usda", man_orig, _sha256_file(man_orig))
    with pytest.raises(ValueError, match="composed analytical layer dependency mismatch"):
        da.make_calibrated_model(c_orig, phys)


# ---------------------------------------------------------------------------
# Finding 6: Guided count=100 rejected cleanly by MAX_BEGINNER_PLAN_COUNT=20
# ---------------------------------------------------------------------------


def test_finding_6_guided_count_100_rejected(tmp_path: Path) -> None:
    assert MAX_BEGINNER_PLAN_COUNT == 20
    bad_yaml = tmp_path / "count100.yaml"
    bad_yaml.write_text("schema_version: so101_factory_config_v1\ntask_id: cube_stack_v1\ncount: 100\n", encoding="utf-8")
    with pytest.raises(ValueError, match="out of bounds"):
        load_factory_config(bad_yaml)
    proc = _cli(CLI_FACTORY, "plan", "--task", "cube_stack_v1", "--count", "100", "--allow-unqualified", "--json")
    assert proc.returncode != 0
    assert "1..20" in (proc.stdout + proc.stderr)


# ---------------------------------------------------------------------------
# Isolated canonical N=1 reference contract & guided dual-asset flag gates
# ---------------------------------------------------------------------------


def test_isolated_canonical_n1_reference_evidence_contract() -> None:
    from tests.test_isolation_and_hygiene import FORBIDDEN_TEXT_PATTERNS

    ref_p = REPO_ROOT / "docs" / "reference_evidence" / "isolated_canonical_n1_0676e2f_seed1006100.json"
    assert ref_p.is_file()
    raw = ref_p.read_text(encoding="utf-8")
    for pat in FORBIDDEN_TEXT_PATTERNS:
        assert pat.search(raw) is None, f"Hygiene violation in {ref_p.name}: {pat.pattern!r}"
    assert "factory_external_dual_asset" not in raw

    doc = json.loads(raw)
    assert doc["schema_version"] == "so101_isolated_canonical_n1_reference_v1"
    assert doc["evidence_status"] == "isolated_canonical_n1_reference_not_staging_head"
    sc = doc["scope_disclaimer"]
    assert sc["derived_from_base_commit"] == "0676e2f09f563e9063e8aaa5a4571a5c61cab51d"
    assert sc["sealed_source_manifest_sha256"] == "f77fbfece46731a1cbd7864e1c01b30ac1c490411b0d6afb2a70e5b699084aa2"
    for flag in (
        "is_staging_head_live_pass",
        "is_multi_env_qualified",
        "inter_env_parity_claimed",
        "is_production_dataset",
        "training_permitted",
        "is_public_release_approved",
    ):
        assert sc[flag] is False, f"{flag} must be strict bool False"

    s1 = doc["stage1_certification"]
    assert s1["stage1_cert_receipt_sha256"] == "12f48902a4bd5ff70953b71337c455c126bce814eabde57fdf7d8ce6a0b7a6d6"
    assert s1["steps_executed"] == 826
    assert s1["contact_closure_substeps_checked"] == 2479
    assert s1["torque_guard_substeps_checked"] == 2478

    s2 = doc["stage2_render_and_export"]
    assert s2["dataset_manifest_sha256"] == "8aeeaad8ddbecdc06fc89edbeaab1efccb7545f43a13d0001cf4848d02a4961d"
    assert s2["total_frames"] == 826
    assert s2["sha256_manifest_verified_files"] == 9
    assert s2["inter_env_checks"] == 0
    assert s2["causality_and_bitwise_parity"]["same_tick_leak_detected"] is False
    assert s2["causality_and_bitwise_parity"]["causal_prev_action_verified"] is True


def test_guided_cli_stage1_bridge_dual_asset_placeholders_and_hold_cpu(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "stack_bundle"
    plan_proc = _cli(
        CLI_FACTORY,
        "plan",
        "--task",
        "cube_stack_v1",
        "--profile",
        "canonical_n1",
        "--count",
        "1",
        "--seed-base",
        "990300",
        "--cpu-workers",
        "1",
        "--resolution",
        "64x64",
        "--allow-unqualified",
        "--out-dir",
        str(bundle_dir),
        "--json",
    )
    assert plan_proc.returncode == 0, plan_proc.stdout + plan_proc.stderr
    plan_doc = json.loads(plan_proc.stdout)
    bm_sha = str(plan_doc["bundle_manifest_sha256"])

    # Case A: no dual flags -> emits explicit mandatory placeholders (not live_dispatch_ready).
    br_a = _cli(
        CLI_FACTORY,
        "stage1-bridge",
        "--bundle-dir",
        str(bundle_dir),
        "--expected-bundle-manifest-sha256",
        bm_sha,
        "--task",
        "cube_stack_v1",
        "--json",
    )
    assert br_a.returncode == 0, br_a.stdout + br_a.stderr
    doc_a = json.loads(br_a.stdout)
    assert doc_a["dual_asset_verified"] is False
    assert doc_a["dual_asset_flags_status"] == "PLACEHOLDERS_REQUIRED"
    assert doc_a["live_dispatch_ready"] is False
    cmd_a = doc_a["next_guarded_stage1_command"]
    assert "--robot-usd-path <local_robot.usd>" in cmd_a
    assert "--analytical-usd-path <local_analytical_camera.usda>" in cmd_a
    assert "--analytical-manifest-path <local_analytical_manifest.json>" in cmd_a
    assert "--analytical-manifest-sha256 <manifest_sha256>" in cmd_a

    # Case B: --robot-usd-path only -> still emits explicit analytical placeholders.
    dummy_usd = tmp_path / "dummy.usd"
    dummy_usd.write_bytes(b"dummy-usd")
    br_b = _cli(
        CLI_FACTORY,
        "stage1-bridge",
        "--bundle-dir",
        str(bundle_dir),
        "--expected-bundle-manifest-sha256",
        bm_sha,
        "--task",
        "cube_stack_v1",
        "--robot-usd-path",
        str(dummy_usd),
        "--json",
    )
    assert br_b.returncode == 0, br_b.stdout + br_b.stderr
    doc_b = json.loads(br_b.stdout)
    assert doc_b["dual_asset_verified"] is False
    assert doc_b["dual_asset_flags_status"] == "PLACEHOLDERS_REQUIRED"
    assert doc_b["live_dispatch_ready"] is False
    cmd_b = doc_b["next_guarded_stage1_command"]
    assert f"--robot-usd-path {dummy_usd}" in cmd_b
    assert "--analytical-usd-path <local_analytical_camera.usda>" in cmd_b
    assert "--analytical-manifest-path <local_analytical_manifest.json>" in cmd_b
    assert "--analytical-manifest-sha256 <manifest_sha256>" in cmd_b

    # Case C: --require-dual-assets without dual flags -> HOLD (exit 4), no live command.
    br_c = _cli(
        CLI_FACTORY,
        "stage1-bridge",
        "--bundle-dir",
        str(bundle_dir),
        "--expected-bundle-manifest-sha256",
        bm_sha,
        "--task",
        "cube_stack_v1",
        "--require-dual-assets",
        "--json",
    )
    assert br_c.returncode == 4
    doc_c = json.loads(br_c.stdout)
    assert doc_c["status"] == "HOLD_DUAL_ASSETS_REQUIRED"
    assert doc_c["dual_asset_flags_status"] == "HOLD_MISSING_DUAL_ASSETS"
    assert "next_guarded_stage1_command" not in doc_c
    assert "--explicit-go" not in br_c.stdout

    # Case D: partial analytical flags, or all 3 analytical without --robot-usd-path -> BRIDGE_REFUSED.
    dummy_ana = tmp_path / "dummy.usda"
    dummy_ana.write_text("#usda 1.0\n", encoding="utf-8")
    dummy_man = tmp_path / "dummy_man.json"
    dummy_man.write_text("{}\n", encoding="utf-8")
    dummy_msha = _sha256_file(dummy_man)
    for extra in (
        ("--analytical-usd-path", str(dummy_ana)),
        (
            "--analytical-usd-path",
            str(dummy_ana),
            "--analytical-manifest-path",
            str(dummy_man),
            "--analytical-manifest-sha256",
            dummy_msha,
        ),
    ):
        br_d = _cli(
            CLI_FACTORY,
            "stage1-bridge",
            "--bundle-dir",
            str(bundle_dir),
            "--expected-bundle-manifest-sha256",
            bm_sha,
            "--task",
            "cube_stack_v1",
            *extra,
            "--json",
        )
        assert br_d.returncode == 4
        assert json.loads(br_d.stdout)["status"] == "BRIDGE_REFUSED"
        assert "next_guarded_stage1_command" not in br_d.stdout
        assert "--explicit-go" not in br_d.stdout

    # Case E: all 4 dual flags with bogus files/SHA -> BRIDGE_REFUSED.
    br_e = _cli(
        CLI_FACTORY,
        "stage1-bridge",
        "--bundle-dir",
        str(bundle_dir),
        "--expected-bundle-manifest-sha256",
        bm_sha,
        "--task",
        "cube_stack_v1",
        "--robot-usd-path",
        str(dummy_usd),
        "--analytical-usd-path",
        str(dummy_ana),
        "--analytical-manifest-path",
        str(dummy_man),
        "--analytical-manifest-sha256",
        dummy_msha,
        "--json",
    )
    assert br_e.returncode == 4
    assert json.loads(br_e.stdout)["status"] == "BRIDGE_REFUSED"
    assert "next_guarded_stage1_command" not in br_e.stdout
    assert "--explicit-go" not in br_e.stdout


def test_guided_cli_certify_gate_holds_when_dual_assets_absent_cpu(tmp_path: Path) -> None:
    from tests.test_native_scenes_and_bridge_cpu import _build_synthetic_multi_object_fixture

    fx_dir = tmp_path / "sort_s1_gate"
    fx = _build_synthetic_multi_object_fixture(fx_dir, task_id="bimanual_cube_sort_v1", seed=990310)
    fake_usd = tmp_path / "fake_robot.usd"
    fake_usd.write_bytes(b"synthetic-usd-bytes-for-certify-gate-dual-flag-test")
    rec_p = fx["receipt_p"]
    rec_doc = json.loads(rec_p.read_text(encoding="utf-8"))
    rec_doc["provenance"]["robot_usd_sha256"] = _sha256_file(fake_usd)
    rec_doc["provenance"]["profile_id"] = "canonical_n1"
    rec_p.write_text(json.dumps(rec_doc, indent=2) + "\n", encoding="utf-8")
    owner_p = _sign_synthetic_owner(
        rec_p,
        fx_dir,
        fake_usd,
        job_identity_digest=rec_doc["provenance"].get("job_identity_digest"),
        run_request_digest=rec_doc["provenance"].get("run_request_digest"),
        task_id="bimanual_cube_sort_v1",
        profile_id="canonical_n1",
    )

    # Without --analytical-*: physical/owner checks pass, yet certify-gate MUST fail closed HOLD (exit 4).
    cg = _cli(
        CLI_FACTORY,
        "certify-gate",
        "--stage1-receipt",
        str(rec_p),
        "--task",
        "bimanual_cube_sort_v1",
        "--robot-usd-path",
        str(fake_usd),
        "--owner-receipt",
        str(owner_p),
        "--allow-noncanonical-robot-usd",
        "--json",
    )
    assert cg.returncode == 4, cg.stdout + cg.stderr
    doc = json.loads(cg.stdout)
    assert doc["status"] == "HOLD"
    assert doc["gate_status"] == "HOLD_MISSING_DUAL_ASSET_EVIDENCE"
    assert doc["dual_asset_flags_status"] == "HOLD_MISSING_DUAL_ASSETS"
    assert doc["ready_for_stage2_render"] is True
    assert doc["ready_for_live_dual_asset_stage2"] is False
    assert doc["live_dispatch_ready"] is False
    assert "next_guarded_stage2_command" not in doc
    assert "run_two_stage_factory.py" not in cg.stdout
    assert "--explicit-go" not in cg.stdout

    # Partial --analytical-usd-path -> exit 4, no live command.
    dummy_ana = tmp_path / "dummy.usda"
    dummy_ana.write_text("#usda 1.0\n", encoding="utf-8")
    cg_part = _cli(
        CLI_FACTORY,
        "certify-gate",
        "--stage1-receipt",
        str(rec_p),
        "--task",
        "bimanual_cube_sort_v1",
        "--robot-usd-path",
        str(fake_usd),
        "--owner-receipt",
        str(owner_p),
        "--analytical-usd-path",
        str(dummy_ana),
        "--allow-noncanonical-robot-usd",
        "--json",
    )
    assert cg_part.returncode == 4
    assert "next_guarded_stage2_command" not in cg_part.stdout
    assert "--explicit-go" not in cg_part.stdout

    # pose-pack --robot-usd-path alone without --analytical-* -> exit 4 (POSE_PACK_FAILED).
    pp_bad = _cli(
        CLI_FACTORY,
        "pose-pack",
        "--task",
        "cube_stack_v1",
        "--robot-usd-path",
        str(fake_usd),
        "--json",
    )
    assert pp_bad.returncode == 4
    assert json.loads(pp_bad.stdout)["status"] == "POSE_PACK_FAILED"


def test_guided_cli_stage1_bridge_verified_local_dual_assets(tmp_path: Path) -> None:
    phys_env = os.environ.get("SO101_ROBOT_USD_PATH", "").strip()
    ana_env = os.environ.get("SO101_ANALYTICAL_USD_PATH", "").strip()
    man_env = os.environ.get("SO101_ANALYTICAL_MANIFEST_PATH", "").strip()
    if not (phys_env and ana_env and man_env):
        pytest.skip("Local dual-asset env vars not set (portable CPU mode)")

    man_sha = _sha256_file(Path(man_env).resolve())
    bundle_dir = tmp_path / "stack_bundle_dual"
    plan_proc = _cli(
        CLI_FACTORY,
        "plan",
        "--task",
        "cube_stack_v1",
        "--profile",
        "canonical_n1",
        "--count",
        "1",
        "--seed-base",
        "990320",
        "--cpu-workers",
        "1",
        "--resolution",
        "64x64",
        "--allow-unqualified",
        "--out-dir",
        str(bundle_dir),
        "--json",
    )
    assert plan_proc.returncode == 0, plan_proc.stdout + plan_proc.stderr
    bm_sha = str(json.loads(plan_proc.stdout)["bundle_manifest_sha256"])

    br = _cli(
        CLI_FACTORY,
        "stage1-bridge",
        "--bundle-dir",
        str(bundle_dir),
        "--expected-bundle-manifest-sha256",
        bm_sha,
        "--task",
        "cube_stack_v1",
        "--robot-usd-path",
        phys_env,
        "--analytical-usd-path",
        ana_env,
        "--analytical-manifest-path",
        man_env,
        "--analytical-manifest-sha256",
        man_sha,
        "--require-dual-assets",
        "--json",
    )
    assert br.returncode == 0, br.stdout + br.stderr
    doc = json.loads(br.stdout)
    assert doc["dual_asset_verified"] is True
    assert doc["dual_asset_flags_status"] == "VERIFIED"
    assert doc["live_dispatch_ready"] is True
    assert isinstance(doc["dual_asset_contract_digest"], str) and len(doc["dual_asset_contract_digest"]) == 64
    cmd = doc["next_guarded_stage1_command"]
    assert "<local_analytical_" not in cmd
    assert f"--robot-usd-path {phys_env}" in cmd
    assert f"--analytical-usd-path {ana_env}" in cmd
    assert f"--analytical-manifest-path {man_env}" in cmd
    assert f"--analytical-manifest-sha256 {man_sha}" in cmd
