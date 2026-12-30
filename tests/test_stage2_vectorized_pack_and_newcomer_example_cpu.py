"""CPU-only verification for vectorized Stage 2 pose packing, wave bucketing, and newcomer example."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bimanual_so101.core.task_contract import NATIVE_ARM_JOINT_NAMES, to_native_arm_targets
from bimanual_so101.data.stage2_pack import (
    prepare_canonical_stage2_pose_batch,
    prepare_task_stage2_pose_batch,
    schedule_stage2_waves,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NEWCOMER_SCRIPT = REPO_ROOT / "examples" / "newcomer_custom_task" / "cube_reposition_template.py"
NEWCOMER_CFG = REPO_ROOT / "examples" / "newcomer_custom_task" / "cube_reposition_cpu.yaml"


def _legacy_canonical_tick(
    t: int,
    loaded: list[dict[str, np.ndarray]],
    ep_lens: list[int],
    left_names: list[str],
    right_names: list[str],
    n_envs: int,
) -> dict[str, np.ndarray]:
    b_sz = len(loaded)
    n_dist = len(loaded[0]["distractor_slot_names"])
    lq = np.zeros((n_envs, 6), dtype=np.float32)
    lqd = np.zeros((n_envs, 6), dtype=np.float32)
    rq = np.zeros((n_envs, 6), dtype=np.float32)
    rqd = np.zeros((n_envs, 6), dtype=np.float32)
    q_exp = np.zeros((n_envs, 12), dtype=np.float64)
    cp = np.zeros((n_envs, 7), dtype=np.float32)
    cv = np.zeros((n_envs, 6), dtype=np.float32)
    dp = np.zeros((n_envs, n_dist, 7), dtype=np.float32)
    for i in range(n_envs):
        src_i = i if i < b_sz else 0
        ti = min(t, ep_lens[src_i] - 1)
        q12 = loaded[src_i]["q_20hz"][ti].astype(np.float64)
        qd12 = loaded[src_i]["qd_20hz"][ti].astype(np.float64)
        q_exp[i] = q12
        lq[i], rq[i] = to_native_arm_targets(q12, left_names, right_names)
        lqd[i], rqd[i] = to_native_arm_targets(qd12, left_names, right_names)
        cs = loaded[src_i]["cube_20hz_xyzw"][ti]
        cp[i] = cs[:7]
        cv[i] = cs[7:13]
        dp[i] = loaded[src_i]["distractors_20hz_xyzw"][ti]
    return {"q_exp": q_exp, "lq_nat": lq, "rq_nat": rq, "lqd_nat": lqd, "rqd_nat": rqd, "cube_p": cp, "cube_v": cv, "dist_p": dp}


def test_vectorized_canonical_and_task_pose_pack_bit_exact_parity() -> None:
    rng = np.random.default_rng(42)
    lens = [12, 37, 21]
    n_envs = 4  # Padded tail wave (b_sz=3 < n_envs=4).
    slots = np.array(["slot_a", "slot_b"])
    loaded_canon = [
        {
            "q_20hz": rng.standard_normal((n, 12)).astype(np.float32),
            "qd_20hz": rng.standard_normal((n, 12)).astype(np.float32),
            "cube_20hz_xyzw": rng.standard_normal((n, 13)).astype(np.float32),
            "distractors_20hz_xyzw": rng.standard_normal((n, 2, 7)).astype(np.float32),
            "distractor_slot_names": slots,
        }
        for n in lens
    ]
    canon_names = list(NATIVE_ARM_JOINT_NAMES)
    perm_left = canon_names[3:] + canon_names[:3]
    perm_right = list(reversed(canon_names))

    for ln, rn in ((canon_names, canon_names), (perm_left, perm_right)):
        packed = prepare_canonical_stage2_pose_batch(loaded_canon, ln, rn, n_envs)
        for t in range(max(lens)):
            ref = _legacy_canonical_tick(t, loaded_canon, lens, ln, rn, n_envs)
            for k, arr_ref in ref.items():
                got = packed[k][t]
                assert got.dtype == arr_ref.dtype
                assert got.shape == arr_ref.shape
                assert np.array_equal(got, arr_ref), f"Mismatch on {k} tick {t}"

    req_objs = ("RedCube", "BlueBaseBlock")
    loaded_task = [
        {
            "q_20hz": rng.standard_normal((n, 12)).astype(np.float32),
            "qd_20hz": rng.standard_normal((n, 12)).astype(np.float32),
            "objects_20hz_xyzw": rng.standard_normal((n, 2, 13)).astype(np.float32),
            "object_names": req_objs,
        }
        for n in lens
    ]
    packed_t = prepare_task_stage2_pose_batch(loaded_task, req_objs, perm_left, perm_right, n_envs)
    for t in range(max(lens)):
        for ei in range(n_envs):
            src_i = ei if ei < len(lens) else 0
            ti = min(t, lens[src_i] - 1)
            q12 = loaded_task[src_i]["q_20hz"][ti].astype(np.float64)
            qd12 = loaded_task[src_i]["qd_20hz"][ti].astype(np.float64)
            ln_q, rn_q = to_native_arm_targets(q12, perm_left, perm_right)
            ln_qd, rn_qd = to_native_arm_targets(qd12, perm_left, perm_right)
            assert np.array_equal(packed_t["q_exp"][t, ei], q12)
            assert np.array_equal(packed_t["lq_nat"][t, ei], ln_q.astype(np.float32))
            assert np.array_equal(packed_t["rq_nat"][t, ei], rn_q.astype(np.float32))
            assert np.array_equal(packed_t["lqd_nat"][t, ei], ln_qd.astype(np.float32))
            assert np.array_equal(packed_t["rqd_nat"][t, ei], rn_qd.astype(np.float32))
            assert np.array_equal(packed_t["objects_p"][t, ei], loaded_task[src_i]["objects_20hz_xyzw"][ti, :, :7])

    # Negatives: non-positive num_envs, mismatched slot names, non-finite values.
    with pytest.raises(ValueError):
        prepare_canonical_stage2_pose_batch(loaded_canon, canon_names, canon_names, 0)
    bad_slot = [dict(loaded_canon[0]), {**loaded_canon[1], "distractor_slot_names": np.array(["other"])}]
    with pytest.raises(ValueError, match="distractor_slot_names"):
        prepare_canonical_stage2_pose_batch(bad_slot, canon_names, canon_names, 2)
    bad_q = loaded_canon[0]["q_20hz"].copy()
    bad_q[0, 0] = np.nan
    with pytest.raises(ValueError, match="q_20hz"):
        prepare_canonical_stage2_pose_batch([{**loaded_canon[0], "q_20hz": bad_q}], canon_names, canon_names, 1)


def test_schedule_stage2_waves_parity_reduction_and_negatives() -> None:
    recs = [{"seed": 100 + i, "steps_executed": L} for i, L in enumerate([950, 400, 920, 410, 910, 420])]
    seq = schedule_stage2_waves(recs, 2, pack_by_length=False)
    bkt = schedule_stage2_waves(recs, 2, pack_by_length=True)

    assert [[ep_i for ep_i, _ in w] for w in seq["waves"]] == [[0, 1], [2, 3], [4, 5]]
    assert seq["saved_wave_ticks"] == 0
    assert seq["baseline_wave_ticks"] == 950 + 920 + 910
    assert bkt["scheduled_wave_ticks"] == 950 + 910 + 410
    assert bkt["saved_wave_ticks"] == (950 + 920 + 910) - (950 + 910 + 410)
    assert sorted(ep_i for w in bkt["waves"] for ep_i, _ in w) == list(range(len(recs)))

    for bad_recs, bad_n, pack in (([], 2, False), (recs, 0, False), ([{"seed": 1, "steps_executed": 0}], 1, True)):
        with pytest.raises(ValueError):
            schedule_stage2_waves(bad_recs, bad_n, pack_by_length=pack)


def test_run_two_stage_cli_stage2_pack_flags_digest_behavior() -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )

    def _plan(*extra: str) -> dict[str, object]:
        p = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "run_two_stage_factory.py"), "--mode", "plan_only", *extra],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(p.stdout)

    d_base = _plan()
    d_vec = _plan("--vectorized-pose-pack")
    d_len = _plan("--pack-waves-by-length")
    assert d_base["vectorized_pose_pack"] is False and d_base["pack_waves_by_length"] is False
    assert d_vec["vectorized_pose_pack"] is True and d_vec["run_request_digest"] != d_base["run_request_digest"]
    assert d_len["pack_waves_by_length"] is True and d_len["run_request_digest"] != d_base["run_request_digest"]


def test_newcomer_custom_task_example_positive_negatives_and_hygiene(tmp_path: Path) -> None:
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
    out_dir = tmp_path / "newcomer_bundle"
    p_nom = subprocess.run(
        [sys.executable, str(NEWCOMER_SCRIPT), "--config", str(NEWCOMER_CFG), "--out-dir", str(out_dir), "--json"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert p_nom.returncode == 0, p_nom.stdout + p_nom.stderr
    doc = json.loads(p_nom.stdout)
    assert doc["ok"] is True and doc["stage1_handoff_supported"] is False and doc["gpu_touched"] is False
    ep = doc["episodes"][0]
    assert all(ep["clearance_report"]["checks"].values())
    assert len(list(out_dir.glob("*.npz"))) == 1 and len(list(out_dir.glob("*.json"))) == 1

    p_ov = subprocess.run(
        [sys.executable, str(NEWCOMER_SCRIPT), "--config", str(NEWCOMER_CFG), "--seed-base", "1007901", "--target-xy", "[-0.044,-0.228]", "--json"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert p_ov.returncode == 0, p_ov.stdout + p_ov.stderr
    assert json.loads(p_ov.stdout)["applied_overrides"]["target_xy_usd"] == pytest.approx([-0.044, -0.228])

    p_seed = subprocess.run(
        [sys.executable, str(NEWCOMER_SCRIPT), "--config", str(NEWCOMER_CFG), "--seed-base", "5000", "--json"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p_seed.returncode == 4 and json.loads(p_seed.stdout)["status"] == "SEED_CONFLICT"

    p_oob = subprocess.run(
        [sys.executable, str(NEWCOMER_SCRIPT), "--config", str(NEWCOMER_CFG), "--target-xy", "[0.5,0.5]", "--json"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p_oob.returncode != 0

    from test_isolation_and_hygiene import FORBIDDEN_TEXT_PATTERNS

    for fp in sorted((REPO_ROOT / "examples").rglob("*")):
        if fp.is_file() and fp.suffix in (".py", ".yaml", ".yml", ".md", ".json"):
            txt = fp.read_text(encoding="utf-8")
            for pat in FORBIDDEN_TEXT_PATTERNS:
                assert not pat.search(txt), f"{fp.relative_to(REPO_ROOT)} matched {pat.pattern!r}"
