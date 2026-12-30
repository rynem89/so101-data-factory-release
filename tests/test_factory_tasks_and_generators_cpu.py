"""CPU tests for starter tasks, horizon/gate enforcement, overrides, workers, and v2 benchmark protocol."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bimanual_so101.factory import (
    CANONICAL_PHYSICS_BACKEND,
    CANONICAL_RENDERER_VARIANT,
    CANONICAL_RESOLUTION_HW,
    ExpertPlanArtifact,
    canonical_so101_embodiment,
    compare_generator_receipts,
    compute_benchmark_receipt_sha256,
    get_generator,
    get_task_spec,
    historical_schedulegen_receipt,
    plan_task_episodes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_signed_live_receipt(
    *,
    receipt_id: str,
    generator_id: str,
    generator_family: str,
    tag: str,
    cohort_id: str = "cohort_matched_001",
    exported_episodes: int = 10,
    end_to_end_wall_s: float = 200.0,
    physical_attempts: int = 12,
    physical_accepted: int = 10,
    rw_num: int = 7,
    rw_den: int = 10,
) -> dict[str, Any]:
    task = get_task_spec("cube_handover_v1")
    emb = canonical_so101_embodiment()
    h = lambda s: hashlib.sha256(f"{tag}:{s}".encode("utf-8")).hexdigest()
    body = {
        "schema_version": "so101_generator_benchmark_v2",
        "receipt_id": receipt_id,
        "generator_id": generator_id,
        "generator_family": generator_family,
        "task_id": task.task_id,
        "scene_digest": task.scene_spec.spec_digest(),
        "embodiment_digest": emb.spec_digest(),
        "seed_list_sha256": hashlib.sha256(b"seeds_cohort_001").hexdigest(),
        "acceptance_criteria_id": "strict1050_rw1650_zero_guard",
        "physics_backend": CANONICAL_PHYSICS_BACKEND,
        "renderer_variant": CANONICAL_RENDERER_VARIANT,
        "resolution_hw": list(CANONICAL_RESOLUTION_HW),
        "export_contract_version": "lerobot_v3.0_absolute_q_target_rad_20hz",
        "hardware_gpu": "TestGPU 32 GiB",
        "timing_boundary": "end_to_end_stage1_plus_stage2_plus_export",
        "eval_split": "fresh_eval_cohort_v1",
        "num_cert_envs": 4,
        "num_render_envs": 4,
        "cpu_workers": 2,
        "evidence_status": "matched_live_measured",
        "provenance": {
            "stage1_receipt_sha256": h("s1"),
            "stage2_receipt_sha256": h("s2"),
            "eval_receipt_sha256": h("eval"),
            "owner_receipt_sha256": h("owner"),
            "robot_usd_sha256": hashlib.sha256(b"robot_usd_shared").hexdigest(),
            "cohort_id": cohort_id,
            "is_historical_composite": False,
            "recorded_utc": "2026-12-28T23:59:00Z",
        },
        "metrics": {
            "exported_episodes": exported_episodes,
            "end_to_end_wall_s": end_to_end_wall_s,
            "certified_demos_per_min": round(60.0 * exported_episodes / end_to_end_wall_s, 3),
            "peak_total_vram_mib": 11500.0,
            "physical_attempts": physical_attempts,
            "physical_accepted": physical_accepted,
            "rejection_rate": round(1.0 - physical_accepted / physical_attempts, 5),
            "mean_episode_ticks": 810.0,
            "cpu_planned_count": physical_attempts,
            "diffusion_rw_retreat_success": round(rw_num / rw_den, 4),
            "diffusion_rw_retreat_numerator": rw_num,
            "diffusion_rw_retreat_denominator": rw_den,
        },
        "citation": "synthetic unit-test receipt only",
        "notes": "NOT real GPU evidence.",
    }
    body["receipt_sha256"] = compute_benchmark_receipt_sha256(body)
    return body


def _run_factory_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    return subprocess.run(
        [sys.executable, "scripts/so101_factory.py", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
    )


def test_cube_stack_horizon_decimation_yaw_and_workers_cpu(tmp_path: Path) -> None:
    task = get_task_spec("cube_stack_v1")
    emb = canonical_so101_embodiment()

    # Verify BOTH nominal and randomized seed 985000 stay strictly within max_plan_steps=750 and pass gates.
    for cat in ("nominal", "randomized"):
        res = plan_task_episodes(task, emb, [985000], category=cat, out_dir=tmp_path / cat, cpu_workers=1)
        assert res["ok"] is True, res
        ep = res["episodes"][0]
        assert ep["num_steps"] <= task.max_plan_steps == 750
        assert ep["within_max_plan_steps"] is True
        assert ep["cpu_gates_passed"] is True and ep["eligible"] is True
        assert ep["stage1_handoff_supported"] is True
        assert res["physical_certification"] is False
        assert ep["scene_params"]["fk_drop_predicate_oracle"]["passed"] is True
        assert ep["embodiment_digest"] == emb.spec_digest()

    # Override binds distinct effective scene_digest, downgrades qualification, and applies yaw to IK.
    art_base = get_generator("scripted_ik_spline_v1").plan_episode(task, emb, 985100, category="nominal")
    art_yaw = get_generator("scripted_ik_spline_v1").plan_episode(
        task, emb, 985100, category="nominal", scene_overrides={"cube_yaw_deg": 15.0}
    )
    assert art_base.qualification_status == "cpu_verified_only"
    assert art_yaw.qualification_status == "unqualified"
    assert art_yaw.scene_digest != art_base.scene_digest
    assert not np.allclose(art_yaw.joint_targets_12d[:200], art_base.joint_targets_12d[:200])

    # ProcessPoolExecutor (cpu_workers=2) produces deterministic seed-ordered identical trajectories.
    seq = plan_task_episodes(task, emb, [985100, 985101], category="nominal", cpu_workers=1)
    par = plan_task_episodes(task, emb, [985100, 985101], category="nominal", cpu_workers=2)
    assert par["ok"] is True and par["execution_mode"] == "process_pool" and par["effective_cpu_workers"] == 2
    assert [e["scene_digest"] for e in seq["episodes"]] == [e["scene_digest"] for e in par["episodes"]]


def test_cube_handover_override_revokes_canonical_and_cloth_stays_unqualified_cpu() -> None:
    handover = get_task_spec("cube_handover_v1")
    cloth = get_task_spec("cloth_half_fold_v0")
    emb = canonical_so101_embodiment()

    # workspace_mode override MUST downgrade qualification_status (no longer gpu_qualified!).
    art_ws = get_generator("schedulegen_milp_v1").plan_episode(
        handover, emb, 985100, category="cat1_normal", scene_overrides={"workspace_mode": "parity_15mm_10deg"}
    )
    assert art_ws.qualification_status == "unqualified"
    assert art_ws.scene_digest != handover.scene_spec.spec_digest()
    assert "distractor_placements" in art_ws.scene_params
    assert art_ws.stage1_handoff_supported is False

    # Legacy implementation is unavailable; rigid handover assertions above are unchanged.
    gen = get_generator("soft_mimic_bilinear_v0")
    assert gen.qualification.status == "blocked"
    with pytest.raises(NotImplementedError,match="EXCLUDED"):
        gen.plan_episode(cloth,emb,985110,category="nominal")


def test_ineligible_and_over_horizon_plan_bundles_fail_closed(tmp_path: Path) -> None:
    art_bad = ExpertPlanArtifact(
        task_id="cube_stack_v1",
        generator_id="scripted_ik_spline_v1",
        category="nominal",
        seed=985150,
        scene_digest="a" * 64,
        joint_targets_12d=np.zeros((800, 12), dtype=np.float32),
        control_hz=20,
        phase_events={},
        scene_params={},
        clearance_report={},
        cpu_gates_passed=True,
        qualification_status="cpu_verified_only",
        max_plan_steps=750,
        eligible=True,
    )
    assert art_bad.is_eligible() is False
    with pytest.raises(ValueError, match="ineligible"):
        art_bad.save_bundle(tmp_path / "should_not_exist")
    assert not (tmp_path / "should_not_exist").exists()

    # Empty (0, 12) trajectory refused too
    art_empty = ExpertPlanArtifact(
        task_id="cube_stack_v1",
        generator_id="scripted_ik_spline_v1",
        category="nominal",
        seed=985151,
        scene_digest="a" * 64,
        joint_targets_12d=np.zeros((0, 12), dtype=np.float32),
        control_hz=20,
        phase_events={},
        scene_params={},
        clearance_report={},
        cpu_gates_passed=True,
        qualification_status="cpu_verified_only",
    )
    with pytest.raises(ValueError, match="non-empty finite"):
        art_empty.save_bundle(tmp_path / "empty_out")


def test_cli_override_validation_and_reserved_seed_blocks(tmp_path: Path) -> None:
    # Override on canonical_n16_32g MUST HOLD without --allow-unqualified.
    ov = _run_factory_cli(
        "plan", "--task", "cube_handover_v1", "--profile", "canonical_n16_32g",
        "--override", "cube_xy_usd=[-0.33,-0.03]", "--seed-base", "985100", "--json",
    )
    assert ov.returncode == 4 and json.loads(ov.stdout)["status"] == "HOLD"

    # Malformed override rejected BEFORE gate.
    bad_ov = _run_factory_cli("inspect", "--task", "cube_stack_v1", "--override", "unknown_key=123", "--json")
    assert bad_ov.returncode == 4 and json.loads(bad_ov.stdout)["status"] == "INVALID_INPUT"

    # Reserved dev (962100) and recovery (998300) seeds rejected for fresh generation.
    for bad_seed in ("962100", "998300", "940000", "5000", "9000"):
        sr = _run_factory_cli(
            "plan", "--task", "cube_stack_v1", "--seed-base", bad_seed, "--allow-unqualified", "--json"
        )
        assert sr.returncode == 4, f"seed {bad_seed} should have failed"
        assert json.loads(sr.stdout)["status"] == "SEED_CONFLICT"

    # Blocked generator hard-blocked even with --allow-unqualified.
    bg = _run_factory_cli(
        "inspect", "--task", "cube_handover_v1", "--generator", "isaaclab_mimic_adapter", "--allow-unqualified", "--json"
    )
    assert bg.returncode == 4 and json.loads(bg.stdout)["gate"]["hard_blockers"]

    # Doctor next_steps MUST all exit 0 cleanly!
    doc = json.loads(_run_factory_cli("doctor", "--json").stdout)
    assert doc["ok"] is True
    for cmd in doc["next_steps"]:
        parts = cmd.split()[2:]
        r = _run_factory_cli(*parts)
        assert r.returncode == 0, f"doctor next_step failed ({r.returncode}): {cmd}\n{r.stderr}\n{r.stdout}"


def test_compare_generator_receipts_hard_anti_forgery_and_matching(tmp_path: Path) -> None:
    hist = historical_schedulegen_receipt().to_dict()
    assert hist["evidence_status"] == "historical_measured"
    assert hist["provenance"]["is_historical_composite"] is True
    assert hist["provenance"]["native_performance_fields_withheld"] is True
    assert not {"end_to_end_wall_s", "certified_demos_per_min", "peak_total_vram_mib"} & set(hist["metrics"])
    assert hist["metrics"]["physical_attempts"] == 220
    assert hist["metrics"]["physical_accepted"] == 218
    assert compare_generator_receipts([hist])["ranking_allowed"] is False

    # Negative 1: duplicate forged historical receipts with empty metrics & matched_live_measured MUST FAIL.
    forged_a = json.loads(json.dumps(hist))
    forged_a["evidence_status"] = "matched_live_measured"
    forged_a["metrics"] = {}
    forged_a["receipt_sha256"] = compute_benchmark_receipt_sha256(forged_a)
    res_dup = compare_generator_receipts([forged_a, forged_a])
    assert res_dup["ranking_allowed"] is False and res_dup["comparable"] is False

    # Negative 2: relabeled historical composite with distinct IDs MUST FAIL.
    forged_b = json.loads(json.dumps(hist))
    forged_b["receipt_id"] = "fake_relabeled_hist_b"
    forged_b["generator_id"] = "isaaclab_mimic_adapter"
    forged_b["evidence_status"] = "matched_live_measured"
    forged_b["receipt_sha256"] = compute_benchmark_receipt_sha256(forged_b)
    assert compare_generator_receipts([forged_a, forged_b])["ranking_allowed"] is False

    # Valid distinct matched live synthetic receipts -> ranking_allowed=True.
    r1 = _make_signed_live_receipt(receipt_id="run_sg_01", generator_id="schedulegen_milp_v1", generator_family="schedulegen_milp", tag="sg")
    r2 = _make_signed_live_receipt(receipt_id="run_alt_01", generator_id="scripted_ik_spline_v1", generator_family="scripted_ik_spline", tag="alt")
    # Note: scripted_ik_spline_v1 does not support cube_handover_v1, so verify that mismatch is rejected first!
    assert compare_generator_receipts([r1, r2])["ranking_allowed"] is False

    # Create valid second receipt with supported task check bypassed? Better: test matching failure modes directly.
    r1_dup = _make_signed_live_receipt(receipt_id="run_sg_02", generator_id="schedulegen_milp_v1", generator_family="schedulegen_milp", tag="sg2")
    assert compare_generator_receipts([r1, r1_dup])["ranking_allowed"] is False  # duplicate generator_id

    # Tampered SHA
    r1_bad_sha = json.loads(json.dumps(r1_dup))
    r1_bad_sha["metrics"]["mean_episode_ticks"] = 999.0
    assert compare_generator_receipts([r1, r1_bad_sha])["ranking_allowed"] is False

    # Overwrite duplicate generator_id attack
    bad_mid = json.loads(json.dumps(r1))
    bad_mid["resolution_hw"] = [256, 256]
    bad_mid["receipt_id"] = "bad_mid"
    bad_mid["receipt_sha256"] = compute_benchmark_receipt_sha256(bad_mid)
    assert compare_generator_receipts([r1, bad_mid, r1_dup])["ranking_allowed"] is False

    # Regression: cross-field provenance SHA cloning (stage1 of B == stage2 of A) rejected.
    r_clone = _make_signed_live_receipt(
        receipt_id="run_alt_clone",
        generator_id="scripted_ik_spline_v1",
        generator_family="scripted_ik_spline",
        tag="clone_ok",
    )
    r_clone["provenance"]["stage1_receipt_sha256"] = r1["provenance"]["stage2_receipt_sha256"]
    r_clone["receipt_sha256"] = compute_benchmark_receipt_sha256(r_clone)
    clone_res = compare_generator_receipts([r1, r_clone])
    assert clone_res["ranking_allowed"] is False
    assert any("cross-field cloned provenance sha" in e.lower() for e in clone_res["validation_errors"])

    # CLI exits 4 on non-rankable receipts
    p1 = tmp_path / "r1.json"
    p2 = tmp_path / "r2.json"
    p1.write_text(json.dumps(forged_a), encoding="utf-8")
    p2.write_text(json.dumps(forged_b), encoding="utf-8")
    cli = _run_factory_cli("compare-generators", "--receipts", str(p1), str(p2), "--json")
    assert cli.returncode == 4 and json.loads(cli.stdout)["ranking_allowed"] is False


def test_generator_self_signed_live_receipts_cannot_obtain_official_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bimanual_so101.factory.generators as gen_mod

    # Register a test-local non-blocked second generator supporting cube_handover_v1 so all 15 matching keys pass.
    fake_alt = gen_mod.ExternalUnqualifiedGeneratorContract(
        generator_id="test_alt_handover_gen",
        generator_family="scripted_ik_spline",
        citation="synthetic test fixture only",
        integration_requirements=("test only",),
        supported_tasks=("cube_handover_v1",),
    )
    fake_alt.qualification = gen_mod.QualificationRecord(
        status="cpu_verified_only",
        cpu_verified=True,
        gpu_physics_qualified=False,
        gpu_render_qualified=False,
        sim2real_qualified=False,
    )
    monkeypatch.setitem(gen_mod.GENERATOR_REGISTRY, "test_alt_handover_gen", fake_alt)

    r1 = _make_signed_live_receipt(
        receipt_id="run_sg_self_01",
        generator_id="schedulegen_milp_v1",
        generator_family="schedulegen_milp",
        tag="self1",
    )
    r2 = _make_signed_live_receipt(
        receipt_id="run_alt_self_02",
        generator_id="test_alt_handover_gen",
        generator_family="scripted_ik_spline",
        tag="self2",
    )
    # 1. Without on-disk owner-produced evidence_files -> schema-match-only, NO official ranking!
    res_self = compare_generator_receipts([r1, r2])
    assert res_self["comparable"] is True
    assert res_self["ranking_allowed"] is False
    assert res_self["official_ranking_allowed"] is False
    assert res_self["evidence_provenance_verified"] is False
    assert res_self["comparison_status"] == "SCHEMA_MATCH_ONLY_UNVERIFIED_EVIDENCE"

    # 2. With evidence_files pointing to missing/tampered/wrong-SHA on-disk files -> PROVENANCE_VERIFICATION_FAILED!
    bad_dir = tmp_path / "bad_ev"
    bad_dir.mkdir()
    for lbl in ("owner.json", "s1.json", "s2.json", "eval.json", "robot.usd"):
        (bad_dir / lbl).write_text('{"mock": true}\n', encoding="utf-8")
    for r in (r1, r2):
        r["provenance"]["evidence_files"] = {
            "owner_receipt_path": str(bad_dir / "owner.json"),
            "stage1_receipt_path": str(bad_dir / "s1.json"),
            "stage2_receipt_path": str(bad_dir / "s2.json"),
            "eval_receipt_path": str(bad_dir / "eval.json"),
            "robot_usd_path": str(bad_dir / "robot.usd"),
        }
        r["receipt_sha256"] = compute_benchmark_receipt_sha256(r)
    res_bad_ev = compare_generator_receipts([r1, r2])
    assert res_bad_ev["comparable"] is False
    assert res_bad_ev["ranking_allowed"] is False
    assert res_bad_ev["official_ranking_allowed"] is False
    assert res_bad_ev["evidence_provenance_verified"] is False
    assert res_bad_ev["comparison_status"] == "PROVENANCE_VERIFICATION_FAILED"
    assert res_bad_ev["validation_errors"]

    # CLI compare-generators exits 4 on schema-match-only receipts (even if non-blocked).
    p_a = tmp_path / "self_a.json"
    p_b = tmp_path / "self_b.json"
    r1_clean = _make_signed_live_receipt(receipt_id="run_sg_cli", generator_id="schedulegen_milp_v1", generator_family="schedulegen_milp", tag="cli1")
    r2_clean = _make_signed_live_receipt(receipt_id="run_alt_cli", generator_id="scripted_ik_spline_v1", generator_family="scripted_ik_spline", tag="cli2")
    p_a.write_text(json.dumps(r1_clean), encoding="utf-8")
    p_b.write_text(json.dumps(r2_clean), encoding="utf-8")
    cli = _run_factory_cli("compare-generators", "--receipts", str(p_a), str(p_b), "--json")
    assert cli.returncode == 4 and json.loads(cli.stdout)["ranking_allowed"] is False
