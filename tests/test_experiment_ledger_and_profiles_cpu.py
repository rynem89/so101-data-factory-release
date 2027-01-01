"""CPU unit, integration, and negative-probe tests for experiment ledger, lower-cost profiles, and workflow profiler."""

from __future__ import annotations

import ast
import copy
import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bimanual_so101.core.paths import build_safe_subprocess_env
from bimanual_so101.data.lerobot_v3_exporter import StreamingMP4Writer
from bimanual_so101.factory import (
    ADAPTIVE_CEILING_RECEIPT_SCHEMA,
    EXPERIMENT_LEDGER_ENTRY_SCHEMA,
    append_ledger_entry,
    build_experiment_ledger_entry,
    build_gpu_followup_matrix,
    compare_adaptive_ceiling_receipts,
    compute_adaptive_ceiling_receipt_sha256,
    compute_experiment_budget_estimate,
    compute_ledger_entry_sha256,
    evaluate_factory_config,
    export_ledger_report,
    get_hardware_profile,
    ingest_adaptive_ceiling_receipt,
    ingest_verified_benchmark_results,
    load_and_validate_ledger,
    load_factory_config,
    load_hardware_profiles,
    run_adaptive_ceiling_sweep,
    run_cpu_workflow_profile,
    validate_adaptive_ceiling_receipt,
    validate_ledger_entry,
)
from bimanual_so101.factory.adaptive_ceiling import (
    AdaptiveCeilingPolicy,
    CeilingCandidateResult,
    WorkflowIdentity,
)


def _base_entry(**overrides) -> dict:
    kwargs = dict(
        experiment_id="exp_test_001",
        task_id="cube_stack_v1",
        workflow_stage="policy_training",
        policy_or_method="diffusion_test",
        hardware_profile_id="midrange_16g_candidate",
        execution_domain="cpu_measured",
        qualification_status="cpu_verified_only",
        outcome="cpu_contract_only",
        config_path_rel="configs/factory/examples/cube_handover_canonical.yaml",
        seeds=[995100, 995101],
        seed_purpose="synthetic_contract",
        dataset_episodes=2,
        eligible_anchors_or_windows=100,
        physical_batch_size=8,
        grad_accum_steps=2,
        optimizer_steps=50,
        measured_throughput={"metric_name": "verified_usable_samples_per_s", "value": 42.5},
        peak_rss_mib=256.0,
        wall_clock_s=18.8,
        notes=["unit test fixture"],
    )
    kwargs.update(overrides)
    return build_experiment_ledger_entry(**kwargs)


def _resign(entry: dict) -> dict:
    doc = copy.deepcopy(entry)
    doc["entry_sha256"] = compute_ledger_entry_sha256(doc)
    return doc


def _fake_ceiling_receipt(
    *,
    stage: str = "stage0_planning",
    domain: str = "cpu_measured",
    metric: str = "verified_usable_demos_per_min",
    gpu_info: dict | None = None,
    t0: float = 10.0,
    t1: float = 15.0,
) -> dict:
    hw = {
        "logical_cpus": 4,
        "cpu_count_available": 4,
        "total_ram_mib": 16384.0,
        "available_ram_mib": 12000.0,
        "ffmpeg_available": True,
        "ffprobe_available": True,
        "gpu_probe_attempted": False,
        "gpus": [gpu_info] if gpu_info is not None else [],
    }
    ident = WorkflowIdentity(
        workflow_stage=stage,
        task_id="cube_stack_v1",
        method_id="scripted_ik_spline_v1",
        generator_id="scripted_ik_spline_v1",
        render_profile="none",
        resolution_hw=(256, 256),
        fps=20,
        camera_keys=("overview", "left_wrist", "right_wrist"),
        seeds=(995100, 995101),
        output_count=2,
        physics_backend="none",
        environment_profile="cpu_test",
        effective_batch_size=None,
    )
    vals = [t0, t1]
    idx_box = {"i": 0}

    def _eval(cand: dict, _baseline):
        i = idx_box["i"]
        idx_box["i"] += 1
        return CeilingCandidateResult(
            candidate_label=cand["candidate_label"],
            knobs={k: v for k, v in cand.items() if k != "candidate_label"},
            primary_metric_name=metric,
            primary_throughput=vals[i],
            composite_wall_s=1.0 / (vals[i] / 60.0),
            stage_breakdown_s={"total": 1.0},
            peak_rss_mib=128.0,
            peak_vram_mib=1024.0 if domain == "gpu_measured" else None,
            correctness_ok=True,
            parity_ok=True,
            guard_ok=True,
            quality_ok=True,
            resource_ok=True,
            verified_usable_count=2,
            total_count=2,
        )

    rec = run_adaptive_ceiling_sweep(
        workflow_stage=stage,
        execution_domain=domain,
        identity=ident,
        policy=AdaptiveCeilingPolicy(min_rel_gain=0.05, plateau_patience=1),
        candidates=[
            {"candidate_label": "c1", "cpu_workers": 1},
            {"candidate_label": "c2", "cpu_workers": 2},
        ],
        eval_fn=_eval,
        primary_metric_name=metric,
        host_hardware=hw,
    )
    assert rec["schema_version"] == ADAPTIVE_CEILING_RECEIPT_SCHEMA
    return rec


def test_ledger_entry_math_and_negative_probes(tmp_path: Path) -> None:
    e = _base_entry()
    assert e["schema_version"] == EXPERIMENT_LEDGER_ENTRY_SCHEMA
    assert e["effective_batch_size"] == 16
    assert e["actual_sample_draws"] == 800
    assert abs(e["actual_epochs_equivalent"] - 8.0) < 1e-6
    assert validate_ledger_entry(e)["valid"] is True

    # 1. Tampered field without resigning
    tampered = copy.deepcopy(e)
    tampered["wall_clock_s"] = 1.0
    with pytest.raises(ValueError, match="entry_sha256 mismatch"):
        validate_ledger_entry(tampered)

    # 2. Recomputed SHA with bad batch math
    bad_bs = _resign({**e, "effective_batch_size": 32})
    with pytest.raises(ValueError, match="Batch math mismatch"):
        validate_ledger_entry(bad_bs)

    # 3. Recomputed SHA with bad draw math
    bad_draws = _resign({**e, "actual_sample_draws": 999})
    with pytest.raises(ValueError, match="Draw math mismatch"):
        validate_ledger_entry(bad_draws)

    # 4. Recomputed SHA with bad epoch equivalent
    bad_ep = _resign({**e, "actual_epochs_equivalent": 99.0})
    with pytest.raises(ValueError, match="Epoch equivalent mismatch"):
        validate_ledger_entry(bad_ep)

    # 5. Recomputed SHA with bad cost math (and cost without hours/rate) on a gpu_measured entry
    e_gpu = _base_entry(
        execution_domain="gpu_measured",
        qualification_status="unqualified",
        outcome="positive",
    )
    bad_cost = _resign({**e_gpu, "gpu_hours": 1.0, "hourly_rate_usd": 2.0, "estimated_cost_usd": 5.0})
    with pytest.raises(ValueError, match="Cost math mismatch"):
        validate_ledger_entry(bad_cost)
    orphan_cost = _resign({**e_gpu, "estimated_cost_usd": 1.25})
    with pytest.raises(ValueError, match="estimated_cost_usd must be None"):
        validate_ledger_entry(orphan_cost)

    # 6. CPU entry claiming GPU eval_metrics
    with pytest.raises(ValueError, match="may not claim GPU eval_metrics"):
        _base_entry(eval_metrics={"rw_retreat_passed": 40, "rw_retreat_total": 40, "strict1050_passed": 40})

    # 7. Missing negative_result_summary on negative / aborted outcomes
    for out_bad in ("negative", "aborted"):
        with pytest.raises(ValueError, match="negative_result_summary"):
            _base_entry(outcome=out_bad, qualification_status="negative_result", negative_result_summary=None)

    # 8. Invalid failure category
    with pytest.raises(ValueError, match="failure_modes"):
        _base_entry(failure_modes=[{"category": "made_up_failure", "count": 1, "detail": "x"}])

    # 9. Absolute / private path rejection in config_path_rel and checkpoint.path_rel
    for bad_rel in ("/etc/passwd", "/home/alice/x.yaml", "../escape.yaml", "C:\\Users\\a\\b.yaml"):
        with pytest.raises(ValueError, match="portable relative path"):
            _base_entry(config_path_rel=bad_rel)
    with pytest.raises(ValueError, match="portable relative path"):
        _base_entry(
            checkpoints=[
                {"checkpoint_id": "ck1", "step": 10, "sha256": "a" * 64, "path_rel": "/home/alice/ck.pt", "selected_for_eval": False}
            ]
        )

    # 10. Reserved eval/holdout seed contamination under fresh_generation
    with pytest.raises(ValueError, match="reserved/protected seeds"):
        _base_entry(seeds=[5000], seed_purpose="fresh_generation")
    with pytest.raises(ValueError, match="reserved/protected seeds"):
        _base_entry(seeds=[9000], seed_purpose="fresh_generation")
    # Also ensure count > 200 cannot bypass fresh_generation via seed_pool_audit_override (removed) or forged audit.
    with pytest.raises(TypeError):
        _base_entry(seeds=[5000, *range(990000, 990200)], seed_purpose="fresh_generation", seed_pool_audit_override={"ok": True, "conflicts": []})
    forged_large = _resign(
        {
            **e,
            "seed_purpose": "fresh_generation",
            "seed_summary": {"count": 201, "seed_list_sha256": "b" * 64, "seeds": [], "seed_range": [5000, 990199]},
            "seed_pool_audit": {"ok": False, "purpose": "fresh_generation", "conflicts": [], "checked_count": 201},
        }
    )
    with pytest.raises(ValueError, match="seed_pool_audit.ok=True"):
        validate_ledger_entry(forged_large)
    forged_bad_sha = _resign({**e, "seed_summary": {**e["seed_summary"], "seed_list_sha256": "0" * 64}})
    with pytest.raises(ValueError, match="seed_list_sha256 mismatch"):
        validate_ledger_entry(forged_bad_sha)
    # Domain/qualification contradiction & private path in notes / C:/Users/
    bad_dom = _resign({**e, "execution_domain": "cpu_measured", "qualification_status": "gpu_qualified"})
    with pytest.raises(ValueError, match="gpu_qualified"):
        validate_ledger_entry(bad_dom)
    bad_plan = _resign({**e, "execution_domain": "gpu_plan_only_unmeasured", "qualification_status": "unqualified", "outcome": "plan_only"})
    with pytest.raises(ValueError, match="may not carry measured throughput"):
        validate_ledger_entry(bad_plan)
    with pytest.raises(ValueError, match="private absolute paths"):
        _base_entry(notes=["C:/Users/alice/secret.yaml"])
    # Duplicate JSON keys refused by CLI parser
    p_dup_json = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "experiment_ledger.py"),
            "record",
            "--ledger",
            str(tmp_path / "dup.jsonl"),
            "--experiment-id",
            "dup_k",
            "--task",
            "cube_stack_v1",
            "--workflow-stage",
            "policy_evaluation",
            "--method",
            "m",
            "--profile",
            "canonical_n16_32g",
            "--execution-domain",
            "gpu_measured",
            "--qualification-status",
            "unqualified",
            "--outcome",
            "positive",
            "--eval-metrics-json",
            '{"rw_retreat_passed":1,"rw_retreat_passed":2,"rw_retreat_total":40}',
        ],
        capture_output=True,
        text=True,
        env=build_safe_subprocess_env({"PYTHONPATH": str(SRC_DIR), "CUDA_VISIBLE_DEVICES": ""}),
        check=False,
    )
    assert p_dup_json.returncode == 4
    assert "Duplicate JSON key" in (p_dup_json.stdout + p_dup_json.stderr)

    # 11. Duplicate experiment_id / entry_sha256 refused
    ledger_p = tmp_path / "ledger.jsonl"
    append_ledger_entry(ledger_p, e)
    with pytest.raises(ValueError, match="duplicate experiment_id"):
        append_ledger_entry(ledger_p, e)
    e_dup_id = _base_entry(experiment_id="exp_test_001", wall_clock_s=20.0)
    with pytest.raises(ValueError, match="duplicate experiment_id"):
        append_ledger_entry(ledger_p, e_dup_id)
    assert len(load_and_validate_ledger(ledger_p)) == 1


def test_ingest_verified_results_and_export_report_separation(tmp_path: Path) -> None:
    entries = ingest_verified_benchmark_results()
    assert len(entries) == 7
    for e in entries:
        if e["execution_domain"] == "gpu_measured":
            assert e["wall_clock_s"] is None and e["gpu_hours"] is None
            if e["experiment_id"] == "clean100_diffusion_028000_ema":
                assert e["peak_vram_mib"] == 15678.0
            else:
                assert e["peak_vram_mib"] is None
    by_id = {e["experiment_id"]: e for e in entries}
    assert by_id["clean100_diffusion_028000_ema"]["outcome"] == "positive"
    assert by_id["clean100_diffusion_028000_ema"]["eval_metrics"]["rw_retreat_passed"] == 28
    assert by_id["clean100_act_032000"]["outcome"] == "negative"
    assert by_id["clean100_act_032000"]["eval_metrics"]["rw_retreat_passed"] == 0
    assert by_id["clean100_act_032000"]["negative_result_summary"]
    act_adapt = by_id["clean100_act_adaptive_v2_d1792000_u018667"]
    assert act_adapt["outcome"] == "positive"
    assert act_adapt["eval_metrics"]["rw_retreat_passed"] == 20
    assert act_adapt["eval_metrics"]["strict1050_passed"] == 18
    assert act_adapt["eval_metrics"]["strict900_passed"] == 17
    assert act_adapt["actual_sample_draws"] == 1792000
    assert act_adapt["optimizer_steps"] == 18667
    assert act_adapt["effective_batch_size"] == 96
    assert by_id["clean100_diffusion_dagger_pending"]["execution_domain"] == "gpu_plan_only_unmeasured"
    assert by_id["clean100_diffusion_dagger_pending"]["outcome"] == "plan_only"
    assert any(fm["category"] == "batchnorm_drift" for fm in by_id["clean100_diffusion_dagger_pending"]["failure_modes"])

    cpu_entry = _base_entry(experiment_id="cpu_demo_01")
    all_entries = [*entries, cpu_entry]
    md_p = tmp_path / "report.md"
    csv_p = tmp_path / "report.csv"
    rep = export_ledger_report(all_entries, out_md=md_p, out_csv=csv_p, title="Test Report")
    assert rep["gpu_measured_count"] == 6
    assert rep["cpu_measured_count"] == 1
    assert rep["plan_only_count"] == 1

    md_text = md_p.read_text(encoding="utf-8")
    assert "## GPU-Measured Experiments (`gpu_measured`)" in md_text
    assert "## CPU-Measured Benchmarks & Contracts (`cpu_measured`)" in md_text
    assert "## Plan-Only / Pending (`gpu_plan_only_unmeasured`)" in md_text
    assert "Domain Separation Notice" in md_text
    assert "clean100_act_032000" in md_text
    assert "0/40" in md_text
    assert "clean100_act_adaptive_v2_d1792000_u018667" in md_text
    assert "20/40" in md_text

    # Exclusive write refuses overwrite
    with pytest.raises(FileExistsError):
        export_ledger_report(all_entries, out_md=md_p)

    # RFC-4180 CSV preserves domains separately
    rows = list(csv.DictReader(io.StringIO(csv_p.read_text(encoding="utf-8"))))
    assert len(rows) == 8
    assert {r["execution_domain"] for r in rows} == {"gpu_measured", "cpu_measured", "gpu_plan_only_unmeasured"}


def test_ingest_ceiling_receipt_and_speedup_and_static_gpu_compare(tmp_path: Path) -> None:
    rec_a = _fake_ceiling_receipt(
        stage="stage0_planning",
        domain="gpu_measured",
        gpu_info={"name": "RTX TEST 16G", "memory_total_mib": 16384.0, "memory_free_mib": 14000.0, "driver_version": "570.1"},
        t0=10.0,
        t1=15.0,
    )
    rec_b = _fake_ceiling_receipt(
        stage="stage0_planning",
        domain="gpu_measured",
        gpu_info={"name": "RTX TEST 16G", "memory_total_mib": 16384.0, "memory_free_mib": 9000.0, "driver_version": "570.1"},
        t0=12.0,
        t1=16.0,
    )
    assert rec_a["speedup_vs_baseline"] == pytest.approx(1.5)
    assert validate_adaptive_ceiling_receipt(rec_a)["valid"] is True

    # Volatile memory_free_mib drift MUST NOT break matched GPU comparison
    cmp_ok = compare_adaptive_ceiling_receipts([rec_a, rec_b])
    assert cmp_ok["comparable"] is True
    assert cmp_ok["ranking_allowed"] is True

    # Static memory_total_mib mismatch MUST break ranking
    rec_diff = _fake_ceiling_receipt(
        stage="stage0_planning",
        domain="gpu_measured",
        gpu_info={"name": "RTX TEST 24G", "memory_total_mib": 24576.0, "memory_free_mib": 14000.0, "driver_version": "570.1"},
    )
    cmp_bad = compare_adaptive_ceiling_receipts([rec_a, rec_diff])
    assert cmp_bad["comparable"] is False
    assert cmp_bad["ranking_allowed"] is False

    # Ingest valid receipt
    rp = tmp_path / "rec.json"
    rp.write_text(json.dumps(rec_a), encoding="utf-8")
    ing = ingest_adaptive_ceiling_receipt(rp, experiment_id="ceil_a", hardware_profile_id="midrange_16g_candidate")
    assert validate_ledger_entry(ing)["valid"] is True
    assert ing["ceiling_receipt_sha256"] == rec_a["receipt_sha256"]

    # Reject tampered receipt on ingest
    bad_rec = copy.deepcopy(rec_a)
    bad_rec["speedup_vs_baseline"] = 999.0
    bp = tmp_path / "bad_rec.json"
    bp.write_text(json.dumps(bad_rec), encoding="utf-8")
    with pytest.raises(ValueError):
        ingest_adaptive_ceiling_receipt(bp, experiment_id="ceil_bad")


def test_streaming_mp4_writer_premature_exit_with_queued_frames(tmp_path: Path) -> None:
    fake_proc = mock.MagicMock()
    fake_proc.poll.return_value = 0
    fake_proc.returncode = 0
    fake_proc.stdin = mock.MagicMock()
    fake_proc.stderr = io.BytesIO(b"")
    fake_proc.wait.return_value = 0
    fake_proc.terminate.return_value = None
    fake_proc.kill.return_value = None

    with mock.patch("subprocess.Popen", return_value=fake_proc):
        writer = StreamingMP4Writer(tmp_path / "out.mp4", 32, 32, fps=20, queue_depth=4)
    # Stop the real writer thread cleanly so the frame remains queued when close() runs.
    writer._stop_event.set()
    if writer._writer_thread is not None:
        writer._writer_thread.join(timeout=2.0)
    writer._writer_error = None
    writer._frame_queue.put_nowait(b"\x00" * (32 * 32 * 3))
    with pytest.raises(RuntimeError, match="exited prematurely with unencoded frames remaining"):
        writer.close()


def test_budget_estimate_never_fabricates_gpu_etas() -> None:
    cpu_rec = _fake_ceiling_receipt(stage="stage0_planning", domain="cpu_measured", t0=20.0, t1=20.0)
    est = compute_experiment_budget_estimate(
        receipts=[cpu_rec],
        target_demos=100,
        target_eval_episodes=40,
        hourly_rate_usd=0.75,
    )
    assert est["fabricated_gpu_estimates"] is False
    assert est["end_to_end_gpu_eta_available"] is False
    assert est["gpu_measured_subtotal_wall_s"] is None
    assert est["estimated_gpu_cost_usd"] is None
    assert len(est["unmeasured_gpu_stages"]) == 4
    assert all(u["estimated_wall_s"] is None and u["estimated_cost_usd"] is None for u in est["unmeasured_gpu_stages"])
    # 4 GPU stages where training has no target_train_draws -> end_to_end_gpu_eta_available MUST be False!
    g1 = _fake_ceiling_receipt(stage="stage1_physics_cert", domain="gpu_measured", t0=20.0, t1=20.0)
    g2 = _fake_ceiling_receipt(stage="stage2_render_encode_export", domain="gpu_measured", t0=20.0, t1=20.0)
    gt = _fake_ceiling_receipt(stage="policy_training", domain="gpu_measured", metric="verified_usable_samples_per_s", t0=50.0, t1=50.0)
    ge = _fake_ceiling_receipt(stage="policy_evaluation", domain="gpu_measured", metric="verified_usable_episodes_per_min", t0=10.0, t1=10.0)
    est_incomplete = compute_experiment_budget_estimate(receipts=[g1, g2, gt, ge], target_demos=100, target_train_draws=None, target_eval_episodes=40)
    assert est_incomplete["end_to_end_gpu_eta_available"] is False
    # Supply target_train_draws -> now complete!
    est_full = compute_experiment_budget_estimate(receipts=[g1, g2, gt, ge], target_demos=100, target_train_draws=500, target_eval_episodes=40, hourly_rate_usd=1.0)
    assert est_full["end_to_end_gpu_eta_available"] is True
    # Overlapping CPU composite excluded from subtotal (no triple-counting)
    c0 = _fake_ceiling_receipt(stage="stage0_planning", domain="cpu_measured", t0=60.0, t1=60.0)
    c2 = _fake_ceiling_receipt(stage="stage2_render_encode_export", domain="cpu_measured", t0=60.0, t1=60.0)
    cc = _fake_ceiling_receipt(stage="factory_composite_cpu", domain="cpu_measured", t0=30.0, t1=30.0)
    est_cpu = compute_experiment_budget_estimate(receipts=[c0, c2, cc], target_demos=100)
    assert est_cpu["cpu_measured_subtotal_wall_s"] == pytest.approx(200.0)
    assert est_cpu["cpu_composite_wall_s"] == pytest.approx(200.0)
    assert any("double-counting" in w for w in est_cpu["warnings"])
    # Duplicate receipt refused
    with pytest.raises(ValueError, match="Duplicate"):
        compute_experiment_budget_estimate(receipts=[c0, c0])
    # Malformed host_hardware.gpus entry refused (even when properly re-signed)
    bad_gpu_rec = copy.deepcopy(g1)
    bad_gpu_rec["host_hardware"]["gpus"] = ["not-a-dict"]
    bad_gpu_rec["receipt_sha256"] = compute_adaptive_ceiling_receipt_sha256(bad_gpu_rec)
    with pytest.raises(ValueError, match="must be a mapping"):
        compare_adaptive_ceiling_receipts([g1, bad_gpu_rec])


def test_streaming_mp4_writer_sentinel_only_and_error_precedence(tmp_path: Path) -> None:
    fake_proc = mock.MagicMock()
    fake_proc.poll.return_value = 0
    fake_proc.returncode = 0
    fake_proc.stdin = mock.MagicMock()
    fake_proc.stderr = io.BytesIO(b"")
    fake_proc.wait.return_value = 0
    fake_proc.terminate.return_value = None
    fake_proc.kill.return_value = None

    with mock.patch("subprocess.Popen", return_value=fake_proc):
        writer = StreamingMP4Writer(tmp_path / "sent.mp4", 32, 32, fps=20, queue_depth=4)
    writer._stop_event.set()
    if writer._writer_thread is not None:
        writer._writer_thread.join(timeout=2.0)
    # Writer error takes precedence over leftover frame in queue!
    writer._writer_error = BrokenPipeError("pipe broke")
    writer._frame_queue.put_nowait(b"\x00" * (32 * 32 * 3))
    with pytest.raises(RuntimeError, match="pipe broke"):
        writer.close()

    with mock.patch("subprocess.Popen", return_value=fake_proc):
        writer2 = StreamingMP4Writer(tmp_path / "sent2.mp4", 32, 32, fps=20, queue_depth=4)
    writer2._stop_event.set()
    if writer2._writer_thread is not None:
        writer2._writer_thread.join(timeout=2.0)
    writer2._writer_error = None
    writer2._frame_queue.put_nowait(None)  # lone sentinel is NOT an unencoded frame
    with pytest.raises(RuntimeError, match="Encoder produced empty output"):
        writer2.close()


@pytest.mark.sim_deps
def test_lower_cost_profiles_and_example_yaml_configs() -> None:
    profs = load_hardware_profiles()
    qualified = [pid for pid, p in profs.items() if p.qualification.status == "gpu_qualified"]
    assert qualified == ["canonical_n16_32g"]

    expected = {
        "midrange_16g_candidate": (13824, (480, 480)),
        "cloud_l4_24g_candidate": (20480, (480, 480)),
        "budget_8g_256_candidate": (6912, (256, 256)),
    }
    for pid, (cap_mib, res_hw) in expected.items():
        p = get_hardware_profile(pid)
        assert p.qualification.status == "unqualified"
        assert p.qualification.gpu_physics_qualified is False
        assert p.qualification.gpu_render_qualified is False
        assert p.max_total_vram_mib == cap_mib
        assert tuple(p.default_resolution_hw) == res_hw

        mat = build_gpu_followup_matrix(profile_id=pid)
        assert mat["execution_domain"] == "gpu_plan_only_unmeasured"
        assert mat["live_authorized"] is False
        assert mat["target_profile"]["profile_id"] == pid
        assert mat["recommended_cap_vram_mib"] == float(cap_mib)
        assert mat["default_resolution_hw"] == list(res_hw)

    for rel in (
        "configs/factory/examples/cooperative_stack_bimanual_n1_hold.yaml",
        "configs/factory/examples/multicolor_cube_sort_n1_hold.yaml",
    ):
        cfg = load_factory_config(REPO_ROOT / rel)
        rep = evaluate_factory_config(cfg, allow_unqualified_override=True, check_native_scene=False)
        assert rep["ok"] is True
        assert rep["gate"]["live_gpu_qualified"] is False
        assert rep["gate"]["live_authorized"] is False

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "so101_factory.py"),
                "validate-config",
                "--config",
                str(REPO_ROOT / rel),
                "--check-native-scene",
                "--json",
            ],
            capture_output=True,
            text=True,
            env=build_safe_subprocess_env(
                {
                    "PYTHONPATH": str(SRC_DIR),
                    "CUDA_VISIBLE_DEVICES": "",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "2",
                    "OPENBLAS_NUM_THREADS": "1",
                }
            ),
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        doc = json.loads(proc.stdout)
        assert doc["ok"] is True
        assert doc["native_scene_check"]["ok"] is True


@pytest.mark.sim_deps
def test_workflow_profile_and_cli_forwarding_and_no_top_level_heavy_imports(tmp_path: Path) -> None:
    out_dir = tmp_path / "prof"
    summary = run_cpu_workflow_profile(
        out_dir=out_dir,
        task_id="cube_stack_v1",
        target_profile="midrange_16g_candidate",
        stage0_seeds=(995100, 995101),
        stage0_workers=(1, 2),
        composite_seeds=(995400, 995401),
        resolution_hw=(256, 256),
        frames_per_episode=16,
    )
    assert summary["gpu_touched"] is False
    assert summary["recommended_cpu_config"]["config_valid"] is True
    assert summary["budget_estimate"]["end_to_end_gpu_eta_available"] is False
    assert (out_dir / "workflow_profile_summary.json").is_file()
    assert (out_dir / "recommended_cpu_config.yaml").is_file()
    assert (out_dir / "gpu_followup_matrix.json").is_file()
    assert (out_dir / "budget_estimate.json").is_file()

    # Refuses overwrite
    with pytest.raises(FileExistsError):
        run_cpu_workflow_profile(out_dir=out_dir)

    env = build_safe_subprocess_env(
        {
            "PYTHONPATH": str(SRC_DIR),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    ledger_p = tmp_path / "cli_ledger.jsonl"
    p_init = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "so101_factory.py"), "ledger", "init-from-results", "--ledger", str(ledger_p), "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_init.returncode == 0, p_init.stderr + p_init.stdout
    assert json.loads(p_init.stdout)["ingested_count"] == 7

    p_val = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "so101_factory.py"), "ledger", "validate", "--ledger", str(ledger_p), "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_val.returncode == 0, p_val.stderr + p_val.stdout
    assert json.loads(p_val.stdout)["valid"] is True

    p_bud = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "autotune_ceilings.py"),
            "budget",
            "--receipts",
            str(out_dir / "receipts" / "stage0_planning.json"),
            str(out_dir / "receipts" / "stage2_encode_export.json"),
            "--target-demos",
            "100",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_bud.returncode == 0, p_bud.stderr + p_bud.stdout
    bud_doc = json.loads(p_bud.stdout)
    assert bud_doc["end_to_end_gpu_eta_available"] is False
    assert bud_doc["fabricated_gpu_estimates"] is False

    p_gm = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "autotune_ceilings.py"),
            "gpu-matrix",
            "--profile",
            "budget_8g_256_candidate",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_gm.returncode == 0, p_gm.stderr + p_gm.stdout
    gm_doc = json.loads(p_gm.stdout)
    assert gm_doc["target_profile"]["profile_id"] == "budget_8g_256_candidate"
    assert gm_doc["recommended_cap_vram_mib"] == 6912.0

    # Zero top-level heavy imports in new/updated modules and scripts
    forbidden = {"torch", "isaaclab", "warp", "cuda", "pynvml"}
    for rel in (
        "src/bimanual_so101/factory/experiment_ledger.py",
        "src/bimanual_so101/factory/adaptive_ceiling.py",
        "scripts/experiment_ledger.py",
        "scripts/autotune_ceilings.py",
        "scripts/so101_factory.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{rel}: top-level import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{rel}: top-level from {node.module}"
