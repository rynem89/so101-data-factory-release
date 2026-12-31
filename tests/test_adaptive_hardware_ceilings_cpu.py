"""CPU-only tests for adaptive hardware ceilings, async MP4 writer, and CLI contracts."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

from bimanual_so101.data.lerobot_v3_exporter import StreamingMP4Writer, verify_mp4_container
from bimanual_so101.factory import (
    ADAPTIVE_CEILING_RECEIPT_SCHEMA,
    STOP_REASON_BASELINE_FAILED,
    STOP_REASON_CANDIDATE_LADDER_EXHAUSTED,
    STOP_REASON_CORRECTNESS_OR_PARITY_FAILURE,
    STOP_REASON_GUARD_FAILURE,
    STOP_REASON_QUALITY_FAILURE,
    STOP_REASON_RESOURCE_LIMIT,
    STOP_REASON_THROUGHPUT_PLATEAU,
    AdaptiveCeilingPolicy,
    CeilingCandidateResult,
    WorkflowIdentity,
    benchmark_eval_ceiling_cpu,
    benchmark_factory_composite_cpu,
    benchmark_stage0_planning_cpu,
    benchmark_stage2_encode_export_cpu,
    benchmark_training_ceiling_cpu,
    build_gpu_followup_matrix,
    compare_adaptive_ceiling_receipts,
    compute_adaptive_ceiling_receipt_sha256,
    discover_host_hardware,
    run_adaptive_ceiling_sweep,
    validate_adaptive_ceiling_receipt,
)


def _base_identity(stage: str = "stage2_render_encode_export", **overrides: Any) -> WorkflowIdentity:
    kw: dict[str, Any] = {
        "workflow_stage": stage,
        "task_id": "cube_handover_v1",
        "method_id": "test_method",
        "generator_id": "test_gen",
        "render_profile": "cpu_ffmpeg_only_256x256",
        "resolution_hw": (256, 256),
        "fps": 20,
        "camera_keys": ("overview", "left_wrist", "right_wrist"),
        "seeds": (995500, 995501),
        "output_count": 2,
        "physics_backend": "none",
        "environment_profile": "cpu_test",
    }
    kw.update(overrides)
    return WorkflowIdentity(**kw)


def _cand_result(
    label: str,
    throughput: float,
    *,
    metric_name: str = "verified_usable_demos_per_min",
    wall_s: float = 1.0,
    rss_mib: float = 100.0,
    vram_mib: float | None = None,
    correctness_ok: bool = True,
    parity_ok: bool = True,
    guard_ok: bool = True,
    quality_ok: bool = True,
    resource_ok: bool = True,
    failure_reason: str | None = None,
) -> CeilingCandidateResult:
    return CeilingCandidateResult(
        candidate_label=label,
        knobs={"label": label},
        primary_metric_name=metric_name,
        primary_throughput=throughput,
        composite_wall_s=wall_s,
        stage_breakdown_s={"total": wall_s},
        peak_rss_mib=rss_mib,
        peak_vram_mib=vram_mib,
        correctness_ok=correctness_ok,
        parity_ok=parity_ok,
        guard_ok=guard_ok,
        quality_ok=quality_ok,
        resource_ok=resource_ok,
        verified_usable_count=2 if all((correctness_ok, parity_ok, guard_ok, quality_ok, resource_ok)) else 0,
        total_count=2,
        failure_reason=failure_reason,
    )


def _run_cli(args: list[str], *, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [PY, *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_no_top_level_heavy_imports() -> None:
    forbidden = {"torch", "isaaclab", "warp", "cuda"}
    for rel in (
        "src/bimanual_so101/factory/adaptive_ceiling.py",
        "scripts/autotune_ceilings.py",
        "scripts/so101_factory.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = {a.name.split(".")[0] for a in node.names}
                assert not (names & forbidden), f"{rel} has forbidden top-level import: {names & forbidden}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{rel} has forbidden top-level import from: {node.module}"


def test_discover_host_hardware_no_gpu_probe_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run

    def _guard_nvidia_smi(cmd: Any, *a: Any, **kw: Any) -> Any:
        tokens = cmd if isinstance(cmd, (list, tuple)) else [cmd]
        if any("nvidia-smi" in str(t) for t in tokens):
            raise AssertionError("nvidia-smi must not be invoked when allow_gpu_probe=False or CUDA_VISIBLE_DEVICES=''")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", _guard_nvidia_smi)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    hw = discover_host_hardware(allow_gpu_probe=False)
    assert hw["gpu_probe_attempted"] is False
    assert hw["gpus"] == []
    assert hw["logical_cpus"] >= 1

    # Also must NOT probe when allow_gpu_probe=True if CUDA_VISIBLE_DEVICES="".
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    hw2 = discover_host_hardware(allow_gpu_probe=True)
    assert hw2["gpu_probe_attempted"] is False
    assert hw2["gpus"] == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_streaming_mp4_writer_async_queue_parity_and_errors(tmp_path: Path) -> None:
    h, w, n = 64, 64, 12
    yy, xx = np.mgrid[0:h, 0:w].astype(np.uint16)
    frames = [
        np.stack(
            [
                ((xx * 3 + t * 11) % 200 + 30).astype(np.uint8),
                ((yy * 3 + t * 7) % 190 + 35).astype(np.uint8),
                (((xx + yy) * 2 + t * 5) % 180 + 40).astype(np.uint8),
            ],
            axis=-1,
        )
        for t in range(n)
    ]
    sync_p = tmp_path / "sync.mp4"
    async_p = tmp_path / "async.mp4"
    with StreamingMP4Writer(sync_p, w, h, fps=20, backend="ffmpeg", allow_stub=False, threads=1, queue_depth=0) as ws:
        for fr in frames:
            ws.write_frame(fr)
    with StreamingMP4Writer(async_p, w, h, fps=20, backend="ffmpeg", allow_stub=False, threads=1, queue_depth=4) as wa:
        for fr in frames:
            wa.write_frame(fr)

    v_sync = verify_mp4_container(sync_p, expected_frames=n, expected_width=w, expected_height=h, expected_fps=20)
    v_async = verify_mp4_container(async_p, expected_frames=n, expected_width=w, expected_height=h, expected_fps=20)
    assert v_sync["sample_count"] == n
    assert v_async["sample_count"] == n
    assert sync_p.stat().st_size == async_p.stat().st_size

    # Negative: bad queue_depth / threads rejected.
    with pytest.raises(ValueError, match="queue_depth"):
        StreamingMP4Writer(tmp_path / "bad.mp4", w, h, queue_depth=-1)
    with pytest.raises(ValueError, match="queue_depth"):
        StreamingMP4Writer(tmp_path / "bad.mp4", w, h, queue_depth=65)
    with pytest.raises(ValueError, match="queue_depth"):
        StreamingMP4Writer(tmp_path / "bad.mp4", w, h, queue_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threads"):
        StreamingMP4Writer(tmp_path / "bad.mp4", w, h, threads=0)

    # Error propagation when feeder thread hits a broken stdin pipe.
    err_p = tmp_path / "broken.mp4"
    wr = StreamingMP4Writer(err_p, w, h, fps=20, backend="ffmpeg", allow_stub=False, threads=1, queue_depth=2)
    try:
        assert wr._proc is not None and wr._proc.stdin is not None
        wr._proc.stdin.close()
        with pytest.raises(RuntimeError, match="Async MP4 writer thread failed"):
            for _ in range(10):
                wr.write_frame(frames[0])
            wr.close()
    finally:
        wr._safe_abort_proc_and_threads()


def test_streaming_mp4_writer_stalled_close_and_exit_no_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 regression: stalled encoder must time out in close() and reap cleanly in __exit__()."""
    h, w = 64, 64
    fr = np.full((h, w, 3), 120, dtype=np.uint8)
    real_popen = subprocess.Popen

    def _sleep_popen(*_a: Any, **_kw: Any) -> subprocess.Popen[bytes]:
        return real_popen(
            [PY, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    monkeypatch.setattr(subprocess, "Popen", _sleep_popen)

    # 1. close() with stalled encoder times out cleanly without deadlock and reaps _proc.
    wr = StreamingMP4Writer(tmp_path / "stall_close.mp4", w, h, fps=20, backend="ffmpeg", queue_depth=1)
    wr._io_timeout_s = 0.25
    try:
        wr.write_frame(fr)
        with pytest.raises((RuntimeError, subprocess.TimeoutExpired)):
            wr.close()
        assert wr._proc is not None and wr._proc.poll() is not None
    finally:
        wr._safe_abort_proc_and_threads()

    # 1b. write_frame() timeout on full queue + stalled encoder aborts and reaps _proc cleanly.
    wr_wf = StreamingMP4Writer(tmp_path / "stall_write.mp4", w, h, fps=20, backend="ffmpeg", queue_depth=1)
    wr_wf._io_timeout_s = 0.25
    try:
        with pytest.raises(RuntimeError, match="(timed out|Timed out|exited prematurely)"):
            for _ in range(120):
                wr_wf.write_frame(fr)
        assert wr_wf._proc is not None and wr_wf._proc.poll() is not None
    finally:
        wr_wf._safe_abort_proc_and_threads()

    # 2. __exit__() unwind terminates stalled encoder immediately and reaps it.
    with pytest.raises(ValueError, match="boom"):
        with StreamingMP4Writer(tmp_path / "stall_exit.mp4", w, h, fps=20, backend="ffmpeg", queue_depth=1) as wr2:
            wr2._io_timeout_s = 0.25
            proc_ref = wr2._proc
            raise ValueError("boom")
    assert proc_ref is not None and proc_ref.poll() is not None

    # 3. BrokenPipeError on stdin.close() during __exit__() must NOT skip terminate()/wait().
    with pytest.raises(ValueError, match="boom2"):
        with StreamingMP4Writer(tmp_path / "broken_exit.mp4", w, h, fps=20, backend="ffmpeg", queue_depth=0) as wr3:
            proc_ref3 = wr3._proc
            assert proc_ref3 is not None and proc_ref3.stdin is not None
            proc_ref3.stdin.close()
            raise ValueError("boom2")
    assert proc_ref3 is not None and proc_ref3.poll() is not None


def test_policy_forbids_guard_weakening() -> None:
    with pytest.raises(ValueError, match="Guard weakening"):
        AdaptiveCeilingPolicy(allow_guard_weakening=True)
    with pytest.raises(ValueError, match="require_zero_outcome_flips"):
        AdaptiveCeilingPolicy(require_zero_outcome_flips=False)
    with pytest.raises(ValueError, match="verified_usable"):
        CeilingCandidateResult(
            candidate_label="forged",
            knobs={},
            primary_metric_name="verified_usable_demos_per_min",
            primary_throughput=10.0,
            composite_wall_s=1.0,
            stage_breakdown_s={},
            peak_rss_mib=10.0,
            peak_vram_mib=None,
            correctness_ok=False,
            parity_ok=True,
            guard_ok=True,
            quality_ok=True,
            resource_ok=True,
            verified_usable_count=0,
            total_count=1,
            verified_usable=True,
        )
    with pytest.raises(ValueError, match="verified_usable"):
        CeilingCandidateResult(
            candidate_label="partial_count",
            knobs={},
            primary_metric_name="verified_usable_demos_per_min",
            primary_throughput=10.0,
            composite_wall_s=1.0,
            stage_breakdown_s={},
            peak_rss_mib=10.0,
            peak_vram_mib=None,
            correctness_ok=True,
            parity_ok=True,
            guard_ok=True,
            quality_ok=True,
            resource_ok=True,
            verified_usable_count=0,
            total_count=1,
            verified_usable=True,
        )


def test_all_seven_stop_reasons() -> None:
    ident = _base_identity()
    pol = AdaptiveCeilingPolicy(min_rel_gain=0.10, plateau_patience=1, max_rss_mib=500.0)

    def _sweep(items: list[CeilingCandidateResult], policy: AdaptiveCeilingPolicy = pol) -> dict[str, Any]:
        it = iter(items)
        return run_adaptive_ceiling_sweep(
            workflow_stage=ident.workflow_stage,
            execution_domain="cpu_measured",
            identity=ident,
            policy=policy,
            candidates=[{"label": c.candidate_label} for c in items],
            eval_fn=lambda _c, _b: next(it),
        )

    r_plat = _sweep([_cand_result("c0", 10.0), _cand_result("c1", 10.2), _cand_result("c2", 20.0)])
    assert r_plat["stop_reason"] == STOP_REASON_THROUGHPUT_PLATEAU
    assert r_plat["selected_candidate"] == "c0"
    assert r_plat["candidates_evaluated"] == 2

    r_res = _sweep([_cand_result("c0", 10.0, rss_mib=100.0), _cand_result("c1", 20.0, rss_mib=600.0)])
    assert r_res["stop_reason"] == STOP_REASON_RESOURCE_LIMIT
    assert r_res["selected_candidate"] == "c0"

    r_par = _sweep([_cand_result("c0", 10.0), _cand_result("c1", 20.0, parity_ok=False)])
    assert r_par["stop_reason"] == STOP_REASON_CORRECTNESS_OR_PARITY_FAILURE
    assert r_par["selected_candidate"] == "c0"

    r_grd = _sweep([_cand_result("c0", 10.0), _cand_result("c1", 20.0, guard_ok=False)])
    assert r_grd["stop_reason"] == STOP_REASON_GUARD_FAILURE
    assert r_grd["selected_candidate"] == "c0"

    r_ql = _sweep([_cand_result("c0", 10.0), _cand_result("c1", 20.0, quality_ok=False)])
    assert r_ql["stop_reason"] == STOP_REASON_QUALITY_FAILURE
    assert r_ql["selected_candidate"] == "c0"

    r_exh = _sweep([_cand_result("c0", 10.0), _cand_result("c1", 15.0)])
    assert r_exh["stop_reason"] == STOP_REASON_CANDIDATE_LADDER_EXHAUSTED
    assert r_exh["selected_candidate"] == "c1"

    r_base = _sweep([_cand_result("c0", 10.0, correctness_ok=False)])
    assert r_base["stop_reason"] == STOP_REASON_BASELINE_FAILED
    assert r_base["status"] == "fail"
    assert r_base["selected_candidate"] is None

    for rec in (r_plat, r_res, r_par, r_grd, r_ql, r_exh, r_base):
        assert validate_adaptive_ceiling_receipt(rec)["valid"] is True


def test_validate_and_compare_receipt_negatives() -> None:
    ident_a = _base_identity(resolution_hw=(256, 256), render_profile="cpu_256")
    ident_b = _base_identity(resolution_hw=(480, 480), render_profile="cpu_480")

    rec_a = run_adaptive_ceiling_sweep(
        workflow_stage=ident_a.workflow_stage,
        execution_domain="cpu_measured",
        identity=ident_a,
        policy=AdaptiveCeilingPolicy(),
        candidates=[{"i": 0}],
        eval_fn=lambda _c, _b: _cand_result("a0", 12.0),
    )
    rec_a2 = run_adaptive_ceiling_sweep(
        workflow_stage=ident_a.workflow_stage,
        execution_domain="cpu_measured",
        identity=ident_a,
        policy=AdaptiveCeilingPolicy(),
        candidates=[{"i": 0}],
        eval_fn=lambda _c, _b: _cand_result("a2", 18.0),
    )
    rec_b = run_adaptive_ceiling_sweep(
        workflow_stage=ident_b.workflow_stage,
        execution_domain="cpu_measured",
        identity=ident_b,
        policy=AdaptiveCeilingPolicy(),
        candidates=[{"i": 0}],
        eval_fn=lambda _c, _b: _cand_result("b0", 99.0),
    )

    # Positive: matched pair ranks properly.
    cmp_ok = compare_adaptive_ceiling_receipts([rec_a, rec_a2])
    assert cmp_ok["comparable"] is True
    assert cmp_ok["ranking_allowed"] is True
    assert cmp_ok["ranking"][0]["selected_candidate"] == "a2"

    # Negative: unmatched resolution -> separate labels, no ranking.
    cmp_un = compare_adaptive_ceiling_receipts([rec_a, rec_b])
    assert cmp_un["comparable"] is False
    assert cmp_un["ranking_allowed"] is False
    assert cmp_un["status"] == "UNMATCHED_SEPARATE_LABELS"
    assert len(cmp_un["separate_labels"]) == 2

    # Negative: duplicate receipt rejected.
    with pytest.raises(ValueError, match="Duplicate receipt"):
        compare_adaptive_ceiling_receipts([rec_a, rec_a])

    # Negative: tampered hash rejected.
    bad = json.loads(json.dumps(rec_a))
    bad["selected_primary_throughput"] = 999.0
    with pytest.raises(ValueError, match="receipt_sha256 mismatch"):
        validate_adaptive_ceiling_receipt(bad)

    # Negative: recomputed hash with allow_guard_weakening=True rejected.
    bad2 = json.loads(json.dumps(rec_a))
    bad2["policy"]["allow_guard_weakening"] = True
    bad2["receipt_sha256"] = compute_adaptive_ceiling_receipt_sha256(bad2)
    with pytest.raises(ValueError, match="allow_guard_weakening"):
        validate_adaptive_ceiling_receipt(bad2)

    # Negative: gpu_plan_only_unmeasured cannot claim status='pass'.
    bad3 = json.loads(json.dumps(rec_a))
    bad3["execution_domain"] = "gpu_plan_only_unmeasured"
    bad3["receipt_sha256"] = compute_adaptive_ceiling_receipt_sha256(bad3)
    with pytest.raises(ValueError, match="gpu_plan_only_unmeasured"):
        validate_adaptive_ceiling_receipt(bad3)

    # Negative: forged verified_usable=True with guard_ok=False rejected even with recomputed hash.
    bad4 = json.loads(json.dumps(rec_a))
    bad4["candidates"][0]["guard_ok"] = False
    bad4["receipt_sha256"] = compute_adaptive_ceiling_receipt_sha256(bad4)
    with pytest.raises(ValueError, match="verified_usable"):
        validate_adaptive_ceiling_receipt(bad4)

    # Negative: gpu_touched conflicts with execution_domain even with recomputed hash.
    bad5 = json.loads(json.dumps(rec_a))
    bad5["gpu_touched"] = True
    bad5["receipt_sha256"] = compute_adaptive_ceiling_receipt_sha256(bad5)
    with pytest.raises(ValueError, match="gpu_touched"):
        validate_adaptive_ceiling_receipt(bad5)

    # P0 #2 regressions: all forged/inconsistent receipts MUST fail even with recomputed SHA-256.
    def _resign(mutator: Any) -> dict[str, Any]:
        copy = json.loads(json.dumps(rec_a))
        mutator(copy)
        copy["receipt_sha256"] = compute_adaptive_ceiling_receipt_sha256(copy)
        return copy

    with pytest.raises(ValueError, match="min_rel_gain"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d["policy"].__setitem__("min_rel_gain", -1.0)))
    with pytest.raises(ValueError, match="require_zero_outcome_flips"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d["policy"].__setitem__("require_zero_outcome_flips", False)))
    with pytest.raises(ValueError, match="resource caps"):
        validate_adaptive_ceiling_receipt(
            _resign(lambda d: (d["policy"].__setitem__("max_rss_mib", 50.0), d["candidates"][0].__setitem__("peak_rss_mib", 99999.0), d.__setitem__("selected_peak_rss_mib", 99999.0)))
        )
    with pytest.raises(ValueError, match="missing peak_vram_mib"):
        validate_adaptive_ceiling_receipt(
            _resign(lambda d: (d.__setitem__("execution_domain", "gpu_measured"), d.__setitem__("gpu_touched", True), d["policy"].__setitem__("max_vram_mib", 28672.0)))
        )
    with pytest.raises(ValueError, match="fps"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d["identity"].__setitem__("fps", True)))
    with pytest.raises(ValueError, match="resolution_hw"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d["identity"].__setitem__("resolution_hw", [256, 256, 999])))
    with pytest.raises(ValueError, match="identity keys"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d["identity"].__setitem__("extra_key", "spoof")))
    with pytest.raises(ValueError, match="verified_usable"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d["candidates"][0].__setitem__("verified_usable_count", 0)))
    with pytest.raises(ValueError, match="selected_knobs"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d.__setitem__("selected_knobs", {"label": "spoof"})))
    with pytest.raises(ValueError, match="selected_peak_rss_mib"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d.__setitem__("selected_peak_rss_mib", 0.0)))
    with pytest.raises(ValueError, match="selected_peak_vram_mib"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d.__setitem__("selected_peak_vram_mib", 0.0)))
    with pytest.raises(ValueError, match="candidates_evaluated"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d.__setitem__("candidates_evaluated", 999)))
    with pytest.raises(ValueError, match="primary_metric_name"):
        validate_adaptive_ceiling_receipt(_resign(lambda d: d.__setitem__("primary_metric_name", "")))
    with pytest.raises(ValueError, match="baseline candidate"):
        validate_adaptive_ceiling_receipt(
            _resign(lambda d: (d["candidates"][0].__setitem__("guard_ok", False), d["candidates"][0].__setitem__("verified_usable", False)))
        )
    with pytest.raises(ValueError, match="selected_primary_throughput=None"):
        validate_adaptive_ceiling_receipt(
            _resign(
                lambda d: (
                    d.__setitem__("status", "fail"),
                    d.__setitem__("stop_reason", STOP_REASON_BASELINE_FAILED),
                    d["candidates"][0].__setitem__("guard_ok", False),
                    d["candidates"][0].__setitem__("verified_usable", False),
                    d.__setitem__("selected_candidate", None),
                    d.__setitem__("selected_knobs", None),
                    d.__setitem__("selected_composite_wall_s", None),
                    d.__setitem__("selected_peak_rss_mib", None),
                    d.__setitem__("selected_peak_vram_mib", None),
                    d.__setitem__("selected_primary_throughput", 9999.0),
                )
            )
        )

    # P0 #3 regressions: compare must reject mismatched policy, unmeasured_stages, and host_hardware.
    rec_pol = run_adaptive_ceiling_sweep(
        workflow_stage=ident_a.workflow_stage,
        execution_domain="cpu_measured",
        identity=ident_a,
        policy=AdaptiveCeilingPolicy(min_luma=0.0),
        candidates=[{"i": 0}],
        eval_fn=lambda _c, _b: _cand_result("p0", 20.0),
    )
    assert compare_adaptive_ceiling_receipts([rec_a, rec_pol])["ranking_allowed"] is False

    rec_unm = run_adaptive_ceiling_sweep(
        workflow_stage=ident_a.workflow_stage,
        execution_domain="cpu_measured",
        identity=ident_a,
        policy=AdaptiveCeilingPolicy(),
        candidates=[{"i": 0}],
        eval_fn=lambda _c, _b: _cand_result("u0", 20.0),
        unmeasured_stages={"stage2_gpu_rendering": "gpu_pending_unmeasured"},
    )
    assert compare_adaptive_ceiling_receipts([rec_a, rec_unm])["ranking_allowed"] is False

    hw_other = dict(rec_a["host_hardware"])
    hw_other["logical_cpus"] = int(hw_other["logical_cpus"]) + 16
    rec_hw = run_adaptive_ceiling_sweep(
        workflow_stage=ident_a.workflow_stage,
        execution_domain="cpu_measured",
        identity=ident_a,
        policy=AdaptiveCeilingPolicy(),
        candidates=[{"i": 0}],
        eval_fn=lambda _c, _b: _cand_result("h0", 20.0),
        host_hardware=hw_other,
    )
    assert compare_adaptive_ceiling_receipts([rec_a, rec_hw])["ranking_allowed"] is False


def test_stage0_planning_ceiling_cpu_and_reserved_seed_rejection() -> None:
    rec = benchmark_stage0_planning_cpu(
        task_id="cube_stack_v1",
        seeds=(995100, 995101),
        worker_ladder=(1, 2),
        policy=AdaptiveCeilingPolicy(min_rel_gain=0.0),
    )
    assert rec["schema_version"] == ADAPTIVE_CEILING_RECEIPT_SCHEMA
    assert rec["execution_domain"] == "cpu_measured"
    assert rec["status"] == "pass"
    assert validate_adaptive_ceiling_receipt(rec)["valid"] is True
    assert all(c["parity_ok"] for c in rec["candidates"])

    # Reserved dev seed must fail closed.
    with pytest.raises(ValueError, match="reserved"):
        benchmark_stage0_planning_cpu(task_id="cube_stack_v1", seeds=(962100,), worker_ladder=(1,))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_stage2_encode_export_and_composite_cpu() -> None:
    rec2 = benchmark_stage2_encode_export_cpu(
        episode_lengths=(8, 12),
        resolution_hw=(64, 64),
        num_envs=2,
        candidates=[
            {
                "candidate_label": "baseline_sync",
                "vectorized_pose_pack": False,
                "pack_waves_by_length": False,
                "encode_queue_depth": 0,
                "ffmpeg_threads": 1,
            },
            {
                "candidate_label": "vec_async_q4",
                "vectorized_pose_pack": True,
                "pack_waves_by_length": True,
                "encode_queue_depth": 4,
                "ffmpeg_threads": 1,
            },
        ],
        policy=AdaptiveCeilingPolicy(min_rel_gain=0.0),
    )
    assert rec2["status"] == "pass"
    assert validate_adaptive_ceiling_receipt(rec2)["valid"] is True
    assert rec2["unmeasured_stages"]["stage2_gpu_rendering"] == "gpu_pending_unmeasured"

    rec_comp = benchmark_factory_composite_cpu(
        task_id="cube_stack_v1",
        seeds=(995400, 995401),
        resolution_hw=(64, 64),
        frames_per_episode=8,
        candidates=[
            {
                "candidate_label": "comp_sync",
                "cpu_workers": 1,
                "vectorized_pose_pack": False,
                "encode_queue_depth": 0,
                "ffmpeg_threads": 1,
            },
            {
                "candidate_label": "comp_vec_q4",
                "cpu_workers": 2,
                "vectorized_pose_pack": True,
                "encode_queue_depth": 4,
                "ffmpeg_threads": 1,
            },
        ],
        policy=AdaptiveCeilingPolicy(min_rel_gain=0.0),
    )
    assert rec_comp["status"] == "pass"
    assert validate_adaptive_ceiling_receipt(rec_comp)["valid"] is True
    assert rec_comp["unmeasured_stages"]["stage1_physics_certification"] == "gpu_pending_unmeasured"

    # P1 #2 regression: unsupported task_id must fail closed.
    with pytest.raises(ValueError, match="Unsupported task_id"):
        benchmark_factory_composite_cpu(task_id="cube_handover_v1", seeds=(995400,), resolution_hw=(64, 64))


@pytest.mark.sim_deps
def test_training_ceiling_cpu_positive_and_negatives(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = benchmark_training_ceiling_cpu(
        effective_batch_size=8,
        num_samples=16,
        num_epochs=1,
        policy=AdaptiveCeilingPolicy(min_rel_gain=0.0),
    )
    assert rec["status"] == "pass"
    assert validate_adaptive_ceiling_receipt(rec)["valid"] is True
    assert all(c["parity_ok"] for c in rec["candidates"])

    # Negative: grad_accum mismatch rejected with correctness/parity stop reason.
    rec_bad_bs = benchmark_training_ceiling_cpu(
        effective_batch_size=8,
        num_samples=16,
        num_epochs=1,
        candidates=[
            {"candidate_label": "ok", "physical_batch_size": 8, "grad_accum_steps": 1, "dataloader_num_workers": 0},
            {"candidate_label": "bad", "physical_batch_size": 3, "grad_accum_steps": 2, "dataloader_num_workers": 0},
        ],
    )
    assert rec_bad_bs["stop_reason"] == STOP_REASON_GUARD_FAILURE
    assert rec_bad_bs["selected_candidate"] == "ok"

    # P1 #5 regressions: eff_bs=2 and odd eff_bs=3 produce unique valid divisor ladders.
    rec_bs2 = benchmark_training_ceiling_cpu(
        effective_batch_size=2,
        num_samples=8,
        num_epochs=2,
        policy=AdaptiveCeilingPolicy(min_rel_gain=0.0, plateau_patience=5),
    )
    assert rec_bs2["status"] == "pass"
    assert validate_adaptive_ceiling_receipt(rec_bs2)["valid"] is True
    assert [c["candidate_label"] for c in rec_bs2["candidates"]] == ["bs2_ga1_w0", "bs1_ga2_w0"]
    assert rec_bs2["candidates"][1]["diagnostics"]["steps_parity_checked"] == 8

    rec_bs3 = benchmark_training_ceiling_cpu(
        effective_batch_size=3,
        num_samples=6,
        num_epochs=1,
        policy=AdaptiveCeilingPolicy(min_rel_gain=0.0, plateau_patience=5),
    )
    assert rec_bs3["status"] == "pass"
    assert validate_adaptive_ceiling_receipt(rec_bs3)["valid"] is True
    assert [c["candidate_label"] for c in rec_bs3["candidates"]] == ["bs3_ga1_w0", "bs1_ga3_w0"]

    # Negative: NaN loss stops immediately with guard_failure.
    import torch.nn.functional as F

    orig_mse = F.mse_loss
    calls = {"n": 0}

    def _nan_after_baseline(inp: Any, tgt: Any, *a: Any, **kw: Any) -> Any:
        calls["n"] += 1
        out = orig_mse(inp, tgt, *a, **kw)
        # 2 reference full-batch calls + 2 baseline calls = 4; trigger NaN on candidate 2.
        if calls["n"] >= 5:
            return out * float("nan")
        return out

    monkeypatch.setattr(F, "mse_loss", _nan_after_baseline)
    rec_nan = benchmark_training_ceiling_cpu(
        effective_batch_size=8,
        num_samples=16,
        num_epochs=1,
        candidates=[
            {"candidate_label": "base", "physical_batch_size": 8, "grad_accum_steps": 1, "dataloader_num_workers": 0},
            {"candidate_label": "nan_cand", "physical_batch_size": 4, "grad_accum_steps": 2, "dataloader_num_workers": 0},
        ],
    )
    assert rec_nan["stop_reason"] == STOP_REASON_GUARD_FAILURE
    assert rec_nan["selected_candidate"] == "base"


def test_eval_ceiling_cpu_positive_and_outcome_flip_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = benchmark_eval_ceiling_cpu(
        seeds=[996000 + i for i in range(16)],
        num_envs_ladder=(1, 2, 4, 8),
        ticks_per_ep=28,
        policy=AdaptiveCeilingPolicy(min_rel_gain=0.0),
    )
    assert rec["status"] == "pass"
    assert validate_adaptive_ceiling_receipt(rec)["valid"] is True
    assert all(c["parity_ok"] for c in rec["candidates"])

    # Negative: injected Layer-1 outcome flip triggers correctness_or_parity_failure.
    import bimanual_so101.factory.adaptive_ceiling as ac_mod

    orig_sim = ac_mod._simulate_eval_wave_cpu

    def _flip_for_n2(seeds: Any, num_envs: int, ticks_per_ep: int) -> Any:
        recs, n_w, pad = orig_sim(seeds, num_envs, ticks_per_ep)
        if num_envs == 2:
            recs[0]["strict_passed"] = not recs[0]["strict_passed"]
        return recs, n_w, pad

    monkeypatch.setattr(ac_mod, "_simulate_eval_wave_cpu", _flip_for_n2)
    rec_flip = benchmark_eval_ceiling_cpu(
        seeds=[996000 + i for i in range(8)],
        num_envs_ladder=(1, 2, 4),
        ticks_per_ep=28,
    )
    assert rec_flip["stop_reason"] == STOP_REASON_CORRECTNESS_OR_PARITY_FAILURE
    assert rec_flip["selected_candidate"] == "eval_num_envs_1"


def test_gpu_followup_matrix_plan_only() -> None:
    mat = build_gpu_followup_matrix(target_gpu_vram_gib=32.0)
    assert mat["execution_domain"] == "gpu_plan_only_unmeasured"
    assert mat["measured_gpu_results_present"] is False
    assert mat["live_authorized"] is False
    assert mat["fabricated_speed_claims"] is False
    lane_ids = [ln["lane_id"] for ln in mat["lanes"]]
    assert lane_ids == [
        "stage1_physics_cert",
        "stage2_render_encode_export",
        "policy_training",
        "policy_evaluation",
    ]
    by_id = {ln["lane_id"]: ln for ln in mat["lanes"]}
    assert "[--allow-unqualified-task]" in by_id["stage1_physics_cert"]["guarded_cli_template"]
    assert "--output-dir" in by_id["policy_training"]["guarded_cli_template"]
    assert "--out-dir" not in by_id["policy_training"]["guarded_cli_template"]
    assert "--render-mode" in by_id["policy_evaluation"]["guarded_cli_template"]
    assert "--output-dir" in by_id["policy_evaluation"]["guarded_cli_template"]
    assert "--mode " not in by_id["policy_evaluation"]["guarded_cli_template"]
    assert "--out-dir" not in by_id["policy_evaluation"]["guarded_cli_template"]


def test_clis_and_run_two_stage_digest_compatibility(tmp_path: Path) -> None:
    p_hw = _run_cli(["scripts/autotune_ceilings.py", "hardware", "--json"])
    assert p_hw.returncode == 0, p_hw.stderr
    hw = json.loads(p_hw.stdout)
    assert hw["gpu_probe_attempted"] is False

    p_fwd = _run_cli(["scripts/so101_factory.py", "autotune", "hardware", "--json"])
    assert p_fwd.returncode == 0, p_fwd.stderr
    assert json.loads(p_fwd.stdout)["logical_cpus"] == hw["logical_cpus"]

    mat_out = tmp_path / "gpu_matrix.json"
    p_mat = _run_cli(["scripts/autotune_ceilings.py", "gpu-matrix", "--out", str(mat_out), "--json"])
    assert p_mat.returncode == 0, p_mat.stderr
    assert mat_out.is_file()
    # Exclusive write refuses overwrite.
    p_mat2 = _run_cli(["scripts/autotune_ceilings.py", "gpu-matrix", "--out", str(mat_out), "--json"])
    assert p_mat2.returncode != 0

    # run_two_stage_factory.py plan_only digest stays unchanged for defaults, changes on opt-in encode flags.
    p_def = _run_cli(["scripts/run_two_stage_factory.py", "--mode", "plan_only"])
    assert p_def.returncode == 0, p_def.stderr
    d_def = json.loads(p_def.stdout)
    assert d_def["encode_queue_depth"] == 0
    assert d_def["ffmpeg_threads"] is None

    p_def2 = _run_cli(["scripts/run_two_stage_factory.py", "--mode", "plan_only", "--encode-queue-depth", "0"])
    assert p_def2.returncode == 0, p_def2.stderr
    assert json.loads(p_def2.stdout)["run_request_digest"] == d_def["run_request_digest"]

    p_opt = _run_cli(
        ["scripts/run_two_stage_factory.py", "--mode", "plan_only", "--encode-queue-depth", "4", "--ffmpeg-threads", "2"]
    )
    assert p_opt.returncode == 0, p_opt.stderr
    d_opt = json.loads(p_opt.stdout)
    assert d_opt["encode_queue_depth"] == 4
    assert d_opt["ffmpeg_threads"] == 2
    assert d_opt["run_request_digest"] != d_def["run_request_digest"]
