#!/usr/bin/env python3
"""Standalone CLI for SO-101 measured adaptive hardware ceiling benchmarks.

Zero top-level ``torch``, ``isaaclab``, ``warp``, or CUDA imports.
Never invokes ``nvidia-smi`` unless ``hardware --allow-gpu-probe`` is passed
with ``CUDA_VISIBLE_DEVICES != ""``. Writes receipt JSON exclusively
(refuses to overwrite existing files).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bimanual_so101.factory.adaptive_ceiling import (  # noqa: E402
    AdaptiveCeilingPolicy,
    benchmark_eval_ceiling_cpu,
    benchmark_factory_composite_cpu,
    benchmark_stage0_planning_cpu,
    benchmark_stage2_encode_export_cpu,
    benchmark_training_ceiling_cpu,
    build_gpu_followup_matrix,
    compare_adaptive_ceiling_receipts,
    compute_experiment_budget_estimate,
    discover_host_hardware,
    run_cpu_workflow_profile,
    validate_adaptive_ceiling_receipt,
)


def _write_json_exclusive(path: Path, payload: Any) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return out_p


def _parse_int_list(raw: str) -> list[int]:
    vals = [p.strip() for p in raw.split(",") if p.strip()]
    if not vals:
        raise ValueError(f"Expected comma-separated ints, got {raw!r}")
    return [int(v) for v in vals]


def _parse_optional_int_list(raw: str) -> list[int | None]:
    out: list[int | None] = []
    for p in raw.split(","):
        tok = p.strip().lower()
        if not tok:
            continue
        if tok in ("none", "auto", "null"):
            out.append(None)
        else:
            out.append(int(tok))
    if not out:
        raise ValueError(f"Expected comma-separated ints/none, got {raw!r}")
    return out


def _parse_hw(raw: str) -> tuple[int, int]:
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected HxW (e.g. 256x256 or 480x480), got {raw!r}")
    return (int(parts[0]), int(parts[1]))


def _emit(payload: dict[str, Any], *, as_json: bool, out_path: Path | None, summary_lines: Sequence[str]) -> None:
    if out_path is not None:
        _write_json_exclusive(out_path, payload)
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        for line in summary_lines:
            print(line)
        if out_path is not None:
            print(f"Wrote: {out_path}")


def _policy_from_args(args: argparse.Namespace) -> AdaptiveCeilingPolicy:
    return AdaptiveCeilingPolicy(
        min_rel_gain=float(args.min_rel_gain),
        plateau_patience=int(args.plateau_patience),
        max_rss_mib=float(args.max_rss_mib) if args.max_rss_mib is not None else None,
        max_wall_s=float(args.max_wall_s) if args.max_wall_s is not None else None,
        max_grad_diff=float(getattr(args, "max_grad_diff", 1e-4)),
    )


def _add_common_sweep_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--min-rel-gain", type=float, default=0.05)
    sp.add_argument("--plateau-patience", type=int, default=1)
    sp.add_argument("--max-rss-mib", type=float, default=None)
    sp.add_argument("--max-wall-s", type=float, default=None)
    sp.add_argument("--out", type=Path, default=None, help="Exclusive output JSON receipt path.")
    sp.add_argument("--json", action="store_true")


def _receipt_summary_lines(title: str, rec: dict[str, Any]) -> list[str]:
    return [
        f"{title}: status={rec['status']} domain={rec['execution_domain']} stop_reason={rec['stop_reason']}",
        f"  selected={rec['selected_candidate']} {rec['primary_metric_name']}={rec['selected_primary_throughput']} wall_s={rec['selected_composite_wall_s']} peak_rss_mib={rec['selected_peak_rss_mib']}",
        f"  evaluated={rec['candidates_evaluated']}/{rec['candidates_total']} sha256={rec['receipt_sha256']}",
    ]


def _cmd_hardware(args: argparse.Namespace) -> int:
    hw = discover_host_hardware(allow_gpu_probe=bool(args.allow_gpu_probe))
    lines = [
        f"Host hardware: cpus={hw['logical_cpus']} (affinity={hw['cpu_count_available']}) ram_mib={hw['available_ram_mib']}/{hw['total_ram_mib']}",
        f"  ffmpeg={hw['ffmpeg_available']} ffprobe={hw['ffprobe_available']} gpu_probe_attempted={hw['gpu_probe_attempted']} gpus={len(hw['gpus'])}",
    ]
    _emit(hw, as_json=args.json, out_path=args.out, summary_lines=lines)
    return 0


def _cmd_stage0_cpu(args: argparse.Namespace) -> int:
    seeds = _parse_int_list(args.seeds)
    workers = _parse_int_list(args.workers)
    rec = benchmark_stage0_planning_cpu(
        task_id=args.task,
        generator_id=args.generator,
        seeds=seeds,
        worker_ladder=workers,
        category=args.category,
        policy=_policy_from_args(args),
    )
    _emit(rec, as_json=args.json, out_path=args.out, summary_lines=_receipt_summary_lines("Stage0 CPU ceiling", rec))
    return 0 if rec["status"] == "pass" else 4


def _cmd_stage2_encode_cpu(args: argparse.Namespace) -> int:
    ep_lens = _parse_int_list(args.episode_lengths)
    hw = _parse_hw(args.resolution)
    cands = None
    if args.queue_depths is not None or args.ffmpeg_threads is not None:
        qds = _parse_int_list(args.queue_depths or "0,4,8")
        if len(set(qds)) != len(qds):
            raise ValueError(f"Duplicate --queue-depths entries refused: {qds}")
        thrs = _parse_optional_int_list(args.ffmpeg_threads or "1")
        if len(set(thrs)) != len(thrs):
            raise ValueError(f"Duplicate --ffmpeg-threads entries refused: {thrs}")
        cands = [
            {
                "candidate_label": "baseline_sync_scalar",
                "vectorized_pose_pack": False,
                "pack_waves_by_length": False,
                "encode_queue_depth": 0,
                "ffmpeg_threads": thrs[0],
            }
        ]
        for qd in qds:
            for thr in thrs:
                lbl = f"vec_q{qd}_t{thr if thr is not None else 'auto'}"
                if lbl == cands[0]["candidate_label"]:
                    continue
                cands.append(
                    {
                        "candidate_label": lbl,
                        "vectorized_pose_pack": True,
                        "pack_waves_by_length": True,
                        "encode_queue_depth": qd,
                        "ffmpeg_threads": thr,
                    }
                )
    rec = benchmark_stage2_encode_export_cpu(
        episode_lengths=ep_lens,
        resolution_hw=hw,
        num_envs=int(args.num_envs),
        candidates=cands,
        policy=_policy_from_args(args),
    )
    _emit(
        rec,
        as_json=args.json,
        out_path=args.out,
        summary_lines=_receipt_summary_lines("Stage2 encode/export CPU ceiling", rec),
    )
    return 0 if rec["status"] == "pass" else 4


def _cmd_composite_cpu(args: argparse.Namespace) -> int:
    seeds = _parse_int_list(args.seeds)
    hw = _parse_hw(args.resolution)
    rec = benchmark_factory_composite_cpu(
        task_id=args.task,
        seeds=seeds,
        resolution_hw=hw,
        frames_per_episode=int(args.frames_per_episode),
        policy=_policy_from_args(args),
    )
    _emit(
        rec,
        as_json=args.json,
        out_path=args.out,
        summary_lines=_receipt_summary_lines("Factory composite CPU ceiling", rec),
    )
    return 0 if rec["status"] == "pass" else 4


def _cmd_train_cpu(args: argparse.Namespace) -> int:
    eff_bs = int(args.effective_batch_size)
    cands = None
    if args.physical_batches is not None or args.dataloader_workers is not None:
        pbs = _parse_int_list(args.physical_batches or f"{eff_bs},{max(1, eff_bs // 2)}")
        dws = _parse_int_list(args.dataloader_workers or "0")
        cands = []
        for pb in pbs:
            if pb < 1:
                raise ValueError(f"--physical-batches entries must be >= 1, got {pb}")
            if eff_bs % pb != 0:
                raise ValueError(f"effective_batch_size ({eff_bs}) must be divisible by physical_batch ({pb})")
            ga = eff_bs // pb
            for dw in dws:
                cands.append(
                    {
                        "candidate_label": f"bs{pb}_ga{ga}_w{dw}",
                        "physical_batch_size": pb,
                        "grad_accum_steps": ga,
                        "dataloader_num_workers": dw,
                    }
                )
    rec = benchmark_training_ceiling_cpu(
        effective_batch_size=eff_bs,
        num_samples=int(args.num_samples),
        num_epochs=int(args.num_epochs),
        candidates=cands,
        policy=_policy_from_args(args),
    )
    _emit(rec, as_json=args.json, out_path=args.out, summary_lines=_receipt_summary_lines("Training CPU ceiling", rec))
    return 0 if rec["status"] == "pass" else 4


def _cmd_eval_cpu(args: argparse.Namespace) -> int:
    seeds = _parse_int_list(args.seeds) if args.seeds else None
    ladder = _parse_int_list(args.num_envs)
    rec = benchmark_eval_ceiling_cpu(
        seeds=seeds,
        num_envs_ladder=ladder,
        ticks_per_ep=int(args.ticks_per_ep),
        policy=_policy_from_args(args),
    )
    _emit(
        rec,
        as_json=args.json,
        out_path=args.out,
        summary_lines=_receipt_summary_lines("Eval orchestration CPU ceiling", rec),
    )
    return 0 if rec["status"] == "pass" else 4


def _cmd_select_profile(args: argparse.Namespace) -> int:
    from bimanual_so101.factory.profiles import select_hardware_profile

    try:
        hw = discover_host_hardware(allow_gpu_probe=bool(args.allow_gpu_probe))
        res = select_hardware_profile(
            profile_id=args.profile,
            host_hardware=hw,
            target_gpu_vram_gib=args.target_gpu_vram_gib,
            target_gpu_count=args.target_gpu_count,
            target_gpu_name=args.target_gpu_name,
            preference=args.preference,
            prefer_qualified=bool(args.prefer_qualified),
        )
    except Exception as exc:
        err = {"ok": False, "status": "SELECT_PROFILE_FAILED", "error": f"{type(exc).__name__}: {exc}", "gpu_touched": False}
        _emit(err, as_json=args.json, out_path=None, summary_lines=[f"SELECT-PROFILE FAILED: {err['error']}"])
        return 4
    lines = [
        f"Selected profile: {res['selected_profile_id']} (mode={res['selection_mode']}, preference={res['preference']})",
        f"  stack={res['simulator_stack']} status={res['qualification_status']} forced_downgrade={res['forced_downgrade']}",
        f"  effective_gpu_count={res['effective_gpu_count']} effective_gpu_vram_gib={res['effective_gpu_vram_gib']}",
        f"  rationale={res['rationale']}",
    ]
    _emit(res, as_json=args.json, out_path=args.out, summary_lines=lines)
    return 0


def _cmd_gpu_matrix(args: argparse.Namespace) -> int:
    hw = discover_host_hardware(allow_gpu_probe=False)
    mat = build_gpu_followup_matrix(
        host_hw=hw,
        target_gpu_vram_gib=args.target_gpu_vram_gib,
        target_gpu_count=args.target_gpu_count,
        include_unqualified_tasks=not bool(args.exclude_unqualified_tasks),
        profile_id=args.profile,
        preference=args.preference,
    )
    prof_lbl = mat["target_profile"]["profile_id"] if mat.get("target_profile") else "<custom>"
    lines = [
        f"GPU follow-up matrix: domain={mat['execution_domain']} live_authorized={mat['live_authorized']} profile={prof_lbl}",
        f"  target_gpu_count={mat['target_gpu_count']} target_vram_gib={mat['target_gpu_vram_gib']} recommended_cap_mib={mat['recommended_cap_vram_mib']} default_res={mat['default_resolution_hw']} lanes={len(mat['lanes'])}",
    ]
    _emit(mat, as_json=args.json, out_path=args.out, summary_lines=lines)
    return 0


def _cmd_profile_cpu(args: argparse.Namespace) -> int:
    try:
        summary = run_cpu_workflow_profile(
            out_dir=args.out_dir,
            task_id=args.task,
            target_profile=args.target_profile,
            target_gpu_vram_gib=args.target_gpu_vram_gib,
            target_gpu_count=args.target_gpu_count,
            preference=args.preference,
            stage0_seeds=_parse_int_list(args.stage0_seeds),
            stage0_workers=_parse_int_list(args.stage0_workers),
            composite_seeds=_parse_int_list(args.composite_seeds),
            resolution_hw=_parse_hw(args.resolution),
            frames_per_episode=int(args.frames_per_episode),
            target_demos=int(args.target_demos),
            hourly_rate_usd=float(args.hourly_rate_usd) if args.hourly_rate_usd is not None else None,
        )
    except Exception as exc:
        err = {"ok": False, "status": "PROFILE_FAILED", "error": f"{type(exc).__name__}: {exc}", "gpu_touched": False}
        _emit(err, as_json=args.json, out_path=None, summary_lines=[f"PROFILE FAILED: {err['error']}"])
        return 4
    lines = [
        f"CPU workflow profile: task={summary['task_id']} target_profile={summary['target_profile_id']} gpu_touched={summary['gpu_touched']}",
        f"  summary_sha256={summary['summary_sha256']}",
        f"  recommended_cpu_config={summary['recommended_cpu_config']['path']} (valid={summary['recommended_cpu_config']['config_valid']})",
        f"  gpu_followup_matrix={summary['gpu_followup_matrix']['path']} (domain={summary['gpu_followup_matrix']['execution_domain']}, cap={summary['gpu_followup_matrix']['recommended_cap_vram_mib']} MiB)",
        f"  budget_estimate={summary['budget_estimate']['path']} (end_to_end_gpu_eta={summary['budget_estimate']['end_to_end_gpu_eta_available']}, unmeasured_gpu_stages={summary['budget_estimate']['unmeasured_gpu_stage_count']})",
        *[f"  receipt {k}: status={v['status']} selected={v['selected_candidate']} stop={v['stop_reason']}" for k, v in summary["receipts"].items()],
    ]
    _emit(summary, as_json=args.json, out_path=None, summary_lines=lines)
    return 0 if all(v["status"] == "pass" for v in summary["receipts"].values()) else 4


def _cmd_budget(args: argparse.Namespace) -> int:
    try:
        est = compute_experiment_budget_estimate(
            receipts=args.receipts,
            target_demos=int(args.target_demos),
            target_train_draws=int(args.target_train_draws) if args.target_train_draws is not None else None,
            target_eval_episodes=int(args.target_eval_episodes),
            hourly_rate_usd=float(args.hourly_rate_usd) if args.hourly_rate_usd is not None else None,
        )
    except Exception as exc:
        err = {"ok": False, "status": "BUDGET_FAILED", "error": f"{type(exc).__name__}: {exc}"}
        _emit(err, as_json=args.json, out_path=None, summary_lines=[f"BUDGET FAILED: {err['error']}"])
        return 4
    lines = [
        f"Experiment budget estimate: target_demos={est['target_demos']} target_eval_episodes={est['target_eval_episodes']}",
        f"  cpu_measured_subtotal_wall_s={est['cpu_measured_subtotal_wall_s']} gpu_measured_subtotal_wall_s={est['gpu_measured_subtotal_wall_s']} estimated_gpu_cost_usd={est['estimated_gpu_cost_usd']}",
        f"  end_to_end_gpu_eta_available={est['end_to_end_gpu_eta_available']} unmeasured_gpu_stages={len(est['unmeasured_gpu_stages'])}",
        *[f"  warning: {w}" for w in est["warnings"]],
    ]
    _emit(est, as_json=args.json, out_path=args.out, summary_lines=lines)
    return 0


def _cmd_verify_receipt(args: argparse.Namespace) -> int:
    try:
        res = validate_adaptive_ceiling_receipt(args.receipt)
    except Exception as exc:
        err = {"valid": False, "error": f"{type(exc).__name__}: {exc}", "receipt": str(args.receipt)}
        _emit(err, as_json=args.json, out_path=None, summary_lines=[f"INVALID RECEIPT: {err['error']}"])
        return 4
    lines = [
        f"VALID RECEIPT: stage={res['workflow_stage']} domain={res['execution_domain']} status={res['status']} stop_reason={res['stop_reason']}",
        f"  selected={res['selected_candidate']} sha256={res['receipt_sha256']}",
    ]
    _emit(res, as_json=args.json, out_path=None, summary_lines=lines)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        res = compare_adaptive_ceiling_receipts(args.receipts)
    except Exception as exc:
        err = {"comparable": False, "ranking_allowed": False, "status": "INVALID_INPUT", "error": f"{type(exc).__name__}: {exc}"}
        _emit(err, as_json=args.json, out_path=None, summary_lines=[f"COMPARE FAILED: {err['error']}"])
        return 4
    lines = [
        f"Compare: status={res['status']} comparable={res['comparable']} ranking_allowed={res['ranking_allowed']}",
        *[f"  mismatch: {m}" for m in res["mismatches"]],
    ]
    _emit(res, as_json=args.json, out_path=None, summary_lines=lines)
    return 0 if res["ranking_allowed"] else 4


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp_hw = sub.add_parser("hardware", help="Inspect host CPU/RAM/media tools (GPU probe opt-in only).")
    sp_hw.add_argument("--allow-gpu-probe", action="store_true", default=False)
    sp_hw.add_argument("--out", type=Path, default=None)
    sp_hw.add_argument("--json", action="store_true")
    sp_hw.set_defaults(func=_cmd_hardware)

    sp_s0 = sub.add_parser("stage0-cpu", help="Benchmark Stage 0 CPU planning worker ceiling.")
    sp_s0.add_argument("--task", default="cube_stack_v1")
    sp_s0.add_argument("--generator", default=None)
    sp_s0.add_argument("--category", default="default")
    sp_s0.add_argument("--seeds", default="995100,995101,995102,995103")
    sp_s0.add_argument("--workers", default="1,2,4,8")
    _add_common_sweep_args(sp_s0)
    sp_s0.set_defaults(func=_cmd_stage0_cpu)

    sp_s2 = sub.add_parser("stage2-encode-cpu", help="Benchmark CPU Stage 2 pose-pack + 3-cam ffmpeg + LeRobot v3 export.")
    sp_s2.add_argument("--episode-lengths", default="20,40,20,40")
    sp_s2.add_argument("--resolution", default="256x256")
    sp_s2.add_argument("--num-envs", type=int, default=2)
    sp_s2.add_argument("--queue-depths", default=None, help="Optional comma-separated async writer queue depths.")
    sp_s2.add_argument("--ffmpeg-threads", default=None, help="Optional comma-separated ffmpeg thread counts or 'none'.")
    _add_common_sweep_args(sp_s2)
    sp_s2.set_defaults(func=_cmd_stage2_encode_cpu)

    sp_cp = sub.add_parser("composite-cpu", help="Benchmark end-to-end CPU Stage 0 -> bridge -> Stage 2 encode/export.")
    sp_cp.add_argument("--task", default="cube_stack_v1")
    sp_cp.add_argument("--seeds", default="995400,995401")
    sp_cp.add_argument("--resolution", default="256x256")
    sp_cp.add_argument("--frames-per-episode", type=int, default=24)
    _add_common_sweep_args(sp_cp)
    sp_cp.set_defaults(func=_cmd_composite_cpu)

    sp_tr = sub.add_parser("train-cpu", help="Benchmark CPU physical-vs-effective batch & grad-accum equivalence (lazy torch).")
    sp_tr.add_argument("--effective-batch-size", type=int, default=16)
    sp_tr.add_argument("--num-samples", type=int, default=64)
    sp_tr.add_argument("--num-epochs", type=int, default=2)
    sp_tr.add_argument("--physical-batches", default=None)
    sp_tr.add_argument("--dataloader-workers", default=None)
    sp_tr.add_argument("--max-grad-diff", type=float, default=1e-4)
    _add_common_sweep_args(sp_tr)
    sp_tr.set_defaults(func=_cmd_train_cpu)

    sp_ev = sub.add_parser("eval-cpu", help="Benchmark pure-CPU eval wave orchestration ceiling.")
    sp_ev.add_argument("--seeds", default=None)
    sp_ev.add_argument("--num-envs", default="1,2,4,8,16")
    sp_ev.add_argument("--ticks-per-ep", type=int, default=32)
    _add_common_sweep_args(sp_ev)
    sp_ev.set_defaults(func=_cmd_eval_cpu)

    sp_sel = sub.add_parser("select-profile", help="Select hardware profile manually or automatically across entry-level to datacenter/multi-GPU.")
    sp_sel.add_argument("--profile", default="auto", help="Explicit profile ID or 'auto' (default).")
    sp_sel.add_argument("--target-gpu-vram-gib", type=float, default=None)
    sp_sel.add_argument("--target-gpu-count", type=int, default=None)
    sp_sel.add_argument("--target-gpu-name", default=None)
    sp_sel.add_argument("--preference", choices=("balanced", "max_throughput", "max_fidelity", "canonical_qualified_only"), default="balanced")
    sp_sel.add_argument("--prefer-qualified", action="store_true", default=False)
    sp_sel.add_argument("--allow-gpu-probe", action="store_true", default=False)
    sp_sel.add_argument("--out", type=Path, default=None)
    sp_sel.add_argument("--json", action="store_true")
    sp_sel.set_defaults(func=_cmd_select_profile)

    sp_gm = sub.add_parser("gpu-matrix", help="Emit plan-only GPU follow-up adaptive ceiling matrix (unmeasured).")
    sp_gm.add_argument("--target-gpu-vram-gib", type=float, default=None)
    sp_gm.add_argument("--target-gpu-count", type=int, default=None)
    sp_gm.add_argument("--profile", default=None, help="Optional hardware profile ID or 'auto' to bind VRAM cap, resolution, and class-scaled ladders.")
    sp_gm.add_argument("--preference", choices=("balanced", "max_throughput", "max_fidelity", "canonical_qualified_only"), default="balanced")
    sp_gm.add_argument("--exclude-unqualified-tasks", action="store_true", default=False)
    sp_gm.add_argument("--out", type=Path, default=None)
    sp_gm.add_argument("--json", action="store_true")
    sp_gm.set_defaults(func=_cmd_gpu_matrix)

    sp_pc = sub.add_parser("profile-cpu", help="Run all 5 CPU adaptive harnesses and save receipts, config, GPU matrix, and budget.")
    sp_pc.add_argument("--out-dir", type=Path, required=True, help="Exclusive output directory (refuses overwriting summary).")
    sp_pc.add_argument("--task", default="cube_stack_v1")
    sp_pc.add_argument("--target-profile", default="midrange_16g_candidate")
    sp_pc.add_argument("--target-gpu-vram-gib", type=float, default=None)
    sp_pc.add_argument("--target-gpu-count", type=int, default=None)
    sp_pc.add_argument("--preference", choices=("balanced", "max_throughput", "max_fidelity", "canonical_qualified_only"), default="balanced")
    sp_pc.add_argument("--stage0-seeds", default="995100,995101")
    sp_pc.add_argument("--stage0-workers", default="1,2")
    sp_pc.add_argument("--composite-seeds", default="995400,995401")
    sp_pc.add_argument("--resolution", default="256x256")
    sp_pc.add_argument("--frames-per-episode", type=int, default=16)
    sp_pc.add_argument("--target-demos", type=int, default=100)
    sp_pc.add_argument("--hourly-rate-usd", type=float, default=None)
    sp_pc.add_argument("--json", action="store_true")
    sp_pc.set_defaults(func=_cmd_profile_cpu)

    sp_bd = sub.add_parser("budget", help="Project wall-time/cost strictly from validated ceiling receipts (never fabricates GPU ETAs).")
    sp_bd.add_argument("--receipts", nargs="+", type=Path, required=True)
    sp_bd.add_argument("--target-demos", type=int, default=100)
    sp_bd.add_argument("--target-train-draws", type=int, default=None)
    sp_bd.add_argument("--target-eval-episodes", type=int, default=40)
    sp_bd.add_argument("--hourly-rate-usd", type=float, default=None)
    sp_bd.add_argument("--out", type=Path, default=None)
    sp_bd.add_argument("--json", action="store_true")
    sp_bd.set_defaults(func=_cmd_budget)

    sp_vr = sub.add_parser("verify-receipt", help="Strictly validate an adaptive ceiling receipt JSON.")
    sp_vr.add_argument("--receipt", type=Path, required=True)
    sp_vr.add_argument("--json", action="store_true")
    sp_vr.set_defaults(func=_cmd_verify_receipt)

    sp_cm = sub.add_parser("compare", help="Compare adaptive ceiling receipts; refuse ranking on unmatched runs.")
    sp_cm.add_argument("--receipts", nargs="+", type=Path, required=True)
    sp_cm.add_argument("--json", action="store_true")
    sp_cm.set_defaults(func=_cmd_compare)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
