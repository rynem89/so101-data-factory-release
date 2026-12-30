# Adaptive Hardware Ceilings

The SO-101 Data Factory measures bounded hardware and throughput ceilings per workflow instead of copying old fixed defaults. Every sweep starts from a baseline candidate, scales concurrency or batching knobs, and stops automatically at the first verified boundary:

- `throughput_plateau` — relative composite throughput gain falls below `min_rel_gain` for `plateau_patience` consecutive candidates.
- `resource_limit` — peak RSS, peak VRAM, or wall-time budget exceeds policy caps.
- `correctness_or_parity_failure` — trajectory digest, parquet SHA-256, pose-pack parity, sample/step count, or eval Layer-1 outcome parity mismatches baseline.
- `guard_failure` — eligibility, native guard, causality, or non-finite loss/gradient check fails.
- `quality_failure` — RGB luminance/std or output quality check falls below floor.
- `candidate_ladder_exhausted` — all supplied candidates passed without hitting a plateau or limit.
- `baseline_failed` — candidate 0 failed (receipt reports `status="fail"` and `selected_candidate=None`).

Guard weakening is strictly forbidden (`AdaptiveCeilingPolicy(allow_guard_weakening=True)` raises `ValueError`).

## Execution Domains (No Mixed Rankings)

Every `so101_adaptive_ceiling_receipt_v1` receipt is cryptographically signed with `receipt_sha256` and tagged with an `execution_domain`:

- `cpu_measured` — executed locally on CPU (e.g., Stage 0 planning, Stage 2 CPU pose-pack + `ffmpeg` + LeRobot v3 export, composite CPU pipeline, synthetic CPU training parity, pure-CPU eval wave orchestration).
- `gpu_measured` — executed on GPU under owner-locked guards (`--execute --explicit-go`).
- `gpu_plan_only_unmeasured` — structured GPU follow-up matrix only; no measured throughput claims and `live_authorized=false`.

`compare_adaptive_ceiling_receipts` refuses to rank across mismatched domains, stages, tasks, methods, generators, render profiles, resolutions, FPS, camera keys, seeds, output counts, physics backends, embodiments, or effective batch sizes; unmatched receipts return `status="UNMATCHED_SEPARATE_LABELS"`.

## Opt-In Stage 2 Async Encoding Controls

Default behavior (`encode_queue_depth=0`, `ffmpeg_threads=None`) preserves the exact synchronous `StreamingMP4Writer` path and default `run_request_digest`:

- `StreamingMP4Writer(..., queue_depth=<Q>, threads=<T>)` — bounded background feeder thread draining RGB frames into `ffmpeg` when `queue_depth > 0`, propagating feeder errors fail-closed on the next `write_frame()` or `close()`.
- `scripts/run_two_stage_factory.py --encode-queue-depth <Q> --ffmpeg-threads <T>` — forwarded through Stage 2 worker specs into both canonical and multi-object Stage 2 runners and recorded in `dataset_manifest.json["timing"]`.

## Standalone CLI

Both `python scripts/autotune_ceilings.py <subcommand>` and `python scripts/so101_factory.py autotune <subcommand>` dispatch directly without importing `torch`, `isaaclab`, or `warp` at top level (`torch` is lazy-imported solely inside `train-cpu` on CPU). `nvidia-smi` is never executed unless `hardware --allow-gpu-probe` is passed with `CUDA_VISIBLE_DEVICES != ""`.

```bash
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py hardware --json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py stage0-cpu --out /tmp/s0.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py stage2-encode-cpu --out /tmp/s2.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py composite-cpu --out /tmp/comp.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py train-cpu --out /tmp/train.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py eval-cpu --out /tmp/eval.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py select-profile --target-gpu-vram-gib 80 --target-gpu-count 2 --preference max_throughput --json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py gpu-matrix --profile auto --target-gpu-vram-gib 80 --target-gpu-count 2 --preference max_throughput --out /tmp/gpu_matrix_2x80g.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py gpu-matrix --profile midrange_16g_candidate --out /tmp/gpu_matrix.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py profile-cpu --target-profile auto --target-gpu-vram-gib 48 --preference max_fidelity --out-dir /tmp/profile_cpu_out
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py budget --receipts /tmp/s0.json /tmp/s2.json --target-demos 100 --out /tmp/budget.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py verify-receipt --receipt /tmp/s2.json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py compare --receipts /tmp/a.json /tmp/b.json
```

All `--out` / `--out-dir` writes are exclusive and refuse to overwrite existing receipts or summaries. Receipts include `speedup_vs_baseline`, and `compare` normalizes static GPU metadata (`name`, `memory_total_mib`, `driver_version`) so volatile free-VRAM drift does not break matched comparisons.

`gpu-matrix` scales all four lanes dynamically from entry-level (8–16 GiB, `N=1..4`) through RTX 5090 (32 GiB, `N=1..32` / `720×720`), 48 GiB Pro (`N=1..48` / `720×720`), 80+ GiB datacenter (`N=1..128` / `1024×1024`), and seed-sharded multi-GPU nodes (`multi_gpu_sharding_plan` with disjoint per-GPU owner seeds) — preserving identical Isaac Lab 3.1 / Isaac Sim / Newton (`ov_physx` + `ovrtx_pathtraced`) semantics and guards with **zero forced downgrade** and strict separate labels for `256×256`, `480×480`, `720×720`, and `1024×1024`.

See [QUICKSTART.md](QUICKSTART.md) for the end-to-end 5-minute workflow linking `select-profile` and `profile-cpu` to the signed experiment ledger (`scripts/experiment_ledger.py` / `so101_factory.py ledger`), domain-separated Markdown/CSV exports, and the full 16-profile hardware catalog (`budget_8g_256_candidate` through `datacenter_80g_high_fidelity_1024_candidate`, `multi_gpu_sharded_candidate`, and `adaptive_high_end_custom_candidate`).

## Current GPU Status

All GPU lanes (`stage1_physics_cert`, `stage2_render_encode_export`, `policy_training`, `policy_evaluation`) remain `gpu_plan_only_unmeasured` pending GPU availability. See `gpu-matrix` output for guarded CLI templates and stop rules. Note that `train_act.py` and `train_diffusion.py` do not yet expose a CLI `--grad-accum` flag; exact clean100 baseline settings remain preserved.
