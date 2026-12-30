# Hardware and performance tuning

The factory separates CPU planning, GPU physical certification, GPU rendering/encoding and policy training/evaluation. A larger GPU helps only if the actual bottleneck is GPU compute or capacity; more CPU workers or environments can make throughput worse. Start with [Quickstart](QUICKSTART.md), then measure on your own machine.

## 1. What has actually run

Our reference machine is a Linux workstation with Ryzen 9, RTX 5090 (32 GiB VRAM) and 64 GiB host RAM. Qualified physics and RGB use OVPhysX + OVRTX path tracing (Isaac Lab 3.1/Newton stack). Native physics/renderer benchmark timings and throughput remain private pending vendor rights review; the hardware figures are configurations, not minimum GPU requirements. Training-only results are separately labeled.

| Lane | Actual reference measurement | What it tells you |
|---|---|---|
| Single-env certification/export | One canonical handover certified and exported | Useful initial native diagnostic; actual native throughput remains private. |
| 16-env full generation | Verified mixed100: 100 demos, 85,348 frames; 8 CPU planners | Full planning, physical certification and RGB export. [Data format](DATA_AND_CLEAN100.md) |
| ACT adaptive training | 24×4 effective96, 1.792M draws, 6,030.75 s (100.51 min), 297.45 draws/s whole owner | Resource sweep winner fast_equiv: 302.94 steady draws/s and 12,104 MiB peak total; 9,100 MiB actual training reserved peak. [Capacity matrix](reference_evidence/act_adaptive_v2_capacity_matrix_measured.json) |
| Diffusion training | B64, 0→28K ≈ 94 min cumulative training segments; peak≈18,455 MiB (0→32K ≈109 min) | Measured stage timings, not including between-stage evaluations. [Training segments](TRAINING_AND_INFERENCE.md) |
| Cosmos rank32 training | 4×2 effective8, 32K applied, measured sum 24,808 s (6h53m28s) | Different model, data and optimizer; not an exposure-matched speed ranking. [Exact lineage](COSMOS3_EDGE_RANK32.md) |
| Cosmos reference evaluation | Locked40 matched policy evaluation | Simulation task-success metrics, not native performance benchmarking. [Exact lineage](COSMOS3_EDGE_RANK32.md) |

### Render concurrency

Start with a small number of worlds; increase only after measured local capacity, guard and causal-export checks. Keep native renderer and physics performance measurements private unless vendor terms permit publication. [Data quality checks](FACTORY_QUALITY_REPORT.md).

## 2. Choosing hardware

- **CPU only:** develop task geometry, plan ScheduleGen and validate files. This is the most portable setup. No GPU result follows from a CPU task plan.
- **8–16 GiB GPU:** hardware profiles are candidate plans, not a proven minimum. Begin N1, reduce concurrency or independently qualify a lower-resolution variant. Keep renderer/physics explicit and test the actual driver. A 12 GiB card is not proven.
- **24–32 GiB GPU:** reasonable starting range for the reference standard-resolution pipeline, but only the 32 GiB reference above is qualified in those configurations. For 24 GiB set caps with headroom and qualify separately; large pretrained WAMs may require further memory or a different native configuration. A 32 GiB reference guard cap of 28,672 MiB is not valid for smaller cards.
- **48–80+ GiB and multiple GPUs:** explore larger batches or camera resolutions; the repository generates explicit profile plans and seed-sharded multi-GPU plans. These are not measured guarantees of throughput or renderer compatibility. Do not assume each GPU can render on an arbitrary datacenter driver. A100 may train a policy but still be unsuitable for the exact RTX-renderer evaluator.

## 3. Tune the four lanes separately

1. **Planning:** compare CPU worker counts (start 8 on the reference desktop; try 4, 8, 10, 12 with bounded host RAM and identical seeds). More workers may oversubscribe MKL/OpenMP or memory. Measure accepted plans/s and preserve exact target/rate checks.
2. **Physics:** start N1, then N4, N8, N16, N24/N32 only if correct and faster. Certify the full task with unchanged torque/contact/retention thresholds; no cameras for this stage. Rejection rate is part of the result.
3. **Rendering/export:** replay the same certified source tape. Keep three 480×480 cameras and identical renderer/settings while sweeping env count and optional async encoder queue. Validate decoded counts, luminance, inter-lane identity, time alignment and source state/action parity. Resolution changes create distinct fidelity experiments, not apples-to-apples speedups.
4. **Learning/evaluation:** vary physical batches while holding effective batch, data, LR and samples fixed; measure actual complete-update samples/s, not just VRAM peaks. For ACT the fast-equivalent batch24×4 was faster than larger batches. For Diffusion/Cosmos follow [training recipes](TRAINING_RECIPES.md). Measure evaluation per completed task and guard outcomes, not just neural inference times. Preserve H8 unless a distinct controlled experiment supports changing it.

### Actual CPU profile tools (safe before GPU work)

```bash
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py hardware --json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py select-profile \
  --target-gpu-vram-gib 32 --target-gpu-count 1 --preference max_throughput --json
CUDA_VISIBLE_DEVICES="" python scripts/autotune_ceilings.py gpu-matrix \
  --profile auto --target-gpu-vram-gib 32 --target-gpu-count 1 \
  --preference max_throughput --out /tmp/factory_gpu_plan.json
```

Use fresh output paths. These produce plan-only matrices, **not** GPU results. [Adaptive ceiling reference](ADAPTIVE_HARDWARE_CEILINGS.md) explains receipts, stopping rules and profile knobs. Stop on resource/guard/parity failures or throughput plateau. The safe native runbook is [GPU qualification](RTX5090_QUALIFICATION_RUNBOOK.md); never relax guards to increase yield.

## 4. Cloud without losing reproducibility

Cloud is an option for training, not an automatic replacement for local rendered evaluation. Use the same pinned training environment, actual dataset bytes, official pretrained cache and model processor. Check provider GPU type, memory, driver, runtime compatibility, price and quota before any paid launch. GCP and Colab are different services; a training-successful A100 host is not evidence of qualified OVRTX rendering. Follow [Cloud training](CLOUD_TRAINING.md) and [Cloud walkthrough](CLOUD_TRAINING_WALKTHROUGH.md) for stage/ownership requirements, checkpoint return and cleanup. Set a wall/cost budget, preserve full-state checkpoints off the transient host, verify their hashes on return, and release compute after the owned job. Do not upload credentials, unlicensed simulator assets or restricted base weights. No current cloud price or throughput guarantee is implied.
