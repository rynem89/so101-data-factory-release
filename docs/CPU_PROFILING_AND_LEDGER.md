# CPU profiling, capacity plans and experiment ledger

With the CPU dependencies installed, build a profiled config, validate a task plan, and record results and SHA-256 digests in an experiment ledger. Use those results to plan GPU qualification for your hardware.

> **Current candidate `bdcf9f1` (private RC, not a public release):** CPU suite **271 passed / 4 skipped** (local licensed-asset tests); N1 handover **1/1** (seed `972120`, **820 frames**); **5 offline export-contract checks** pass (ACT, Cosmos, Diffusion, GR00T, Pi). Earlier cohorts named in this file and the README (`67503f6`, `6c29f73`, `31ae883`, `0676e2f`) are **historical evidence for those commits, not `bdcf9f1` results**. That historical candidate had no root license; this draft has owner-selected Apache 2.0 for original source and excludes the legacy cloth implementation. Separate redistribution rights and explicit public approval remain unresolved — do not redistribute. That historical candidate only had a Cosmos contract. This snapshot adds a separately optional [CPU-qualified Cosmos3-Edge rank32 recipe](COSMOS3_EDGE_RANK32.md); external native runtime and weights are not bundled, and no new live run is claimed.
>
> **Tested fresh base-only CPU install:** isolated cache-only `uv` venv on Python 3.12.16 — 6 packages, all compatible; `environment` / `doctor` / blueprint dry-run pass; actual CPU retargeter seed `991091` (322 steps) PASS. No GPU. The dev extra (Ruff) was unavailable from cache — **not** an online install failure. Create that environment (Step 1a) instead of assuming a pre-installed one.
>
> **Paired sort benchmark (exact seeds `991030..991039`):** retargeter **10/10** and scripted **10/10** on the same paired seeds. Retargeter 3,199 frames vs scripted 3,668 frames, 36/36 hashes each. Native software timings withheld. No upstream native MimicGen run and no universal-superiority claim follows.
>
> **Hard-task status:** earlier nominal hard-3 **10/10 at `cb5f9fa`** is historical. Current final randomized result is **5/10, green-right only**; green-left was stopped by the clearance guard at tick 1129 in the batched run and its matching serial N1 replay of seed 991051. Multicolor is **2/10** (four direct jaw-torque stops + four unknown/wave-aborted). Cloth remains **HOLD**; the native multi-GPU path is **not proven**.

> The CPU quickstart prepares Isaac Lab 3.1 / Newton OVPhysX and OVRTX qualification plans. The 8–16 GiB, high-resolution, high-environment-count and multi-GPU profiles are candidates. Measure fit, throughput and stage-by-stage acceptance on the intended hardware before using them for production.
> Steps 1–6 use an installed CPU Python environment and do not require proprietary robot USDs. Portable live usage requires external licensed dual assets and the native Isaac Lab 3.1 runtime. The profile registry marks `canonical_n16_32g` qualified for handover. Separate archived runs document N1 and N4 evidence at their exact commits and hardware settings. [Live evidence and scope](HARD_BIMANUAL_TASKS_AND_QUALIFICATION.md#dec-30-integrated-and-reset-follow-up) (historical cohorts — see the `bdcf9f1` candidate note above).

## Step 1a — Create the Tested Base Environment (fresh clone)

Requires Python **3.12.x** (`>=3.12,<3.13`; 3.12.16 tested), Linux, `ffmpeg`/`ffprobe`, and `uv`. Base-only install was verified cache-only/offline; the dev extra may be unavailable from cache without network access.

```bash
mkdir -p outputs
uv venv --python 3.12.16 .venv-cpu
source .venv-cpu/bin/activate
uv pip install -e .        # base only (add --offline for cache-only)
# dev extra (Ruff etc.): uv pip install -e '.[dev]'  — needs network/cache availability
```

Then run Step 1 checks with that interpreter. If `doctor` reports warnings about sibling-venv deprecations (`RigidBodyMaterialCfg`, `torch.jit`), they are warnings, not failures.

## Step 1 — Environment Check (stdlib-only)

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python3 scripts/so101_factory.py doctor
python3 scripts/so101_factory.py list
```

`doctor` uses Python stdlib only and checks installed packages, `ffmpeg`/`ffprobe`, bundled assets, seed-split disjointness, and optional dual-asset flags (`--robot-usd-path`, `--analytical-usd-path`, `--analytical-manifest-path`, `--analytical-manifest-sha256`).

## Step 2 — Profile Your Host & Lower-Cost Target Hardware

Run all five bounded CPU adaptive harnesses in one command. Each sweep scales knobs from baseline until throughput plateaus (`< 5%` gain), hits a resource limit, or fails correctness/parity/quality (never weakening guards).

```bash
OUT=/tmp/so101_quickstart_profile
python3 scripts/so101_factory.py autotune profile-cpu \
  --task bimanual_cube_sort_v1 \
  --target-profile midrange_16g_candidate \
  --out-dir "$OUT"
```

Outputs created exclusively under `$OUT/` (refuses to overwrite):

- `receipts/*.json` — 5 hash-checked `so101_adaptive_ceiling_receipt_v1` receipts (`cpu_measured`), each with `speedup_vs_baseline`, `stop_reason`, and `receipt_sha256`.
- `recommended_cpu_config.yaml` — validated `cpu_dev_only` YAML config (workers capped safely for CPU planning).
- `gpu_followup_matrix.json` — `gpu_plan_only_unmeasured` ladder capped to your target profile's VRAM/resolution class.
- `budget_estimate.json` — projections **only** for stages backed by validated receipts; missing GPU stages stay explicitly `unmeasured_pending_gpu` with `null` wall-time/cost (zero fabricated GPU ETAs).
- `workflow_profile_summary.json` — bundle index with SHA-256 digests.

Pick any profile manually or let `select-profile` choose automatically without downgrading your hardware:

```bash
# Auto-select from explicit target hardware + preference (balanced | max_throughput | max_fidelity | canonical_qualified_only)
python3 scripts/so101_factory.py select-profile --target-gpu-vram-gib 80 --preference max_fidelity --json
python3 scripts/so101_factory.py select-profile --target-gpu-vram-gib 80 --target-gpu-count 2 --preference max_throughput --json
# Manual override (never silently downgraded)
python3 scripts/so101_factory.py select-profile --profile rtx5090_32g_high_throughput_candidate --json
```

All GPU profiles in `configs/factory/hardware_profiles.json` target the Isaac Lab 3.1 / Newton `ov_physx` + `ovrtx_pathtraced` route and use the same certification guard rules.

| Profile ID | Tier / Fidelity | GPUs | Cert / Render `N` | Cap (MiB) | Default Res | Status |
|---|---|---:|---:|---:|---:|---|
| `cpu_dev_only` | `cpu` / `none` | 1 | 1 / 1 | — | 480×480 | `cpu_verified_only` |
| `budget_8g_256_candidate` | `entry` / `low_256` | 1 | 1 / 1 | 6,912 | 256×256 | `unqualified` (separate label) |
| `entry_12g_candidate` | `entry` / `canonical_480` | 1 | 2 / 1 | 10,240 | 480×480 | `unqualified` |
| `midrange_16g_candidate` | `midrange` / `canonical_480` | 1 | 4 / 2 | 13,824 | 480×480 | `unqualified` |
| `cloud_l4_24g_candidate` | `workstation` / `canonical_480` | 1 | 4 / 4 | 20,480 | 480×480 | `unqualified` (needs native stack) |
| `workstation_24g_candidate` | `workstation` / `canonical_480` | 1 | 8 / 8 | 21,504 | 480×480 | `unqualified` |
| `canonical_n1` | `workstation` / `canonical_480` | 1 | 1 / 1 | 28,672 | 480×480 | `cpu_verified_only` |
| `canonical_n16_32g` | `high_end` / `canonical_480` | 1 | 16 / 16 | 28,672 | 480×480 | **`gpu_qualified`** (`cube_handover_v1` only) |
| `rtx5090_32g_high_throughput_candidate` | `high_end` / `canonical_480` | 1 | 32 / 16 | 28,672 | 480×480 | `unqualified` |
| `rtx5090_32g_high_fidelity_720_candidate` | `high_end` / `high_720` | 1 | 16 / 8 | 28,672 | 720×720 | `unqualified` (separate label) |
| `pro_48g_high_throughput_candidate` | `high_end` / `canonical_480` | 1 | 32 / 24 | 43,008 | 480×480 | `unqualified` |
| `datacenter_80g_high_throughput_candidate` | `datacenter` / `canonical_480` | 1 | 64 / 32 | 73,728 | 480×480 | `unqualified` |
| `datacenter_80g_high_fidelity_1024_candidate` | `datacenter` / `ultra_1024` | 1 | 32 / 16 | 73,728 | 1024×1024 | `unqualified` (separate label) |
| `multi_gpu_sharded_candidate` | `multi_gpu` / `canonical_480` | 2+ | 32 / 16 per GPU | 73,728 | 480×480 | `unqualified` (seed-sharded owners) |
| `custom_gpu_candidate` | `custom` / `canonical_480` | 1 | 1..16 | 16,384 | 480×480 | `unqualified` |
| `adaptive_high_end_custom_candidate` | `custom` / `canonical_480` | 1 | 1..256 | 73,728 | 480×480 | `unqualified` |

Example configs live in `configs/factory/examples/`, including `cube_stack_midrange_16g_candidate.yaml`, `cube_stack_budget_8g_256_candidate.yaml`, `cube_stack_rtx5090_high_throughput_candidate.yaml`, and `cube_stack_datacenter_80g_high_fidelity_1024_candidate.yaml`.

## Step 3 — Validate a Config & Plan Fresh Trajectories

```bash
python3 scripts/so101_factory.py validate-config \
  --config configs/factory/internal_diagnostics/cube_stack_midrange_16g_candidate.yaml \
  --check-native-scene

python3 scripts/so101_factory.py plan \
  --config "$OUT/recommended_cpu_config.yaml" \
  --out-dir "$OUT/plans"
```

Note: beginner `plan` caps `count <= 20` and blocks reserved eval/holdout/clean100 seeds under `fresh_generation`.

## Step 4 — Build a Signed Experiment Ledger (Preserving Negative Results)

Seed a JSONL ledger read-only from the repository's verified `results/*.json` (preserving **ACT 32K `0/40`** as `outcome="negative"` and **Diffusion DAgger pending** with its ResNet18 BatchNorm drift note), then ingest your CPU ceiling receipts:

```bash
LEDGER="$OUT/experiment_ledger.jsonl"

python3 scripts/so101_factory.py ledger init-from-results --ledger "$LEDGER"
python3 scripts/so101_factory.py ledger ingest-ceiling \
  --ledger "$LEDGER" \
  --receipt "$OUT/receipts/stage0_planning.json" \
  --experiment-id my_cpu_stage0_profile
python3 scripts/so101_factory.py ledger ingest-ceiling \
  --ledger "$LEDGER" \
  --receipt "$OUT/receipts/stage2_encode_export.json" \
  --experiment-id my_cpu_stage2_profile
python3 scripts/so101_factory.py ledger validate --ledger "$LEDGER"
```

Every line is checked for exact keys, `entry_sha256`, batch/draw/epoch math, cost math, non-empty `negative_result_summary` on negative/aborted runs, portable relative paths, seed-pool safety, and strict refusal to let non-GPU entries claim GPU `eval_metrics`.

## Step 5 — Export Paper/Report Tables (Strictly Domain-Separated)

```bash
python3 scripts/so101_factory.py ledger export-report \
  --ledger "$LEDGER" \
  --out-md "$OUT/report.md" \
  --out-csv "$OUT/report.csv" \
  --title "SO-101 Experiment & Ceiling Report"
```

Markdown and CSV reports keep `gpu_measured`, `cpu_measured`, and `gpu_plan_only_unmeasured` tables strictly separate alongside a failure-category summary, queued next experiments, and Git/config/seed reproducibility appendix.

## Step 6 — Check Budget Projections from Validated Receipts

```bash
python3 scripts/so101_factory.py autotune budget \
  --receipts "$OUT/receipts/stage0_planning.json" "$OUT/receipts/stage2_encode_export.json" \
  --target-demos 100 \
  --target-eval-episodes 40 \
  --json
```

Supply `gpu_measured` receipts plus `--hourly-rate-usd <RATE>` later to compute actual GPU wall-time and estimated cost.

## Next Step When a Licensed GPU Runtime Is Available

1. Inspect `$OUT/gpu_followup_matrix.json` (or regenerate via `autotune gpu-matrix --profile <PROFILE_ID>`).
2. Complete local dual-asset setup (see [BUILD_YOUR_OWN.md](BUILD_YOUR_OWN.md) and [GPU_RUNBOOKS_N1.md](GPU_RUNBOOKS_N1.md)).
3. Run the guarded `N=1` Stage 1 → Stage 2 commands first (with `--execute --explicit-go`), then climb `N` strictly until plateau, VRAM cap, or guard/parity failure.
4. Record every run — including OOMs, guard aborts, and negative policy outcomes — in your ledger with `so101_factory.py ledger record`.
