# Prioritized Local RTX 5090 End-to-End Qualification Runbook

> **Private historical development record.** Only the five approved families in [REVIEW_STATUS.md](../REVIEW_STATUS.md) are the presented catalogue. Other task IDs, recipes and results below are internal diagnostics, not offered tasks or release claims.


> **STATUS: CPU-FLAG-VALIDATED / READY FOR SCHEDULED RTX 5090 RUN (NOT YET EXECUTED ON LIVE GPU)**
> Do **not** launch any `--execute --explicit-go` command until the GPU owner lock is free and your root scheduler dispatches this run. Do **not** run paid cloud jobs or modify sibling source repos. All commands below execute inside a clean **external `git archive` checkout** using **only** copied already-licensed local USD inputs (zero hidden main-repo dependency).

> **RUNTIME REPORTING P0 REPAIR NOTICE (`d07d27b` → `fix/stage1-stage2-reporting-p0-rc-v2`, built on `67503f64`)**
> - The prior immutable `d07d27b` clean-archive P1 live attempt (`seed=990100`) ran ~39 s and wrote an 826-frame cert NPZ before Stage 1 owner exited `HOLD` with `NameError: planned_steps_per_lane` at `batched_factory.py:2175`. Read-only review also found 5 unbound `task_meta` names in legacy Stage 2 (`batched_factory.py:2787–2793`).
> - This isolated repair branch (`67503f64` + Stage 1 mock receipt test & runbook update on `fix/stage1-stage2-reporting-p0-rc-v2`) fixes **only** those two reporting sites (`int(t_max)` planned max in Stage 1 via `_build_stage1_batch_timing_row`; canonical `contract`/`cfg`/`DEFAULT_ARM_LAYOUT_NAME` with `{}` fallback when no custom poses exist in legacy Stage 2 via `_build_legacy_stage2_task_meta`). **Zero guard, physics, camera, or asset changes.**
> - Keep the prior `d07d27b` live checkout and its `990100` output directory **immutable**. Extract a **new** clean archive from `fix/stage1-stage2-reporting-p0-rc-v2` (or pinned commit SHA) into `<WORK_ROOT>/factory_rc_p0_fix`, reuse or prepare portable dual assets (`MSHA=046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69`), and execute Priority 1 on fresh unused seed **`990101`** into fresh output dirs (`$OUT_ROOT/p1_handover_n1_990101_s1` and `$OUT_ROOT/p1_handover_n1_990101_s2`).
> - All prior HOLDs (`unqualified` tasks, deformable cloth pinch/solver/license, Diffusion DAgger parked, public release) remain strictly active.

## Dual-Asset Cooked-vs-Authored P0 Closure (Measured SHAs)

The factory enforces `canonical_dual_asset_contract_v1` before `torch` import across `doctor`, `pose-pack`, `stage1-bridge`, `certify-gate`, parent owner, and Stage 1/2 workers. Authored analytical meshes (17 meshes / 19 composed layers) and cooked PhysX hulls are bound strictly separately; `scripts/prepare_portable_dual_assets.py` rewrites **only** the two wrapper files to root-relative paths and verifies exact closed-set hashes plus 6-joint parity (`TCP=(+14.1, 0.0, -90.0) mm`).

| Role | Relative path inside portable root | Exact SHA-256 |
|---|---|---|
| Cooked physical hulls USD | `source_physx_native_hulls_GEOMETRY_ONLY.usd` | `0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9` |
| Portable relative analytical USD | `camera_equipped/robotstudio_camera.usda` | `7b87484c1fb307fc19beffbd3b8e61cb997c6fba12e6bac99d36b01fdeff386b` |
| Original authored analytical USD (lineage) | _(source input only)_ | `00b495bae428252d4683036117e0f551f46e82d197bd16755ea90b9547d6b6a3` |
| Portable camera source USD | `camera_equipped/robotstudio_camera_source.usda` | `a36fbfe73a34d9db423c625eb905a380dfccd8ea51aee9cc50431fa722cc76a8` |
| Portable root-relative manifest (21 deps) | `camera_equipped/portable_manifest.json` | `046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69` |
| Original 21-dependency manifest (lineage) | _(source lineage pin)_ | `01a2d0f0bf552e93f1dbbcad39bd7084b7d9bcb884ea4894dd1a73579998819c` |
| Portable semantic dependency digest | _(manifest field)_ | `01e1e9dbc2d6c41bc2b15685ad338fc6a8b201b33e03372a0a09fd748a031642` |

## Estimated Bounded Duration & Fresh Seeds

Reference baseline: isolated sealed `0676e2f` canonical `N=1` pass on RTX 5090 (`seed=1006100`, [reference JSON](reference_evidence/isolated_canonical_n1_0676e2f_seed1006100.json)) measured native qualification passed (Stage 1) and native replay/export passed (Stage 2). Every seed below is verified clear of all 18 reserved eval/dev/recovery/clean100/holdout pools via `check_seed_pool_conflicts(..., purpose="fresh_generation")`.

| Priority | Stage / Task | Fresh Seeds | Est. Wall Time | Safety Cap | Gate |
|---|---|---|---:|---:|---|
| Step 0 | External `git archive` + portable dual-asset copy + CPU preflight | — | ~20–30 s | CPU-only | Mandatory |
| **Priority 1** | **`cube_handover_v1` `N=1` end-to-end** (plan → S1 → gate → S2 → verify + 5 adapters) | `990100` | **~2–3 min** | `900 s` / `16,384 MiB` per stage | First live run |
| Priority 2A | `cube_handover_v1` 4-category (`N=1`, then `N=4` for `inter_env_checks >= 1`) | `990200, 991200, 992200, 993200` | ~6–9 min total | `900 s` / `24,576 MiB` (`N=4`) | After P1 |
| Priority 2B | `cube_stack_v1` native `N=1` (`--allow-unqualified-task`) | `990300` | ~2–3 min | `900 s` / `16,384 MiB` | After P1 |
| Priority 2C | `bimanual_cube_sort_v1` native `N=1` (`--allow-unqualified-task`) | `990400` | ~2–3 min | `900 s` / `16,384 MiB` | After P1 |
| Priority 2D | `cooperative_stack_native_v0` native `N=1` (`--allow-unqualified-task`, online Phase 2 replan) | `990500` | ~2–4 min | `900 s` / `16,384 MiB` | Only after P2B |
| Priority 3 | `N` ladder (`1→4→8→16→24→32`) + separate `720×720` fidelity sweep | `994000..994031` | ~15–25 min | `900 s` / `28,672 MiB` | Only after P1+P2A |

---

## Step 0: External Checkout & Portable Licensed Assets (CPU-Only, ~20–30 s)

Replace `<STAGING_REPO>`, `<RC_COMMIT>`, `<WORK_ROOT>`, `<LICENSED_SOURCE_ROOT>`, `<LOCAL_PHYSICAL_USD>`, and `<SIM_PY>` (the Isaac Lab 3.1 + Newton 1.9 Python interpreter) with local paths on the RTX 5090 host.

```bash
export WORK_ROOT="<WORK_ROOT>"
export OUT_ROOT="$WORK_ROOT/outputs"
export SIM_PY="<SIM_PY>"
mkdir -p "$WORK_ROOT/factory_rc" "$OUT_ROOT"

# 1. Extract exact immutable RC commit (zero sibling working-tree link)
git -C "<STAGING_REPO>" archive "<RC_COMMIT>" | tar -x -C "$WORK_ROOT/factory_rc"
cd "$WORK_ROOT/factory_rc"

# 2. Preview, then copy ONLY verified already-licensed local USD inputs into a NEW private directory
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"

"$SIM_PY" scripts/prepare_portable_dual_assets.py \
  --licensed-source-root "<LICENSED_SOURCE_ROOT>" \
  --physical-usd "<LOCAL_PHYSICAL_USD>" \
  --out-dir "$WORK_ROOT/portable_dual_assets"

"$SIM_PY" scripts/prepare_portable_dual_assets.py \
  --licensed-source-root "<LICENSED_SOURCE_ROOT>" \
  --physical-usd "<LOCAL_PHYSICAL_USD>" \
  --out-dir "$WORK_ROOT/portable_dual_assets" --prepare

# 3. Point strictly at the copied portable directory (zero main-repo dependency)
export PHYS="$WORK_ROOT/portable_dual_assets/source_physx_native_hulls_GEOMETRY_ONLY.usd"
export ANA="$WORK_ROOT/portable_dual_assets/camera_equipped/robotstudio_camera.usda"
export MAN="$WORK_ROOT/portable_dual_assets/camera_equipped/portable_manifest.json"
export MSHA="046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69"

# 4. Confirm dual-asset contract & cooked-vs-authored parity (< 1e-12) on CPU
"$SIM_PY" scripts/so101_factory.py doctor \
  --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA"

"$SIM_PY" scripts/so101_factory.py pose-pack \
  --task cube_handover_v1 --arm-layout tabletop_parallel_v1 \
  --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" --json
```

---

## Priority 1: `cube_handover_v1` `N=1` End-to-End (~2–3 min bounded)

```bash
# 1.1 CPU plan_only verification (dry-run seed guard active)
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/run_two_stage_factory.py \
  --mode plan_only --task cube_handover_v1 \
  --categories cat1_normal --count-per-category 1 --seed-base 990100 \
  --quota-tight --quota-per-category 1 \
  --cpu-workers 1 --num-cert-envs 1 --num-render-envs 1 \
  --wall-s 900 --max-total-vram-mib 16384

# 1.2 Guarded live N=1 Stage 1
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py \
  --mode stage1_only --task cube_handover_v1 \
  --categories cat1_normal --count-per-category 1 --seed-base 990100 \
  --quota-tight --quota-per-category 1 \
  --cpu-workers 1 --num-cert-envs 1 --num-render-envs 1 \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
  --out-dir "$OUT_ROOT/p1_handover_n1_s1" --execute --explicit-go

# 1.3 Strict CPU Stage 1 certification gate (extract exact pinned SHAs)
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py certify-gate \
  --stage1-receipt "$OUT_ROOT/p1_handover_n1_s1/stage1_cert/stage1_cert_receipt.json" \
  --task cube_handover_v1 \
  --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
  --owner-receipt "$OUT_ROOT/p1_handover_n1_s1/owner_receipt.json" --json \
  | tee "$OUT_ROOT/p1_cert_gate.json"

export S1_SHA=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt_sha256"])' "$OUT_ROOT/p1_cert_gate.json")
export S1_RR=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["provenance"]["run_request_digest"])' "$OUT_ROOT/p1_cert_gate.json")

# 1.4 Guarded live N=1 Stage 2 render + LeRobot v3 export
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py \
  --mode stage2_only --task cube_handover_v1 \
  --stage1-receipt "$OUT_ROOT/p1_handover_n1_s1/stage1_cert/stage1_cert_receipt.json" \
  --stage1-owner-receipt "$OUT_ROOT/p1_handover_n1_s1/owner_receipt.json" \
  --expected-stage1-receipt-sha256 "$S1_SHA" \
  --expected-stage1-run-request-digest "$S1_RR" \
  --num-render-envs 1 --resolution 480x480 --renderer-variant ovrtx_pathtraced \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
  --out-dir "$OUT_ROOT/p1_handover_n1_s2" --execute --explicit-go

# 1.5 CPU dataset integrity, causal 36D, and all 5 adapter reader checks (NO legacy 36D flag!)
export DS="$OUT_ROOT/p1_handover_n1_s2/dataset/lerobot_v3_dataset"
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/verify_dataset.py --dataset-dir "$DS" --require-causal-36d
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py export-adapter --adapter act_lerobot_v3 --dataset-dir "$DS" --json
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py export-adapter --adapter diffusion_lerobot_v3 --dataset-dir "$DS" --json
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py export-adapter --adapter cosmos3_wam_contract --dataset-dir "$DS" --out-dir "$OUT_ROOT/p1_adapters/cosmos3" --view-size 256x256 --chunk-size 16 --json
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py export-adapter --adapter pi05_rel_cs50_vla --dataset-dir "$DS" --out-dir "$OUT_ROOT/p1_adapters/pi05" --chunk-size 50 --link-mode copy --json
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py export-adapter --adapter groot_n17_v21_vla --dataset-dir "$DS" --out-dir "$OUT_ROOT/p1_adapters/groot" --video-mode copy --rel-horizon 40 --json
```

**Priority 1 pass criteria:** `accepted_count == 1`, zero guard/DART failures, `certify-gate` `status == "PASS"`, `ffprobe_mismatches == 0`, `quality_checks.sha256_count > 0` (and independent check of `sha256_manifest.json` confirms zero missing/mismatched files), `causal_prev_action_verified == true`, `pgid_reaped == true`, `post_idle_verified == true`, `verify_dataset.py` `ok == true`, and all 5 `export-adapter` checks `ok == true`.

---

## Priority 2: Bounded Multi-Seed & Additional Native Rigid Tasks (ONLY After Priority 1 Passes)

### 2A. `cube_handover_v1` 4-Category Multi-Seed (`990200, 991200, 992200, 993200`)

Run first with `--num-cert-envs 1 --num-render-envs 1`, then re-run on a fresh output directory and fresh seeds (e.g. `990600` → `990600, 991600, 992600, 993600`) with `--num-cert-envs 4 --num-render-envs 4 --max-total-vram-mib 24576 --allow-unqualified-task` (required because `N=4` infers the unqualified `cloud_l4_24g_candidate` profile) to collect the first `inter_env_checks >= 1` parity proof on this checkout.

```bash
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/run_two_stage_factory.py \
  --mode plan_only --task cube_handover_v1 \
  --categories cat1_normal cat2_pickup_corr cat3_handover_corr cat4_dual_corr \
  --count-per-category 1 --seed-base 990200 \
  --quota-tight --quota-per-category 1 \
  --cpu-workers 1 --num-cert-envs 1 --num-render-envs 1 \
  --wall-s 900 --max-total-vram-mib 16384

# Live Stage 1 (replace --mode plan_only with --mode stage1_only + dual-asset flags + --out-dir "$OUT_ROOT/p2a_handover_4cat_s1" --execute --explicit-go)
```

### 2B / 2C / 2D. Task-Aware Native `N=1` Runs (`cube_stack_v1`, `bimanual_cube_sort_v1`, `cooperative_stack_native_v0`)

Run **2B** (`cube_stack_v1`, seed `990300`), then **2C** (`bimanual_cube_sort_v1`, seed `990400`), and **2D** (`cooperative_stack_native_v0`, seed `990500`, **strictly after 2B passes** — verifies live online Phase 2 replan from physically measured settled `BlueBaseBlock`).

```bash
run_task_n1() {
  local TASK="$1" SEED="$2" TAG="$3"
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py init-config \
    --task "$TASK" --profile canonical_n1 --seed-base "$SEED" --count 1 \
    --allow-unqualified --out "$OUT_ROOT/${TAG}.yaml" --json
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py validate-config \
    --config "$OUT_ROOT/${TAG}.yaml" --check-native-scene --allow-unqualified --json
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py plan \
    --config "$OUT_ROOT/${TAG}.yaml" --out-dir "$OUT_ROOT/${TAG}_plans" --allow-unqualified --json
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py stage1-bridge \
    --bundle-dir "$OUT_ROOT/${TAG}_plans" --task "$TASK" --profile canonical_n1 \
    --require-dual-assets --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" --json \
    | tee "$OUT_ROOT/${TAG}_bridge.json"
  local BMSHA
  BMSHA=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["bundle_manifest_sha256"])' "$OUT_ROOT/${TAG}_bridge.json")
  CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py \
    --mode stage1_only --task "$TASK" \
    --plan-bundle-dir "$OUT_ROOT/${TAG}_plans" \
    --expected-bundle-manifest-sha256 "$BMSHA" \
    --num-cert-envs 1 --num-render-envs 1 --wall-s 900 --max-total-vram-mib 16384 \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --out-dir "$OUT_ROOT/${TAG}_s1" --allow-unqualified-task --execute --explicit-go
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py certify-gate \
    --stage1-receipt "$OUT_ROOT/${TAG}_s1/stage1_cert/stage1_cert_receipt.json" \
    --task "$TASK" --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --owner-receipt "$OUT_ROOT/${TAG}_s1/owner_receipt.json" --json \
    | tee "$OUT_ROOT/${TAG}_gate.json"
  local S1_SHA S1_RR
  S1_SHA=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt_sha256"])' "$OUT_ROOT/${TAG}_gate.json")
  S1_RR=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["provenance"]["run_request_digest"])' "$OUT_ROOT/${TAG}_gate.json")
  CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py \
    --mode stage2_only --task "$TASK" \
    --stage1-receipt "$OUT_ROOT/${TAG}_s1/stage1_cert/stage1_cert_receipt.json" \
    --stage1-owner-receipt "$OUT_ROOT/${TAG}_s1/owner_receipt.json" \
    --expected-stage1-receipt-sha256 "$S1_SHA" \
    --expected-stage1-run-request-digest "$S1_RR" \
    --num-render-envs 1 --resolution 480x480 --renderer-variant ovrtx_pathtraced \
    --wall-s 900 --max-total-vram-mib 16384 \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --out-dir "$OUT_ROOT/${TAG}_s2" --allow-unqualified-task --execute --explicit-go
}

# run_task_n1 cube_stack_v1 990300 p2b_stack_n1
# run_task_n1 bimanual_cube_sort_v1 990400 p2c_sort_n1
# run_task_n1 cooperative_stack_native_v0 990500 p2d_coop_native_n1   # ONLY after 2B passes!
```

### Explicit HOLD / Parked Items (Do NOT Execute Live)

| Item | Status | Blocking Reason |
|---|---|---|
| `cloth_half_fold_v0` | `HOLD` | Upstream copyright/license confirmation pending; SO-101 pinch gap (`18.75/21.66 mm` vs `2*(particle_radius+shape_margin)`); Newton `CouplerSolver` parity gaps. |
| `cooperative_stack_cpu_v0` | `HOLD` | CPU-only research prototype; no native scene or Stage 1/2 bridge. |
| Diffusion DAgger | `PARKED / PENDING` | No positive verified checkpoint; BN-drift recovery gate remains unverified. |
| Original-source Apache 2.0 / public release | `HOLD` for publication | Owner license selected; separate rights and public sign-off pending. |
| Mixed-category multi-task orchestration | `QUEUED` | Not yet implemented; run single-task invocations. |

---

## Priority 3: `N`-Ladder & Fidelity Profiling (ONLY After Priority 1 & 2A Pass)

Never treat CPU plans as GPU results. Run matched-seed `N` steps (`1 → 4 → 8 → 16 → 24 → 32`, fresh seeds `994000..994031`, `--max-total-vram-mib 28672`), passing `--allow-unqualified-task` on every unqualified non-canonical rung (`N=4` `cloud_l4_24g_candidate`, `N=8` `workstation_24g_candidate`, `N=24`/`N=32` `adaptive_high_end_custom_candidate`, `N=32/16` `rtx5090_32g_high_throughput_candidate`; only `N=1` `canonical_n1` and `N=16` `canonical_n16_32g` are qualified defaults). Stop as soon as throughput plateaus, parity drifts, a guard fires, or VRAM cap is reached. Run `720×720` fidelity as a separately labeled profile (`--resolution 720x720 --allow-unqualified-task`) and log **every** measured outcome (including plateaus, OOMs, and guard failures) into the signed experiment ledger:

```bash
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py autotune gpu-matrix \
  --profile rtx5090_32g_high_throughput_candidate --json > "$OUT_ROOT/p3_matrix_throughput.json"

CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py autotune gpu-matrix \
  --profile rtx5090_32g_high_fidelity_720_candidate --json > "$OUT_ROOT/p3_matrix_720.json"

# After each live sweep receipt, append to signed ledger and regenerate Markdown/CSV report:
# "$SIM_PY" scripts/so101_factory.py ledger record --ledger "$OUT_ROOT/rtx5090_ledger.jsonl" ...
# "$SIM_PY" scripts/so101_factory.py ledger export-report --ledger "$OUT_ROOT/rtx5090_ledger.jsonl" --out-md "$OUT_ROOT/rtx5090_report.md" --out-csv "$OUT_ROOT/rtx5090_report.csv"
```
