# Bounded `N=1` GPU Runbooks — SO-101 Data Factory (Dual-Asset Contract)

> **Private historical development record.** Only the five approved families in [REVIEW_STATUS.md](../REVIEW_STATUS.md) are the presented catalogue. Other task IDs, recipes and results below are internal diagnostics, not offered tasks or release claims.


> **Scheduled local RTX 5090 operator quick path:** see [docs/RTX5090_QUALIFICATION_RUNBOOK.md](RTX5090_QUALIFICATION_RUNBOOK.md) for the short, prioritized external-checkout + portable-dual-asset runbook (`~2–3 min` Priority 1 `cube_handover_v1` `N=1` end-to-end incl. `verify_dataset.py` and 5 adapter checks, Priority 2 rigid tasks, Priority 3 `N`-ladder / `720×720` ceiling profiling).

> **STATUS: NOT YET EXECUTED ON LIVE GPU (CPU-VALIDATED CLI FLAGS ONLY)**
> **Do NOT run any `--execute --explicit-go` command until:**
> 1. **Both** local licensed robot assets and the authored dependency manifest are verified on disk:
>    - `PHYS=<LOCAL_PHYSICAL_USD>` (cooked PhysX hulls, SHA `0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9`)
>    - `ANA=<LOCAL_ANALYTICAL_USD>` (authored camera-equipped analytical mesh, SHA `00b495bae428252d4683036117e0f551f46e82d197bd16755ea90b9547d6b6a3`)
>    - `MAN=<LOCAL_ANALYTICAL_MANIFEST>` (21-dependency manifest, SHA `01a2d0f0bf552e93f1dbbcad39bd7084b7d9bcb884ea4894dd1a73579998819c`)
>    - `MSHA=01a2d0f0bf552e93f1dbbcad39bd7084b7d9bcb884ea4894dd1a73579998819c`
> 2. Free GPU VRAM is measured and `--max-total-vram-mib` is set safely (`28672` is a 32 GiB reference default, NOT a 12/24 GiB cap).
> 3. `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` are set and no conflicting GPU job owns the device lock.
> 4. You use **fresh unused seeds** and **fresh output directories** (owner refuses to overwrite existing `owner_receipt.json`).

---

## Preflight (All Tasks, CPU-Only)

```bash
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PHYS="<LOCAL_PHYSICAL_USD>"
export ANA="<LOCAL_ANALYTICAL_USD>"
export MAN="<LOCAL_ANALYTICAL_MANIFEST>"
export MSHA="01a2d0f0bf552e93f1dbbcad39bd7084b7d9bcb884ea4894dd1a73579998819c"

# Stdlib-only doctor bootstrap (checks assets, seed splits, and optional dual-asset SHA + 21 deps)
python3 scripts/so101_factory.py doctor \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA"

# Optional pure-CPU pose-pack + calibrated USD parity check (< 1e-12)
python3 scripts/so101_factory.py pose-pack \
  --task cube_handover_v1 --arm-layout tabletop_parallel_v1 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" --json
```

Notes:
- Stage 1 defaults to **fail-closed all-wave stop** on pre-step torque, computed-vs-applied (`1e-6 N*m`), contact closure, measured wrist-camera clearance (`15 mm`), or physical evaluator failures (`forbidden_contact:*`, `actuator_limit`, `joint_position_limit`, `object_fell_off_table`, etc. — not ordinary semantic `timeout`), including during the guarded 12-tick reset settle in both canonical and task-aware runners.
- Independently licensed external hosts with identical bytes relocated outside the original machine can supply a **portable root-relative manifest** (`canonical_portable_analytical_manifest_v1`, `path_mode="root_relative"`) generated from `build_portable_analytical_manifest_payload()` (metadata/hashes only; original lineage SHA-256s pinned, all 21 root-relative hashes and symlink-escape containment verified inside `asset_root`).
- Separate `stage1_only -> stage2_only` runs share a stage-invariant `job_identity_digest` while keeping independent per-stage `run_request_digest` values (`so101_stage_run_request_v2`); Stage 2 accepts optional `--expected-stage1-receipt-sha256` and `--expected-stage1-run-request-digest` pins (emitted automatically by `so101_factory.py certify-gate`).
- **Public Colab L4 note:** public-only Colab L4 browser hardware was observed with NVIDIA driver `580.82.07` and Python `3.13.18`, missing the native Isaac Lab 3.1 + `ovphysx`/`ovrtx` stack; Colab L4 is **NOT** factory runtime qualified.
- Pass opt-in `--quota-tight --quota-per-category 1` when you want batch scheduling capped strictly to remaining category quota.
- Pass opt-in `--vectorized-pose-pack` and/or `--pack-waves-by-length` on Stage 2 when you want contiguous pre-packed pose batches or length-bucketed wave scheduling (bit-exact parity verified on CPU; published `episode_index` ordering preserved; disabled by default).
- Offline canonical portable preparation: use `scripts/prepare_portable_dual_assets.py` (preview first, then `--prepare`) to copy already-licensed canonical local USD inputs into a new private root with relative wrappers and verified calibrated composition (no downloads, no redistribution). `stage1-bridge` verifies that same CPU composition proof before setting `live_dispatch_ready=true`.
- **Next native GPU priority order (after GPU frees):** (1) canonical `cube_handover_v1` `N=1` on current staging `HEAD`, (2) single-arm `cube_stack_v1` `N=1`, (3) `cooperative_stack_native_v0` `N=1` (two-object scene + measured settled-base online replan; see Section 6 below). (`cooperative_stack_cpu_v0` remains CPU-only research `HOLD` — **no live runbook**.)
- Inter-env camera MAE checks begin at `N >= 2` (skipped at `N=1`). Scale `N=1 -> N=4 -> N=8 -> N=16` only after guard-free `N=1` Stage 1 + Stage 2 receipts exist.
- Single-task, single-category scope only. **Mixed-Category Multi-Task Orchestration** remains `QUEUED / NOT IMPLEMENTED`.

---

## 1. Canonical Bimanual Cube Handover (`cube_handover_v1`)

Status: `gpu_qualified` historically on `canonical_n16_32g` (`mixed100`); isolated sealed `0676e2f`-derived dual-asset checkout (`f77fbfe...`, `seed=1006100`, [reference JSON](reference_evidence/isolated_canonical_n1_0676e2f_seed1006100.json)) passed canonical `N=1` Stage 1 (native qualification passed, receipt `12f48902...`) and Stage 2 (native replay/export passed, manifest `8aeeaad8...`, `9/9` hashes, `verify_n1.py stage2` PASS) — **NOT a live GPU pass on current staging `HEAD`, NOT multi-env (`N > 1`, `inter_env_checks=0`), NOT production/training-permitted, and NOT public-release approved**. Current staging `HEAD` `N=1` runbook below is **still NOT executed on live GPU**.

```bash
# Step A: CPU plan_only verification (dry-run seed guard active; no GPU)
python3 scripts/run_two_stage_factory.py \
  --mode plan_only --task cube_handover_v1 \
  --categories cat1_normal --count-per-category 1 --seed-base 985100 \
  --quota-tight --quota-per-category 1 \
  --cpu-workers 1 --num-cert-envs 1 --num-render-envs 1 \
  --wall-s 900 --max-total-vram-mib 16384

# Step B: Guarded live N=1 Stage 1 (owner approval required)
export CUDA_VISIBLE_DEVICES=0
python3 scripts/run_two_stage_factory.py \
  --mode stage1_only --task cube_handover_v1 \
  --categories cat1_normal --count-per-category 1 --seed-base 985100 \
  --quota-tight --quota-per-category 1 \
  --cpu-workers 1 --num-cert-envs 1 --num-render-envs 1 \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --out-dir outputs/handover_n1 --execute --explicit-go

# Step C: Gate check (including dual-asset proof) & guarded live N=1 Stage 2
python3 scripts/so101_factory.py certify-gate \
  --stage1-receipt outputs/handover_n1/stage1_cert/stage1_cert_receipt.json \
  --task cube_handover_v1 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --owner-receipt outputs/handover_n1/owner_receipt.json --json

python3 scripts/run_two_stage_factory.py \
  --mode stage2_only --task cube_handover_v1 \
  --stage1-receipt outputs/handover_n1/stage1_cert/stage1_cert_receipt.json \
  --stage1-owner-receipt outputs/handover_n1/owner_receipt.json \
  --num-render-envs 1 --resolution 480x480 --renderer-variant ovrtx_pathtraced \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --out-dir outputs/handover_n1_s2 --execute --explicit-go
```

---

## 2. Single-Arm Cube Stacking (`cube_stack_v1`)

Status: `cpu_verified_only` (left stacks `RedCube` onto `BlueBaseBlock`, right arm strictly parked `< 3.0 deg`). Requires `--allow-unqualified-task`, `--plan-bundle-dir`, and explicit dual-asset args.

```bash
# Step A: Validate config + native Isaac Lab 3.1 scene on CPU
python3 scripts/so101_factory.py validate-config \
  --config configs/factory/internal_diagnostics/cube_stack_n1.yaml \
  --check-native-scene --json

# Step B: Plan eligible Stage 0 bundles on CPU (max 2 workers)
python3 scripts/so101_factory.py plan \
  --config configs/factory/internal_diagnostics/cube_stack_n1.yaml \
  --out-dir outputs/stack_plans --json

# Step C: Verify Stage 0 -> Stage 1 bridge cryptographically on CPU
python3 scripts/so101_factory.py stage1-bridge \
  --bundle-dir outputs/stack_plans --task cube_stack_v1 \
  --profile canonical_n1 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" --json

# Step D: Guarded live N=1 Stage 1 (owner approval required; pin BMSHA from Step C!)
export BMSHA="<BUNDLE_MANIFEST_SHA256_FROM_STEP_C>"
export CUDA_VISIBLE_DEVICES=0
python3 scripts/run_two_stage_factory.py \
  --mode stage1_only --task cube_stack_v1 \
  --plan-bundle-dir outputs/stack_plans \
  --expected-bundle-manifest-sha256 "$BMSHA" \
  --num-cert-envs 1 --num-render-envs 1 \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --out-dir outputs/stack_n1 --allow-unqualified-task --execute --explicit-go

# Step E: Gate check & guarded live N=1 Stage 2
python3 scripts/so101_factory.py certify-gate \
  --stage1-receipt outputs/stack_n1/stage1_cert/stage1_cert_receipt.json \
  --task cube_stack_v1 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --owner-receipt outputs/stack_n1/owner_receipt.json --json

python3 scripts/run_two_stage_factory.py \
  --mode stage2_only --task cube_stack_v1 \
  --stage1-receipt outputs/stack_n1/stage1_cert/stage1_cert_receipt.json \
  --stage1-owner-receipt outputs/stack_n1/owner_receipt.json \
  --num-render-envs 1 --resolution 480x480 --renderer-variant ovrtx_pathtraced \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --out-dir outputs/stack_n1_s2 --allow-unqualified-task --execute --explicit-go
```

---

## 3. Simultaneous Bimanual Cube Sorting (`bimanual_cube_sort_v1`)

Status: `cpu_verified_only` (left sorts `RedCubeLeft -> LeftTargetPad`, right sorts `BlueCubeRight -> RightTargetPad` on a shared clock). Requires `--allow-unqualified-task`, `--plan-bundle-dir`, and explicit dual-asset args.

```bash
# Step A: Validate config + native scene on CPU
python3 scripts/so101_factory.py validate-config \
  --config configs/factory/examples/bimanual_cube_sort_n1.yaml \
  --check-native-scene --json

# Step B: Plan eligible Stage 0 bundles on CPU
python3 scripts/so101_factory.py plan \
  --config configs/factory/examples/bimanual_cube_sort_n1.yaml \
  --out-dir outputs/sort_plans --json

# Step C: Verify Stage 0 -> Stage 1 bridge on CPU
python3 scripts/so101_factory.py stage1-bridge \
  --bundle-dir outputs/sort_plans --task bimanual_cube_sort_v1 \
  --profile canonical_n1 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" --json

# Step D: Guarded live N=1 Stage 1 (owner approval required; pin BMSHA from Step C!)
export BMSHA="<BUNDLE_MANIFEST_SHA256_FROM_STEP_C>"
export CUDA_VISIBLE_DEVICES=0
python3 scripts/run_two_stage_factory.py \
  --mode stage1_only --task bimanual_cube_sort_v1 \
  --plan-bundle-dir outputs/sort_plans \
  --expected-bundle-manifest-sha256 "$BMSHA" \
  --num-cert-envs 1 --num-render-envs 1 \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --out-dir outputs/sort_n1 --allow-unqualified-task --execute --explicit-go

# Step E: Gate check & guarded live N=1 Stage 2
python3 scripts/so101_factory.py certify-gate \
  --stage1-receipt outputs/sort_n1/stage1_cert/stage1_cert_receipt.json \
  --task bimanual_cube_sort_v1 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --owner-receipt outputs/sort_n1/owner_receipt.json --json

python3 scripts/run_two_stage_factory.py \
  --mode stage2_only --task bimanual_cube_sort_v1 \
  --stage1-receipt outputs/sort_n1/stage1_cert/stage1_cert_receipt.json \
  --stage1-owner-receipt outputs/sort_n1/owner_receipt.json \
  --num-render-envs 1 --resolution 480x480 --renderer-variant ovrtx_pathtraced \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --out-dir outputs/sort_n1_s2 --allow-unqualified-task --execute --explicit-go
```

---

## 4. Closed-Loop Policy Evaluation (`eval_closed_loop.py`)

Status: `gpu_qualified` historically for canonical Diffusion/ACT recipes; requires explicit dual-asset contract for live `--execute`.

```bash
python3 scripts/eval_closed_loop.py --split dev4 --plan-only \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA"
```

---

## 5. Deformable Cloth Half-Fold (`cloth_half_fold_v0`) — **HOLD (NO LIVE RUNBOOK)**

**UNAVAILABLE in this release-only draft**: the legacy implementation is removed, leaving only refusing compatibility metadata. The following historical requirements were not overcome; there is no live CPU plan, Stage 1 or Stage 2 route for this task.
1. Legacy `cloth_folding.py` remains excluded.
2. Resolution of SO-101 pinch clearance (`0.06 rad` leaves `18.75 mm` native / `21.66 mm` Newton-ready hull gap; even `-10 deg` hard stop leaves `0.51 / 3.24 mm`, failing `hull_gap < 2*(particle_radius + shape_margin)` for `particle_radius=2 mm`).
3. Upstream Newton 1.9 / Isaac Lab 3.1 `CouplerSolver` parity (`contact_sensors == False`, `VBDSolverCfg` lags `SolverVBD` for `particle_self_contact_gap` & DAT, `NewtonOptixRenderer` lacks deformable surface support, `NewtonWarpRenderer` disables CUDA graphs when `tri_count > 0`).

---

## 6. Cooperative Two-Phase Two-Cube Stack (`cooperative_stack_native_v0`) — **UNQUALIFIED / NOT YET EXECUTED ON LIVE GPU**

Status: `unqualified` (live GPU `HOLD`). Builds `CooperativeStackSceneCfg` (`RedCube` + `BlueBaseBlock` + `Table`, `16` contact sensors), enforces strict 60 Hz two-phase turn-taking (`left` parked in Phase 1, `right` parked in Phase 2), captures immutable `MeasuredBaseSettleState` at `right_home_handoff`, and **replans Phase 2 left-arm online** from the physically measured settled `BlueBaseBlock` pose (never uses the bundle's nominal preview Phase 2 during execution). Requires `--allow-unqualified-task`, `--plan-bundle-dir`, `--expected-bundle-manifest-sha256`, and explicit dual-asset args.

```bash
# Step A: Validate config + native CooperativeStackSceneCfg on CPU
python3 scripts/so101_factory.py validate-config \
  --config configs/factory/internal_diagnostics/cooperative_stack_native_n1_hold.yaml \
  --check-native-scene --json

# Step B: Plan Stage 0 bundle on CPU (preview Phase 2 only; Phase 1 executed on live GPU)
python3 scripts/so101_factory.py plan \
  --config configs/factory/internal_diagnostics/cooperative_stack_native_n1_hold.yaml \
  --out-dir outputs/coop_native_plans --json

# Step C: Verify Stage 0 -> Stage 1 bridge & dual-asset composition on CPU
python3 scripts/so101_factory.py stage1-bridge \
  --bundle-dir outputs/coop_native_plans --task cooperative_stack_native_v0 \
  --profile canonical_n1 --require-dual-assets \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" --json

# Step D: Guarded live N=1 Stage 1 (owner approval required; pin BMSHA from Step C!)
export BMSHA="<BUNDLE_MANIFEST_SHA256_FROM_STEP_C>"
export CUDA_VISIBLE_DEVICES=0
python3 scripts/run_two_stage_factory.py \
  --mode stage1_only --task cooperative_stack_native_v0 \
  --plan-bundle-dir outputs/coop_native_plans \
  --expected-bundle-manifest-sha256 "$BMSHA" \
  --num-cert-envs 1 --num-render-envs 1 \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --out-dir outputs/coop_native_n1 --allow-unqualified-task --execute --explicit-go

# Step E: Gate check (verifies measured_base_handoff + phase2_replan) & guarded live N=1 Stage 2
python3 scripts/so101_factory.py certify-gate \
  --stage1-receipt outputs/coop_native_n1/stage1_cert/stage1_cert_receipt.json \
  --task cooperative_stack_native_v0 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --owner-receipt outputs/coop_native_n1/owner_receipt.json --json

python3 scripts/run_two_stage_factory.py \
  --mode stage2_only --task cooperative_stack_native_v0 \
  --stage1-receipt outputs/coop_native_n1/stage1_cert/stage1_cert_receipt.json \
  --stage1-owner-receipt outputs/coop_native_n1/owner_receipt.json \
  --num-render-envs 1 --resolution 480x480 --renderer-variant ovrtx_pathtraced \
  --wall-s 900 --max-total-vram-mib 16384 \
  --robot-usd-path "$PHYS" \
  --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" \
  --analytical-manifest-sha256 "$MSHA" \
  --out-dir outputs/coop_native_n1_s2 --allow-unqualified-task --execute --explicit-go
```
