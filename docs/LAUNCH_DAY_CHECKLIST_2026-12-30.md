# Dec 30 Launch-Day Checklist & 10-Demo RTX 5090 Qualification Commands

> **Private historical development record.** Only the five approved families in [REVIEW_STATUS.md](../REVIEW_STATUS.md) are the presented catalogue. Other task IDs, recipes and results below are internal diagnostics, not offered tasks or release claims.


> **STATUS: CPU-READY FOR DEC 30 FINAL QUALIFICATION · IMMUTABLE `67503f6` & `6c29f73` LIVE EVIDENCE RECORDED BELOW**
> Run **strictly** inside a clean external `git archive` checkout using copied portable licensed dual assets (`MSHA=046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69`). Every seed pool below (`971000..971099`, `972100..972899`, `990101`) is verified disjoint from all reserved clean100/dev/eval/recovery/holdout pools.
>
> **Immutable Live Evidence Snapshot (scoped to archived commits, NOT the new causal-36D Stage 2 gate on `rc/dec30-public-release-v1` HEAD):**
> - **Sealed `67503f6`:** `cube_handover_v1` P1 `1/1` (`823` frames, all 5 adapters), P2A `N=1` 4-cat `4/4` (`3,618` frames) & `N=4` `4/4` (`3,625` frames, `inter_env_checks=36`, `min_inter_env_mae=0.413`), P3 `N=4` `10/10` (`8,237` frames), `cube_stack_v1` `1/1` (`346` frames), `bimanual_cube_sort_v1` `1/1` (`364` frames), `cube_stack_v1` nominal repeats `10/10` (`N=2` cert / `N=1` render, `3,460` frames, S2 `3753281c53b4bcbe0b1d999f970cbe6e60d22f6d32b41e4389fcf247b9677e10`, CPU verify ok). `N=4` stack `MAE 0.249` HOLD is **inconclusive** (all action arrays identical — preserve guard; needs distinct lane/camera perturbation challenge + future render-only rebind). Randomized sort `0/10` invalid reset (external diagnostics).
> - **Sealed `6c29f73`:** repaired `cooperative_stack_native_v0` seed `972400` `1/1` (`981` frames, causal verify ok; S1 `7b5fc635acead57eccdda614be233e560a31c285ee329cd1b7e1fc8459ef4f51`, S2 `33d5d0816a800bc7d0ee31ed5887ed539dfa4274435a41f0642cd59a4214531c`). `multicolor_cube_sort_v1` `0/1` invalid reset (external diagnostics; keep `experimental / HOLD`).
> - **Open live gate for new RC:** re-run a changing-control Stage 1→2 export under the strengthened `verify_stage2_causal_36d_export(...)` gate (`reset_held_target_12` + post-guard `applied_targets_12`) to attach a fresh `stage2_causal_36d_receipt.json` before claiming new 36D qualification.

## 0. Narrow Fallback Decision Gate (Protect Dec 30 Ship Date!)

- **Primary RC:** `rc/dec30-public-release-v1` (includes reporting P0 fixes + retained hard bimanual tasks + ACT Adaptive 1.792M recipe/evidence + staged HF cards + cloud walkthrough + corrective tutorial + release audit CLI).
- **Narrow Fallback First Release:** If new tasks hit live physics blockers on Dec 30, ship **Tier 1 `cube_handover_v1` only** (either from `rc/dec30-public-release-v1` with unvalidated tasks labeled `experimental / CPU-only / live GPU HOLD`, OR from the minimal reporting-fix RC `fix/stage1-stage2-reporting-p0-rc-v2` commit `157dd7d3609217b3c51ac6ba80ba92f24e0a9017`). Do **NOT** delay the first release waiting for GR00T/Pi trainers (separate future benchmark repo), DAgger, or cloth deformables.

## 1. Exact 10-Demo Qualification Matrix (Fresh Disjoint Seeds)

| Tier | Task ID | Fresh Seeds (`10` accepted target) | Initial Gate | Live Caps |
|---|---|---|---|---|
| **Gate 0** | `cube_handover_v1` (`N=1` P0-fix confirmation) | `990101` | Must pass before 10-demo | `--wall-s 900 --max-total-vram-mib 16384` |
| **Tier 1** | **`cube_handover_v1`** (out-of-box baseline) | `972100..972109` | Run `N=4` → `N=8` → `N=16` (`--quota-tight`) | `--wall-s 900 --max-total-vram-mib 24576` |
| **Tier 2A** | `cube_stack_v1` | `972200..972209` | `--allow-unqualified-task`, pinned `BMSHA` | `--wall-s 900 --max-total-vram-mib 16384` |
| **Tier 2B** | `bimanual_cube_sort_v1` | `972300..972309` | `--allow-unqualified-task`, pinned `BMSHA` | `--wall-s 900 --max-total-vram-mib 16384` |
| **Tier 2C** | `cooperative_stack_native_v0` | `972400..972409` | Only after Tier 2A passes | `--wall-s 900 --max-total-vram-mib 16384` |
| **Tier 3A** | `multicolor_cube_sort_v1` (hard) | `972500..972509` | `N=1` first → 10-demo if pass | `--wall-s 900 --max-total-vram-mib 16384` |
| **Tier 3B** | `cooperative_stack_bimanual_v1` (hard) | `972600..972609` | `N=1` first → 10-demo if pass | `--wall-s 900 --max-total-vram-mib 16384` |
| **HOLD** | `bimanual_cloth_fold_v1`, `cloth_half_fold_v0`, `cooperative_stack_cpu_v0`, DAgger | — | **DO NOT RUN LIVE** | Pinch/CouplerSolver/license/DAgger HOLD |

## 2. Copy-Paste Setup & 10-Demo Commands

```bash
export WORK_ROOT="<WORK_ROOT>"
export OUT_ROOT="$WORK_ROOT/dec30_qual"
export SIM_PY="<SIM_PY>"
export RC_REF="rc/dec30-public-release-v1"
mkdir -p "$WORK_ROOT/dec30_rc" "$OUT_ROOT"

git -C "<STAGING_REPO>" archive "$RC_REF" | tar -x -C "$WORK_ROOT/dec30_rc"
cd "$WORK_ROOT/dec30_rc"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
export PHYS="$WORK_ROOT/portable_dual_assets/source_physx_native_hulls_GEOMETRY_ONLY.usd"
export ANA="$WORK_ROOT/portable_dual_assets/camera_equipped/robotstudio_camera.usda"
export MAN="$WORK_ROOT/portable_dual_assets/camera_equipped/portable_manifest.json"
export MSHA="046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69"

# CPU preflight
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/audit_release_readiness.py --json
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py doctor \
  --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA"

# Tier 1: cube_handover_v1 10-demo (first confirm N=1 seed 990101 per RTX5090_QUALIFICATION_RUNBOOK.md!)
# Note: --allow-unqualified-task is required for the N=4 scaling rung; canonical_n1 uses N=1.
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py \
  --mode stage1_only --task cube_handover_v1 \
  --categories cat1_normal --count-per-category 10 --seed-base 972100 \
  --quota-tight --quota-per-category 10 \
  --cpu-workers 2 --num-cert-envs 4 --num-render-envs 4 \
  --wall-s 900 --max-total-vram-mib 24576 --allow-unqualified-task \
  --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
  --out-dir "$OUT_ROOT/t1_handover_10_s1" --execute --explicit-go

# Helper for Tier 2 & Tier 3 task-aware 10-demo guarded runs (N=1 first; set COUNT=10 once N=1 passes!)
run_task_demos() {
  local TASK="$1" SEED="$2" COUNT="$3" TAG="$4"
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py init-config \
    --task "$TASK" --profile canonical_n1 --seed-base "$SEED" --count "$COUNT" \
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
    --plan-bundle-dir "$OUT_ROOT/${TAG}_plans" --expected-bundle-manifest-sha256 "$BMSHA" \
    --num-cert-envs 1 --num-render-envs 1 --wall-s 900 --max-total-vram-mib 16384 \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --out-dir "$OUT_ROOT/${TAG}_s1" --allow-unqualified-task --execute --explicit-go
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py certify-gate \
    --stage1-receipt "$OUT_ROOT/${TAG}_s1/stage1_cert/stage1_cert_receipt.json" \
    --task "$TASK" --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --owner-receipt "$OUT_ROOT/${TAG}_s1/owner_receipt.json" --json | tee "$OUT_ROOT/${TAG}_gate.json"
  local S1_SHA S1_RR
  S1_SHA=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt_sha256"])' "$OUT_ROOT/${TAG}_gate.json")
  S1_RR=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["provenance"]["run_request_digest"])' "$OUT_ROOT/${TAG}_gate.json")
  CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py \
    --mode stage2_only --task "$TASK" \
    --stage1-receipt "$OUT_ROOT/${TAG}_s1/stage1_cert/stage1_cert_receipt.json" \
    --stage1-owner-receipt "$OUT_ROOT/${TAG}_s1/owner_receipt.json" \
    --expected-stage1-receipt-sha256 "$S1_SHA" --expected-stage1-run-request-digest "$S1_RR" \
    --num-render-envs 1 --resolution 480x480 --renderer-variant ovrtx_pathtraced \
    --wall-s 900 --max-total-vram-mib 16384 \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --out-dir "$OUT_ROOT/${TAG}_s2" --allow-unqualified-task --execute --explicit-go
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/verify_dataset.py \
    --dataset-dir "$OUT_ROOT/${TAG}_s2/dataset/lerobot_v3_dataset" --require-causal-36d
}

# Tier 2 (run COUNT=1 first, then COUNT=10 on fresh dirs):
# run_task_demos cube_stack_v1 972200 10 t2a_stack
# run_task_demos bimanual_cube_sort_v1 972300 10 t2b_sort
# run_task_demos cooperative_stack_native_v0 972400 10 t2c_coop_native
# Tier 3 hard bimanual (COUNT=1 first, then COUNT=10):
# run_task_demos multicolor_cube_sort_v1 972500 10 t3a_multicolor
# run_task_demos cooperative_stack_bimanual_v1 972600 10 t3b_coop_bimanual
```

## 3. Owner Pre-Publish & LinkedIn Fact-Check Gate

- [x] **Owner selected Apache 2.0 original-source license in the separate release draft**. Public approval and external rights remain separate.
- [ ] **Legacy `cloth_folding.py` (`550056d`)** decision: confirm ownership rights OR remove file before public push (clean-room `bimanual_cloth_fold_v1` is separate).
- [ ] **Inherited 11-commit v1 history** decision accepted (contains legacy `/home/<user>/...` strings; no rewrite executed).
- [ ] **Right-arm tabletop grasp repair & USD physics-material note (CPU verified, live GPU re-qualification required):** Live OVPhysX `p2c`/`p2d` on `cooperative_stack_native_v0` seed `990500` (receipt `7e0ba4a8df5dbe321a2c1564ed0a36f2cbadf955e12af2b8fddc4dc859649903`, `0/1`) proved `RIGHT_GRASP_TIGHT_RAD = 0.3710 rad` is tuned for mid-air lateral H1 handover (`cube_handover_v1`), collapsing to `τ≈0.0447 Nm` on top-down tabletop pickup — compounded by `source_physx_native_hulls_GEOMETRY_ONLY.usd` having 0 explicit `material:binding:physics` bindings (`JawPadMaterial` `μ=0.90` unbound -> default robot `μ=0.50`, `μ_eff≈0.70`, capping `0.3710 rad` lift near `~0.59 N` < `70 g` `0.6867 N`). This RC introduces `TABLETOP_CUBE_GRASP_CLOSED_RAD = 0.3480 rad` for top-down tabletop pickups across both arms while preserving `0.3710 rad` strictly for `cube_handover_v1` and L->R mid-air H1 handover, and adds non-gating `max_base_z_m`/`max_right_pad_force_n` observability to `CooperativeStackTaskEvaluator.summary()`. No proprietary USD was modified or redistributed; re-verify `cooperative_stack_native_v0` and all right-arm tabletop tasks live on Dec 30.
- [ ] **Measured Dec 30 10-demo receipts logged** via `scripts/so101_factory.py ledger record` & `export-report` (keep any failures verbatim!).
- [ ] **HF dataset & model cards** (`docs/hf_cards/*`) updated with real published repo IDs ONLY after manual owner upload; verify zero private paths or invented links.
- [ ] **Bounded async ffmpeg parity sweep (Dec 30, no renderer swap):** replay identical certified Stage 1 tape through Stage 2 with `--encode-queue-depth 0` vs `2` vs `4`, checking exact `3×480×480` decoded RGB/frame/timestamp/`q` parity and comparing full wall/VRAM/accepted demos/min. Stage 1 refill only after `N=1`/`N=4`/`N=16` physical parity. See [GENERATOR_AND_RENDER_COMPARISON.md](GENERATOR_AND_RENDER_COMPARISON.md).
- [ ] **LinkedIn post honesty check:** label every score **SIMULATION ONLY**, distinguish `gpu_qualified` (`cube_handover_v1`) from `cpu_verified_only` / `unqualified (HOLD)` tasks, report exact exposure (`1.792M` draws for both Diffusion 28K `28/40` and ACT Adaptive v2 `20/40` RW / `18/40` strict, plus preserved legacy ACT `0/40`), keep GR00T/Pi trainers out of scope, and make zero universal/fastest/sim-to-real claims.
