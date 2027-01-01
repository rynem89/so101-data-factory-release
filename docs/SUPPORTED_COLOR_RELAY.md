# Same-color sorting: supported cross-arm relay

> **Status (`v1.0.x`):** There are two routes for `multicolor_cube_sort_v1` (`sorting`):
> 1. **Supported multi-seed route (`scripts/factory.py generate --task sorting --count 10 --render ...`):** Live RTX 5090 verified **`6/10` Stage-1 certified & Stage-2 OVRTX rendered/exported (`11,863` frames)** — Stage-1 receipt SHA `9943207fe3f65e5df87051ffe860bce7ffa6a06d3f8137fc2a28ad29d8e2266d`, Stage-2 dataset manifest SHA `47c4f5f628d8cba16db4ffb5d6e858abd4f58674742c08100d8c3222739217f2`, peak VRAM `12,013 MiB`, `35.95 GiB` min free RAM, zero guard weakening. **Data generation/export only** — no closed-loop learned-policy benchmark exists yet for `sorting` (closed-loop benchmarks are `handover`-only).
> 2. **Historical exact-seed source reproduction route (seeds `993826` and `996800`):** Preserved below verbatim with its original pinned proof hashes.

The three colored target cubes must be placed on the corresponding colored platforms. This is one task (`multicolor_cube_sort_v1`), not an extra benchmark or a single-arm shortcut. The task prompt is `Match colors: Red->Center, Blue->Right, Green->Left` for the reproduced randomized seed 993826. The assignment controls actual simulator material colors per job. Yellow/four-color mode is not part of this approved task. Each episode still has the original distractors. Red and Blue are sorted concurrently by the two arms; Green begins in right workspace, is physically lifted by the right arm, placed on the uncolored table support, then genuinely repicked by the left arm and placed on Green's platform. Both arms retreat. This is a *supported table relay*, not a mid-air handover; these outcomes are never interchangeable.

## Evidence and limits

The separately reviewed native V8 experiment executed 1,830 controls at 20 Hz and accepted 1/1 exact seed. All three correct platform placements, no wrong bins/distractor violations/collisions/physical guards. Source raw retained donor substeps: 1,563; stationary support window: 31 consecutive 60 Hz frames, approximately 0.4905 N table support with neither gripper touching; the native receiver flag was genuine. The V8 Stage1 certificate SHA-256 is `5294451e9db5db2546f12ee051bec34ad105aac329022cac0ceca5040a07332c`, receipt `021a5805e064b8ecfdb28f93b39753e99cf1e5bed4f13fa65b3f7c5f72fc081c`. This is a single simulated Stage1 demonstration, not a multi-seed success estimate, learned policy or real-robot result. The older V8 trace did not archive raw receiver-force streak; its actual video is diagnostic measured-state replay, not a qualified Stage2 dataset. The integrated source repeated exact seed 993826 with strict 1/1, 1,830 controls, 1,563 donor substeps, 31 station support frames and 1,437 receiver substeps. The first 18 consecutive raw receiver lift frames at 60 Hz spanned 75.9833–76.2667 s, with minimum left pad force 3.038 N, zero right pad force, and minimum Green lift height 60.733 mm. The newly reviewed exact raw source passed standard native Stage2 on 30 December 2026: one 1,830-row LeRobot v3 demonstration, three 480×480 20 fps videos of 1,830 frames each, all 9/9 payload hashes verified, zero measured q/object readback error and zero causal action leakage over 1,591 informative rows. Stage2 owner cleanly released. This is a source-specific simulator demonstration export, not proof of generalized randomization or a learned-policy success rate. Do not reuse older position-only sorting scores or relabel historical mid-air handovers as this supported-relay benchmark.

## Reproduce the original exact approved source route

The original reference route intentionally admits exact seed 993826 and the immutable externally supplied V8 parent plan bundle (manifest SHA-256 `3757337b83d381c9ad6a4f1c0898425090e618101126591b761e100a0d27cabe`). A separate authorized reference certificate is required for the conservative measured dynamic-retention envelope (SHA-256 `138ac0fd7a4f319767eceb97a602d2534583e30fc4cfc1f0a9494e8ba38e06b7`); this source has 20 Hz measurements, not source proof of 60 Hz forces. Actual continuous native 60 Hz q/qd, torque, separate pads, pose, temporal and relative-retention checks remain mandatory. The reference and exact plan files are not distributed in this source snapshot. Set paths locally to authorized source material and your calibrated dual robot assets. No network downloads, dataset export or secret dependencies are required by this option.

From the repository root, with the project's qualified Python environment activated, replace the five example paths below with your **authorized local files**. The physical USD is the cooked native collision asset; the analytical USD and its manifest are the separate calibrated authored assets. For this exact reproduction, the manifest hash is pinned to the source used by V8. Do not substitute asset files, the plan bundle, or reference certificate. Leave the output directories fresh.

```bash
V8_BUNDLE=/path/to/authorized/v8-plan-bundle
RETENTION_REFERENCE=/path/to/authorized/hard3-reference-cert.npz
PHYSICAL_USD=/path/to/calibrated/physical-robot.usd
ANALYTICAL_USD=/path/to/calibrated/analytical-robot.usda
ANALYTICAL_MANIFEST=/path/to/calibrated/portable-manifest.json
PLAN_RUN=outputs/my-supported-sort-plan
S1_RUN=outputs/my-supported-sort-stage1
mkdir -p outputs

test -d "$V8_BUNDLE" && test -f "$RETENTION_REFERENCE" &&   test -f "$PHYSICAL_USD" && test -f "$ANALYTICAL_USD" &&   test -f "$ANALYTICAL_MANIFEST"

COMMON_ARGS=(
  --task multicolor_cube_sort_v1
  --plan-bundle-dir "$V8_BUNDLE"
  --expected-bundle-manifest-sha256 3757337b83d381c9ad6a4f1c0898425090e618101126591b761e100a0d27cabe
  --supported-sort-relay-reference-cert "$RETENTION_REFERENCE"
  --environment-profile m16_hybrid_legacy_overhead_v1
  --arm-layout tabletop_parallel_v1
  --home-pose folded_home_v1
  --renderer-variant ovrtx_pathtraced --resolution 480x480
  --num-cert-envs 1 --num-render-envs 1 --cpu-workers 1
  --robot-usd-path "$PHYSICAL_USD"
  --analytical-usd-path "$ANALYTICAL_USD"
  --analytical-manifest-path "$ANALYTICAL_MANIFEST"
  --analytical-manifest-sha256 046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69
  --device cuda:0 --max-total-vram-mib 16384 --max-idle-vram-mib 5120
  --min-admission-ram-gib 24 --hard-min-ram-gib 20 --wall-s 420
)

# CPU-only verification: exactly one case, seed 993826; no GPU or simulator run.
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1   python -B scripts/run_two_stage_factory.py --mode plan_only   "${COMMON_ARGS[@]}" --out-dir "$PLAN_RUN"
```

Only once the source gate passes, the exact integrated route has been independently reviewed for one native diagnostic, and the canonical GPU owner admits a fresh run, use the **same shell** so the variables above remain set:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1   python -B scripts/run_two_stage_factory.py --mode stage1_only   "${COMMON_ARGS[@]}" --out-dir "$S1_RUN"   --execute --explicit-go --allow-unqualified-task
```

This is a bounded Stage1 qualification of the source-integrated route, not permission to run Stage2. `--allow-unqualified-task` admits the exact guarded *qualification attempt*; it is not a claim of full task or dataset qualification. No general claim is made for new seeds or arbitrary layouts; other generated same-color plans are CPU previews except for a second independently reviewed source described below. The legacy mid-air flag remains distinguishable internally. Live sorting without its explicit Stage1 reference, or without exact independently reviewed Stage2 source proof, is refused. Full mode remains refused. Stage2 admission deliberately pins specific independently reviewed source receipts and rejects even a new successful repeat until its own raw proof and hash lineage are separately reviewed.

## Render and export the independently reviewed exact source

For this original source, only the immutable reviewed integrated Stage1 receipt is admitted to the Stage2 adapter. The earlier V8 visual-only receipt is rejected, despite matching NPZ bytes, because its raw receiver-force history is absent. No Stage1 physics is rerun. Use authorized external files only, preserving the receipt's actual source paths and original owner/worker/asset lineage. The independent source proof JSON has this exact schema and reviewed hashes:

```json
{
  "schema": "supported_color_relay_source_proof_v1",
  "receipt": "/path/to/reviewed/stage1_cert/stage1_cert_receipt.json",
  "owner": "/path/to/reviewed/owner_receipt.json",
  "trace": "/path/to/reviewed/stage1_cert/measured_supported_color_relay_trace.json",
  "receipt_sha256": "2c0de8ffbaeb1c0be1b5e2d152746e29a591de7a399425c7f26a38fdee822fc0",
  "owner_sha256": "7ac676eda679101d48dbcc033c562e30242efe226565c2d845186e14616bfcce",
  "trace_sha256": "d6c1e1e161363f1ae7cfa554ad6263e8e4cf8b731a9bb856f9bec5086ce08cd3",
  "cert_sha256": "5294451e9db5db2546f12ee051bec34ad105aac329022cac0ceca5040a07332c"
}
```

A newly generated receipt cannot be substituted for either exact reviewed source, nor can the original absolute paths in these historical provenance files be rewritten to force admission. The external source evidence is not bundled. If you have the reviewed source and original calibrated assets, use the same asset variables from above:

```bash
REVIEWED_PROOF=/path/to/reviewed/source-proof.json
REVIEWED_RECEIPT=/path/to/reviewed/stage1_cert/stage1_cert_receipt.json
REVIEWED_OWNER=/path/to/reviewed/owner_receipt.json
PROOF_SHA=$(sha256sum "$REVIEWED_PROOF" | cut -d ' ' -f1)
S2_RUN=outputs/my-supported-sort-stage2
S2_ARGS=(
  --mode stage2_only --task multicolor_cube_sort_v1
  --supported-source-proof "$REVIEWED_PROOF"
  --expected-supported-source-proof-sha256 "$PROOF_SHA"
  --stage1-receipt "$REVIEWED_RECEIPT" --stage1-owner-receipt "$REVIEWED_OWNER"
  --expected-stage1-receipt-sha256 2c0de8ffbaeb1c0be1b5e2d152746e29a591de7a399425c7f26a38fdee822fc0
  --expected-stage1-run-request-digest 66f8ef4f71115ffde8ba64ee35e7c3aa8d135315acbf1b1a163add026fa386d8
  --environment-profile m16_hybrid_legacy_overhead_v1
  --arm-layout tabletop_parallel_v1 --home-pose folded_home_v1
  --renderer-variant ovrtx_pathtraced --resolution 480x480
  --num-cert-envs 1 --num-render-envs 1 --cpu-workers 1
  --robot-usd-path "$PHYSICAL_USD" --analytical-usd-path "$ANALYTICAL_USD"
  --analytical-manifest-path "$ANALYTICAL_MANIFEST"
  --analytical-manifest-sha256 046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69
  --device cuda:0 --max-total-vram-mib 16384 --max-idle-vram-mib 5120
  --min-admission-ram-gib 24 --hard-min-ram-gib 20 --wall-s 420 --out-dir "$S2_RUN"
)
# CPU preview must report strict, dual-asset and render gates PASS.
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src" python -B scripts/run_two_stage_factory.py "${S2_ARGS[@]}"
# Once the exact review and exclusive owner admission pass:
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src" python -B scripts/run_two_stage_factory.py "${S2_ARGS[@]}" --execute --explicit-go --allow-unqualified-task
```

The actual export manifest SHA-256 is `02201cc3e68ada0291b24cdfc1e4574dbfea2afc56251bcd3c5738dad22d9610`; causal audit `0c624ff86696e17be0c5792bff7f32aafbe3339d1135df2eb6c21a2a744374a3`; owner `f8eba87a1afb919e8ae2c54e37c99281d9ac2634476e5de4bd7b3bb566711750`. Export metadata explicitly reports `supported_cross_arm_relay_verified=true`, `cross_arm_handover_verified=false`, and the actual matching-colors prompt. These are not interchangeable with historical mid-air sorting metrics.

The compared policy strict/RW metrics defined elsewhere in the repository are unchanged. Sorting proof and physical data generation are separate from policy evaluation results.


## Second independently reviewed randomized source: seed 996800

A separate fresh supervisor-owned Stage1 attempt passed **1/1**, 1,799 controls at 20 Hz, with the same fixed color mapping, a distinct randomized cube/clutter layout and genuine supported Green R→L transfer. Source receipt SHA-256 `86db69b9c5dfdb813cdf8f4b5cd688baba31753c2eff6551327a9cbb323f9ec2`, certificate SHA-256 `fce5e6c3be3dd290e3c9ce685324c33f118d727bfd9c989908b39e5e3ecbe268`. Actual owner reaped and released cleanly. All 5,397 physical checks for torque and contact closure passed; all target cubes matched actual native shader platform colors; zero collision, distractor or wrong-bin violations, and 3.083 s final home dwell.

The existing native planner generated the fresh deterministic bundle (`multicolor_cross_arm_ik_v1`, seed 996800, `randomized`, fixed assignment). Its lifted-Green event at control index 546 defines the 547-control prefix; the donor retention/station/receiver phases use measured native feedback, not replayed later midair commands. The original seed 993826 path remains unchanged. Only the two reviewed plan file/manifest hashes are admitted, not all seeds or arbitrary color assignments. CPU planning can produce additional proposed routes, but each needs separate review and physically guarded qualification.

The new raw trace contains 1,482 actual donor substeps and 31 consecutive stationary station samples. Independent reconstruction of all donor raw relative poses had zero numerical difference, minimum right pad force 3.130 N, left pad force zero, max relative drift 0.171 mm; the receiver had 1,488 raw substeps, with 18 consecutive verified lifted samples at 73.433–73.717 s, left pad min 3.105 N, right zero and height min 60.701 mm. No physical threshold was changed. The Stage2 gate accepts only the following second exact externally supplied proof; it cannot be constructed by simply claiming success for a new seed:

| Proof identity | SHA-256 |
|---|---|
| Stage1 receipt | `86db69b9c5dfdb813cdf8f4b5cd688baba31753c2eff6551327a9cbb323f9ec2` |
| Owner receipt | `dc2031299dd02345e9cd4a12a752c846562db3a2661de3b3d0170a0de7642032` |
| Raw native trace | `2d9224286952be2f93c19fb2736523be85f7af3dfb1011879ef150f8fb9ce1bf` |
| Certificate | `fce5e6c3be3dd290e3c9ce685324c33f118d727bfd9c989908b39e5e3ecbe268` |
| Source plan manifest (canonical digest) | `9f545e6133ac12ce83d9275062353e2ef3cb0e2006c830dbcb5cbe3b291dfc0f` |
| Original run request digest | `a4d909293d5fec163e086684d667c4624d851b2d36a4781f9374bf05a7b1b580` |

Use the same original command structure, changing the exact authorized external plan bundle, plan manifest digest, and fresh output. For Stage2, supply the independently reviewed proof with the eight keys from the original schema (schema, receipt, owner, trace, and four SHA-256 keys) and these exact four hashes, the corresponding actual receipt/owner/raw trace paths, expected receipt digest, and run-request digest. The factory verifies lineage, native raw donor/station/receiver, actual shader and per-cube outcome, torque/contact counts, source file identity, and time/action/q/qd causal data before render admission. A new certificate or edited proof is not interchangeable with either reviewed source.

The second source passed standard native Stage2 replay and export, producing **one 1,799-row LeRobot v3 episode**, with all three synchronized 480×480, 20 fps videos each containing 1,799 frames, all nine payload hashes and zero q/object readback error. The causal audit verified 1,560 informative rows and zero leaks. Stage2 owner cleanly reaped and released. Actual export manifest SHA-256 `0be1525d90e83daef8dc0c61896925933b625274ee4bc8a71f46ea0fbdd7bca2`, causal audit `e74f7908d657a7621ff88d0a0f5ce455fe2a6a65e3f3291fd886f70de86c5a2b`, owner `84c217d0dce559653893676b969e5400ea8fd53c823a0aacb24d9adf604eabd3`. Combined reviewed sources 993826 + 996800: **2/2 strict simulated physical certifications, 2 separate native exports, 3,629 demonstration rows**. This is not a statistical estimate or proof of general color assignment/relay direction. No private source tape, data or asset is distributed by this addition.
