# Evaluation Protocol, Guards & Verified Simulation Results

> [← Back to README](../README.md) · [Eval Studio v3](EVAL_STUDIO.md) · [Quickstart](QUICKSTART.md) · [Training Recipes](TRAINING_RECIPES.md) · [Reproducibility](REPRODUCIBILITY.md)
>
> **SIMULATION ONLY.** Every result below comes from closed-loop Isaac Lab 3.1.0 (`ov_physx` + `ovrtx_pathtraced`) simulation. No physical robot results are claimed.

## Exact Metric Definitions (`dual_st900_st1050_rw1650_v2`)

Executed in parallel waves (`factory_exact`: `N=16` tiled `4×4` worlds, `settle_ticks=12`, `render_warmup_frames=8`, `render_every_tick=True`, `taa_flush_renders=0`, `inference_micro_batch=1`, padded/finished lanes held at `folded_home_v1`).

### Reset Verification (Prerequisite for All Metrics)
Checked after 12 settle ticks at 60 Hz: cube position error `<= 0.1 mm`, orientation error `<= 0.1°`, `max(|q[:,:5] - q_home|) <= 1.0°`, `||cube_v|| <= 0.025 m/s`, `||cube_w|| <= 0.1 rad/s`, `max(|qd|) <= 0.025 rad/s`, pads `< 0.05 N`, table normal force `0.3 < F_table < 0.7 N`.

### Stage Predicates (60 Hz Physics Substeps)
- **Pickup & Lift:** `cube_z >= 0.06 m` AND left bilateral grasp `min(left_pads) >= 0.05 N` continuously for **180 substeps (3.0 s)**.
- **Handover:** `lift` AND `cube_z >= 0.15 m` AND right bilateral grasp `min(right_pads) >= 0.05 N` AND left released `max(left_pads) < 0.05 N` continuously for **180 substeps (3.0 s)**.
- **Bin containment:** all 8 corners of the 4 cm cube within `x ∈ [0.27, 0.41] m`, `y ∈ [-0.11, 0.03] m`, `z_min >= 0.009 m`, `z_max <= 0.085 m`.
- **Resting in bin:** contained AND `0.3 < F_bin_floor < 0.7 N` AND `||v|| < 0.01 m/s` AND `||w|| < 0.1 rad/s` AND `max(pads) < 0.05 N`.
- **Arms retreated:** `max(|q[:,:5] - q_home_2x5|) < 3.0°` (`0.05236 rad`).

### Primary vs Secondary Metrics

**How to read the scores (simulation only).** **Strict1050:** complete left pickup/lift and mid-air handover (each 3 s of verified grasp support), clean basket release and both arms back within 3° of home while the cube remains resting in the basket for 3 continuous seconds, within **1,050 control ticks (52.5 s)**. In-jaw slip **>5 mm or >10°** during the monitored sole-support grasp fails strict. **Strict900:** the same criteria by **900 ticks (45 s)**. **Relaxed / RW+retreat:** the same lift and handover, final clean basket placement (at least 0.5 s stable settle), and 3 s of simultaneous basket rest + both arms home, within **1,650 ticks (82.5 s)**. It records that slip without failing solely for slip; **torque, forbidden contact, distractor, camera, joint/speed and actual drop safeguards remain active**. The strict verdict freezes at its first success/failure/deadline; where safe, the same rollout continues for RW. **RW Basket** is the full RW basket pass without requiring retreat, not the basket-stage flag alone. Neither metric is physical-robot performance.

| Metric | Horizon | Slip Rule | Retreat / Settle Rule | Role |
|---|---|---|---|---|
| **`RW1650` Basket** | `1650` steps (82.5 s) | Logs slip (`>5 mm / >10°`) without instant kill | Valid reset, lift, handover, clean stable basket settle (30 physics ticks = 0.5 s), final contained and no pad contact, zero hard guard failures; no retreat requirement | **Headline Primary Task Completion (SIM)** |
| **`RW1650+retreat` (Retreat-Inclusive) (`RW+retreat`)** | `1650` steps (82.5 s) | Same | Full RW basket pass **AND** 180 consecutive physics ticks (3.0 s) with resting cube and both arms home, zero hard guard failures | Secondary Bonus |
| **`strict1050`** | `1050` steps (52.5 s) | Fails on `stable_grasp_slip` (`>5 mm` or `>10°` under sole support) | `resting_in_bin` AND `arms_retreated` continuously for **180 ticks (3.0 s)** | **Strict Safety/Retreat** |
| **`strict900`** | `900` steps (45.0 s) | Same as `strict1050` | Same as `strict1050` completed by step 900 | Secondary speed crosscheck |

> **Exact Prompt Contract (Both Prompts Explicitly Include Returning Arms Home):**
> - **ACT & Diffusion:** RGB + measured `q12` only (no text prompt).
> - **On-disk `meta/tasks.parquet` (`Clean100` & `DEFAULT_CLEAN100_PROMPT`, consumed directly by SmolVLA):** `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."`
> - **Runtime model-input override (Cosmos3-Edge & X-VLA `native.PROMPT`, UTF-8 SHA-256 `5ee9de4aefe50a3f608e40c91f0d24c0f903e49821121114b6aba035435c451f`):** `"Pick up the red cube with the left arm and hand it over in mid-air to the right arm. Return the left arm to its home pose while the right arm moves the red cube above the basket. Place the red cube in the basket by releasing it, then return the right arm to its home pose. Leave all other objects undisturbed."` (replaces the shorter dataset string at the model/server input only).

### Hard Safety Guards (Stop the Lane; Fail Active Strict and RW)
1. **Torque Guard (`3.35 Nm`):** Pre-step `|gravity| > 3.35 Nm` or `|kp*(q_tgt - q) - kd*qd + grav| > 3.35 Nm` (`kp=17.8, kd=0.60`), plus computed-vs-applied check (`|computed - applied| > 1e-6 Nm`). Failed lanes hold `q_cur` with zero feedforward.
2. **Forbidden Contacts (`>= 0.05 N`):** Any non-allowed link/object contact pair.
3. **Distractor Contact (2 checks):** Pose displacement `> 15.0 mm` or tilt `> 20.0°` **plus** 15-sensor vector closure (`dist_closure_<binding>`, tolerance `1e-4 + 1e-5 * (covered_scale + dist_scale)`). Closed residual = policy failure (`distractor_contact:<primary>`); unclosed residual = fail-closed `ContactTelemetryInvalidError` (exit 4, not a policy failure).
4. **Wrist Camera Clearance Clip:** Housing AABB Z-clearance above table `< 15.0 mm`.
5. **Carried-Object Environment Contact / Drop:** Post-lift env contact `>= 0.05 N` outside clean bin release, or falling off the table (`cube_z < -0.02 m`) fails both evaluators. The separate native solver retention guard also detects an abrupt elevated bilateral grasp loss (`>25 mm` between samples from `z >= 45 mm` with pads effectively zero) when explicitly enabled; do not infer it was an additional policy-evaluation predicate from the helper alone.

---

## Verified Diffusion `locked40` Results (`clean100`, `H=8`, `n_obs=2`, `flow_seed=0`)

Simulation task-success summary: [results/diffusion_clean100_verified.json](../results/diffusion_clean100_verified.json). Diffusion D28 was selected across these reused 40 seeds (not a blind final holdout). Same 100 demos as ACT; D28 exposure is `B64 × 28,000 = 1,792,000` eligible anchors (`~21.90` passes over `81,827` anchors).

**Strict vs relaxed (SIM):** strict1050 requires the full pickup→handover→clean basket placement→both-arms-home task (3 s each of verified lift/handover support), including 3 s resting-at-home dwell, within 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. Strict900 uses the same criteria by 45 s. Relaxed **RW+retreat** allows the same task up to 82.5 s with logged slip (not an automatic failure) but still requires clean 0.5 s basket settle, 3 s simultaneous resting cube + both arms home, and all physical safeguards. RW Basket is a separate full basket pass without mandatory retreat. Same closed-loop rollout, strict frozen while RW can continue safely; no hardware claim.

| Checkpoint | **`RW1650` Basket (Primary)** | `RW1650+retreat` (Nom / Rnd) | Strict1050 (Nom / Rnd) | Strict900 (Nom / Rnd) | Receipt SHA-256 (prefix) |
| --- | ---: | ---: | ---: | ---: | --- |
| **28K EMA (`retry1`)** | **28/40** | 28/40 (17/11) | **28/40** (17/11) | **25/40** (15/10) | `825f96b8c99d2b4f` |
| **32K EMA** | **27/40** | 27/40 (15/12) | 25/40 (15/10) | 22/40 (15/7) | `4b5bddcb9e1e463b` |
| **16K EMA** | **26/40** | 26/40 (16/10) | 25/40 (15/10) | 21/40 (12/9) | `f62fbbc8d668c86e` |
| **12.5K EMA** | **24/40** | 24/40 (14/10) | 21/40 (11/10) | 19/40 (9/10) | `444ec262671ec44b` |


### Paired `strict1050` Transitions
- **28K vs 16K:** `22` both pass, `9` neither, **+6 gained** (`5008, 5009, 5015, 5108, 5115, 5119`), **−3 lost** (`5000, 5107, 5118`).
- **32K vs 28K:** `22` both pass, `9` neither, **+3 gained** (`5000, 5107, 5114`), **−6 lost** (`5008, 5009, 5010, 5103, 5106, 5109`).
- **28K vs 12.5K:** `18` both pass, `9` neither, **+10 gained**, **−3 lost**.

### Phase & Failure Mode Breakdown (`locked40`)
- Pickup/lift climbs rapidly from `28/40` (12.5K) to **`37/40`** (16K and 28K), while torque guards drop from `7` → `2` and distractor contacts drop from `2` → `0`.
- Remaining Diffusion 28K strict failures (`12/40`): **`7` `stable_grasp_slip`**, `2` `torque_guard` (`5102, 5117`), `1` `carried_object_env_contact` (`5111`), `2` `timeout` (`5104, 5113`). Notice **9 of 12** failures happen **after** certified pickup/lift — receiver approach brushing / carry-grasp slip during handover is the primary bottleneck.

## Verified Diffusion `dev8` Results (`961100..961103` nom + `961000..961003` rnd)

**Strict vs relaxed (SIM):** strict1050 requires the full pickup→handover→clean basket placement→both-arms-home task (3 s each of verified lift/handover support), including 3 s resting-at-home dwell, within 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. Strict900 uses the same criteria by 45 s. Relaxed **RW+retreat** allows the same task up to 82.5 s with logged slip (not an automatic failure) but still requires clean 0.5 s basket settle, 3 s simultaneous resting cube + both arms home, and all physical safeguards. RW Basket is a separate full basket pass without mandatory retreat. Same closed-loop rollout, strict frozen while RW can continue safely; no hardware claim.

| Run | Exec H | ST900 | ST1050 | RW+Retreat |
| --- | ---: | ---: | ---: | ---: |
| 16K `H8` | 8 | 6/8 | 6/8 | 6/8 |
| 16K `H4` | 4 | 2/8 | 2/8 | 2/8 |
| 20K `H8` | 8 | 5/8 | 6/8 | 6/8 |
| 24K `H8` (dev8 only) | 8 | 4/8 | 4/8 | 4/8 |
| 28K `H8` | 8 | 6/8 | 6/8 | 6/8 |
| 32K `H8` | 8 | 4/8 | 5/8 | 6/8 |

## Verified ACT Adaptive v2 1.792M EMA `locked40` Result (Disjoint `dev8`-Selected)

Simulation task-success summary: [docs/reference_evidence/act_adaptive_1792k_locked40_verified.json](reference_evidence/act_adaptive_1792k_locked40_verified.json). This run fixes the legacy all-BF16 negative-KL bug (`bf16_fp32loss`, `min_kld_loss=4.214e-05`, zero negative losses), scales effective batch to `24×4=96` with draw-indexed WSD (`warmup=32K, stable=1504K, decay=512K, total=2048K, min_lr_ratio=0.1`, `lr_main_peak=6.123724356957945e-05`, `lr_backbone_peak=1.224744871391589e-05`), enables EMA (`decay=0.9985003750625234`, `update_after_step=334`), and trains `51,573,644` params (`n_obs_steps=1`, `chunk_size=30`, `exec_horizon=8`, `fast_equiv`, `torchcodec`, `workers=8`) to **`1,792,000` counted draws / `18,667` optimizer updates** (`18,666×96 + 64`, `22.504929` complete H30 window-equivalent passes over `79,627` starts; `~100.5 min`, `peak_reserved_mib=9,100.0 MiB`).

- **Disjoint `dev8` selection (`locked40_untouched_at_selection=true`):** `d1792000_u018667` `pretrained_model_ema` (`1/8` full, `2/8` pickup/lift/handover) beat `d1536000_ema` (`0/8`) on `dev8` (`961100..961103` nom + `961000..961003` rand).
- **`locked40` (`dual_st900_st1050_rw1650_v2`, `H=8`, `FP32`, `micro_batch=1`, `seeds_exact=true`):**

**Strict vs relaxed (SIM):** strict1050 requires the full pickup→handover→clean basket placement→both-arms-home task (3 s each of verified lift/handover support), including 3 s resting-at-home dwell, within 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. Strict900 uses the same criteria by 45 s. Relaxed **RW+retreat** allows the same task up to 82.5 s with logged slip (not an automatic failure) but still requires clean 0.5 s basket settle, 3 s simultaneous resting cube + both arms home, and all physical safeguards. RW Basket is a separate full basket pass without mandatory retreat. Same closed-loop rollout, strict frozen while RW can continue safely; no hardware claim.

| Metric | Passed / Total | Rate | Nominal / Random | Stages / Failures |
|---|---:|---:|---:|---|
| **`RW1650` Basket-Placement Success (Primary, SIM)** | **20/40** | **50.0%** | 8/20 / 12/20 | Stages: pickup `25`, lift `25`, handover `21`, basket_settled `20`, retreat_bonus `20`. |
| **`RW1650+retreat` (Retreat-Inclusive, SIM)** | **20/40** | **50.0%** | 8/20 / 12/20 | Failures (`20`): `12` timeout (`9/3`), `6` torque_guard (`2/4`), `1` distractor_contact (seed `5010`, `0` proven distractor closure), `1` forbidden_contact (`left/gripper:cube`, rand). |
| **`strict1050` (Secondary, SIM)** | **18/40** | **45.0%** | 7/20 / 11/20 | Stages: pickup `24`, lift `24`, handover `19`, placement `18`. Failures (`22`): `15` timeout (`10/5`), `4` stable_grasp_slip (`2/2`), `1` distractor_contact (seed `5010`), `1` forbidden_contact (`left/gripper:cube`, rand), `1` torque_guard. |
| **`strict900` (Crosscheck, SIM)** | **17/40** | **42.5%** | 7/20 / 10/20 | Completed by step 900. |

- **Eval cleanup:** mean control steps 1,049.5; verified owner process cleanup and post-idle release.
- **Verified SHA-256 digests:** eval receipt `987e54a766df668a15667ffd6fa40773d8f562cfbe53f458fd30f509ec02480a`, eval owner exit `d1ead69ccaf685f7bd46c167a47c222f7ac2dfe9d5b79426c509346f934d3ffd`, `dev8` selection `853a0935dde7f5554ab256d2249c62973d7b51929f3b98a5547528021a75c913`, checkpoint receipt `d94c3a684ec4a89728e6e27eb939aa7188e491b74282541df6907a8fdef6e698`, EMA weights `559441ef364e737d657caa19436fdd7531ebc3605e2ed61b00c7072c2ef9d21c`, capacity matrix `be1202772f9b61037556918b81af97c0e500b4f04c2c9ff48cd6974d1228adc5`, `clean100` dataset manifest `2e7b59275c1c3d38de100942d33f8eb0b90dc3a41135aa4998eff1f06bdaadfc`.
- **Scope note:** Same `clean100` corpus and nominal anchor exposure (`1.792M` draws) as Diffusion 28K EMA (`28/40`), but different selection protocol (disjoint `dev8` vs reused40), architecture (`51.57M` vs `293.05M`), and `n_obs_steps` (`1` vs `2`). Simulation only; no physical-robot transfer claimed.

## ACT `clean100` 32K Status (Historical — Superseded by ACT Adaptive v2 1.792M EMA) & Non-Comparable Context
- **ACT clean100 32K completed and dev4-selected:** all staged updates and exact full-state/CPU wire/prefix receipts verified; selected checkpoint SHA and original selector receipt SHA are recorded in [results/act_clean100_verified.json](../results/act_clean100_verified.json), with relative evidence paths in [portable selector manifest](../manifests/act_locked40_selection.json). Actual independently revalidated locked40 and bounded external EXIT0 are recorded in the verified result.
- **Matched dev4 (962100/962101 nominal, 962000/962001 randomized):** 8/16/24/28K each 0/4 pickup/lift, 0/4 RW basket, 0/4 RW+retreat and strict1050. 32K pickup/lift 1/4, relaxed handover and basket placement 1/4 but RW+retreat 0/4 and strict1050 0/4. Hence 32K selected by predeclared development ranking; this is not a full-task success.
- Official ACT locked40 requires full-hash selected manifest and local evidence root; evaluator reconstructs all five candidate receipts/checkpoint hashes and exact selected native model before the GPU gate. Skip-hash selections are synthetic/metadata diagnostics only. Use custom/dev split for unselected evaluation.
- **Actual selected ACT32K locked40**: exactly all 40 seeds under the original factory-exact N16 H8 FP32 contract; ST900 **0/40**, ST1050 **0/40**, RW basket **0/40**, RW+retreat **0/40**. Pickup/lift 3/40 (seed 5006 nominal, 5104 and 5108 randomized); no handover or placement. Strict failure counts: 24 timeout, 12 pre-step torque guard, 4 forbidden left-gripper/table contact. Longer RW: 23 timeout, 13 pre-step torque guard, 4 forbidden left-gripper/table contact. No distractor contact. Receipt SHA `d8a13a3a2901f6132ee754e49ff5274a674fa5494928c4273cf330eb13d43205`. This historical baseline was superseded by ACT Adaptive v2 EMA (`20/40` RW+retreat, `18/40` strict1050).
- **Historical legacy-environment ACT (NOT comparable — do not mix!):** Earlier 150-demo runs on the old camera/scene contract (e.g., ResNet18 30K `TE=0.01`: `RW 2/5` nominal, `0/5` random, `strict 0/5`; ResNet34 80K cluttered room: `0/5`) are strictly segregated and excluded from the `clean100` benchmark table.

## Diffusion DAgger Status
- **No positive verified Diffusion DAgger checkpoint exists yet** ([results/diffusion_dagger_pending.json](../results/diffusion_dagger_pending.json)).
- An earlier 512-step off-center fine-tune from 16K regressed on `dev8` (control `4/8` strict, mix `3/8` strict vs frozen 16K `6/8`) due to ResNet18 BatchNorm running-stat coupling across 60 BN layers / 180 buffers and broad suffix sampling; it was rolled back and never promoted to `locked40`.
- A frozen 28K passive trace on 8 fresh seeds (`996500..996503`, `996600..996603`) scored `6/8` strict/RW+retreat and is diagnostic-only (`training_permitted=false`).

---

## Evaluating `stack`, `sorting`, `box`, or Custom Tasks (Closed-Loop)

The built-in `locked40` flagship runner (`scripts/eval_closed_loop.py` and `scripts/eval_cosmos_portable.py --split locked40`) targets **`cube_handover_v1`**. To evaluate a trained policy closed-loop on **`stack`**, **`sorting`**, **`box`**, or your own custom task, wire four existing factory building blocks together:

1. **Build the native scene & contact graph:**
   - For `stack` / `sorting`: call `build_task_native_scene_cfg(task_id, physics_backend="ov_physx", renderer_variant="ovrtx_pathtraced", num_envs=..., enable_cameras=True, enable_contacts=True, ...)` from `bimanual_so101.sim.task_scene_builders`.
   - For `box`: call `build(bundle, robot_asset_root, enable_cameras=True)` from `bimanual_so101.factory.handled_box.scene`.
2. **Instantiate the matching task evaluator** (same 60 Hz predicates used during Stage 1 certification):
   - `stack`: `CooperativeBimanualStackTaskEvaluator` (`bimanual_so101.factory.evaluators_cooperative_bimanual`)
   - `sorting`: `MulticolorCubeSortTaskEvaluator(..., supported_relay=True)` (`bimanual_so101.factory.evaluators_multicolor_sort`)
   - `box`: `ReleaseBoxEval` (`bimanual_so101.factory.handled_box.evaluator`)
   - Custom task: subclass the evaluator protocol in `bimanual_so101.factory.task_evaluators` and register it in `TASK_EVALUATOR_REGISTRY`.
3. **Keep the hard safety guards active** (`bimanual_so101.evaluation.eval_safety_guards` and `bimanual_so101.sim.solver_guards`): `3.35 Nm` torque cap, joint position/speed limits, forbidden contacts `>= 0.05 N`, distractor displacement/closure, and wrist camera clearance `>= 15 mm`.
4. **Serve the policy over `PolicyWire`:** launch `scripts/serve_policy.py` (ACT/Diffusion) or `scripts/serve_cosmos_portable.py` (Cosmos3-Edge), feed measured `12D` joint state plus the three `480×480` RGB views at `20 Hz`, execute action chunks with your chosen `execution_horizon`, and call `ev.update(frame)` at every `60 Hz` substep.

### Cosmos3-Edge Portable Split Selection

`scripts/eval_cosmos_portable.py` now supports `--split dev4`, `--split dev8`, and `--split locked40` (`20` nominal `5000..5019` + `20` randomized `5100..5119`, `wall_s=3600`):

```bash
# CPU preflight check (live --execute --explicit-go additionally requires
# --qualification, --qualification-sha, --approval, and --approval-sha)
python scripts/factory.py evaluate --task handover --model cosmos --split locked40 \
  --python "$SIM_PY" --lerobot-python "$TRAIN_PY" \
  --checkpoint /path/to/ema_bundle --dataset /path/to/clean100 \
  --hub-cache /path/to/hf/hub --out outputs/eval_cosmos_locked40 --check
```

---

## Policy-Only Latency & Smoothness (RTX 5090, 4 Shared Seeds)

Measured across shared `locked40` seeds (`5001, 5002, 5100, 5101`) at `20 Hz` control / `H=8` execution (`400 ms` chunk budget). **Policy-only** inference timings — zero simulator generation throughput metrics.

| Policy (Frozen EMA) | Precision | Latency `mean / p50 / p95 ms` | Ratio vs `400 ms` Chunk Budget | Acc `L2 mean / p95` (`rad/s²`) | Jerk `L2 mean / p95` (`rad/s³`) | Chunk Jump `boundary / within` (`ratio`) |
|---|---|---:|---:|---:|---:|---:|
| **Cosmos3-Edge R32 `36K` EMA** *(4 recorded seeds)* | `bfloat16` | `615.94 / 608.91 / 648.50` | `1.54× / 1.52× / 1.62×` *(above budget)* | `8.22 / 12.87` | `295.72 / 457.37` | `0.0339 / 0.0325` (`1.043×`) |
| **Diffusion H32** | `bfloat16` | `56.51 / 52.11 / 63.60` | `0.14× / 0.13× / 0.16×` *(within budget)* | `5.85 / 12.88` | `205.30 / 425.98` | `0.0375 / 0.0301` (`1.246×`) |
| **SmolVLA 32K EMA** *(4-seed; `locked40` mean `89.89 ms`)* | `bfloat16` | `94.28 / 92.51 / 98.52` | `0.24× / 0.23× / 0.25×` *(within budget)* | `13.11 / 23.08` | `473.20 / 814.92` | `0.0450 / 0.0371` (`1.213×`) |
| **ACT Adaptive v2** | `float32` | `21.50 / 20.66 / 22.03` | `0.05× / 0.05× / 0.06×` *(within budget)* | `5.45 / 25.10` | `195.82 / 897.72` | `0.0490 / 0.0261` (`1.877×`) |
| **X-VLA v5 12K PowerEMA** *(4-seed preview; `locked40` mean `57.78 ms`)* | `float32` | `62.68 / 61.48 / 65.07` | `0.16× / 0.15× / 0.16×` *(within budget)* | `5.29 / 12.57` | `185.68 / 432.95` | `0.0350 / 0.0204` (`1.716×`) |

### Verified Passing Eval Previews (`Strict` + `RW+retreat`)

| Cosmos3-Edge R32 `36K` (Nom `5001`) | Cosmos3-Edge R32 `36K` (Rand `5100`) | Diffusion H32 (Nom `5001`) |
|---|---|---|
| ![Cosmos 36K seed 5001 pass](../assets/media/eval/cosmos36k_seed5001_nom.gif) | ![Cosmos 36K seed 5100 pass](../assets/media/eval/cosmos36k_seed5100_rand.gif) | ![Diffusion seed 5001 pass](../assets/media/eval/diffusion_seed5001_nom.gif) |

| Diffusion H32 (Rand `5100`) | ACT Adaptive v2 (Rand `5100`) | ACT Adaptive v2 (Rand `5101`) |
|---|---|---|
| ![Diffusion seed 5100 pass](../assets/media/eval/diffusion_seed5100_rand.gif) | ![ACT seed 5100 pass](../assets/media/eval/act_seed5100_rand.gif) | ![ACT seed 5101 pass](../assets/media/eval/act_seed5101_rand.gif) |

| SmolVLA 32K EMA (Nom `5002`) | SmolVLA 32K EMA (Rand `5101`) | X-VLA v5 12K EMA (Nom `5002`) | X-VLA v5 12K EMA (Rand `5105`) |
|---|---|---|---|
| ![SmolVLA seed 5002 pass](../assets/media/eval/smolvla_seed5002_nom.gif) | ![SmolVLA seed 5101 pass](../assets/media/eval/smolvla_seed5101_rand.gif) | ![X-VLA seed 5002 pass](../assets/media/eval/xvla_seed5002_nom.gif) | ![X-VLA seed 5105 pass](../assets/media/eval/xvla_seed5105_rand.gif) |

---

## Hugging Face Datasets & Model Repositories

| Artifact | Hugging Face Repo | Local Card | Role |
|---|---|---|---|
| **Clean100 Dataset** (100 normal handover demos, causal12) | [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) | [Dataset Card](hf_cards/DATASET_CARD_clean100.md) | **Recommended baseline training corpus** (`684075c68070`) |
| **Corrective80 Dataset** (80 scripted recovery demos, separate) | [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) | [Corrective Docs](CORRECTIVE_DEMONSTRATIONS.md) | Handover-only recovery research (`4dcc56cd3afa`) |
| **Assets Pack** (`portable_dual_assets` + `box` source) | [`rynem8/so101-newton-assets`](https://huggingface.co/datasets/rynem8/so101-newton-assets) | [Assets & Licenses](ASSETS_AND_LICENSES.md) | Pinned USD/box bundle (`9c4c6cc3deed`) |
| **Cosmos3-Edge R32 `36K` EMA** (`34/40` RW+retreat, `36/40` basket, `32/40` Strict1050) | [`rynem8/so101-newton-cosmos3-edge-clean100-r32-ema`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) | [Cosmos Recipe](recipes/cosmos3_edge.md) | Adapter only (`420e4146671a`) |
| **Diffusion H32 EMA** (`28/40` RW, `28/40` Strict1050) | [`rynem8/so101-newton-diffusion-clean100-ema`](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) | [Model Card](hf_cards/MODEL_CARD_diffusion_28k_ema.md) | Frozen 28K EMA (`d3fd9e4a6a57`) |
| **SmolVLA 32K EMA** (`26/40` RW, `25/40` Strict1050) | [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema) | [SmolVLA Recipe](recipes/smolvla.md) | Frozen 32K PowerEMA (`3209b1335695`) |
| **X-VLA v5 12K PowerEMA** (`24/40` RW, `24/40` Strict1050) | [`rynem8/so101-newton-xvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema) | [X-VLA Recipe](recipes/xvla.md) | Frozen 12K PowerEMA + 2 videos (`304d6e273d10`) |
| **ACT Adaptive v2 EMA** (`20/40` RW, `18/40` Strict1050) | [`rynem8/so101-newton-act-clean100-ema`](https://huggingface.co/rynem8/so101-newton-act-clean100-ema) | [Model Card](hf_cards/MODEL_CARD_act_adaptive_1792k_ema.md) | Frozen 1.792M EMA (`e9a71fb7e495`) |

*Verify publication visibility and immutable revisions on Hugging Face before automated download.*

[← Back to README](../README.md) · [Quickstart](QUICKSTART.md)
