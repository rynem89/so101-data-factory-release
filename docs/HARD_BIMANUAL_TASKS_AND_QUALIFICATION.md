# Hard Bimanual Manipulation Tasks & Live GPU Qualification Runbook

> **Private historical development record.** Only the five approved families in [REVIEW_STATUS.md](../REVIEW_STATUS.md) are the presented catalogue. Other task IDs, recipes and results below are internal diagnostics, not offered tasks or release claims.


> **STATUS: CPU-CONTRACT-VERIFIED / RETAINED EXPERIMENTAL TASKS REMAIN `status="unqualified"` (LIVE GPU `HOLD`)**
> Live RTX 5090 probes on sealed immutable archived commits (NOT current `rc/dec30-public-release-v1` `HEAD` after the causal-36D Stage 2 gate update) are recorded below; zero private paths are stored in this repo:
> - **Sealed `67503f6` archive:** `cube_handover_v1` P1 `N=1` `1/1` (`823` frames, all 5 adapters, S1 `0b34deee...`, S2 `25d36225...`), P2A 4-cat `N=1` `4/4` (`3,618` frames) & `N=4` `4/4` (`3,625` frames, `inter_env_checks=36`, `min_inter_env_mae=0.413`), P3 `N=4` `10/10` (`8,237` frames), `cube_stack_v1` `N=1` `1/1` (`346` frames), `bimanual_cube_sort_v1` `N=1` `1/1` (`364` frames), `cube_stack_v1` nominal repeats `10/10` (`N=2` cert / `N=1` render, `3,460` frames, S2 `3753281c53b4bcbe0b1d999f970cbe6e60d22f6d32b41e4389fcf247b9677e10`, CPU verify ok). `cube_stack_v1` `N=4` render `MAE 0.249` HOLD is **inconclusive** because all action arrays were identical (preserve guard; requires distinct lane/camera perturbation challenge + future render-only rebind; no claims of leakage or verified diversity). This older randomized `bimanual_cube_sort_v1` run accepted `0/10` because reset failed; see the later 9/10 run below.
> - **Sealed `6c29f73` archive:** repaired `cooperative_stack_native_v0` seed `972400` `1/1` full physics/replan/retreat + 3-camera `981` frames, causal verification passed (S1 `7b5fc635acead57eccdda614be233e560a31c285ee329cd1b7e1fc8459ef4f51`; S2 `33d5d0816a800bc7d0ee31ed5887ed539dfa4274435a41f0642cd59a4214531c`). `cooperative_stack_bimanual_v1` also produced an observed `1/1` receipt (`1,323` frames, S1 `da905ddf...`, S2 `c4840cce...`), still pending full review. `multicolor_cube_sort_v1` scored **`0/1` invalid reset** (diagnostics owned externally; keep `experimental / HOLD` labels). `bimanual_cloth_fold_v1` remains **hard-blocked** on rigid Stage 1/2 (`ov_physx`, `newton_steel`, `newton_optix`).
>
> **Right-Arm Tabletop Grasp Repair (`TABLETOP_CUBE_GRASP_CLOSED_RAD = 0.3480 rad`):** Live OVPhysX `p2c`/`p2d` analysis (`cooperative_stack_native_v0` seed `990500`, receipt `7e0ba4a8df5dbe321a2c1564ed0a36f2cbadf955e12af2b8fddc4dc859649903`, `0/1`) showed `RIGHT_GRASP_TIGHT_RAD = 0.3710 rad` is tuned for mid-air lateral H1 handover (`cube_handover_v1`) and collapses to `~0.0447 Nm` on top-down tabletop pickup (and `source_physx_native_hulls_GEOMETRY_ONLY.usd` has 0 explicit `material:binding:physics` bindings so `JawPadMaterial` `μ=0.90` is unbound, yielding `μ_eff≈0.70`). All top-down tabletop pickups across both arms now command `TABLETOP_CUBE_GRASP_CLOSED_RAD = 0.3480 rad`, while `RIGHT_GRASP_TIGHT_RAD = 0.3710 rad` stays strictly reserved for `cube_handover_v1` and L->R mid-air H1 handover reception. No proprietary USD was edited; live GPU re-qualification remains required on the current RC (including the strengthened Stage 2 causal-36D gate).

---

## Dec 30 integrated and reset follow-up

All live evidence below is historical and bound to the specified archives. Native evaluation on a new build still requires an owner-run receipt. These are simulation results using the OVPhysX fallback motor, with external licensed assets. No real-robot motor or task qualification is implied.

| Archive and scope | Verified outcome |
|---|---|
| Integrated `31ae883`, handover `972100`, N1 | **1/1** Stage 1 and Stage 2, 831 frames at 20 Hz and three 480×480 cameras. Stage 1 receipt SHA `81c4e33b0350de89cd709e97d2e29a783c8c7cbea5539ab166b5fdaa95155ef2`. Owner cleanup verified. Recomputed all 9 payload hashes against manifest `93bef171daa8ef8ba527e068ed680295c7fccad8d9e1c362bed6d46f4db13686`. Rechecked source-bound 36D from the certified tape, with 671 informative rows, zero leak rows and zero first-row and prior-applied target error. Causal receipt SHA `d299948622e5577d85b792f4a22455be19538a898459ec4aec541eb49738cdfa`. Five offline adapter checks passed. Third-party trainer and model behavior remain separate. |
| Integrated `31ae883`, randomized sequential cooperative stack, `990970..990979` | **10/10** N2 Stage 1 and N2 Stage 2, **9,724 frames**. Owner cleanup verified. Independently rehashed 10 source tapes and all **36** export files. The source-bound receipt verified **7,864** informative rows and **zero leaks**, SHA `6849b819b0a5dae7b15644ef54fa441861ec9145d7a2c9c30cd9005ad392c964`. Payload manifest SHA `fd7b793eb54a9d79489009bbb0011a0e21600ebdfb54f7e2683c37a5bc23e3ab`. This cohort is separate from the older `6c29f73` sequential seed `972400` and the distinct cooperative bimanual task. |
| Side `ea6aaa4`, baseline randomized two-cube sort, seeds `990930..990939` | **9/10** Stage 1 and Stage 2 export, **3,282** rows. Seed `990937` failed task acceptance without a recorded guard failure. The public verifier reproduced a clean array-level previous-action audit with zero informative leak rows. The nine certified tapes lack the newer applied/reset target arrays and this export has no source-bound causal receipt. A new Stage 1→2 run is required for that stronger guarantee. Stage 1 receipt SHA `cd0d48bc08c9bdc687c93604b7f0320f6ee0d9866f22a738359a170967fbece5`. |
| Side `ea6aaa4`, hard multicolor `990940` | **0/1**. Completed all **1,105** controls with three lifts, a verified Red L→R handover at **37.117 s**, Blue and Green sorted, and no collision or guard. The actual tape opens the right jaw on ticks **948–962** (**47.40–48.10 s**); its `released_RedCube` marker at tick **971** follows the opening dwell. Red had no assigned-bin settlement and the simultaneous settlement dwell was zero. The evaluator requires XY, Z, inclination, release, bin load, table clearance and rest. Under the old receipt any of these can yield `null`. Receipt SHA `918827e8fd1e1a29bdfa6f08e18c5758429d5fff836389387b6fa8f1e71333d1`. |

The Red tape holds the right jaw at **0.371 rad** through the final descent. At opening, native analytical FK predicts TCP Z **32.04 mm** and its rigid carried-cube estimate is **(180.30, −51.55, 40.39) mm** over the **(180, −50) mm** pad. The planner's placement oracle instead uses TCP Z minus **6 mm**, near the **26 mm** resting center of a 40 mm cube on a 6 mm pad. That oracle shows planned geometry only. It cannot establish retained cube pose, contact release, or landing. A successful handover dwell also does not establish retention through the following carry. Use the measured first pad-clear frame and last placement predicates to distinguish those cases before changing the plan.


Use the original SHA-bound plan bundles and the four dual-asset arguments from each bridge receipt. Run one serial N1 Stage 1 replay per selected seed into a fresh output directory. The [N1 runbook](GPU_RUNBOOKS_N1.md) describes host admission. Keep the preflight offline and use `--execute --explicit-go` only when the dedicated lane is available. These exact bundle digests identify the diagnostic inputs:

| Task | Seed | Bundle manifest SHA-256 |
|---|---:|---|
| `multicolor_cube_sort_v1` | 990940 | `00d06a8e2c84690f4dda8ef092bba2a70628a2b6425da81fc385f33021010ed8` |


### Historical multicolor `b621011` diagnostic replay

- **Multicolor 990940.** Red settled on its assigned pad at **(179.83, −44.90, 26.00) mm**, with **0.490502 N** pad support, both gripper pads clear, and only the directed local-Z tilt of **179.993°** failing the terminal predicate. The task prompt assigns colors to bins. Every target is a uniform-color, unmarked 40 mm cuboid with equal edges. The live evaluator and Stage 2 certified-tape verifier both apply the existing **15°** limit to the nearest of six face normals, preserving applied force, rest, position, initial pose, collision, wrong-bin, distractor and home checks. This treats cube symmetries identically and still rejects edge or corner balance. It requires a fresh physical result with dwell and retreat before any Task PASS.


### Fresh multicolor and source-bound sort replay

- **Fresh multicolor N2, seeds 990980–990989:** **2/10 accepted**, seeds 990980 and 990981, **2,331 frames** with source-bound export and zero informative leak rows. Four direct left-gripper pre-step stops (990983, 990985, 990986, 990988) tripped at ticks **775–776**, **3.972–4.483 N·m** against **3.35 N·m**. Four partner rows were wave-aborted. Those partner outcomes establish neither an independent physical failure nor a pass. Stage 1 receipt `434b3f89813bbf3cc32ba6b36a849e6d8b417aa36c21a564483c37fd5246c6ec`, causal receipt `9aaf94adc33a2cc28c85f67b9434e87bc3155643587a0c7eedff7149eae98b80`. The earlier repaired seed 990940 is a separate diagnostic pass.
- **Command attribution:** all four direct stops occur during R→L left receiver closure, with zero arm-joint command change at the trigger tick and the right donor jaw held at **0.348 rad**. The left commanded jaw decreases by **0.0273375 rad per control**. The rejected targets are **0.5393625 rad** (three seeds) and **0.5667000 rad** (990988), before the **0.348 rad** dual lock target. Passing seed 990981 reaches the identical receiver target and increment two controls earlier. This excludes a unique command discontinuity in the failed tapes. The existing force receipts cannot distinguish measured jaw position error, velocity, contact state, or multiworld sensitivity. Retain the current grasp and gate. A separately generated N1 replay of seed 990983 matches all 1,228×12 action targets exactly, including the failing segment. Use it to record native targets, measured q/qd, and tick-start pad forces before considering a slower close or different contact geometry.
- **Simple sort source-bound replay:** **9/10**, **3,282 frames**, zero informative leaks, causal receipt `8dc208a1464cc0054eeb4d8b2fbee7cf16053d246477832f6795eb8632f29770`. The same seed 990937 was rejected with no recorded guard failure. This strengthens the evidence for the same cohort to source-bound export and does not increase the independent denominator.

## 1. Difficulty & Two-Arm Functional Necessity Comparison

All 6 existing baseline tasks remain intact and distinct (in particular, `bimanual_cube_sort_v1` and `multicolor_cube_sort_v1` are separate tasks, generators, scenes, and evaluators; `cloth_half_fold_v0` and clean-room `bimanual_cloth_fold_v1` are separate). Zero new USD files are stored under `assets/` (`assets/hex_prism.usda` remains the sole tracked USD asset).

| Task ID (`default_generator_id`) | Tier | Horizon (`max_plan_steps` / CPU ticks @ 20 Hz) | Dynamic Objects & Distractors | Coordination Primitives (Handover / Online Replan / Stabilization / Tension) | Why Both Arms Are Functionally Necessary & Why Single-Arm Fails | Procedural Asset Provenance | Qualification Status & Blockers |
|---|---|---|---|---|---|---|---|
| `cube_handover_v1` (`schedulegen_milp_v1`) | Baseline | `1050` / ~360–550 | 1 cube (`Cube`), 1 basket (`BlueBasket`), 5 static clutter distractors (`DistractorSet5`) | Calibrated mid-air H1 handover (`L->R`); no online replan; no active stabilization; no tension control | Left arm picks cube from left workspace and hands off mid-air to right arm to reach right-side basket | Primitive cube + basket + static clutter (`assets/` untouched) | `gpu_qualified` (`canonical_n1` / `canonical_n16_32g` on OVPhysX + OVRTX RTPT) |
| `cube_stack_v1` (`scripted_ik_spline_v1`) | Baseline | `750` / ~300–450 | 2 cubes (`RedCube`, `BlueBaseBlock`), 0 distractors | None (left arm stacks while right arm stays parked at folded home) | Single-arm baseline (`max_right_drift_deg < 1.0 deg`); right arm is intentionally parked | Primitive boxes (`assets/` untouched) | Archived N1 Stage 1/2 pass on `67503f6`; see receipt scope above |
| `bimanual_cube_sort_v1` (`bimanual_ik_spline_v1`) | Baseline | `650` / ~280–420 | 2 cubes (`RedCubeLeft`, `BlueCubeRight`), 2 static target pads, 0 distractors | Simultaneous independent dual-arm pick-and-place; no cross-arm handover; no online replan | Parallel speedup only — each arm sorts its own workspace cube independently; two separate single-arm sub-policies can succeed without coupling | Primitive cubes + pads (`assets/` untouched) | Archived N1 Stage 1/2 pass and a later 9/10 randomized run; see receipt scope above |
| `cooperative_stack_native_v0` (`cooperative_two_phase_ik_native_v0`) | Baseline | `1500` / ~620–780 | 2 cubes (`BlueBaseBlock`, `RedCube`), 0 distractors | Sequential two-phase handoff with **1** online measured replan (`Boundary 1`: settled `BlueBaseBlock` -> left arm stacks `RedCube`) | Right arm places base while left arm stays parked, then left arm stacks after base settles (sequential across workspace halves, no concurrent overlap) | Primitive boxes (`assets/` untouched) | Experimental; archived `6c29f73` seed `972400` passed Stage 1/2 |
| `cloth_half_fold_v0` (`soft_mimic_bilinear_v0`) | Baseline (HOLD) | `950` / ~380–450 | 1 deformable square cloth (`SquareCloth`), 0 distractors | Simultaneous dual-corner lift/fold preview (bilinear hover surrogate) | Single-corner drag bunches/skews cloth; bilateral corner pinch required for half-fold | Procedural grid mesh (runtime only) | `unqualified` / `HOLD` (legacy upstream license HOLD + SO-101 pinch gap + CouplerSolver parity) |
| **`multicolor_cube_sort_v1`** (`multicolor_cross_arm_ik_v1`) | **Hard v1 (Rigid)** | **`2200`** / `1090–1225` (3 cubes), `1851` (4 cubes) | **3 target cubes** (`RedCube`, `BlueCube`, `GreenCube`; optional 4th `YellowCube`) + **3 non-target distractors** (`Distractor0..2`, 2–3 configurable) + 3 bins (`BinLeft`, `BinCenter`, `BinRight`) | Per-seed **shuffled language prompt** (`color_to_bin`) + **>= 1 calibrated mid-air H1 cross-arm handover** (`L->R` or `R->L`) + bilateral grasps on both arms + distractor disturbance guards (`<= 15 mm`, `<= 20 deg`) | Cubes spawn across opposite arm workspaces and the shuffled prompt guarantees at least one cube must reach the opposite-side bin beyond single-arm kinematics; single-arm policies cannot reach the cross-workspace bin and fail both `left/right_bilateral_grasp_verified` and `cross_arm_handover_count >= 1` | Primitive cubes, bins, and rigid distractors (`assets/` untouched) | **`unqualified`** (live GPU `HOLD`; rigid Stage 1/2 bridged & ready for P1 qualification with `--allow-unqualified-task`) |
| **`bimanual_cloth_fold_v1`** (`bimanual_tensioned_cloth_ik_v1`) | **Hard v1 (Deformable HOLD)** | **`950`** / `369–393` (CPU hover-surrogate preview only) | 1 rectangular deformable cloth (`FoldCloth`, `0.22 x 0.14 m`, odd grid, `0.22 kg/m^2` areal density) | Synchronized **dual-corner tensioned pinch fold** (`pinch_span_m >= 0.10 m`, `tension_ratio in [0.94, 1.05]`), clean-room original (`public_release_excluded=False`, separate from `cloth_half_fold_v0`) | Grasping a single corner drags, twists, and bunches the cloth without crease formation; separated bilateral pinch tension (`>= 10 cm` span) is physically necessary for symmetric half-fold IoU and edge alignment | Runtime deformable blueprint (`mjwarp_vbd` only; zero files under `assets/`) | **`unqualified` / HARD HOLD**: hard-blocked on rigid Stage 1/2; live deformable blocked by calibrated jaw pinch gap (`18.75/21.66 mm` @ `0.06 rad`, `0.51/3.24 mm` @ `-10 deg` vs `4.0 mm` bilateral contact thickness), `CouplerSolver.contact_sensors=False`, Newton 1.9 VBD DAT/`particle_self_contact_gap` parity, and `newton_optix` deformable surface gap |
| **`cooperative_stack_bimanual_v1`** (`cooperative_bimanual_replan_v1`) | **Hard v1 (Rigid)** | **`1800`** / `1301–1323` (right-side), `1607–1610` (left cross-handover) | **3 cubes** (`BlueBaseBlock`, `RedCubeMid`, `GreenCubeTop`), 0 distractors | **Genuine concurrent dual-arm motion** (`S1: 538–543`, `S2: 306–345`, `S3: 160–277` concurrent ticks, `>= 25 mm` inter-arm clearance) + **DUAL online measured replans** (`Boundary 1` settled base -> Stage 2; `Boundary 2` settled 2-cube tower -> Stage 3) + optional **cross-side H1 handover** (`green_spawn_side="left"`) | `BlueBaseBlock` and `RedCubeMid` spawn in opposite arm workspaces; concurrent pre-staging during active placement is enforced (`stage1_concurrent_motion`, `stage2_concurrent_motion`, `>= 5` concurrent ticks per stage in NPZ), and `cross_side_handover` requires mid-air `L->R` handover of `GreenCubeTop` | Primitive cubes (`assets/` untouched) | **`unqualified`** (live GPU `HOLD`; rigid Stage 1/2 bridged & ready for P2 qualification with `--allow-unqualified-task`) |

### CPU-Only Kinematic & Contract Verification Summary (NOT Live GPU Proof)

The retained templates pass deterministic pure-CPU kinematic, clearance, collision, and contract audits on fresh disjoint seeds (`970100..970599`, verified conflict-free via `check_seed_pool_conflicts(..., purpose="fresh_generation")`):

- **`multicolor_cube_sort_v1`** (`970100..970105`): max IK err `1.431–3.613 mm <= 4.0 mm`, `min_gripper_table=9.691–9.941 mm`, `min_camera_table=35.930–43.487 mm`, `min_inter_arm=21.086 mm`, `min_fixed_finger=1.868–2.218 mm`, `min_camera_cube=24.004 mm`, `min_distractor_arm=74.177–145.824 mm`, `min_distractor_carried_cube=98.559–175.972 mm`. Per-episode shuffled prompts export distinctly into LeRobot v3 `meta/tasks.parquet`.
- **`bimanual_cloth_fold_v1`** (`970300..970304`, CPU hover-surrogate preview ONLY): `369–393` ticks `<= 950`, max IK err `0.184–0.312 mm`, `min_gripper_table=8.754–8.827 mm`, `min_camera_table=39.855–39.909 mm`, `min_inter_arm=70.124–100.041 mm`, `pinch_span_m in [0.1629, 0.1986] m`, `tension_ratio in [0.9998, 1.0182]`. Hard-refused on rigid backends and live Stage 1/2.
- **`cooperative_stack_bimanual_v1`** (`970400..970404`): `min_concurrent_inter_arm=137.45–141.74 mm` (right-side) / `37.57 mm` (left cross-side) `>= 25.0 mm`, `min_inter_arm_all >= 21.09 mm` (H1 co-grasp), `min_gripper_table=9.81–9.91 mm`, `min_camera_table=42.39–42.81 mm`, `min_fixed_finger=1.57–1.62 mm`.

---

## 2. Prioritized Live GPU Qualification Runbook

### Dual-Asset Pinned Contract (Identical to Canonical Factory)

Live GPU execution requires exact already-licensed local SO-101 USD inputs prepared into an isolated private directory via `scripts/prepare_portable_dual_assets.py` (zero sibling working-tree link):

| Role | Portable Relative Path | Exact SHA-256 |
|---|---|---|
| Cooked physical hulls USD | `source_physx_native_hulls_GEOMETRY_ONLY.usd` | `0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9` |
| Portable relative analytical USD | `camera_equipped/robotstudio_camera.usda` | `7b87484c1fb307fc19beffbd3b8e61cb997c6fba12e6bac99d36b01fdeff386b` |
| Portable root-relative manifest (21 deps) | `camera_equipped/portable_manifest.json` | `046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69` |

### Prioritized Execution Order & Fresh Disjoint Seed Pools

All seeds in `970100..970599` are verified clear of all reserved clean100/eval/dev/recovery/holdout pools. Always run `N=1` (`canonical_n1`) first under conservative safety caps (`--wall-s 900 --max-total-vram-mib 16384`) before any multi-env scaling.

| Priority | Task ID | Fresh Seed Pool | Initial `N=1` Seed(s) | Example Config | Safety Caps | Gate / Ordering |
|---|---|---|---|---|---|---|
| Step 0 | External `git archive feat/hard-bimanual-tasks-v1` + portable dual assets + `doctor` + `pose-pack` | — | — | — | CPU-only | Mandatory prerequisite |
| **P1** | `multicolor_cube_sort_v1` | `970100..970199` | `970100` (3 cubes + 3 distractors) | `configs/factory/internal_diagnostics/multicolor_cube_sort_n1_hold.yaml` | `--wall-s 900 --max-total-vram-mib 16384` | First rigid candidate (primitive boxes, shuffled prompt + H1 handover) |
| **P2** | `cooperative_stack_bimanual_v1` | `970400..970499` | `970400` (`nominal`), then `970405` (`cross_side_handover`) | `configs/factory/examples/cooperative_stack_bimanual_n1_hold.yaml` | `--wall-s 900 --max-total-vram-mib 16384` | Second (primitive boxes, dual online measured replan + concurrent staging) |
| **HOLD** | `bimanual_cloth_fold_v1` | `970300..970399` | `970300` (**CPU preview ONLY**) | `configs/factory/examples/bimanual_cloth_fold_n1_hold.yaml` | CPU-only (`CUDA_VISIBLE_DEVICES=""`) | **DO NOT RUN LIVE** until jaw pinch + Newton 1.9 `CouplerSolver` HOLDs are closed |

---

### Step 0: External `git archive` Checkout & Portable Dual Assets (CPU-Only)

Replace `<REPO_PATH>`, `<WORK_ROOT>`, `<LICENSED_SOURCE_ROOT>`, `<LOCAL_PHYSICAL_USD>`, and `<SIM_PY>` with host-local paths:

```bash
export WORK_ROOT="<WORK_ROOT>"
export OUT_ROOT="$WORK_ROOT/outputs_hard_bimanual"
export SIM_PY="<SIM_PY>"
mkdir -p "$WORK_ROOT/hard_bimanual_rc" "$OUT_ROOT"

# 1. Extract immutable branch snapshot (zero live working-tree link)
git -C "<REPO_PATH>" archive feat/hard-bimanual-tasks-v1 | tar -x -C "$WORK_ROOT/hard_bimanual_rc"
cd "$WORK_ROOT/hard_bimanual_rc"

# 2. CPU-only offline environment
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"

# 3. Preview, then prepare portable licensed dual assets in a NEW private tree
"$SIM_PY" scripts/prepare_portable_dual_assets.py \
  --licensed-source-root "<LICENSED_SOURCE_ROOT>" \
  --physical-usd "<LOCAL_PHYSICAL_USD>" \
  --out-dir "$WORK_ROOT/portable_dual_assets"

"$SIM_PY" scripts/prepare_portable_dual_assets.py \
  --licensed-source-root "<LICENSED_SOURCE_ROOT>" \
  --physical-usd "<LOCAL_PHYSICAL_USD>" \
  --out-dir "$WORK_ROOT/portable_dual_assets" --prepare

export PHYS="$WORK_ROOT/portable_dual_assets/source_physx_native_hulls_GEOMETRY_ONLY.usd"
export ANA="$WORK_ROOT/portable_dual_assets/camera_equipped/robotstudio_camera.usda"
export MAN="$WORK_ROOT/portable_dual_assets/camera_equipped/portable_manifest.json"
export MSHA="046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69"

# 4. Verify dual-asset contract & pose-pack parity for both retained rigid candidates
"$SIM_PY" scripts/so101_factory.py doctor \
  --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA"

for TASK in multicolor_cube_sort_v1 cooperative_stack_bimanual_v1; do
  "$SIM_PY" scripts/so101_factory.py pose-pack \
    --task "$TASK" --arm-layout tabletop_parallel_v1 --home-pose folded_home_v1 \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" --json
done
```

---

### Priorities P1–P4: Guarded End-to-End `N=1` Rigid Qualification Helper

Every live rigid command requires `--allow-unqualified-task`, pinned `--expected-bundle-manifest-sha256`, pinned Stage 1 receipt hashes into Stage 2, bounded caps (`--wall-s 900 --max-total-vram-mib 16384`), and post-export causal 36D verification via `scripts/verify_dataset.py --require-causal-36d`.

```bash
qualify_hard_rigid_n1() {
  local TASK="$1" CFG="$2" TAG="$3"

  # A. CPU validate-config (including native scene blueprint) + CPU Stage 0 plan
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py validate-config \
    --config "$CFG" --check-native-scene --allow-unqualified --json

  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py plan \
    --config "$CFG" --out-dir "$OUT_ROOT/${TAG}_plans" --allow-unqualified --json

  # B. CPU Stage 1 bridge verification & exact bundle_manifest_sha256 extraction
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py stage1-bridge \
    --bundle-dir "$OUT_ROOT/${TAG}_plans" --task "$TASK" --profile canonical_n1 \
    --require-dual-assets \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" --json \
    | tee "$OUT_ROOT/${TAG}_bridge.json"

  local BMSHA
  BMSHA=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["bundle_manifest_sha256"])' "$OUT_ROOT/${TAG}_bridge.json")

  # C. CPU plan_only dry-run check of owner-gated runner before touching GPU
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/run_two_stage_factory.py \
    --mode plan_only --task "$TASK" \
    --plan-bundle-dir "$OUT_ROOT/${TAG}_plans" \
    --expected-bundle-manifest-sha256 "$BMSHA" \
    --num-cert-envs 1 --num-render-envs 1 \
    --wall-s 900 --max-total-vram-mib 16384 \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --out-dir "$OUT_ROOT/${TAG}_s1" --allow-unqualified-task

  # D. Guarded live GPU Stage 1 physical certification (OVPhysX headless, N=1)
  CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py \
    --mode stage1_only --task "$TASK" \
    --plan-bundle-dir "$OUT_ROOT/${TAG}_plans" \
    --expected-bundle-manifest-sha256 "$BMSHA" \
    --num-cert-envs 1 --num-render-envs 1 \
    --wall-s 900 --max-total-vram-mib 16384 \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --out-dir "$OUT_ROOT/${TAG}_s1" --allow-unqualified-task --execute --explicit-go

  # E. Strict CPU Stage 1 certification gate (verifies task evaluator, NPZ bytes, and owner provenance)
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py certify-gate \
    --stage1-receipt "$OUT_ROOT/${TAG}_s1/stage1_cert/stage1_cert_receipt.json" \
    --task "$TASK" \
    --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
    --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA" \
    --owner-receipt "$OUT_ROOT/${TAG}_s1/owner_receipt.json" --json \
    | tee "$OUT_ROOT/${TAG}_gate.json"

  local S1_SHA S1_RR
  S1_SHA=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt_sha256"])' "$OUT_ROOT/${TAG}_gate.json")
  S1_RR=$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["provenance"]["run_request_digest"])' "$OUT_ROOT/${TAG}_gate.json")

  # F. Guarded live GPU Stage 2 render & LeRobot v3 export (OVRTX RTPT 480x480, N=1)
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

  # G. Strict CPU post-export dataset audit (causal 36D + SHA-256 + ffprobe + adapter checks)
  local DS="$OUT_ROOT/${TAG}_s2/dataset/lerobot_v3_dataset"
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/verify_dataset.py --dataset-dir "$DS" --require-causal-36d
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py export-adapter --adapter act_lerobot_v3 --dataset-dir "$DS" --json
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py export-adapter --adapter diffusion_lerobot_v3 --dataset-dir "$DS" --json
}

# Execute sequentially in priority order ONLY when GPU lock is free and authorized:
# qualify_hard_rigid_n1 multicolor_cube_sort_v1 configs/factory/internal_diagnostics/multicolor_cube_sort_n1_hold.yaml p1_multicolor_sort_n1
# qualify_hard_rigid_n1 cooperative_stack_bimanual_v1 configs/factory/examples/cooperative_stack_bimanual_n1_hold.yaml p2_coop_bimanual_n1
```

#### Additional Variant Seeds (Only After Each Task's Primary `N=1` Passes)

Use `scripts/so101_factory.py init-config` with fresh seeds from each task's pool to test harder variants:

```bash
# P1 variant: 4 target cubes + 3 distractors (seed 970110)
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py init-config \
  --task multicolor_cube_sort_v1 --profile canonical_n1 --seed-base 970110 --count 1 \
  --override include_yellow_cube=true --override num_distractors=3 \
  --allow-unqualified --out "$OUT_ROOT/p1_multicolor_4cube.yaml" --json

# P2 variant: cross-side left-spawned GreenCubeTop requiring mid-air H1 handover (seed 970405)
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py init-config \
  --task cooperative_stack_bimanual_v1 --profile canonical_n1 --category cross_side_handover \
  --seed-base 970405 --count 1 --override green_spawn_side='"left"' \
  --allow-unqualified --out "$OUT_ROOT/p2_coop_cross_handover.yaml" --json

```

---

### CPU-Only Preview for `bimanual_cloth_fold_v1` (NEVER Live Rigid Stage 1/2)

```bash
# Allowed CPU-only blueprint validation + hover-surrogate preview (seed 970300):
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py validate-config \
  --config configs/factory/examples/bimanual_cloth_fold_n1_hold.yaml \
  --check-native-scene --allow-unqualified --json

CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py plan \
  --config configs/factory/examples/bimanual_cloth_fold_n1_hold.yaml \
  --out-dir "$OUT_ROOT/cloth_v1_cpu_preview" --allow-unqualified --json

# Expected fail-closed refusals (exit code 4 / non-zero):
#   scripts/so101_factory.py stage1-bridge --bundle-dir "$OUT_ROOT/cloth_v1_cpu_preview" ...   -> BRIDGE_REFUSED
#   scripts/run_two_stage_factory.py --mode stage1_only --task bimanual_cloth_fold_v1 ...     -> rejected at CLI
```

---

## 3. Explicit HOLDs & Qualification Promotion Gates

No task may be promoted from `status="unqualified"` to `gpu_qualified` without live GPU evidence satisfying **every** requirement below:

| Item | Current Status | Hard Promotion Requirements / Blockers |
|---|---|---|
| `multicolor_cube_sort_v1` | `HOLD` (`unqualified`) | Live Stage 1 (`accepted_count >= 1`, `cross_arm_handover_count >= 1`, both arms bilateral grasps, zero wrong-bin/distractor violations) + `certify-gate PASS` + Stage 2 RTPT export with distinct shuffled prompts in `meta/tasks.parquet` + `verify_dataset.py --require-causal-36d` `ok=True` + multi-seed (`>= 4` seeds) parity |
| `cooperative_stack_bimanual_v1` | `HOLD` (`unqualified`) | Live Stage 1 proving **both** measured online replans (`Boundary 1` + `Boundary 2`, exact float64 tape SHA-256 parity) + `>= 5` concurrent dual-arm ticks in both stages + 3-cube vertical stack & home dwell + `certify-gate PASS` + Stage 2 `verify_dataset.py --require-causal-36d` `ok=True` |
| `bimanual_cloth_fold_v1` | **HARD HOLD** (`unqualified`, non-bridgeable) | Requires: (1) physically pinchable jaw geometry or compliant pad contact parity (`pinch_physically_possible=True`), (2) Isaac Lab `CouplerSolver` contact-sensor + Newton 1.9 VBD DAT / `particle_self_contact_gap` parity, (3) deformable rendering surface support (`ovrtx` / `newton_optix`), and (4) live deformable Stage 1/2 certification |
| Legacy HOLDs (`cloth_half_fold_v0`, `cooperative_stack_cpu_v0`, Diffusion DAgger) | `HOLD` / `PARKED` | Unchanged from `docs/RTX5090_QUALIFICATION_RUNBOOK.md` |
