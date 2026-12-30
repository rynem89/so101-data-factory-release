# Factory CLI

The common entry point is `scripts/factory.py`. It uses the existing guarded native planners, simulator, exporter and model owners. It does not replace their implementations or remove any safety checks.

```bash
python scripts/factory.py list
python scripts/factory.py describe --task handover
python scripts/factory.py view --task handover --mode info --check
```

| Command | Input → output |
|---|---|
| `view` | Task/scene settings → initial native scene inspector (or synchronized recorded camera playback) |
| `expert` | One task/seed → actual guarded scripted attempt, trajectory and accepted-only video export |
| `generate` | Fresh seed range and one category → many bounded expert plans, certified subset plus rejection ledger |
| `export` | Accepted physical certificate → synchronized RGB and causal LeRobot v3; or check existing dataset |
| `train` | Immutable verified dataset + native recipe → checkpoint/optimizer/scheduler receipts |
| `evaluate` | Exact checkpoint → guarded closed-loop simulation outcomes |

The default command prints a shell-safe CPU check and real execution command without running either. `--check` executes the underlying CPU preflight. `--execute --explicit-go` starts the existing owner in the current terminal only when all required inputs are present; use a separate terminal to see its output. A failed command returns nonzero; don't substitute a rejected plan or receipt. Set `--python` to the correct venv interpreter (do not resolve a virtualenv's executable symlink). No downloads or cloud allocations are performed by the front door.

## 1. Choose a task

| Task ID used at the front door | What is supported? |
|---|---|
| `handover` | Full native scripted handover, data and training/evaluation reference |
| `stack` | Concurrent three-cube stacking; reviewed source-specific N1 qualification |
| `sorting` | Three-color supported table relay; independently reviewed N1 sources only |
| `cloth` | Exploratory deformable research; native factory and dataset HOLD |
| `box` | Exact centered-forward loaded-box source: static preview, guarded headless N1 capture and separate CPU standard export |

See [task and demo workflow](TASKS_AND_DEMO_WORKFLOW.md), [environment and cameras](ENVIRONMENT.md), [SO-101 calibration](SO101_HARDWARE_AND_SIM_CALIBRATION.md), and [build a custom expert](BUILD_YOUR_OWN.md). Both arms coordinate task phases; no claim that an unsupported task can be made valid simply by changing a YAML field. For stack/sort, keep a reviewed Stage 0 job bundle and its independently reviewed manifest digest. These routes do not accept bulk generation or arbitrary reassignment.

## 2. Prepare the local simulator and view the scene

Follow the [quickstart](QUICKSTART.md) and [local licensed asset preparation](ASSETS_AND_LICENSES.md). Use the separate simulator Python and native robot assets; the CPU planner alone doesn't supply them.

```bash
SIM_PY="$PWD/.venv-sim/bin/python"
TRAIN_PY="$PWD/.venv-train/bin/python"  # use your actual pinned native LeRobot venv
ASSET_ROOT=/absolute/path/to/portable_dual_assets
ASSET_SHA=REPLACE_WITH_REVIEWED_ANALYTICAL_MANIFEST_SHA256
RUN=outputs/my-first-handover

# Optional real native CPU configuration check
python scripts/factory.py view --task handover --python "$SIM_PY" \
  --asset-root "$ASSET_ROOT" --manifest-sha "$ASSET_SHA" \
  --seed 991100 --out "${RUN}-view" --check

# Actual static GUI, no physical controls; one bounded native inspector
python scripts/factory.py view --task handover --python "$SIM_PY" \
  --asset-root "$ASSET_ROOT" --manifest-sha "$ASSET_SHA" \
  --seed 991100 --out "${RUN}-view" --execute --explicit-go
```

The static inspector is different from a moving demonstration. `--capture-sensors --view perspective|overview|left_wrist|right_wrist` requests the actual native cameras; the output stores all three original 480×480 RGB images plus measured camera geometry. The handover viewer accepts its configured seed. Stack and same-color sorting have their own exact reviewed initial source configurations (stack seed 991050, sorting seed 996800), previewed before physical settling, with no control steps. Use an accepted Stage1 output or the pinned plan bundle and digest. Arbitrary seeds are not accepted.

```bash
# Exact reviewed source: the owner and worker receipt recover the original bundle.
python scripts/factory.py view --task sorting --source-run outputs/accepted-sorting-stage1 \
  --python "$SIM_PY" --asset-root "$ASSET_ROOT" --manifest-sha "$ASSET_SHA" \
  --capture-sensors --view overview --out outputs/sorting-preview --check

# For an authorized bundle without a receipt, use --plan-bundle and --bundle-sha instead.
# Substitute the reviewed seed's actual directory and canonical manifest digest.
```

Repeat with `--execute --explicit-go` for the guarded static window. A moved or mismatched source bundle fails before launching. Other tasks without matching static viewers can use their recorded native clips; do not substitute position-only sorting for same-color sorting. See [GUI and three-camera playback](GUI_PREVIEW.md).

The canonical live handover recipe is OVPhysX + OVRTX, 60 Hz physics / 20 Hz control, stock calibrated PD/effort profile, 480×480 RGB overview and two wrist streams, 12 absolute joint-target radians. The CPU plan supports proposed `--resolution`, `--overview-preset`, `--camera-pose`, and `--workspace` configuration; noncanonical live camera settings require independent qualification. Use [hardware/performance](HARDWARE_AND_PERFORMANCE.md) to measure RAM, memory, worker count and batch capacity; do not loosen physics limits or assume higher resolution/more worlds are faster. The front door deliberately bounds cert/render worlds at 16 and planner workers at 12. Other validated advanced profiles use the native tools directly.

## Source-specific loaded-box preview and capture

Prepare the exact authorized local source with [Loaded-box source](HANDLED_BOX_SOURCE.md). This is the approved task-local layout, not the canonical handover mount or a configurable box generator. The existing native reference carried and placed the box with all 20 loose parts retained, and the corresponding actual capture exported 843 synchronized rows; this doesn't promise a new run succeeds. Use the code digest from the real CPU preflight, never a copied old digest. The static inspector always captures all three native cameras.

```bash
BOX_SOURCE=/absolute/path/to/prepared_box_source
# --check prints actual code_sha256; copy the freshly returned value below.
python scripts/factory.py view --task box --python "$SIM_PY" \
  --box-source "$BOX_SOURCE" --robot-asset-root "$ASSET_ROOT" \
  --view overview --out outputs/box-view --check
BOX_CODE=REPLACE_WITH_ACTUAL_PREFLIGHT_CODE_SHA256
python scripts/factory.py view --task box --python "$SIM_PY" \
  --box-source "$BOX_SOURCE" --robot-asset-root "$ASSET_ROOT" \
  --view overview --code-sha "$BOX_CODE" --out outputs/box-view --execute --explicit-go

# Guarded headless expert captures real motion, action/state and 3 RGB streams.
python scripts/factory.py expert --task box --python "$SIM_PY" \
  --box-source "$BOX_SOURCE" --robot-asset-root "$ASSET_ROOT" \
  --out outputs/box-capture --check
# Copy this expert preflight's actual code_sha256; execute uses its fixed native owner.
python scripts/factory.py expert --task box --python "$SIM_PY" \
  --box-source "$BOX_SOURCE" --robot-asset-root "$ASSET_ROOT" \
  --code-sha "$BOX_CODE" --out outputs/box-capture --execute --explicit-go
```

The native box owner uses N1, 600 seconds, 24 GiB absolute VRAM and a bounded desktop allowance. Separate static preview has bounded display/wall controls. Do not set generic handover seed or resource sweeping options for this exact source. Moving live GUI and bulk box generation are not supported. For video playback, use `view --task box --mode recorded --video-dir outputs/box-capture --out outputs/box-preview.html --execute --explicit-go`.

After a fresh successful capture by this exact native owner, obtain and review the SHA-256 of `outputs/box-capture.owner.json`, then convert without another physics or rendering run:

```bash
BOX_OWNER_SHA=REPLACE_WITH_REVIEWED_OWNER_SHA256
python scripts/factory.py export --task box --python "$SIM_PY" \
  --source-run outputs/box-capture --owner-sha "$BOX_OWNER_SHA" \
  --out outputs/box-data --check
# Then the same command with --execute --explicit-go (CPU-only conversion).
```

The converter verifies the same native capture path, code, physical receipt and causal arrays, then writes `outputs/box-data/dataset` plus an exact source export receipt. An earlier different code/path owner is not silently treated as the new capture. Already exported standard data can be schema-checked with `export --task box --format verify --dataset outputs/box-data/dataset --check`. This source-specific export is not generic Stage2; the fresh Cosmos recipe below requires actual Stage2 sidecars. To verify an accepted source export for model input readiness, use the separate CPU-only verifier (no training or evaluation):

```bash
BOX_EXPORT_SHA=REPLACE_WITH_REVIEWED_SOURCE_EXPORT_RECEIPT_SHA256
COSMOS_HUB=/absolute/path/to/huggingface/hub
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src" \
  "$TRAIN_PY" scripts/verify_box_source_training_cpu.py \
  --export-root outputs/box-data --export-sha "$BOX_EXPORT_SHA" \
  --owner-sha "$BOX_OWNER_SHA" --hub-cache "$COSMOS_HUB" \
  --out outputs/box-data-cpu-proof
```

This checks the exact export receipt and owner, all original payload bytes, real ACT/Diffusion/Cosmos data and processor input compatibility, and produces a separate proof. It does not fabricate generic Stage2 receipts, admit the box to generic `train --data-profile fresh`, perform optimizer updates, or qualify any policy score. See [Loaded-box source](HANDLED_BOX_SOURCE.md).

## 3. Run your first real scripted demonstration

ScheduleGen generates and schedules coordinated trajectories from expert source motion, phase/subtask structure and geometry. It is a scripted expert generator, not a policy training method.

```bash
# --check before --execute. Use a fresh output, unused seed and a measured GPU cap each run.
python scripts/factory.py expert --task handover --mode headless --python "$SIM_PY" \
  --asset-root "$ASSET_ROOT" --manifest-sha "$ASSET_SHA" \
  --seed 985100 --vram-cap 16384 --out "${RUN}-expert" --check

python scripts/factory.py expert --task handover --mode headless --python "$SIM_PY" \
  --asset-root "$ASSET_ROOT" --manifest-sha "$ASSET_SHA" \
  --seed 985100 --vram-cap 16384 --out "${RUN}-expert" --execute --explicit-go
```

The actual owner certifies one candidate at N1 and renders only if accepted; success is not guaranteed. `--stage1-only` runs certification without render. The source trajectory/receipt lives in `stage1_cert/`, plus `owner_receipt.json`; the completed export is `dataset/lerobot_v3_dataset/` with `dataset/sha256_manifest.json`. A rejection belongs in the ledger, never in a training demo.

For an interactive moving GUI, use an accepted singleton N1 native expert source before asking for the moving viewer:

```bash
python scripts/factory.py expert --task handover --mode gui --python "$SIM_PY" \
  --source-run "${RUN}-expert" --out "${RUN}-moving-view" --check
```

The native moving plan checks the actual accepted receipt, exact applied targets, original worker/asset hashes, and requires a separate reviewed plan-bound approval. Follow [moving GUI runbook](GUI_PREVIEW.md) for `--approval` and `--approval-sha`. This GUI repeat is a diagnostic, not an alternative dataset admission.

## 4. Generate and separate normal versus corrective trajectories

```bash
python scripts/factory.py generate --task handover --python "$SIM_PY" \
  --asset-root "$ASSET_ROOT" --manifest-sha "$ASSET_SHA" \
  --category normal --seed 985200 --count 10 --workers 8 \
  --cert-envs 4 --render-envs 4 --vram-cap 24576 --out outputs/normal10 --check
```

Replace `--check` with `--execute --explicit-go` for actual Stage1; add `--render` only when you also want accepted-only Stage2 from that same owner. Scale after measured N1 proof. `--count` is requested attempts, not accepted yield. Seed ranges are checked against reserved training/evaluation pools. **Keep categories in separate output directories** and distinct seed ranges:

- `normal`: normal, non-corrective source skills (`cat1_normal`).
- `pickup`: planned pickup correction/backoff.
- `handover`: planned handover correction/backoff.
- `dual`: both scripted corrections.

An optional `--source-parquet` supplies an authorized compatible local expert skill input. A user-written correction algorithm needs its own task/expert implementation and physical qualification; arbitrary recovery scripts are not automatically accepted. See [corrective demonstrations](CORRECTIVE_DEMONSTRATIONS.md). These scripted categories are not collected on-policy DAgger.

For stack use `expert --task stack --plan-bundle ... --bundle-sha ...` with N1, one CPU worker and reviewed exact assets. The optional `--capture-correction-source` or `--correction-source ... --correction-sha ...` are mutually exclusive measured-grasp routes. For sorting use `expert --task sorting --plan-bundle ... --bundle-sha ... --relay-reference ...`; the native gate admits only the explicitly reviewed source identities. See [measured stack correction](HARD3_MEASURED_GRASP_OPTIN.md) and [same-color relay](SUPPORTED_COLOR_RELAY.md). These source-specific commands stop after Stage1; export separately.

## 5. Export or reuse the accepted dataset

```bash
# Stage1 -> Stage2 (skip this if your full expert/generate command already exported)
python scripts/factory.py export --task handover --python "$SIM_PY" \
  --source-run outputs/normal10 --asset-root "$ASSET_ROOT" --manifest-sha "$ASSET_SHA" \
  --out outputs/normal10-rendered --check
# Then repeat with --execute --explicit-go.

# Already exported? Read-only owner/payload hashes and causal schema, no rerender:
python scripts/factory.py export --task handover --format verify \
  --source-run "${RUN}-expert" --check

# Three-camera recorded playback (use actual dataset directory):
python scripts/factory.py view --task handover --mode recorded \
  --dataset "${RUN}-expert/dataset/lerobot_v3_dataset" \
  --out "${RUN}-preview.html" --execute --explicit-go
```

Stage2 is the standard native supervised-learning export: measured joint state, q/qd/previous actual applied target (causal 36D auxiliary), 12D applied action and synchronized three-camera MP4. The ACT/Diffusion native recipes consume this LeRobot v3 layout and the chosen policy input subset, not a second generated trajectory format. Teacher object states remain in certification evidence, not camera-policy observations. A clean causal12 derivative is also supported for those recipes; select `--causal12` for its schema check. [Data format and quality checks](DATA_AND_CLEAN100.md).

To verify a fresh native Stage2 dataset outside its run folder, specify `--dataset /path/to/lerobot_v3_dataset --manifest /path/to/sha256_manifest.json --manifest-sha <trusted-digest>` with `export --format verify --check`. The native verifier checks full payload, causal rows, cameras and metadata; `--causal12` keeps its separate exact derived-manifest route.

For an exact sorting source, add the independently reviewed `--proof /path/to/source-proof.json --proof-sha <exact-reviewed-digest>`. A successful new source must be independently admitted; constructing a new proof is not qualification. The [exact Clean100 native Cosmos reference](COSMOS3_EDGE_RANK32.md) remains distinct from the fresh Stage2 custom training path below. Third-party VLA/WAM support is [adapter/recipe-specific](VLA_WAM_ADAPTERS.md).

## 6. Train a native model

Set paths to a complete actual dataset, its payload manifest and trusted SHA, and licensed native cached ResNet18 backbone. Select a fresh output. New factory data is a custom experiment, not exact reference benchmark reproduction.

```bash
DATA="${RUN}-expert/dataset/lerobot_v3_dataset"
DATA_SHAFILE="${RUN}-expert/dataset/sha256_manifest.json"
DATA_SHA=REPLACE_WITH_REVIEWED_DATASET_MANIFEST_SHA
BACKBONE=/absolute/path/to/resnet18-f37072fd.pth

python scripts/factory.py train --model act --python "$TRAIN_PY" \
  --dataset "$DATA" --manifest "$DATA_SHAFILE" --manifest-sha "$DATA_SHA" \
  --backbone "$BACKBONE" --data-profile fresh --out outputs/act-custom --check

python scripts/factory.py train --model diffusion --python "$TRAIN_PY" \
  --dataset "$DATA" --manifest "$DATA_SHAFILE" --manifest-sha "$DATA_SHA" \
  --backbone "$BACKBONE" --data-profile fresh --out outputs/diffusion-custom --check
```

These are native recipe previews; a single episode is useful for format debugging, not adequate training evidence. For production, independently verify corpus adequacy and quality. Choose `--data-profile historical` only for the exact pinned reference corpus; custom and causal12 derivatives are labeled separately. Run with `--execute --explicit-go` after native admission. ACT adaptive batch/draw and continuation controls: `--phys-batch`, `--eff-batch`, `--target-draws`, `--start-draws`, `--resume`. Diffusion: `--stage initial_12p5k|cont_16k|tail_32k`, `--resume`, `--resume-config`, `--start-step` and `--gate-stop`. No cross-model optimizer resumes. Native Cosmos has two separate fresh-start routes. Exact reference corpus uses `--data-profile causal12` or `historical` and the pinned reference recipe. Fresh native Stage2 data uses `--data-profile fresh` with the complete manifest, actual Stage2 sidecars and the same pinned runtime/base cache. This custom path has actual CPU qualification on handover and same-color sorting datasets; no new GPU training outcome is claimed. Native row task prompts remain unchanged, actual valid sampler rows and draws are reported, and reference scores are not transferred. Example:

```bash
# Use the native LeRobot/Cosmos Python with the pinned offline cache.
COSMOS_HUB=/absolute/path/to/huggingface/hub
COSMOS_RECEIPT=outputs/cosmos-custom-cpu.json
python scripts/factory.py train --task handover --model cosmos --data-profile fresh \
  --python "$TRAIN_PY" --dataset "$DATA" --manifest "$DATA_SHAFILE" --manifest-sha "$DATA_SHA" \
  --hub-cache "$COSMOS_HUB" --updates 1000 --save-every-applied 500 \
  --cpu-receipt "$COSMOS_RECEIPT" --out outputs/cosmos-custom --check
# Review CPU proof, then repeat with --cpu-receipt-sha <reviewed-sha> --execute --explicit-go.
```

The true native owner binds the exact proof and output path, 32-rank recipe and fixed safety/resource checks. `--updates` means applied optimizer updates, not microsteps. Use `--check` without `--cpu-receipt` for plan-only. No generic Cosmos resume or new-task closed-loop score is offered. See [native training recipes](TRAINING_RECIPES.md) and [cloud training only](CLOUD_TRAINING.md).

## 7. Evaluate an actual checkpoint

```bash
python scripts/factory.py evaluate --model diffusion --python "$SIM_PY" \
  --lerobot-python "$TRAIN_PY" --checkpoint /absolute/path/to/ema_checkpoint \
  --asset-root "$ASSET_ROOT" --manifest-sha "$ASSET_SHA" \
  --split dev4 --out outputs/policy-dev4 --check
```

Use the existing locked owner after explicit execution approval; start with development seeds, not locked40 selection. ACT locked40 needs the reviewed selection and evidence digest (`--selection`, `--selection-sha`, `--evidence-root`); standalone unselected diagnostics require `--diagnostic`. The native portable Cosmos route is a separate fixed dev4 with its reviewed no-motion and plan approval artifacts (`--qualification`, `--qualification-sha`, `--approval`, `--approval-sha`); see [portable Cosmos evaluation](COSMOS3_PORTABLE_EVALUATION.md). No whole-task policy evaluator is qualified for the other task families.

**Strict1050:** verified pickup/lift, handover, clean basket placement and both arms back home for 3 s within 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. **Strict900:** same within 45 s. **Relaxed RW+retreat:** same full task within 82.5 s, slip logged rather than automatically failed, clean 0.5 s basket settle and 3 s simultaneous resting cube + both arms home; all hard physical guards remain active. These are simulation outcomes, not hardware performance. See [exact evaluator predicates and frozen reference evidence](EVALUATION_AND_RESULTS.md).

The factory is currently an owner-private review; source, asset, dataset and model rights must be cleared separately before redistribution.
