# Tasks, experts and demonstration workflow

Start here after [installation and asset setup](QUICKSTART.md). This walkthrough is for a first-time user who wants to choose a task, inspect the scene, make one simulation demonstration and its videos, then generate a larger dataset. It needs no physical SO-101 robot or teleoperation for the built-in scripted experts. Native physics and rendering do need the separately installed simulator, licensed robot assets and a suitable NVIDIA GPU.

**Private review, simulation only.** An expert is the scripted controller that generates candidate joint commands. A demonstration is recorded only after those commands pass the native physics checks. A trained policy is different: it learns from those recorded examples. The factory does not claim physical-robot performance.

## 1. Choose a task and inspect the environment (CPU)

The supported catalogue is intentionally small. Status describes the historical observed run, not a guarantee that your modified scene or hardware is qualified.

| Family / task ID | What both arms do | Route and readiness |
|---|---|---|
| Cube handover / `cube_handover_v1` | Left picks up red cube, hands it to right in midair; right places it in basket; both return home. | ScheduleGen, historical native Stage 1 + Stage 2 verified, including fresh normal 10/10. |
| Concurrent three-cube stacking / `cooperative_stack_bimanual_v1` | Right places the blue base while left pre-stages red; left stacks red while right pre-stages green; right finishes green and both retreat. | Native measured-boundary replanning; historical nominal 1/1 and a separate opt-in corrected randomized 1/1 both physically accepted **and exported**. New configurations require qualification. |
| Color sorting / `multicolor_cube_sort_v1` | Both arms sort Red/Blue directly, then genuinely transfer Green via table support to its same-colored platform and retreat. | Two independently reviewed randomized sources 993826 and 996800 passed strict native Stage 1 and Stage 2, 3,629 total rows (1,830 + 1,799), three 480×480 20 fps cameras per episode, each 9/9 hashes and zero causal leakage. Fixed color assignment and relay direction only, no generalized claim. Legacy `bimanual_cube_sort_v1` position-only 10/10 is separate. [Supported same-color relay](SUPPORTED_COLOR_RELAY.md). |
| Cloth folding / `bimanual_cloth_fold_v1` | Simultaneous corner pinch, lift and fold with tension. | CPU planning research; rigid-only Stage 1/2 blocked, no complete native certified export. |
| Loaded-box transfer | Both arms carry a loaded container; loose payload must stay inside. | Exact centered-forward native 1/1, three cameras and standard LeRobot v3 source export. [Task guide](HANDLED_BOX_SOURCE.md) |

See [current owner review and evidence](../REVIEW_STATUS.md). Do not infer a broader catalogue from internal task IDs in the source.

Run from the repository root in the CPU Python environment:

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python scripts/so101_factory.py doctor
python scripts/so101_factory.py list
python scripts/so101_factory.py inspect --task cube_handover_v1 \
  --profile canonical_n1 --allow-unqualified
python scripts/plan_environment.py --num-envs 1
```

The first two commands show the available tasks and dependencies. `inspect` reports allowed task overrides, scene/embodiment identity, camera intrinsics, compatible generators and limits. `plan_environment.py` describes the environment without launching the simulator. After acquiring local assets, its `--native-config-check --robot-usd-path "$PHYS"` option constructs the native Isaac Lab configuration on CPU; it does **not** verify physics or show a viewport.

The current shipped native factory is **headless** (runs without a graphical simulator window): Stage 1 disables cameras; Stage 2 uses real native cameras. Use the [graphical preview guide](GUI_PREVIEW.md) to inspect all three actual recorded cameras in a local browser. The separate kitless Newton RTX static scene viewer is verified on the RTX 5090 for handover; inspect the actual environment and move the viewport camera without running the expert or advancing physics. It is not an interactive environment editor. After an accepted singleton headless handover, the [live moving demo diagnostic](GUI_PREVIEW.md#3-run-one-real-guarded-handover-in-a-native-window) can repeat that exact source with real guarded physics and a native viewport. Neither a blueprint nor a CPU kinematic plan is a physics-verified demo.

## 2. Create your first candidate expert trajectory

### A. Handover (the easiest supported starting point)

ScheduleGen in this repo uses synthetic source skills, inverse kinematics (IK, joint angles that reach a desired pose), collision-aware motion planning and a mixed-integer linear program (MILP) for coordinated multi-arm timing; no recording of a person is required. This is the repo's own specialization, not a claim to replicate upstream ScheduleGen in full.

```bash
mkdir -p outputs
RUN=outputs/my-handover-first
mkdir "$RUN"   # Choose a new name each time; never overwrite a previous run.
SEED=997100    # Example unused fresh seed; if already used in your work, choose a new one.

python scripts/generate_schedulegen_demos.py \
  --categories cat1_normal --count-per-category 1 --seed-base "$SEED" \
  --cpu-workers 1 --dry-run

python scripts/generate_schedulegen_demos.py \
  --categories cat1_normal --count-per-category 1 --seed-base "$SEED" \
  --cpu-workers 1 --save-dir "$RUN/planner" --output-json "$RUN/planner_summary.json"
```

The dry-run checks the requested seed/category; the second command saves CPU candidate trajectories (NPZ: NumPy array archive). These are for inspection; neither produces native contact evidence or RGB. The native handover command in Step 3A regenerates its candidates from the same specified seed, settings and synthetic source. It does not consume this preview directory.

### B. Concurrent three-cube stack

This route uses a task-specific planner with a pinned Stage 0 plan bundle (not the handover ScheduleGen generator).

```bash
TASK=cooperative_stack_bimanual_v1
SEED=997200
RUN=outputs/my-$TASK-first
mkdir -p outputs
mkdir "$RUN"

python scripts/so101_factory.py inspect --task "$TASK" \
  --profile canonical_n1 --allow-unqualified
python scripts/so101_factory.py plan --task "$TASK" \
  --profile canonical_n1 --category randomized --count 1 \
  --seed-base "$SEED" --cpu-workers 1 --allow-unqualified \
  --out-dir "$RUN/plans" --json > "$RUN/plan.json"
python scripts/so101_factory.py stage1-bridge --bundle-dir "$RUN/plans" \
  --task "$TASK" --profile canonical_n1 --json > "$RUN/bridge_cpu.json"
```

Check `planned_count`, `failed_count` in `plan.json`. Each successful plan has a JSON/NPZ pair and the directory has `plan_job_manifest.json`. The bridge independently verifies the plan hashes and task/scene identity. Without licensed assets it reports `BRIDGE_VERIFIED_CPU_ONLY`, **not** `live_dispatch_ready`. This example seed has actual CPU plan and bridge evidence in the current private source. The three-cube task replans its subsequent phases from physically measured tower poses in Stage 1; the CPU preview alone does not prove the tower will be stable.

### C. Same-color sorting (source-specific route)

Use the [supported same-color relay guide](SUPPORTED_COLOR_RELAY.md) to verify and run one of the two exact reviewed admitted sources. It needs the separately authorized plan bundle, source certificate, matching calibrated assets and raw native guard evidence. Fresh arbitrary sorting seeds/assignments are not yet a qualified turnkey route. The legacy position-based two-cube sorting API is retained only for historical regression; it is not the approved same-color benchmark.

## 3. Physically certify one demonstration (GPU, simulation)

Complete [licensed dual-asset preparation](ASSETS_AND_LICENSES.md) and [environment setup](ENVIRONMENT.md). Use the **native simulator Python** here and below for the GPU owner, not the minimal CPU venv. Fill in absolute paths for your own assets and the independently reviewed manifest SHA-256:

```bash
SIM_PY=/absolute/path/to/native-simulator-venv/bin/python
PHYS=/absolute/path/to/physical_robot_geometry.usd
ANA=/absolute/path/to/analytical_camera_robot.usda
MAN=/absolute/path/to/portable_analytical_manifest.json
MSHA=REPLACE_WITH_REVIEWED_MANIFEST_SHA256
CAP=16384  # example bounded N=1 total VRAM cap; choose for your measured hardware.
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
assets=(--robot-usd-path "$PHYS" --analytical-usd-path "$ANA" \
  --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA")
common=(--num-cert-envs 1 --num-render-envs 1 --resolution 480x480 \
  --renderer-variant ovrtx_pathtraced --wall-s 900 --max-total-vram-mib "$CAP")
"$SIM_PY" scripts/so101_factory.py doctor "${assets[@]}"
```

Do not assume the sample 16 GiB cap implies any device is qualified. Stop if asset checks, GPU admission, reset, torque/contact/clearance, or measured physical success fail.

### A. Handover

Reuse Step 2A's `RUN` and `SEED`. Preview and physically certify the same requested settings:

```bash
TASK=cube_handover_v1
handover=(--task "$TASK" --categories cat1_normal --count-per-category 1 \
  --seed-base "$SEED" --quota-tight --quota-per-category 1 --cpu-workers 1)

"$SIM_PY" scripts/run_two_stage_factory.py --mode plan_only \
  "${handover[@]}" "${common[@]}" "${assets[@]}" --out-dir "$RUN/s1"

CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py --mode stage1_only \
  "${handover[@]}" "${common[@]}" "${assets[@]}" --out-dir "$RUN/s1" \
  --execute --explicit-go
```

### B. Concurrent three-cube stack

Reuse Step 2B's `TASK`, `RUN`, and saved plan. Verify with the real assets; then execute only the exact reviewed bundle.

```bash
"$SIM_PY" scripts/so101_factory.py stage1-bridge --bundle-dir "$RUN/plans" \
  --task "$TASK" --profile canonical_n1 "${assets[@]}" --require-dual-assets \
  --json > "$RUN/bridge_live.json"

BMSHA=$("$SIM_PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["live_dispatch_ready"]; print(d["bundle_manifest_sha256"])' "$RUN/bridge_live.json")

CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py --mode stage1_only \
  --task "$TASK" --plan-bundle-dir "$RUN/plans" \
  --expected-bundle-manifest-sha256 "$BMSHA" "${common[@]}" "${assets[@]}" \
  --allow-unqualified-task --out-dir "$RUN/s1" --execute --explicit-go
```

The optional measured-grasp correction for the concurrent three-cube task is **OFF by default**. Its separately reviewed source capture and corrected run require the exact genuine local source certificate and SHA-256; see [hard3 measured-grasp opt-in](HARD3_MEASURED_GRASP_OPTIN.md). It is not a switch that makes arbitrary trajectories valid.

## 4. Render the certified demonstration and open the videos (GPU)

Stage 1 stores measured 20 Hz joint position/velocity, applied commands, object states and an acceptance/rejection ledger. Stage 2 replays **accepted measured states only** with real native cameras; it is not a learned-policy rollout. It requires Stage 1 owner release and a valid certificate. Never edit a rejected receipt to obtain video or labels.

```bash
S1="$RUN/s1"
S2="$RUN/s2"
RECEIPT="$S1/stage1_cert/stage1_cert_receipt.json"
OWNER="$S1/owner_receipt.json"
"$SIM_PY" scripts/so101_factory.py certify-gate --stage1-receipt "$RECEIPT" \
  --owner-receipt "$OWNER" --task "$TASK" "${assets[@]}" --json
R_SHA=$(sha256sum "$RECEIPT" | cut -d' ' -f1)
R_DIGEST=$("$SIM_PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["provenance"]["run_request_digest"])' "$RECEIPT")
extra=()
if [ "$TASK" != cube_handover_v1 ]; then extra=(--allow-unqualified-task); fi

# Add no --execute flags for a CPU-only plan check.
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py --mode stage2_only \
  --task "$TASK" --stage1-receipt "$RECEIPT" --stage1-owner-receipt "$OWNER" \
  --expected-stage1-receipt-sha256 "$R_SHA" \
  --expected-stage1-run-request-digest "$R_DIGEST" \
  "${common[@]}" "${assets[@]}" "${extra[@]}" --out-dir "$S2" \
  --execute --explicit-go
```

If the gate fails, inspect Stage 1; a failed receipt must not be bypassed. The result is a LeRobot v3 dataset with video filenames under three camera folders. Open the overview clip in any MP4 player, for example on Linux:

```bash
find "$S2/dataset/lerobot_v3_dataset/videos" -name '*.mp4' | sort
# With a desktop viewer installed:
xdg-open "$S2/dataset/lerobot_v3_dataset/videos/observation.images.overview/chunk-000/file-000.mp4"
```

The overview and left/right wrist streams are synchronized at 20 Hz, 480×480 in this example. Open the actual recorded views together with common playback controls:

```bash
python scripts/preview_demo.py --dataset-dir "$S2/dataset/lerobot_v3_dataset" \
  --out "$RUN/preview.html"
```

See [GUI preview](GUI_PREVIEW.md) for the optional verified static and moving native handover viewports. Recorded footage is not live physics control.

## 5. Generate a batch of fresh clean demos

After a successful one-demo run and quality check, start a fresh batch output path. For handover use **only `cat1_normal`** for clean demonstrations; this is the normal seed-varied workspace sampling route. Increase `--count-per-category` to 10, then 100 when your hardware is verified. `--num-cert-envs` and `--num-render-envs` set simultaneous native environments, not number of examples. Keep N=1 until resource and multi-environment isolation checks pass; optional N=16 and larger profiles have separate measured evidence. Read [hardware ceilings](ADAPTIVE_HARDWARE_CEILINGS.md).

```bash
RUN=outputs/my-clean-handover-10
mkdir "$RUN"
SEED=997500
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/run_two_stage_factory.py --mode full \
  --task cube_handover_v1 --categories cat1_normal --count-per-category 10 \
  --seed-base "$SEED" --quota-tight --quota-per-category 10 --cpu-workers 2 \
  "${common[@]}" "${assets[@]}" --out-dir "$RUN/full" --execute --explicit-go
```

`full` runs the guarded Stage 1 and Stage 2 owner sequence; inspect actual accepted counts, not merely the requested target. A rejected attempt remains in the ledger. For separate Stage 1/2 runs, use Steps 3–4 with the same higher count and fresh output names.

For the concurrent three-cube stack repeat Step 2B with `--category randomized --count 10` (up to 20 plans per beginner CLI invocation) and a distinct unused seed, then Steps 3B–4. This is a route to test your own randomized batch, **not** a claim that all 10 will physically succeed. If no valid plans or certificates are returned, inspect the failure before rendering or scaling. The stack route uses the plan bundle to define randomization; do **not** pass `--categories randomized` to the native owner parser.

### Scripted corrective trajectories: handover only

The handover generator also offers deliberate pickups or transfers requiring expert backoff/re-approach under the same native safety checks:

```bash
python scripts/generate_schedulegen_demos.py \
  --categories cat2_pickup_corr cat3_handover_corr cat4_dual_corr \
  --count-per-category 1 --seed-base 971000 --cpu-workers 1 --dry-run
```

Use separate fresh directories and seeds for each category, and substitute its exact category in Steps 2A and 3A. Never change the original clean dataset. This is scripted corrective synthesis, **not** a verified on-policy DAgger training recipe. [Corrective demonstrations](CORRECTIVE_DEMONSTRATIONS.md) lists the labels and gates; [DAgger update procedure](DAGGER_UPDATE_PROCEDURE.md) explains the pending research and why failed rollouts cannot simply become successful labels. Other tasks do not inherit these handover-specific corrective categories.

## 6. Check the generated files and prepare training data

For separate Stage 1/2 the typical directory structure is:

```text
outputs/my-task/
  plans/                         # Optional rigid CPU plan bundle
    plan_job_manifest.json
    <task>_<category>_seed<id>.json
    <task>_<category>_seed<id>.npz
  s1/
    owner_receipt.json
    stage1_cert/
      stage1_cert_receipt.json
      <category>_seed<id>_cert.npz
  s2/
    owner_receipt.json
    dataset/
      dataset_manifest.json
      lerobot_v3_dataset/
        data/chunk-000/file-000.parquet
        meta/info.json, stats.json, tasks.parquet, episodes/
        videos/observation.images.overview/
        videos/observation.images.left_wrist/
        videos/observation.images.right_wrist/
```

With `--mode full` the two stage trees share the same run output directory. Parquet stores tabular numeric data, metadata describes dataset dimensions and normalization, and the MP4s live under per-camera directories.

```bash
DATA="$S2/dataset/lerobot_v3_dataset"
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/verify_dataset.py \
  --dataset-dir "$DATA" --require-causal-36d
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/so101_factory.py report \
  --stage1-receipt "$RECEIPT" --stage1-owner "$OWNER" \
  --stage2-dir "$S2" --robot-usd "$PHYS" --out "$RUN/quality_report.json"
```

Use the full report (not `--container-only`) for video decoding, integrity and causal checks. If the minimal simulator venv lacks the media or Parquet dependencies, use the installed native LeRobot Python that provides them. Follow [quality report](FACTORY_QUALITY_REPORT.md) for evidence and [training and inference](TRAINING_AND_INFERENCE.md) for ACT/Diffusion workflows. The separate published-style Clean100 derivative uses 12D measured state/actions and does **not** contain the historical leaking 36D feature; use `--require-causal12-only` for that derivative, not for new causal-36D factory exports. See [Clean100](DATA_AND_CLEAN100.md) and [VLA/WAM adapters](VLA_WAM_ADAPTERS.md).

## 7. Make it your own: where to change things

Start from an existing configuration and change one parameter at a time. Use `inspect` for allowed override keys and actual limits; only edit compatible config values. Choose fresh output, retain a baseline and requalify any changed scene, camera, generator or physics setting.

| What to customize | Start with |
|---|---|
| Task ID, generator, hardware/environment profile, count, seed, camera resolution | [example YAML config directory](../configs/factory/examples/), [hardware profiles](../configs/factory/hardware_profiles.json), [config validation](../src/bimanual_so101/factory/config_loader.py) |
| Scene objects, target regions, randomization axes and expert trajectories | [task implementations](../src/bimanual_so101/factory/tasks/), especially [handover](../src/bimanual_so101/factory/tasks/cube_handover.py), [concurrent stack](../src/bimanual_so101/factory/tasks/cooperative_stack_bimanual.py), [same-color sorting](../src/bimanual_so101/factory/tasks/multicolor_cube_sort.py) |
| ScheduleGen source extraction, workspace and motion scheduling | [ScheduleGen source directory](../src/bimanual_so101/schedulegen/), [skill extractor](../src/bimanual_so101/schedulegen/skill_extractor.py), [workspace sampler](../src/bimanual_so101/schedulegen/workspace_sampler.py), [motion planner](../src/bimanual_so101/schedulegen/motion_planner.py), [MILP scheduler](../src/bimanual_so101/schedulegen/milp_scheduler.py), [pipeline](../src/bimanual_so101/schedulegen/pipeline.py) |
| Robot, camera presets and geometry | [core](../src/bimanual_so101/core/), [simulation](../src/bimanual_so101/sim/), [camera specs](../configs/camera_specs.json), [arm presets](../configs/arm_layout_presets.json), [home poses](../configs/home_pose_presets.json) |
| New expert integration, interface contracts and native evaluator | [generator registry](../src/bimanual_so101/factory/generators.py), [task contracts](../src/bimanual_so101/factory/contracts.py), [native scene builders](../src/bimanual_so101/sim/task_scene_builders.py), [task evaluators](../src/bimanual_so101/factory/task_evaluators.py), [solver guards](../src/bimanual_so101/sim/solver_guards.py) |
| Certification, render, data export | [two-stage owner CLI](../scripts/run_two_stage_factory.py), [native factory](../src/bimanual_so101/data/batched_factory.py), [LeRobot exporter](../src/bimanual_so101/data/lerobot_v3_exporter.py), [dataset validator](../scripts/verify_dataset.py) |

For a completely new task, use the [newcomer custom-task example](../examples/newcomer_custom_task/README.md) and [build your own](BUILD_YOUR_OWN.md). Its CPU-only example demonstrates the plugin contract; it is not an additional supported native task. Implement task geometry and a generator, then actual native scene/contact bindings, strict physical evaluator, calibrated actuator/joint/camera safety and measured-state export before claiming that your new task is a demonstration. The existing expert source can be reused, but rigid object transforms cannot automatically replace deformable cloth contact/mesh evidence.

This walkthrough was parser-checked; the example handover actually generated one 823-control CPU candidate (seed 997100), the environment preview ran, and both rigid randomized one-plan/bridge paths passed CPU validation (seeds 997200 and 997300). It does not claim a fresh GPU run for the written examples. Historical native results, limitations, rights, and release status are tracked separately in [REVIEW_STATUS.md](../REVIEW_STATUS.md).

## Centered-forward loaded-box source route

Use the [source-specific task guide](HANDLED_BOX_SOURCE.md) for the exact authorized local scene, static inspection and one real guarded expert with three-camera capture, then CPU standard LeRobot export. Generic randomization is not qualified.
