# Build a local SO-101 bimanual simulation and ScheduleGen expert

The repository contains the scene construction, calibration definitions, object-relative skill templates, IK/MILP planner, two-stage physics/render factory, and policy evaluation/training recipes. It does **not** bundle licensed NVIDIA robot USDs/MDL, vendor wheels, the historical dataset or trained weights. No physical robot operation is implied. CPU planning can be used without a GPU, without robot USD, and without a seed demonstration. Live simulation needs local licensed assets and the appropriate NVIDIA runtime; we have not performed a fresh dependency install or a fresh-clone live GPU test.

## 1. Local setup (checkout-based, not a self-contained wheel)

Use Linux/Python 3.12.16 as the qualified version. Install a local environment using your package manager (e.g. uv). The repository's base project declares numpy, scipy, pyarrow and pillow; source-tree commands find JSON config/assets relative to the checkout. A CPU-only planner environment can be prepared from the base dependencies plus pytest:

```bash
# In the checkout, dependency acquisition is explicit and separate from offline tests.
uv venv --python 3.12.16 .venv-cpu
uv pip install --python .venv-cpu/bin/python -e '.[dev]'
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv-cpu/bin/python scripts/check_env.py
.venv-cpu/bin/python scripts/plan_environment.py --num-envs 1
.venv-cpu/bin/python scripts/generate_schedulegen_demos.py --categories cat1_normal --count-per-category 1 --seed-base 980501 --cpu-workers 1 --dry-run
```

This is a dependency recipe, not a claim that a clean external installation was exercised. CPU blueprint and real planning were tested from the current checkout with already installed dependencies. For actual simulation use separate Python environments: [qualified simulation package list](../configs/requirements-sim.txt) and [qualified LeRobot package list](../configs/requirements-lerobot.txt); do not install both torch stacks together. The simulation package indices are configured in `pyproject.toml` (PyPI, NVIDIA and CUDA PyTorch). Obtain any vendor packages under the applicable license; availability and dependency resolution depend on platform and index access. A user with access may try:

```bash
uv venv --python 3.12 .venv-sim
uv --no-config pip install --python .venv-sim/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r configs/requirements-sim.txt -e .
uv venv --python 3.12 .venv-train
uv --no-config pip install --python .venv-train/bin/python \
  -r configs/requirements-lerobot.txt "peft>=0.14.0" -e .
export TRAIN_PY="$PWD/.venv-train/bin/python"
```

Compare the actual installed versions with the qualified requirements lists before exact benchmark claims. Install ffmpeg/ffprobe locally for actual synchronized three-camera recording. Do not run an online model download as part of an offline experiment. Full CPU tests use the already installed simulation environment and require both offline flags.

## 2. Choose/inspect environment geometry

`scripts/plan_environment.py` is a CPU-only inspection and optional native config constructor (never creates a simulator):
```bash
.venv-cpu/bin/python scripts/plan_environment.py --num-envs 4 --environment-profile m16_hybrid_legacy_overhead_v1 --out /tmp/so101_environment_blueprint.json
```
The blueprint reports geometry, action/calibration contract, versioned config hashes, camera rig, 20/60Hz timing, and whether a local robot USD matches the historical qualified SHA. The actual runtime constructs the native scene in `src/bimanual_so101/sim/newton_runtime.py::build_m16_closed_loop_scene_cfg`. The benchmark uses the hybrid legacy overhead profile; the alternative M16 profile is available for inspection but not equivalent to the benchmark. Use the supported profile names shown by `--help`.

Custom layout research: arm base poses, table, cube and basket dimensions are in `src/bimanual_so101/core/geometry.py`, camera definitions in `configs/camera_specs.json` and `camera_presets_library.json`, home/arm presets in their corresponding JSON files, clutter in `configs/clutter_geometry.json`, exact task limits and camera transform contract in `core/task_contract.py`, and simulation object construction in `sim/newton_runtime.py` / `bimanual_scene_cfg.py`. The ScheduleGen-specific object coordinates, IK calibration and collision geometry are in `schedulegen/contracts.py`, `kinematics.py`, `motion_planner.py`, and `cluttered_room_dr.py`. There are existing alternative arm layout presets, but the qualified factory planner currently assumes the tabletop-parallel layout and canonical object geometries. **Editing one table/arm constant does not retarget the entire system.** For a new arm placement or calibration, create a separate named configuration, update both planner/evaluator coordinate frames and contact/camera bindings, generate fresh data, and pass fresh physical parity tests. Never label an altered geometry or asset as the existing clean100 benchmark just because it compiles.

## 3. Local robot asset preparation (external prerequisite)

See [SO-101 hardware and simulation calibration](SO101_HARDWARE_AND_SIM_CALIBRATION.md) for upstream URDF, motor datasheet, actuator profile, and the explicit hardware calibration gap.

See [ASSETS_AND_LICENSES.md](ASSETS_AND_LICENSES.md) for upstream Standard and SysID robot USD URLs, user-provided local/license-accepted inputs, and Stage A/C commands. No automatic proprietary asset download. A prequalified local geometry-only robot USD can be provided directly with `SO101_ROBOT_USD_PATH` or `--robot-usd-path`.


For users deriving their own exact source geometry:
1. Stage A: locally compose the two vendor USDs using `scripts/prepare_robot_assets.py --compose-camera`.
2. Stage B: in user-installed **Isaac Sim 6.2 Kit** (not kitless Lab3.1), compose the Stage A asset as both valid SO-101 articulations in a native attached PhysX scene, in SI units, with original collider prims and rigid body paths. Preserve transforms and source collision setup. Initialize the actual PhysX scene, then pause the timeline. The new external helper expects the already initialized, paused scene; it will never start/step/modify it. In the Kit Python console/environment with the checkout code importable, invoke:

   ```python
   import runpy, sys
   sys.path.insert(0, "/path/to/checkout/src")  # replace with your checkout
   mod = runpy.run_path("/path/to/checkout/scripts/readback_physx_hulls_kit.py")
   mod["main"]([
       "--base-usd", "/path/to/local/robotstudio_camera.usda",
       "--left-robot-prim", "/World/envs/env_0/Left_Robot",
       "--right-robot-prim", "/World/envs/env_0/Right_Robot",
       "--out-dir", "/path/to/new/local/hull_readback",
       "--explicit-go"
   ])
   ```

   The specified robot prims must match your loaded stage, not invented names. The helper checks the actual native attached stage, paused timeline, SI units, 17 authored mesh colliders per arm, left/right/source geometry hashes, rigid transforms, native synchronous callback, outward closed hull validity, mesh-local support/AABB against base mesh, exact per-body counts totaling 197 native hulls per arm, and no source file mutation. It emits a local manifest/hull JSONs only. The historical cook used this API; **the portable helper has not itself been run in a fresh Kit session**, only its geometry validation against the actual historical 17-collider capture. A mismatch is a blocker, not permission to recook via another engine or lower tolerances. An independently configured external Kit stage may require further setup to achieve the historical native hashes.
3. Stage C: use `scripts/prepare_robot_assets.py --bake-hulls` with the local manifest, then `--verify-only`. If the new USD hash differs from historical, it is a new asset candidate; no exact benchmark claim until its own geometry/solver parity and native task validation. Raw hull files and resulting USD remain local under vendor terms; do not add them to Git.

An actual config-only CPU check with the existing licensed historical asset passed (native `M16ClosedLoopSceneCfg`, 1/60 s physics, render interval 3). Example on your prepared local asset:

```bash
CUDA_VISIBLE_DEVICES="" .venv-sim/bin/python scripts/plan_environment.py --native-config-check --robot-usd-path assets/local/source_physx_native_hulls_GEOMETRY_ONLY.usd
```

This does **not** verify actual simulation, observation quality or safe grasping. The supported physical configuration is still OVPhysX + OVRTX, exact original calibration. No claim of generic USD interchangeability.

## 4. Generate your own expert trajectories

Use the real CPU parallel factory planner. Default built-in synthetic skill templates require no recorded demo. Optional explicit one local compatible LeRobot parquet (action12 absolute radians, episode_index) or `SO101_SEED_PARQUET` for a user-provided seed demonstration; missing/invalid explicit sources fail rather than silently falling back. The source file hash is checked before/after planning.

```bash
.venv-cpu/bin/python scripts/generate_schedulegen_demos.py --categories cat1_normal --count-per-category 2 --seed-base 980501 --cpu-workers 2 --workspace-mode coverage_20mm_15deg --save-dir outputs/my_expert_plans --output-json outputs/my_expert_plan_receipt.json
# Optional: --source-parquets /path/to/compatible/local/source.parquet
```
Use fresh output paths every run. Supported coverage ranges: `parity_15mm_10deg` or `coverage_20mm_15deg`; categories normal, pickup correction, handover correction, dual correction. The CPU planner uses canonical geometry (not arbitrary custom calibration); its outputs are **plans**, not certified demonstrations. Actual fresh CPU seed980501 produced 826 scheduled controls; two-worker explicit synthetic-parquet test produced 826 controls on both 980501/980502 and exact input hash verified. These are new nonbenchmark seeds and no physics/score was run.

To request your own actual physics certification and rendering, first verify the local licensed dual assets, blueprint, CPU plans and GPU availability; then inspect an exact N=1 factory plan (note: an isolated sealed `0676e2f`-derived checkout passed canonical `N=1` on seed `1006100` — both stages accepted, see [isolated_canonical_n1_0676e2f_seed1006100.json](reference_evidence/isolated_canonical_n1_0676e2f_seed1006100.json) — strictly NOT a live pass on current staging `HEAD`, NOT `N > 1`, NOT production, and NOT public; current staging `HEAD` still has no live GPU pass):
```bash
.venv-sim/bin/python scripts/run_two_stage_factory.py --mode plan_only --categories cat1_normal --count-per-category 1 --seed-base 985100 --cpu-workers 1 --num-cert-envs 1 --num-render-envs 1 --wall-s 900 --max-total-vram-mib <measured_gpu_cap_mib>
```

An owner-approved live Stage 1 small N=1 qualification, **only after local asset and environment pass physical setup checks** (set offline env vars, pass an explicit VRAM cap appropriate for your GPU — `28672` MiB is only a 32 GiB reference default — and use a fresh unused seed base):
```bash
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv-sim/bin/python scripts/run_two_stage_factory.py --mode stage1_only --categories cat1_normal --count-per-category 1 --seed-base 985100 --cpu-workers 1 --num-cert-envs 1 --num-render-envs 1 --wall-s 900 --max-total-vram-mib <measured_gpu_cap_mib> --robot-usd-path <local_robot.usd> --analytical-usd-path <local_analytical_camera.usda> --analytical-manifest-path <local_analytical_manifest.json> --analytical-manifest-sha256 <manifest_sha256> --out-dir outputs/my_expert_cert_n1 --execute --explicit-go
```
Review actual strict/relaxed acceptance and guards; only accepted trajectories passing `validate_stage1_cert_gate()` (with verified dual-asset evidence) are eligible to render with `--mode stage2_only --stage1-receipt <actual-stage1-receipt> --stage1-owner-receipt <stage1_owner_receipt.json> --robot-usd-path <local_robot.usd> --analytical-usd-path <local_analytical_camera.usda> --analytical-manifest-path <local_analytical_manifest.json> --analytical-manifest-sha256 <manifest_sha256> --num-render-envs 1 --wall-s 900 --max-total-vram-mib <measured_gpu_cap_mib>` and a fresh output path (omitting `--num-render-envs 1` would default to `16` render worlds!). Note: inter-env MAE checks require `N >= 2` (they do not execute at `N=1`). Scale `N=1 -> N=4 -> N=8 -> N=16` incrementally only after measured guard-free capacity; distinguish rejected cases. `--mode full` runs both stages, but do not start full dataset generation on a new asset before N=1 physical certification. New datasets are custom experiments and must not be used as the historical clean100 exact-hash corpus. Later train with explicit custom-ablation mode and separate results, preserving the original benchmark.

## 5. Beginner-Friendly CPU CLI (`scripts/so101_factory.py` — Configs, Bridge & Planning)

Use one CPU-first entry point for YAML/JSON config validation, inspection, bounded CPU planning (max 2 workers), tested Stage 0→1 bundle bridging (`stage1-bridge` for the concurrent three-cube stack), strict Stage 1 gate checks, and experimental CPU adapter contracts:

```bash
# Check CPU packages, bundled asset digests, ffmpeg/ffprobe, and seed splits
python3 scripts/so101_factory.py doctor

# List tasks, trajectory generators, hardware profiles, presets, override keys, and model adapters
python3 scripts/so101_factory.py list

# Inspect the concurrent stack template, camera/scene presets and allowed overrides.
python3 scripts/so101_factory.py inspect --task cooperative_stack_bimanual_v1 --profile canonical_n1 --allow-unqualified --json

# Validate the shipped template before creating your own configuration.
python3 scripts/so101_factory.py validate-config --config configs/factory/examples/cooperative_stack_bimanual_n1_hold.yaml --json

# Choose a new seed and unused output directory for an actual CPU-only plan.
python3 scripts/so101_factory.py plan --task cooperative_stack_bimanual_v1 --profile canonical_n1 --category randomized --count 1 --seed-base 997200 --cpu-workers 1 --allow-unqualified --out-dir outputs/my_stack_plans --json
python3 scripts/so101_factory.py stage1-bridge --bundle-dir outputs/my_stack_plans --task cooperative_stack_bimanual_v1 --profile canonical_n1 --json

# Experimental CPU model contracts ONLY (copy-only; no native third-party VLA/WAM trainer proof or weights bundled)
python3 scripts/so101_factory.py export-adapter --adapter pi05_rel_cs50_vla --dataset-dir <lerobot_v3_dir> --out-dir <fresh_pi05_view> --link-mode copy
python3 scripts/so101_factory.py export-adapter --adapter groot_n17_v21_vla --dataset-dir <lerobot_v3_dir> --out-dir <fresh_groot_v21> --video-mode copy --rel-horizon 40
python3 scripts/so101_factory.py export-adapter --adapter cosmos3_wam_contract --dataset-dir <lerobot_v3_dir> --out-dir <fresh_cosmos3_contract> --view-size 256x256
```

Follow the [native Stage 1 and Stage 2 task workflow](TASKS_AND_DEMO_WORKFLOW.md#handover) for the full dual-asset and receipt flags. For approved same-color sorting, use its [source-specific supported relay guide](SUPPORTED_COLOR_RELAY.md), not the historical position-based `bimanual_cube_sort_v1` compatibility API.

### Authoring a Second Task & Expert Template

Follow the approved concurrent pattern in `src/bimanual_so101/factory/tasks/cooperative_stack_bimanual.py` (source-specific native proof, unqualified for arbitrary scenes) (`unqualified`, **excluded from public release** pending owner license confirmation for internal prototype rev `550056d`):

1. Define a `SceneSpec` with `SceneObjectSpec` entries (`rigid`, `deformable_surface`, or `static_fixture`), `randomization_axes`, and explicit `required_physics_capabilities` so incompatible solvers fail closed.
2. Define a `TaskSpec` with `arm_mode` (`single_arm`, `bimanual_async_milp`, or `bimanual_coupled`), `skill_steps`, `sync_rules`, `predicates`, and an honest `QualificationRecord` (`cpu_verified_only` or `unqualified` until real GPU Stage 1 + Stage 2 receipts exist).
3. Implement `TrajectoryGenerator.plan_episode(task, embodiment, seed, ...)` returning an `ExpertPlanArtifact` using calibrated SO-101 IK (`solve_ik_5dof` / `solve_multi_pitch_ik`) and verifying step-delta bounds (`<= 0.035/0.040 rad/tick`) and table/camera/inter-arm clearances.
4. Register the task in `src/bimanual_so101/factory/tasks/__init__.py` and the generator in `src/bimanual_so101/factory/generators.py`, then add CPU unit tests before attempting any live GPU Stage 1 qualification.

For a minimal standalone example that defines and runs a custom task + expert **without modifying any file in `src/bimanual_so101/`**, see `examples/newcomer_custom_task/README.md` (`left_cube_reposition_example_v0`, CPU-only unqualified).

See [VLA_WAM_ADAPTERS.md](VLA_WAM_ADAPTERS.md) for downstream adapter contracts, [ADAPTIVE_HARDWARE_CEILINGS.md](ADAPTIVE_HARDWARE_CEILINGS.md) for bounded CPU/GPU autotuning (`scripts/autotune_ceilings.py` / `so101_factory.py autotune`) and opt-in Stage 2 `--encode-queue-depth` / `--ffmpeg-threads`, and [DATA_FACTORY.md](DATA_FACTORY.md) for primary-reference comparisons and hardware/render qualification gates.

## Offline portable dual-asset preparation (canonical, local licensed files only)

The original authored camera wrappers may contain absolute paths. A byte-valid relocated wrapper alone is not enough: its composed USD layers must live in the same private asset root. The CPU-only helper below accepts the **exact** already-licensed canonical source tree (`standard/`, `sysid_camera/`, `camera_equipped/`) and the exact cooked physical USD; it does not fetch or license anything, guess paths, convert different assets, or modify the source. First preview the 21 dependency hashes, then create a new private copy with verified relative wrappers and actual calibrated composition. Do not publish the output or include licensed assets in a source release.

```bash
# Use the installed CPU/sim Python environment from the setup instructions.
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
SRC=/path/to/your/already-licensed/source_asset_root
PHYS=/path/to/your/cooked_physical.usd
OUT=/path/to/new_private_asset_root
python3 scripts/prepare_portable_dual_assets.py --licensed-source-root "$SRC" --physical-usd "$PHYS" --out-dir "$OUT"
python3 scripts/prepare_portable_dual_assets.py --licensed-source-root "$SRC" --physical-usd "$PHYS" --out-dir "$OUT" --prepare
ANA="$OUT/camera_equipped/robotstudio_camera.usda"
MAN="$OUT/camera_equipped/portable_manifest.json"
PHYS="$OUT/source_physx_native_hulls_GEOMETRY_ONLY.usd"
MSHA=$(sha256sum "$MAN" | cut -d' ' -f1)
python3 scripts/so101_factory.py doctor --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA"
python3 scripts/so101_factory.py pose-pack --task cube_handover_v1 --robot-usd-path "$PHYS" --analytical-usd-path "$ANA" --analytical-manifest-path "$MAN" --analytical-manifest-sha256 "$MSHA"
```

`doctor` checks local hashes; the setup helper and `pose-pack` also verify composed layers, all six joint frames/limits and calibrated TCP. With all four flags supplied, `stage1-bridge` now requires that same CPU composition proof before `live_dispatch_ready=true`; on incompatible or escaping wrappers it emits no live command. `CPU_PORTABLE_COMPOSITION_PASS_NOT_PHYSICAL` is not live GPU qualification, training permission, or release approval. If any input is different or missing, use a distinct candidate and its own qualification; never lower hashes or tolerances.
