# Tasks, Camera Views & Demo Workflow

> [← Back to README](../README.md) · [Quickstart](QUICKSTART.md) · [Environment & Cameras](ENVIRONMENT.md) · [Expert & ScheduleGen](EXPERT_AND_SCHEDULEGEN.md) · [Build Your Own](BUILD_YOUR_OWN.md)

Every task uses the same 7-step CLI flow (`view` → `expert` → `generate` → `export` → `train` → `evaluate` → `studio`) and renders three synchronized `480×480 @ 20 Hz` camera streams (`overview`, `left_wrist`, `right_wrist`) inside Isaac Lab 3.1 / Newton 1.9 (`OVPhysX` + `OVRTX`). **Scope:** Data generation and LeRobot v3 export are verified across all 4 tasks (`handover` reference, `stack` `5/10`, `sorting` `6/10`, `box` `6/10`); closed-loop learned-policy benchmarks (`locked40`) exist for **`handover` only**.

---

## `handover`

Left arm picks the red cube, transfers it in mid-air to the right arm, right arm places it in the basket, and both arms return to `folded_home_v1`.

| Perspective | 3-Camera Demo |
|---|---|
| ![Handover perspective](../assets/media/handover/perspective.png) | ![Handover demo](../assets/media/handover/demo.gif) |

![Handover 3 camera views](../assets/media/handover/cameras_3view.png)

| Field | Details |
|---|---|
| **Task ID** | `cube_handover_v1` (**Flagship Benchmark**) |
| **Scene & Task Modules** | Scene: `bimanual_so101.sim.m16_scene_cfg` / `bimanual_so101.data.batched_factory`; Planner: `bimanual_so101.schedulegen.{skill_extractor,motion_planner,kinematics,milp_scheduler}`; Task & Eval: `bimanual_so101.factory.tasks.cube_handover`, `bimanual_so101.evaluation.evaluators` |
| **Initial Layout** | Red 40 mm cube at `(-0.34, -0.04, 0.025)` m, blue basket at `(0.34, -0.04)` m, 4 active non-red distractors (1 parked off-table), dual SO-101 at `y = -0.30` m (`tabletop_parallel_v1`, `folded_home_v1`). |
| **Configurable Params** | `--seed` (int or `random`), `--count`, `--workers`, `--workspace {parity_15mm_10deg,coverage_20mm_15deg}`, `--category {normal,pickup,handover,dual}`, `--gui` (single-demo replay), `--resolution`. |
| **Task Prompt (`meta/tasks.parquet`)** | `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."` |
| **Known Limits** | Simulation only; corrective categories (`pickup`, `handover`, `dual`) are handover-only and kept separate from `Clean100` ([Corrective Demonstrations](CORRECTIVE_DEMONSTRATIONS.md)). Closed-loop `locked40` benchmark applies to `handover`. |

```bash
python scripts/factory.py view     --task handover --view overview --seed 991100 --out outputs/view_handover --check
python scripts/factory.py expert   --task handover --seed 985100 --out outputs/handover_ep1 --check
python scripts/factory.py generate --task handover --count 10 --workers 4 --seed 985200 --render --out outputs/handover_10 --check
```

---

## `stack`

Right arm places the blue base while left pre-stages red; left stacks red onto the measured blue base while right pre-stages green; right places green on top and both retreat home. Stage 1 replans subsequent phases from physically measured tower poses.

| Perspective | 3-Camera Demo |
|---|---|
| ![Stack perspective](../assets/media/stack/perspective.png) | ![Stack demo](../assets/media/stack/demo.gif) |

![Stack 3 camera views](../assets/media/stack/cameras_3view.png)

| Field | Details |
|---|---|
| **Task ID** | `cooperative_stack_bimanual_v1` |
| **Scene & Task Modules** | Scene: `bimanual_so101.sim.task_scene_builders`; Task & Planner: `bimanual_so101.factory.tasks.cooperative_stack_bimanual`, `bimanual_so101.factory.generators`; Eval: `bimanual_so101.factory.evaluators_cooperative_bimanual.CooperativeBimanualStackTaskEvaluator` |
| **Initial Layout** | Three 40 mm cubes (`BlueBaseBlock`, `RedCubeMid`, `GreenCubeTop`) arranged across the shared dual-arm tabletop inside `m16_hybrid_legacy_overhead_v1`; randomized per seed within collision-free reachable zones. |
| **Configurable Params** | `--seed` (int or `random`), `--count`, `--workers`, `--workspace coverage_20mm_15deg`, `--render` / `--stage1-only`, `--cert-envs`, `--render-envs`, `--resolution`. Clean-only (`--category normal`). |
| **Task Prompt (`meta/tasks.parquet`)** | `"Concurrently place the blue base cube with the right arm while the left arm grasps and pre-stages the red cube, stack the red cube onto the measured blue base while the right arm concurrently acquires the green cube (via direct pick or cross-side handover), then stack the green cube onto the measured 2-cube tower and retreat both arms home."` |
| **Known Limits** | Unchecked for large-scale policy benchmarking yet (10-demo cohort unlock ready; closed-loop eval wires `CooperativeBimanualStackTaskEvaluator` per [Evaluation & Results](EVALUATION_AND_RESULTS.md#evaluating-stack-sorting-box-or-custom-tasks-closed-loop)). Clean-only. |

```bash
python scripts/factory.py view     --task stack --view perspective --seed 991050 --out outputs/view_stack --check
python scripts/factory.py expert   --task stack --seed 991050 --out outputs/stack_ep1 --check
python scripts/factory.py generate --task stack --count 10 --workers 4 --seed 992000 --render --out outputs/stack_10 --check
```

---

## `sorting`

Both arms match Red→Center and Blue→Right directly, then relay Green from the right arm to the left arm via a settled table station before left places Green on the left platform. Every substep checks bilateral grasp retention, velocity, drift, and clearance.

| Perspective | 3-Camera Demo |
|---|---|
| ![Sorting perspective](../assets/media/sorting/perspective.png) | ![Sorting demo](../assets/media/sorting/demo.gif) |

![Sorting 3 camera views](../assets/media/sorting/cameras_3view.png)

| Field | Details |
|---|---|
| **Task ID** | `multicolor_cube_sort_v1` |
| **Scene & Task Modules** | Scene: `bimanual_so101.sim.scene_multicolor_sort`, `bimanual_so101.sim.task_scene_builders`; Task & Relay: `bimanual_so101.factory.tasks.{multicolor_cube_sort,multicolor_stage2_admission}`, `bimanual_so101.data.multicolor_relay_runtime`; Eval: `bimanual_so101.factory.evaluators_multicolor_sort.MulticolorCubeSortTaskEvaluator` |
| **Initial Layout** | Three target cubes (`RedCube`, `BlueCube`, `GreenCube`), three color-matched target pads (`BinCenter`, `BinRight`, `BinLeft`), plus three non-target distractors (`Distractor0`, `Distractor1`, `Distractor2`) randomized per seed. |
| **Configurable Params** | `--seed` (int or `random`), `--count`, `--workers`, `--workspace coverage_20mm_15deg`, `--render` / `--stage1-only`, `--cert-envs`, `--render-envs`, `--resolution`. Color-to-bin mapping via `scene_overrides.color_to_bin` (`format_multicolor_sort_prompt`). Clean-only. |
| **Task Prompt (`meta/tasks.parquet`)** | Example default mapping: `"Match colors: Red->Center, Blue->Right, Green->Left"` (dynamically generated by `format_multicolor_sort_prompt(color_to_bin)`). |
| **Known Limits** | Multi-seed supported-table relay is unlocked with dynamic retention checks intact. Closed-loop eval uses `MulticolorCubeSortTaskEvaluator(..., supported_relay=True)`. See [Supported Color Relay](SUPPORTED_COLOR_RELAY.md). |

```bash
python scripts/factory.py view     --task sorting --view left_wrist --seed 996800 --out outputs/view_sort --check
python scripts/factory.py expert   --task sorting --seed 996800 --out outputs/sorting_ep1 --check
python scripts/factory.py generate --task sorting --count 10 --workers 4 --seed 997300 --render --out outputs/sorting_10 --check
```

---

## `box`

Both arms simultaneously grasp the exterior handles of an open box holding 20 loose hex nuts, lift and carry it straight forward onto the elevated shelf without spilling, hold until measured shelf support stabilizes, execute a staged right-first release, and retreat home.

| Perspective | 3-Camera Demo |
|---|---|
| ![Box perspective](../assets/media/box/perspective.png) | ![Box demo](../assets/media/box/demo.gif) |

![Box 3 camera views](../assets/media/box/cameras_3view.png)

| Field | Details |
|---|---|
| **Task ID** | `handled_loaded_box_source_v1` |
| **Scene & Task Modules** | Scene: `bimanual_so101.factory.handled_box.scene`; Planner: `bimanual_so101.factory.handled_box.planner`; Runtime & Export: `bimanual_so101.factory.handled_box.runtime`, `scripts/{run_handled_box_source.py,export_handled_box_source.py,preview_handled_box_source.py}`; Eval: `bimanual_so101.factory.handled_box.evaluator.ReleaseBoxEval` |
| **Initial Layout** | Open handled box centered at `(0.0, -0.15, 0.0)` m containing 20 loose hex nuts (`assets/hex_prism.usda`) facing the elevated green shelf. Seeds `> 0` perturb box `(dx, dy)` (`±10 mm`), `yaw` (`±2.5°`), and apply non-overlapping XY jitter to the 20 nuts inside the cavity. |
| **Configurable Params** | `--seed` (`0` = nominal source, `> 0` or `random` = randomized), `--count`, `--workers`, `--box-source` (or `SO101_BOX_SOURCE`), `--asset-root` (or `SO101_ASSET_ROOT`), `--render` (auto-exports cohort LeRobot v3). Clean-only, headless-only (`--gui` is handover-only). |
| **Task Prompt (`meta/tasks.parquet`)** | `"Both arms lift the open handled box together, move it straight forward onto the centered green shelf without spilling any contents, release and return home."` |
| **Known Limits** | Requires external handled-box source bundle (`--box-source` / `SO101_BOX_SOURCE`) in addition to robot USD assets. Cohort export writes `<out>/export/dataset`. See [Handled Box Source](HANDLED_BOX_SOURCE.md). |

```bash
python scripts/factory.py view     --task box --view right_wrist --seed 0 --out outputs/view_box --check
python scripts/factory.py expert   --task box --seed 0 --out outputs/box_ep1 --check
python scripts/factory.py generate --task box --count 10 --workers 2 --seed 1 --render --out outputs/box_10 --check
```

---

## Output Layout & Verification

Each completed `--render` run writes a standard **LeRobot v3** dataset:

```text
outputs/<run>/
  stage1_cert/            # Certified 20 Hz trajectories + rejection ledger (handover/stack/sorting)
  dataset/                # or export/dataset for box
    dataset_manifest.json
    sha256_manifest.json
    lerobot_v3_dataset/
      data/chunk-000/file-000.parquet
      meta/{info.json, stats.json, tasks.parquet, episodes/}
      videos/observation.images.{overview,left_wrist,right_wrist}/chunk-000/file-000.mp4
```

Verify any exported dataset on CPU and open a synchronized 3-camera browser preview:

```bash
python scripts/factory.py export --task handover --format verify --source-run outputs/handover_10 --check
python scripts/factory.py view --task handover --mode recorded \
  --dataset outputs/handover_10/dataset/lerobot_v3_dataset --out outputs/preview.html --execute --explicit-go
```

<details>
<summary>Advanced flags & underlying runner scripts</summary>

`scripts/factory.py` delegates to `run_two_stage_factory.py` (`handover`, `stack`, `sorting`) and `run_handled_box_source.py` / `export_handled_box_source.py` (`box`). Pass `--asset-root`, `--manifest-sha`, `--box-source`, `--cert-envs`, `--render-envs`, `--vram-cap`, or `--plan-bundle` only when overriding defaults. Full reference: [Factory CLI](FACTORY_CLI.md).
</details>

For customizing scene layouts, cameras, or adding a brand-new task and expert, see [Build Your Own](BUILD_YOUR_OWN.md) and [`examples/newcomer_custom_task/`](../examples/newcomer_custom_task/README.md).

[← Back to README](../README.md) · [Quickstart](QUICKSTART.md)
