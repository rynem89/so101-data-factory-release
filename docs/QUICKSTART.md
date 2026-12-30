# Quickstart: plan a demo, certify it, export, train and evaluate

Start at the repository root. All paths below are relative to your checkout unless explicitly marked otherwise. CPU mode is a useful first test even if you have no NVIDIA GPU. Native simulation is a distinct installation with extra licensed assets; a successful CPU plan does not confer permission to run or publish it.

## 1. Clone and install the CPU planner

This is an owner-private review snapshot. The intended [private source repository](https://github.com/rynem89/so101-data-factory-release) requires authorized access after staging is verified. Set `FACTORY_GIT_URL` to that checkout URL; it is not an approved public download:

```bash
git clone "$FACTORY_GIT_URL" so101-data-factory
cd so101-data-factory
uv venv --python 3.12.16 .venv-cpu
uv pip install --python .venv-cpu/bin/python -e .
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv-cpu/bin/python scripts/so101_factory.py doctor
.venv-cpu/bin/python scripts/so101_factory.py list
```

Install Linux FFmpeg/FFprobe and uv using the trusted package source for your OS. A prior fresh CPU base install and native CPU planning on Python 3.12.16 were verified. For the CPU contract tests, install the developer extra with `uv pip install --python .venv-cpu/bin/python -e ".[dev]"` and run `.venv-cpu/bin/python -m pytest -q tests/`; tests requiring licensed assets may skip.

## 2. Choose a task and create a single expert plan

The recommended first task is cube handover. Inspect its [canonical config](../configs/factory/examples/cube_handover_canonical.yaml); it shows the benchmark settings, not a one-world live command.

```bash
.venv-cpu/bin/python scripts/so101_factory.py inspect --task cube_handover_v1 --profile canonical_n16_32g
.venv-cpu/bin/python scripts/generate_schedulegen_demos.py --categories cat1_normal --count-per-category 1 --seed-base 980501 --cpu-workers 1 --dry-run
```

Choose a fresh seed distinct from training/test seeds; change it on subsequent runs. A prior CPU expert plan for this seed generated 826 controls. The dry run does not write live trajectories or certify physics. To save a real planned trajectory:

```bash
.venv-cpu/bin/python scripts/generate_schedulegen_demos.py --categories cat1_normal --count-per-category 1 --seed-base 980501 --cpu-workers 1 --save-dir outputs/my_first_plan --output-json outputs/my_first_plan_receipt.json
```

The planner replaces repeated manual teleoperation with a scripted expert; your own compatible local source demonstration is optional. See [expert and ScheduleGen](EXPERT_AND_SCHEDULEGEN.md), [build your own](BUILD_YOUR_OWN.md) and [task examples](../configs/factory/examples/).

## 3. Set up native simulation and inspect one demo

Follow [local setup and licensed asset derivation](BUILD_YOUR_OWN.md#1-local-setup-checkout-based-not-a-self-contained-wheel) and [environment/calibration](ENVIRONMENT.md). Native physics and camera rendering need external robot USDs, camera analytical geometry and manifest, compatible Isaac Lab 3.1 / Newton1.9 OVPhysX / OVRTX, and a separate simulation Python environment. Procurement and redistribution rights are not included. The canonical factory is kitless/headless. After a native N1 replay, use the [three-camera recorded GUI preview](GUI_PREVIEW.md). Before generating data, you can also open the optional Newton RTX static-scene inspector, verified on the RTX 5090 for handover. It displays the native environment without running the expert or advancing physics. After one accepted headless handover, follow the [live moving one-demo instructions](GUI_PREVIEW.md#3-run-one-real-guarded-handover-in-a-native-window) to repeat that exact certified source in a native window.

First produce a job plan with no GPU:

```bash
.venv-cpu/bin/python scripts/run_two_stage_factory.py --mode plan_only --categories cat1_normal --count-per-category 1 --seed-base 985100 --cpu-workers 1 --num-cert-envs 1 --num-render-envs 1 --wall-s 900 --max-total-vram-mib 28672
```

The memory value shown is the historical 32 GiB reference; set a measured cap appropriate to your GPU. After you independently qualify the runtime and your licensed asset contract, [the exact Stage 1 N1 and Stage 2 instructions](BUILD_YOUR_OWN.md#4-generate-your-own-expert-trajectories) show all four asset flags, explicit execution approval, fresh paths, and the required certified trajectory and owner receipts. Do not skip Stage 1 or allow Stage 2 to render rejected attempts. Inspect the Stage 2 recorded videos only after genuine native completion.

## 4. Generate randomized datasets

Once a small seed cohort works, use the [task and demo workflow](TASKS_AND_DEMO_WORKFLOW.md), [configuration and generation guide](DATA_FACTORY.md) and [corrective demonstrations](CORRECTIVE_DEMONSTRATIONS.md). Normal clean episodes and pickup/handover/dual corrective episodes are separately identified:
- `cat1_normal`: normal expert demonstrations.
- `cat2_pickup_corr`, `cat3_handover_corr`, `cat4_dual_corr`: planned scripted recovery/backoff demonstrations, not policy-collected DAgger.

Use fresh seed ranges, separate output directories, and measured CPU workers / certification and render world counts. Scale N1→N4→N8→N16 only after checking physical success, memory and throughput. [CPU profiling and experiment ledger](CPU_PROFILING_AND_LEDGER.md) explains optional hardware selection, scaling and recording failed attempts. Inspect the [data quality report](FACTORY_QUALITY_REPORT.md) and [LeRobot data format](DATA_AND_CLEAN100.md). Never train from uncertified plans, and keep the locked evaluation seeds out of training.

## 5. Train and evaluate

Choose the [model-specific training recipes](TRAINING_RECIPES.md) and [training and inference guide](TRAINING_AND_INFERENCE.md) for ACT and Diffusion; [cloud training](CLOUD_TRAINING.md) covers local or rented GPU training and derived-dataset recipes. See [hardware and performance](HARDWARE_AND_PERFORMANCE.md) for choosing the right machine. [Cosmos3-Edge](COSMOS3_EDGE_RANK32.md) shows its separate opt-in native training recipe and [portable evaluation candidate](COSMOS3_PORTABLE_EVALUATION.md). For the standalone Cosmos evaluation, the native no-motion 12-anchor sanity gate passed on the RTX 5090; an earlier guarded dev4 had raw 1/4 strict and relaxed-with-retreat but final owner cleanup HOLD, so it is not a finalized score; the updated external-owner finalization method is pending live verification. The historical checkpoints and dataset are not bundled; authorized derivative downloads must be verified and treated as new experiments, not historical exact reproduction. Keep model/data revisions, native action/state and camera timing unchanged, record actual compute and exposure, and use [the closed-loop evaluation protocol](EVALUATION_AND_RESULTS.md).

The native simulator and LeRobot environments must remain separate because their PyTorch versions differ. For standalone downloaded ACT EMA without original verified selection records, use the diagnostic mode rather than claiming official locked40 selection. See the [current evaluation commands](FACTORY_CLI.md#7-evaluate-an-actual-checkpoint) and [policy adapters](VLA_WAM_ADAPTERS.md).

[Back to README](../README.md) · [All documentation](README.md)
