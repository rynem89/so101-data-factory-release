# SO-101 Data Factory

Generate robot-learning demonstrations in simulation for two SO-101 robot arms, without having to teleoperate every example.

Start with a task, environment and expert trajectory. The factory plans movements, checks them in physics, renders synchronized camera videos, and exports data you can use to train robot policies. Change the task layout, camera positions, seed ranges and generation settings without rebuilding the whole pipeline.

> **Private review, not a public release.** Simulation only. The owner selected [Apache 2.0](LICENSE) for original code, documentation and configuration files; separate asset/data/model redistribution rights and public release approval remain unresolved; proprietary vendor assets, runtime wheels and historical training weights are not included. See [release status](REVIEW_STATUS.md) and [licenses and assets](docs/ASSETS_AND_LICENSES.md).

## Review package links

These are the intended owner-private review destinations, not public download links or confirmation of a completed upload. Access requires the authorized account, and the owner will review the complete package before publication.

- [Source repository](https://github.com/rynem89/so101-data-factory-release)
- [Clean100 causal12 dataset](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- [Cosmos3-Edge rank32 EMA adapter](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) (adapter only; no upstream base weights)

ACT and Diffusion model weights are not included in this release scope pending separate rights clearance. Their training recipes, evaluation procedures and verified task-success metrics remain in this source.

## How it works

```text
INPUTS                         DATA FACTORY                          OUTPUTS
Task + scene config            Stage 0: expert planning
Robot calibration  ----------> ScheduleGen / scripted IK
Camera config + seeds                    |
                                         v
                               Stage 1: physics certification ----> accepted trajectories
                               (reject unsafe/failed attempts)       + rejection receipts
                                         |
                                         v
                               Stage 2: synchronized rendering ----> 3 RGB videos + joint state
                               and causal data export                + LeRobot dataset
                                                                              |
                                                                              v
                                                                   Train -> closed-loop eval
```

[ScheduleGen](docs/EXPERT_AND_SCHEDULEGEN.md) plans coordinated motions; Isaac Lab 3.1.0 + Newton 1.9.0 with OVPhysX checks actual contact dynamics; OVRTX renders two wrist cameras and an overview. The canonical dataset is 480×480 RGB at 20 Hz, with 12 absolute joint targets in radians. Each stage has its own verifiable receipts; a CPU plan is not a successful demonstration.

## Start in five minutes

For the CPU planner, use Linux, Python 3.12.x, uv and FFmpeg/FFprobe. No GPU, robot USD or pretrained weights are necessary. Once the owner-private source has actually been staged and access verified, set `FACTORY_GIT_URL=https://github.com/rynem89/so101-data-factory-release` before cloning. Public release is not yet approved. Choose [local or cloud hardware](docs/HARDWARE_AND_PERFORMANCE.md) for later stages.

```bash
git clone "$FACTORY_GIT_URL" so101-data-factory
cd so101-data-factory
uv venv --python 3.12.16 .venv-cpu
source .venv-cpu/bin/activate
uv pip install -e .
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
python scripts/so101_factory.py doctor
python scripts/factory.py list
python scripts/factory.py describe --task handover
python scripts/factory.py expert --task handover --seed 985100 --out outputs/my-first-demo
```

The last command prints the exact native CPU check and eventual guarded launch, not a video or certified rollout. The [Factory CLI](docs/FACTORY_CLI.md) is the common workflow for view, expert, generate, export, train and evaluate. For CPU contract tests, install the optional developer dependencies and run `python -m pytest -q tests/` (licensed-asset tests may skip).

**[Follow the full quickstart →](docs/QUICKSTART.md)** to clone, install, plan one demo, configure simulation, certify a trajectory, render its video and export a dataset. GPU simulation additionally requires licensed local robot assets and compatible native NVIDIA runtime. Use the [three-camera recorded GUI preview](docs/GUI_PREVIEW.md) after export. The [native Newton RTX GUI](docs/GUI_PREVIEW.md) provides verified static perspectives and original sensor previews before expert execution, and a real moving handover viewer using a certified local source. Headless certification/export remains the normal data-generation route.

### What can I build?

| Task family | Scope |
|---|---|
| Cube handover | Validated native end-to-end workflow: left picks up, mid-air transfers to right, right places in basket, both retreat. Start here. |
| Cooperative three-cube stack | Experimental native nominal and one measured-grasp corrected randomized proof; not generally qualified. [Task notes](docs/HARD3_MEASURED_GRASP_OPTIN.md) |
| Color sorting | Same-color platforms, two-arm direct sorting and supported Green relay. Two exact reviewed sources (3,629 exported frames) are qualified; no arbitrary assignment/generalization claim. [Task notes](docs/SUPPORTED_COLOR_RELAY.md) |
| Cloth folding | Experimental CPU-only source in this checkout; native folding/export not qualified. |
| Loaded-box transfer | Exact centered forward source: actual native 1/1, three cameras and one standard LeRobot v3 episode; native static inspection verified. [Task guide](docs/HANDLED_BOX_SOURCE.md) |

Follow [tasks, experts and demo workflow](docs/TASKS_AND_DEMO_WORKFLOW.md). Use [build your own environment and expert](docs/BUILD_YOUR_OWN.md) to add a task or change geometry, with a [standalone example](examples/newcomer_custom_task/README.md). New solver, task, camera or robot geometry requires its own qualification.

## From one demo to a trained policy

| Step | Guide |
|---|---|
| Choose tasks, scene geometry, calibration, cameras and seeds | [Environment](docs/ENVIRONMENT.md) · [Robot calibration](docs/SO101_HARDWARE_AND_SIM_CALIBRATION.md) |
| Build experts, ScheduleGen and randomized clean or correction cohorts | [Expert guide](docs/EXPERT_AND_SCHEDULEGEN.md) · [Corrective demonstrations](docs/CORRECTIVE_DEMONSTRATIONS.md) |
| Generate, record, validate and export LeRobot-style data | [Data factory](docs/DATA_FACTORY.md) · [Data format](docs/DATA_AND_CLEAN100.md) · [Quality report](docs/FACTORY_QUALITY_REPORT.md) |
| Train ACT, Diffusion or Cosmos3-Edge | [Training recipes](docs/TRAINING_RECIPES.md) · [Cosmos recipe](docs/COSMOS3_EDGE_RANK32.md) |
| Run locally or on rented training GPUs | [Hardware and performance](docs/HARDWARE_AND_PERFORMANCE.md) · [Cloud training](docs/CLOUD_TRAINING.md) · [Colab walkthrough](docs/CLOUD_TRAINING_WALKTHROUGH.md) |
| Evaluate learned policies | [Evaluation protocol](docs/EVALUATION_AND_RESULTS.md) · [Portable Cosmos (no-motion gate passed)](docs/COSMOS3_PORTABLE_EVALUATION.md) |

For simulation, a previously qualified RTX 5090 (32 GiB VRAM) configuration is the reference; use one world first and grow only after measuring available memory, throughput and native safety. 8–16 GiB, 48/80+ GiB, cloud factory and multi-GPU profiles are unqualified candidates, not promises. Cloud **training** is a separate environment from native simulation/evaluation; do not substitute an unsupported renderer or solver.

## What has been achieved?

Verified reference: matched 40-seed, camera-based simulation results (same task and evaluation metric, not physical-robot performance). **Strict:** complete pickup, lift, handover, placement and both arms home for 3 s by 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict. **Relaxed / RW+retreat:** same full task by 82.5 s, stable basket settle and 3 s both arms home; slip is logged rather than automatically failed, all hard physical guards remain active.

| Policy (frozen checkpoint) | Strict1050 | Relaxed RW+retreat |
|---|---:|---:|
| Cosmos3-Edge rank32 32K EMA | 28/40 (70%) | 29/40 (72.5%) |
| Diffusion 28K EMA | 28/40 (70%) | 28/40 (70%) |
| ACT Adaptive v2 1.792M draws EMA | 18/40 (45%) | 20/40 (50%) |

Training exposure and checkpoint selection differ; this is a frozen reference, not a blind final test or real-robot benchmark. See [reproducibility record](docs/REPRODUCIBILITY.md) for exact weights, data, scores and receipts, and [metric definitions](docs/EVALUATION_AND_RESULTS.md#exact-metric-definitions-dual_st900_st1050_rw1650_v2).

## Repository map

- [`configs/`](configs/) — [task examples](configs/factory/examples/), hardware, camera and recipe configuration.
- [`scripts/`](scripts/) — CPU planner, two-stage factory, asset preparation, training and evaluation commands.
- [`src/bimanual_so101/`](src/bimanual_so101/) — [tasks](src/bimanual_so101/factory/tasks/), [ScheduleGen](src/bimanual_so101/schedulegen/), [simulation](src/bimanual_so101/sim/), [data](src/bimanual_so101/data/), [policy I/O](src/bimanual_so101/policies/) and [evaluation](src/bimanual_so101/evaluation/).
- [`examples/`](examples/) — small custom task and expert example.
- [`assets/`](assets/) — bundled allowed geometry; licensed external robot assets must stay local.
- [`tests/`](tests/) — CPU validation and native contract tests.
- [`manifests/`](manifests/) and [`results/`](results/) — machine-readable data and benchmark evidence.
- [`docs/`](docs/README.md) — all guides, reference material and limitations.

[Documentation index](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Publication checklist](PUBLICATION_CHECKLIST.md)
