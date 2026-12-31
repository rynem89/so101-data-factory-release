# Documentation

Start with the [project README](../README.md) or [Quickstart](QUICKSTART.md). The top-level guides explain normal workflows. Validation history, experimental features and release limitations are kept separate.

## Build your environment and demonstrations

- [Factory CLI](FACTORY_CLI.md) — one entry point for view, expert, generate, export, train, evaluate.

- [Quickstart](QUICKSTART.md) — CPU installation and first plan, native N1 certification and rendering, export, train and evaluate.
- [Build your own](BUILD_YOUR_OWN.md) — local native dependencies, licensed robot asset preparation, custom environment and expert.
- [Graphical preview](GUI_PREVIEW.md) — verified static native handover inspector, source-bound real moving window, and synchronized recorded-camera playback.
- [Centered-forward loaded-box source workflow](HANDLED_BOX_SOURCE.md): static inspection, guarded exact expert and one source-specific standard export.
- [Task workflow](TASKS_AND_DEMO_WORKFLOW.md) — task choice, configurable scenes, experts, demonstration generation and output inspection.
- [Environment](ENVIRONMENT.md) and [SO-101 calibration](SO101_HARDWARE_AND_SIM_CALIBRATION.md) — physics, camera frames, robot geometry, joint ordering and units.
- [Factory architecture](DATA_FACTORY.md) and [expert/ScheduleGen guide](EXPERT_AND_SCHEDULEGEN.md) — planning, certification and rendering.
- [Corrective demonstrations](CORRECTIVE_DEMONSTRATIONS.md) and [corrective trajectories and recovery](CORRECTIVE_TRAJECTORIES_AND_RECOVERY.md) — separate corrective cohorts and their boundaries.
- [Data format and clean100](DATA_AND_CLEAN100.md) and [quality report](FACTORY_QUALITY_REPORT.md) — synchronized LeRobot streams, hashes and data quality.

## Compute, train and evaluate

- [Hardware and performance tuning](HARDWARE_AND_PERFORMANCE.md) — picking local and cloud hardware, scaling and memory.
- [CPU profiling and experiment ledger](CPU_PROFILING_AND_LEDGER.md); [adaptive hardware ceilings](ADAPTIVE_HARDWARE_CEILINGS.md) — measured fit, resource planning and limits.
- [Training recipes: ACT, Diffusion, Cosmos3-Edge, SmolVLA, X-VLA](TRAINING_RECIPES.md) — 5-model hub linking to dedicated recipe pages ([ACT](recipes/act.md), [Diffusion](recipes/diffusion.md), [Cosmos3-Edge](recipes/cosmos3_edge.md), [SmolVLA](recipes/smolvla.md), [X-VLA](recipes/xvla.md)).
- [Eval Studio v3.1](EVAL_STUDIO.md) — zero-Node.js, wide read-only web dashboard (`factory.py studio`) with 40-seed chips, recipe cards, video inspection & HTML export.
- [Windows 11 Laptop Qualification Guide](WINDOWS11_LAPTOP_QUALIFICATION.md) — native PowerShell setup (RTX 4070 8 GB, `laptop_8gb` profile, pending physical test).
- [Training and inference](TRAINING_AND_INFERENCE.md); [cloud training](CLOUD_TRAINING.md); [Colab walkthrough](CLOUD_TRAINING_WALKTHROUGH.md) — native ACT/Diffusion, datasets and bounded cloud training.
- [Cosmos3-Edge rank32](COSMOS3_EDGE_RANK32.md) and [portable evaluation](COSMOS3_PORTABLE_EVALUATION.md) — CPU-prepared training recipe, actual native no-motion evaluation gate, and remaining closed-loop limitations.
- [VLA/WAM adapters](VLA_WAM_ADAPTERS.md) — export contracts, not full native trainers for all listed models.
- [Evaluation and results](EVALUATION_AND_RESULTS.md) — guard predicates, strict and relaxed metrics, benchmark tables and policy comparison.
- [DAgger update procedure](DAGGER_UPDATE_PROCEDURE.md) — future policy-collected corrective dataset protocol; still pending.

## Reference, experiments and release scope

- [Frozen reproducibility record](REPRODUCIBILITY.md) — current data, camera configuration, checkpoint hashes, exact measured outcomes and provenance.
- [Generator and render comparison](GENERATOR_AND_RENDER_COMPARISON.md); [bounded GPU runbooks](GPU_RUNBOOKS_N1.md); [RTX 5090 runbook](RTX5090_QUALIFICATION_RUNBOOK.md).
- [Hard bimanual tasks](HARD_BIMANUAL_TASKS_AND_QUALIFICATION.md); [hard3 source proof](HARD3_SOURCE_PROOF.md); [hard3 measured-grasp opt-in](HARD3_MEASURED_GRASP_OPTIN.md) — experimental qualification.
- [Asset licenses](ASSETS_AND_LICENSES.md), [upstream license texts](licenses/) and [third-party notices](../THIRD_PARTY_NOTICES.md).
- [Current review status](../REVIEW_STATUS.md), [publication checklist](../PUBLICATION_CHECKLIST.md), [contributing](../CONTRIBUTING.md).

No physical robot benchmark or public redistribution approval is implied.
