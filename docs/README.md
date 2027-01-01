# Documentation Index

Start with the [project README](../README.md) or [Quickstart](QUICKSTART.md) (self-contained Linux & Windows 11 `handover` walkthroughs).

## User Guides (4 Rigid Bimanual Tasks · 7-Step Flow · 5 Supported Models)

- [Quickstart](QUICKSTART.md) — `view → expert → generate → export → train → evaluate → studio` end-to-end.
- [Factory CLI](FACTORY_CLI.md) — unified `scripts/factory.py` reference.
- [Tasks & Demo Workflow](TASKS_AND_DEMO_WORKFLOW.md) — `handover`, `stack`, `sorting`, and `box` media, layouts, modules, and prompts.
- [GUI Preview](GUI_PREVIEW.md) — static scene inspection and recorded 3-camera playback.
- [Environment & 480×480 Cameras](ENVIRONMENT.md) & [SO-101 Calibration](SO101_HARDWARE_AND_SIM_CALIBRATION.md) — physics, camera frames, joint ordering, and units.
- [Data & Clean100 Schema](DATA_AND_CLEAN100.md) & [Quality Report](FACTORY_QUALITY_REPORT.md) — LeRobot v3 streams, causal 12D/36D contract, hashes, and RGB checks.
- [Expert & ScheduleGen](EXPERT_AND_SCHEDULEGEN.md) & [Build Your Own](BUILD_YOUR_OWN.md) — planning, certification, rendering, and custom tasks.
- [Corrective Demonstrations](CORRECTIVE_DEMONSTRATIONS.md) — optional handover-only recovery demos (`Corrective80`).
- [Handled Box Source](HANDLED_BOX_SOURCE.md) — external `SO101_BOX_SOURCE` bundle setup for the `box` task.
- [Supported Color Relay](SUPPORTED_COLOR_RELAY.md) — `sorting` task supported-table Green relay semantics.
- [Training Recipes Hub](TRAINING_RECIPES.md) — **5 supported models**: [Cosmos3-Edge R32](recipes/cosmos3_edge.md) · [Diffusion H32](recipes/diffusion.md) · [SmolVLA](recipes/smolvla.md) · [X-VLA v5 12K PowerEMA](recipes/xvla.md) · [ACT Adaptive v2](recipes/act.md).
- [Evaluation & Results](EVALUATION_AND_RESULTS.md) — `Strict1050` / `RW1650+retreat` definitions, guards, latency/smoothness telemetry, and custom evaluator wiring.
- [Eval Studio v3.1](EVAL_STUDIO.md) — zero-Node.js, read-only dashboard (`factory.py studio`) with 14 `locked40` records.
- [Hardware & VRAM Audit](HARDWARE_AND_PERFORMANCE.md) — binary/decimal memory audit, GPU tier placement, and CPU profile tools.
- [Windows 11 Laptop Qualification Guide](WINDOWS11_LAPTOP_QUALIFICATION.md) — native PowerShell setup (`laptop_8gb`: CPU/Eval Studio/Stage 1 physics/bounded 8 GB ACT & SmolVLA verified; Stage 2 full 3-cam render experimental).
- [Assets & Licenses](ASSETS_AND_LICENSES.md), [Upstream License Texts](licenses/), and [Third-Party Notices](../THIRD_PARTY_NOTICES.md).
- [Reproducibility](REPRODUCIBILITY.md), [Review Status](../REVIEW_STATUS.md), [Publication Checklist](../PUBLICATION_CHECKLIST.md), [Contributing](../CONTRIBUTING.md).

## Internal Engineering Archives & Experimental Contracts

*(Historical runbooks, internal profiling tools, and unsupported exploratory converters — not required for normal use.)*

- [VLA/WAM Adapters](VLA_WAM_ADAPTERS.md) — experimental CPU-only dataset contracts for **GR00T N1.7** and **π0.5** (unsupported; no bundled trainer).
- [Cosmos3-Edge Extended Notes](COSMOS3_EDGE_RANK32.md) & [Portable Evaluation](COSMOS3_PORTABLE_EVALUATION.md).
- [Cloud Training](CLOUD_TRAINING.md) & [Colab Walkthrough](CLOUD_TRAINING_WALKTHROUGH.md).
- [DAgger Update Procedure](DAGGER_UPDATE_PROCEDURE.md) — future policy-collected corrective protocol (pending).
- [CPU Profiling & Ledger](CPU_PROFILING_AND_LEDGER.md), [Adaptive Hardware Ceilings](ADAPTIVE_HARDWARE_CEILINGS.md), [Data Factory Internals](DATA_FACTORY.md), [Training & Inference](TRAINING_AND_INFERENCE.md), [Corrective Recovery Details](CORRECTIVE_TRAJECTORIES_AND_RECOVERY.md).
- Archived qualification notes: [Hard Bimanual Tasks](HARD_BIMANUAL_TASKS_AND_QUALIFICATION.md), [Hard3 Source Proof](HARD3_SOURCE_PROOF.md), [Hard3 Measured-Grasp Opt-In](HARD3_MEASURED_GRASP_OPTIN.md), [Generator & Render Comparison](GENERATOR_AND_RENDER_COMPARISON.md), [Legacy N1 Runbooks](GPU_RUNBOOKS_N1.md), [RTX 5090 Qualification Runbook](RTX5090_QUALIFICATION_RUNBOOK.md).

*Simulation only — no physical robot benchmark or public redistribution approval is implied.*
