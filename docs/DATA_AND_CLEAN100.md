# Dataset format and verification

The [Clean100 causal12 dataset](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) is publicly hosted on Hugging Face (ungated, not bundled in Git). Pin an immutable revision and verify its payload manifest for exact reproduction.

The [factory workflow](DATA_FACTORY.md) separates CPU expert planning, actual guarded native physics certification, and synchronized rendering of accepted measured state. The standard export is LeRobot v3.0: Parquet for joint observations and commands, metadata/stats, and synchronized H.264 video for three cameras at 20 Hz. Use the [Factory CLI](FACTORY_CLI.md) for generation and export.

## Current native data format

The qualified reference profile is `m16_hybrid_legacy_overhead_v1` (Isaac Lab 3.1.0, Newton 1.9.0, OVPhysX and OVRTX). Its overview is at [0, −0.05, 0.9] m, 16.5 mm focal length, and the original wide-v1 wrist optics are 8 mm. The separate generic camera preset library and `camera_specs.json` offer optional torso/wide-v2 designs; they are not a replacement for the qualified reference camera profile. Keep original camera pose, frame order and calibration when comparing with the reference. The desktop perspective is only a GUI inspector, never a model input.

| Field | Shape | Meaning |
|---|---|---|
| `observation.images.overview`, `left_wrist`, `right_wrist` | 480 × 480 × 3 RGB each, 20 fps | Three synchronized native camera views |
| `observation.state` | float32[12] | Measured five arm joints plus gripper each, left then right, radians |
| `action` | float32[12] | Applied absolute joint target, same order and units |
| `observation.state_deployable_36d` | float32[36] | Optional new-export auxiliary: measured q, qd and **previous applied target**; never a current action target |
| `action.delta_norm_12` | float32[12] | Auxiliary raw action difference; name does not imply normalization; excluded by the worked camera policies |

Every native export validates measured replay poses, synchronized frames, payload hashes, and causal source bindings. ACT and Diffusion explicitly consume RGB + measured q12 only. The optional 36D field is not a training input for those recipes. Cosmos has a separate exact native data/prompt contract. Native causal36 exports are independently verified on handover and the approved exact stack/sort sources; the exact centered-forward loaded-box route verifies its own standard causal LeRobot export. See [loaded-box source](HANDLED_BOX_SOURCE.md). The readback, clock, rendering and causality tests are not optional.

## Example corpus: Clean100 causal12

The separately staged causal12 corpus contains 100 certified normal handover demonstrations, 82,527 controls, 300 synchronized camera videos, and 306 payload files. It excludes the auxiliary 36D field and preserves all 82,527 retained rows (including measured q12 and applied absolute actions) and all 300 video bytes. The original reference corpus's auxiliary field had a current-target leakage defect; neither ACT nor Diffusion consumed that field. The supported derivative and new causal36 export are distinct valid schemas. Keep original reference weights and corpus identity distinct from a newly trained model. See [reproducibility](REPRODUCIBILITY.md) for exact source and derivative manifest SHA-256 identities. Dataset bytes are omitted from Git for size hygiene and are publicly hosted (ungated, no token required) on Hugging Face: [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12) and [`rynem8/so101-newton-corrective80-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12).

Verify a complete new export or authorized causal12 corpus using these commands from the repo root in a Python environment with required media/Parquet dependencies:

```bash
# Actual new Stage2 export:
python scripts/verify_dataset.py --dataset-dir "$DATA" --require-causal-36d
# Actual supplied causal12 corpus:
python scripts/verify_dataset.py --dataset-dir "$DATA" --require-causal12-only
# Exact expected payload hashes must be supplied using the actual manifest.
```

Use the [quality report](FACTORY_QUALITY_REPORT.md) and [training recipes](TRAINING_RECIPES.md). For local capacity planning see [hardware and performance](HARDWARE_AND_PERFORMANCE.md); the reference produced 100 fully rendered examples. Native software benchmark timings and throughput are not included in the publication-facing documentation.

## Disjoint Seed Splits & Holdout Rules

Registered and verified pairwise disjoint in [manifests/seed_splits.json](../manifests/seed_splits.json):

| Pool | Seeds / Range | Count | Role |
|---|---|---:|---|
| `clean100_train` | `940000..940079`, `940100..940119` | 100 | Training (immutable) |
| `reserved20_normal` | `940120..940139` | 20 | Reserved offline/eval normal episodes |
| `dev4_nominal_2` / `dev4_random_2` | `962100..962101` / `962000..962001` | 4 | Shared fast dev smoke |
| `dev8_nominal_4` / `dev8_random_4` | `961100..961103` / `961000..961003` | 8 | Diffusion dev8 comparisons |
| `dev8_independent_exp1_*` | `986100..986103` / `986000..986003` | 8 | Secondary independent dev8 |
| `val_nominal_20` / `val_random_20` (`locked40`) | `5000..5019` / `5100..5119` | 40 | Main benchmark evaluation cohort |
| `val_nominal_jitter_20` / `val_random_unused_30` | `5020..5039` / `5120..5149` | 50 | Reserved pools |
| `final_unseen_holdout_*` | `9000..9099` / `9100..9199` | 200 | Untouched final holdout (**never tune/label**) |
| `shared_passive_fresh8_*` | `996500..996503` / `996600..996603` | 8 | Non-training diagnostic passive traces |
| `future_dagger_precommit_24` | `998300..998311`, `998400..998411` | 24 | Reserved future DAgger dev cohort |

The official task/export and training CLIs enforce protected seed pools and owner locks. A rejected attempt remains in the certification ledger; do not rewrite it into a training example. No real-robot or arbitrary-task success claim is implied.
