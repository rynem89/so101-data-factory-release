# Train and evaluate your policies

Use the [Factory CLI](FACTORY_CLI.md) for the standard workflow and the [model-specific recipes](TRAINING_RECIPES.md) for native flags and exact hyperparameters. Keep the pinned native LeRobot 0.7.1 training environment separate from the simulator Python environment. Train only on verified complete exports; no physical hardware required.

## Data and model contract

ACT and Diffusion consume three RGB views (overview, left wrist, right wrist) and measured 12D joint position in radians, predicting the next absolute 12D commands at 20 Hz. No target/action field, auxiliary 36D state, or text prompt is a model input. Native processors and weight/config files must stay paired. Cosmos uses its model-specific prompt, action interface, pretrained base and processor; follow [its separate recipe](COSMOS3_EDGE_RANK32.md).

Use a verified causal12 dataset or a fresh custom export with its own byte manifest and `--custom-ablation` (the unified CLI has explicit matching data profiles). The exact historical benchmark archive is reserved for reproduction; it is not needed for custom training. Verify schema, images, data hashes, seeds and pretrained cache before allocating GPUs.

## Training routes

- **ACT adaptive:** physical batch 24, accumulation 4, effective 96; 1,792,000 counted draws (18,667 optimizer updates). Use the exact draw-indexed WSD schedule, BF16 FP32-loss path and pretrained ResNet18 setup from the [recipe](TRAINING_RECIPES.md). Measure the batch on your own hardware before committing.
- **Diffusion:** physical batch 64; initial12.5K → cont16K → tail32K native full-state stages. Reference selected checkpoint is EMA 28K (not a fresh 28K run). Preserve Adam, EMA, RNG, scheduler and saved dataset path across continuation.
- **Cosmos rank32:** use the native exact causal12 training profile, required pretrained cache and independent CPU receipt. The fresh portable training wrapper is CPU-qualified, not a new closed-loop benchmark.

For actual clean-checkout commands use [training recipes](TRAINING_RECIPES.md), [hardware guidance](HARDWARE_AND_PERFORMANCE.md), or [cloud training](CLOUD_TRAINING.md). Start with a CPU plan; native runs require explicit owner approval, one GPU owner, finite resource limits and fresh outputs.

## Resume, export and verify checkpoints

Keep exact train config, raw and EMA weights, processor, full optimizer/scheduler state, RNG and actual sampler cursor together. EMA-only inference bundles cannot resume training. For ACT use the native resume directory with matching draw budget and actual batch/precision; for Diffusion use the immutable prior checkpoint and saved train config, then the explicit next stage. See [full-state continuation](CLOUD_TRAINING.md#4-exact-full-state-resume-optimizer-scheduler-ema-rng--draw-cursor). Do not silently continue across batch, solver, dataset, or checkpoint changes. Keep each complete checkpoint in a new output before verifying its hashes and return.

Generate a portable inference bundle manifest with `scripts/export_checkpoint_bundle.py` using the actual checkpoint location and expected weights SHA-256. It does not upload or confer rights. The [reproducibility record](REPRODUCIBILITY.md) identifies the frozen reference checkpoints, not expected hashes of a new experiment.

## Checkpoint selection and closed-loop evaluation

Use disjoint development seeds, same native physics and cameras, and eight executed actions (0.4 s) by default. Closed-loop policy observation uses measured state and actual RGB, not unobserved perfect task state. Select ACT adaptive using `scripts/select_act_locked40.py --mode adaptive` and a verified independent dev8 evidence root. Bind its actual selection digest for official locked40 evaluation; a standalone downloaded EMA without this lineage is a diagnostic. Keep the final unseen holdout untouched. A model that fits the demonstrations may still fail real contact-rich motion; report actual guarded outcomes.

The [evaluation protocol](EVALUATION_AND_RESULTS.md) defines strict and relaxed **simulation** outcomes. [Cosmos portable evaluation](COSMOS3_PORTABLE_EVALUATION.md) has its own mandatory no-motion check. Preserve all torque/contact/retention and cleanup guards.

## Runtime interface

PolicyWire is a local loopback interface (`127.0.0.1`) separating simulator and model processes: 4-byte big-endian length, UTF-8 JSON header and raw contiguous NumPy bytes. See `scripts/serve_policy.py`, `scripts/serve_cosmos_portable.py` and the [policy adapters](VLA_WAM_ADAPTERS.md). Use model-specific saved normalization, inference and noise-seed settings. The native evaluation path records the source checkpoint and receipts.

[Current reproducibility evidence](REPRODUCIBILITY.md) · [Factory CLI](FACTORY_CLI.md) · [Cloud training](CLOUD_TRAINING.md)
