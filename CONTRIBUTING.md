# Contributing (Private Staging — Pre-Public Release)

> **Status:** This repository is currently **private staging** and is **not** approved for public release. Do **not** publish, push publicly, attach proprietary assets, or claim GPU/sim-to-real qualification from CPU tests. See [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md) for the owner sign-off gates required before any public release (including separate asset/data/model rights and explicit publication approval). Original code, documentation and configurations use [Apache 2.0](LICENSE); excluded legacy cloth code is unavailable.

## Design Principles

1. **Cheap, bounded iteration before big runs.** Profile safe throughput ceilings with `scripts/so101_factory.py autotune` instead of copying historical hardcoded defaults or launching unmeasured multi-hour jobs.
2. **Never weaken guards to go faster.** Torque limits, computed-vs-applied tolerances, forbidden-contact checks, wrist-camera clearance, causality audits, and Layer-1 eval parity checks are non-negotiable.
3. **Separate execution domains honestly.** Tag every benchmark receipt and ledger record as `cpu_measured`, `gpu_measured`, or `gpu_plan_only_unmeasured`. Never rank CPU contracts against GPU runs or `256×256` against `480×480`.
4. **Preserve negative results.** Failed baselines, OOMs, BatchNorm drift ablations, guard aborts, and `0/40` policy evaluations belong in the experiment ledger with a concrete `negative_result_summary` and standardized `failure_modes`.
5. **Protected evidence stays untouched.** Never edit `assets/`, `results/`, `manifests/`, or `configs/data_factory_profiles/` when adding tasks, profiles, benchmarks, or docs.

## Common Contributions

### Adding a New Task or Scripted Expert
- Start outside `src/bimanual_so101/` using `examples/newcomer_custom_task/README.md`, or register a new `TaskSpec` + `TrajectoryGenerator` under `src/bimanual_so101/factory/tasks/`.
- Default new tasks to `cpu_verified_only` or `unqualified` until real native Stage 1/2 receipts exist.
- Enforce adaptive pickup fixed-finger clearance (`>= 1.0 mm`) and seed-pool isolation (`fresh_generation` refuses all reserved eval/holdout/clean100 pools).

### Adding a Hardware Profile (Entry-Level, High-End, or Multi-GPU)
- Preserve the same Isaac Lab 3.1 / Isaac Sim / Newton (`ov_physx` + `ovrtx_pathtraced`) task semantics, certification, and guards across all tiers — never introduce a simulator downgrade or one-size-fits-all hardware cap.
- Add new entries to `configs/factory/hardware_profiles.json` as `status="unqualified"` (`gpu_physics_qualified=false`, `gpu_render_qualified=false`) with `tier`, `render_fidelity_tier`, `gpu_count`, optional `max_custom_envs`, honest VRAM headroom notes, and blockers.
- Keep `canonical_n16_32g` as the sole `gpu_qualified` profile unless a verified live receipt is independently audited.
- Include a matching example config under `configs/factory/examples/` and verify it via `so101_factory.py validate-config --check-native-scene`.

### Recording Experiments & Adaptive Ceilings
- Capture ceiling sweeps with `scripts/so101_factory.py autotune profile-cpu` (CPU) or individual stage harnesses, verifying receipts with `autotune verify-receipt`.
- Append results into an append-only JSONL ledger via `scripts/so101_factory.py ledger record` or `ledger ingest-ceiling`; do **not** hand-edit `entry_sha256` or bypass `validate`.
- Export domain-separated Markdown/CSV summaries with `ledger export-report`.

### Code Boundaries & Heavy Imports
- Modules under `src/bimanual_so101/factory/` and CLI scripts (`scripts/so101_factory.py`, `scripts/autotune_ceilings.py`, `scripts/experiment_ledger.py`) must have **zero** top-level `torch`, `isaaclab`, `warp`, or CUDA imports.
- Do not copy proprietary robot USDs, vendor wheels, model weights, raw datasets, or credentials into the checkout.

## Required Local Checks Before Committing

Run bounded CPU checks (max 2 threads, zero GPU):

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python3 -m compileall -q src scripts examples tests
python3 scripts/validate_results.py
python3 -m pytest -q tests/
git diff -- assets results manifests configs/data_factory_profiles
```

Ensure `tests/test_isolation_and_hygiene.py` passes cleanly: no personal home paths, usernames, sibling repository names, secrets, extra `.usd/.usda/.usdc` files (beyond `assets/hex_prism.usda`), or files larger than 1 MiB. Commit only reviewed scope locally and verify from a clean `git archive HEAD` snapshot when changing gates, profiles, or schemas.
