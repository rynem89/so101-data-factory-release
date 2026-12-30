# Changelog

## Staging selected ACT32K verified simulation evidence
- Ingested actual full40 selected ACT32K with immutable selection/checkpoint/receipt verification: 0/40 strict1050, RW basket or RW+retreat; pickup/lift 3/40, actual 40-seed denominator and exit0. Preserve unsuccessful outcome without retuning locked40.
- Record independent strict/RW safety outcomes, uneven exposure and reused40 Diffusion selection caveat; no hardware claim or released weights/data.


All notable changes to the Bimanual SO-101 Benchmark are recorded here.
Git history from the v1 repository (`19383c1676f3f403536a679a87e94432214b4014` and recovery tags) is preserved intact.

## [2.0.0] — 2026-12-28 (Staged Replacement — Not Yet Published)

### Changed
- Replaced Isaac Sim 5.1 / Isaac Lab 2.3 / LeIsaac 0.4 / LeRobot 0.6.1 v1 pipeline with the standalone qualified **Isaac Lab 3.1.0 + Newton 1.9.0 + kit-less OVPhysX + OVRTX RTPT + LeRobot v0.7.1** backbone.
- Narrowed scope strictly to **ACT** and **Diffusion** visuomotor policies (removed unrelated experiments and scripts).
- Standardized on `m16_hybrid_legacy_overhead_v1`: `folded_home_v1`, 5 rigid non-red distractors, open-sky dome light, calibrated 3-camera `480×480 @ 20 Hz` rig (`wrist_optical_shift_m = 0.0` in production).
- Added standalone pure-CPU **ScheduleGen** MILP multi-arm skill scheduler (`src/bimanual_so101/schedulegen/`) with synthetic fallback and zero sibling-repository imports.
- Added standalone two-stage batched dataset factory (`src/bimanual_so101/data/batched_factory.py`) and LeRobot v3.0 exporter (`lerobot_v3_exporter.py`).
- Added portable `clean100` manifest (100 episodes, 82,527 frames), 306-file relative SHA-256 manifest, and formal disjoint seed split registry (`manifests/seed_splits.json`).
- Added dual-horizon `v4.1 factory_exact` evaluation framework (`strict900` / `strict1050` + relaxed `RW1650`), 15-sensor distractor vector closure, and 3.35 Nm pre-step/computed-vs-applied torque guards.
- Added strict simulation-only JSON result schema (`results/schema/benchmark_result.schema.json`), verified Diffusion `12.5K/16K/28K/32K` `locked40` + `dev8` records, ACT `clean100` CPU qualification and milestone records, and future Diffusion DAgger pending template.
- Excluded non-redistributable NVIDIA-derived robot `.usd` binaries and proprietary wheels from Git; retained only `assets/hex_prism.usda` and Apache-2.0 `assets/camera_mount/`.

### Fixed
- **36D observation leakage bug:** `state_deployable_36d[24:36]` now records causal `prev_cmd_{t-1}` (initialized to `q_home`) instead of current-tick `cmd_clean` (`action[t]`) in both `batched_factory.py` and `newton_runtime.py`. Historical `clean100` leakage audit is transparently documented.
- **Contract metadata drift:** Fixed `camera_and_action_contract.json` `action_representation` string to `absolute_q_target_rad` matching actual Parquet data.
- **Fallback constant drift:** Aligned `FOLDED_HOME_UNFOLD_VIA_6` fallback in `task_contract.py` to `(0.0, -0.7, 0.65, 0.35, 0.0, 0.7853981633974483)` matching `configs/home_pose_presets.json`.

## [1.0.0] — 2026-10-25 (Preserved in Git History at `19383c16`)
- Legacy single-process Isaac Sim 5.1 / LeIsaac 0.4 benchmark with reactive expert, 15 owner-recorded demonstrations, and LeRobot 0.6.1 preparation scripts.
