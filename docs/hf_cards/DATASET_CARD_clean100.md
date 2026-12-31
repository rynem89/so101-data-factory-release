---
license: other
license_name: owner-selected-before-publish
license_link: https://choosealicense.com/
task_categories:
  - robotics
tags:
  - lerobot
  - so101
  - bimanual
  - simulation
  - isaac-lab
  - newton
  - manipulation
pretty_name: SO-101 Bimanual Cube Handover (clean100, LeRobot v3.0)
---

# SO-101 Bimanual Cube Handover — `clean100` (Staged Dataset Card)

> **Private Hugging Face dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12). Related repositories: [Corrective80](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12) · [Cosmos3-Edge R32 EMA](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema) · [Diffusion H32 EMA](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema) · [ACT Adaptive v2 EMA](https://huggingface.co/rynem8/so101-newton-act-clean100-ema).

- **Repo ID:** `rynem8/so101-newton-clean100-causal12`
- **Domain:** **SIMULATION ONLY** (`Isaac Lab 3.1.0 + Newton 1.9.0`, `ov_physx` @ 60 Hz physics / 20 Hz control, `ovrtx_pathtraced` `3 × 480×480` RGB). Zero physical-robot claims.
- **Task (`cube_handover_v1`):** Left SO-101 pickup → lift → mid-air handover → concurrent left retreat & right basket carry → release in blue basket → right retreat + 3.0 s folded-home dwell (5 non-red clutter distractors, `folded_home_v1`).
- **Format:** Native **LeRobot v3.0** (`100` episodes, `82,527` synchronized control frames @ `20 Hz`, `tasks.parquet`; offline-verified `306` payload files / `562,484,690` bytes, `300` `480×480 @ 20 Hz` H.264 MP4 headers verified — pixel-level sweep not run in offline header QA).

## Exact Immutable SHA-256 Pins

| Artifact | SHA-256 |
|---|---|
| `dataset_manifest.json` | `2e7b59275c1c3d38de100942d33f8eb0b90dc3a41135aa4998eff1f06bdaadfc` |
| `sha256_manifest.json` (`306` files) | `73a92981b7c1a3e047f0689e1cc613b5f6043783b150d43c72266560f48cf037` |
| `lerobot_v3_dataset/meta/stats.json` | `11b88fce609410f1da03069aff3bbbeab75f77423c5dd4b215e145ea411bcc39` |
| `lerobot_v3_dataset/data/chunk-000/file-000.parquet` | `d4541d50d4fa22001c4a3008efd3995909b7de63bb6a99d49953cf39b9e26077` |

## Feature Contract & Legacy 36D Disclosure

- **Canonical policy inputs (ACT & Diffusion):** `observation.images.overview`, `observation.images.left_wrist`, `observation.images.right_wrist` (`3 × 480×480` @ 20 Hz), `observation.state` (`12D` rad).
- **Canonical policy output:** `action` (`12D` absolute joint target rad).
- **Known legacy auxiliary field disclosure (`HOLD_CURRENT_TARGET_IN_LAST_12`):** Offline audit confirmed historical `clean100` contains the **current-row action** in the last 12 values of `observation.state_deployable_36d` across **`82,527/82,527`** rows (matching the preceding target in only **`15,428/82,427`** non-initial rows). The historical column name overstates causality. **Neither released EMA checkpoint (`ACT Adaptive v2 1.792M` nor `Diffusion 28K`) consumes 36D state or `action.delta_norm_12`** (ACT reads 12D state only; Diffusion's installed conditioning does not read 36D without ENV type). Keep the historical archive immutable; causal consumers MUST use the separate 12D-only derivative below or exclude `observation.state_deployable_36d`.

## 12D-Only Derivative (`clean100-causal12`)

- **Identity & schema mode:** `causal12_only` — auxiliary `observation.state_deployable_36d` removed from Parquet, `meta/info.json`, `meta/stats.json`, and `camera_and_action_contract.json` (`state_36d_status="inapplicable_absent_in_causal12_schema"`, **not** a passed 36D validation). Original `clean100` archive remains unchanged and privately pinned.
- **Verified payload:** `306` files (`302` byte-identical including all `300` MP4s; `4` metadata/Parquet files updated), `551,321,232` bytes, `82,527` retained rows equal on serialized Arrow IPC record batches (`24f2fa44eeb7311198d396a24fba2d4fb42237046506e16afa5681b890f604ce`).
- **Derivative pins:** release manifest `ce7e63dcd7fe7e1c693fd52861bde2f8d2e31283a6e20fd30967c88a3628ba35`, derivation receipt `981e2f72eeacd90a26a901c141fb76e692fdb4a8554ac49498d58c8ac53f9c4e`, native LeRobot `0.7.1` ACT/Diffusion reader receipt `5e7488c86bda6a04ecab1c0a153b9570992ed7d1d87b165704f50f047e4e8b9a` (private EMA staging release manifest `02bb861b8fb0754c3ece4994e0342180b7faecce66a5f17bc6a3192a616b4e66`).
- **Reader check scope:** Native LeRobot `0.7.1` ACT (`12D` state, `30`-action window) and Diffusion (`2×12D` obs, `32`-action window, in-memory config projection keeping saved model/processor files read-only) passed at indices `0`, `1`, `41755`, and `82526`. Does **not** qualify a new Stage 2 36D export — new exports must pass `verify_stage2_causal_36d_export` with recorded `reset_held_target_12` and post-guard `applied_targets_12`.

## Split Discipline & Limitations

- `clean100_train` (`940000..940079`, `940100..940119`) is strictly disjoint from `reserved20_normal` (`940120..940139`), `dev4`, `dev8`, `locked40` (`5000..5019`, `5100..5119`), `future_dagger_precommit_24`, and `final_unseen_holdout` (`9000..9099`, `9100..9199`).
- Success-filtered normal-only training demonstrations (`100/100` certified) are **not** a generalization or unseen-task success rate.
- **No NVIDIA USD binaries, `OmniPBR.mdl` shaders, or third-party weights are redistributed.** License metadata remains unset pending owner review of the [NVIDIA Isaac Sim output FAQ](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/common/license-faq.html#licensing-and-commercial-use) and [Isaac Sim Asset License](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-isaac-sim-asset.html) governing the 6.2 RobotStudio SO-101 and SysID camera inputs. Users regenerating simulations must supply their own NVIDIA-licensed SO-101 dual assets.
