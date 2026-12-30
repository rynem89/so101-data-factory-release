# Downstream Model Data-Contract Adapters (ACT, Diffusion, VLA, WAM)

The canonical output of the SO-101 Data Factory is a synchronized **LeRobot v3.0** dataset (`observation.images.{overview,left_wrist,right_wrist}`, 12D `observation.state` in radians, 12D absolute `action` in radians, causal 36D `observation.state_deployable_36d`, `meta/tasks.parquet`).

- **Worked downstream examples bundled in this repository:** **ACT** (`scripts/train_act.py`) and **Diffusion** (`scripts/train_diffusion.py`), both evaluated on `locked40` simulation benchmarks.
- **VLAs and WAMs (EXPERIMENTAL CPU CONTRACTS ONLY):** This repository provides pure-CPU, **copied non-mutating** (no symlinks/hardlinks) dataset converters, strict source/media/roundtrip verifiers, statistical/geometry auditors, and downstream LoRA notes for **Pi0.5**, **GR00T N1.7**, and **Cosmos3-Edge WAM**. **No third-party VLA/WAM runtime source, weights or checkpoints are bundled. The separately documented native Cosmos3 rank32 adapter now has CPU proof only; live native training and new-device inference are not established.**

All adapters are implemented in `src/bimanual_so101/factory/adapters.py` and exposed through `scripts/so101_factory.py export-adapter`.

## Adapter Matrix

| Adapter ID | Model Family | Status | Output Format | Trainer Bundled? | Horizon / Exec |
|---|---|---|---|---:|---:|
| `act_lerobot_v3` | ACT | `gpu_qualified` (worked example) | Validated LeRobot v3.0 in place | Yes (`scripts/train_act.py`) | H30 / H8 |
| `diffusion_lerobot_v3` | Diffusion | `gpu_qualified` (worked example) | Validated LeRobot v3.0 in place | Yes (`scripts/train_diffusion.py`) | H32 / H8 |
| `pi05_rel_cs50_vla` | Pi0.5 VLA | `experimental_cpu_contract_only` | Deep-copied LeRobot v3.0 with transformed relative parquet actions, physically renamed cameras, 10-key stats, `[cs, 12]` horizon stats | No (LoRA contract only) | H50 / H8 |
| `groot_n17_v21_vla` | GR00T N1.7 VLA | `experimental_cpu_contract_only` | Deep-copied LeRobot v2.1 + `meta/modality.json` + 6-key stats + required `[H, 12]` relative stats + full parquet/MP4 verification | No (LoRA/fine-tune contract only) | H40 / H8 |
| `cosmos3_wam_contract` | Cosmos3-Edge WAM | `experimental_cpu_contract_only` | `cosmos3_wam_contract.json` + SHA-pinned prompt receipt (rejects unknown/unregistered tasks) | No (LoRA contract only) | H16 / H8 |

## Strict Source Validation (All 5 Adapters)
Every adapter calls `validate_lerobot_v3_source()`:
- Computes `source_manifest_sha256` over `meta/`, `data/`, `videos/`, and optional `camera_and_action_contract.json` (no absolute local paths written to exported receipts) and verifies source immutability after export.
- Enforces `codebase_version == "v3.0"`, native `20 Hz` `fps`, exact 12D canonical joint order on both `observation.state` and `action`, calibrated radian joint-limit bounds (rejects deg/`±100`/jaw% corruption), and strictly 3 camera features (`overview`, `left_wrist`, `right_wrist`) at uniform even resolution.
- Reads ALL `data/chunk-*/file-*.parquet` shards and `meta/episodes/*.parquet` verifying contiguous global `index`, contiguous `episode_index`, contiguous per-episode `frame_index`, monotonic 20 Hz timestamps (`ts[0] == 0.0`, drift `<= 1e-4 s`), and valid `meta/tasks.parquet` indices.
- Verifies EVERY MP4 via `verify_mp4_container()` (H.264 `avc1`, zero B-frame/PTS0 shift), `ffprobe_video_info()`, AND real `ffmpeg` frame-0 RGB24 decoding (rejects JSON/text stub videos, truncated files, or wrong lengths).
- Rejects eval/holdout split keys in `info.json["splits"]` and checks episode seeds (when present) against ALL 18 pools in `manifests/seed_splits.json`.

## Historical `clean100` Legacy Auxiliary 36D Mode (ACT / Diffusion)
The immutable historical `clean100` benchmark parquet (`data/chunk-000/file-000.parquet`) contains a known legacy bug in the **unused auxiliary column** `observation.state_deployable_36d` (`s36[:, 24:36] == action[t]`, same-tick leakage). Existing ACT and Diffusion benchmark results remain valid because both strictly whitelist `3 RGB + 12D observation.state -> 12D action` and exclude `observation.state_deployable_36d` and `action.delta_norm_12` (verified bitwise invariant).

- By default, all adapters **reject** any dataset with same-tick 36D leakage.
- To validate the archived immutable `clean100` dataset explicitly, pass `--legacy-clean100-36d-mode` (with `--allow-clean100-repro` when seeds come from `clean100_train`). Output sets `legacy_clean100_36d_mode=True` and `repaired_identity_claimed=False`. **Never present repaired/filtered data as the old `clean100` SHA-256 identity.**
- Current `batched_factory.py` and `newton_runtime.py` write strictly causal `[q_t, qd_t, prev_cmd_{t-1}]` and declare `"action_representation": "absolute_q_target_rad"` in `camera_and_action_contract.json`.

## CLI Usage (CPU-Only)

```bash
# 1. Validate canonical LeRobot v3.0 inputs (add --legacy-clean100-36d-mode --allow-clean100-repro ONLY for archived clean100)
python3 scripts/so101_factory.py export-adapter --adapter act_lerobot_v3 --dataset-dir <lerobot_v3_dir>
python3 scripts/so101_factory.py export-adapter --adapter diffusion_lerobot_v3 --dataset-dir <lerobot_v3_dir>

# 2. Build & verify a copied, action-transformed, camera-renamed Pi0.5 view (default --chunk-size 50; symlink refused)
python3 scripts/so101_factory.py export-adapter --adapter pi05_rel_cs50_vla \
  --dataset-dir <lerobot_v3_dir> --out-dir <fresh_pi05_view_dir> --chunk-size 50 --link-mode copy

# 3. Export & deeply verify GR00T N1.7 v2.1 + modality.json + required [H, 12] relative stats (copy only)
python3 scripts/so101_factory.py export-adapter --adapter groot_n17_v21_vla \
  --dataset-dir <lerobot_v3_dir> --out-dir <fresh_groot_v21_dir> --video-mode copy --rel-horizon 40

# 4. Audit canvas tier, arm-only idle-dwell streaks, home aliasing, and registered prompt receipt (default --chunk-size 16)
python3 scripts/so101_factory.py export-adapter --adapter cosmos3_wam_contract \
  --dataset-dir <lerobot_v3_dir> --out-dir <fresh_cosmos3_contract_dir> --view-size 256x256
```

## Critical Downstream LoRA & Contract Guardrails

### ACT & Diffusion (Worked Examples)
- Whitelist strictly 3 RGB views + 12D `observation.state` → 12D `action`. Exclude `observation.state_deployable_36d` and `action.delta_norm_12`.
- `drop_n_last_frames=29` (ACT H30: `valid_anchor_frames == complete_unpadded_windows`), `drop_n_last_frames=7` (Diffusion H32: padded `valid_anchor_frames` reported separately from `complete_unpadded_windows` using `drop=31`).
- **Diffusion fine-tuning pitfall:** ResNet18 contains 60 BatchNorm layers (180 buffers). Freeze or explicitly control BN running stats during any future fine-tune or DAgger round.

### Pi0.5 VLA (`pi05_rel_cs50_vla`) — Experimental CPU Contract
- Output parquets store **actual transformed relative actions**: 10 arm indices `(0, 1, 2, 3, 4, 6, 7, 8, 9, 10)` subtract `q[t, arm]`; 2 jaw indices `(5, 11)` remain **absolute radians** unchanged. Leaky `36D` and `delta_norm_12` columns are dropped.
- Physically copies & renames videos and metadata (`overview → base_0_rgb`, `left_wrist → left_wrist_0_rgb`, `right_wrist → right_wrist_0_rgb`) and verifies distinct inodes (`st_ino`).
- Persists 10-key `meta/stats.json`, `meta/raw_action_stats.json`, `[chunk_size, 12]` `meta/pi05_rel_horizon_stats.json`, and anti-double-subtraction `meta/rel_cs50_stats_sentinel.json`.
- `verify_pi05_rel_cs50_view(..., source_dir=...)` inverts output relative actions back to source absolute actions (`<= 1e-5 rad`) and decodes all renamed MP4s.
- Downstream LoRA notes (external trainer): `PowerEMA(sigma_rel=0.1)`, `--peft.lora_alpha=32`, and `--steps` counts micro-batches.

### GR00T N1.7 VLA (`groot_n17_v21_vla`) — Experimental CPU Contract
- Requires `min(episode_length) >= rel_horizon`; writes `chunk-{ep // 1000:03d}` shards, zero-gap `meta/modality.json`, `meta/stats.json` (strictly 6 float keys `mean/std/min/max/q01/q99` + `__fingerprints__`, **no `count` key**), `meta/groot_rel_horizon_stats.json` (`[H, 12]`), and `splits: {"train": ...}`.
- `verify_groot_v21_dataset()` reads EVERY output parquet and MP4, recomputes `__fingerprints__`, global 6-key stats, and `[H, 12]` per-horizon relative stats parity (`<= 1e-4`), and checks absolute gripper bounds.
- External trainer traps: guard `new_embodiment` → ID `10` (raw base maps to `0`), full-head FP32 AdamW+EMA static floor (~35.86 GiB) exceeds 32 GiB GPUs, and native LeRobot GR00T requires explicit `--peft.target_modules`.

### Cosmos3-Edge WAM (`cosmos3_wam_contract`) — Experimental CPU Contract
**Separate historical external benchmark:** Cosmos3-Edge rank32 32K EMA achieved **28/40 strict1050 and 29/40 RW+retreat** on the locked40 simulation seeds. Exact receipt identity and limitations: [private review status](../REVIEW_STATUS.md). The new opt-in [native rank32 recipe (explicit historical and default causal12 adaptation profiles) and external evaluation bridge](COSMOS3_EDGE_RANK32.md) uses the exact historical data/model contract, with CPU native verification and no new GPU result; the generic export stays separate and no proprietary third-party runtime/weights are bundled.
- Reads real prompt from `src/meta/tasks.parquet` and **rejects unknown, multi-task ambiguous, or unregistered prompts** (never falls back to the cube handover prompt).
- Canvas tiers (portrait 3-view composite): `view_size=[256, 256]` → tier `256` (`canvas_hw=[320, 192]`); `view_size=[320, 320]` → tier `480` (`canvas_hw=[768, 512]`). `latent_grid_thw` is computed from padded `canvas_hw`.
- `audit_cosmos3_dwell_and_aliasing()` checks arm-only `folded_home_v1` (`3 deg` tolerance) and idle tick streaks (`min_idle_streak=18 > chunk_size=16`, recommending `drop_n_last_frames=65`).
- Legacy generic rank16 contract guardrails (not the winning rank32 recipe; see the dedicated recipe above): `--policy.view_description`, `--peft.lora_alpha=32` + `--peft.full_training_modules=["action2llm","llm2action","action_modality_embed"]` + `--policy.load_action_modules=false`, `--policy.dtype=float32 --accelerator.mixed_precision=bf16 --policy.attn_implementation=sdpa`, and `--policy.scheduler_decay_steps >= steps > scheduler_warmup_steps`.

## Embodiment Calibration Provenance
Every adapter contract embeds `EmbodimentSpec.to_dict()` (joint order, radian units, signed-zero convention, limits, servo gains, `wrist_optical_shift_m=0.0`, external USD SHA-256, and `usd_redistributed=False`).
