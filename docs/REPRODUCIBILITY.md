# Frozen reference and reproducibility

This record identifies all **five** verified learned-policy reference checkpoints and corpus on `handover` (`Clean100`). It is a **simulation benchmark**, not physical-robot evaluation; the 8 release artifacts listed below are publicly hosted on Hugging Face (ungated, no token required). New factory-generated data and models use their own immutable checksums and are separate experiments.

## Environment and data

- Two stock SO-101 arms, tabletop parallel, folded home, 60 Hz physics and 20 Hz control. Isaac Lab 3.1.0 + Newton 1.9.0, OVPhysX, OVRTX. Qualified profile `m16_hybrid_legacy_overhead_v1`, three actual native 480×480 RGB sensors: overview position [0, −0.05, 0.9] m, focal length 16.5 mm, wrist wide-v1 8 mm.
- Original 100 certified normal episodes / 82,527 controls, seed ranges 940000–940079 and 940100–940119. Original private payload SHA-256 manifest `73a92981b7c1a3e047f0689e1cc613b5f6043783b150d43c72266560f48cf037`; causal12 derivative exact manifest `cd84ef06026b45afba90b22b80e85dde5924d9f0de1792b6d1e7852d57d372ad`. The derivative retains `q12`/actions/three RGB videos, excludes the auxiliary 36D observation. [Data format](DATA_AND_CLEAN100.md).
- **Exact prompt contract (both strings include returning arms home):**
  - **ACT & Diffusion:** RGB + measured `q12` only (no task text).
  - **On-disk `meta/tasks.parquet` (`Clean100`, consumed directly by SmolVLA):** `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."`
  - **Runtime model-input override (Cosmos3-Edge & X-VLA `native.PROMPT`, UTF-8 SHA-256 `5ee9de4aefe50a3f608e40c91f0d24c0f903e49821121114b6aba035435c451f`):** `"Pick up the red cube with the left arm and hand it over in mid-air to the right arm. Return the left arm to its home pose while the right arm moves the red cube above the basket. Place the red cube in the basket by releasing it, then return the right arm to its home pose. Leave all other objects undisturbed."` Replaces the shorter dataset string at the model/server input only.
- LeRobot `0.7.1`; model-specific configuration and native processors preserved. ResNet-18 official ImageNet-1K checkpoint SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`; Cosmos base revision [`35d07f7f5ebedc020125dd06e87eee47109276ed`](https://huggingface.co/lerobot/Cosmos3-Edge/tree/35d07f7f5ebedc020125dd06e87eee47109276ed). No pretrained base is bundled in Git.

## Reference outcomes and exposure (`locked40`, SIM only)

- **Task Completion — `RW1650` Basket (Primary):** full pickup, lift, mid-air handover, and settled cube in basket within `82.5 s` (`1,650` ticks), all hard safety guards active (logs in-jaw slip without failing solely for slip).
- **`RW1650+retreat` (Retreat-Inclusive):** same basket completion **plus** 3 s simultaneous resting cube and both arms within 3° of home.
- **`Strict1050` / `Strict900`:** full task + 3 s home dwell within `52.5 s` / `45.0 s`; monitored in-jaw slip `>5 mm` or `>10°` fails strict.
- Matched 40 seeds: nominal `5000–5019` and randomized `5100–5119`.

| Model and frozen checkpoint | Applied updates | Sampled anchors | Task Completion (`RW1650` Basket) | `RW1650+retreat` (Retreat-Inclusive) | `Strict1050` | `Strict900` | Policy Latency (`mean`, cohort-labeled, vs `400 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cosmos3-Edge R32 `36K` EMA (best, +4K tail)** | **36,000** | **287,997** | **36/40 (90.0%)** | **34/40 (85.0%)** | **32/40 (80.0%)** | **29/40** | `615.94 ms` `4-seed` (`1.54×` > `400 ms`) |
| Cosmos3-Edge R32 `32K` EMA (base) | 32,000 | 255,997 | 29/40 (72.5%) | 29/40 (72.5%) | 28/40 (70.0%) | 27/40 | `648.97 ms` `4-seed` (`1.62×` > `400 ms`) |
| Cosmos3-Edge R32 `40K` EMA (tail end) | 40,000 | 319,997 | 29/40 (72.5%) | 27/40 (67.5%) | 24/40 (60.0%) | 22/40 | — |
| **Diffusion 28K EMA (`B64`)** | 28,000 | 1,791,391 | **28/40 (70.0%)** | 28/40 (70.0%) | **28/40 (70.0%)** | 25/40 | `56.51 ms` `4-seed` (within budget) |
| **SmolVLA 32K PowerEMA (`B16`)** | 32,000 | 512,000 | **26/40 (65.0%)** | 26/40 (65.0%) | **25/40 (62.5%)** | — | `89.89 ms` `locked40` / `94.28 ms` `4-seed` |
| **X-VLA v5 12K PowerEMA (`B16`)** | 12,000 | 192,000 | **24/40 (60.0%)** | 24/40 (60.0%) | **24/40 (60.0%)** | — | `57.78 ms` `locked40` / `62.68 ms` `4-seed` |
| **ACT Adaptive v2 EMA (`B96`)** | 18,667 | 1,792,000 | **20/40 (50.0%)** | 20/40 (50.0%) | **18/40 (45.0%)** | 17/40 | `21.50 ms` `4-seed` (within budget) |

Different objectives, pretraining, and exposure. ACT was selected on independent `dev8`; Diffusion `28K`, Cosmos `36K`, SmolVLA `32K`, and X-VLA `v5 12K` were evaluated across the matched `40` seeds. See [exact metrics](EVALUATION_AND_RESULTS.md) and [training recipes](TRAINING_RECIPES.md).

## Exact immutable checkpoint and evaluation receipt SHA-256

| Checkpoint | Saved weights (EMA) | Actual evaluation receipt |
|---|---|---|
| ACT adaptive v2 | `559441ef364e737d657caa19436fdd7531ebc3605e2ed61b00c7072c2ef9d21c` | `987e54a766df668a15667ffd6fa40773d8f562cfbe53f458fd30f509ec02480a` |
| Diffusion 28K | `bdd5f5b41679a3a8e9077b39a1a8606767febe9639803a3716e2009465c98a3b` | `825f96b8c99d2b4f23d41a3a2c633f28a803992aba41bf779577404d2fa213b5` |
| Cosmos rank32 `36K` adapter-only (HF champion) | `a138801ac957b72a4f4b2f0d4d31c89cca2b05963a9131765e4b0585855b6c51` | `d8dbc0f2222b618581139698d3b3abe95c036ef40f8e29cf0f25643e64e69342` |
| Cosmos rank32 `32K` adapter-only (base) | `a1cdc515065745eee259d083af9bf548cd826540538be3e71821f222265c7641` | `ab71a61e75752afe3b4cf49f3bd11edda219e2f610371e0a5bc2757198d8e3ca` |

Machine-readable evidence: [`results/*.json`](../results/), [Cosmos config](../configs/cosmos_rank32_clean100.json), and [seed pools](../manifests/seed_splits.json). Public Hugging Face repos (ungated, no token required): [Clean100](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12), [Corrective80](https://huggingface.co/datasets/rynem8/so101-newton-corrective80-causal12), [Assets Pack](https://huggingface.co/datasets/rynem8/so101-newton-assets), [Cosmos3-Edge R32 `36K`](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema), [Diffusion H32](https://huggingface.co/rynem8/so101-newton-diffusion-clean100-ema), [SmolVLA `32K`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema), [X-VLA `v5 12K`](https://huggingface.co/rynem8/so101-newton-xvla-clean100-ema), and [ACT Adaptive v2](https://huggingface.co/rynem8/so101-newton-act-clean100-ema). All results are simulation only.
