# SmolVLA Recipe (`SmolVLM2-500M` + Flow-Matching Action Expert)

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →

![SmolVLA Architecture](../../assets/media/arch/smolvla_architecture.svg)

**SmolVLA** (`lerobot/smolvla_base`, SmolVLM2-500M backbone + `~100M` trainable Flow-Matching Action Expert) delivers the **best real-time VLA balance** on `handover` (`Clean100`, `locked40`, simulation only): **`26/40` `RW1650` Basket-Placement Success (Primary)** / **`26/40` `RW1650+retreat` (Retreat-Inclusive)** / **`25/40` `Strict1050`** at **`89.89 ms` mean / `89.10 ms` p50** (`0.22×` of the `400 ms` `H=8` budget), **`5.98 GiB` PyTorch training VRAM**, `906 MiB` server VRAM, and **`14,490 MiB` eval VRAM w/ `N=16` sim**.

- **Base model:** [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base)
- **Hosted on Hugging Face (public & ungated):** [`rynem8/so101-newton-smolvla-clean100-ema`](https://huggingface.co/rynem8/so101-newton-smolvla-clean100-ema)
- **Download & inspect (standalone LeRobot policy-server recipe; not wired into built-in `scripts/factory.py evaluate` / `scripts/eval_closed_loop.py`, which currently ship built-in evaluators for `act`, `diffusion`, and `cosmos`):**
  ```bash
  # Download pinned upstream base & processor snapshots (auto-resolved from local HF cache on Windows)
  hf download lerobot/smolvla_base --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6
  hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad
  hf download rynem8/so101-newton-smolvla-clean100-ema --local-dir checkpoints/smolvla_32k_ema
  python scripts/factory.py studio --host 127.0.0.1 --port 8420
  ```
- **Dataset:** [`rynem8/so101-newton-clean100-causal12`](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)
- **Training environment:** [LeRobot v0.7.1 setup](../TRAINING_RECIPES.md#lerobot-v071-training-environment-setup) (`lerobot==0.7.1`, separate `.venv-train`)
- **Verified result JSON:** [`results/smolvla_clean100_verified.json`](../../results/smolvla_clean100_verified.json)

## Guarded Wrapper (`factory.py train --model smolvla`) & Direct `lerobot-train`

```bash
# Guarded wrapper (supports --profile laptop_8gb --max-updates 50 --video-backend pyav)
python scripts/factory.py train --task handover --model smolvla \
  --lerobot-python "$TRAIN_PY" --dataset "$DATA" --repo-id local/so101_clean100 \
  --video-backend torchcodec --out outputs/smolvla_run --check
```

Direct `lerobot-train` command matching the `48K` sweep (`32K` EMA was best at `26/40` RW):

```bash
lerobot-train \
  --policy.path=/path/to/smolvla_base_snapshot \
  --policy.push_to_hub=false \
  --policy.n_action_steps=8 \
  --policy.chunk_size=50 \
  --policy.optimizer_lr=1e-4 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=48000 \
  --policy.scheduler_decay_lr=2.5e-6 \
  --dataset.repo_id="local/so101_clean100" \
  --dataset.root=/path/to/clean100-causal12 \
  --dataset.video_backend=torchcodec \
  --rename_map='{"observation.images.overview": "observation.images.camera1", "observation.images.left_wrist": "observation.images.camera2", "observation.images.right_wrist": "observation.images.camera3"}' \
  --batch_size=16 \
  --num_workers=4 \
  --steps=48000 \
  --log_freq=100 \
  --save_freq=16000 \
  --save_checkpoint=true \
  --accelerator.mixed_precision=bf16 \
  --ema.type=power \
  --ema.sigma_rel=0.1 \
  --trackio.enable=false \
  --output_dir=outputs/smolvla_clean100_48k_ema
```

> **Local / Windows Decoder & Wrapper Tip:** `configs/requirements-lerobot.txt` pins `num2words==0.5.14` (required by `SmolVLMProcessor` / `AutoProcessor`). `scripts/train_smolvla.py` writes LeRobot checkpoints to `<out>/lerobot_run` (created by `lerobot-train`, never pre-created) while keeping `worker.log` and `owner_receipt.json` in `<out>/`; pass `--resume` to continue an existing `<out>/lerobot_run`. Pass `--dataset.video_backend=pyav` if FFmpeg 4–9 Full Shared DLLs for TorchCodec are unavailable on Windows. Always keep `--policy.push_to_hub=false` and `--trackio.enable=false` for local/offline runs, and keep effective batch `16` (`B8 × accum 2` or `B4 × accum 4` on 8 GB GPUs).

## Prompt & Camera Rename Contract

| Field | Required Mapping | Notes |
|---|---|---|
| **`overview` camera** | `observation.images.camera1` | Required via `--rename_map` |
| **`left_wrist` camera** | `observation.images.camera2` | Required via `--rename_map` |
| **`right_wrist` camera** | `observation.images.camera3` | Required via `--rename_map` |
| **`observation.state` / `action`** | `12D` rad (absolute) | Predicts `chunk_size=50`, executes `H=8` (`400 ms`) |
| **`meta/tasks.parquet` prompt** | **Required** | Exact handover prompt: `"Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."` |

## GPU Hardware Scaling Table

Full cross-platform & RAM audit: [Hardware Compatibility Matrix](../HARDWARE_AND_PERFORMANCE.md). RTX 50-series GPUs are not required beyond VRAM/CUDA compatibility.

| GPU Class | VRAM | Batch × Accum | Effective Batch | Precision | Tier / Notes |
|---|---:|---|---:|---|---|
| **RTX 4070 Laptop** | 8 GB | `8 × 2` | `16` | `BF16` + PowerEMA | **Bounded 50-update probe Verified** (`c74a2c3`, PyAV, local snapshot, `5,137 MiB` peak driver GPU, `13.25 GiB` min free RAM, `65.99 s`, `1.16 steps/s` avg / `~2.1` steady-state, real EMA saved; offline `SmolVLMProcessor` `PASS` w/ `num2words 0.5.14`) |
| **12–16 GB / 24 GB GPU** | 12–24 GB | `8 × 2` or `16 × 1` | `16` | `BF16` + PowerEMA | **Recommended / Untested candidate** (`5.98 GiB` PyTorch `mem_gb` @ `B16`) |
| **RTX 5090** | 32 GiB | **`16 × 1`** | **`16`** | **`BF16` + PowerEMA** | **Minimum tested (verified reference)** (`5.98 GiB` PyTorch `mem_gb` @ `B16`; total train GPU `Not recorded`; `14,490 MiB` eval w/ sim; `906 MiB` server *(inference-only)*) |
| **A100 40–80 GB** | 40–80 GB | `16 × 1` or `32 × 1` | `16–32` | `BF16` + PowerEMA | **Untested candidate** |

> **What Breaks If Changed:** Omitting `--rename_map` mismatches the pretrained `camera1/2/3` keys. Swapping camera order breaks wrist/overview grounding. Training past `32K` on `Clean100` slightly overfits (torque guards rose `8 → 13`, RW dropped `26/40 → 23/40` at `48K`).

## Verified `locked40` Progression (SIM Only)

**Metric Definitions (SIM Only):** **`RW1650` Basket-Placement Success (Primary)** = full pickup, handover, and settled cube in basket within **`82.5 s`** (`1,650` ticks), logging slip without instant kill (all hard safety guards unchanged). **`RW1650+retreat` (Retreat-Inclusive)** = same basket completion **plus** 3 s resting home dwell. **`Strict1050`** = same full task + 3 s home dwell within **`52.5 s`** (`1,050` ticks), failing on in-jaw slip `>5 mm` or `>10°`.

| Checkpoint | Exposure | **`RW1650` Basket (Primary)** | `RW1650+retreat` | `Strict1050` | `Strict900` | Nom / Rnd (RW) | Policy Latency (`mean / p50`) | Eval Peak VRAM (w/ Sim) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SmolVLA 32K EMA (best)** | `512K` (`6.20×`) | **26/40 (65.0%)** | `26/40 (65.0%)` | **25/40 (62.5%)** | `24/40` | `16/20 · 10/20` | **`89.89 / 89.10 ms`** (`0.22×` RT) | **`14,490 MiB`** |
| SmolVLA 48K EMA | `768K` (`9.31×`) | `23/40 (57.5%)` | `23/40 (57.5%)` | `22/40 (55.0%)` | `22/40` | `14/20 · 9/20` | `90.95 / 89.78 ms` | `14,970 MiB` |
| SmolVLA 16K EMA | `256K` (`3.10×`) | `13/40 (32.5%)` | `13/40 (32.5%)` | `11/40 (27.5%)` | `11/40` | `11/20 · 2/20` | `90.21 / 89.36 ms` | `14,493 MiB` |

## Verified Passing Eval Previews & 4-Seed Telemetry

| Nominal — Seed `5002` (`Strict + RW+retreat`) | Randomized — Seed `5101` (`Strict + RW+retreat`) |
|---|---|
| ![SmolVLA seed 5002 pass](../../assets/media/eval/smolvla_seed5002_nom.gif) | ![SmolVLA seed 5101 pass](../../assets/media/eval/smolvla_seed5101_rand.gif) |

Policy-only inference latency and executed-trajectory smoothness on single RTX 5090 (`20 Hz`, `H=8` = `400 ms` budget, `bfloat16`, zero simulator throughput metrics):

| Metric | Value | Notes |
|---|---|---|
| Full `locked40` latency (`mean / p50`) | **`89.89 / 89.10 ms`** | **`0.22×` RT** of `400 ms` chunk budget (`p95` not recorded on `locked40`) |
| 4-seed preview latency (`mean / p50 / p95`) | **`94.28 / 92.51 / 98.52 ms`** | `n=286` calls (`max=353.52 ms`; `0.24× / 0.23× / 0.25×` RT) |
| Joint acceleration (`L2 mean / p95`) | **`13.11 / 23.08 rad/s²`** | Measured across 4 shared seeds (`5001, 5002, 5100, 5101`) |
| Joint jerk (`L2 mean / p95`) | **`473.20 / 814.92 rad/s³`** | Measured across 4 shared seeds (`5001, 5002, 5100, 5101`) |
| Chunk-boundary vs within-chunk jump (`L2 rad`) | **`0.0450 vs 0.0371 rad`** (`1.213×`) | `t % 8 == 0` vs `t % 8 != 0` |

> ← [Generate & Export Data](../TASKS_AND_DEMO_WORKFLOW.md) ([Clean100 HF](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12)) · [All Recipes](../TRAINING_RECIPES.md) · [Evaluate & Eval Studio](../EVALUATION_AND_RESULTS.md) ([Studio](../EVAL_STUDIO.md)) →
